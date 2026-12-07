"""Agent `auditor` : auditeur de prérequis et de dépendances entre UE.

Pipeline du nœud LangGraph :
1. Extraction déterministe de l'UE cible et des UE validées (tools.extract_ue_codes).
2. RAG ciblé : section « Prérequis » de l'UE cible, filtre `code_ue`, k = 1.
3. Audit déterministe (graphe, ensembles, cycles) dans tools.py.
4. Le SLM reformule UNIQUEMENT le verdict calculé, en séparant bloquant / conseillé.
"""

import os
import re
from collections.abc import Callable
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from src.core.base_agent import BaseAgentPlugin
from src.core.ingestion import get_vector_store
from src.core.state import AgentState

from .tools import extract_ue_codes, format_domain_response, process_domain_logic

PREREQ_SECTION_TITLE = "2. Prérequis Obligatoires"

STATUS_LABELS = {
    "eligible": "INSCRIPTION POSSIBLE",
    "eligible_with_reservations": "INSCRIPTION POSSIBLE (avec recommandations non bloquantes)",
    "not_eligible": "INSCRIPTION BLOQUÉE",
    "unknown_ue": "UE INCONNUE",
    "no_target": "UE CIBLE NON IDENTIFIÉE",
}


def retrieve_prerequisite_chunk(vector_store: Any, target_ue: str, query: str) -> list[Document]:
    """RAG ciblé : section Prérequis de l'UE cible (k = 1), avec repli sur le seul filtre code_ue."""
    filters = [
        {"$and": [{"code_ue": target_ue}, {"section_title": PREREQ_SECTION_TITLE}]},
        {"code_ue": target_ue},
    ]
    for where in filters:
        try:
            docs: list[Document] = vector_store.similarity_search(
                f"Prérequis {target_ue} {query}", k=1, filter=where
            )
        except Exception:
            docs = []
        if docs:
            return docs
    return []


# Vocabulaire de blocage ; « non / pas / (aucun…) n'est bloquant » sont exclus par les lookbehind.
_BLOCKING_RE = re.compile(
    r"\b(?:ne|n')\s*(?:peu[tx]|pouvez|pourr\w*)\s+pas\b|\bimpossible\b|\binterdit"
    r"|(?<!non )(?<!pas )(?<!n'est )\bbloqu(?:é|e|ée|ant|ante)s?\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def sanitize_slm_explanation(text: str, tool_results: dict[str, Any]) -> str:
    """Retire les phrases du SLM qui annoncent un blocage contraire au verdict calculé.

    Un vrai blocage (UE validées déclarées + prérequis manquants) n'est pas filtré.
    Sinon, une phrase de blocage n'est gardée que si elle cite un prérequis obligatoire
    manquant (ex : « sans avoir validé TC_101 ») : les compétences à réviser ne bloquent jamais.
    """
    hard_block = tool_results.get("status") == "not_eligible" and bool(
        tool_results.get("passed_ues") or tool_results.get("cycles")
    )
    if hard_block:
        return text.strip()
    missing = tool_results.get("missing_mandatory") or []
    kept = [
        sentence
        for sentence in _SENTENCE_SPLIT_RE.split(text.strip())
        if not _BLOCKING_RE.search(sentence) or any(code in sentence for code in missing)
    ]
    return " ".join(kept)


def _last_user_message(messages: list[BaseMessage]) -> BaseMessage:
    """Dernier message humain (le superviseur peut avoir ajouté des messages après)."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return msg
    return messages[-1]


def build_system_prompt(agent_name: str, tool_results: dict[str, Any], rag_context: str) -> str:
    """Prompt système défensif : le verdict est imposé par Python, le SLM ne fait qu'expliquer."""

    def fmt(items: list[str]) -> str:
        return ", ".join(items) if items else "aucune"

    verdict = STATUS_LABELS.get(tool_results.get("status", ""), "INDÉTERMINÉ")
    if (
        tool_results.get("status") == "not_eligible"
        and not tool_results.get("passed_ues")
        and not tool_results.get("cycles")
    ):
        verdict = (
            "INSCRIPTION CONDITIONNÉE (l'étudiant n'a déclaré aucune UE validée : "
            "il devra avoir validé les prérequis obligatoires listés)"
        )
    skills = tool_results.get("skills_to_review") or []
    cycles = [" -> ".join(c) for c in tool_results.get("cycles", [])]

    return (
        f"Tu es l'agent '{agent_name}', auditeur des prérequis pédagogiques de l'école.\n\n"
        "RÈGLES STRICTES :\n"
        "1. Le VERDICT ci-dessous a été calculé par un programme : recopie-le tel quel, ne le contredis JAMAIS.\n"
        "2. Seuls les « prérequis OBLIGATOIRES manquants » bloquent l'inscription.\n"
        "3. Les « UE recommandées » et les « compétences à réviser » ne sont PAS bloquantes : "
        "présente-les comme des conseils de révision.\n"
        "4. N'invente aucun code d'UE, aucun intitulé de cours ni aucun prérequis absent des données.\n"
        "5. Une lacune citée par l'étudiant qui ne figure pas dans les prérequis OBLIGATOIRES "
        "(ex : probabilités, Python) n'est qu'un conseil de révision, jamais un blocage.\n"
        "6. Le verdict et les listes sont DÉJÀ affichés à l'étudiant : n'écris QUE 2 à 3 phrases "
        "d'explication en français (pourquoi ce verdict, et quoi réviser en priorité). "
        "Pas de titres, pas de listes.\n\n"
        "RÉSULTATS DU CALCUL (source de vérité) :\n"
        f"- UE visée : {tool_results.get('target_ue') or 'non identifiée'}\n"
        f"- VERDICT : {verdict}\n"
        f"- UE déclarées validées : {fmt(tool_results.get('passed_ues', []))}\n"
        f"- Prérequis OBLIGATOIRES de l'UE : {fmt(tool_results.get('required', []))}\n"
        f"- Prérequis OBLIGATOIRES manquants (BLOQUANT) : {fmt(tool_results.get('missing_mandatory', []))}\n"
        f"- Ordre de suivi conseillé des UE manquantes : {fmt(tool_results.get('learning_path', []))}\n"
        f"- UE recommandées non validées (NON bloquant) : {fmt(tool_results.get('missing_recommended', []))}\n"
        f"- Compétences à réviser (NON bloquant) : {'; '.join(skills) if skills else 'aucune'}\n"
        f"- Dépendances circulaires : {', '.join(cycles) if cycles else 'aucune'}\n\n"
        f"EXTRAIT DU SYLLABUS (RAG) :\n{rag_context}"
    )


def build_structured_answer(tool_results: dict[str, Any]) -> str:
    """Partie factuelle de la réponse, rédigée par Python (jamais par le SLM)."""
    titles = tool_results.get("ue_titles", {})

    def label(codes: list[str]) -> str:
        return ", ".join(f"{c} ({titles[c]})" if c in titles else c for c in codes)

    status = tool_results.get("status", "")
    target = tool_results.get("target_ue")
    required = tool_results.get("required", [])
    missing = tool_results.get("missing_mandatory", [])
    path = tool_results.get("learning_path", [])
    cycles = tool_results.get("cycles", [])
    catalog_cycles = tool_results.get("catalog_cycles", [])

    verdict = STATUS_LABELS.get(status, "INDÉTERMINÉ")
    # Aucune UE validée déclarée : on ne peut pas conclure à un blocage, seulement à une condition.
    if status == "not_eligible" and not tool_results.get("passed_ues") and not cycles:
        verdict = "INSCRIPTION CONDITIONNÉE à la validation des prérequis obligatoires"

    header = f"Verdict : {verdict} pour {label([target]) if target else '?'}"
    if tool_results.get("responsable"):
        header += f"\nResponsable de l'UE : {tool_results['responsable']}"

    blocking = label(missing) if missing else "aucun prérequis obligatoire manquant"
    if len(path) > len(missing):
        blocking += f" (ordre de suivi : {' -> '.join(path)})"

    advice = []
    if tool_results.get("missing_recommended"):
        advice.append("UE recommandées : " + label(tool_results["missing_recommended"]))
    if tool_results.get("skills_to_review"):
        advice.append("à réviser : " + " ; ".join(tool_results["skills_to_review"]))

    all_cycles = cycles or catalog_cycles
    cycles_txt = (
        ", ".join(" -> ".join(c) for c in all_cycles)
        if all_cycles
        else "aucune dépendance circulaire détectée dans le catalogue"
    )

    return (
        f"{header}\n"
        f"Prérequis obligatoires de l'UE : {label(required) if required else 'aucun'}\n"
        f"Prérequis obligatoires manquants (bloquant) : {blocking}\n"
        f"Conseillé (non bloquant) : {' | '.join(advice) if advice else 'rien de particulier'}\n"
        f"Cycles de dépendances : {cycles_txt}"
    )


class AuditorAgentPlugin(BaseAgentPlugin):
    """Auditeur de cohérence pédagogique et de conformité des prérequis."""

    @property
    def name(self) -> str:
        return "auditor"

    @property
    def description(self) -> str:
        return (
            "Auditeur de cohérence pédagogique et de conformité des prérequis. "
            "Vérifie si un étudiant possède les prérequis nécessaires pour suivre une UE, "
            "détecte les dépendances manquantes et identifie les dépendances cycliques. "
            "À utiliser pour TOUTE question mentionnant des prérequis (officiels, obligatoires "
            "ou recommandés) d'une UE, même si elle demande aussi l'enseignant responsable de l'UE : "
            "'puis-je m'inscrire à', 'ai-je les prérequis', 'quels sont les prérequis de', "
            "'UE obligatoires avant', 'éligibilité', 'cycles de dépendances', "
            "'ordre dans lequel suivre les cours'."
        )

    def create_node(self) -> Callable[[AgentState], dict[str, Any]]:
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model_name = os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b")
        # num_gpu=0 force l'inférence sur CPU (contourne le crash GPU 0xc0000005 de llama-server)
        num_gpu = int(os.getenv("OLLAMA_NUM_GPU", "0"))
        llm = ChatOllama(
            base_url=ollama_url, model=model_name, temperature=0.1, num_predict=400, num_gpu=num_gpu
        )
        vector_store = None

        def node(state: AgentState) -> dict[str, Any]:
            nonlocal vector_store
            user_message = _last_user_message(list(state["messages"]))
            user_query = str(user_message.content)
            context_data = state.get("context_data") or {}

            # Étape 1 : extraction déterministe de l'UE cible
            target_ue = extract_ue_codes(user_query)["target_ue"]

            # Étape 2 : RAG ciblé (section Prérequis de l'UE, k = 1)
            relevant_docs: list[Document] = []
            if target_ue:
                try:
                    if vector_store is None:
                        vector_store = get_vector_store(reindex_if_empty=False)
                    relevant_docs = retrieve_prerequisite_chunk(vector_store, target_ue, user_query)
                except Exception:
                    relevant_docs = []
            rag_context = (
                "\n---\n".join(d.page_content for d in relevant_docs)
                if relevant_docs
                else "Aucun extrait de syllabus récupéré."
            )

            # Étape 3 : audit déterministe (UE validées éventuellement fournies par l'état)
            tool_results = process_domain_logic(
                user_query, relevant_docs, passed_ues=context_data.get("passed_ues")
            )

            # Étape 4 : reformulation par le SLM (ou repli déterministe)
            if tool_results.get("status") == "no_target":
                response_text = (
                    "Je n'ai pas identifié l'UE visée. Précisez son code (ex : SD_321) "
                    "et les UE que vous avez déjà validées."
                )
            elif tool_results.get("status") == "unknown_ue":
                response_text = format_domain_response(tool_results)
            else:
                system_prompt = build_system_prompt(self.name, tool_results, rag_context)
                structured = build_structured_answer(tool_results)
                try:
                    response = llm.invoke([SystemMessage(content=system_prompt), user_message])
                    explanation = sanitize_slm_explanation(str(response.content), tool_results)
                    response_text = f"{structured}\n\n{explanation}" if explanation else structured
                except Exception:
                    response_text = structured

            return {
                "messages": [AIMessage(content=f"[Agent {self.name}] {response_text}")],
                "current_agent": self.name,
                "context_data": {**context_data, "auditor": tool_results},
            }

        return node
