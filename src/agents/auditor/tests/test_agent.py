"""Tests du nœud LangGraph de l'agent auditor (LLM et ChromaDB mockés, aucun réseau)."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from ..agent import (
    AuditorAgentPlugin,
    build_system_prompt,
    retrieve_prerequisite_chunk,
    sanitize_slm_explanation,
)

SD_321_CHUNK = Document(
    page_content=(
        "## 2. Prérequis Obligatoires\n"
        "- UE préalables recommandées : SD_212 - Modélisation Statistique et SD_211 - Outils\n"
        "- Maîtrise de Scikit-Learn, Pandas et de la cross-validation"
    ),
    metadata={"code_ue": "SD_321", "section_title": "2. Prérequis Obligatoires"},
)


@pytest.fixture
def agent():
    return AuditorAgentPlugin()


def _run(agent, query, llm_side_effect=None, docs=None, context_data=None):
    store = MagicMock()
    store.similarity_search.return_value = docs if docs is not None else []
    llm = MagicMock()
    if llm_side_effect:
        llm.invoke.side_effect = llm_side_effect
    else:
        llm.invoke.return_value = AIMessage(content="Verdict : réponse du SLM")
    with (
        patch("src.agents.auditor.agent.ChatOllama", return_value=llm),
        patch("src.agents.auditor.agent.get_vector_store", return_value=store),
    ):
        node = agent.create_node()
        state = {"messages": [HumanMessage(content=query)], "context_data": context_data or {}}
        return node(state), llm, store


def test_plugin_contract(agent):
    assert agent.name == "auditor"
    assert "prérequis" in agent.description
    assert callable(agent.create_node())


def test_rag_uses_code_ue_filter_and_k1():
    store = MagicMock()
    store.similarity_search.return_value = [SD_321_CHUNK]
    docs = retrieve_prerequisite_chunk(store, "SD_321", "question")
    assert docs == [SD_321_CHUNK]
    kwargs = store.similarity_search.call_args.kwargs
    assert kwargs["k"] == 1
    assert {"code_ue": "SD_321"} in kwargs["filter"]["$and"]


def test_rag_falls_back_to_code_ue_only():
    store = MagicMock()
    store.similarity_search.side_effect = [[], [SD_321_CHUNK]]
    assert retrieve_prerequisite_chunk(store, "SD_321", "q") == [SD_321_CHUNK]
    assert store.similarity_search.call_args.kwargs["filter"] == {"code_ue": "SD_321"}


def test_node_thomas_scenario_prompt_is_non_blocking(agent):
    result, llm, _ = _run(
        agent, "Thomas veut s'inscrire à SD_321, est-ce possible ?", docs=[SD_321_CHUNK]
    )
    msg = result["messages"][0]
    assert msg.content.startswith("[Agent auditor]")
    assert result["current_agent"] == "auditor"
    assert result["context_data"]["auditor"]["status"] == "eligible_with_reservations"
    system_prompt = llm.invoke.call_args.args[0][0].content
    assert "INSCRIPTION POSSIBLE" in system_prompt
    assert "(BLOQUANT) : aucune" in system_prompt


def test_node_blocked_scenario(agent):
    result, llm, _ = _run(agent, "J'ai validé SD_321, puis-je m'inscrire à SD_327 ?")
    audit = result["context_data"]["auditor"]
    assert audit["status"] == "not_eligible"
    assert audit["missing_mandatory"] == ["SD_322"]
    assert "INSCRIPTION BLOQUÉE" in llm.invoke.call_args.args[0][0].content


def test_node_passed_ues_from_state(agent):
    result, _, _ = _run(
        agent, "Puis-je m'inscrire à SD_327 ?", context_data={"passed_ues": ["SD_321", "SD_322"]}
    )
    assert result["context_data"]["auditor"]["status"] == "eligible"


def test_node_fallback_when_llm_down(agent):
    result, _, _ = _run(
        agent,
        "J'ai validé SD_321, puis-je m'inscrire à SD_327 ?",
        llm_side_effect=ConnectionError("down"),
    )
    content = result["messages"][0].content
    assert "BLOQUÉE" in content and "SD_322" in content


def test_no_declared_ue_gives_conditional_verdict(agent):
    result, _, _ = _run(
        agent, "Quels sont les prérequis de SD_327 ?", llm_side_effect=ConnectionError("x")
    )
    content = result["messages"][0].content
    assert "CONDITIONNÉE" in content and "BLOQUÉE" not in content
    assert "SD_321" in content and "SD_322" in content


def test_answer_contains_titles_responsable_and_cycles(agent):
    result, _, _ = _run(agent, "Prérequis de SD_212 ?", llm_side_effect=ConnectionError("x"))
    content = result["messages"][0].content
    assert "TC_101 (Mathématiques" in content
    assert "Responsable de l'UE" in content
    assert "Cycles de dépendances" in content


def test_node_without_target_does_not_call_llm(agent):
    result, llm, _ = _run(agent, "Bonjour, j'ai une question")
    llm.invoke.assert_not_called()
    assert "code" in result["messages"][0].content


def test_system_prompt_separates_blocking_and_advice():
    prompt = build_system_prompt(
        "auditor",
        {"target_ue": "X", "status": "eligible_with_reservations", "missing_recommended": ["Y"]},
        "ctx",
    )
    assert "NON bloquant) : Y" in prompt
    assert "ne le contredis JAMAIS" in prompt


def test_verdict_is_written_by_python_even_if_slm_is_wrong(agent):
    """Même si le SLM affirme un blocage, la partie factuelle reste celle calculée par Python."""
    result, _, _ = _run(
        agent,
        "Thomas veut s'inscrire à SD_321, est-ce possible ?",
        docs=[SD_321_CHUNK],
        llm_side_effect=[AIMessage(content="Bloquant : probabilités.")],
    )
    content = result["messages"][0].content
    assert content.startswith("[Agent auditor] Verdict : INSCRIPTION POSSIBLE")
    assert "(bloquant) : aucun prérequis obligatoire manquant" in content


def test_unknown_ue_does_not_call_llm(agent):
    result, llm, _ = _run(agent, "Puis-je m'inscrire à XX_999 ?")
    llm.invoke.assert_not_called()
    assert "introuvable" in result["messages"][0].content


CT08_SLM_TEXT = (
    "Un étudiant sans aucune base en algèbre linéaire ni en probabilités ne peut pas suivre "
    "l'UE SD_212, car ces compétences sont prérequis obligatoires manquants. "
    "Il devrait réviser ces compétences en priorité."
)


def test_sanitize_drops_blocking_sentence_not_citing_missing_ue():
    results = {"status": "not_eligible", "passed_ues": [], "missing_mandatory": ["TC_101"]}
    cleaned = sanitize_slm_explanation(CT08_SLM_TEXT, results)
    assert "ne peut pas" not in cleaned
    assert "réviser ces compétences" in cleaned


def test_sanitize_keeps_blocking_sentence_citing_missing_ue():
    text = "Vous ne pouvez pas suivre SD_212 sans avoir validé TC_101. Révisez les probabilités."
    results = {"status": "not_eligible", "passed_ues": [], "missing_mandatory": ["TC_101"]}
    assert sanitize_slm_explanation(text, results) == text


def test_sanitize_keeps_non_blocking_wording_when_eligible():
    text = "Aucun prérequis n'est bloquant. Les recommandations sont non bloquantes."
    assert sanitize_slm_explanation(text, {"status": "eligible_with_reservations"}) == text


def test_sanitize_leaves_hard_block_untouched():
    text = "L'inscription est bloquée : il manque SD_322."
    results = {"status": "not_eligible", "passed_ues": ["SD_321"], "missing_mandatory": ["SD_322"]}
    assert sanitize_slm_explanation(text, results) == text


def test_node_ct08_contradiction_is_removed(agent):
    result, _, _ = _run(
        agent,
        "Un étudiant sans base en algèbre linéaire ni en probabilités peut-il suivre SD_212 ?",
        llm_side_effect=[AIMessage(content=CT08_SLM_TEXT)],
    )
    content = result["messages"][0].content
    assert "CONDITIONNÉE" in content
    assert "ne peut pas" not in content
