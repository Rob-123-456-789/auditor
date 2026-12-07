"""Outils Python déterministes de l'agent `auditor`.

Toute la logique (parsing, graphe, ensembles, cycles, tri topologique) est
exécutée ici en pur Python. Le SLM ne fait que reformuler ces résultats.

Distinction clé (cf. sujet) :
- prérequis OBLIGATOIRE  -> bloquant administrativement
- prérequis RECOMMANDÉ   -> conseillé, non bloquant
- compétence en texte libre -> simple recommandation de révision
"""

import os
import re
from collections import deque
from pathlib import Path
from typing import Any

SYLLABUS_DATA_DIRECTORY = os.getenv("SYLLABUS_DATA_DIRECTORY", "./data/syllabus")

UE_CODE_RE = re.compile(r"\b([A-Z]{2,4}_\d{3})\b")
_CODE_UE_HEADER_RE = re.compile(r"\*\*Code UE\*\*\s*:\s*([A-Z0-9_-]+)")
_PREREQ_SECTION_RE = re.compile(
    r"^##\s*\d*\.?\s*Prérequis[^\n]*\n(.*?)(?=^##\s|\Z)", re.MULTILINE | re.DOTALL
)
_UE_PREREQ_LINE_RE = re.compile(
    r"UE\s+préalables?\s+(obligatoires?|recommandées?)\s*:", re.IGNORECASE
)

PrereqEntry = dict[str, list[str]]  # {"mandatory": [...], "recommended": [...], "skills": [...]}


# --------------------------------------------------------------------------- #
# 1. Parsing des syllabus
# --------------------------------------------------------------------------- #
def parse_prerequisites(section_text: str) -> PrereqEntry:
    """Classe chaque puce de la section « Prérequis » en obligatoire / recommandé / compétence."""
    result: PrereqEntry = {"mandatory": [], "recommended": [], "skills": []}

    for raw_line in section_text.splitlines():
        line = raw_line.strip()
        if not line.startswith(("-", "*")):
            continue
        line = line.lstrip("-* ").strip()
        if not line:
            continue

        kind_match = _UE_PREREQ_LINE_RE.search(line)
        codes = UE_CODE_RE.findall(line)

        if kind_match:
            bucket = (
                "mandatory"
                if kind_match.group(1).lower().startswith("obligatoire")
                else "recommended"
            )
            result[bucket].extend(c for c in codes if c not in result[bucket])
        elif codes:
            # Mention d'UE sans mot-clé « obligatoire » (ex: « TC_101 ou notions de ... ») :
            # par prudence on ne la considère PAS comme bloquante.
            result["recommended"].extend(c for c in codes if c not in result["recommended"])
            result["skills"].append(line)
        else:
            result["skills"].append(line)

    return result


def extract_prerequisite_section(markdown: str) -> str:
    """Retourne le texte de la section « ## 2. Prérequis ... » (vide si absente)."""
    match = _PREREQ_SECTION_RE.search(markdown)
    return match.group(1) if match else ""


def load_prerequisites_map(directory_path: str = SYLLABUS_DATA_DIRECTORY) -> dict[str, PrereqEntry]:
    """Construit {code_ue: {mandatory, recommended, skills}} à partir de tous les syllabus."""
    path = Path(directory_path)
    if not path.exists():
        raise FileNotFoundError(f"Dossier de syllabus introuvable : {directory_path}")

    prereqs: dict[str, PrereqEntry] = {}
    for file_path in sorted(path.glob("*.md")):
        content = file_path.read_text(encoding="utf-8")
        code_match = _CODE_UE_HEADER_RE.search(content)
        if not code_match:
            continue
        prereqs[code_match.group(1)] = parse_prerequisites(extract_prerequisite_section(content))
    return prereqs


_TITLE_RE = re.compile(r"^#\s*Syllabus\s*:\s*(.+)$", re.MULTILINE)
_RESPONSABLE_RE = re.compile(r"\*\*Responsable\*\*\s*:\s*([^(\n\r]+)")


def load_ue_catalog(directory_path: str = SYLLABUS_DATA_DIRECTORY) -> dict[str, dict[str, str]]:
    """Construit {code_ue: {"title": ..., "responsable": ...}} à partir des en-têtes de syllabus."""
    catalog: dict[str, dict[str, str]] = {}
    for file_path in sorted(Path(directory_path).glob("*.md")):
        content = file_path.read_text(encoding="utf-8")
        code_match = _CODE_UE_HEADER_RE.search(content)
        if not code_match:
            continue
        title = _TITLE_RE.search(content)
        resp = _RESPONSABLE_RE.search(content)
        catalog[code_match.group(1)] = {
            "title": title.group(1).strip() if title else "",
            "responsable": resp.group(1).strip() if resp else "",
        }
    return catalog


def build_prereq_graph(
    prereqs_map: dict[str, PrereqEntry], include_recommended: bool = False
) -> dict[str, list[str]]:
    """Graphe orienté UE -> [prérequis]. Par défaut, uniquement les arêtes obligatoires."""
    graph: dict[str, list[str]] = {}
    for ue, entry in prereqs_map.items():
        deps = list(entry.get("mandatory", []))
        if include_recommended:
            deps += [c for c in entry.get("recommended", []) if c not in deps]
        graph[ue] = deps
        for dep in deps:
            graph.setdefault(dep, [])
    return graph


# --------------------------------------------------------------------------- #
# 2. Algorithmes de graphe
# --------------------------------------------------------------------------- #
def detect_prerequisite_cycles(graph: dict[str, list[str]]) -> list[list[str]]:
    """Détecte les boucles de dépendances circulaires via un parcours DFS tricolore.

    Retourne la liste des cycles, chacun sous la forme [A, B, ..., A], sans doublon
    (un même cycle n'est rapporté qu'une fois quel que soit son point d'entrée).
    """
    WHITE, GREY, BLACK = 0, 1, 2
    nodes = set(graph) | {d for deps in graph.values() for d in deps}
    color = dict.fromkeys(nodes, WHITE)
    stack: list[str] = []
    cycles: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    def dfs(node: str) -> None:
        color[node] = GREY
        stack.append(node)
        for dep in graph.get(node, []):
            if color[dep] == GREY:
                cycle = stack[stack.index(dep) :]
                # Normalisation : rotation qui commence par le plus petit code
                i = cycle.index(min(cycle))
                key = tuple(cycle[i:] + cycle[:i])
                if key not in seen:
                    seen.add(key)
                    cycles.append([*key, key[0]])
            elif color[dep] == WHITE:
                dfs(dep)
        stack.pop()
        color[node] = BLACK

    for node in sorted(nodes):
        if color[node] == WHITE:
            dfs(node)
    return cycles


def topological_order(graph: dict[str, list[str]]) -> list[str]:
    """Tri topologique (Kahn) : les prérequis apparaissent AVANT les UE qui en dépendent.

    Lève ValueError si le graphe contient un cycle.
    """
    nodes = set(graph) | {d for deps in graph.values() for d in deps}
    # in_degree[u] = nombre de prérequis de u non encore placés
    in_degree = {n: len(set(graph.get(n, []))) for n in nodes}
    dependents: dict[str, list[str]] = {n: [] for n in nodes}
    for ue, deps in graph.items():
        for dep in set(deps):
            dependents[dep].append(ue)

    queue = deque(sorted(n for n, d in in_degree.items() if d == 0))
    order: list[str] = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for nxt in sorted(dependents[node]):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(nodes):
        raise ValueError("Le graphe des prérequis contient au moins un cycle.")
    return order


def unmet_prerequisite_closure(
    target_ue: str, passed_ues: list[str], graph: dict[str, list[str]]
) -> list[str]:
    """Toutes les UE non validées à suivre (directement ou transitivement) avant `target_ue`.

    Le parcours s'arrête sur une UE déjà validée (ses propres prérequis sont réputés acquis).
    Résultat ordonné topologiquement (ordre de suivi conseillé).
    """
    passed = set(passed_ues)
    to_take: set[str] = set()
    pile = [d for d in graph.get(target_ue, []) if d not in passed]
    while pile:
        ue = pile.pop()
        if ue in to_take:
            continue
        to_take.add(ue)
        pile.extend(d for d in graph.get(ue, []) if d not in passed and d not in to_take)

    sub_graph = {ue: [d for d in graph.get(ue, []) if d in to_take] for ue in to_take}
    try:
        return topological_order(sub_graph)
    except ValueError:
        return sorted(to_take)


# --------------------------------------------------------------------------- #
# 3. Audit d'éligibilité
# --------------------------------------------------------------------------- #
def audit_student_eligibility(
    target_ue: str,
    passed_ues: list[str],
    prereqs_map: dict[str, list[str]],
    recommended_map: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Vérifie la couverture des prérequis obligatoires et liste les matières manquantes.

    Args:
        target_ue: UE visée (ex: "SD_321").
        passed_ues: UE déjà validées par l'étudiant.
        prereqs_map: graphe des prérequis OBLIGATOIRES {ue: [prérequis]}.
        recommended_map: graphe des prérequis RECOMMANDÉS (non bloquants), optionnel.

    Returns:
        status: "eligible" | "eligible_with_reservations" | "not_eligible" | "unknown_ue"
    """
    recommended_map = recommended_map or {}
    passed = set(passed_ues)

    if target_ue not in prereqs_map and target_ue not in recommended_map:
        return {
            "target_ue": target_ue,
            "status": "unknown_ue",
            "eligible": False,
            "required": [],
            "missing_mandatory": [],
            "learning_path": [],
            "recommended": [],
            "missing_recommended": [],
            "cycles": [],
        }

    required = list(prereqs_map.get(target_ue, []))
    recommended = list(recommended_map.get(target_ue, []))
    missing_mandatory = sorted(set(required) - passed)  # manquants = requis - acquis
    missing_recommended = sorted(set(recommended) - passed - set(required))

    cycles = [c for c in detect_prerequisite_cycles(prereqs_map) if target_ue in c]
    learning_path = unmet_prerequisite_closure(target_ue, passed_ues, prereqs_map)

    if missing_mandatory or cycles:
        status = "not_eligible"
    elif missing_recommended:
        status = "eligible_with_reservations"
    else:
        status = "eligible"

    return {
        "target_ue": target_ue,
        "status": status,
        "eligible": status != "not_eligible",
        "required": required,
        "missing_mandatory": missing_mandatory,
        "learning_path": learning_path,
        "recommended": recommended,
        "missing_recommended": missing_recommended,
        "cycles": cycles,
    }


# --------------------------------------------------------------------------- #
# 4. Extraction depuis la question en langage naturel
# --------------------------------------------------------------------------- #
_PASSED_KW = re.compile(r"(validé|obtenu|réussi|acquis|déjà\s+(fait|suivi|eu))", re.IGNORECASE)
_NEGATION = re.compile(r"\b(pas|jamais|non|n'ai|n’ai)\b", re.IGNORECASE)
_TARGET_KW = re.compile(r"(inscri|suivre|accéder|prendre|intégrer|entrer)", re.IGNORECASE)


def extract_ue_codes(query: str) -> dict[str, Any]:
    """Repère dans la question l'UE visée et les UE déclarées validées (heuristique regex).

    Une UE est « validée » si elle est précédée (dans la même proposition) d'un verbe
    de validation non nié. L'UE visée est la première UE introduite par un verbe
    d'inscription, sinon la première UE non validée mentionnée.
    """
    target: str | None = None
    passed: list[str] = []
    not_passed: list[str] = []
    candidates: list[str] = []

    prev_was_validation = False
    prev_end = 0
    for match in UE_CODE_RE.finditer(query):
        code = match.group(1)
        # Contexte = début de la proposition courante (depuis la dernière ponctuation / « mais »)
        context = re.split(r"[.;:!?,]|\bmais\b|\bet je\b", query[: match.start()])[-1]
        between = query[prev_end : match.start()]
        prev_end = match.end()
        # « validé A mais pas B » / « validé A et B » : le verbe de validation se propage
        inherits = prev_was_validation and not _TARGET_KW.search(between) and len(between) < 25
        if _PASSED_KW.search(context) or inherits:
            prev_was_validation = True
            (
                not_passed if _NEGATION.search(context if not inherits else between) else passed
            ).append(code)
            continue
        prev_was_validation = False
        if target is None and _TARGET_KW.search(context):
            target = code
        else:
            candidates.append(code)

    if target is None:
        pool = [c for c in candidates if c not in passed] or not_passed
        target = pool[0] if pool else None

    dedup = lambda xs: list(dict.fromkeys(xs))
    return {
        "target_ue": target,
        "passed_ues": dedup(c for c in passed if c != target),
        "declared_not_passed": dedup(not_passed),
    }


# --------------------------------------------------------------------------- #
# 5. Point d'entrée appelé par le nœud LangGraph
# --------------------------------------------------------------------------- #
_PREREQS_CACHE: dict[str, dict[str, PrereqEntry]] = {}
_CATALOG_CACHE: dict[str, dict[str, dict[str, str]]] = {}


def _get_prereqs_map(directory_path: str) -> dict[str, PrereqEntry]:
    if directory_path not in _PREREQS_CACHE:
        _PREREQS_CACHE[directory_path] = load_prerequisites_map(directory_path)
    return _PREREQS_CACHE[directory_path]


def _get_catalog(directory_path: str) -> dict[str, dict[str, str]]:
    if directory_path not in _CATALOG_CACHE:
        try:
            _CATALOG_CACHE[directory_path] = load_ue_catalog(directory_path)
        except OSError:
            _CATALOG_CACHE[directory_path] = {}
    return _CATALOG_CACHE[directory_path]


def process_domain_logic(
    query: str,
    retrieved_docs: list[Any],
    prereqs_full: dict[str, PrereqEntry] | None = None,
    passed_ues: list[str] | None = None,
    catalog: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Pipeline déterministe complet : extraction -> graphe -> audit."""
    if prereqs_full is None:
        try:
            prereqs_full = _get_prereqs_map(SYLLABUS_DATA_DIRECTORY)
        except FileNotFoundError:
            prereqs_full = {}
    if catalog is None:
        catalog = _get_catalog(SYLLABUS_DATA_DIRECTORY)

    # Les chunks RAG complètent/écrasent la carte (source de vérité récupérée).
    for doc in retrieved_docs:
        code = getattr(doc, "metadata", {}).get("code_ue")
        text = getattr(doc, "page_content", "")
        if code and "Prérequis" in text:
            prereqs_full = {**prereqs_full, code: parse_prerequisites(text)}

    extracted = extract_ue_codes(query)
    target = extracted["target_ue"]
    passed = passed_ues if passed_ues is not None else extracted["passed_ues"]

    if not target:
        return {
            "status": "no_target",
            "summary": "Aucune UE cible (ex: SD_321) n'a été identifiée dans la question.",
            "documents_analyzed": len(retrieved_docs),
        }

    mandatory_graph = build_prereq_graph(prereqs_full)
    recommended_map = {ue: e.get("recommended", []) for ue, e in prereqs_full.items()}
    audit = audit_student_eligibility(target, passed, mandatory_graph, recommended_map)
    audit["skills_to_review"] = prereqs_full.get(target, {}).get("skills", [])
    audit["passed_ues"] = passed
    # Contrôle global des cycles sur tout le catalogue (arêtes obligatoires + recommandées)
    audit["catalog_cycles"] = detect_prerequisite_cycles(
        build_prereq_graph(prereqs_full, include_recommended=True)
    )
    involved = {target, *audit["required"], *audit["recommended"], *audit["learning_path"]}
    audit["ue_titles"] = {
        c: catalog[c]["title"] for c in involved if c in catalog and catalog[c]["title"]
    }
    audit["responsable"] = catalog.get(target, {}).get("responsable", "")
    audit["documents_analyzed"] = len(retrieved_docs)
    audit["summary"] = format_domain_response(audit)
    return audit


def format_domain_response(tool_results: dict[str, Any]) -> str:
    """Réponse déterministe de secours (si le SLM est indisponible)."""
    status = tool_results.get("status")
    if status in (None, "no_target") or "target_ue" not in tool_results:
        return str(tool_results.get("summary", "Aucune UE cible identifiée."))

    ue = tool_results["target_ue"]
    if status == "unknown_ue":
        return f"L'UE {ue} est introuvable dans le catalogue des syllabus."

    lines = []
    if status == "not_eligible":
        lines.append(f"Inscription à {ue} BLOQUÉE.")
        if tool_results.get("missing_mandatory"):
            lines.append(
                "Prérequis obligatoires manquants : "
                + ", ".join(tool_results["missing_mandatory"])
                + "."
            )
        if len(tool_results.get("learning_path", [])) > len(
            tool_results.get("missing_mandatory", [])
        ):
            lines.append(
                "Ordre de suivi conseillé : " + " -> ".join(tool_results["learning_path"]) + "."
            )
        for cycle in tool_results.get("cycles", []):
            lines.append("Dépendance circulaire détectée : " + " -> ".join(cycle) + ".")
    elif status == "eligible_with_reservations":
        lines.append(f"Inscription à {ue} POSSIBLE (aucun prérequis obligatoire manquant).")
        lines.append(
            "UE recommandées non validées (non bloquant) : "
            + ", ".join(tool_results["missing_recommended"])
            + "."
        )
    else:
        lines.append(
            f"Inscription à {ue} POSSIBLE : tous les prérequis obligatoires sont couverts."
        )

    skills = tool_results.get("skills_to_review") or []
    if skills:
        lines.append("Recommandations de révision : " + " ; ".join(skills) + ".")
    return " ".join(lines)
