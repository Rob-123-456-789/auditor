"""Outils déterministes d'audit des prérequis et dépendances entre UE."""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.tools import tool

COURSE_CODE_PATTERN = re.compile(r"\b[A-Z]{2,4}_\d{3}\b", re.IGNORECASE)
RECOMMENDATION_PATTERN = re.compile(r"\b(?:recommand\w*|conseill\w*)\b", re.IGNORECASE)
TARGET_INTENT_PATTERN = re.compile(
    r"\b(?:suivre|inscri\w*|éligib\w*|prérequis)\b.{0,60}?"
    r"\b([A-Z]{2,4}_\d{3})\b",
    re.IGNORECASE,
)


def extract_course_codes(text: str) -> list[str]:
    """Extrait les codes UE uniques d'un texte en conservant leur ordre d'apparition."""
    return list(dict.fromkeys(match.upper() for match in COURSE_CODE_PATTERN.findall(text)))


def extract_target_ue(query: str) -> str:
    """Identifie l'UE visée, même si une UE déjà validée est citée avant elle."""
    intent_match = TARGET_INTENT_PATTERN.search(query)
    if intent_match:
        return intent_match.group(1).upper()

    passed_ues, _ = _extract_passed_courses(query)
    remaining_codes = [code for code in extract_course_codes(query) if code not in set(passed_ues)]
    return remaining_codes[0] if remaining_codes else ""


def parse_prerequisites(document_text: str) -> dict[str, Any]:
    """Sépare les UE obligatoires, les recommandations et les compétences textuelles."""
    section = re.search(
        r"^##\s*2\.\s*Prérequis\b[^\r\n]*\r?\n(.*?)(?=^##\s|\Z)",
        document_text,
        flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    if not section:
        return {
            "required_ues": [],
            "recommended_ues": [],
            "required_skills": [],
            "recommended_skills": [],
            "source_text": "",
        }

    section_text = section.group(1).strip()
    required_ues: list[str] = []
    recommended_ues: list[str] = []
    required_skills: list[str] = []
    recommended_skills: list[str] = []

    for raw_line in section_text.splitlines():
        line = re.sub(r"^\s*[-*]\s*", "", raw_line).strip()
        if not line:
            continue

        codes = extract_course_codes(line)
        is_recommended = bool(RECOMMENDATION_PATTERN.search(line))
        if codes:
            destination = recommended_ues if is_recommended else required_ues
            destination.extend(code for code in codes if code not in destination)
        elif is_recommended:
            recommended_skills.append(line)
        else:
            required_skills.append(line)

    return {
        "required_ues": required_ues,
        "recommended_ues": recommended_ues,
        "required_skills": required_skills,
        "recommended_skills": recommended_skills,
        "source_text": section_text,
    }


def audit_student_eligibility(
    target_ue: str,
    passed_ues: list[str],
    prereqs_map: dict[str, list[str]],
) -> dict[str, Any]:
    """Compare les UE obligatoires d'une cible aux UE validées par l'étudiant."""
    target_ue = _require_nonempty_string(target_ue, "target_ue")
    passed_ues = _require_string_list(passed_ues, "passed_ues")
    validated_map = _require_prerequisite_map(prereqs_map)

    normalized_target = target_ue.strip().upper()
    normalized_map: dict[str, list[str]] = {}
    for course, prereqs in validated_map.items():
        normalized_course = _require_nonempty_string(course, "code UE")
        normalized_prereqs = _require_string_list(prereqs, f"prérequis de {normalized_course}")
        normalized_map[normalized_course.strip().upper()] = [
            code.strip().upper() for code in normalized_prereqs
        ]

    if normalized_target not in normalized_map:
        return {
            "target_ue": normalized_target,
            "status": "unknown_target",
            "required_ues": [],
            "passed_ues": sorted({code.strip().upper() for code in passed_ues}),
            "missing_ues": [],
        }

    passed = {code.strip().upper() for code in passed_ues}
    required: list[str] = []
    pending = list(normalized_map[normalized_target])
    while pending:
        prerequisite = pending.pop(0)
        if prerequisite in required:
            continue
        required.append(prerequisite)
        pending.extend(normalized_map.get(prerequisite, []))
    missing = sorted(set(required) - passed)
    return {
        "target_ue": normalized_target,
        "status": "ineligible" if missing else "eligible",
        "required_ues": required,
        "passed_ues": sorted(passed),
        "missing_ues": missing,
    }


def _require_nonempty_string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} doit être une chaîne de caractères.")
    if not value.strip():
        raise ValueError(f"{name} doit être non vide.")
    return value


def _require_string_list(value: object, name: str) -> list[str]:
    if not isinstance(value, list):
        raise TypeError(f"{name} doit être une liste de codes UE.")
    if not all(isinstance(item, str) for item in value):
        raise TypeError(f"Tous les éléments de {name} doivent être des chaînes.")
    return value


def _require_prerequisite_map(value: object) -> Mapping[object, object]:
    if not isinstance(value, Mapping):
        raise TypeError("prereqs_map doit associer des codes UE à des listes de prérequis.")
    return value


@tool
def audit_student_eligibility_tool(
    target_ue: str,
    passed_ues: list[str],
    prereqs_map: dict[str, list[str]],
) -> dict[str, Any]:
    """Vérifie les prérequis UE obligatoires sans traiter les recommandations comme des blocages."""
    return audit_student_eligibility(target_ue, passed_ues, prereqs_map)


def detect_prerequisite_cycles(graph: dict[str, list[str]]) -> list[list[str]]:
    """Détecte les cycles orientés dans le graphe UE avec un parcours DFS."""
    validated_graph = _require_prerequisite_map(graph)

    normalized_graph: dict[str, list[str]] = {}
    for course, dependencies in validated_graph.items():
        normalized_course = _require_nonempty_string(course, "code UE")
        normalized_dependencies = _require_string_list(
            dependencies, f"dépendances de {normalized_course}"
        )
        normalized_graph[normalized_course.strip().upper()] = [
            dependency.strip().upper() for dependency in normalized_dependencies
        ]

    colors: dict[str, int] = {}
    stack: list[str] = []
    cycles: dict[tuple[str, ...], list[str]] = {}

    def visit(course: str) -> None:
        colors[course] = 1
        stack.append(course)
        for dependency in normalized_graph.get(course, []):
            if colors.get(dependency, 0) == 0:
                visit(dependency)
            elif colors.get(dependency) == 1:
                cycle_start = stack.index(dependency)
                cycle = stack[cycle_start:] + [dependency]
                open_cycle = cycle[:-1]
                rotations = [
                    tuple(open_cycle[index:] + open_cycle[:index])
                    for index in range(len(open_cycle))
                ]
                canonical = min(rotations)
                cycles[canonical] = list(canonical) + [canonical[0]]
        stack.pop()
        colors[course] = 2

    for course in normalized_graph:
        if colors.get(course, 0) == 0:
            visit(course)
    return [cycles[key] for key in sorted(cycles)]


@tool
def detect_prerequisite_cycles_tool(graph: dict[str, list[str]]) -> list[list[str]]:
    """Recherche les boucles de dépendances circulaires entre les UE."""
    return detect_prerequisite_cycles(graph)


def _extract_passed_courses(query: str) -> tuple[list[str], bool]:
    """Récupère uniquement les codes UE associés à une validation explicitement déclarée."""
    passed: list[str] = []
    has_record = bool(
        re.search(r"\b(?:aucune?|pas de)\s+UE\b", query, flags=re.IGNORECASE)
        and re.search(r"\b(?:valid\w*|acquis\w*)", query, flags=re.IGNORECASE)
    )
    marker = re.compile(r"\b(?:valid\w*|acquis\w*|réussi\w*|obtenu\w*)\b", re.IGNORECASE)
    for match in marker.finditer(query):
        prefix = query[max(0, match.start() - 35) : match.start()]
        if re.search(r"\b(?:pas|aucun|aucune|jamais)\b", prefix, flags=re.IGNORECASE):
            continue
        has_record = True
        following = query[match.end() :]
        following = re.split(
            r"[.!?;]|\b(?:mais|je veux|je souhaite|je voudrais|puis-je|"
            r"peux-je|je peux|pour suivre|m'inscrire)\b",
            following,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        passed.extend(extract_course_codes(following))
    return list(dict.fromkeys(passed)), has_record


def process_domain_logic(
    query: str,
    retrieved_docs: Sequence[Any],
    prereqs_map: dict[str, list[str]] | None = None,
    graph_complete: bool = True,
) -> dict[str, Any]:
    """Construit l'audit déterministe à partir des passages ciblés et de la question."""
    target_ue = extract_target_ue(query)
    passed_ues, student_record_provided = _extract_passed_courses(query)

    if not target_ue:
        return {
            "status": "target_required",
            "target_ue": "",
            "documents_analyzed": 0,
            "summary": "Précise le code de l'UE à auditer (par exemple SD_321).",
        }
    if not retrieved_docs:
        return {
            "status": "not_found",
            "target_ue": target_ue,
            "documents_analyzed": 0,
            "summary": f"Aucun extrait de syllabus trouvé pour {target_ue}.",
        }

    docs_by_course: dict[str, Any] = {}
    for document in retrieved_docs:
        metadata = getattr(document, "metadata", {})
        course = str(metadata.get("code_ue", target_ue)).strip().upper()
        docs_by_course.setdefault(course, document)

    parsed_by_course = {
        course: parse_prerequisites(str(document.page_content))
        for course, document in docs_by_course.items()
    }
    target_details = parsed_by_course.get(target_ue)
    if target_details is None:
        target_details = parse_prerequisites(str(retrieved_docs[0].page_content))

    required_map = dict(prereqs_map or {})
    for course, details in parsed_by_course.items():
        required_map.setdefault(course, details["required_ues"])
    required_map.setdefault(target_ue, target_details["required_ues"])

    audit = audit_student_eligibility(target_ue, passed_ues, required_map)
    cycles = detect_prerequisite_cycles(required_map)
    unresolved = sorted(
        {
            dependency
            for dependencies in required_map.values()
            for dependency in dependencies
            if dependency not in required_map
        }
    )
    responsables = list(
        dict.fromkeys(
            re.sub(r"\s*\([^)]*@[^)]*\)", "", match).strip()
            for document in retrieved_docs
            for match in re.findall(
                r"\*\*Responsable\*\*\s*:\s*([^\r\n]+)",
                str(document.page_content),
                flags=re.IGNORECASE,
            )
            if re.sub(r"\s*\([^)]*@[^)]*\)", "", match).strip()
        )
    )

    if audit["status"] == "unknown_target":
        status = "unknown_target"
        summary = f"Les prérequis de {target_ue} n'ont pas pu être déterminés."
    elif cycles:
        status = "cycle_detected"
        summary = f"Le graphe des prérequis contient un cycle : {' -> '.join(cycles[0])}."
    elif audit["missing_ues"]:
        status = "ineligible" if student_record_provided else "student_record_needed"
        if student_record_provided:
            summary = (
                f"Inscription à {target_ue} bloquée : UE obligatoire(s) manquante(s) "
                f"{', '.join(audit['missing_ues'])}."
            )
        else:
            summary = (
                f"{target_ue} exige {', '.join(audit['missing_ues'])}. "
                "Les UE déjà validées par l'étudiant ne sont pas précisées."
            )
    elif not graph_complete:
        status = "graph_incomplete"
        summary = (
            f"Les UE obligatoires directes de {target_ue} sont connues, mais la chaîne "
            "complète des dépendances n'a pas pu être vérifiée."
        )
    elif target_details["required_skills"]:
        status = "skills_unverified"
        summary = (
            f"Aucune UE obligatoire manquante n'est identifiée pour {target_ue}, "
            "mais des compétences préalables restent à vérifier."
        )
    else:
        status = "eligible"
        summary = f"Aucune UE obligatoire manquante n'est identifiée pour {target_ue}."

    return {
        "status": status,
        "target_ue": target_ue,
        "documents_analyzed": len(retrieved_docs),
        "required_ues": target_details["required_ues"],
        "missing_ues": audit["missing_ues"],
        "recommended_ues": target_details["recommended_ues"],
        "missing_recommended_ues": sorted(
            set(target_details["recommended_ues"]) - set(audit["passed_ues"])
        ),
        "required_skills": target_details["required_skills"],
        "recommended_skills": target_details["recommended_skills"],
        "passed_ues": audit["passed_ues"],
        "cycles": cycles,
        "unresolved_ues": unresolved,
        "graph_complete": graph_complete and not unresolved,
        "responsables": responsables,
        "source_text": target_details["source_text"],
        "summary": summary,
    }


def format_domain_response(tool_results: dict[str, Any]) -> str:
    """Formate un résultat déterministe si le modèle local est indisponible."""
    status = tool_results.get("status", "unknown")
    summary = str(tool_results.get("summary", "L'audit n'a pas abouti."))
    if status == "not_found":
        return summary + " Vérifie le code UE demandé."
    if status == "target_required":
        return summary

    details: list[str] = []
    required = tool_results.get("required_ues", [])
    recommended = tool_results.get("recommended_ues", [])
    skills = tool_results.get("required_skills", [])
    if required:
        details.append(f"UE obligatoires : {', '.join(required)}.")
    if recommended:
        details.append(f"UE recommandées (non bloquantes) : {', '.join(recommended)}.")
    if skills:
        details.append("Compétences à vérifier : " + "; ".join(skills))
    if tool_results.get("responsables"):
        details.append("Responsable(s) : " + ", ".join(tool_results["responsables"]) + ".")
    if tool_results.get("unresolved_ues"):
        details.append(
            "Prérequis non documentés : " + ", ".join(tool_results["unresolved_ues"]) + "."
        )
    return " ".join([summary, *details])
