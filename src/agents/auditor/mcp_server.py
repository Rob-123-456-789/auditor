"""Serveur MCP de l'auditeur, lançable avec le transport stdio."""

import json
import re
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from .tools import audit_student_eligibility, detect_prerequisite_cycles, parse_prerequisites

ROOT_DIR = Path(__file__).resolve().parents[3]
SYLLABUS_DIR = ROOT_DIR / "data" / "syllabus"
COURSE_CODE_PATTERN = re.compile(r"^[A-Z]{2,4}_\d{3}$")

mcp = FastMCP(
    "auditor",
    instructions="Outils déterministes d'audit des prérequis obligatoires et recommandés.",
)


def _read_syllabi() -> dict[str, str]:
    """Charge les syllabus locaux indexés par code UE."""
    syllabi: dict[str, str] = {}
    for path in SYLLABUS_DIR.glob("*.md"):
        match = re.search(r"([A-Z]{2,4}_\d{3})", path.stem, flags=re.IGNORECASE)
        if match:
            syllabi[match.group(1).upper()] = path.read_text(encoding="utf-8")
    return syllabi


def _build_prerequisites_map(syllabi: dict[str, str]) -> dict[str, list[str]]:
    return {code: parse_prerequisites(text)["required_ues"] for code, text in syllabi.items()}


@mcp.resource("syllabus://{code_ue}/prerequisites")
def get_prerequisites_resource(code_ue: str) -> str:
    """Expose en lecture seule les prérequis structurés d'une UE locale."""
    normalized_code = code_ue.strip().upper()
    if not COURSE_CODE_PATTERN.fullmatch(normalized_code):
        return f"Code UE invalide : {normalized_code}"

    syllabus = _read_syllabi().get(normalized_code)
    if syllabus is None:
        return f"Aucun syllabus trouvé pour {normalized_code}."
    return json.dumps(parse_prerequisites(syllabus), ensure_ascii=False, indent=2)


@mcp.tool()
def audit_ue_eligibility(target_ue: str, passed_ues: list[str]) -> dict[str, Any]:
    """Vérifie l'éligibilité en suivant les prérequis obligatoires des syllabus locaux."""
    normalized_target = target_ue.strip().upper()
    syllabi = _read_syllabi()
    if normalized_target not in syllabi:
        return {
            "target_ue": normalized_target,
            "status": "not_found",
            "message": f"Aucun syllabus trouvé pour {normalized_target}.",
        }
    return audit_student_eligibility(
        normalized_target,
        passed_ues,
        _build_prerequisites_map(syllabi),
    )


@mcp.tool()
def detect_syllabus_prerequisite_cycles() -> list[list[str]]:
    """Détecte les cycles dans le graphe complet des prérequis obligatoires locaux."""
    return detect_prerequisite_cycles(_build_prerequisites_map(_read_syllabi()))


if __name__ == "__main__":
    mcp.run(transport="stdio")
