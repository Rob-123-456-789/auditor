"""Tests unitaires des outils déterministes de l'agent auditor (sans LLM ni réseau)."""

from pathlib import Path

import pytest

from ..tools import (
    audit_student_eligibility,
    build_prereq_graph,
    detect_prerequisite_cycles,
    extract_prerequisite_section,
    extract_ue_codes,
    format_domain_response,
    load_prerequisites_map,
    parse_prerequisites,
    process_domain_logic,
    topological_order,
    unmet_prerequisite_closure,
)

SYLLABUS_DIR = Path(__file__).resolve().parents[4] / "data" / "syllabus"


# ----------------------------- Parsing ------------------------------------ #
def test_parse_distinguishes_mandatory_recommended_and_skills():
    section = (
        "- UE préalable obligatoire : TC_101 - Mathématiques\n"
        "- UE préalables recommandées : SD_212 - Stats et SD_211 - BI\n"
        "- Maîtrise de Pandas\n"
    )
    parsed = parse_prerequisites(section)
    assert parsed["mandatory"] == ["TC_101"]
    assert parsed["recommended"] == ["SD_212", "SD_211"]
    assert parsed["skills"] == ["Maîtrise de Pandas"]


def test_parse_bare_ue_mention_is_not_blocking():
    parsed = parse_prerequisites("- TC_101 ou notions de bases de données\n")
    assert parsed["mandatory"] == []
    assert "TC_101" in parsed["recommended"]


def test_extract_prerequisite_section_stops_at_next_heading():
    md = "# T\n## 1. Intro\nx\n## 2. Prérequis Obligatoires\n- A\n\n## 3. Compétences\n- B\n"
    assert extract_prerequisite_section(md).strip() == "- A"


# ----------------------------- Graphes ------------------------------------ #
def test_detect_cycles_none_on_dag():
    assert detect_prerequisite_cycles({"C": ["B"], "B": ["A"], "A": []}) == []


def test_detect_cycles_finds_loop_once():
    graph = {"A": ["B"], "B": ["C"], "C": ["A"], "D": ["A"]}
    assert detect_prerequisite_cycles(graph) == [["A", "B", "C", "A"]]


def test_detect_self_loop():
    assert detect_prerequisite_cycles({"A": ["A"]}) == [["A", "A"]]


def test_topological_order_puts_prereqs_first():
    order = topological_order({"C": ["B", "A"], "B": ["A"], "A": []})
    assert order.index("A") < order.index("B") < order.index("C")


def test_topological_order_raises_on_cycle():
    with pytest.raises(ValueError):
        topological_order({"A": ["B"], "B": ["A"]})


def test_unmet_closure_is_transitive_and_stops_at_passed():
    graph = {"D": ["C"], "C": ["B"], "B": ["A"], "A": []}
    assert unmet_prerequisite_closure("D", [], graph) == ["A", "B", "C"]
    assert unmet_prerequisite_closure("D", ["B"], graph) == ["C"]


# ----------------------------- Audit -------------------------------------- #
def test_audit_not_eligible_lists_missing():
    graph = {"SD_327": ["SD_321", "SD_322"], "SD_321": [], "SD_322": []}
    res = audit_student_eligibility("SD_327", ["SD_321"], graph)
    assert res["status"] == "not_eligible"
    assert res["missing_mandatory"] == ["SD_322"]


def test_audit_recommended_is_not_blocking():
    res = audit_student_eligibility("SD_321", [], {"SD_321": []}, {"SD_321": ["SD_212", "SD_211"]})
    assert res["eligible"] is True
    assert res["status"] == "eligible_with_reservations"
    assert res["missing_recommended"] == ["SD_211", "SD_212"]


def test_audit_fully_eligible():
    res = audit_student_eligibility("B", ["A"], {"B": ["A"], "A": []})
    assert res["status"] == "eligible" and res["missing_mandatory"] == []


def test_audit_cycle_blocks():
    res = audit_student_eligibility("A", ["B"], {"A": ["B"], "B": ["A"]})
    assert res["status"] == "not_eligible" and res["cycles"]


def test_audit_unknown_ue():
    assert audit_student_eligibility("XX_999", [], {"A": []})["status"] == "unknown_ue"


# ----------------------------- Extraction NL ------------------------------ #
def test_extract_target_and_passed():
    q = "J'ai validé SD_321 mais pas SD_322, puis-je m'inscrire à SD_327 ?"
    res = extract_ue_codes(q)
    assert res["target_ue"] == "SD_327"
    assert res["passed_ues"] == ["SD_321"]
    assert res["declared_not_passed"] == ["SD_322"]


def test_extract_target_only():
    res = extract_ue_codes("Thomas veut s'inscrire au cours SD_321, est-ce possible ?")
    assert res == {"target_ue": "SD_321", "passed_ues": [], "declared_not_passed": []}


# ----------------------------- Données réelles ---------------------------- #
@pytest.fixture(scope="module")
def real_map():
    return load_prerequisites_map(str(SYLLABUS_DIR))


def test_real_catalogue_is_loaded(real_map):
    assert len(real_map) == 23
    assert real_map["SD_327"]["mandatory"] == ["SD_321", "SD_322"]
    assert real_map["SD_321"]["mandatory"] == []
    assert set(real_map["SD_321"]["recommended"]) == {"SD_212", "SD_211"}


def test_real_mandatory_graph_is_acyclic(real_map):
    graph = build_prereq_graph(real_map, include_recommended=True)
    assert detect_prerequisite_cycles(graph) == []
    topological_order(graph)  # ne doit pas lever


def test_thomas_scenario_sd_321(real_map):
    """Scénario du sujet : SD_321 n'a que des prérequis RECOMMANDÉS -> inscription possible."""
    q = "Thomas souhaite s'inscrire au cours SD_321 mais n'a pas validé les probabilités."
    res = process_domain_logic(q, [], prereqs_full=real_map)
    assert res["target_ue"] == "SD_321"
    assert res["status"] == "eligible_with_reservations"
    assert res["skills_to_review"]
    assert "POSSIBLE" in res["summary"]


def test_mlops_blocked_scenario(real_map):
    q = "J'ai validé SD_321, puis-je m'inscrire à SD_327 ?"
    res = process_domain_logic(q, [], prereqs_full=real_map)
    assert res["status"] == "not_eligible"
    assert res["missing_mandatory"] == ["SD_322"]
    assert "BLOQUÉE" in format_domain_response(res)


def test_no_target():
    assert process_domain_logic("Bonjour", [], prereqs_full={})["status"] == "no_target"
