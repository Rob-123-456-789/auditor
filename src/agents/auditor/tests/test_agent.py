"""Tests hors-ligne de l'agent d'audit des prérequis."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.agents.auditor.agent import AuditorAgentPlugin
from src.agents.auditor.tools import (
    audit_student_eligibility,
    detect_prerequisite_cycles,
    extract_target_ue,
    parse_prerequisites,
    process_domain_logic,
)
from src.core.state import AgentState


def test_agent_plugin_contract():
    agent = AuditorAgentPlugin()
    assert agent.name == "auditor"
    assert agent.name == agent.name.lower()
    assert "prérequis" in agent.description.lower()
    assert callable(agent.create_node())


def test_parser_separates_mandatory_ues_from_recommendations():
    parsed = parse_prerequisites(
        "## 2. Prérequis Obligatoires\n"
        "- UE préalables recommandées : SD_212 et SD_211\n"
        "- Maîtrise de Pandas\n"
        "## 3. Compétences\n"
    )
    assert parsed["required_ues"] == []
    assert parsed["recommended_ues"] == ["SD_212", "SD_211"]
    assert parsed["required_skills"] == ["Maîtrise de Pandas"]


def test_eligibility_uses_only_required_ues_and_checks_invalid_input():
    audit = audit_student_eligibility(
        "sd_327",
        ["SD_321"],
        {
            "SD_327": ["SD_321", "SD_322"],
            "SD_321": ["TC_101"],
        },
    )
    assert audit["status"] == "ineligible"
    assert audit["missing_ues"] == ["SD_322", "TC_101"]

    with pytest.raises(ValueError, match="target_ue"):
        audit_student_eligibility("", [], {})


def test_target_extraction_handles_passed_course_before_target():
    query = "J'ai validé SD_212, puis-je suivre SD_321 ?"
    assert extract_target_ue(query) == "SD_321"


def test_cycle_detection_finds_cycles_and_ignores_acyclic_graphs():
    graph = {"SD_327": ["SD_321"], "SD_321": ["SD_327"], "TC_101": []}
    assert detect_prerequisite_cycles(graph) == [["SD_321", "SD_327", "SD_321"]]
    assert detect_prerequisite_cycles({"SD_327": ["SD_321"], "SD_321": []}) == []


def test_process_domain_logic_does_not_block_on_recommendations():
    doc = MagicMock()
    doc.metadata = {"code_ue": "SD_321"}
    doc.page_content = (
        "- **Responsable** : Dr. Simon Ouellet\n"
        "## 2. Prérequis Obligatoires\n"
        "- UE préalables recommandées : SD_212 et SD_211\n"
        "- Maîtrise de Scikit-Learn, Pandas et de la cross-validation\n"
    )
    result = process_domain_logic("Je veux suivre SD_321, je n'ai pas validé SD_212.", [doc])
    assert result["status"] == "skills_unverified"
    assert result["required_ues"] == []
    assert result["recommended_ues"] == ["SD_212", "SD_211"]
    assert result["missing_recommended_ues"] == ["SD_211", "SD_212"]
    assert result["responsables"] == ["Dr. Simon Ouellet"]


@patch("src.agents.auditor.agent.ChatOllama")
@patch("src.agents.auditor.agent.get_vector_store")
def test_agent_node_queries_prerequisites_and_adds_a_message(mock_get_vector_store, mock_chat):
    target_doc = MagicMock()
    target_doc.metadata = {"code_ue": "SD_327", "section_title": "2. Prérequis Obligatoires"}
    target_doc.page_content = (
        "## 2. Prérequis Obligatoires\n"
        "- UE préalables obligatoires : SD_321 et SD_322\n"
        "- Conteneurisation Docker\n"
    )
    prerequisite_doc = MagicMock()
    prerequisite_doc.metadata = {"code_ue": "SD_321", "section_title": "2. Prérequis Obligatoires"}
    prerequisite_doc.page_content = (
        "## 2. Prérequis Obligatoires\n- UE préalable recommandée : SD_212"
    )
    second_prerequisite_doc = MagicMock()
    second_prerequisite_doc.metadata = {
        "code_ue": "SD_322",
        "section_title": "2. Prérequis Obligatoires",
    }
    second_prerequisite_doc.page_content = "## 2. Prérequis Obligatoires\n- Aucune UE préalable"

    vector_store = MagicMock()
    vector_store.similarity_search.side_effect = [
        [target_doc],
        [prerequisite_doc],
        [second_prerequisite_doc],
    ]
    mock_get_vector_store.return_value = vector_store
    llm = MagicMock()
    llm.invoke.return_value = AIMessage(content="SD_322 reste à valider.")
    mock_chat.return_value = llm

    agent = AuditorAgentPlugin()
    node = agent.create_node()
    state: AgentState = {
        "messages": [
            HumanMessage(content="Puis-je suivre SD_327 ? J'ai validé SD_321."),
        ],
        "next_agent": None,
        "current_agent": None,
        "context_data": {},
    }

    result = node(state)

    assert result["current_agent"] == "auditor"
    assert result["messages"][0].content == "[auditor] SD_322 reste à valider."
    assert vector_store.similarity_search.call_args_list[0].kwargs == {
        "query": "Prérequis Obligatoires",
        "k": 1,
        "filter": {"code_ue": "SD_327"},
    }
    assert len(vector_store.similarity_search.call_args_list) == 3
