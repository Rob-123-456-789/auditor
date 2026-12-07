"""Validation hors-ligne des outils et de la ressource MCP de l'auditeur."""

import asyncio
import json

from src.agents.auditor.mcp_server import (
    audit_ue_eligibility,
    detect_syllabus_prerequisite_cycles,
    get_prerequisites_resource,
    mcp,
)


def test_auditor_mcp_registers_with_server_metadata():
    assert mcp.name == "auditor"
    assert "prérequis" in mcp.instructions.lower()


def test_mcp_registers_typed_tools_and_resource_template():
    tools = asyncio.run(mcp.list_tools())
    resources = asyncio.run(mcp.list_resource_templates())

    assert {tool.name for tool in tools} == {
        "audit_ue_eligibility",
        "detect_syllabus_prerequisite_cycles",
    }
    assert [resource.uriTemplate for resource in resources] == [
        "syllabus://{code_ue}/prerequisites"
    ]


def test_mcp_eligibility_tool_uses_mandatory_transitive_requirements():
    result = audit_ue_eligibility("SD_327", ["SD_321"])
    assert result["status"] == "ineligible"
    assert "SD_322" in result["missing_ues"]


def test_mcp_resource_exposes_structured_prerequisites():
    result = json.loads(get_prerequisites_resource("SD_321"))
    assert result["recommended_ues"] == ["SD_212", "SD_211"]
    assert result["required_ues"] == []


def test_mcp_resource_rejects_unknown_courses():
    assert "Aucun syllabus trouvé" in get_prerequisites_resource("QSE_999")
    assert "Code UE invalide" in get_prerequisites_resource("UNKNOWN_999")


def test_mcp_cycle_tool_returns_a_list():
    assert detect_syllabus_prerequisite_cycles() == []
