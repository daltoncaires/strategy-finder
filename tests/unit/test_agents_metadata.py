"""AGENTS.md metadata must stay in sync with the code."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from strategy_finder.domain.state_machine import CampaignState

ROOT = Path(__file__).resolve().parents[2]
AGENTS = ROOT / "AGENTS.md"

EXPECTED_AGENTS = {
    "stage_01_economic_intelligence",
    "stage_02_hypothesis_factory",
    "stage_03_economic_feasibility",
    "stage_04_campaign_designer",
    "stage_05_pit_data_lock",
    "stage_06_declarative_compiler",
    "stage_07_universal_research_engine",
    "stage_08_scientific_validation",
    "stage_09_economic_qualification",
    "stage_10_decision_knowledge",
}


def _metadata() -> dict[str, object]:
    text = AGENTS.read_text(encoding="utf-8")
    match = re.search(r"```yaml\n(.*?)\n```", text, re.DOTALL)
    assert match, "AGENTS.md must contain a fenced yaml metadata block"
    return yaml.safe_load(match.group(1))


def test_agents_metadata_lists_every_stage() -> None:
    agents = _metadata()["agents"]

    assert {agent["id"] for agent in agents} == EXPECTED_AGENTS
    assert len(agents) == len(EXPECTED_AGENTS)


def test_agents_metadata_points_to_existing_modules() -> None:
    for agent in _metadata()["agents"]:
        module = ROOT / "src" / "strategy_finder" / agent["module"]
        assert module.is_file(), f"missing module for {agent['id']}: {module}"


def test_agents_metadata_uses_canonical_states() -> None:
    valid = {state.value for state in CampaignState}

    for agent in _metadata()["agents"]:
        for key in ("entry_state", "exit_state"):
            for token in str(agent[key]).split("|"):
                state = token.strip()
                assert state in valid, f"{agent['id']} has unknown {key}: {state}"


def test_agents_metadata_documents_the_external_boundaries() -> None:
    text = AGENTS.read_text(encoding="utf-8")

    for boundary in ("L2 depth", "Liquidations", "Trader Bot runtime"):
        assert boundary in text
    assert "BotRuntimeEnginePort" in text


def test_agents_exit_states_match_module_code() -> None:
    for agent in _metadata()["agents"]:
        module = ROOT / "src" / "strategy_finder" / agent["module"]
        names = set(
            re.findall(r"CampaignState\.([A-Z_]+)", module.read_text(encoding="utf-8"))
        )
        found = {CampaignState[name].value for name in names}
        declared = {token.strip() for token in str(agent["exit_state"]).split("|")}

        assert declared == found, f"{agent['id']} exit_state drifted from its module"


def test_agents_documents_every_cli_command() -> None:
    import typer.main

    from strategy_finder.orchestration.cli import app

    registered = set(typer.main.get_command(app).commands)
    text = AGENTS.read_text(encoding="utf-8")

    for command in registered:
        assert f"strategy-finder {command}" in text or f"`{command}" in text, command


def test_agents_documents_only_registered_commands() -> None:
    import typer.main

    from strategy_finder.orchestration.cli import app

    registered = set(typer.main.get_command(app).commands)
    text = AGENTS.read_text(encoding="utf-8")
    mentioned = set(re.findall(r"strategy-finder ([a-z][a-z0-9-]*)", text))
    assert mentioned <= registered
