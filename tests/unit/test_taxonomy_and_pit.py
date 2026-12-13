"""Tests for canonical taxonomies, Stage 04 power, Stage 05 Merkle and Stage 07 variants."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import numpy as np
import pytest

from strategy_finder.domain.state_machine import CampaignState, StageOutcome
from strategy_finder.domain.taxonomy import FailureTaxonomy, MechanismFamily
from strategy_finder.etl.merkle import compute_merkle_root
from strategy_finder.stages.s01_economic_intelligence import Stage01EconomicIntelligence
from strategy_finder.stages.s04_campaign_designer import (
    Stage04CampaignDesigner,
    required_bars_for_power,
)
from strategy_finder.stages.s05_pit_data import Stage05PitDataLock
from strategy_finder.stages.s07_research_engine import (
    MicrostructureConfig,
    Stage07UniversalResearchEngine,
)
from strategy_finder.stages.s10_decision_knowledge import Stage10DecisionKnowledge


def _migration_ddl() -> str:
    root = Path(__file__).resolve().parents[2]
    return (root / "migrations/versions/0001_initial_governance_schema.py").read_text("utf-8")


def test_taxonomy_enums_match_migration_ddl() -> None:
    ddl = _migration_ddl()
    for item in FailureTaxonomy:
        assert f"'{item.value}'" in ddl, item.value
    for family in MechanismFamily:
        assert f"'{family.value}'" in ddl, family.value


def test_stage_outcome_rejects_unknown_taxonomy() -> None:
    with pytest.raises(ValueError):
        StageOutcome(
            next_state=CampaignState.INTELLIGENCE_DRAFT,
            failure_taxonomy="CAPITAL_INFEASIBLE",
        )


def test_mechanism_family_rejects_legacy_name() -> None:
    with pytest.raises(ValueError):
        MechanismFamily("FUNDING_CARRY")


def test_stage01_catalog_discovers_canonical_families() -> None:
    stage = Stage01EconomicIntelligence()
    briefs = stage.discover(limit=len(MechanismFamily))
    assert {brief.family for brief in briefs} == set(MechanismFamily)
    assert all(brief.falsification_criterion for brief in briefs)

    filtered = stage.discover(exhausted_families={MechanismFamily.FUNDING_IMBALANCE}, limit=1)
    assert filtered[0].family != MechanismFamily.FUNDING_IMBALANCE


def test_required_bars_for_power_matches_sharpe_hurdle() -> None:
    bars = required_bars_for_power(0.80)
    assert 2_400 <= bars <= 2_500


def test_stage04_computes_required_bars_instead_of_config() -> None:
    outcome = Stage04CampaignDesigner().execute(planned_bars=100)
    assert outcome.next_state == CampaignState.INCONCLUSIVE_POWER_DEFICIT
    assert outcome.failure_taxonomy == "COMPUTE_BUDGET_EXCEEDED"
    assert outcome.evidence_payload["required_bars"] > 100

    passed = Stage04CampaignDesigner().execute(planned_bars=3_000)
    assert passed.next_state == CampaignState.CAMPAIGN_DESIGNED


def test_merkle_root_is_order_independent(tmp_path: Path) -> None:
    a = tmp_path / "a.parquet"
    b = tmp_path / "b.parquet"
    a.write_bytes(b"alpha")
    b.write_bytes(b"beta")
    assert compute_merkle_root([a, b]) == compute_merkle_root([b, a])
    assert compute_merkle_root([a, b]) != compute_merkle_root([a])


def test_stage05_seals_and_verifies_merkle_root(tmp_path: Path) -> None:
    files = [tmp_path / "klines.parquet", tmp_path / "funding.parquet"]
    for index, path in enumerate(files):
        path.write_bytes(f"partition-{index}".encode())
    root = compute_merkle_root(files)

    outcome = Stage05PitDataLock().execute(
        calibration_hash="c" * 64,
        calibration_passed=True,
        dataset_paths=files,
    )
    assert outcome.next_state == CampaignState.PIT_DATA_LOCKED
    assert outcome.evidence_payload["dataset_merkle_root"] == root

    mismatch = Stage05PitDataLock().execute(
        calibration_hash="c" * 64,
        calibration_passed=True,
        dataset_merkle_root="0" * 64,
        dataset_paths=files,
    )
    assert mismatch.next_state == CampaignState.REJECTED_DATA_INADMISSIBLE
    assert mismatch.failure_taxonomy == "PARITY_VERIFICATION_FAILED"


def test_stage05_calibration_failure_uses_pit_taxonomy() -> None:
    outcome = Stage05PitDataLock().execute(
        calibration_hash="c" * 64,
        calibration_passed=False,
        dataset_merkle_root="a" * 64,
    )
    assert outcome.failure_taxonomy == "PIT_DATA_UNAVAILABLE"


def test_stage07_payload_lists_every_variant() -> None:
    engine = Stage07UniversalResearchEngine(MicrostructureConfig(usd_brl_initial_rate=5.5))
    prices = np.full((40, 2), 100.0)
    weights = np.full((40, 2), 0.25)
    outcome = engine.evaluate_variants(
        10_000.0,
        prices,
        [weights, -weights],
        np.zeros((40, 2)),
        np.zeros(40, dtype=bool),
    )
    variants = outcome.evidence_payload["variants"]
    assert [v["variant_index"] for v in variants] == [0, 1]


def test_stage10_artifact_id_falls_back_to_campaign() -> None:
    ctx = SimpleNamespace(campaign_id=UUID(int=7))
    manifest = "metadata:\n  artifact_id: art_x\n"
    assert Stage10DecisionKnowledge._artifact_id(manifest, ctx) == "art_x"
    with pytest.raises(ValueError, match="artifact_id is required"):
        Stage10DecisionKnowledge._artifact_id("{}", ctx)
