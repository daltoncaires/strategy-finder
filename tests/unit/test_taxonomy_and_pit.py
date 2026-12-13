"""Tests for canonical taxonomies, Stage 04 power, Stage 05 Merkle and Stage 07 variants."""

from __future__ import annotations

import math
import re
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import numpy as np
import pytest

from strategy_finder.domain.state_machine import CampaignState, StageOutcome
from strategy_finder.domain.taxonomy import (
    FAILURE_UPDATE_WEIGHTS,
    FailureTaxonomy,
    MechanismFamily,
)
from strategy_finder.etl.merkle import compute_merkle_root
from strategy_finder.stages.s01_economic_intelligence import (
    IntelligenceBrief,
    LiteratureRecord,
    Stage01EconomicIntelligence,
)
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


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _ddl_enum_values(text: str, type_name: str) -> set[str]:
    match = re.search(rf"CREATE TYPE {type_name} AS ENUM \((.*?)\)", text, re.DOTALL)
    assert match, f"{type_name} not found in DDL"
    return set(re.findall(r"'([^']+)'", match.group(1)))


def test_taxonomy_enums_match_migration_ddl_and_docs05() -> None:
    # AGENTS.md invariant 3: Python enums, Alembic DDL and docs/05 must agree.
    migration = (_repo_root() / "migrations/versions/0001_initial_governance_schema.py").read_text(
        "utf-8"
    )
    docs05 = (_repo_root() / "docs/05-postgres-governance-schema-and-evoi.md").read_text("utf-8")

    for type_name, enum in (
        ("mechanism_family_enum", MechanismFamily),
        ("failure_taxonomy_enum", FailureTaxonomy),
        ("campaign_state_enum", CampaignState),
    ):
        expected = {item.value for item in enum}
        assert _ddl_enum_values(migration, type_name) == expected, type_name
        assert _ddl_enum_values(docs05, type_name) == expected, type_name


def test_failure_update_weights_cover_every_taxonomy() -> None:
    assert set(FAILURE_UPDATE_WEIGHTS) == set(FailureTaxonomy)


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


def test_merkle_root_handles_odd_file_count(tmp_path: Path) -> None:
    files = []
    for index in range(3):
        path = tmp_path / f"f{index}.parquet"
        path.write_bytes(f"data-{index}".encode())
        files.append(path)
    root = compute_merkle_root(files)
    assert len(root) == 64
    assert compute_merkle_root(list(reversed(files))) == root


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


@pytest.mark.parametrize("sharpe", [0.0, -1.0, math.nan, math.inf])
def test_required_bars_for_power_rejects_invalid_sharpe(sharpe: float) -> None:
    with pytest.raises(ValueError, match="target_annual_sharpe"):
        required_bars_for_power(sharpe)


@pytest.mark.parametrize("factor", [0.0, -252.0, math.nan, math.inf])
def test_required_bars_for_power_rejects_invalid_annualization(factor: float) -> None:
    with pytest.raises(ValueError, match="annualization_factor"):
        required_bars_for_power(0.8, annualization_factor=factor)


@pytest.mark.parametrize(
    "alpha,power",
    [(0.0, 0.8), (1.0, 0.8), (math.nan, 0.8), (0.05, 0.0), (0.05, 1.0), (0.05, math.inf)],
)
def test_required_bars_for_power_rejects_invalid_alpha_power(alpha: float, power: float) -> None:
    with pytest.raises(ValueError, match="alpha and power"):
        required_bars_for_power(0.8, alpha=alpha, power=power)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"planned_bars": 0},
        {"planned_bars": 10, "min_required_bars": 0},
        {"planned_bars": 10, "allocated_compute_budget_sec": 0.0},
        {"planned_bars": 10, "allocated_compute_budget_sec": math.nan},
        {"planned_bars": 10, "allocated_compute_budget_sec": math.inf},
    ],
)
def test_stage04_rejects_invalid_design_inputs(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Stage04CampaignDesigner().execute(**kwargs)  # type: ignore[arg-type]


def _brief_kwargs(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "mechanism_family": "FUNDING_IMBALANCE",
        "market_friction": (
            "Perpetual funding payments every eight hours force crowded carry to converge."
        ),
        "literature_ref": "TEST_REF",
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize(
    "override",
    [
        {"market_friction": "   "},
        {"literature_ref": ""},
        {"expected_holding_bars": (0, 5)},
        {"expected_holding_bars": (9, 2)},
        {"required_features": ()},
        {"required_features": ("close", "  ")},
        {"universe_profile": "NOT_A_PROFILE"},
        {"target_cadence": "7m"},
    ],
)
def test_intelligence_brief_rejects_invalid_fields(override: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        IntelligenceBrief(**_brief_kwargs(**override))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "override",
    [
        {"market_friction": ""},
        {"literature_ref": ""},
        {"falsification_criterion": " "},
        {"target_cadence": "3m"},
        {"expected_holding_bars": (0, 4)},
        {"required_features": ()},
        {"planned_variant_count_m": 0},
        {"universe_profile": "WIDE"},
    ],
)
def test_literature_record_rejects_invalid_fields(override: dict[str, object]) -> None:
    base: dict[str, object] = {
        "mechanism_family": MechanismFamily.FUNDING_IMBALANCE,
        "market_friction": "Crowded carry converges at each funding timestamp.",
        "falsification_criterion": "Funding extremes must not predict net positive returns.",
        "literature_ref": "TEST_REF",
    }
    with pytest.raises(ValueError):
        LiteratureRecord(**{**base, **override})  # type: ignore[arg-type]


def test_stage01_execute_rejects_blank_friction_bypassing_brief_validation() -> None:
    # IntelligenceBrief.__post_init__ normally forbids this; pin the
    # Stage 01 execute() re-check for objects mutated past validation.
    brief = IntelligenceBrief(**_brief_kwargs())  # type: ignore[arg-type]
    object.__setattr__(brief, "market_friction", "")
    with pytest.raises(ValueError, match="market_friction"):
        Stage01EconomicIntelligence().execute(brief)
