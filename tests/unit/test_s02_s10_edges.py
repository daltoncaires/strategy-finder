"""Edge paths for the hypothesis factory (S02) and decision stage (S10)."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from strategy_finder.domain.state_machine import CampaignContext, CampaignState
from strategy_finder.stages.s02_hypothesis_factory import (
    CandidateHypothesisBlueprint,
    EvoIScorer,
    Stage02HypothesisFactory,
)
from strategy_finder.stages.s10_decision_knowledge import Stage10DecisionKnowledge

RATIONALE = (
    "Perpetual funding payments reprice crowded leverage every eight hours, so the "
    "funding rate proxies the imbalance and mean-reverts when carry becomes expensive."
)
CRITERION = "The edge must vanish after fees, funding and 10 bps of slippage."


def _blueprint(**overrides: object) -> CandidateHypothesisBlueprint:
    payload: dict[str, object] = {
        "code": "FUNDING_IMBALANCE_5M",
        "mechanism_family": "FUNDING_IMBALANCE",
        "economic_rationale": RATIONALE,
        "falsification_criterion": CRITERION,
        "target_cadence": "5m",
        "expected_holding_bars_min": 12,
        "expected_holding_bars_max": 36,
        "planned_variant_count_m": 2,
        "required_features": ["close", "last_funding_rate"],
    }
    payload.update(overrides)
    return CandidateHypothesisBlueprint.model_validate(payload)


def test_blueprint_rejects_inverted_holding_range() -> None:
    with pytest.raises(ValidationError, match="expected_holding_bars_max"):
        _blueprint(expected_holding_bars_min=10, expected_holding_bars_max=5)


def test_blueprint_requires_best_bid_for_ultra_short_1m() -> None:
    with pytest.raises(ValidationError, match="best_bid"):
        _blueprint(
            target_cadence="1m",
            expected_holding_bars_min=1,
            expected_holding_bars_max=2,
            required_features=["close"],
        )

    ok = _blueprint(
        target_cadence="1m",
        expected_holding_bars_min=1,
        expected_holding_bars_max=2,
        required_features=["close", "best_bid"],
    )
    assert ok.target_cadence == "1m"


def test_structural_similarity_matches_family_cadence_and_features() -> None:
    blueprint = _blueprint()
    same = {
        "mechanism_family": "FUNDING_IMBALANCE",
        "target_cadence": "5m",
        "feature_signature": ["close", "last_funding_rate"],
    }
    different = {
        "mechanism_family": "BASIS_CONVERGENCE",
        "target_cadence": "1h",
        "feature_signature": ["index_price"],
    }

    # docs/11: family .35 + cadence .15 + Jaccard .30 (no holding midpoint -> 0).
    assert EvoIScorer.structural_similarity(blueprint, same) == pytest.approx(0.80)
    # Different family/features: only partial cadence credit (0.3 * 0.15).
    assert EvoIScorer.structural_similarity(blueprint, different) == pytest.approx(0.045)
    # Same code is skipped entirely (docs/11 stationarity rule).
    assert EvoIScorer.structural_similarity(
        blueprint, {**same, "code": "FUNDING_IMBALANCE_5M"}
    ) == pytest.approx(0.0)


def test_execute_ranks_and_returns_top_hypothesis() -> None:
    factory = Stage02HypothesisFactory()

    outcome = factory.execute([_blueprint()], {}, [])

    assert outcome.next_state == CampaignState.HYPOTHESIS_FORMULATED
    assert outcome.evidence_payload["hypotheses_persisted"] == 1
    assert outcome.evidence_payload["top_priority_hypothesis"] == "FUNDING_IMBALANCE_5M"
    assert outcome.evidence_payload["ranked_hypotheses"][0]["evoi_priority_score"] > 0


def test_run_and_persist_requires_a_catalog() -> None:
    import asyncio

    with pytest.raises(RuntimeError, match="requires a hypothesis catalog"):
        asyncio.run(Stage02HypothesisFactory().run_and_persist([_blueprint()]))


class _Catalog:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    async def fetch_all_priors(self) -> dict[str, object]:
        return {
            "FUNDING_IMBALANCE": SimpleNamespace(
                alpha_successes=2.0,
                beta_failures=3.0,
                mean_expected_delta_r=0.08,
                mean_compute_cost_sec=30.0,
            )
        }

    async def fetch_existing_signatures(self) -> list[dict[str, object]]:
        return [
            {
                "mechanism_family": "FUNDING_IMBALANCE",
                "target_cadence": "1h",
                "feature_signature": ["close"],
            }
        ]

    async def register_ranked_hypotheses(self, records: list[dict[str, object]]) -> int:
        self.records = records
        return len(records)


def test_run_and_persist_persists_ranked_hypotheses() -> None:
    import asyncio

    catalog = _Catalog()
    factory = Stage02HypothesisFactory(catalog=catalog)

    outcome = asyncio.run(factory.run_and_persist([_blueprint()]))

    assert outcome.next_state == CampaignState.HYPOTHESIS_FORMULATED
    assert outcome.evidence_payload["hypotheses_persisted"] == 1
    assert catalog.records[0]["code"] == "FUNDING_IMBALANCE_5M"


def test_run_and_persist_with_no_blueprints_fails_closed() -> None:
    import asyncio

    outcome = asyncio.run(Stage02HypothesisFactory(catalog=_Catalog()).run_and_persist([]))

    assert outcome.next_state == CampaignState.REJECTED_FEASIBILITY
    assert outcome.failure_taxonomy == "INSUFFICIENT_CAPACITY"


class _Signer:
    COMPILER_NAMESPACE = "strategy-finder.manifest.v1"

    def __init__(self, verify: bool = True) -> None:
        self.verify = verify

    def sign_manifest(self, manifest_yaml: str, signer_identity: str, namespace: str) -> object:
        return SimpleNamespace(
            payload_sha256="a" * 64,
            signer_identity=signer_identity,
            signature_blob="sig",
        )

    def verify_manifest_signature(self, manifest_yaml: str, envelope: object) -> bool:
        return self.verify


class _Builder:
    async def build_manifest_yaml(self, ctx: CampaignContext) -> str:
        import yaml as _yaml

        from strategy_finder.adapters.duckdb_parquet_store import UniverseFilterSpec

        doc = {
            "schema_version": "strategy_manifest.v1",
            "base_cadence": "5m",
            "universe_filter": UniverseFilterSpec(1e8, 2.0, 1e5, 180, 10).__dict__,
            "feature_dag": {
                "warmup_bars": 5,
                "nodes": [
                    {"id": "ret_1b", "op": "LOG_RETURN", "inputs": ["close"], "params": {"lag": 1}}
                ],
            },
            "signal_and_sizing": {
                "entry_long_expr": "ret_1b > 0.0",
                "entry_short_expr": "ret_1b < 0.0",
                "exit_long_expr": "ret_1b <= 0.0",
                "exit_short_expr": "ret_1b >= 0.0",
                "sizing": {"method": "EQUAL_WEIGHT"},
            },
            "parity_verification": {
                "test_cases": [
                    {
                        "timestamp_utc": "2026-10-15T08:00:00Z",
                        "symbol": "BTCUSDT",
                        "expected_nodes": {"ret_1b": 0.0},
                        "expected_signal": "FLAT",
                        "expected_target_weight": 0.0,
                    }
                ]
            },
            "metadata": {"artifact_id": "art_s02_s10"},
        }
        return _yaml.safe_dump(doc)


def _ctx() -> CampaignContext:
    return CampaignContext(
        campaign_id=uuid4(),
        hypothesis_id=uuid4(),
        current_state=CampaignState.ECONOMICALLY_QUALIFIED,
        last_evidence_hash="0" * 64,
        initial_capital_brl=50_000.0,
        allocated_compute_budget_sec=3600.0,
        consumed_compute_sec=0.0,
    )


def test_stage10_stage_name_and_missing_ports() -> None:
    import asyncio

    stage = Stage10DecisionKnowledge()
    assert stage.stage_name == "stage_10_decision_knowledge"
    with pytest.raises(RuntimeError, match="requires a manifest builder"):
        asyncio.run(stage.execute(_ctx()))


def test_stage10_rejects_unverifiable_signature() -> None:
    import asyncio

    stage = Stage10DecisionKnowledge(manifest_builder=_Builder(), signer=_Signer(verify=False))

    with pytest.raises(PermissionError, match="could not be verified"):
        asyncio.run(stage.execute(_ctx()))


def test_stage10_admits_signed_manifest() -> None:
    import asyncio

    stage = Stage10DecisionKnowledge(manifest_builder=_Builder(), signer=_Signer())

    outcome = asyncio.run(stage.execute(_ctx()))

    assert outcome.next_state == CampaignState.ADMITTED_SHADOW
    assert outcome.evidence_payload["artifact_id"] == "art_s02_s10"


def test_holding_midpoint_forms() -> None:
    from strategy_finder.stages.s02_hypothesis_factory import _holding_midpoint

    assert _holding_midpoint({"holding_midpoint": 12}) == 12.0
    assert (
        _holding_midpoint({"expected_holding_bars_min": 4, "expected_holding_bars_max": 12})
        == 8.0
    )
    assert _holding_midpoint({"holding_min": 2, "holding_max": 6}) == 4.0
    assert _holding_midpoint({}) is None
    assert _holding_midpoint({"expected_holding_bars_min": 4}) is None


def test_structural_similarity_credits_matching_holding_horizon() -> None:
    blueprint = _blueprint()
    existing = {
        "mechanism_family": "FUNDING_IMBALANCE",
        "target_cadence": "5m",
        "feature_signature": ["close"],
        "expected_holding_bars_min": 18,
        "expected_holding_bars_max": 30,
    }
    # family .35 + cadence .15 + horizon 1.0*.20 + Jaccard(1/2)*.30 = 0.85
    assert EvoIScorer.structural_similarity(blueprint, existing) == pytest.approx(0.85)


def test_evoi_score_rejects_invalid_priors() -> None:
    scorer = EvoIScorer()
    blueprint = _blueprint()
    with pytest.raises(ValueError, match="alpha/beta"):
        scorer.score(
            blueprint,
            alpha=0.0,
            beta=1.0,
            mean_expected_delta_r=0.1,
            mean_compute_cost_sec=1.0,
            existing_signatures=[],
        )
    with pytest.raises(ValueError, match="finite"):
        scorer.score(
            blueprint,
            alpha=1.0,
            beta=1.0,
            mean_expected_delta_r=float("nan"),
            mean_compute_cost_sec=1.0,
            existing_signatures=[],
        )
    with pytest.raises(ValueError, match="finite"):
        scorer.score(
            blueprint,
            alpha=1.0,
            beta=1.0,
            mean_expected_delta_r=0.1,
            mean_compute_cost_sec=-1.0,
            existing_signatures=[],
        )


def test_stage10_rejects_non_mapping_manifest() -> None:
    import asyncio

    class _ListBuilder:
        async def build_manifest_yaml(self, ctx: CampaignContext) -> str:
            return "- 1\n- 2\n"

    stage = Stage10DecisionKnowledge(manifest_builder=_ListBuilder(), signer=_Signer())
    with pytest.raises(ValueError, match="must be a mapping"):
        asyncio.run(stage.execute(_ctx()))


def test_stage10_rejects_manifest_without_golden_cases() -> None:
    import asyncio

    class _NoCasesBuilder(_Builder):
        async def build_manifest_yaml(self, ctx: CampaignContext) -> str:
            import yaml as _yaml

            doc = _yaml.safe_load(await super().build_manifest_yaml(ctx))
            doc["parity_verification"]["test_cases"] = []
            return _yaml.safe_dump(doc)

    stage = Stage10DecisionKnowledge(manifest_builder=_NoCasesBuilder(), signer=_Signer())
    with pytest.raises(ValueError, match="at least one golden case"):
        asyncio.run(stage.execute(_ctx()))


def test_stage10_proofs_injection_rejects_malformed_shapes() -> None:
    inject = Stage10DecisionKnowledge._inject_validation_proofs
    with pytest.raises(ValueError, match="must be a mapping"):
        inject("- 1\n- 2\n", {"dsr": 1.0})
    with pytest.raises(ValueError, match="Manifest metadata must be a mapping"):
        inject("metadata: [1, 2]\n", {"dsr": 1.0})
    with pytest.raises(ValueError, match="validation_proofs must be a mapping"):
        inject("metadata:\n  validation_proofs: 5\n", {"dsr": 1.0})


def test_stage10_artifact_id_handles_malformed_yaml() -> None:
    ctx = SimpleNamespace(campaign_id=UUID(int=9))

    with pytest.raises(ValueError, match="malformed"):
        Stage10DecisionKnowledge._artifact_id("metadata: [broken", ctx)
    with pytest.raises(ValueError, match="malformed"):
        Stage10DecisionKnowledge._artifact_id("- 1\n- 2\n", ctx)


def test_stage10_has_no_bool_admit_bypass() -> None:
    # The legacy admit(manifest_sha256, compiler_signature_valid: bool) hatch
    # was removed: admission requires the real signer path in execute().
    stage = Stage10DecisionKnowledge()
    assert not hasattr(stage, "admit")
