"""Stage 01: Economic Intelligence & Mechanism Discovery."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from strategy_finder.domain.state_machine import CampaignState, StageOutcome
from strategy_finder.domain.taxonomy import FailureTaxonomy, MechanismFamily


@dataclass(frozen=True)
class IntelligenceBrief:
    """Structured economic intelligence brief."""

    mechanism_family: str
    market_friction: str
    literature_ref: str
    falsification_criterion: str = ""
    target_cadence: str = "1m"
    expected_holding_bars: tuple[int, int] = (12, 36)
    required_features: tuple[str, ...] = ("close",)
    planned_variant_count_m: int = 1

    @property
    def family(self) -> MechanismFamily:
        return MechanismFamily(self.mechanism_family)


@dataclass(frozen=True)
class LiteratureRecord:
    """Curated, citable economic friction that seeds a mechanism hypothesis."""

    mechanism_family: MechanismFamily
    market_friction: str
    falsification_criterion: str
    literature_ref: str
    target_cadence: str = "1m"
    expected_holding_bars: tuple[int, int] = (12, 36)
    required_features: tuple[str, ...] = ("close",)
    planned_variant_count_m: int = 1


class LiteratureSource:
    """Port for a maintained literature/mechanism catalog (no network access)."""

    def fetch_records(self) -> list[LiteratureRecord]:  # pragma: no cover - interface
        raise NotImplementedError


class CuratedMechanismCatalog(LiteratureSource):
    """Deterministic catalog of documented USD-M frictions.

    External discovery (paper scraping, exchange announcements) is expected to
    implement :class:`LiteratureSource`; the bundled catalog keeps Stage 01
    runnable and reproducible without network access.
    """

    _RECORDS: tuple[LiteratureRecord, ...] = (
        LiteratureRecord(
            mechanism_family=MechanismFamily.FUNDING_IMBALANCE,
            market_friction="Perpetual funding payments force leveraged carry to converge.",
            falsification_criterion=(
                "Funding z-score extremes must not predict positive net returns after fees."
            ),
            literature_ref="BINANCE_USDM_FUNDING_RATE_SCHEDULE",
            expected_holding_bars=(8, 24),
            required_features=("last_funding_rate", "mark_price"),
            planned_variant_count_m=4,
        ),
        LiteratureRecord(
            mechanism_family=MechanismFamily.LIQUIDATION_CASCADE,
            market_friction="Forced liquidations create transient order-flow imbalance.",
            falsification_criterion=(
                "Liquidation bursts must not predict mean reversion beyond round-trip costs."
            ),
            literature_ref="BINANCE_USDM_LIQUIDATION_STREAM",
            expected_holding_bars=(2, 12),
            required_features=(
                "liquidation_buy_usdt",
                "liquidation_sell_usdt",
                "mark_price",
            ),
            planned_variant_count_m=4,
        ),
        LiteratureRecord(
            mechanism_family=MechanismFamily.BASIS_CONVERGENCE,
            market_friction="Spot/perpetual basis converges as funding and arbitrage act.",
            falsification_criterion=(
                "Basis deviation must not converge faster than the carry hurdle."
            ),
            literature_ref="BINANCE_USDM_MARK_PRICE_INDEX",
            expected_holding_bars=(24, 96),
            required_features=("mark_price", "index_price"),
            planned_variant_count_m=3,
        ),
        LiteratureRecord(
            mechanism_family=MechanismFamily.OPEN_INTEREST_DIVERGENCE,
            market_friction="Open interest and price divergence signals positioning stress.",
            falsification_criterion=(
                "OI divergence must not improve risk-adjusted returns out of sample."
            ),
            literature_ref="BINANCE_USDM_OPEN_INTEREST_METRICS",
            expected_holding_bars=(12, 48),
            required_features=("open_interest_usdt", "close"),
            planned_variant_count_m=3,
        ),
        LiteratureRecord(
            mechanism_family=MechanismFamily.VOLATILITY_REGIME_SHIFT,
            market_friction="Volatility regimes reprice risk premia across contracts.",
            falsification_criterion=(
                "Regime filters must not raise the Sharpe ratio above the DSR hurdle."
            ),
            literature_ref="BINANCE_USDM_REALIZED_VOLATILITY",
            expected_holding_bars=(24, 72),
            required_features=("close",),
            planned_variant_count_m=3,
        ),
        LiteratureRecord(
            mechanism_family=MechanismFamily.CROSS_SECTIONAL_MOMENTUM,
            market_friction="Relative strength persists across the liquid perpetual universe.",
            falsification_criterion=(
                "Cross-sectional ranking must not beat equal weight after turnover costs."
            ),
            literature_ref="BINANCE_USDM_UNIVERSE_RETURNS",
            expected_holding_bars=(24, 96),
            required_features=("close",),
            planned_variant_count_m=4,
        ),
        LiteratureRecord(
            mechanism_family=MechanismFamily.ORDERBOOK_IMBALANCE,
            market_friction="Visible book imbalance predicts short-horizon price pressure.",
            falsification_criterion=(
                "Book imbalance must not predict the next-bar return after spread costs."
            ),
            literature_ref="BINANCE_USDM_BOOK_TICKER",
            expected_holding_bars=(1, 6),
            required_features=("best_bid", "best_ask"),
            planned_variant_count_m=4,
        ),
    )

    def fetch_records(self) -> list[LiteratureRecord]:
        return list(self._RECORDS)


def _records_from_payload(payload: Any) -> list[LiteratureRecord]:
    items = payload.get("records", []) if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        raise ValueError("Literature payload must be a list or {'records': [...]}.")
    records: list[LiteratureRecord] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Literature record {index} must be an object.")
        try:
            family = MechanismFamily(str(item["mechanism_family"]))
        except KeyError as exc:
            raise ValueError(f"Literature record {index} missing 'mechanism_family'.") from exc
        except ValueError as exc:
            raise ValueError(
                f"Literature record {index} has unknown mechanism_family "
                f"'{item['mechanism_family']}'."
            ) from exc
        friction = str(item.get("market_friction", "")).strip()
        criterion = str(item.get("falsification_criterion", "")).strip()
        reference = str(item.get("literature_ref", "")).strip()
        if not friction or not criterion or not reference:
            raise ValueError(
                f"Literature record {index} requires market_friction, "
                "falsification_criterion and literature_ref."
            )
        holding = item.get("expected_holding_bars", [12, 36])
        if not isinstance(holding, (list, tuple)) or len(holding) != 2:
            raise ValueError(f"Literature record {index} has invalid expected_holding_bars.")
        lower, upper = int(holding[0]), int(holding[1])
        if lower < 1 or upper < lower:
            raise ValueError(f"Literature record {index} has invalid holding bounds.")
        cadence = str(item.get("target_cadence", "1m"))
        if cadence not in {"1m", "5m", "15m", "1h", "4h"}:
            raise ValueError(f"Literature record {index} has invalid target_cadence.")
        raw_features = item.get("required_features", ["close"])
        if not isinstance(raw_features, (list, tuple)) or not raw_features:
            raise ValueError(f"Literature record {index} has invalid required_features.")
        features = tuple(str(feature).strip() for feature in raw_features if str(feature).strip())
        if not features:
            raise ValueError(f"Literature record {index} has empty required_features.")
        variant_count = int(item.get("planned_variant_count_m", 1))
        if variant_count < 1:
            raise ValueError(f"Literature record {index} has invalid planned_variant_count_m.")
        records.append(
            LiteratureRecord(
                mechanism_family=family,
                market_friction=friction,
                falsification_criterion=criterion,
                literature_ref=reference,
                target_cadence=cadence,
                expected_holding_bars=(lower, upper),
                required_features=features,
                planned_variant_count_m=variant_count,
            )
        )
    return records


class JsonLiteratureCatalog(LiteratureSource):
    """External discovery adapter reading a maintainable JSON catalog from disk."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)

    def fetch_records(self) -> list[LiteratureRecord]:
        payload = json.loads(self._path.read_text(encoding="utf-8"))
        return _records_from_payload(payload)


class HttpJsonLiteratureCatalog(LiteratureSource):
    """External discovery adapter fetching a JSON catalog over HTTP."""

    def __init__(
        self,
        url: str,
        *,
        timeout_sec: float = 10.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._url = url
        self._timeout = timeout_sec
        self._client = client

    def fetch_records(self) -> list[LiteratureRecord]:
        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=self._timeout)
        try:
            response = client.get(self._url)
            response.raise_for_status()
            return _records_from_payload(response.json())
        finally:
            if owns_client:
                client.close()


class Stage01EconomicIntelligence:
    """Validates that a candidate mechanism has a documented economic friction."""

    def execute(self, brief: IntelligenceBrief) -> StageOutcome:
        family = brief.family
        if not brief.market_friction:
            raise ValueError("market_friction must be non-empty")
        return StageOutcome(
            next_state=CampaignState.HYPOTHESIS_FORMULATED,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload={
                "mechanism_family": family.value,
                "market_friction": brief.market_friction,
                "literature_ref": brief.literature_ref,
                "falsification_criterion": brief.falsification_criterion,
                "target_cadence": brief.target_cadence,
                "expected_holding_bars": list(brief.expected_holding_bars),
                "required_features": list(brief.required_features),
                "planned_variant_count_m": brief.planned_variant_count_m,
            },
        )

    def discover(
        self,
        source: LiteratureSource | None = None,
        *,
        exhausted_families: set[MechanismFamily] | None = None,
        limit: int = 1,
    ) -> list[IntelligenceBrief]:
        """Select documented mechanisms not yet exhausted by prior campaigns."""
        catalog = source or CuratedMechanismCatalog()
        excluded = exhausted_families or set()
        briefs = [
            IntelligenceBrief(
                mechanism_family=record.mechanism_family.value,
                market_friction=record.market_friction,
                literature_ref=record.literature_ref,
                falsification_criterion=record.falsification_criterion,
                target_cadence=record.target_cadence,
                expected_holding_bars=record.expected_holding_bars,
                required_features=record.required_features,
                planned_variant_count_m=record.planned_variant_count_m,
            )
            for record in catalog.fetch_records()
            if record.mechanism_family not in excluded
        ]
        return briefs[: max(0, limit)]
