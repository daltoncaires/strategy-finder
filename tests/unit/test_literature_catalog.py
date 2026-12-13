"""Tests for the external literature adapters over the Stage 01 port."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from strategy_finder.domain.taxonomy import MechanismFamily
from strategy_finder.stages.s01_economic_intelligence import (
    HttpJsonLiteratureCatalog,
    JsonLiteratureCatalog,
    Stage01EconomicIntelligence,
)

_RECORD = {
    "mechanism_family": "FUNDING_IMBALANCE",
    "market_friction": "Perpetual funding forces leveraged carry to converge.",
    "falsification_criterion": "Funding extremes must not predict net positive returns.",
    "literature_ref": "EXTERNAL_MEMO_001",
    "target_cadence": "5m",
    "expected_holding_bars": [8, 24],
}


def test_json_catalog_loads_records_and_feeds_discovery(tmp_path: Path) -> None:
    path = tmp_path / "literature.json"
    path.write_text(json.dumps({"records": [_RECORD]}), encoding="utf-8")

    catalog = JsonLiteratureCatalog(path)
    records = catalog.fetch_records()
    assert records[0].mechanism_family is MechanismFamily.FUNDING_IMBALANCE

    briefs = Stage01EconomicIntelligence().discover(catalog, limit=1)
    assert briefs[0].mechanism_family == "FUNDING_IMBALANCE"
    assert briefs[0].falsification_criterion


def test_json_catalog_rejects_legacy_mechanism_family(tmp_path: Path) -> None:
    path = tmp_path / "literature.json"
    legacy = {**_RECORD, "mechanism_family": "FUNDING_CARRY"}
    path.write_text(json.dumps([legacy]), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown mechanism_family"):
        JsonLiteratureCatalog(path).fetch_records()


def test_json_catalog_requires_falsification_criterion(tmp_path: Path) -> None:
    path = tmp_path / "literature.json"
    invalid = {**_RECORD, "falsification_criterion": ""}
    path.write_text(json.dumps([invalid]), encoding="utf-8")
    with pytest.raises(ValueError, match="requires market_friction"):
        JsonLiteratureCatalog(path).fetch_records()


def test_http_catalog_uses_injected_client() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://catalog.test/literature.json"
        return httpx.Response(200, json={"records": [_RECORD]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        catalog = HttpJsonLiteratureCatalog(
            "https://catalog.test/literature.json", client=client
        )
        records = catalog.fetch_records()
    finally:
        client.close()
    assert records[0].literature_ref == "EXTERNAL_MEMO_001"


def _load(tmp_path: Path, payload: object) -> list[object]:
    path = tmp_path / "literature.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return JsonLiteratureCatalog(path).fetch_records()  # type: ignore[return-value]


def _one(**overrides: object) -> dict[str, object]:
    return {**_RECORD, **overrides}


@pytest.mark.parametrize(
    "payload,match",
    [
        ({"records": "nope"}, "must be a list"),
        ({"records": [42]}, "must be an object"),
        (
            {"records": [{k: v for k, v in _RECORD.items() if k != "mechanism_family"}]},
            "missing 'mechanism_family'",
        ),
        ({"records": [_one(expected_holding_bars=[8])]}, "invalid expected_holding_bars"),
        ({"records": [_one(expected_holding_bars=[0, 5])]}, "invalid holding bounds"),
        ({"records": [_one(expected_holding_bars=[24, 8])]}, "invalid holding bounds"),
        ({"records": [_one(expected_holding_bars=[8.5, 24])]}, "expected an integer"),
        ({"records": [_one(target_cadence="3m")]}, "invalid target_cadence"),
        ({"records": [_one(required_features="close")]}, "invalid required_features"),
        ({"records": [_one(required_features=[" ", ""])]}, "empty required_features"),
        ({"records": [_one(universe_profile="WIDE")]}, "unknown universe_profile"),
        ({"records": [_one(planned_variant_count_m="four")]}, "expected an integer"),
        ({"records": [_one(planned_variant_count_m=True)]}, "expected an integer"),
        ({"records": [_one(planned_variant_count_m=0)]}, "invalid planned_variant_count_m"),
    ],
)
def test_json_catalog_rejects_malformed_records(
    tmp_path: Path, payload: object, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _load(tmp_path, payload)


def test_json_catalog_accepts_integral_float_holding_bounds(tmp_path: Path) -> None:
    records = _load(tmp_path, {"records": [_one(expected_holding_bars=[8.0, 24.0])]})
    assert records[0].expected_holding_bars == (8, 24)


def test_http_catalog_closes_owned_client(monkeypatch: pytest.MonkeyPatch) -> None:
    import strategy_finder.stages.s01_economic_intelligence as s01_mod

    closed: list[bool] = []

    class _Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"records": [_RECORD]}

    class _FakeClient:
        def __init__(self, timeout: float = 0.0) -> None:
            pass

        def get(self, url: str) -> _Response:
            return _Response()

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(s01_mod.httpx, "Client", _FakeClient)
    records = HttpJsonLiteratureCatalog("https://catalog.test/literature.json").fetch_records()
    assert records[0].literature_ref == "EXTERNAL_MEMO_001"
    assert closed == [True]
