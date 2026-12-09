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
