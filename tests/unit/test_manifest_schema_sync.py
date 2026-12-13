"""``schemas/strategy_manifest.v1.schema.json`` must stay in sync with the
docs/02 contract, the example manifest and the Stage 06 compiler spec.

The schema file is not consumed at runtime (the pydantic spec is), so drift
would otherwise be invisible: these structural guards tie the JSON schema's
required keys and enums to the compiler's ``Literal`` fields and to the
example manifest that operators copy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import yaml

from strategy_finder.stages.s06_declarative_compiler import CompiledManifestSpec

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "schemas/strategy_manifest.v1.schema.json").read_text(encoding="utf-8"))
EXAMPLE = yaml.safe_load(
    (ROOT / "examples/production_manifest.example.yaml").read_text(encoding="utf-8")
)


def test_schema_matches_example_shape() -> None:
    assert SCHEMA["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert set(SCHEMA["required"]) <= set(EXAMPLE)
    assert set(SCHEMA["properties"]) == set(EXAMPLE)
    assert set(SCHEMA["properties"]["metadata"]["required"]) <= set(EXAMPLE["metadata"])


def test_schema_enums_match_compiler_contract() -> None:
    cadence_field = CompiledManifestSpec.model_fields["base_cadence"]
    compiler_cadences = set(get_args(cadence_field.annotation))
    schema_cadences = set(
        SCHEMA["properties"]["universe_and_clock"]["properties"]["base_cadence"]["enum"]
    )
    assert schema_cadences == compiler_cadences
    assert EXAMPLE["universe_and_clock"]["base_cadence"] in compiler_cadences

    version_field = CompiledManifestSpec.model_fields["schema_version"]
    assert SCHEMA["properties"]["schema_version"]["const"] == get_args(version_field.annotation)[0]

    # docs/02 line 19 declares the lifecycle_state vocabulary.
    lifecycle = set(SCHEMA["properties"]["metadata"]["properties"]["lifecycle_state"]["enum"])
    assert lifecycle == {"CANDIDATE", "SHADOW_INCUBATION", "PRODUCTION", "RETIRED"}
    assert EXAMPLE["metadata"]["lifecycle_state"] in lifecycle


def test_example_manifest_compiles_to_the_schema_cadence() -> None:
    spec = CompiledManifestSpec.from_manifest(EXAMPLE)
    assert spec.base_cadence == EXAMPLE["universe_and_clock"]["base_cadence"]
