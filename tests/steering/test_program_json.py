"""The Python binding writes and reads programs as ``tests/fixtures/program_json.json`` pins.

The fixture is shared with ``crates/drowse-core-wasm/tests/program_json.mjs``,
which checks the same through the browser binding; ``tests/support/program_json.py``
says what it holds and regenerates it.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from drowse import _core
from tests.support import program_json, wire_identity

FIXTURE = json.loads(program_json.FIXTURE_PATH.read_text())
WIRE = json.loads(wire_identity.FIXTURE_PATH.read_text())
CASES = WIRE["inputs"]["cases"]


@pytest.fixture(scope="module")
def composed() -> dict[str, _core.Program]:
    return program_json.programs(WIRE["inputs"])


def test_the_fixture_is_this_version() -> None:
    assert FIXTURE["program_json"] == _core.PROGRAM_JSON_VERSION == 1
    assert set(FIXTURE["programs"]) == {case["name"] for case in CASES}


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_each_program_writes_the_pinned_text(
    case: dict[str, Any], composed: dict[str, _core.Program],
) -> None:
    assert composed[case["name"]].to_json() == FIXTURE["programs"][case["name"]]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_each_pinned_text_reads_back_to_its_program(case: dict[str, Any]) -> None:
    text = FIXTURE["programs"][case["name"]]
    program = _core.Program.from_json(text)
    assert program.to_json() == text
    # The decoded program emits the wire the composed one does.
    wire = wire_identity._wire_out(wire_identity._wire(program, case))
    assert json.loads(json.dumps(wire)) == WIRE["outputs"]["cases"][case["name"]]["wire"]


@pytest.mark.parametrize("broken", FIXTURE["refusals"], ids=lambda broken: broken["name"])
def test_each_refusal_is_pinned(broken: dict[str, str]) -> None:
    got = program_json.refusal(broken["text"])
    assert got == {"error": broken["error"], "message": broken["message"]}
    assert got["error"] == "RequestError"
