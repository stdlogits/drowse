"""The Python binding still builds what ``tests/fixtures/melatonin_wire.json`` pins.

The fixture is shared with ``crates/drowse-core-wasm/tests/melatonin_wire.mjs``,
which rebuilds every case through the browser binding and asserts the same
wire bytes, frames, masks, gate scores and refusals; this side recomputes them
through ``drowse._core`` from the fixture's inputs. Together they pin the two
bindings to each other. ``tests/support/wire_identity.py`` says what each
case is and regenerates the fixture.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.support import wire_identity

FIXTURE = json.loads(wire_identity.FIXTURE_PATH.read_text())
INPUTS = FIXTURE["inputs"]
EXPECTED = FIXTURE["outputs"]


def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value))


@pytest.fixture(scope="module")
def built() -> tuple[Any, dict[str, Any]]:
    whitener = wire_identity.whitener_of(INPUTS["model"])
    manifolds = {
        name: wire_identity.manifold_of(parts) for name, parts in INPUTS["manifolds"].items()
    }
    return whitener, manifolds


@pytest.mark.parametrize("case", INPUTS["cases"], ids=lambda case: case["name"])
def test_each_program_emits_the_pinned_wire_and_frames(
    case: dict[str, Any], built: tuple[Any, dict[str, Any]],
) -> None:
    got = _plain(wire_identity.case_outputs(case, INPUTS, *built))
    want = EXPECTED["cases"][case["name"]]
    assert got["program"] == want["program"]
    assert got["wire"] == want["wire"]
    assert got["curved"] == want["curved"]
    assert got["frames"] == want["frames"]


def test_reads_score_as_pinned(built: tuple[Any, dict[str, Any]]) -> None:
    probes = [wire_identity.probe_outputs(p, *built) for p in INPUTS["probes"]]
    assert _plain(probes) == EXPECTED["probes"]
    gates = [wire_identity.unit_gate_output(g) for g in INPUTS["unit_gates"]]
    assert _plain(gates) == EXPECTED["unit_gates"]
    reads = [wire_identity.probe_read_outputs(p, *built) for p in INPUTS["probes"]]
    assert _plain(reads) == EXPECTED["probe_reads"]


def test_the_compose_functions_answer_as_pinned(built: tuple[Any, dict[str, Any]]) -> None:
    got = wire_identity.function_outputs(INPUTS["functions"], INPUTS, *built)
    assert _plain(got) == EXPECTED["functions"]


@pytest.mark.parametrize("spec", INPUTS["errors"], ids=lambda spec: spec["name"])
def test_each_refusal_is_pinned(spec: dict[str, Any], built: tuple[Any, dict[str, Any]]) -> None:
    got = wire_identity.error_output(spec, INPUTS, *built)
    assert got == EXPECTED["errors"][spec["name"]]


def test_every_case_exercises_its_grid() -> None:
    """The grid covers a prompt chunk, the prompt's end (several rows in both
    phases, and one row), decode in both phases, and missing / NaN scores."""
    assert {tuple(state[:4]) for state in INPUTS["states"]} == {
        (True, False, 4, False), (True, True, 4, False), (True, True, 4, True),
        (True, True, 1, False), (False, False, 1, False), (False, False, 1, True),
    }
    for case in INPUTS["cases"]:
        keys = EXPECTED["cases"][case["name"]]["program"]["gate_keys"]
        if keys:
            assert {} in case["scores"]
            assert any("nan" in scores.values() for scores in case["scores"])
