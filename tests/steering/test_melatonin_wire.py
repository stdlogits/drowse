"""A program as melatonin hook-program wire v1, without melatonin.

``Program.to_melatonin_wire`` (drowse-core's emitter, through
``drowse._core``) and the host loop's pure parts: the action list and its
buffers, the active mask a frame becomes, where reads land, the typed
refusals, and the unit gate readings. ``tests/melatonin/`` runs the same
wire live on melatonin-py.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np
import pytest

from drowse import _core
from drowse.errors import MelatoninImportError, SteeringCompositionError, UnexecutableProgramError
from drowse.generation.melatonin import UnitGate, require_melatonin
from tests.support.whitener import synthetic_means, synthetic_whitener

D = 8
LAYERS = 4
SITES = [(2, False, False)] * LAYERS


def _gate(probe: str, op: str, threshold: float) -> Any:
    return (False, True, True, True, None, None, (probe, op, threshold))


def _program(*, sparse: bool = False) -> _core.Program:
    rng = np.random.default_rng(0)
    means = synthetic_means(range(LAYERS), D)
    whitener = synthetic_whitener(range(LAYERS), D, means=means)
    composer = _core.Composer(
        LAYERS, {layer: m.double().numpy() for layer, m in means.items()}, whitener.core,
    )
    composer.add_push(
        {1: np.eye(D)[:2]}, {1: np.array([0.5, -0.25])}, 1.0,
    )
    composer.add_ablate({2: rng.normal(size=(1, D))}, 1.0, _gate("neuron/L1n3", ">", 0.5))
    composer.add_unit("neuron/L1n3", 1, "mlp.act", 3, 4, 16, np.array([0.25]), 1.0)
    if sparse:
        composer.add_unit("neuron/L2n5", 2, "mlp.experts", 5, 6, 64, np.array([0.5]), 1.0)
        composer.add_unit(
            "expert/L2e1", 2, "mlp.experts", 1, 2, 4, np.full(D, 0.1), 0.5, expert=True,
        )
    return composer.finish()


def test_the_wire_lists_writes_then_reads_with_their_controls() -> None:
    program = _program()
    wire = program.to_melatonin_wire(D, SITES, {"local/mood": [1, 3]})
    body = json.loads(wire.json)
    assert body["format"] == 1
    ops = [(a["op"], a["site"]) for a in body["actions"]]
    assert ops == [
        ("scale_shift_units", "blocks.1.mlp.act"),
        ("add", "blocks.1.resid_post"),
        ("project_out", "blocks.2.resid_post"),
        ("add", "blocks.2.resid_post"),
        ("read_units", "blocks.1.mlp.act"),
    ]
    assert body["actions"][0]["positions"] == {"kind": "from_abs", "start": 1}
    assert body["actions"][-1]["positions"] == {"kind": "last"}
    assert all(b.dtype == np.float32 for b in wire.buffers)
    assert wire.num_actions == 5
    assert wire.action_controls == [0, 0, 1, 1, 0]
    assert wire.control_actions == [[0, 1, 4], [2, 3]]
    assert wire.reads() == [
        {"kind": "unit", "unit": ("neuron", 1, 3), "tag": "drowse.read.0", "proj_tag": None},
    ]
    shut = program.frame(prefill=False, gen_step=1, scores={"neuron/L1n3": 0.1})
    fired = program.frame(prefill=False, gen_step=1, scores={"neuron/L1n3": 0.9})
    assert wire.mask(shut) == [True, True, False, False, True]
    assert wire.mask(fired) == [True] * 5
    assert wire.state == []
    with pytest.raises(ValueError):
        wire.mask([True])


def test_sparse_writes_need_their_down_columns_and_an_unnormed_mlp() -> None:
    program = _program(sparse=True)
    assert program.melatonin_down_needed() == {2: [5]}
    with pytest.raises(ValueError, match="no down column for neuron 5"):
        program.to_melatonin_wire(D, SITES)
    down = {2: {5: np.arange(D, dtype=np.float32)}}
    wire = program.to_melatonin_wire(D, SITES, sparse_down=down)
    sites = [(a["op"], a["site"]) for a in json.loads(wire.json)["actions"]]
    assert ("scale_shift_units", "blocks.2.mlp.expert_norm") in sites
    assert ("add", "blocks.2.mlp.out") in sites
    normed = [(2, False, True)] * LAYERS
    with pytest.raises(UnexecutableProgramError) as raised:
        program.to_melatonin_wire(D, normed, sparse_down=down)
    assert isinstance(raised.value, SteeringCompositionError)
    assert raised.value.user_message()[0] == 422


def test_the_target_must_match_the_program() -> None:
    with pytest.raises(ValueError, match="the target has 3 layers"):
        _program().to_melatonin_wire(D, SITES[:3])
    with pytest.raises(ValueError, match="width 16"):
        _program().to_melatonin_wire(16, SITES)


def test_unit_gates_read_as_the_torch_tap_does() -> None:
    neuron = UnitGate("neuron", (2.0, 4.0))
    assert neuron.value(np.array([[[1.0]]])) == 0.5
    assert neuron.value(np.array([-2.0])) == -0.5
    assert UnitGate("expert", (0.0,)).value(np.array([3e-6])) == pytest.approx(3.0)
    gram = np.diag([4.0, 1.0])
    head = UnitGate("head", (2.0,), gram=gram)
    assert head.value(np.array([1.0, 0.0])) == pytest.approx(1.0)
    normed = UnitGate("head", (1.0,), gram=gram, norm=(4.0, 0.0))
    assert normed.value(np.array([1.0, 0.0]), np.full(4, 2.0)) == pytest.approx(1.0)
    assert (normed.kind, normed.scale, normed.norm) == ("head", (1.0,), (4.0, 0.0))
    np.testing.assert_array_equal(normed.gram, gram)
    with pytest.raises(ValueError, match="query"):
        UnitGate("query", (1.0, 1.0))
    with pytest.raises(ValueError, match="2 scale"):
        UnitGate("neuron", (1.0,))


def test_unit_gates_score_as_the_numpy_reading_did() -> None:
    """drowse-core scores a head as the host loop's numpy reading did before
    the scoring moved into Rust: ``sqrt(a @ G @ a)``, over the normed mixer
    output's ``sqrt(o·o/dim + eps)``, over the floored scale."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        m = rng.normal(size=(16, 4))
        gram = m.T @ m
        act = rng.normal(size=4).astype(np.float32)
        proj = rng.normal(size=16).astype(np.float32)
        dim, eps, scale = 16.0, 1e-6, float(rng.uniform(0.1, 3.0))
        a = act.astype(np.float64)
        o = proj.astype(np.float64)
        want = float(np.sqrt(max(float(a @ gram @ a), 0.0)))
        want /= float(np.sqrt(float(o @ o) / dim + eps))
        want /= max(scale, 1e-6)
        got = UnitGate("head", (scale,), gram=gram, norm=(dim, eps)).value(act, proj)
        assert got == pytest.approx(want, rel=1e-13)


def test_the_host_loop_names_a_missing_melatonin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "melatonin", None)
    with pytest.raises(MelatoninImportError, match="melatonin-py"):
        require_melatonin()
