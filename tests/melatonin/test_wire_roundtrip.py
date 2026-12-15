"""melatonin's own decoder takes drowse's emitted wire as written.

``HookProgram.from_wire`` (melatonin's single decoder, with
``deny_unknown_fields``) decodes every action drowse emits, its re-encoding
(``to_wire``) keeps the action count and order, and a program prepared from
the wire exposes one active-mask entry per action.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from drowse.generation.melatonin import layer_sites

pytestmark = pytest.mark.melatonin

EXPRESSIONS = {
    "qwen3": "0.5 local/temp%hot + 0.5 !a@when:local/mood:fraction>0.3 + !neuron/L1n3"
             " + 0.3 b@when:head/L2h1>0.5",
    "gemma3_text": "!head/L1h0 + 0.3 a@when:head/L2h1>0.5",
    "qwen3_moe": "!neuron/L1n5 + 0.5 !expert/L2e3@when:expert/L3e2>0.2 + 0.3 a",
}


@pytest.mark.parametrize("family", list(EXPRESSIONS))
def test_melatonin_decodes_the_emitted_wire(
    melatonin: Any, parity_rigs: dict[str, Any], family: str,
) -> None:
    session, model = parity_rigs[family]
    with session.steering(EXPRESSIONS[family]):
        program = session._steering.plan.program
    probes = {n: p.core.layers for n, p in session.monitor.attached_probes().items()}
    down = {
        layer: dict(zip(ns, model.neuron_weights(layer, list(ns))["down"]))
        for layer, ns in program.melatonin_down_needed().items()
    }
    wire = program.to_melatonin_wire(
        int(model.info["hidden_size"]), layer_sites(model), probes, down,
    )
    emitted = json.loads(wire.json)
    assert emitted["format"] == melatonin.HOOK_PROGRAM_WIRE_VERSION == 1
    hp = melatonin.HookProgram.from_wire(wire.json, wire.buffers)
    assert hp.num_actions == len(emitted["actions"]) == wire.num_actions
    again, buffers = hp.to_wire()
    decoded = json.loads(again)["actions"]
    assert [(a["op"], a["site"]) for a in decoded] == [
        (a["op"], a["site"]) for a in emitted["actions"]
    ]
    for ours, theirs in zip(emitted["actions"], decoded):
        for key, value in ours.items():
            if key.endswith("buf_idx"):
                np.testing.assert_array_equal(
                    buffers[theirs[key]], wire.buffers[value],
                )
            elif key == "uniforms":  # melatonin keeps all eight, zero-padded
                assert theirs[key] == value + [0] * (8 - len(value)), (ours, theirs)
            else:
                assert theirs[key] == value, (key, ours, theirs)
    assert json.loads(again).get("state_slots", {}) == emitted.get("state_slots", {})
    prepared = model.prepare_hooks_from_wire(wire.json, wire.buffers)
    assert prepared.num_actions == wire.num_actions
    prepared.set_active(wire.mask(program.frame(prefill=True)))
