"""A gated sparse write that is shut does not materialize the dense MoE
``mlp.act`` in a long prefill.

melatonin builds a MoE layer's dense ``mlp.act`` (``[B, T, E·I]``) only when
an active action on it selects a position this forward (its ``has_site``
active-mask gating). The host loop leaves a gated term's actions inactive
until its gate fires, and no gate fires in a prefill, so a 512-token prefill
under ``!neuron/…@when:…`` allocates what an unsteered one does; forcing the
same actions on allocates the dense activation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from drowse.generation.melatonin import MelatoninSteering
from tests.melatonin.conftest import parity_family
from tests.support.tiny_models import write_tiny_checkpoint

pytestmark = pytest.mark.melatonin

T = 512
EXPERTS, WIDTH = 64, 64


@pytest.fixture(scope="module")
def wide_moe(melatonin: Any, tmp_path_factory: pytest.TempPathFactory) -> Any:
    from drowse.session.session import DrowseSession

    path: Path = write_tiny_checkpoint(
        tmp_path_factory.mktemp("wide-moe") / "qwen3_moe",
        parity_family("qwen3_moe", num_experts=EXPERTS, moe_intermediate_size=WIDTH),
    )
    session = DrowseSession.from_pretrained(str(path), device="cpu", probes=[])
    try:
        yield session, melatonin.Model.load(str(path))
    finally:
        session.close()


def _peak(model: Any, run: Any) -> int:
    model.reset_pool_peak()
    run()
    return int(model.memory_stats()["pool_peak_allocated_bytes"])


def test_a_shut_gate_keeps_the_dense_moe_activation_out_of_a_long_prefill(wide_moe: Any) -> None:
    session, model = wide_moe
    with session.steering("!neuron/L1n5@when:head/L0h0>0.5 + 0.5 !expert/L2e3@response"):
        program = session._steering.plan.program
    steering = MelatoninSteering(model, program, max_seq=T + 8)
    ops = [(a["op"], a["site"]) for a in json.loads(steering.wire.json)["actions"]]
    assert ("scale_shift_units", "blocks.1.mlp.act") in ops
    ids = [int(i) for i in np.random.default_rng(0).integers(3, 250, size=T)]

    def bare() -> None:
        model.forward([ids], session=model.new_session(T + 8), return_logits=False)

    def steered() -> None:
        steering.reset()
        steering.forward(ids, prefill=True, gen_step=0, return_logits=False)

    def forced() -> None:
        steering.session.reset()
        steering.prepared.set_all_active(True)
        model.forward_prepared(
            [ids], prepared=steering.prepared, session=steering.session, return_logits=False,
        )

    bare()  # warm the pool and the pipelines
    base, shut, active = _peak(model, bare), _peak(model, steered), _peak(model, forced)
    dense = T * EXPERTS * WIDTH * 4
    print(  # noqa: T201 — the parity run reports its numbers
        f"pool peak at T={T}: bare {base / 2**20:.2f} MiB, gate shut {shut / 2**20:.2f} MiB, "
        f"forced active {active / 2**20:.2f} MiB (dense mlp.act {dense / 2**20:.2f} MiB)"
    )
    mask = steering.records[0].mask
    assert not any(mask[i] for i in steering.wire.control_actions[1])
    assert shut - base < dense // 4
    assert active - shut >= dense
