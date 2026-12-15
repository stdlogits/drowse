"""Live parity: drowse's torch executor against melatonin through the wire.

Each case composes one expression on a tiny CPU fp32 drowse session,
generates 32 greedy tokens there, and replays the run on melatonin-py
(Metal) through ``Program.to_melatonin_wire`` and the host loop
(:mod:`drowse.generation.melatonin`). Compared per forward: every layer's
``resid_post``, the last-position logits, the greedy token (teacher-forced
and free-running), the frame the controls evaluated to, and the gate
scores read back.

The expressions follow ``tests/fixtures/recipe_chips.json``'s shapes on what
a tiny model has: registered vectors ``a``–``d`` instead of concept packs,
``local/mood`` (a fitted PCA axis, attached as a probe) and ``local/temp``
(an authored open curve) instead of the default manifolds, and units by
their tiny addresses. Lens and SAE atoms need artifacts the tiny models do
not have.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tests.melatonin.parity import compare, rel, run_melatonin, run_torch

pytestmark = pytest.mark.melatonin

#: ``(id, family, expression, gated)``; a gated case must see its gates both
#: fire and stay shut over the run.
AFFINE_CASES = [
    ("qwen3-full-ablations", "qwen3", "!a + !neuron/L1n3 + !head/L2h0", False),
    ("qwen3-partial-ablations", "qwen3",
     "0.5 !a{1-2}@before + 0.5 !head/L2h0@response + 0.25 !b", False),
    ("qwen3-pushes-positions", "qwen3",
     "0.5 local/mood%angry + 0.3 a{0-1} - 0.35 neuron/L1n4 + 0.4 b@response", False),
    ("qwen3-signed", "qwen3", "-0.5 a - 0.5 !b", False),
    ("qwen3-gates-windows", "qwen3",
     "0.8 a@when:local/mood:fraction>0.25 + 0.2 b@after:4 + 0.4 c@first:3"
     " + 0.5 d@when:neuron/L1n3>=0.1 + !head/L2h0@when:head/L1h1>0.5", True),
    ("qwen3-projections", "qwen3", "0.4 a~b - 0.6 b|a@after:4", False),
    ("gemma3-ablations", "gemma3_text", "!a + !neuron/L1n3 + 0.5 !head/L2h0", False),
    ("gemma3-head-tap-gates", "gemma3_text",
     "2 a@when:head/L1h1>0.5 + !neuron/L2n5@when:neuron/L1n3>0.1 + 0.3 b@after:4", True),
    ("moe-sparse-ablations", "qwen3_moe",
     "!neuron/L1n5 + 0.5 !expert/L2e3 + 0.5 !neuron/L2n40@response + 0.3 a", False),
    ("moe-expert-gates", "qwen3_moe",
     "!expert/L1e1@when:head/L0h0>0.5 + 0.5 a@when:expert/L3e2>0.2", True),
]

CURVED_CASES = [
    ("qwen3-curved", "qwen3", "0.5 local/temp%hot", False),
    ("qwen3-curved-gated", "qwen3",
     "0.5 local/temp%hot@when:neuron/L1n3>=0.1 + 0.3 a@response", True),
]


def _gates_mixed(frames: list[list[bool]], program: Any) -> bool:
    """Whether some gated control fired and some stayed shut on a decode
    step (no gate fires in the prefill: it has no last forward)."""
    gated = [i for i, c in enumerate(program.controls) if c[6] is not None]
    seen = {frame[i] for frame in frames[1:] for i in gated}
    return seen == {True, False}


def _steered(model: Any, t: Any) -> float:
    """How far the torch run's logits are from melatonin's unsteered ones."""
    ids = [tok for step in t.ids for tok in step]
    out = np.asarray(model.forward([ids]).logits, dtype=np.float64)[0]
    ends = np.cumsum([len(step) for step in t.ids]) - 1
    return max(rel(t.logits[i], out[end]) for i, end in enumerate(ends))


def _check(rig: tuple[Any, Any], expr: str, gated: bool, tol: float) -> Any:
    session, model = rig
    t = run_torch(session, expr)
    m = run_melatonin(model, t)
    p = compare(t, m)
    print(  # noqa: T201 — the parity run reports its numbers
        f"{expr}: {p.summary()}")
    assert _steered(model, t) > 1e-3, "the expression did not steer"
    assert m.frames[0] == t.frames[0]
    assert m.scores[0] is None, "no gate reads before the first forward"
    assert p.frames_match, (t.frames, m.frames)
    if gated:
        assert _gates_mixed(t.frames, t.program), t.frames
    assert p.resid <= tol and p.logits <= tol, p.summary()
    assert p.score_err <= 1e-4, p.summary()
    assert p.tokens_match and p.generated_match, (t.tokens, m.argmax, m.generated)
    assert len(t.tokens) == 32
    return t, m


@pytest.mark.parametrize(
    "family,expr,gated", [c[1:] for c in AFFINE_CASES], ids=[c[0] for c in AFFINE_CASES],
)
def test_affine_and_unit_writes_match_torch(
    parity_rigs: dict[str, Any], family: str, expr: str, gated: bool,
) -> None:
    _check(parity_rigs[family], expr, gated, 1e-5)


@pytest.mark.parametrize(
    "family,expr,gated", [c[1:] for c in CURVED_CASES], ids=[c[0] for c in CURVED_CASES],
)
def test_curved_writes_match_torch_and_the_reference(
    parity_rigs: dict[str, Any], family: str, expr: str, gated: bool,
) -> None:
    """End to end against torch at 2e-3 (torch's fp32 curved op sits ~3e-5
    off the f64 reference per row, and the layers compound it); layer by
    layer, melatonin's curved write on its own residual against the f64
    reference at 1e-5, the foot carried from forward to forward."""
    session, model = parity_rigs[family]
    t = run_torch(session, expr)
    n_layers = int(model.info["num_layers"])
    pre_sites = tuple(
        f"blocks.{layer}.{site}" for layer in range(n_layers) for site in ("resid_mid", "mlp.out")
    )
    m = run_melatonin(model, t, extra_reads=pre_sites)
    p = compare(t, m)
    print(  # noqa: T201 — the parity run reports its numbers
        f"{expr}: {p.summary()}")
    assert p.frames_match, (t.frames, m.frames)
    if gated:
        assert _gates_mixed(t.frames, t.program), t.frames
    assert p.resid <= 2e-3 and p.logits <= 2e-3, p.summary()
    assert p.tokens_match and p.generated_match, (t.tokens, m.argmax, m.generated)

    # Layer-local against the f64 reference: replay once more, reading each
    # curved layer's input (resid_mid + mlp.out) and output.
    program = t.program
    steering = m.steering
    steering.reset()
    feet: list[Any] = [None] * len(program.state_lens)
    worst = 0.0
    for step, ids in enumerate(t.ids):
        out = steering.forward(ids, prefill=step == 0, gen_step=step)
        frame = steering.records[-1].frame
        for layer in program.layers():
            if not any(w["kind"] == "curved" for w in program.residual(layer)):
                continue
            pre = (
                np.asarray(out.reads[f"blocks.{layer}.resid_mid"], dtype=np.float64)[0]
                + np.asarray(out.reads[f"blocks.{layer}.mlp.out"], dtype=np.float64)[0]
            )
            want, feet = program.reference_residual(layer, pre, frame, feet)
            got = np.asarray(out.reads[f"blocks.{layer}.resid_post"], dtype=np.float64)[0]
            worst = max(worst, rel(got, want))
    print(  # noqa: T201 — the parity run reports its numbers
        f"{expr}: layer-local vs f64 reference {worst:.1e}")
    assert worst <= 1e-5
