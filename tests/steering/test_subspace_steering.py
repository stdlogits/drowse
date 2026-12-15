"""Plan-level lowering of the dispatch-synthesized merged affine subspace.

Vectors / poles / ``~``/``|`` / ``!`` / affine-``%`` all reach the model as
push and ablation fragments that drowse-core synthesizes per trigger group
into one affine write per layer, lowered to one :class:`AffineOp`.  These
tests pin the lowering — ``eff_along_L = share_L · gain`` (``share_L`` mean-1
normalized; no lever, no ``[0, 1]`` clamp), the κ gain compensation, the
installed ops, and compiled/eager offset parity.  The synthesis math lives in
``test_manifold_math.py`` / ``test_synthesize_subspace.py`` and the core's
``tests/compose.rs``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from drowse import _core
from drowse.steering.hooks import (
    AffineOp,
    SteeringManager,
    SteeringPlan,
    install_persistent_offset_hooks,
)
from drowse.steering.triggers import Trigger
from tests.support.program import (
    Fragments,
    combined_plan,
    eff_along,
    fragments,
    is_pure_push,
)

_DIM = 8
_GAIN = _core.SUBSPACE_GAIN
_CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _seed_rng():
    torch.manual_seed(0)


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / torch.linalg.vector_norm(v)


def _row(v: torch.Tensor) -> torch.Tensor:
    return _unit(v).reshape(1, -1)


def _model_layers(n: int) -> nn.ModuleList:
    return nn.ModuleList([nn.Identity() for _ in range(n)])


def _op(mgr: SteeringManager, layer: int, index: int = 0) -> AffineOp:
    op = mgr.hooks[layer].ops[index]
    assert isinstance(op, AffineOp)
    return op


def _synth(frags: Fragments) -> dict[int, dict[str, Any]]:
    """drowse-core's synthesis of ``frags`` (one group), f64 arrays."""
    def np_map(m: Any) -> dict[int, np.ndarray]:
        return {L: t.detach().double().numpy() for L, t in m.items()}

    return _core.synthesize_subspace(
        [(np_map(b), np_map(c), k) for b, c, k in frags.push],
        [(np_map(d), k) for d, k in frags.ablate],
        np_map(frags.neutral_means), frags.whitener.core,
    )


def _installed(
    frags: Fragments, n_layers: int, *, trigger: Trigger = Trigger.BOTH,
) -> SteeringManager:
    mgr = SteeringManager()
    mgr.install(
        frags.plan(trigger=trigger, n_layers=n_layers), _model_layers(n_layers),
        _CPU, torch.float32,
    )
    return mgr


def _single_layer(layer: int = 0, *, coeff: float = 0.5, coord: float = 1.0) -> Fragments:
    u = _unit(torch.randn(_DIM))
    neutral = 20.0 + torch.randn(_DIM)
    return fragments(
        push=[({layer: _row(u)}, {layer: torch.tensor([coord])}, coeff)],
        neutral_means={layer: neutral},
    )


def _equal_share(layers: tuple[int, ...] = (0, 1, 2), *, coeff: float = 0.5) -> Fragments:
    """One push term spanning ``layers`` with identical per-layer magnitude.

    Every layer gets the same ``share_L = coeff·1.0``, so the **mean-1**
    normalization (``Σ share = n_layers``) leaves each at ``1.0`` — the clean
    substrate for the share-weight arithmetic.
    """
    return fragments(
        push=[(
            {L: _row(torch.randn(_DIM)) for L in layers},
            {L: torch.tensor([1.0]) for L in layers}, coeff,
        )],
        neutral_means={L: 20.0 + torch.randn(_DIM) for L in layers},
    )


def _unequal_share(coords: tuple[float, ...] = (3.0, 1.0), *, coeff: float = 0.5) -> Fragments:
    """One push term with **unequal** per-layer magnitudes ``coeff·|coord|``.

    ``coords = (3, 1)`` ⇒ raw shares ``(1.5, 0.5)``, mean-1 normalized to
    ``(1.5, 0.5)`` (sum already = n_layers) — so the high-signal layer's
    ``eff_along`` exceeds 1 and must NOT be clamped.
    """
    layers = tuple(range(len(coords)))
    return fragments(
        push=[(
            {L: _row(torch.randn(_DIM)) for L in layers},
            {L: torch.tensor([float(c)]) for L, c in zip(layers, coords)}, coeff,
        )],
        neutral_means={L: 20.0 + torch.randn(_DIM) for L in layers},
    )


# ----------------------------------------------------------------- lowering ---

def test_a_group_lowers_to_one_affine_op_per_layer():
    frags = _single_layer(0)
    mgr = _installed(frags, 2)
    assert list(mgr.hooks) == [0]
    op = _op(mgr, 0)
    assert op.control == 0
    synth = _synth(frags)[0]
    # The synthesized target rides through into the push constant.
    expected = eff_along(mgr.plan, 0) * synth["target"] @ synth["basis"]  # type: ignore[arg-type]
    assert op.const is not None
    assert torch.allclose(op.const, torch.from_numpy(expected).float(), atol=1e-5)
    assert op.rows is None  # pure push: no ablation rows


def test_subspace_forces_slow_path():
    mgr = _installed(_single_layer(0), 1)
    assert mgr.all_fast_path() is False


def test_static_steerable_for_affine_both_subspace():
    # An always-active affine subspace is a single static AffineOp on every
    # covered layer, so the gen stays StaticCache / graph-capture eligible.
    mgr = _installed(_equal_share((0, 1, 2)), 3)
    assert mgr.all_fast_path() is False        # it IS steered
    assert mgr.static_steerable() is True       # but statically so
    assert all(h.is_static for h in mgr.hooks.values())


def test_static_steerable_false_when_unsteered():
    # Unsteered is the cheaper ``all_fast_path`` case, not ``static_steerable``.
    mgr = SteeringManager()
    assert mgr.static_steerable() is False
    assert mgr.all_fast_path() is True


def _offset_manager(n_layers: int) -> tuple[SteeringManager, dict[int, torch.Tensor], nn.ModuleList]:
    layers = _model_layers(n_layers)
    buffers, handles = install_persistent_offset_hooks(layers, _DIM, _CPU, torch.float32)
    mgr = SteeringManager()
    mgr.adopt_compiled_offsets(buffers, handles)
    return mgr, buffers, layers


def test_static_plan_rides_the_compiled_offsets():
    # ``all_fast_path`` reports "no transient hook", not "unsteered": a static
    # plan on a session with offset buffers writes them and attaches nothing.
    plan = _single_layer(0).plan()
    mgr, buffers, layers = _offset_manager(1)
    mgr.install(plan, layers, _CPU, torch.float32)
    assert mgr.uses_compiled_offsets
    assert mgr.all_fast_path() is True       # no transient hook...
    assert mgr.static_steerable() is False   # ...so nothing to classify
    assert mgr.plan is plan                  # ...but the steering is live
    offsets = plan.static_offsets()
    assert offsets is not None
    assert torch.equal(buffers[0], offsets[0])


def test_static_steerable_false_for_gated_subspace():
    # A phase-gated trigger keeps the hook on the frame-reading path.
    mgr = _installed(_single_layer(0), 1, trigger=Trigger.AFTER_THINKING)
    assert mgr.static_steerable() is False


def test_custom_trigger_rides_through():
    mgr = _installed(_single_layer(0), 1, trigger=Trigger.AFTER_THINKING)
    plan = mgr.plan
    assert plan is not None
    assert plan.controls[_op(mgr, 0).control] == Trigger.AFTER_THINKING


def test_equal_but_distinct_both_trigger_is_interned():
    # A trigger equal to BOTH but built elsewhere must still take the static
    # path (and qualify for the compiled offsets).
    mgr = _installed(_single_layer(0), 1, trigger=Trigger())
    assert _op(mgr, 0).control == 0
    assert mgr.plan is not None and mgr.plan.controls == (Trigger.BOTH,)
    assert mgr.plan.controls[0] is Trigger.BOTH
    assert mgr.static_steerable() is True


# ------------------------------------------------------------------- gain ---

def test_single_layer_share_one_gives_base_gain():
    # One covered layer ⇒ mean-1 share == 1; no lever, no clamp ⇒
    # eff_along = 1.0 · SUBSPACE_GAIN.
    assert eff_along(_single_layer(0).plan(), 0) == pytest.approx(_GAIN, abs=1e-6)


def test_share_weight_mean_one_across_layers():
    # Equal per-layer magnitude ⇒ each mean-1 share = 1.0 (not 1/3) ⇒
    # eff_along = SUBSPACE_GAIN at every layer — n_layers-invariant.
    plan = _equal_share((0, 1, 2)).plan()
    for L in (0, 1, 2):
        assert eff_along(plan, L) == pytest.approx(_GAIN, rel=1e-5)


def test_n_layers_invariance():
    # A single covered layer and a 4-layer equal-share fit both put ≈ gain on
    # each contributing layer.
    for n in (1, 2, 4):
        plan = _equal_share(tuple(range(n))).plan()
        for L in range(n):
            assert eff_along(plan, L) == pytest.approx(_GAIN, abs=1e-5)


def test_high_share_layer_unclamped_share_weighting():
    # Unequal magnitudes ⇒ the high-signal layer's mean-1 share > 1 and its
    # eff_along is NOT clamped.  share (1.5, 0.5) ⇒ eff_along ratio 3:1.
    plan = _unequal_share((3.0, 1.0)).plan()
    a0, a1 = eff_along(plan, 0), eff_along(plan, 1)
    assert a0 == pytest.approx(1.5 * _GAIN, abs=1e-5)
    assert a1 == pytest.approx(0.5 * _GAIN, abs=1e-5)
    assert a0 / a1 == pytest.approx(3.0, abs=1e-5)


# --------------------------------------------------------------- hot path ---

def test_hot_path_translates_in_subspace_component_by_target():
    # A pure-push affine write translates the in-subspace coord by the fixed
    # offset ``eff·target`` (κ=0 on every push axis): ``coord = q + eff·target``
    # — it preserves ``q`` (the per-token spread) rather than collapsing onto
    # the target.  Base-robust: exact at any gain.
    u = _unit(torch.randn(_DIM))
    neutral = 20.0 + torch.randn(_DIM)
    frags = fragments(
        push=[({0: _row(u)}, {0: torch.tensor([1.0])}, 0.7)],
        neutral_means={0: neutral},
    )
    plan = frags.plan()
    layers = _model_layers(1)
    SteeringManager().install(plan, layers, _CPU, torch.float32)
    eff = eff_along(plan, 0)
    assert eff == pytest.approx(_GAIN, abs=1e-6)  # share == 1
    assert is_pure_push(plan, 0)  # κ=0 on the push axis

    synth = _synth(frags)[0]
    mean = torch.from_numpy(synth["mean"]).float()
    basis = torch.from_numpy(synth["basis"]).float()
    target = torch.from_numpy(synth["target"]).float()
    # Start near neutral so the displacement stays well under the norm_cap.
    hidden = (mean + 0.3 * torch.randn(1, 4, _DIM)).to(torch.float32)
    q_coord = (hidden - mean) @ basis.T
    before = hidden.clone()
    layers[0](hidden)  # Identity forwards → hook mutates in place
    assert not torch.allclose(hidden, before, atol=1e-3)
    coord = (hidden - mean) @ basis.T
    expected = q_coord + eff * target.expand_as(q_coord)
    assert torch.allclose(coord, expected, atol=1e-4)


# -------------------------------------------- compiled / eager push parity ---
#
# The persistent compiled offsets (``SteeringPlan.static_offsets``) and the
# transient :class:`AffineOp` constant are two readings of ONE program write,
# so ``compile=True`` and ``compile=False`` generations steer identically.

def _ablation(layer: int = 0, *, coeff: float = 0.4) -> Fragments:
    """A push term plus an orthogonal ablation term at one layer (κ ≠ 0)."""
    push_dir = torch.zeros(_DIM)
    push_dir[0] = 1.0
    abl_dir = torch.zeros(_DIM)
    abl_dir[1] = 1.0
    return fragments(
        push=[({layer: push_dir.reshape(1, -1)}, {layer: torch.tensor([1.0])}, 0.5)],
        ablate=[({layer: abl_dir.reshape(1, -1)}, coeff)],
        neutral_means={layer: 20.0 + torch.randn(_DIM)},
    )


def _plan(*parts: Fragments) -> SteeringPlan:
    """One plan over every fragment set (equal triggers share one group)."""
    if len(parts) == 1:
        return parts[0].plan()
    return combined_plan([(f, Trigger.BOTH) for f in parts])


def test_static_offsets_match_transient_constant_add():
    # The compiled offset for each layer is the transient op's constant.
    plan = _plan(_unequal_share((3.0, 1.0)))
    mgr = SteeringManager()
    mgr.install(plan, _model_layers(2), _CPU, torch.float32)
    offsets = plan.static_offsets()
    assert offsets is not None
    assert set(offsets) == set(mgr.hooks)
    for L, hook in mgr.hooks.items():
        assert hook.is_static
        const = _op(mgr, L).const
        assert const is not None
        assert torch.equal(offsets[L], const)


def test_static_offsets_sum_the_always_on_writes():
    # Two always-on push sets merge into one group: one write, one offset,
    # which is the sum of what each alone would push.
    a, b = _single_layer(0, coeff=0.5), _single_layer(0, coeff=0.3)
    b.neutral_means = a.neutral_means
    b.whitener = a.whitener
    plan = _plan(a, b)
    mgr = SteeringManager()
    mgr.install(plan, _model_layers(1), _CPU, torch.float32)
    offsets = plan.static_offsets()
    assert offsets is not None
    const = _op(mgr, 0).const
    assert const is not None and torch.allclose(offsets[0], const, atol=1e-6)


def test_static_offsets_are_the_lowered_push():
    plan = _plan(_unequal_share((3.0, 1.0)))
    offsets = plan.static_offsets()
    assert offsets is not None
    assert set(offsets) == {0, 1}
    for L in (0, 1):
        assert eff_along(plan, L) == pytest.approx(_GAIN * (1.5 if L == 0 else 0.5), abs=1e-5)
        assert is_pure_push(plan, L)
        write = plan.program.residual(L)[0]
        assert torch.equal(offsets[L], torch.from_numpy(write["push"]))


def test_installed_op_is_built_from_the_lowering():
    # The ablation rows / scale / mean projection of the installed op are the
    # synthesized frame's nonzero-κ rows, scaled to the user coefficient.
    frags = _ablation(0)
    plan = frags.plan()
    mgr = SteeringManager()
    mgr.install(plan, _model_layers(1), _CPU, torch.float32)
    synth = _synth(frags)[0]
    kappa = torch.from_numpy(synth["kappa"])
    active = kappa != 0
    basis = torch.from_numpy(synth["basis"]).float()
    read = torch.from_numpy(synth["read"]).float()
    mean = torch.from_numpy(synth["mean"]).float()
    op = _op(mgr, 0)
    assert op.rows is not None and op.scale is not None and op.mean_proj is not None
    assert op.reads is not None
    assert torch.allclose(op.rows, basis[active], atol=1e-6)
    assert torch.allclose(op.reads, read[active], atol=1e-6)
    assert torch.allclose(op.scale, kappa[active].float(), atol=1e-6)
    assert torch.allclose(op.mean_proj, mean @ read[active].T, atol=1e-4)


def test_ablation_disqualifies_the_compiled_offsets():
    # An ``!`` ablation makes the injection depend on ``h``: the compiled
    # offsets decline and the transient op carries ablation rows.
    plan = _ablation(0).plan()
    mgr = SteeringManager()
    mgr.install(plan, _model_layers(1), _CPU, torch.float32)
    assert plan.static_offsets() is None
    assert _op(mgr, 0).rows is not None
    assert not is_pure_push(plan, 0)


def test_gain_compensated_kappa_recovers_the_user_coefficient():
    # The lowering divides the requested κ by ``eff_along`` so the kernel's
    # ``along · κ`` product is exactly the user's ablation fraction.
    plan = _ablation(0, coeff=0.4).plan()
    write = plan.program.residual(0)[0]
    assert float(np.abs(write["ablate"]["scale"]).max()) == pytest.approx(0.4, abs=1e-5)


def test_clear_all_drops_the_plan():
    mgr = _installed(_single_layer(0), 1)
    mgr.clear_all()
    assert mgr.plan is None
    assert mgr.hooks == {}


# ----------------------------------------------------------------- gain bound ---

def test_affine_steer_coeff_half_displaces_in_sane_whitened_band():
    """A coefficient-0.5 affine steer on a synthetic whitened subspace displaces
    the in-subspace foot by a whitened amount in ``[1.0, 25.0]`` — bounding both
    the "did nothing" and "blew up" failure modes WITHOUT pinning the exact
    calibration.

    One layer, one direction, isotropic whitener (Σ ≈ I) so the whitened norm ≈
    the Euclidean norm.  The displacement is ``eff_along * target_coord =
    share * SUBSPACE_GAIN * target_coord`` with ``share = 1`` and
    ``target_coord = 0.5``.  The band catches a 10× error in either direction.
    """
    u = _unit(torch.randn(_DIM))
    frags = fragments(
        push=[({0: _row(u)}, {0: torch.tensor([1.0])}, 0.5)],
        neutral_means={0: torch.zeros(_DIM)},
    )
    eff = eff_along(frags.plan(), 0)
    target_coord = _synth(frags)[0]["target"]
    displacement = float(np.abs(eff * target_coord).sum())
    assert 1.0 <= displacement <= 25.0, (
        f"Affine steer with coeff=0.5 produced displacement={displacement:.4f}, "
        f"outside sane band [1.0, 25.0] (eff_along={eff:.4f}, "
        f"target_coord={target_coord.tolist()}, SUBSPACE_GAIN={_GAIN}).  "
        "This catches a >10x miscalibration of SUBSPACE_GAIN."
    )
