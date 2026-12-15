"""The torch executor against drowse-core's f64 reference executor.

A steering :class:`~drowse.steering.hooks.SteeringPlan` carries one
backend-neutral ``_core.Program``; the hooks run it in torch, the core's
``reference`` runs it in f64 (``Program.reference_residual`` /
``reference_units``).  Here both run the same programs — a curved term over
every domain plus affine pushes and ablations at its layers, each on its own
trigger — across a sequence of random forwards (a multi-row prefill, then
one-row decode steps carrying the curved feet), and must agree.  Two
properties ride along: ``along = 0`` with ``onto = 0`` is the identity, and
the residual transport preserves the off-surface residual's norm.
"""
from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from drowse import _core
from drowse.geometry.domains import (
    BoxAxis,
    BoxDomain,
    CustomDomain,
    KleinBottleDomain,
    ManifoldDomain,
    ProjectivePlaneDomain,
    SphereDomain,
)
from drowse.geometry.manifold import Manifold
from drowse.geometry.subspace import fit_curved_subspace
from drowse.steering.composer import PlanBuilder
from drowse.steering.hooks import (
    CurvedOp,
    SteeringHook,
    SteeringManager,
    SteeringPlan,
    UnitHook,
    _Forward,
)
from drowse.steering.triggers import Trigger
from tests.support.manifolds import stamp_current_geometry
from tests.support.whitener import synthetic_means, synthetic_whitener

_D = 8
_LAYERS = (0, 1)
_CPU = torch.device("cpu")


def _grid(lo: float, hi: float) -> list[list[float]]:
    return [
        [lo + (hi - lo) * (i + 0.5) / 3, lo + (hi - lo) * (j + 0.3) / 3]
        for i in range(3) for j in range(3)
    ]


def _domains() -> dict[str, tuple[ManifoldDomain, list[list[float]]]]:
    return {
        "loop": (
            BoxDomain([BoxAxis("t", periodic=True, period=1.0)]),
            [[i / 6] for i in range(6)],
        ),
        "box": (
            BoxDomain([BoxAxis("u", periodic=False, lo=0.0, hi=1.0),
                       BoxAxis("v", periodic=False, lo=0.0, hi=1.0)]),
            _grid(0.0, 1.0),
        ),
        "sphere": (
            SphereDomain(2),
            [[0.4 + 0.25 * (i // 3), 2 * math.pi * (i % 3) / 3 + 0.2 * (i // 3)] for i in range(9)],
        ),
        "klein": (KleinBottleDomain(), _grid(0.0, 2 * math.pi)),
        "projective": (
            ProjectivePlaneDomain(),
            [[0.3 + 0.3 * (i // 3), 2 * math.pi * (i % 3) / 3 + 0.1] for i in range(9)],
        ),
        "custom": (CustomDomain(2), _grid(-1.0, 1.0)),
    }


def _manifold(name: str, means: dict[int, torch.Tensor]) -> Manifold:
    """A curved fit over ``name``'s domain: centroids are the neutral mean
    plus twice the embedded node coordinates (in the leading dims), with a
    little noise, so the surface bends in every embedded direction."""
    domain, coords = _domains()[name]
    node_coords = torch.tensor(coords, dtype=torch.float32)
    params = domain.embed(node_coords)
    g = torch.Generator().manual_seed(5)
    layers = {}
    for L in _LAYERS:
        centroids = means[L].expand(len(coords), _D).clone()
        centroids[:, : params.shape[1]] += (2.0 + 0.5 * L) * params
        centroids += 0.05 * torch.randn(centroids.shape, generator=g)
        layers[L] = fit_curved_subspace(
            centroids, params, neutral_mean=means[L],
            n_components=min(4, len(coords) - 1),
        ).subspace
    manifold = stamp_current_geometry(Manifold(
        name=name, domain=domain, node_labels=[f"n{i}" for i in range(len(coords))],
        node_coords=node_coords, layers=layers, feature_space="raw",
    ))
    manifold.origin = {L: node_coords[0].clone() for L in _LAYERS}
    return manifold


def _baseline() -> tuple[dict[int, torch.Tensor], Any]:
    means = synthetic_means(_LAYERS, _D)
    return means, synthetic_whitener(_LAYERS, _D, means=means)


def _plan(domain: str, *, along: float = 0.4, onto: float = 0.3) -> SteeringPlan:
    """A curved term on ``domain`` (generated tokens only) plus, at its
    layers, an always-on push, a gated push and a windowed ablation."""
    means, whitener = _baseline()
    g = torch.Generator().manual_seed(9)
    builder = PlanBuilder(n_layers=len(_LAYERS), means=means, whitener=whitener)
    builder.add_manifold(
        domain, _manifold(domain, means), "n4", along, onto, trigger=Trigger.GENERATED_ONLY,
    )

    def directions() -> dict[int, torch.Tensor]:
        return {L: torch.randn(_D, generator=g) for L in _LAYERS}

    builder.add_vector("v", directions(), 0.3)
    builder.add_vector("w", directions(), -0.2, trigger=Trigger.when("p", ">", 0.0))
    builder.add_ablation("!a", directions(), 0.8, trigger=Trigger(first_n=2))
    return builder.build()


def _state(rng: random.Random, step: int) -> dict[str, Any]:
    if step == 0:
        return {"prefill": True, "gen_step": 0}
    return {
        "thinking": rng.random() < 0.3,
        "gen_step": step - 1,
        "scores": {"p": rng.uniform(-1.0, 1.0)},
    }


@pytest.mark.parametrize("domain", sorted(_domains()))
def test_the_hooks_run_the_program_the_reference_runs(domain: str) -> None:
    plan = _plan(domain)
    program = plan.program
    assert len(plan.controls) == 4
    kinds = {w["kind"] for L in plan.layers for w in program.residual(L)}
    assert kinds == {"curved", "affine"}
    mgr = SteeringManager()
    mods = nn.ModuleList([nn.Identity() for _ in _LAYERS])
    mgr.install(plan, mods, _CPU, torch.float32)
    means, _ = _baseline()
    rng = random.Random(3)
    g = torch.Generator().manual_seed(11)
    feet: dict[int, list[Any]] = {L: [None] * len(program.state_lens) for L in _LAYERS}
    fired = 0
    for step in range(8):
        state = _state(rng, step)
        mgr.begin_forward(sink_column=0 if step == 0 else None, **state)
        frame = list(mgr.frame)
        fired += sum(frame[1:])
        rows = 5 if step == 0 else 1
        for L in _LAYERS:
            # Near the surface: a foot driven onto a sphere chart's pole has
            # an arbitrary longitude, which fp32 and f64 resolve differently.
            h = means[L] + 0.5 * torch.randn(1, rows, _D, generator=g)
            want, feet[L] = program.reference_residual(
                L, h.reshape(rows, _D).double().numpy(), frame, feet[L],
            )
            got = h.clone()
            mods[L](got)
            scale = max(1.0, float(h.norm(dim=-1).max()))
            err = float(np.abs(got.reshape(rows, _D).double().numpy() - want).max())
            assert err <= 2e-4 * scale, (domain, step, L, err)
        torch_feet = [f for f in mgr._state.feet if f is not None]
        core_feet = [f for L in _LAYERS for f in feet[L] if f is not None]
        assert len(torch_feet) == len(core_feet)
    assert fired, "the random frames never turned a control on"


@pytest.mark.parametrize("domain", sorted(_domains()))
def test_along_and_onto_zero_is_the_identity(domain: str) -> None:
    """A curved write with no slide and no collapse leaves ``h`` alone — the
    GN foot is re-found, transported onto itself, and the residual kept —
    in both executors."""
    plan = _plan(domain, along=0.25, onto=0.0)
    program = plan.program
    for L in _LAYERS:
        write = dict(next(w for w in program.residual(L) if w["kind"] == "curved"))
        write["along"], write["onto"] = 0.0, 0.0
        state = _Forward()
        state.frame = (True,) * len(plan.controls)
        state.feet = [None] * len(program.state_lens)
        hook = SteeringHook(state)
        hook.recompose((CurvedOp(write, device=_CPU),))
        means, _ = _baseline()
        h = means[L] + torch.randn(1, 6, _D, generator=torch.Generator().manual_seed(L))
        got = h.clone()
        hook.hook_fn(None, None, got)
        assert torch.allclose(got, h, atol=2e-5 * float(h.norm(dim=-1).max()))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_the_transport_preserves_the_norm_and_turns_the_frame(n: int) -> None:
    """The residual transport is a rotation: it keeps ``‖Hn‖``, carries the
    old tangent frame onto the new one, and is the identity between equal
    frames (what makes ``along = 0`` exact)."""
    from drowse.geometry.inject import _frame_rotation_transport, _orthonormalize_columns

    g = torch.Generator().manual_seed(n)
    R = 6
    j_old = torch.randn(4, R, n, generator=g)
    j_new = j_old + 0.4 * torch.randn(4, R, n, generator=g)
    hn = torch.randn(4, R, generator=g)
    moved = _frame_rotation_transport(hn, j_old, j_new)
    assert torch.allclose(moved.norm(dim=-1), hn.norm(dim=-1), rtol=1e-5)
    qa, qb = _orthonormalize_columns(j_old), _orthonormalize_columns(j_new)
    for i in range(n):
        turned = _frame_rotation_transport(qa[..., i], j_old, j_new)
        # The image lies in the new tangent span.
        inside = (qb @ (qb.transpose(-1, -2) @ turned.unsqueeze(-1))).squeeze(-1)
        assert torch.allclose(turned, inside, atol=1e-5)
    # n ≤ 2 takes the closed-form principal pairs, identity to fp32
    # rounding (up to ~2e-5 on x86 CPU, ~7e-6 on Apple); n ≥ 3 the SVD,
    # whose fp32 angles near 0 carry ~√eps of noise.
    tol = 1e-4 if n <= 2 else 1e-3
    assert torch.allclose(_frame_rotation_transport(hn, j_old, j_old), hn, atol=tol)


def test_dense_unit_writes_match_the_reference() -> None:
    """Dense unit ablations (two triggers, one site): the pre-hook and the
    reference agree on random frames, the sink column held."""
    composer = _core.Composer(4, {})
    rng = np.random.default_rng(2)
    width = 16
    composer.add_unit("!neuron/L1n3", 1, "mlp.act", 3, 4, width, rng.normal(size=1), 1.0)
    composer.add_unit(
        "!head/L1h1", 1, "mlp.act", 8, 12, width, rng.normal(size=4), 0.6,
        Trigger.GENERATED_ONLY.wire(),
    )
    program = composer.finish()
    plan = SteeringPlan(program, {})
    from drowse.steering.hooks import UnitOp

    ops = tuple(UnitOp.from_program(w, device=_CPU, dtype=torch.float32) for w in program.units(1))
    state = _Forward()
    hook = UnitHook(nn.Identity(), state)
    hook.recompose(ops)
    for prefill, sink in ((True, 0), (False, None), (False, 0)):
        state.frame = tuple(program.frame(prefill=prefill))
        state.sink_column = sink
        x = torch.from_numpy(rng.normal(size=(1, 5, width))).float()
        want = program.reference_units(
            1, "mlp.act", x[0].double().numpy(), list(state.frame), sink,
        )
        got = x.clone()
        hook.hook_fn(None, (got,))
        assert np.allclose(got[0].double().numpy(), want, atol=1e-5)
    assert plan.controls == (Trigger.BOTH, Trigger.GENERATED_ONLY)
