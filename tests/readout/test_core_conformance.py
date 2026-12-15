"""The Monitor's readings against drowse-core's f64 host read.

drowse-core owns a geometry probe's attach algebra and holds the reference
read (``_core.GeometryProbe.read``): the whitened projection, foot solve,
cross-layer averaging, nearest ranking, soft assignment and depth
statistics, on the host in f64.  The Monitor reads flat probes on the device
in fp32 (the batched flat engine) and curved probes through that same core
read on fp32 rows.  Over every domain, flat and curved, at random states near
and off each surface, the two must agree to fp32 rounding; the tolerances
leave a wide margin over it so they hold on any BLAS.  States sit near the
surface at a random point, so the foot is unambiguous.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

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
from drowse.geometry.rbf import RbfFitPlan
from drowse.geometry.subspace import LayerSubspace, fit_curved_subspace
from drowse.readout.monitor import Monitor
from tests.support.whitener import synthetic_whitener

DIM = 12
LAYERS = (1, 3, 4)
N_LAYERS = 6
TAU = 2.0 * math.pi


def _grid(lo: float, hi: float, n: int, *, periodic: bool = False) -> list[float]:
    if periodic:
        return [lo + (hi - lo) * i / n for i in range(n)]
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]


def _layouts() -> dict[str, tuple[ManifoldDomain, torch.Tensor]]:
    def grid2(a: list[float], b: list[float]) -> torch.Tensor:
        return torch.tensor([[u, v] for u in a for v in b])

    sphere = [[0.3, 0.0], [0.3, 3.0], [1.2, 1.0], [1.2, 2.6], [1.2, 4.2], [1.2, 5.8],
              [2.0, 0.4], [2.0, 2.5], [2.0, 4.6], [2.8, 1.5]]
    projective = [[0.2, 0.0], [0.9, 0.3], [0.9, 1.6], [0.9, 2.9], [0.9, 4.2],
                  [0.9, 5.5], [1.4, 0.9], [1.4, 3.6], [1.4, 5.0]]
    return {
        "segment": (
            BoxDomain([BoxAxis("u", periodic=False, lo=-1.0, hi=1.0)]),
            torch.tensor(_grid(-1.0, 1.0, 6)).reshape(-1, 1),
        ),
        "square": (
            BoxDomain([BoxAxis("u", periodic=False, lo=-1.0, hi=1.0),
                       BoxAxis("v", periodic=False, lo=-1.0, hi=1.0)]),
            grid2(_grid(-1.0, 1.0, 3), _grid(-1.0, 1.0, 3)),
        ),
        "circle": (
            BoxDomain([BoxAxis("t", periodic=True, period=1.0)]),
            torch.tensor(_grid(0.0, 1.0, 7, periodic=True)).reshape(-1, 1),
        ),
        "torus": (
            BoxDomain([BoxAxis("a", periodic=True, period=TAU),
                       BoxAxis("b", periodic=True, period=TAU)]),
            grid2(_grid(0.0, TAU, 4, periodic=True), _grid(0.0, TAU, 4, periodic=True)),
        ),
        "cylinder": (
            BoxDomain([BoxAxis("a", periodic=True, period=TAU),
                       BoxAxis("h", periodic=False, lo=0.0, hi=1.0)]),
            grid2(_grid(0.0, TAU, 5, periodic=True), _grid(0.0, 1.0, 3)),
        ),
        "sphere": (SphereDomain(2), torch.tensor(sphere)),
        "klein": (
            KleinBottleDomain(),
            grid2(_grid(0.0, TAU, 4, periodic=True), _grid(0.0, TAU, 4, periodic=True)),
        ),
        "projective": (ProjectivePlaneDomain(), torch.tensor(projective)),
    }


def _curved(name: str, seed: int) -> Manifold:
    domain, coords = _layouts()[name]
    coords = domain.clamp_position(coords.to(torch.float32))
    embedded = domain.embed(coords)
    g = torch.Generator().manual_seed(seed)
    m = int(embedded.shape[1])
    layers: dict[int, LayerSubspace] = {}
    shares: dict[int, float] = {}
    for i, layer in enumerate(LAYERS):
        lift = torch.randn(m, DIM, generator=g) * (1.5 + 0.5 * i)
        bend = torch.randn(m, DIM, generator=g) * 0.3
        cents = embedded @ lift + (embedded ** 2) @ bend
        cents = cents + 0.2 * torch.randn(DIM, generator=g) + 0.5 * i
        sub = fit_curved_subspace(cents, embedded, n_components=4).subspace
        params, _rw, _pc = sub.rbf_params()
        log_sigma = torch.log(0.15 + 0.1 * torch.rand(params.shape[0], 1, generator=g))
        sigma = RbfFitPlan.build(params).fit(log_sigma)
        sub.sigma_rbf_weights, sub.sigma_poly_coeffs = sigma.weights, sigma.poly
        layers[layer] = sub
        shares[layer] = 0.6 + 0.3 * i
    return Manifold(
        name=name, domain=domain, node_labels=[f"n{k}" for k in range(coords.shape[0])],
        node_coords=coords, layers=layers, mahalanobis_share=shares,
        origin={layer: coords[0].clone() for layer in layers},
    )


def _flat(rank: int, seed: int) -> Manifold:
    g = torch.Generator().manual_seed(seed)
    k = rank + 3
    rc = torch.randn(k, rank, generator=g) * 2.0
    layers: dict[int, LayerSubspace] = {}
    shares: dict[int, float] = {}
    for i, layer in enumerate(LAYERS):
        q, _ = torch.linalg.qr(torch.randn(DIM, rank, generator=g))
        basis = q.T.contiguous()
        mean = 0.3 * torch.randn(DIM, generator=g) + i
        layers[layer] = LayerSubspace.affine(mean, basis, basis.clone(), node_coords=rc)
        shares[layer] = 0.6 + 0.3 * i
    return Manifold(
        name=f"flat{rank}", domain=CustomDomain(rank),
        node_labels=[f"n{j}" for j in range(k)], node_coords=rc, layers=layers,
        mahalanobis_share=shares,
    )


CASES = [*_layouts(), "flat1", "flat3"]


def _manifold(case: str) -> Manifold:
    if case.startswith("flat"):
        return _flat(int(case[4:]), seed=7)
    return _curved(case, seed=sum(map(ord, case)))


def _states(m: Manifold, n: int, seed: int) -> list[dict[int, torch.Tensor]]:
    """States near each layer's surface at one random point, a few off it."""
    g = torch.Generator().manual_seed(seed)
    out = []
    domain = m.domain
    for i in range(n):
        k = int(torch.randint(len(m.node_labels), (1,), generator=g))
        j = int(torch.randint(len(m.node_labels), (1,), generator=g))
        t = float(torch.rand(1, generator=g)) * 0.4
        point = (1 - t) * m.node_coords[k] + t * m.node_coords[j]
        off = 0.03 if i % 3 else 0.4
        state = {}
        for layer, sub in m.layers.items():
            if sub.is_affine:
                h = sub.eval_at(point)
            else:
                h = sub.eval_at(domain.embed(domain.clamp_position(point)))
            state[layer] = h + off * torch.randn(DIM, generator=g)
        out.append(state)
    return out


def _embedded(m: Manifold, coords: Any) -> torch.Tensor:
    return m.domain.embed(torch.tensor(list(coords), dtype=torch.float64))


@pytest.mark.parametrize("case", CASES)
def test_engine_readings_match_the_core_host_read(case: str) -> None:
    m = _manifold(case)
    mon = Monitor(whitener=synthetic_whitener(m.layers, DIM, seed=5), n_layers=N_LAYERS)
    mon.add_probe("p", m, top_n=4)
    probe = mon.attached_probes()["p"]
    for state in _states(m, 9, seed=3):
        torch_read = mon.score_single_token(state)["p"]
        core = probe.core.read(
            {L: h.double().numpy() for L, h in state.items()}, n_layers=N_LAYERS,
        )
        assert torch_read.fraction == pytest.approx(core["fraction"], abs=2e-3)
        for layer, value in torch_read.fraction_per_layer.items():
            assert value == pytest.approx(core["fraction_per_layer"][layer], abs=2e-3)
        # The ranking is the core's up to near-ties; distances in label spacings.
        distances = core["distances"]
        for label, d in torch_read.nearest:
            want = distances[probe.label_to_candidate_idx[label]] / probe.label_scale
            assert d == pytest.approx(want, rel=2e-3, abs=1e-4)
        ranked = sorted(distances)[: len(torch_read.nearest)]
        got = [distances[probe.label_to_candidate_idx[label]] for label, _ in torch_read.nearest]
        assert got == pytest.approx(ranked, rel=2e-3, abs=1e-4)
        probabilities = core["probabilities"]
        assert probabilities is not None
        for label, p in torch_read.assignment:
            assert p == pytest.approx(probabilities[probe.label_to_candidate_idx[label]], abs=2e-3)
        e_torch, e_core = _embedded(m, torch_read.coords), _embedded(m, core["coords"])
        assert float((e_torch - e_core).norm()) <= 5e-3 * max(1.0, float(e_core.norm()))
        assert torch_read.membership == pytest.approx(core["membership"], abs=5e-3)
        assert torch_read.residual == pytest.approx(core["residual"], abs=5e-3, rel=5e-3)
        assert torch_read.depth_com == pytest.approx(core["depth_com"], abs=5e-3)
        assert torch_read.depth_spread == pytest.approx(core["depth_spread"], abs=5e-3)


@pytest.mark.parametrize("case", ["segment", "torus", "sphere", "flat3"])
def test_planned_gate_scalars_match_the_core_gate_value(case: str) -> None:
    """Every gate channel the Monitor's planned per-token scoring serves is
    the scalar drowse-core reads from the same state."""
    m = _manifold(case)
    mon = Monitor(whitener=synthetic_whitener(m.layers, DIM, seed=5))
    mon.add_probe("p", m)
    probe = mon.attached_probes()["p"]
    keys = {
        "p", "p[1]", "p:fraction", "p:membership",
        "p@n0", "p@n2", "p@neutral", "p~n1", "p~neutral", "p@missing",
    }
    plan = mon.plan_gate_scalars(keys)
    for state in _states(m, 4, seed=11):
        scores = mon.score_planned_gate_scalars(state, plan)
        host = {L: h.double().numpy() for L, h in state.items()}
        for key in sorted(keys):
            want = probe.core.gate_value(host, key)
            if want is None:
                assert key not in scores, key
                continue
            assert scores[key] == pytest.approx(want, abs=5e-3, rel=5e-3), key


def test_a_read_that_saw_some_layers_averages_over_them() -> None:
    m = _manifold("circle")
    mon = Monitor(whitener=synthetic_whitener(m.layers, DIM, seed=5), n_layers=N_LAYERS)
    mon.add_probe("p", m)
    probe = mon.attached_probes()["p"]
    state = _states(m, 1, seed=2)[0]
    partial = {L: h for L, h in state.items() if L != LAYERS[1]}
    torch_read = mon.score_single_token(partial)["p"]
    core = probe.core.read({L: h.double().numpy() for L, h in partial.items()})
    assert set(core["fraction_per_layer"]) == set(partial)
    assert torch_read.fraction == pytest.approx(core["fraction"], abs=2e-3)
    e_torch, e_core = _embedded(m, torch_read.coords), _embedded(m, core["coords"])
    assert float((e_torch - e_core).norm()) <= 5e-3
    assert probe.core.read({0: state[LAYERS[0]].double().numpy()})["empty"]


def _flat_at(coords: torch.Tensor, seed: int, name: str) -> Manifold:
    """A flat probe with nodes at ``coords`` ``(K, R)`` on every layer."""
    g = torch.Generator().manual_seed(seed)
    rank = int(coords.shape[1])
    layers: dict[int, LayerSubspace] = {}
    for i, layer in enumerate(LAYERS):
        q, _ = torch.linalg.qr(torch.randn(DIM, rank, generator=g))
        basis = q.T.contiguous()
        layers[layer] = LayerSubspace.affine(
            torch.full((DIM,), float(i)), basis, basis.clone(), node_coords=coords,
        )
    return Manifold(
        name=name, domain=CustomDomain(rank), node_labels=[f"{name}{j}" for j in range(len(coords))],
        node_coords=coords, layers=layers, mahalanobis_share=dict.fromkeys(LAYERS, 1.0),
    )


def test_ties_rank_in_candidate_order_and_never_past_a_probe_s_labels() -> None:
    """Regression (the GPU dashboard gate's ``IndexError``): the flat engine
    ranks each probe's candidates in a grid padded to the roster's widest
    probe. Two tight node pairs far apart send a state at one pair to
    assignment probability exactly 0 on the other, tied with the padding;
    ``torch.topk`` broke the tie toward padding slots on CUDA (and on wide
    rows on CPU), indices past the probe's labels. Ties now rank in candidate
    order, as drowse-core's ``rank_largest`` does."""
    pairs = torch.tensor([[0.0], [0.1], [20.0], [20.1]])
    wide = torch.linspace(-50.0, 50.0, 300).reshape(-1, 1)
    small, big = _flat_at(pairs, seed=1, name="a"), _flat_at(wide, seed=2, name="w")
    mon = Monitor(whitener=synthetic_whitener(small.layers, DIM, seed=5), n_layers=N_LAYERS)
    mon.add_probe("pairs", small, top_n=4)
    mon.add_probe("wide", big, top_n=12)
    probe = mon.attached_probes()["pairs"]
    for at in (0, 2):
        state = {L: sub.eval_at(pairs[at]) for L, sub in small.layers.items()}
        reading = mon.score_single_token(state)["pairs"]
        core = probe.core.read({L: h.double().numpy() for L, h in state.items()}, n_layers=N_LAYERS)
        probabilities = core["probabilities"]
        assert probabilities is not None
        assert sum(p == 0.0 for p in probabilities) >= 2  # the far pair underflows
        order = sorted(range(len(probabilities)), key=lambda c: (-probabilities[c], c))[:4]
        assert [label for label, _ in reading.assignment] == [probe.candidate_labels[c] for c in order]
        nearest = sorted(range(len(probabilities)), key=lambda c: (core["distances"][c], c))[:4]
        assert [label for label, _ in reading.nearest] == [probe.candidate_labels[c] for c in nearest]
