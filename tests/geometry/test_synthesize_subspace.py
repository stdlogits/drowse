"""Dispatch-time subspace synthesis (drowse-core ``compose::synth``).

Pure CPU tests of the synthesis every affine steering group runs: composing
an active steering term set (any-rank affine push fragments + ablation
directions) into one affine subspace per layer with an ``along`` target that
pushes the concept subspaces to their coeff-scaled coords and collapses the
ablated ones to the origin.

Each push fragment is ``(basis_rows, coord_target, coeff)``: a rank-1 steering
vector (``(1, D)`` basis), or a rank-R subspace like ``personas%pirate``
(``(R, D)`` basis + an R-dim node-coord target).  The synthesis runs through
``_core.synthesize_subspace``; these tests pin its geometry and prove its
output drives ``subspace_inject`` as intended.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import torch

from drowse import _core
from drowse.geometry.whitener import LayerWhitener
from drowse.geometry.domains import CustomDomain
from drowse.geometry.subspace import LayerSubspace
from drowse.geometry.inject import subspace_inject


@dataclass
class SynthesizedSubspace:
    """The synthesis per layer, as fp32 torch: the merged affine subspace, its
    push target, its un-normalized share and its per-axis κ."""

    layers: dict[int, LayerSubspace]
    target_coord: dict[int, torch.Tensor]
    share: dict[int, float]
    kappa: dict[int, torch.Tensor]


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(torch.float64).numpy()


def synthesize_subspace(
    push: Any = (),
    ablate: Any = (),
    *,
    neutral_means: dict[int, torch.Tensor],
    whitener: LayerWhitener | None = None,
) -> SynthesizedSubspace:
    """Test adapter over ``_core.synthesize_subspace``: every synthesis owns a
    covering metric (isotropic over the means when none is given)."""
    if whitener is None and neutral_means:
        from tests.support.whitener import isotropic_whitener
        first = next(iter(neutral_means.values()))
        whitener = isotropic_whitener(list(neutral_means), int(first.numel()))
    assert whitener is not None
    out = _core.synthesize_subspace(
        [({L: _np(b) for L, b in basis.items()}, {L: _np(c) for L, c in coords.items()}, k)
         for basis, coords, k in push],
        [({L: _np(d) for L, d in dirs.items()}, k) for dirs, k in ablate],
        {L: _np(m) for L, m in neutral_means.items()}, whitener.core,
    )

    def t(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(a)).to(torch.float32)

    return SynthesizedSubspace(
        layers={L: LayerSubspace.affine(t(v["mean"]), t(v["basis"]), t(v["read"])) for L, v in out.items()},
        target_coord={L: t(v["target"]) for L, v in out.items()},
        share={L: float(v["share"]) for L, v in out.items()},
        kappa={L: t(v["kappa"]) for L, v in out.items()},
    )


def _ortho_frame(
    rows: torch.Tensor, reads: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    basis, read, kept = _core.ortho_frame(_np(rows), _np(reads))
    return (
        torch.from_numpy(basis).to(torch.float32),
        torch.from_numpy(read).to(torch.float32),
        list(kept),
    )


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / torch.linalg.vector_norm(v)


def _row(v: torch.Tensor) -> torch.Tensor:
    """A unit (1, D) basis row from a (D,) direction."""
    return _unit(v).reshape(1, -1)


def _ortho_basis(rows: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
    """The Euclidean case of :func:`_ortho_frame` (reads are the rows)."""
    basis, read, kept = _ortho_frame(rows, rows)
    assert torch.allclose(read, basis)
    return basis, kept


# --------------------------------------------------------------- _ortho_frame ---

def test_ortho_basis_orthonormal_and_ordered():
    torch.manual_seed(0)
    a, b = torch.randn(12), torch.randn(12)
    basis, kept = _ortho_basis(torch.stack([a, b]))
    assert basis.shape == (2, 12)
    assert kept == [0, 1]
    # rows orthonormal
    gram = basis @ basis.T
    assert torch.allclose(gram, torch.eye(2), atol=1e-5)
    # first row is exactly the (normalized) first direction — order preserved
    assert torch.allclose(basis[0], _unit(a), atol=1e-5)


def test_ortho_basis_drops_parallel():
    a = torch.randn(8)
    basis, kept = _ortho_basis(torch.stack([a, 2.5 * a, a]))  # all colinear
    assert basis.shape == (1, 8)
    assert kept == [0]


def test_ortho_basis_all_degenerate_empty():
    basis, kept = _ortho_basis(torch.zeros(1, 5))
    assert basis.shape == (0, 5)
    assert kept == []


def test_ortho_frame_is_mahalanobis_orthonormal_and_dual() -> None:
    """Under an anisotropic metric the frame is M-orthonormal, its reads are
    ``Σ⁻¹`` of its rows (so ``read @ basisᵀ = I``), and it spans the inputs."""
    from tests.support.whitener import synthetic_whitener

    torch.manual_seed(4)
    D = 16
    whitener = synthetic_whitener([0], D)
    rows = torch.randn(3, D)
    basis, read, kept = _ortho_frame(rows, whitener.apply_inv(0, rows))
    assert kept == [0, 1, 2]
    assert torch.allclose(read, whitener.apply_inv(0, basis), atol=1e-4)
    assert torch.allclose(read @ basis.T, torch.eye(3), atol=1e-4)
    # same span: each input row is reproduced by its own coordinates
    assert torch.allclose((rows @ read.T) @ basis, rows, atol=1e-4)
    # order preserved: the first axis is the first row, Mahalanobis-normalized
    first = rows[0] / float((rows[0] @ whitener.apply_inv(0, rows[0])).sqrt())
    assert torch.allclose(basis[0], first, atol=1e-4)


# ---------------------------------------------------------- single push (fold) ---

def test_single_push_reduces_to_r1_fold():
    torch.manual_seed(1)
    u = _unit(torch.randn(8))
    neutral = 10.0 + torch.randn(8)
    synth = synthesize_subspace(
        push=[({3: _row(u)}, {3: torch.tensor([1.0])}, 0.5)],
        ablate=[], neutral_means={3: neutral},
    )
    assert isinstance(synth, SynthesizedSubspace)
    sub = synth.layers[3]
    assert sub.is_affine and sub.rank == 1
    assert torch.allclose(sub.basis[0], u, atol=1e-5)
    assert torch.allclose(sub.mean, neutral, atol=1e-5)
    # target coord = coeff · coord_target (pole at 1) = 0.5
    assert torch.allclose(synth.target_coord[3], torch.tensor([0.5]), atol=1e-5)
    # share = ‖Δ‖ = ‖0.5 · (1.0·u)‖ = 0.5.  Consolidated: |target| == share now
    # (the predecessor mixed a unit target with a baked-magnitude share = 1.0).
    assert synth.share[3] == pytest.approx(0.5, abs=1e-4)


def test_negative_coeff_flips_target_sign():
    u = _unit(torch.randn(6))
    synth = synthesize_subspace(
        push=[({0: _row(u)}, {0: torch.tensor([1.0])}, -0.7)],
        ablate=[], neutral_means={0: torch.zeros(6)},
    )
    # basis stays +û (unit-normalized); the sign lives in the target coord
    assert torch.allclose(synth.layers[0].basis[0], u, atol=1e-5)
    assert torch.allclose(synth.target_coord[0], torch.tensor([-0.7]), atol=1e-5)


# ------------------------------------------------------------- multi-concept ---

def test_two_orthogonal_pushes_independent_axes():
    torch.manual_seed(2)
    uh = _unit(torch.randn(16))
    ua = torch.randn(16)
    ua = _unit(ua - (ua @ uh) * uh)       # force orthogonal
    synth = synthesize_subspace(
        push=[
            ({1: _row(uh)}, {1: torch.tensor([1.0])}, 0.3),
            ({1: _row(ua)}, {1: torch.tensor([1.0])}, 0.2),
        ],
        ablate=[], neutral_means={1: torch.zeros(16)},
    )
    sub = synth.layers[1]
    assert sub.rank == 2
    # target = coords of Δ = 0.3·uh + 0.2·ua in the [uh, ua] basis
    assert torch.allclose(synth.target_coord[1], torch.tensor([0.3, 0.2]), atol=1e-5)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="mixed CPU-provider/MPS-runtime regression requires MPS",
)
def test_provider_fragments_follow_runtime_layer_device():
    """CPU-backed external artifacts compose on an MPS model layer.

    Provider J-lens/SAE tensors are intentionally loaded on CPU and promoted
    lazily; the neutral means live on the model device.  Composition reads
    every operand on the host, and the lowering owns the co-location: the
    installed ops land on the device the plan is lowered for.
    """
    from drowse.steering.composer import PlanBuilder
    from drowse.steering.hooks import AffineOp
    from tests.support.whitener import isotropic_whitener

    u = _unit(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    v = _unit(torch.tensor([4.0, -3.0, 2.0, -1.0]))
    neutral = torch.zeros(4, device="mps")
    builder = PlanBuilder(n_layers=1, means={0: neutral}, whitener=isotropic_whitener([0], 4))
    builder.add_push({0: _row(u)}, {0: torch.tensor([1.0])}, 0.3)
    builder.add_ablate({0: v}, 0.2)
    (op,) = builder.build().lower(torch.device("mps"), torch.float32)[0]
    assert isinstance(op, AffineOp)
    for tensor in (op.const, op.rows, op.reads, op.scale, op.mean_proj):
        assert tensor is not None and tensor.device.type == "mps"


def test_share_is_displacement_magnitude():
    torch.manual_seed(3)
    uh = _unit(torch.randn(16))
    ua = torch.randn(16)
    ua = _unit(ua - (ua @ uh) * uh)
    # coord targets 4.0 / 3.0 with coeff 0.5 ⇒ Δ = 0.5·4·uh + 0.5·3·ua.
    synth = synthesize_subspace(
        push=[
            ({0: _row(uh)}, {0: torch.tensor([4.0])}, 0.5),
            ({0: _row(ua)}, {0: torch.tensor([3.0])}, 0.5),
        ],
        ablate=[], neutral_means={0: torch.zeros(16)},
    )
    delta = 0.5 * 4.0 * uh + 0.5 * 3.0 * ua
    assert synth.share[0] == pytest.approx(
        float(torch.linalg.vector_norm(delta)), abs=1e-4,
    )


# ------------------------------------------------------------- rank-R fragment ---

def test_rank8_push_fragment():
    """A single rank-8 affine push (the personas%node shape): an 8-row
    orthonormal basis + an 8-dim node-coord target.  ``share`` and the
    reconstructed world target match the fragment's coeff-scaled displacement."""
    torch.manual_seed(8)
    D = 32
    B8, _kept = _ortho_basis(torch.randn(8, D))   # (8, D) orthonormal
    assert B8.shape == (8, D)
    coords = torch.randn(8)
    neutral = 5.0 + torch.randn(D)
    synth = synthesize_subspace(
        push=[({0: B8}, {0: coords}, 0.5)],
        ablate=[], neutral_means={0: neutral},
    )
    sub = synth.layers[0]
    assert sub.rank == 8
    # The merged basis preserves the requested direction while the universal
    # synthesis norm cap may shorten a high-rank displacement.
    delta = 0.5 * (coords @ B8)
    world_target = synth.target_coord[0] @ sub.basis     # (R,) @ (R, D) -> (D,)
    assert torch.nn.functional.cosine_similarity(
        world_target, delta, dim=0,
    ) == pytest.approx(1.0, abs=1e-5)
    assert torch.linalg.vector_norm(world_target) <= torch.linalg.vector_norm(delta)
    assert synth.share[0] == pytest.approx(
        float(torch.linalg.vector_norm(delta)), abs=1e-4,
    )


# --------------------------------------------------------------- ablation ---

def test_ablation_axis_gets_zero_target():
    torch.manual_seed(4)
    uh = _unit(torch.randn(16))
    ua = torch.randn(16)
    ua = _unit(ua - (ua @ uh) * uh)       # ablate dir ⟂ push dir
    synth = synthesize_subspace(
        push=[({2: _row(uh)}, {2: torch.tensor([1.0])}, 0.6)],
        ablate=[({2: ua}, 1.0)], neutral_means={2: torch.zeros(16)},
    )
    sub = synth.layers[2]
    assert sub.rank == 2                   # spans push ∪ ablate
    tgt = synth.target_coord[2]
    # push axis (row 0) carries the coeff; ablation axis (row 1) ≈ 0
    assert tgt[0] == pytest.approx(0.6, abs=1e-5)
    assert abs(float(tgt[1])) < 1e-5


def test_pure_ablation_zero_target_basis_spans():
    torch.manual_seed(5)
    ua = _unit(torch.randn(10))
    ba = 2.5 * ua
    synth = synthesize_subspace(
        push=[], ablate=[({4: ba}, 1.0)], neutral_means={4: torch.zeros(10)},
    )
    sub = synth.layers[4]
    assert sub.rank == 1
    assert torch.allclose(sub.basis[0], ua, atol=1e-5)
    assert torch.allclose(synth.target_coord[4], torch.zeros(1), atol=1e-6)
    # pure-ablation layer weights by the (raw) ablation magnitude
    assert synth.share[4] == pytest.approx(2.5, abs=1e-4)


# --------------------------------------------------------------- layer gating ---

def test_rejects_layer_without_neutral():
    from drowse.errors import WhitenerError
    u = _unit(torch.randn(8))
    with pytest.raises(WhitenerError, match=r"missing \[7\]"):
        synthesize_subspace(
            push=[(
                {3: _row(u), 7: _row(u)},
                {3: torch.tensor([1.0]), 7: torch.tensor([1.0])},
                0.5,
            )],
            ablate=[], neutral_means={3: torch.zeros(8)},
        )


def test_drops_degenerate_direction_layer():
    u = _unit(torch.randn(8))
    synth = synthesize_subspace(
        push=[(
            {0: _row(u), 1: torch.zeros(1, 8)},
            {0: torch.tensor([1.0]), 1: torch.tensor([1.0])},
            0.5,
        )],
        ablate=[], neutral_means={0: torch.zeros(8), 1: torch.zeros(8)},
    )
    assert sorted(synth.layers) == [0]     # layer 1's only dir is degenerate


# ----------------------------------------------- integration with subspace_inject ---

def test_synthesized_subspace_drives_subspace_inject():
    """along=1 *translates* the push axis by its target and *collapses* the
    ablation axis to 0 (per-axis κ); the off-subspace residual is preserved."""
    torch.manual_seed(6)
    D = 16
    uh = _unit(torch.randn(D))
    ua = torch.randn(D)
    ua = _unit(ua - (ua @ uh) * uh)
    neutral = torch.zeros(D)
    synth = synthesize_subspace(
        push=[({0: _row(uh)}, {0: torch.tensor([1.0])}, 0.5)],
        ablate=[({0: ua}, 1.0)], neutral_means={0: neutral},
    )
    sub = synth.layers[0]
    domain = CustomDomain(sub.rank)
    target = synth.target_coord[0]
    kappa = synth.kappa[0]                        # 0 on the push axis, 1 on ablate

    # an activation already leaning on both axes + an off-subspace residual
    perp = torch.randn(D)
    perp = perp - (perp @ uh) * uh - (perp @ ua) * ua
    h = neutral + 0.7 * uh + 0.9 * ua + perp
    seed = (h - sub.mean) @ sub.basis.T

    out, _foot = subspace_inject(
        h, sub, domain, target, seed, along=1.0, onto=0.0, kappa=kappa,
    )
    coords_out = (out - sub.mean) @ sub.basis.T
    q = (h - sub.mean) @ sub.basis.T
    # per-axis κ-blend: push axis translates by target, ablate axis collapses to 0
    assert torch.allclose(coords_out, q + (target - kappa * q), atol=1e-4)
    # the ablated direction is driven out of the activation (component → 0)
    assert abs(float((out - sub.mean) @ ua)) < 1e-3
    # the pushed direction is translated (grew by coeff·coord = 0.5), not collapsed
    assert float((out - sub.mean) @ uh) == pytest.approx(0.7 + 0.5, abs=1e-3)
    # off-subspace residual preserved (kept verbatim)
    centered = out - sub.mean
    perp_out = centered - (centered @ sub.basis.T) @ sub.basis
    assert torch.allclose(perp_out, perp, atol=1e-4)


def test_rank8_synthesized_drives_subspace_inject():
    """A rank-8 push fragment routed through subspace_inject *translates* its
    reduced coords by the target under a full along slide (κ=0, pure push)."""
    torch.manual_seed(9)
    D = 24
    B8, _kept = _ortho_basis(torch.randn(8, D))
    coords = torch.randn(8)
    neutral = 3.0 + torch.randn(D)
    synth = synthesize_subspace(
        push=[({0: B8}, {0: coords}, 0.4)],
        ablate=[], neutral_means={0: neutral},
    )
    sub = synth.layers[0]
    domain = CustomDomain(sub.rank)
    target = synth.target_coord[0]
    kappa = synth.kappa[0]
    assert torch.allclose(kappa, torch.zeros_like(kappa), atol=1e-6)  # pure push
    h = neutral + torch.randn(D)
    seed = (h - sub.mean) @ sub.basis.T
    out, _foot = subspace_inject(
        h, sub, domain, target, seed, along=1.0, onto=0.0, kappa=kappa,
    )
    coords_out = (out - sub.mean) @ sub.basis.T
    q = (h - sub.mean) @ sub.basis.T
    # translate, not collapse: each push axis shifts by its target coord
    assert torch.allclose(coords_out, q + target, atol=1e-4)


def test_synthesized_inject_identity_at_along_zero():
    torch.manual_seed(7)
    D = 12
    u = _unit(torch.randn(D))
    neutral = 5.0 + torch.randn(D)
    synth = synthesize_subspace(
        push=[({0: _row(u)}, {0: torch.tensor([0.8])}, 0.8)],
        ablate=[], neutral_means={0: neutral},
    )
    sub = synth.layers[0]
    domain = CustomDomain(sub.rank)
    h = neutral + 0.3 * u + 0.4 * torch.randn(D)
    seed = (h - sub.mean) @ sub.basis.T
    out, _foot = subspace_inject(
        h, sub, domain, synth.target_coord[0], seed,
        along=0.0, onto=0.0,
    )
    assert torch.allclose(out, h, atol=1e-5)
