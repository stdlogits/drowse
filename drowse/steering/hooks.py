"""Steering plans and the forward hooks that run them.

A :class:`SteeringPlan` is the composed, device-agnostic steering state for one
steering-stack head: one merged affine subspace per trigger group
(:class:`AffineTerm`), each curved ``%`` manifold (:class:`CurvedTerm`), and
each unit mean-ablation (:class:`UnitTerm`).  :meth:`SteeringPlan.lower` turns
the residual terms into per-layer injection groups for one device/dtype and
:meth:`SteeringPlan.lower_units` the unit terms into per-module
:class:`UnitOp` groups; :meth:`SteeringManager.install` is the only way
steering reaches the model: it either writes the persistent compiled offset
buffers (static pure-push plans) or attaches one transient
:class:`SteeringHook` per steered layer and one :class:`UnitHook` (a forward
pre-hook on a down or output projection) per module carrying unit ablations.
:meth:`SteeringManager.clear_all` is its inverse, so the installed state is
always a function of the plan.

Every affine injection — transient single-group, multi-group, or the compiled
offsets — runs through one :class:`AffineOp`; curved terms run the curved
branch of :func:`~drowse.geometry.inject.subspace_inject`; unit ablations
rewrite a projection's input, never the residual.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from drowse.errors import (
    ManifoldArityError,
    OverlappingManifoldError,
    SteeringCompositionError,
)
from drowse.geometry.domains import BoxDomain, ManifoldDomain
from drowse.model.anatomy import SparseMLP, experts_call
from drowse.geometry.subspace import LayerSubspace
from drowse.geometry.manifold import Manifold
from drowse.geometry.inject import SynthesizedSubspace, _ortho_frame, subspace_inject
from drowse.steering.triggers import Trigger, TriggerContext


def _trigger_active(trigger: Trigger, ctx: TriggerContext) -> bool:
    """Hot-path trigger predicate with the default preset as a true no-op."""
    return trigger is Trigger.BOTH or trigger.active(ctx)


def _canonical_trigger(trigger: Trigger) -> Trigger:
    """Intern ``Trigger.BOTH`` so the hot path's ``is`` short-circuit holds.

    A trigger equal to BOTH but built elsewhere (a deserializer, a hand-built
    ``Trigger()``) would otherwise miss every fast path.
    """
    return Trigger.BOTH if trigger == Trigger.BOTH else trigger


# --- steering gains ----------------------------------------------------------
# All three ride the mean-1 per-layer share weighting whose contract lives in
# ``_normalize_shares_mean1``:
#
#   affine ``along``   ``eff_along_L = share_L · _SUBSPACE_GAIN``
#   curved ``along``   ``eff_along_L = along · share_L · _MANIFOLD_ALONG_GAIN``
#                      (periodic ``BoxDomain``: unweighted, clamped to [0, 1])
#   ``onto``           ``eff_onto_L  = clamp(onto · share_L · _MANIFOLD_ONTO_GAIN, 0, 1)``

# Affine ``along`` gain.  ``synthesize_subspace`` emits a whitened-unit target
# per push term, so the average per-layer whitened push is ``GAIN·α`` for every
# target.  First live-calibrated at 16 on a gemma-4-12b α-sweep
# (``formal.casual%formal``, ``personas%caveman``, ``personas%hacker``) when
# frames wrote along the LDA covector ``Σ⁻¹δ``: dead→expressive at
# ``16·α ≈ 7-8``, coherence ceilings ~2× apart, so ``α ≈ 0.5`` expressive and
# ``α ≈ 1.0`` strong / over-steered.  Typed frames write along ``δ``, which moves
# the concept's reading furthest per unit of Mahalanobis displacement and so
# disrupts more per unit: re-calibrated to keep those α bands by matching the
# neutral-text NLL cost of the old code at α ∈ {0.25, 0.5, 1} (six bipolar
# concepts on SmolLM2-360M, gemma-3-4b, Llama-3.1-8B and gemma-4-12b,
# teacher-forced).  The new α with equal cost was 0.47–0.48× the old one,
# stable across α (per model 0.44–0.55, gemma-4-12b the highest), hence 8.  At
# matched cost the ``δ`` write buys more pole preference for most concepts.
_SUBSPACE_GAIN = 8.0

# Curved ``along`` gain.  The curved target is raw node coordinates and the
# kernel translates the foot by ``eff_along·(target − origin)``, so
# ``eff_along`` is a fraction of the way to the node (``1.0`` lands on it);
# ``norm_cap = 3·‖h‖`` bounds off-domain RBF extrapolation past it.
# First live-calibrated at 4 on a stateless gemma-4-12b ``months_loop%january``
# sweep (``along = 1.0`` the vivid coherent sweet spot) when frames read and
# wrote along covectors: a curved surface then passed through the centroids'
# projections onto the covector span, shorter than the centroids themselves.
# Typed frames pass through the true centroids, so the same fraction moves
# 2–3× further.  Re-calibrated to 2 by matching the old code's neutral-text
# NLL cost on spectral ``emotions%{happy,angry,calm}`` (SmolLM2-360M,
# gemma-4-12b): equal-cost ``along`` was 0.35–0.80× the old one, geo-mean
# ~0.55, the same halving as the affine gain.  Periodic ``BoxDomain`` fits
# drop share-weighting and clamp ``eff_along`` to [0, 1] per layer — share ∈
# [0.19, 1.47] × gain would send layers past the node, each wrapping to a
# different one.
_MANIFOLD_ALONG_GAIN = 2.0

# ``onto`` gain (curved off-surface collapse only).  The off-surface residual
# carries per-token variation, so too much ``onto`` erases it and degenerates
# into looping.  Calibrated on the gemma-4-12b ``emotions%dominant`` onto sweep
# (along 0.3): at gain 0.5 ``onto ≈ 0.5`` is the sweet spot and ``onto = 1.0``
# a strong-but-coherent ceiling.
_MANIFOLD_ONTO_GAIN = 0.5

# Max |cosine| between two curved subspaces sharing a layer before they are
# overlapping (each overwrites its own in-subspace component).  The merged
# affine subspace is instead orthogonalized against the curved spans.
_CURVED_ORTHO_TOL = 1e-3

# Gauss-Newton steps on a cold foot (seed at the origin): the prefill fire, or
# the first decode step under a non-prompt trigger.  Warm fires take one.
_MANIFOLD_COLD_GN_STEPS = 4


def _normalize_shares_mean1(raw: dict[int, float]) -> dict[int, float]:
    """Normalize per-layer share scores to **mean 1** (``Σ_L share_L = n_layers``).

    The share weighting every steering gain rides — the one place its contract
    lives.  A raw share (``synth.share`` = the whitened push displacement
    ``‖Δ_L‖_M``, or the baked ``mahalanobis_share`` of a curved fit) says how
    much signal a layer carries; mean-1 normalization makes ``eff_L = share_L ·
    gain`` a per-layer slide ≈ ``gain`` on a typical layer.  That buys
    n_layers-invariance: a 1-layer and a 30-layer fit, or a 4-dim and a 16-dim
    fit, behave comparably at the same α.

    ``along`` is not clamped afterwards — a high-signal layer is meant to
    overshoot, held by the bounded whitened-unit target (affine) or
    ``norm_cap`` (curved).  The exceptions: periodic ``BoxDomain`` curved fits
    drop the weighting, and ``onto`` stays clamped to ``[0, 1]``.

    Inputs must be finite and strictly positive.
    """
    if not raw or any(not math.isfinite(s) or s <= 0.0 for s in raw.values()):
        raise ValueError("layer shares must be a nonempty finite positive mapping")
    n_layers = len(raw)
    total = sum(raw.values())
    return {L: s / total * n_layers for L, s in raw.items()}


def _manifold_layer_shares(
    manifold: Manifold, layers: "tuple[int, ...] | None" = None,
) -> dict[int, float]:
    """A curved manifold's mean-1 per-layer share from its baked Mahalanobis share.

    Full layer coverage of the bake is required: the share is cross-layer
    normalized, so a partial map would compare incommensurable layers.  The
    mean-1 normalization runs over ``layers`` (a layer-scoped term) or every
    fitted layer.
    """
    baked = manifold.mahalanobis_share
    missing = set(manifold.layers) - set(baked)
    extra = set(baked) - set(manifold.layers)
    if missing or extra:
        raise ValueError(
            f"manifold {manifold.name!r} has non-canonical Mahalanobis shares "
            f"(missing={sorted(missing)}, extra={sorted(extra)})"
        )
    selected = manifold.layers if layers is None else layers
    return _normalize_shares_mean1(
        {layer_idx: float(baked[layer_idx]) for layer_idx in selected}
    )


def _orthogonalize_affine_against(
    sub: LayerSubspace,
    target: torch.Tensor,
    kappa: torch.Tensor,
    curved_frame: "tuple[torch.Tensor, torch.Tensor]",
) -> "tuple[LayerSubspace, torch.Tensor, torch.Tensor] | None":
    """Project a merged affine subspace out of the curved manifolds' span.

    The curved manifold wins the shared directions (ARCHITECTURE §6); the
    affine slide handles the complement.  Strips the curved-span component
    from the affine write rows and the push displacement, Mahalanobis-
    orthogonally (the curved frame's read rows give the coefficients, so no
    ``Σ`` is needed here), and carries the per-axis collapse mask through the
    re-orthonormalization (each new axis inherits its squared projection onto
    the old ablate span).  ``curved_frame`` is the ``(basis, read)`` pair of
    every curved manifold at the layer, stacked.  Returns ``None`` when the
    affine span lies entirely inside the curved span.
    """
    basis = sub.basis.to(torch.float32)              # (R, D)
    read = sub.read.to(torch.float32)                # (R, D)
    # The curved frame is the resident manifold's (on the session device); the
    # affine synthesis is host-side until AffineOp uploads it.
    cb, cr = (
        t.to(device=basis.device, dtype=torch.float32) for t in curved_frame
    )
    cb, cr, _ = _ortho_frame(cb, cr)                 # (Rc, D) jointly orthonormal
    delta = basis.T @ target.to(torch.float32)       # (D,) world push displacement
    coef = basis @ cr.T                              # (R, Rc) ⟨bᵢ, cⱼ⟩_M
    new_basis, new_read, _kept = _ortho_frame(
        basis - coef @ cb, read - coef @ cr,         # rows ⟂_M curved span
    )
    if new_basis.shape[0] == 0:
        return None
    delta_perp = delta - (delta @ cr.T) @ cb
    new_target = new_read @ delta_perp               # (R',)
    M = new_read @ basis.T                           # (R', R) ⟨newᵢ, oldⱼ⟩_M
    new_kappa = (M * M) @ kappa.to(torch.float32)    # (R',)
    return (
        LayerSubspace.affine(sub.mean, new_basis, new_read),
        new_target,
        new_kappa,
    )


@dataclass(frozen=True)
class LoweredAffine:
    """One layer's merged affine steering term in runtime form.

    ``subspace`` is the (possibly curved-orthogonalized) affine subspace,
    ``target`` its ``(R,)`` push coord (every push term's coeff already
    composed in), ``eff_along = share_L · _SUBSPACE_GAIN`` the per-layer
    slide budget, and ``kappa`` the gain-compensated per-axis collapse mask
    (``requested_κ / eff_along``, so ``eff_along · κ`` is exactly the user's
    ablation coefficient).
    """

    subspace: LayerSubspace
    target: torch.Tensor
    eff_along: float
    kappa: torch.Tensor

    @property
    def is_pure_push(self) -> bool:
        """True when no axis ablates, i.e. the injection is a constant add."""
        return not bool(self.kappa.any())

    def offset(self) -> torch.Tensor:
        """The push displacement ``(eff_along · target) @ basis`` (fp32, ``(D,)``)."""
        basis = self.subspace.basis.to(torch.float32)
        return (self.eff_along * self.target.to(torch.float32)) @ basis


def _lower_affine_subspaces(
    synth: SynthesizedSubspace,
    *,
    curved_frame_by_layer: "dict[int, tuple[torch.Tensor, torch.Tensor]] | None" = None,
) -> dict[int, LoweredAffine]:
    """Lower one synthesized affine subspace to its per-layer runtime terms.

    **The** affine lowering: mean-1 share normalization, optional
    orthogonalization against the curved manifolds sharing a layer,
    ``eff_along_L = share_L · _SUBSPACE_GAIN``, and the κ gain compensation.
    Both the transient hooks and the compiled offset buffers consume its
    result through :class:`AffineOp` / :meth:`LoweredAffine.offset`.  Runs at
    compose time, never per token.
    """
    layer_set = list(synth.layers)
    if not layer_set:
        return {}
    shares = _normalize_shares_mean1(
        {L: float(synth.share[L]) for L in layer_set}
    )
    lowered: dict[int, LoweredAffine] = {}
    for L in layer_set:
        sub_L = synth.layers[L]
        target = synth.target_coord[L].to(torch.float32)
        # Orthogonalization runs on the user-space κ first; the single scalar
        # division below then preserves the resulting operator exactly.
        requested_kappa = synth.kappa[L].to(torch.float32)
        curved = (
            curved_frame_by_layer.get(L)
            if curved_frame_by_layer is not None
            else None
        )
        if curved is not None:
            res = _orthogonalize_affine_against(
                sub_L, target, requested_kappa, curved,
            )
            if res is None:
                continue
            sub_L, target, requested_kappa = res
        eff_along = shares[L] * _SUBSPACE_GAIN
        lowered[L] = LoweredAffine(
            subspace=sub_L,
            target=target,
            eff_along=eff_along,
            kappa=requested_kappa / eff_along,
        )
    return lowered


class AffineOp:
    """One layer's affine injection: ``h += c − ((h·Pₐᵀ − μPₐᵀ) ⊙ s) Bₐ``.

    The analytic affine slide of :func:`subspace_inject` split at compose time
    into its fixed push ``c = eff_along·target@B`` and its activation-dependent
    ablation, restricted to the nonzero-κ axes (read rows ``Pₐ``, write rows
    ``Bₐ``) with ``s = eff_along·κ`` (the requested ablation coefficient).  A
    full ablation reads with the ``Σ⁻¹`` covector and writes along the
    direction: LEACE.  A pure push is therefore one in-place ``add_``; a
    rank-1 ablation is a dot plus an in-place ``addcmul_`` (MPS dispatch
    dominates a rank-1 GEMM).  Runs in the residual stream's dtype; the
    constants are computed in fp32 and cast once.

    No ``norm_cap``: a flat fit has no RBF to extrapolate, so the bounded
    displacement cannot push ``‖h‖`` past the curved path's ``3·‖h‖`` guard.
    """

    __slots__ = (
        "_dtype", "const", "mean_proj", "reads", "reads_t", "rows", "scale",
        "scaled_row",
    )

    def __init__(
        self,
        const: "torch.Tensor | None",
        rows: "torch.Tensor | None" = None,
        reads: "torch.Tensor | None" = None,
        scale: "torch.Tensor | None" = None,
        mean_proj: "torch.Tensor | None" = None,
    ) -> None:
        self.const = const
        self.rows = rows
        self.reads = reads
        self.scale = scale
        self.mean_proj = mean_proj
        self.reads_t = None if reads is None else reads.T.contiguous()
        self.scaled_row = (
            None if rows is None or scale is None or rows.shape[0] != 1
            else (scale[0] * rows[0]).contiguous()
        )
        carrier = rows if rows is not None else const
        self._dtype = None if carrier is None else carrier.dtype

    @classmethod
    def from_lowered(
        cls,
        low: LoweredAffine,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "AffineOp":
        sub = low.subspace
        const_f32 = low.offset().to(device)
        const = const_f32.to(dtype) if bool(const_f32.any()) else None
        kappa = low.kappa.to(device=device, dtype=torch.float32)
        active = kappa != 0
        if not bool(active.any()):
            return cls(const)
        basis = sub.basis.to(device=device, dtype=torch.float32)
        read = sub.read.to(device=device, dtype=torch.float32)
        mean = sub.mean.to(device=device, dtype=torch.float32)
        rows = basis[active]                                      # (Ra, D) writes
        reads = read[active]                                      # (Ra, D) reads
        return cls(
            const,
            rows=rows.to(dtype).contiguous(),
            reads=reads.to(dtype).contiguous(),
            scale=(low.eff_along * kappa[active]).to(dtype),      # (Ra,)
            mean_proj=(mean @ reads.T).to(dtype),                 # (Ra,)
        )

    def _recast(self, dtype: torch.dtype) -> None:
        # The residual stream can be narrower than the wrapper's first
        # parameter (multimodal / mixed-precision stacks).  Recast once and
        # keep it, so steady state stays allocation-free.
        self._dtype = dtype
        if self.const is not None:
            self.const = self.const.to(dtype)
        if self.rows is not None:
            assert self.reads is not None
            assert self.scale is not None and self.mean_proj is not None
            self.rows = self.rows.to(dtype)
            self.reads = self.reads.to(dtype)
            self.reads_t = self.reads.T.contiguous()
            self.scale = self.scale.to(dtype)
            self.mean_proj = self.mean_proj.to(dtype)
            if self.scaled_row is not None:
                self.scaled_row = self.scaled_row.to(dtype)

    def apply(self, hidden: torch.Tensor) -> None:
        """Steer ``hidden`` in place."""
        if self._dtype is not hidden.dtype and self._dtype is not None:
            self._recast(hidden.dtype)
        rows = self.rows
        if rows is None:
            if self.const is not None:
                hidden.add_(self.const)
            return
        mean_proj = self.mean_proj
        reads = self.reads
        assert mean_proj is not None and reads is not None
        scaled_row = self.scaled_row
        if scaled_row is not None:
            q = (hidden * reads[0]).sum(dim=-1, keepdim=True) - mean_proj
            if self.const is not None:
                hidden.add_(self.const)
            hidden.addcmul_(q, scaled_row, value=-1)
            return
        assert self.reads_t is not None and self.scale is not None
        q = hidden @ self.reads_t - mean_proj
        if self.const is not None:
            hidden.add_(self.const)
        hidden.sub_((q * self.scale) @ rows)


@dataclass(frozen=True)
class AffineTerm:
    """One trigger group's merged affine subspace, as registered on a plan."""

    name: str
    synth: SynthesizedSubspace
    trigger: Trigger


@dataclass(frozen=True)
class CurvedTerm:
    """One curved ``%`` manifold term, as registered on a plan.

    ``position`` is the resolved authoring coordinate tuple (labels resolved
    at registration); ``shares`` the manifold's mean-1 per-layer share over
    the layers the term acts on, which are its keys.
    """

    name: str
    manifold: Manifold
    position: tuple[float, ...]
    along: float
    onto: float
    trigger: Trigger
    shares: dict[int, float]


@dataclass(frozen=True)
class AffineGroup:
    """A lowered affine term at one layer."""

    trigger: Trigger
    op: AffineOp


@dataclass(frozen=True)
class CurvedGroup:
    """A lowered curved term at one layer (fp32 tensors on the model device)."""

    trigger: Trigger
    subspace: LayerSubspace
    domain: ManifoldDomain
    target: torch.Tensor
    origin: torch.Tensor
    along: float
    onto: float


Group = AffineGroup | CurvedGroup


# --- unit ablation -----------------------------------------------------------

@dataclass(frozen=True, eq=False)
class UnitTerm:
    """One unit mean-ablation: coordinates ``[start, stop)`` of ``module``'s
    input (``width`` wide) become ``(1 − coeff)·x + coeff·mean``.

    A dense neuron is one coordinate of a down projection's input, a head its
    ``head_dim`` slice of an output projection's input, an attention neuron
    one coordinate of it; ``coeff`` 1 is exact mean-ablation, any other value
    blends (``> 1`` overshoots past the mean, ``< 0`` amplifies the deviation
    from it).  A ``sparse`` term's module is a sparse layer's experts and
    ``start`` its neuron (``kind="neuron"``) or expert (``"expert"``, its
    mean the expert's mean output ``[d]``): the activation's change is added
    to the experts' output (:class:`SparseUnitOp`).
    """

    name: str
    module: torch.nn.Module
    start: int
    stop: int
    width: int
    mean: torch.Tensor
    coeff: float
    trigger: Trigger
    sparse: SparseMLP | None = None
    kind: str = "neuron"


class UnitOp:
    """``x ← x ⊙ keep + bias`` over a module input's last dimension, in place.

    ``keep`` is 1 and ``bias`` 0 off the ablated coordinates; on them ``keep =
    1 − c`` and ``bias = c·mean``.  Two elementwise ops on the input the
    projection was about to read: no gather, no allocation, no host sync.
    Constants are built in fp32 and cast once to the activation's
    dtype/device (re-cast once if the activation arrives otherwise).
    """

    def __init__(
        self, keep: torch.Tensor, bias: torch.Tensor, *,
        device: torch.device, dtype: torch.dtype,
    ) -> None:
        self._keep32 = keep.to(torch.float32)
        self._bias32 = bias.to(torch.float32)
        self.keep = self._keep32.to(device=device, dtype=dtype)
        self.bias = self._bias32.to(device=device, dtype=dtype)

    def _recast(self, x: torch.Tensor) -> None:
        self.keep = self._keep32.to(device=x.device, dtype=x.dtype)
        self.bias = self._bias32.to(device=x.device, dtype=x.dtype)

    def apply(self, x: torch.Tensor) -> None:
        if x.dtype != self.keep.dtype or x.device != self.keep.device:
            self._recast(x)
        x.mul_(self.keep).add_(self.bias)


@dataclass(frozen=True)
class UnitGroup:
    """One module's unit ablations under one trigger, as one :class:`UnitOp`."""

    trigger: Trigger
    op: UnitOp


class SparseUnitOp:
    """A sparse layer's unit ablations as one correction to its experts' output.

    Recomputes, at every row of the experts' input, each ablated unit's
    activation ``a`` from the model's own routing (a routed neuron's ``ρ ·
    act(g) · u``, a shared one's ``σ(s) · act(g) · u``, an expert's weighted
    output ``ρ_e W_down^e (act(g) ⊙ u)``) and adds ``((keep − 1)·a + bias)``
    times its write to the output: the output the MLP would have made had the
    activation been ``keep·a + bias``.  Gathered rows and columns are built
    once in the model's dtype; a forward is a few small products, no host
    sync.
    """

    def __init__(
        self,
        mlp: SparseMLP,
        neurons: "list[tuple[int, float, float]]",
        experts: "list[tuple[int, float, torch.Tensor]]",
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.mlp = mlp
        routed, width = mlp.n_experts * mlp.expert_dim, mlp.expert_dim
        gate_up, down = mlp.gate_up.detach(), mlp.down.detach()
        gate, up, write, owner = [], [], [], []
        for n, _keep, _bias in neurons:
            if n < routed:
                e, i = divmod(n, width)
                gate.append(gate_up[e, i])
                up.append(gate_up[e, width + i])
                write.append(down[e, :, i])
                owner.append(e)
            else:
                assert mlp.shared is not None and mlp.shared.up is not None
                j = n - routed
                gate.append(mlp.shared.gate.weight.detach()[j])
                up.append(mlp.shared.up.weight.detach()[j])
                write.append(mlp.shared.down.weight.detach()[:, j])
                owner.append(-1)

        def stacked(rows: list[torch.Tensor]) -> torch.Tensor:
            return torch.stack(rows).to(device=device, dtype=dtype)

        self.n_neurons = len(neurons)
        if neurons:
            self.gate, self.up, self.write = stacked(gate), stacked(up), stacked(write)
        self.owner = torch.tensor(owner, dtype=torch.long, device=device)
        self.has_shared = any(o < 0 for o in owner)
        self.keep_m1 = torch.tensor([k - 1.0 for _n, k, _b in neurons], dtype=torch.float32, device=device)
        self.bias = torch.tensor([b for _n, _k, b in neurons], dtype=torch.float32, device=device)
        self.experts = [
            (e, k - 1.0, b.to(device=device, dtype=torch.float32)) for e, k, b in experts
        ]

    def correction(self, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
        """``[N, d]`` fp32: what the ablations add to the experts' output at
        rows ``x`` ``[N, d]`` routed to ``idx`` with weights ``w`` ``[N, k]``."""
        mlp = self.mlp
        corr: torch.Tensor | None = None
        if self.n_neurons:
            xs = x.to(self.gate.dtype)
            act = mlp.act(xs @ self.gate.T) * (xs @ self.up.T)
            factor = (w.float()[:, :, None] * (idx[:, :, None] == self.owner)).sum(1)
            if self.has_shared:
                gate = mlp.shared_gate
                shared = (
                    torch.sigmoid(gate(x).float()) if gate is not None
                    else torch.ones(x.shape[0], 1, dtype=torch.float32, device=x.device)
                )
                factor = torch.where(self.owner >= 0, factor, shared)
            delta = act.float() * factor * self.keep_m1 + self.bias
            corr = (delta.to(self.write.dtype) @ self.write).float()
        for e, keep_m1, bias in self.experts:
            g, u = torch.nn.functional.linear(x, mlp.gate_up[e]).chunk(2, dim=-1)
            out = torch.nn.functional.linear(mlp.act(g) * u, mlp.down[e]).float()
            out = out * (w.float() * (idx == e)).sum(-1, keepdim=True)
            part = out * keep_m1 + bias
            corr = part if corr is None else corr + part
        return corr


@dataclass(frozen=True)
class SparseUnitGroup:
    """One sparse layer's unit ablations under one trigger."""

    trigger: Trigger
    op: SparseUnitOp


class SparseUnitHook:
    """A sparse layer's experts carrying unit ablations: a forward hook adding
    its groups' corrections to the experts' output (computed on the
    activations the model made: groups under different triggers do not see
    each other's ablations), the attention sink's row excepted (the MLP
    block's input, recorded by a pre-hook, gives the rows' sequence length).
    """

    def __init__(self, module: torch.nn.Module, block: torch.nn.Module) -> None:
        self.module = module
        self.block = block
        self.groups: tuple[SparseUnitGroup, ...] = ()
        self._ctx: TriggerContext | None = None
        self._handles: list[Any] = []
        self._seq = 1

    @property
    def is_static(self) -> bool:
        return len(self.groups) == 1 and self.groups[0].trigger is Trigger.BOTH

    def recompose(self, groups: "tuple[SparseUnitGroup, ...]", ctx: TriggerContext) -> None:
        self.groups = tuple(groups)
        self._ctx = ctx

    def _record(self, _module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        x = args[0] if args else kwargs["hidden_states"]
        self._seq = int(x.shape[-2]) if x.dim() >= 3 else 1

    def hook_fn(self, _module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], out: Any) -> Any:
        ctx = self._ctx
        if ctx is None:
            return None
        x, idx, w = experts_call(args, kwargs)
        corr: torch.Tensor | None = None
        for group in self.groups:
            if group.trigger is Trigger.BOTH or _trigger_active(group.trigger, ctx):
                part = group.op.correction(x, idx, w)
                if part is not None:
                    corr = part if corr is None else corr + part
        if corr is None:
            return None
        sink, seq = ctx.sink_column, self._seq
        if sink is not None and seq > sink and corr.shape[0] % seq == 0:
            corr.view(-1, seq, corr.shape[-1])[:, sink] = 0.0
        return out + corr.reshape(out.shape).to(out.dtype)

    def attach(self) -> None:
        self._handles = [
            self.block.register_forward_pre_hook(self._record, with_kwargs=True),
            self.module.register_forward_hook(self.hook_fn, with_kwargs=True),
        ]

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []


class UnitHook:
    """One module carrying unit ablations: a forward pre-hook running its groups.

    One always-active group makes the hook static (a single
    :meth:`UnitOp.apply`, no trigger evaluation); otherwise the groups run in
    order, skipping inactive triggers.  The input is rewritten in place
    before the projection reads it, so every position the forward carries
    (the whole prompt in a prefill) is ablated, except the attention sink:
    the unit means count positions from 1, so the column
    :attr:`TriggerContext.sink_column` names keeps its own activation (held
    aside and written back; only a forward that carries position 0 pays the
    one-column copy).
    """

    def __init__(self, module: torch.nn.Module) -> None:
        self.module = module
        self.groups: tuple[UnitGroup, ...] = ()
        self._static: UnitOp | None = None
        self._ctx: TriggerContext | None = None
        self._handle: Any = None

    @property
    def is_static(self) -> bool:
        return self._static is not None

    def recompose(self, groups: "tuple[UnitGroup, ...]", ctx: TriggerContext) -> None:
        self.groups = tuple(groups)
        self._ctx = ctx
        only = self.groups[0] if len(self.groups) == 1 else None
        self._static = (
            only.op if only is not None and only.trigger is Trigger.BOTH else None
        )

    def hook_fn(self, module: Any, args: Any) -> None:
        x = args[0]
        ctx = self._ctx
        if ctx is None:
            return None
        sink = ctx.sink_column
        held = (
            x.narrow(-2, sink, 1).clone()
            if sink is not None and x.shape[-2] > sink else None
        )
        static = self._static
        if static is not None:
            static.apply(x)
        else:
            for group in self.groups:
                if _trigger_active(group.trigger, ctx):
                    group.op.apply(x)
        if held is not None:
            x.narrow(-2, sink, 1).copy_(held)
        return None

    def attach(self) -> None:
        self._handle = self.module.register_forward_pre_hook(self.hook_fn)

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


LoweredUnits = dict[int, "tuple[torch.nn.Module, tuple[UnitGroup, ...] | tuple[SparseUnitGroup, ...]]"]


def _lower_sparse(
    members: "list[UnitTerm]", *, device: torch.device, dtype: torch.dtype,
) -> SparseUnitOp:
    """One sparse layer's terms under one trigger as one :class:`SparseUnitOp`
    (a unit's terms composed in registration order, as the dense spans)."""
    mlp = members[0].sparse
    assert mlp is not None
    neurons: dict[int, list[float]] = {}
    experts: dict[int, tuple[float, torch.Tensor]] = {}
    for term in members:
        c = float(term.coeff)
        mean = term.mean.to(torch.float32).reshape(-1)
        if term.kind == "expert":
            keep, bias = experts.get(term.start, (1.0, torch.zeros_like(mean)))
            experts[term.start] = (keep * (1.0 - c), bias * (1.0 - c) + c * mean)
        else:
            keep_b = neurons.setdefault(term.start, [1.0, 0.0])
            keep_b[0], keep_b[1] = keep_b[0] * (1.0 - c), keep_b[1] * (1.0 - c) + c * float(mean[0])
    return SparseUnitOp(
        mlp,
        [(n, kb[0], kb[1]) for n, kb in neurons.items()],
        [(e, kb[0], kb[1]) for e, kb in experts.items()],
        device=device, dtype=dtype,
    )


def _lower_unit_terms(
    terms: "list[UnitTerm]", *, device: torch.device, dtype: torch.dtype,
) -> LoweredUnits:
    """Group unit terms by module and trigger into one :class:`UnitOp` each
    (a sparse layer's: one :class:`SparseUnitOp`).

    Keyed by ``id(module)``.  Terms of one group compose in registration
    order on their spans (``keep ← keep·(1−c)``, ``bias ← bias·(1−c) + c·mean``),
    which is the sequential application of each term.
    """
    by_module: dict[int, tuple[torch.nn.Module, dict[Trigger, list[UnitTerm]]]] = {}
    for term in terms:
        _module, by_trigger = by_module.setdefault(id(term.module), (term.module, {}))
        by_trigger.setdefault(term.trigger, []).append(term)
    out: LoweredUnits = {}
    for key, (module, by_trigger) in by_module.items():
        if next(iter(by_trigger.values()))[0].sparse is not None:
            out[key] = (module, tuple(
                SparseUnitGroup(trigger=trigger, op=_lower_sparse(members, device=device, dtype=dtype))
                for trigger, members in by_trigger.items()
            ))
            continue
        groups: list[UnitGroup] = []
        for trigger, members in by_trigger.items():
            width = members[0].width
            keep = torch.ones(width, dtype=torch.float32)
            bias = torch.zeros(width, dtype=torch.float32)
            for term in members:
                if term.width != width:
                    raise ValueError("unit terms on one module disagree on its width")
                c = float(term.coeff)
                span = slice(term.start, term.stop)
                mean = term.mean.to(torch.float32).reshape(-1)
                keep[span] = keep[span] * (1.0 - c)
                bias[span] = bias[span] * (1.0 - c) + c * mean
            groups.append(UnitGroup(
                trigger=trigger,
                op=UnitOp(keep, bias, device=device, dtype=dtype),
            ))
        out[key] = (module, tuple(groups))
    return out


class SteeringPlan:
    """Composed steering terms for one stack head, lowered on demand.

    Built by the composer (or directly in tests) through :meth:`add_subspace`,
    :meth:`add_manifold` and :meth:`add_unit_ablation`, which validate as they
    register; lowering (:meth:`lower`, :meth:`lower_units`) and the compiled
    offsets (:meth:`static_offsets`) are memoized, so a cached plan
    re-installs without recomposing.
    """

    def __init__(self) -> None:
        self.affine: list[AffineTerm] = []
        self.curved: list[CurvedTerm] = []
        self.units: list[UnitTerm] = []
        self._lowered: dict[
            tuple[torch.device, torch.dtype], dict[int, tuple[Group, ...]]
        ] = {}
        self._lowered_units: dict[tuple[torch.device, torch.dtype], LoweredUnits] = {}
        self._offsets: "dict[int, torch.Tensor] | None | bool" = False

    def __bool__(self) -> bool:
        return bool(self.affine or self.curved or self.units)

    def _invalidate(self) -> None:
        self._lowered = {}
        self._lowered_units = {}
        self._offsets = False

    def add_unit_ablation(
        self,
        name: str,
        *,
        module: torch.nn.Module,
        start: int,
        stop: int,
        width: int,
        mean: torch.Tensor,
        coeff: float,
        trigger: Trigger = Trigger.BOTH,
        sparse: SparseMLP | None = None,
        kind: str = "neuron",
    ) -> None:
        """Register a unit mean-ablation (see :class:`UnitTerm`)."""
        if not 0 <= start < stop <= width:
            raise ValueError(f"unit span [{start}, {stop}) is outside width {width}")
        if kind != "expert" and int(mean.numel()) != stop - start:
            raise ValueError("unit mean does not cover its span")
        if not math.isfinite(float(coeff)):
            raise SteeringCompositionError(
                f"unit ablation {name!r} needs a finite coefficient, got {coeff!r}"
            )
        self.units.append(UnitTerm(
            name=name, module=module, start=int(start), stop=int(stop),
            width=int(width), mean=mean.detach().to("cpu", torch.float32).reshape(-1),
            coeff=float(coeff), trigger=_canonical_trigger(trigger), sparse=sparse, kind=kind,
        ))
        self._invalidate()

    def lower_units(self, device: torch.device, dtype: torch.dtype) -> LoweredUnits:
        """Per-module unit-ablation groups for ``device``/``dtype`` (memoized),
        keyed by ``id(module)``."""
        memo_key = (device, dtype)
        memo = self._lowered_units.get(memo_key)
        if memo is None:
            memo = _lower_unit_terms(self.units, device=device, dtype=dtype)
            self._lowered_units[memo_key] = memo
        return memo

    def add_subspace(
        self,
        name: str,
        synth: SynthesizedSubspace,
        *,
        trigger: Trigger = Trigger.BOTH,
    ) -> None:
        """Register a dispatch-synthesized merged affine subspace."""
        self.affine.append(AffineTerm(name, synth, _canonical_trigger(trigger)))
        self._invalidate()

    def add_manifold(
        self,
        name: str,
        manifold: Manifold,
        position: tuple[float, ...] | str,
        along: float,
        onto: float,
        trigger: Trigger = Trigger.BOTH,
        layers: "tuple[int, ...] | None" = None,
    ) -> None:
        """Register a curved-manifold term.

        ``position`` is an authoring coord tuple or a node label (resolved
        here).  ``along`` slides the foot toward the position as a fraction
        in ``[0, 1]`` (values above 1 cap at 1); ``onto`` collapses the
        off-surface residual.  Both are fractions on a curved fit, so a
        negative value has no meaning and raises rather than silently
        clamping to a no-op (the same expression on an affine fit would push
        away — ``fit_mode=auto`` can resolve either way per model).  The loom
        ``inverted`` regen negates ``along``, so inverting a curved term lands
        here too: a curved position has no opposite.  ``layers`` restricts
        the term to a nonempty subset of the fitted layers (``None``: all).
        """
        if along < 0.0 or onto < 0.0:
            raise SteeringCompositionError(
                f"manifold {name!r} is curved, so its along/onto coefficients "
                f"are fractions in [0, 1]; got along={along:g}, onto={onto:g}. "
                f"A curved position has no opposite, so the term cannot be "
                f"negated or inverted; steer toward a different position."
            )
        if layers is not None and (
            not layers or not set(layers) <= set(manifold.layers)
        ):
            raise SteeringCompositionError(
                f"manifold {name!r} cannot act on layers {sorted(layers)}; "
                f"it is fitted at {sorted(manifold.layers)}"
            )
        manifold.validate_runtime_geometry()
        resolved = manifold.resolve_position(position)
        domain = manifold.domain
        if len(resolved) != domain.intrinsic_dim:
            raise ManifoldArityError(
                f"manifold {name!r} has a {domain.intrinsic_dim}-dimensional "
                f"domain but the steering position has {len(resolved)} "
                f"coordinate(s)"
            )
        self.curved.append(CurvedTerm(
            name=name,
            manifold=manifold,
            position=tuple(float(c) for c in resolved),
            along=float(along),
            onto=float(onto),
            trigger=_canonical_trigger(trigger),
            shares=_manifold_layer_shares(manifold, layers),
        ))
        self._invalidate()

    def lower(
        self, device: torch.device, dtype: torch.dtype,
    ) -> dict[int, tuple[Group, ...]]:
        """Per-layer injection groups for ``device``/``dtype`` (memoized).

        Curved groups come first at each layer, then the affine groups in
        registration order; the affine subspace is orthogonalized against the
        curved spans so the two compose with zero cross-talk.  Two curved
        manifolds sharing a layer must be near-orthogonal or
        :class:`OverlappingManifoldError` raises.
        """
        memo_key = (device, dtype)
        memo = self._lowered.get(memo_key)
        if memo is not None:
            return memo
        by_layer: dict[int, list[Group]] = {}
        curved_owner: dict[int, str] = {}
        curved_frame_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for term in self.curved:
            manifold = term.manifold
            domain = manifold.domain
            along = min(1.0, term.along)
            onto = min(1.0, term.onto)
            periodic = isinstance(domain, BoxDomain) and any(
                ax.periodic for ax in domain.axes
            )
            target_coord = domain.clamp_position(
                torch.tensor(term.position, dtype=torch.float32)
            ).to(device)
            for layer_idx, share in term.shares.items():
                sub = manifold.layers[layer_idx]
                B_new = sub.basis.to(torch.float32)
                P_new = sub.read.to(torch.float32)
                prev = curved_frame_by_layer.get(layer_idx)
                if prev is not None:
                    # Mahalanobis cosines between the two orthonormal frames.
                    cross = float((B_new @ prev[1].T).abs().max().item())
                    if cross > _CURVED_ORTHO_TOL:
                        raise OverlappingManifoldError(
                            f"manifolds '{curved_owner[layer_idx]}' and "
                            f"'{term.name}' both cover layer {layer_idx} with "
                            f"non-orthogonal subspaces (max |cosine| = "
                            f"{cross:.3f} > {_CURVED_ORTHO_TOL}); curved "
                            f"manifolds sharing a layer must be orthogonal"
                        )
                    curved_frame_by_layer[layer_idx] = (
                        torch.cat([prev[0], B_new]), torch.cat([prev[1], P_new]),
                    )
                else:
                    curved_frame_by_layer[layer_idx] = (B_new, P_new)
                    curved_owner[layer_idx] = term.name
                if layer_idx not in manifold.origin:
                    raise ValueError(
                        f"curved manifold {manifold.name!r} has no neutral "
                        f"origin for layer {layer_idx}"
                    )
                eff_along = (
                    min(1.0, along * _MANIFOLD_ALONG_GAIN) if periodic
                    else along * share * _MANIFOLD_ALONG_GAIN
                )
                eff_onto = min(1.0, onto * share * _MANIFOLD_ONTO_GAIN)
                if eff_along == 0.0 and eff_onto == 0.0:
                    continue
                origin_coord = domain.clamp_position(
                    manifold.origin[layer_idx].reshape(-1).to(torch.float32)
                ).to(device)
                by_layer.setdefault(layer_idx, []).append(CurvedGroup(
                    trigger=term.trigger,
                    subspace=sub.to(device=device, dtype=torch.float32),
                    domain=domain,
                    target=target_coord,
                    origin=origin_coord,
                    along=eff_along,
                    onto=eff_onto,
                ))
        for affine in self.affine:
            lowered = _lower_affine_subspaces(
                affine.synth, curved_frame_by_layer=curved_frame_by_layer,
            )
            for L, low in lowered.items():
                by_layer.setdefault(L, []).append(AffineGroup(
                    trigger=affine.trigger,
                    op=AffineOp.from_lowered(low, device=device, dtype=dtype),
                ))
        result = {L: tuple(groups) for L, groups in by_layer.items()}
        self._lowered[memo_key] = result
        return result

    def static_offsets(self) -> "dict[int, torch.Tensor] | None":
        """Per-layer constant offsets, or ``None`` if not a constant add.

        ``{}`` for an empty plan; a ``{layer: (D,)}`` fp32 map when every term
        is an always-active pure push; ``None`` for anything that needs the
        per-token kernel (curved ``%``, a gate / phase trigger, an ``!``
        ablation) or a unit hook (``!neuron/…`` / ``!head/…``: a module
        pre-hook the compiled graph was not traced with).  The offsets come
        from the same :class:`LoweredAffine` the transient :class:`AffineOp`
        consumes, so compiled and eager pushes are one computation.
        """
        if self._offsets is not False:
            return self._offsets  # pyright: ignore[reportReturnType]  # memo sentinel is False only
        offsets: "dict[int, torch.Tensor] | None" = {}
        if self.curved or self.units:
            offsets = None
        else:
            for affine in self.affine:
                if affine.trigger is not Trigger.BOTH:
                    offsets = None
                    break
                lowered = _lower_affine_subspaces(affine.synth)
                if not all(low.is_pure_push for low in lowered.values()):
                    offsets = None
                    break
                assert offsets is not None
                for L, low in lowered.items():
                    c = low.offset()
                    offsets[L] = offsets[L] + c if L in offsets else c
        self._offsets = offsets
        return offsets


class SteeringHook:
    """One steered layer: its lowered groups and the forward hook running them.

    The hook short-circuits to a single :meth:`AffineOp.apply` when the layer
    carries exactly one always-active affine group — the dominant case, a
    fixed tensor-op sequence with no :class:`TriggerContext` read (what makes
    a steered generation StaticCache / ``torch.compile`` eligible, see
    :meth:`SteeringManager.static_steerable`).  Otherwise it walks the groups
    in order, skipping inactive triggers and threading each curved group's
    per-token foot.
    """

    def __init__(self) -> None:
        self.groups: tuple[Group, ...] = ()
        self._static: AffineOp | None = None
        self._always_active = True
        # Warm-start foot per group (``None`` = cold, seed at the origin);
        # only curved groups use it.
        self._feet: list[torch.Tensor | None] = []
        self._ctx: TriggerContext | None = None
        self._handle: Any = None

    @property
    def is_static(self) -> bool:
        return self._static is not None

    def recompose(self, groups: "tuple[Group, ...] | list[Group]", ctx: TriggerContext) -> None:
        """Arm this layer with ``groups``; a new group set cold-starts every foot."""
        self.groups = tuple(groups)
        self._ctx = ctx
        self._always_active = all(g.trigger is Trigger.BOTH for g in self.groups)
        only = self.groups[0] if len(self.groups) == 1 else None
        self._static = (
            only.op
            if isinstance(only, AffineGroup) and self._always_active
            else None
        )
        self.reset_feet()

    def reset_feet(self) -> None:
        self._feet = [None] * len(self.groups)

    def hook_fn(self, module: Any, input: Any, output: Any) -> Any:
        static = self._static
        if static is not None:
            static.apply(output if isinstance(output, torch.Tensor) else output[0])
            return output
        groups = self.groups
        ctx = self._ctx
        if not groups or ctx is None:
            return output
        hidden = output if isinstance(output, torch.Tensor) else output[0]
        always = self._always_active
        for i, group in enumerate(groups):
            if not always and not _trigger_active(group.trigger, ctx):
                continue
            if isinstance(group, AffineGroup):
                group.op.apply(hidden)
            else:
                self._apply_curved(i, group, hidden)
        return output

    def _apply_curved(
        self, i: int, group: CurvedGroup, hidden: torch.Tensor,
    ) -> None:
        """Run one curved group with a warm-started nearest-point foot.

        The previous token's refined foot seeds one Gauss-Newton step; a cold
        foot (first fire, or a leading shape that no longer broadcasts — a
        re-prefill or batch change) seeds at the origin with
        :data:`_MANIFOLD_COLD_GN_STEPS`.  The last position's foot carries
        forward, so prefill hands its final prompt position to decode.
        """
        lead = hidden.shape[:-1]
        seed = self._feet[i]
        if seed is not None and seed.shape[:-1] == lead:
            foot_seed = seed
            gn_steps = 1
        else:
            n = int(group.origin.shape[-1])
            foot_seed = group.origin.reshape((1,) * len(lead) + (n,)).expand(*lead, n)
            gn_steps = _MANIFOLD_COLD_GN_STEPS
        h_new, foot = subspace_inject(
            hidden, group.subspace, group.domain, group.target, foot_seed,
            group.along, group.onto, gn_steps=gn_steps, origin=group.origin,
        )
        hidden.copy_(h_new)
        self._feet[i] = foot[..., -1:, :].detach()

    def attach(self, layer_module: torch.nn.Module) -> None:
        """Register the forward hook on a layer module."""
        self._handle = layer_module.register_forward_hook(self.hook_fn)

    def detach(self) -> None:
        """Remove the forward hook."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class SteeringManager:
    """The installed steering state of one model.

    Owns the per-generation :class:`TriggerContext` every hook reads (the
    generation loop mutates it at lifecycle boundaries), the installed
    :class:`SteeringPlan`, and — on compiled CUDA/MPS sessions — the
    persistent per-layer offset buffers traced into the compiled graph.
    """

    def __init__(self) -> None:
        self.hooks: dict[int, SteeringHook] = {}
        #: Unit-ablation hooks, keyed by ``id`` of the module they sit on.
        self.unit_hooks: dict[int, UnitHook | SparseUnitHook] = {}
        self.plan: SteeringPlan | None = None
        self.ctx: TriggerContext = TriggerContext()
        # True iff the installed plan rides the persistent offset buffers
        # (routes the decode loop to the compiled module + StaticCache).
        self.uses_compiled_offsets: bool = False
        self._compiled_offsets: dict[int, torch.Tensor] = {}
        self._compiled_offset_handles: list[Any] = []

    def install(
        self,
        plan: SteeringPlan,
        model_layers: torch.nn.ModuleList,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Make ``plan`` the installed steering, replacing whatever was there.

        A static pure-push plan on a session with adopted offset buffers
        writes them in place (valid on both the compiled graph and the eager
        fallback, which carry the same persistent hooks) and attaches no
        transient hook.  Anything else zeroes the buffers and attaches one
        transient :class:`SteeringHook` per steered layer and one
        :class:`UnitHook` per module carrying unit ablations.  Everything that
        can fail (lowering, overlap checks) runs before any state changes, so
        a raising install leaves the previous plan in place.
        """
        offsets = plan.static_offsets() if self._compiled_offsets else None
        lowered = plan.lower(device, dtype) if offsets is None else {}
        lowered_units = plan.lower_units(device, dtype) if offsets is None else {}
        if offsets is not None:
            self._detach_hooks()
            self._write_offsets(offsets)
            self.uses_compiled_offsets = True
        else:
            self._write_offsets({})
            self.uses_compiled_offsets = False
            for idx in list(self.hooks):
                if idx not in lowered:
                    self.hooks.pop(idx).detach()
            for idx, groups in lowered.items():
                hook = self.hooks.get(idx)
                if hook is None:
                    hook = SteeringHook()
                    hook.attach(model_layers[idx])
                    self.hooks[idx] = hook
                hook.recompose(groups, self.ctx)
            for key in list(self.unit_hooks):
                if key not in lowered_units:
                    self.unit_hooks.pop(key).detach()
            for key, (module, unit_groups) in lowered_units.items():
                unit_hook = self.unit_hooks.get(key)
                if unit_hook is None:
                    first = unit_groups[0]
                    unit_hook = (
                        SparseUnitHook(module, first.op.mlp.module)
                        if isinstance(first, SparseUnitGroup) else UnitHook(module)
                    )
                    unit_hook.attach()
                    self.unit_hooks[key] = unit_hook
                unit_hook.recompose(unit_groups, self.ctx)  # type: ignore[arg-type]
        self.plan = plan

    def clear_all(self) -> None:
        """Uninstall all steering: detach hooks and zero the offset buffers."""
        self._detach_hooks()
        self._write_offsets({})
        self.uses_compiled_offsets = False
        self.plan = None

    def all_fast_path(self) -> bool:
        """True iff no transient steering hook is attached.

        Holds both unsteered and when the plan rides the compiled offsets, so
        it answers "is graph capture eligible", not "is this unsteered" (read
        :attr:`uses_compiled_offsets` alongside it for that).  A unit hook is
        transient: the compiled graph was traced without it.
        """
        return not self.hooks and not self.unit_hooks

    def static_steerable(self) -> bool:
        """True iff steering is attached and every hook is static (one
        always-active affine op per layer, one always-active unit op per
        module).

        Each hook then runs one fixed tensor-op sequence with no trigger read
        or foot state, so StaticCache stays valid.  False when unsteered
        (:meth:`all_fast_path`'s case).
        """
        return bool(self.hooks or self.unit_hooks) and all(
            h.is_static for h in self.hooks.values()
        ) and all(h.is_static for h in self.unit_hooks.values())

    def reset_manifold_feet(self) -> None:
        """Cold-start every hook's per-token foot (called at generation start)."""
        for hook in self.hooks.values():
            hook.reset_feet()

    def _detach_hooks(self) -> None:
        for hook in self.hooks.values():
            hook.detach()
        self.hooks.clear()
        for unit_hook in self.unit_hooks.values():
            unit_hook.detach()
        self.unit_hooks.clear()

    # -- persistent compile-clean offset buffers -------------------------------

    def adopt_compiled_offsets(
        self, buffers: dict[int, torch.Tensor], handles: list[Any],
    ) -> None:
        """Adopt the per-layer offset buffers + hook handles.

        Built by :func:`install_persistent_offset_hooks` before
        ``torch.compile`` so the branchless ``add_(offset)`` hooks are traced
        into the captured graph.
        """
        self._compiled_offsets = buffers
        self._compiled_offset_handles = handles

    def has_compiled_offsets(self) -> bool:
        return bool(self._compiled_offsets)

    def _write_offsets(self, offsets: dict[int, torch.Tensor]) -> None:
        # In place (``copy_`` casts to the buffer's device/dtype): reassigning
        # a buffer would change its identity and force a retrace.  Layers the
        # plan doesn't touch are zeroed.
        for L, buf in self._compiled_offsets.items():
            c = offsets.get(L)
            if c is None:
                buf.zero_()
            else:
                buf.copy_(c)

    def detach_compiled_offsets(self) -> None:
        """Remove the persistent offset hooks (compile failure / teardown)."""
        for h in self._compiled_offset_handles:
            h.remove()
        self._compiled_offset_handles = []
        self._compiled_offsets = {}
        self.uses_compiled_offsets = False


def install_persistent_offset_hooks(
    layers: "torch.nn.ModuleList",
    hidden_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> "tuple[dict[int, torch.Tensor], list[Any]]":
    """Attach one branchless ``hidden.add_(offset)`` forward hook per layer.

    Call **before** ``torch.compile`` so the add is captured in the traced
    graph; :meth:`SteeringManager.install` then updates the zero-initialized
    buffers in place without retracing.  Returns ``(buffers, handles)`` for
    :meth:`SteeringManager.adopt_compiled_offsets`.
    """
    buffers: dict[int, torch.Tensor] = {}
    handles: list[Any] = []

    def _make(buf: torch.Tensor) -> Any:
        def _hook(module: Any, inp: Any, out: Any) -> Any:
            h = out if isinstance(out, torch.Tensor) else out[0]
            h.add_(buf)
            return out
        return _hook

    for idx in range(len(layers)):
        buf = torch.zeros(hidden_size, device=device, dtype=dtype)
        buffers[idx] = buf
        handles.append(layers[idx].register_forward_hook(_make(buf)))
    return buffers, handles
