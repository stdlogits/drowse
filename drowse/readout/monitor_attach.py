"""The device side of a geometry probe's attach for :class:`~drowse.readout.monitor.Monitor`.

drowse-core owns the attach algebra (:class:`drowse._core.GeometryProbe`):
the whitened factors, the share weights, the soft-assignment bandwidths and
their log-volume bias, the ``@label`` scale and the inspector payload, all
computed once on the host in f64.  This module wraps them for the torch read
engines: :class:`AttachedManifoldProbe` / :class:`_LayerWhiten` hold the
core's arrays as tensors, packed onto the probe's device; :class:`_FactorStack`
is the Monitor's single device copy of the whitener's Woodbury factors; a
curved probe's :class:`_CurvedStack` stacks its layers for the batched read.
The one per-token primitive kept here is :func:`_curved_geometry` (the curved
probe's per-layer projections, every layer at once).  This module must not
import :mod:`drowse.readout.monitor`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from drowse import _core
from drowse.errors import WhitenerError
from drowse.geometry.coreconv import core_manifold, t32, whitener_core
from drowse.geometry.invert import invert_stacked
from drowse.geometry.packing import pack_to_device
from drowse.geometry.subspace import StackedRbf

if TYPE_CHECKING:
    from drowse.geometry.manifold import Manifold

# ---------------------------------------------------------------------------
# Module-level constants re-exported to monitor.py
# ---------------------------------------------------------------------------

# Default top-N nearest-node count for manifold probes.  Per-probe
# override available on ``Monitor.add_probe``.
DEFAULT_NEAREST_TOP_N: int = _core.DEFAULT_NEAREST_TOP_N

# Synthetic label for the neutral anchor in the nearest-node readout.  Every
# fit is neutral-anchored (the per-model neutral mean is the frame origin), so
# neutral is a *point* in the same whitened metric the nodes live in — not a
# stored corpus node.  It competes in the ``nearest`` ranking as a virtual
# candidate (computed, never written to ``node_labels`` / ``node_coords``): when
# the running activation sits closer to the origin than to any node, ``nearest``
# reports ``("neutral", dist)`` and ``flat_scalars`` exposes the uniform
# ``<probe>@neutral`` gate channel.  Suppressed when a manifold already carries a
# real node with this label (the corpus node owns the name).
NEUTRAL_LABEL: str = _core.NEUTRAL_LABEL

# Guard against division by zero in the subspace_fraction / cosine
# denominator (a zero or near-zero activation norm).
_FRACTION_EPSILON: float = 1e-8


# ---------------------------------------------------------------------------
# Woodbury factors — one device copy per Monitor, stacked by layer
# ---------------------------------------------------------------------------

def _woodbury_apply(
    v: torch.Tensor, X: torch.Tensor, K: torch.Tensor, lam: float,
) -> torch.Tensor:
    """On-device ``Σ_reg⁻¹ v = (1/λ)(v − Xᵀ K (X v))`` (Woodbury).

    The hot-path companion to :meth:`LayerWhitener.apply_inv` (which
    force-promotes to fp32/CPU).  ``v`` is ``[..., D]``; ``X`` ``[N, D]``,
    ``K`` ``[N, N]`` (symmetric), all on one device.  Pure matmuls, no sync.
    """
    Xv = v @ X.transpose(0, 1)        # [..., N]
    KXv = Xv @ K                      # [..., N]  (K symmetric)
    return (v - KXv @ X) / lam        # [..., D]


@dataclass(frozen=True, eq=False)
class _FactorStack:
    """The whitener's Woodbury factors for a set of layers, stacked on one device.

    The Monitor's single owner of device-resident ``(X, K, λ)``: every probe,
    the batched flat engine, and the curved per-probe path read factors from
    here, so a layer's factors exist once per device no matter how many probes
    read it (attach and detach never re-upload or duplicate them).  Immutable:
    :meth:`grown` returns a new stack covering extra layers, and an engine built
    over a stack keeps reading exactly that stack.

    ``X`` is ``(n, N, D)`` and ``K`` ``(n, N, N)`` with ``N`` zero-padded to the
    widest layer — exact, since padded rows of ``X`` and padded rows/cols of
    ``K`` contribute nothing to ``Xᵀ K X v``.
    """

    layers: tuple[int, ...]
    index: dict[int, int]
    X: torch.Tensor          # (n, N, D)
    K: torch.Tensor          # (n, N, N)
    lam: torch.Tensor        # (n, 1, 1)
    lam_list: tuple[float, ...]

    @property
    def device(self) -> torch.device:
        return self.X.device

    @staticmethod
    def build(
        whitener: Any, layers: "list[int]", device: torch.device,
    ) -> "_FactorStack":
        """Upload ``layers``' factors (all must be covered by ``whitener``).

        The stack is assembled on the CPU and uploaded once.  Assembling it
        on an MPS device (per-layer uploads, pads, a stack, repeated on every
        grow) leaves a trail of freed small blocks in the heap allocator,
        and every later allocation, each decode step's KV-cache ``cat``
        included, pays to coalesce them: about 15% of unsteered tok/s.
        """
        cpu = torch.device("cpu")
        stack = _FactorStack._from_parts(
            [
                whitener.woodbury_factors(L, device=cpu, dtype=torch.float32)
                for L in layers
            ],
            layers,
        )
        if device == cpu:
            return stack
        return _FactorStack(
            layers=stack.layers,
            index=stack.index,
            X=stack.X.to(device),
            K=stack.K.to(device),
            lam=stack.lam.to(device),
            lam_list=stack.lam_list,
        )

    @staticmethod
    def _from_parts(
        parts: "list[tuple[torch.Tensor, torch.Tensor, float]]",
        layers: "list[int]",
    ) -> "_FactorStack":
        n_max = max(int(X.shape[0]) for X, _K, _lam in parts)
        dims = {int(X.shape[1]) for X, _K, _lam in parts}
        if len(dims) != 1:
            raise WhitenerError(
                f"whitener layers {sorted(layers)} disagree on hidden dim "
                f"{sorted(dims)}; one Monitor reads one residual width"
            )
        Xs, Ks = [], []
        for X, K, _lam in parts:
            pad = n_max - int(X.shape[0])
            if pad:
                X = torch.nn.functional.pad(X, (0, 0, 0, pad))
                K = torch.nn.functional.pad(K, (0, pad, 0, pad))
            Xs.append(X)
            Ks.append(K)
        lam_list = tuple(float(lam) for _X, _K, lam in parts)
        X0 = Xs[0]
        return _FactorStack(
            layers=tuple(layers),
            index={L: i for i, L in enumerate(layers)},
            X=torch.stack(Xs).contiguous(),
            K=torch.stack(Ks).contiguous(),
            lam=torch.tensor(
                lam_list, device=X0.device, dtype=torch.float32,
            ).reshape(-1, 1, 1),
            lam_list=lam_list,
        )

    def covers(self, layers: "Any") -> bool:
        return all(L in self.index for L in layers)

    def grown(self, whitener: Any, layers: "Any") -> "_FactorStack":
        """This stack extended to cover ``layers`` (``self`` when it already does)."""
        missing = sorted({int(L) for L in layers} - set(self.index))
        if not missing:
            return self
        return _FactorStack.build(whitener, [*self.layers, *missing], self.device)

    def factors(self, layer: int) -> "tuple[torch.Tensor, torch.Tensor, float]":
        i = self.index[layer]
        return self.X[i], self.K[i], self.lam_list[i]

    def apply(self, layer: int, v: torch.Tensor) -> torch.Tensor:
        """``Σ_L⁻¹ v`` for one layer (``v`` ``[..., D]``)."""
        X, K, lam = self.factors(layer)
        return _woodbury_apply(v, X, K, lam)

    def apply_stack(self, H: torch.Tensor) -> torch.Tensor:
        """``Σ_L⁻¹ h`` for every stacked layer at once: ``H`` is ``(n, T, D)``."""
        Xv = torch.bmm(H, self.X.transpose(1, 2))      # (n, T, N)
        KXv = torch.bmm(Xv, self.K)                    # (n, T, N)
        return (H - torch.bmm(KXv, self.X)) / self.lam


# ---------------------------------------------------------------------------
# The attached probe: drowse-core's factors as tensors
# ---------------------------------------------------------------------------

@dataclass
class AttachedManifoldProbe:
    """One manifold registered on a :class:`~drowse.readout.monitor.Monitor`.

    Pairs the loaded :class:`~drowse.geometry.manifold.Manifold` artifact
    (the device form the curved read's surfaces come from) with ``core``,
    drowse-core's :class:`~drowse._core.GeometryProbe`, and the core's
    factors as tensors packed onto the probe's device for the hot path.
    ``node_values_reduced`` is the per-layer ``(K, R)`` node activations in
    subspace coords; ``share_weights`` the per-layer Mahalanobis share,
    floored and normalized to sum 1, that weights every cross-layer
    aggregation (the layer carrying the most push is the most reliable to
    read from).
    """

    name: str
    manifold: "Manifold"
    core: "_core.GeometryProbe"
    # Candidate order and exact lookup: corpus nodes plus, when injected, the
    # synthetic neutral anchor (duplicate corpus labels resolve to their last
    # occurrence).
    candidate_labels: tuple[str, ...]
    label_to_candidate_idx: dict[str, int]
    top_n: int = DEFAULT_NEAREST_TOP_N
    is_affine: bool = True
    # Whether the neutral anchor competes as a virtual candidate (see
    # :data:`NEUTRAL_LABEL`): a real node named ``neutral`` owns the label.
    inject_neutral: bool = True
    node_values_reduced: dict[int, torch.Tensor] = field(default_factory=dict)
    share_weights: dict[int, float] = field(default_factory=dict)
    # Per-candidate soft-assignment bandwidth ``τ`` ``(Kc,)`` in the whitened
    # metric, and the Gaussian log-volume bias ``−R·log τ`` the hot-path logit
    # adds (``softmax(−d²/2τ² − R·log τ)``, the isotropic mixture posterior;
    # without the bias a diffuse candidate swallows probability from far
    # away).  drowse-core computes both at attach.
    assign_bandwidth: torch.Tensor | None = None
    assign_logvol_bias: torch.Tensor | None = None
    # The median node bandwidth: ``nearest`` / ``@label`` distances read in
    # typical label spacings (a uniform rescale, so the raw ranking stands).
    label_scale: float = 1.0
    # Per-layer Mahalanobis factors (see :class:`_LayerWhiten`).
    whitened: dict[int, "_LayerWhiten"] = field(default_factory=dict)
    # A curved probe's read state, every layer stacked (``None`` for a flat
    # probe, which the Monitor's ``_FlatEngine`` reads instead).
    curved: "_CurvedStack | None" = None

    @property
    def node_coords_host(self) -> list[list[float]]:
        """The authoring node coords from the core's host copy: the probe
        listing reads them beside a model op without touching the device."""
        return self.core.node_coords


@dataclass
class _LayerWhiten:
    """One probed layer's Mahalanobis factors, from drowse-core's attach.

    ``m_r_inv`` and ``chol`` are the ``(R, R)`` inverse and lower-Cholesky
    factor of the subspace-restricted inverse covariance ``M_R = B Σ⁻¹ Bᵀ``;
    ``node_white`` the ``(K, R)`` nodes in the whitened frame (``v_reduced @
    chol``), so a plain distance against the whitened query is the
    Mahalanobis distance restricted to the subspace.  ``neutral_white`` is the
    neutral anchor in the same frame (zero for a flat fit, whose frame origin
    is neutral; the baked origin's surface point for a curved one), and
    ``node_white_aug`` the candidates a read measures: ``node_white`` with
    the anchor appended when the probe injects it.  ``s_mean`` is ``Σ⁻¹
    mean``, so a read centers the shared ``Σ⁻¹h`` with one subtract.  A flat
    layer carries its affine reduced→domain map ``dom = c @ coord_Sᵀ +
    coord_b``; a curved one recovers coords through the foot solve.  The
    Woodbury factors themselves live once on the Monitor's
    :class:`_FactorStack`.
    """

    m_r_inv: torch.Tensor      # (R, R)
    chol: torch.Tensor         # (R, R)
    node_white: torch.Tensor   # (K, R)
    neutral_white: torch.Tensor  # (R,)
    node_white_aug: torch.Tensor  # (Kc, R)
    mean: torch.Tensor         # (D,)
    basis: torch.Tensor        # (R, D)
    s_mean: torch.Tensor       # (D,)
    coord_S: torch.Tensor | None = None   # (n_dim, R)
    coord_b: torch.Tensor | None = None   # (n_dim,)


def _attach_manifold_probe(
    name: str,
    manifold: "Manifold",
    *,
    top_n: int = DEFAULT_NEAREST_TOP_N,
    whitener: Any,
) -> "AttachedManifoldProbe":
    """Attach ``manifold`` as a probe on the device its tensors live on.

    drowse-core computes the factors on the host; they and the curved stack
    are assembled on the CPU and the finished probe uploads packed
    (:func:`~drowse.geometry.packing.pack_to_device`).  Attaching on the
    device itself would interleave the probe's long-lived per-layer tensors
    with transient ones and fragment the MPS heap for every later decode.
    """
    layers = list(manifold.layers.values())
    device = layers[0].mean.device if layers else manifold.node_coords.device
    if device.type == "cpu":
        return _attach_on_host(name, manifold, top_n=top_n, whitener=whitener)
    probe = _attach_on_host(
        name, manifold.to(device=torch.device("cpu"), dtype=torch.float32),
        top_n=top_n, whitener=whitener,
    )
    probe.manifold = manifold
    pack_to_device(probe, device, skip=("manifold", "core"))
    return probe


def _attach_on_host(
    name: str,
    manifold: "Manifold",
    *,
    top_n: int,
    whitener: Any,
) -> "AttachedManifoldProbe":
    """Build an :class:`AttachedManifoldProbe` from drowse-core's attach.

    The whitener must cover every fitted layer (``WhitenerError``; reads are
    Mahalanobis-only), and every share must be finite and positive.
    """
    manifold.validate_runtime_geometry()
    core = _core.GeometryProbe(
        name, core_manifold(manifold), whitener_core(whitener), int(top_n),
    )
    whitened: dict[int, _LayerWhiten] = {}
    node_values_reduced: dict[int, torch.Tensor] = {}
    share_weights: dict[int, float] = {}
    for layer in core.layers:
        f = core.layer(layer)
        sub = manifold.layers[layer]
        coord_S, coord_b = f["coord_S"], f["coord_b"]
        whitened[layer] = _LayerWhiten(
            m_r_inv=t32(f["m_r_inv"]),
            chol=t32(f["chol"]),
            node_white=t32(f["node_white"]),
            neutral_white=t32(f["neutral_white"]),
            node_white_aug=t32(f["candidates_white"]),
            mean=sub.mean.to(torch.float32),
            basis=sub.basis.to(torch.float32),
            s_mean=t32(f["s_mean"]),
            coord_S=None if coord_S is None else t32(coord_S),
            coord_b=None if coord_b is None else t32(coord_b),
        )
        node_values_reduced[layer] = t32(f["node_reduced"])
        share_weights[layer] = float(f["share"])
    candidate_labels = tuple(core.candidate_labels)
    tau, logvol = core.tau, core.logvol_bias
    probe = AttachedManifoldProbe(
        name=name,
        manifold=manifold,
        core=core,
        candidate_labels=candidate_labels,
        # A duplicated label resolves to its last occurrence, as
        # ``GeometryProbe.candidate`` does.
        label_to_candidate_idx={label: i for i, label in enumerate(candidate_labels)},
        top_n=int(top_n),
        is_affine=bool(core.is_affine),
        inject_neutral=bool(core.inject_neutral),
        node_values_reduced=node_values_reduced,
        share_weights=share_weights,
        assign_bandwidth=None if tau is None else t32(tau),
        assign_logvol_bias=None if logvol is None else t32(logvol),
        label_scale=float(core.label_scale),
        whitened=whitened,
    )
    if not probe.is_affine and probe.whitened:
        probe.curved = _CurvedStack.build(probe)
    if _shadow_enabled():
        from drowse._shadow.attach import compare_attach

        compare_attach(probe, manifold, whitener, top_n=int(top_n))
    return probe


def _shadow_enabled() -> bool:
    from drowse._shadow import ENABLED

    return ENABLED


@dataclass(eq=False)
class _RankGroup:
    """A curved stack's layers of one rank and their stacked surfaces."""

    rows: tuple[int, ...]          # the layers' rows in the stack
    index: torch.Tensor            # (Lg,) the same rows, on the read device
    surfaces: StackedRbf


@dataclass(eq=False)
class _CurvedStack:
    """A curved probe's per-layer read factors, stacked over its layers.

    The curved read's per-layer algebra (the M-projection, the whitened node
    distances, the foot solve, the σ-field) is a few small kernels per layer;
    run layer by layer it is thousands of kernel launches per token.  Stacked
    over the probe's layers (``L``, manifold order) the elementwise work and
    the foot solve are one fixed sequence whatever ``L`` is.  The factors'
    ``R`` axes are zero-padded to the widest rank (every reduction reads a
    layer at its own rank); the surfaces stack per rank (``groups``, one entry
    for the usual rank-uniform fit), so the solve never pads.  Built on the
    host at attach from the probe's :class:`_LayerWhiten` factors and uploaded
    packed with the probe; :meth:`subset` serves a read that saw only some of
    the layers.
    """

    layers: tuple[int, ...]
    ranks: tuple[int, ...]
    # Share weights renormalized over ``layers`` (host floats and ``(L,)``).
    w_shared: dict[int, float]
    weights: torch.Tensor          # (L,)
    # Row of the heaviest layer: the circular-mean reference coordinate.
    reference: int
    mean: torch.Tensor             # (L, D)
    s_mean: torch.Tensor           # (L, D)   Σ⁻¹ mean
    basis: torch.Tensor            # (L, R, D)
    m_r_inv: torch.Tensor          # (L, R, R)
    chol: torch.Tensor             # (L, R, R)
    node_white_aug: torch.Tensor   # (L, Kc, R)
    node_coords: torch.Tensor      # (K, n) authoring node coords (solve seeds)
    groups: dict[int, _RankGroup]  # rank -> its layers' surfaces
    # Each layer's row in the groups' concatenation (read with several groups).
    order: torch.Tensor

    @staticmethod
    def build(probe: "AttachedManifoldProbe") -> "_CurvedStack":
        manifold = probe.manifold
        layers = tuple(L for L in manifold.layers if L in probe.whitened)
        whs = [probe.whitened[L] for L in layers]
        ranks = tuple(int(wh.basis.shape[0]) for wh in whs)
        R = max(ranks)
        device = whs[0].mean.device

        def pad_rows(t: torch.Tensor, r: int) -> torch.Tensor:   # (r, X) -> (R, X)
            return torch.nn.functional.pad(t, (0, 0, 0, R - r))

        def pad_cols(t: torch.Tensor, r: int) -> torch.Tensor:   # (X, r) -> (X, R)
            return torch.nn.functional.pad(t, (0, R - r))

        groups: dict[int, _RankGroup] = {}
        for rank in sorted(set(ranks)):
            rows = tuple(i for i, r in enumerate(ranks) if r == rank)
            groups[rank] = _RankGroup(
                rows=rows,
                index=torch.tensor(rows, device=device, dtype=torch.long),
                surfaces=StackedRbf.build(
                    [manifold.layers[layers[i]] for i in rows], device,
                ),
            )
        stacked = _CurvedStack(
            layers=layers,
            ranks=ranks,
            w_shared={},
            weights=torch.zeros(0),
            reference=0,
            mean=torch.stack([wh.mean for wh in whs]),
            s_mean=torch.stack([wh.s_mean for wh in whs]),
            basis=torch.stack([pad_rows(wh.basis, r) for wh, r in zip(whs, ranks)]),
            m_r_inv=torch.stack([
                pad_cols(pad_rows(wh.m_r_inv, r), r) for wh, r in zip(whs, ranks)
            ]),
            chol=torch.stack([
                pad_cols(pad_rows(wh.chol, r), r) for wh, r in zip(whs, ranks)
            ]),
            node_white_aug=torch.stack([
                pad_cols(wh.node_white_aug, r) for wh, r in zip(whs, ranks)
            ]),
            node_coords=manifold.node_coords.to(torch.float32).clone(),
            groups=groups,
            order=_concat_order(groups, len(layers), device),
        )
        stacked._reweigh(probe.share_weights)
        return stacked

    def _reweigh(self, share_weights: dict[int, float]) -> None:
        total = sum(share_weights[L] for L in self.layers)
        self.w_shared = {L: share_weights[L] / total for L in self.layers}
        self.weights = torch.tensor(
            [self.w_shared[L] for L in self.layers],
            device=self.mean.device, dtype=torch.float32,
        )
        heaviest = max(self.layers, key=lambda layer: self.w_shared[layer])
        self.reference = self.layers.index(heaviest)

    @property
    def has_sigma(self) -> bool:
        return next(iter(self.groups.values())).surfaces.sigma_rbf_weights is not None

    def solve(
        self, domain: Any, c: torch.Tensor, warm_start: torch.Tensor | None,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Every layer's foot (``(L, n)``) and residual (``(L,)``) for ``c`` ``(L, R)``."""
        if len(self.groups) == 1:
            ((rank, group),) = self.groups.items()
            return invert_stacked(
                group.surfaces, domain, c[:, :rank], self.node_coords,
                warm_start=warm_start,
            )
        feet: list[torch.Tensor] = []
        dists: list[torch.Tensor] = []
        for rank, group in self.groups.items():
            pos, dist = invert_stacked(
                group.surfaces, domain,
                c.index_select(0, group.index)[:, :rank].contiguous(), self.node_coords,
                warm_start=(
                    None if warm_start is None
                    else warm_start.index_select(0, group.index)
                ),
            )
            feet.append(pos)
            dists.append(dist)
        return (
            torch.cat(feet).index_select(0, self.order),
            torch.cat(dists).index_select(0, self.order),
        )

    def sigma_at(self, embedded: torch.Tensor) -> torch.Tensor:
        """Every layer's σ at its own embedded foot ``(L, m)`` → ``(L,)``."""
        if len(self.groups) == 1:
            return next(iter(self.groups.values())).surfaces.sigma_at(embedded)
        return torch.cat([
            group.surfaces.sigma_at(embedded.index_select(0, group.index))
            for group in self.groups.values()
        ]).index_select(0, self.order)

    def subset(
        self, layers: tuple[int, ...], share_weights: dict[int, float],
    ) -> "_CurvedStack":
        """The stack restricted to ``layers`` (a read that saw only some)."""
        device = self.mean.device
        rows = [self.layers.index(L) for L in layers]
        new_row = {old: new for new, old in enumerate(rows)}
        idx = torch.tensor(rows, device=device, dtype=torch.long)

        def pick(t: torch.Tensor) -> torch.Tensor:
            return t.index_select(0, idx)

        groups: dict[int, _RankGroup] = {}
        for rank, group in self.groups.items():
            local = [j for j, old in enumerate(group.rows) if old in new_row]
            if not local:
                continue
            kept = tuple(new_row[group.rows[j]] for j in local)
            groups[rank] = _RankGroup(
                rows=kept,
                index=torch.tensor(kept, device=device, dtype=torch.long),
                surfaces=group.surfaces.select(
                    torch.tensor(local, device=device, dtype=torch.long),
                ),
            )
        out = _CurvedStack(
            layers=layers,
            ranks=tuple(self.ranks[i] for i in rows),
            w_shared={},
            weights=self.weights,
            reference=0,
            mean=pick(self.mean),
            s_mean=pick(self.s_mean),
            basis=pick(self.basis),
            m_r_inv=pick(self.m_r_inv),
            chol=pick(self.chol),
            node_white_aug=pick(self.node_white_aug),
            node_coords=self.node_coords,
            groups=groups,
            order=_concat_order(groups, len(layers), device),
        )
        out._reweigh(share_weights)
        return out


def _concat_order(
    groups: dict[int, _RankGroup], n: int, device: torch.device,
) -> torch.Tensor:
    """Each stack row's position in the rank groups' concatenation."""
    concat = [row for group in groups.values() for row in group.rows]
    position = {row: k for k, row in enumerate(concat)}
    return torch.tensor([position[i] for i in range(n)], device=device, dtype=torch.long)


def _curved_geometry(
    cs: _CurvedStack, h: torch.Tensor, sih: torch.Tensor,
) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]":
    """A curved probe's per-layer readout pieces at one state, every layer at once.

    ``h`` and ``sih`` are ``(L, D)``: the state and ``Σ⁻¹h`` at each of the
    stack's layers.  ``Σ⁻¹h`` is probe-independent, so the Monitor computes it
    once per layer per read (:meth:`_FactorStack.apply_stack`) and every probe
    centers it with one subtract (``Σ⁻¹(h − mean) = sih − s_mean``).  Returns
    ``(frac (L,), cdist_query (L, R), invert_query (L, R), node_dist (L, Kc))``:

    * ``frac`` — in ``[0, 1]``, the whitened **M-orthogonal** in-subspace
      energy share ``sqrt(gᵀ M_R⁻¹ g) / ‖x‖_M`` with ``g = B Σ⁻¹ x``;
    * ``cdist_query`` — the whitened query ``Lᵀc``, so a plain distance
      against ``node_white`` is the Mahalanobis distance;
    * ``invert_query`` — the M-orthogonal projection coords ``c = M_R⁻¹ g``
      for :func:`~drowse.geometry.invert.invert_stacked`;
    * ``node_dist`` — the whitened distance to each candidate (the nodes,
      then neutral when injected).

    Elementwise work runs over the whole stack; each reduction (the norms,
    the projections onto a layer's basis) runs on its own layer's rows, at
    the layer's own rank, so a read is the same number whether its layers
    were read together or one at a time.  Padded rank columns read zero.
    """
    x = h - cs.mean
    sx = sih - cs.s_mean                                   # Σ⁻¹ x  (L, D)
    xsx = x * sx
    ranks = cs.ranks
    R = int(cs.basis.shape[1])

    def stack_rows(rows: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack([
            row if int(row.shape[0]) == R
            else torch.nn.functional.pad(row, (0, R - int(row.shape[0])))
            for row in rows
        ])

    x_mnorm = torch.sqrt(
        torch.stack([xsx[i].sum() for i in range(len(ranks))]).clamp(min=0.0)
    ).clamp(min=_FRACTION_EPSILON)
    # A layer below the widest rank reads a strided slice of the padded
    # stack; ``.contiguous()`` (a no-op at the full rank) hands its reduction
    # the dense operand a one-layer tensor is, so it runs the same kernel.
    g = stack_rows([                                       # B Σ⁻¹ x
        cs.basis[i, :r].contiguous() @ sx[i] for i, r in enumerate(ranks)
    ])
    c = stack_rows([                                       # M_R⁻¹ g
        cs.m_r_inv[i, :r, :r].contiguous() @ g[i, :r] for i, r in enumerate(ranks)
    ])
    gc = g * c
    par_mnorm = torch.sqrt(                                # ‖P_M x‖_M
        torch.stack([gc[i, :r].sum() for i, r in enumerate(ranks)]).clamp(min=0.0)
    )
    frac = (par_mnorm / x_mnorm).clamp(min=0.0, max=1.0)
    cq = stack_rows([                                      # Lᵀc as a row
        (c[i, :r].reshape(1, -1) @ cs.chol[i, :r, :r].contiguous()).reshape(-1)
        for i, r in enumerate(ranks)
    ])
    off = cs.node_white_aug - cq.unsqueeze(-2)             # (L, Kc, R)
    dist = torch.stack([
        torch.linalg.vector_norm(off[i, :, :r].contiguous(), dim=-1)
        for i, r in enumerate(ranks)
    ])                                                     # (L, Kc)
    return frac, cq, c, dist
