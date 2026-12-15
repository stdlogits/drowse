"""The device side of a geometry probe's attach for :class:`~drowse.readout.monitor.Monitor`.

drowse-core owns the attach algebra (:class:`drowse._core.GeometryProbe`):
the whitened factors, the share weights, the soft-assignment bandwidths and
their log-volume bias, the ``@label`` scale and the inspector payload, all
computed once on the host in f64.  This module wraps them for the flat read
engine: :class:`AttachedManifoldProbe` / :class:`_LayerWhiten` hold the
core's arrays as tensors, packed onto the probe's device; :class:`_FactorStack`
is the Monitor's single device copy of the whitener's Woodbury factors.  A
curved probe reads through the core itself (``probe.core.read``) on the host.
This module must not import :mod:`drowse.readout.monitor`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from drowse import _core
from drowse.errors import WhitenerError
from drowse.geometry.coreconv import core_manifold, t32, whitener_core
from drowse.geometry.packing import pack_to_device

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

    The Monitor's single owner of device-resident ``(X, K, λ)``: the batched
    flat engine reads its factors from here, so a layer's factors exist once
    per device no matter how many probes read it (attach and detach never re-upload or duplicate them).  Immutable:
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
    with ``core``, drowse-core's :class:`~drowse._core.GeometryProbe`, which
    a curved probe reads through on the host.  A flat probe also carries the
    core's factors as tensors packed onto the probe's device for the batched
    flat engine: ``whitened`` per layer and ``node_values_reduced``, the
    per-layer ``(K, R)`` node activations in subspace coords (both empty for
    a curved probe).  ``share_weights`` is the per-layer Mahalanobis share,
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

    @property
    def node_coords_host(self) -> list[list[float]]:
        """The authoring node coords from the core's host copy: the probe
        listing reads them beside a model op without touching the device."""
        return self.core.node_coords


@dataclass
class _LayerWhiten:
    """One probed layer of a flat probe: its Mahalanobis factors, from
    drowse-core's attach.

    ``m_r_inv`` and ``chol`` are the ``(R, R)`` inverse and lower-Cholesky
    factor of the subspace-restricted inverse covariance ``M_R = B Σ⁻¹ Bᵀ``;
    ``node_white`` the ``(K, R)`` nodes in the whitened frame (``v_reduced @
    chol``), so a plain distance against the whitened query is the
    Mahalanobis distance restricted to the subspace.  ``neutral_white`` is the
    neutral anchor in the same frame (zero: a flat fit's frame origin is
    neutral), and ``node_white_aug`` the candidates a read measures:
    ``node_white`` with the anchor appended when the probe injects it.
    ``s_mean`` is ``Σ⁻¹ mean``, so a read centers the shared ``Σ⁻¹h`` with
    one subtract, and ``dom = c @ coord_Sᵀ + coord_b`` is the layer's affine
    reduced→domain map.  The Woodbury factors themselves live once on the
    Monitor's :class:`_FactorStack`.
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

    drowse-core computes the factors on the host; a flat probe's are
    assembled on the CPU and the finished probe uploads packed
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
        share_weights[layer] = float(f["share"])
        if not core.is_affine:
            continue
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
    return probe
