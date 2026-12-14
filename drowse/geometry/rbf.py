"""The ``r**3`` polyharmonic RBF — the per-layer surface of a curved manifold.

Per layer a curved manifold interpolates reduced activation coordinates with
one ``r**3`` polyharmonic RBF plus an affine polynomial term.  The kernel is
conditionally positive definite of order 2 in every dimension; with the
affine term it gives a smooth (C^2) interpolant, and at ``n == 1`` over an
open axis it is exactly the natural cubic spline.

:class:`RbfFitPlan` is the one factorization, drowse-core's
(``fit::kernel`` through ``drowse._core.RbfPlan``, computed in f64).  It
depends only on the node layout, so a multi-layer fit builds it once and every
layer (and the sigma field) is right-hand-side work:

* exact interpolation (``smoothing=None`` / ``0``) — the saddle LU;
* a fixed penalty ``λ`` (a float, on the mean-kernel-magnitude scale);
* ``"auto"`` — ``λ`` selected by generalized cross-validation through the
  Demmler-Reinsch eigensystem of the reduced kernel.

:func:`eval_rbf`, :func:`eval_rbf_jacobian` and :func:`eval_rbf_jet` are the
evaluation side; they are reachable from the generation hot path and are free
of host syncs.  Each takes one layer's ``(K, m)`` / ``(K, R)`` / ``(m+1, R)``
parameters against a query of any leading shape, or a stack of them (one
leading dim ``L``) against an ``(L, X, m)`` query, where every stack entry
evaluates its own interpolant; the monitor's curved read evaluates every layer
at once that way (:class:`~drowse.geometry.subspace.StackedRbf`).  Fitting is
drowse-core's, on the CPU; evaluation stays torch, on the model's device.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from drowse import _shadow

from drowse import _core
from drowse.errors import ManifoldSpecError
from drowse.geometry.coreconv import np32, t32


def check_smoothing(smoothing: object) -> None:
    """Raise ``ManifoldSpecError`` unless ``smoothing`` is ``None``,
    ``"auto"`` or a number (not a bool)."""
    if smoothing is None or smoothing == "auto":
        return
    if isinstance(smoothing, (int, float)) and not isinstance(smoothing, bool):
        return
    raise ManifoldSpecError(
        f"smoothing must be 'auto', a float, or 0/None; got {smoothing!r}"
    )


@dataclass(frozen=True)
class RbfFit:
    """One fitted RBF: weights plus the smoothing provenance.

    ``gcv`` is ``-1`` unless ``λ`` was GCV-selected.
    """

    weights: torch.Tensor   # (K, R)
    poly: torch.Tensor      # (m+1, R)
    lam: float
    edf: float
    gcv: float

    def info(self) -> dict[str, float]:
        """The ``{"lambda", "edf", "gcv"}`` sidecar record."""
        return {"lambda": self.lam, "edf": self.edf, "gcv": self.gcv}


class RbfFitPlan:
    """Layout-only RBF factorization shared by every layer of a curved fit.

    ``node_params`` is unit-box normalized (``(raw − coord_offset) /
    coord_scale``); the RBF kernel amplifies coordinate scale, so the
    normalization is mandatory.  ``gamma`` is the Demmler-Reinsch spectrum
    of the reduced kernel ``G = Q2ᵀ E Q2`` (``Q2`` an orthonormal basis of
    ``null(Qᵀ)``) and ``grid`` the 40-point log ``λ`` grid GCV searches,
    ``e_scale · 10^[-6, 3]`` with ``e_scale`` the mean off-diagonal kernel
    magnitude.  Building raises ``PoisednessError`` when no interpolant
    exists.
    """

    __slots__ = ("_coord_offset", "_coord_scale", "_node_params", "core")

    def __init__(self, core: "_core.RbfPlan") -> None:
        self.core = core
        self._node_params = t32(core.node_params)
        self._coord_offset = t32(core.coord_offset)
        self._coord_scale = t32(core.coord_scale)

    @classmethod
    def build(
        cls,
        node_params: torch.Tensor,
        *,
        smoothing: float | str | None = None,
    ) -> "RbfFitPlan":
        """Factorize the layout ``node_params`` ``(K, m)`` (raw embedded coords).

        ``smoothing`` is validated here so a bad value fails before any
        layer is fit; every smoothing fits through :meth:`fit`.
        """
        check_smoothing(smoothing)
        return cls(_core.RbfPlan(np32(node_params)))

    @property
    def node_params(self) -> torch.Tensor:
        return self._node_params

    @property
    def coord_offset(self) -> torch.Tensor:
        return self._coord_offset

    @property
    def coord_scale(self) -> torch.Tensor:
        return self._coord_scale

    @property
    def node_count(self) -> int:
        return int(self.core.node_count)

    @property
    def e_scale(self) -> float:
        return float(self.core.e_scale)

    @property
    def grid(self) -> torch.Tensor:
        return torch.from_numpy(self.core.grid)

    @property
    def gamma(self) -> torch.Tensor:
        return torch.from_numpy(self.core.gamma)

    def normalize(self, embedded: torch.Tensor) -> torch.Tensor:
        """Map raw embedded coords into this plan's unit box."""
        return (embedded - self.coord_offset.to(embedded)) / self.coord_scale.to(embedded)

    def edf(self, lam: float) -> float:
        """Effective degrees of freedom ``tr S_λ = K − Σⱼ λ/(γⱼ+λ)``."""
        return float(self.core.edf(float(lam)))

    def gcv(self, values: torch.Tensor, lam: float) -> float:
        """GCV score ``K · ‖(I − S_λ) Y‖²_F / [tr(I − S_λ)]²`` at a fixed ``λ``."""
        return float(self.core.gcv(np32(values), float(lam)))

    def select_lambda(self, values: torch.Tensor) -> tuple[float, float, float]:
        """Pick ``λ`` minimizing GCV over the log grid; ``(λ*, edf, gcv)``.

        ``V(λ) = K · ‖(I − S_λ) Y‖²_F / [tr(I − S_λ)]²``, the multi-output
        shared-smoother form, smallest ``λ`` on ties.  Without a penalized
        null space (``K = m + 1``) it is ``(grid[0], K, inf)``.
        """
        lam, edf, gcv = self.core.select_lambda(np32(values))
        return float(lam), float(edf), float(gcv)

    def fit(
        self, values: torch.Tensor, *, smoothing: float | str | None = None,
    ) -> RbfFit:
        """Fit the (penalized) interpolant of ``values`` ``(K, R)`` over the layout.

        The thin-plate / Duchon smoothing spline: minimize
        ``‖y − Ew − Qc‖² + λ wᵀEw`` subject to ``Qᵀw = 0``.  ``λ = 0``
        (``smoothing`` ``None``/``0``) interpolates the node values exactly;
        ``λ > 0`` shrinks toward the affine trend.  ``"auto"`` GCV-selects
        ``λ``; a float is a fixed ``λ`` on the mean-kernel-magnitude scale.
        """
        weights, poly, lam, edf, gcv = self.core.fit(np32(values), smoothing)
        return RbfFit(
            weights=t32(weights), poly=t32(poly),
            lam=float(lam), edf=float(edf), gcv=float(gcv),
        )


def eval_rbf(
    node_params: torch.Tensor,
    rbf_weights: torch.Tensor,
    poly_coeffs: torch.Tensor,
    query: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the interpolant at ``query`` ``(.., m)`` (embedded + normalized).

    ``node_params`` ``(K, m)``, ``rbf_weights`` ``(K, R)``, ``poly_coeffs``
    ``(m+1, R)``.  Returns ``(.., R)``.  Stacked parameters (one leading dim
    ``L``) take an ``(L, X, m)`` query.  Hot-path safe: no host sync.
    """
    diff = query.unsqueeze(-2) - _node_rows(node_params)  # (.., K, m)
    r = torch.linalg.vector_norm(diff, dim=-1)  # (.., K)
    phi = r.pow(3)
    rbf_part = torch.matmul(phi, rbf_weights)  # (.., R)
    aug = torch.cat(
        [torch.ones_like(query[..., :1]), query], dim=-1,
    )  # (.., m+1)
    poly_part = torch.matmul(aug, poly_coeffs)  # (.., R)
    return rbf_part + poly_part


def eval_rbf_jacobian(
    node_params: torch.Tensor,
    rbf_weights: torch.Tensor,
    poly_coeffs: torch.Tensor,
    query: torch.Tensor,
) -> torch.Tensor:
    """Analytic Jacobian ``d s / d query``: ``(.., m) -> (.., R, m)``.

    ``d/dx[r**3] = 3 r (x − p_j)``; the polynomial contributes its linear
    coefficients.  No autograd.
    """
    diff = query.unsqueeze(-2) - _node_rows(node_params)  # (.., K, m)
    r = torch.linalg.vector_norm(diff, dim=-1)  # (.., K)
    grad_phi = 3.0 * r.unsqueeze(-1) * diff  # (.., K, m)
    return _weighted_grad(rbf_weights, grad_phi) + _linear_part(poly_coeffs)


def eval_rbf_jet(
    node_params: torch.Tensor,
    rbf_weights: torch.Tensor,
    poly_coeffs: torch.Tensor,
    query: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused :func:`eval_rbf` + :func:`eval_rbf_jacobian` sharing ``diff``/``r``.

    Returns ``(value (.., R), jacobian (.., R, m))``, numerically identical to
    the two separate calls.  The foot solve needs both at every step, so the
    fusion halves the distance work on the curved hot path.
    """
    diff = query.unsqueeze(-2) - _node_rows(node_params)  # (.., K, m)
    r = torch.linalg.vector_norm(diff, dim=-1)  # (.., K)
    value = torch.matmul(r.pow(3), rbf_weights) + torch.matmul(
        torch.cat([torch.ones_like(query[..., :1]), query], dim=-1), poly_coeffs,
    )
    grad_phi = 3.0 * r.unsqueeze(-1) * diff
    jac = _weighted_grad(rbf_weights, grad_phi) + _linear_part(poly_coeffs)
    return value, jac


def _node_rows(node_params: torch.Tensor) -> torch.Tensor:
    """``node_params`` broadcastable against a ``(.., 1, m)`` query.

    One layer's ``(K, m)`` broadcasts as is; a stack ``(L, K, m)`` gains the
    query's ``X`` axis, ``(L, 1, K, m)``.
    """
    return node_params if node_params.ndim == 2 else node_params.unsqueeze(-3)


def _weighted_grad(rbf_weights: torch.Tensor, grad_phi: torch.Tensor) -> torch.Tensor:
    """``Σ_k w[k, r] · ∇φ_k[.., k, m]`` → ``(.., R, m)``.

    The stacked form contracts each stack entry exactly as the one-layer form
    does (the same ``(R, K) @ (K, X·m)`` product per entry), so a stacked read
    reproduces the per-layer values.
    """
    if rbf_weights.ndim == 2:
        return torch.einsum("kr,...km->...rm", rbf_weights, grad_phi)
    return torch.einsum("lkr,lxkm->lxrm", rbf_weights, grad_phi)


def _linear_part(poly_coeffs: torch.Tensor) -> torch.Tensor:
    """The polynomial's linear coefficients as a ``(.., R, m)`` Jacobian term."""
    lin = poly_coeffs[..., 1:, :].transpose(-1, -2)
    return lin if poly_coeffs.ndim == 2 else lin.unsqueeze(-3)


@_shadow.mirror("rbf.cardinal", lambda: __import__("drowse._shadow.rbf", fromlist=["x"]).rbf_cardinal_weights, _shadow.cmp_values)
def rbf_cardinal_weights(
    node_coords: torch.Tensor, query: torch.Tensor,
) -> torch.Tensor:
    """Cardinal ``r**3``-RBF weights ``w(z) ∈ ℝ^K`` of a layout at ``query``.

    For any per-node values ``Y`` ``(K, R)`` the exact interpolant of ``Y`` at
    ``query`` equals ``w @ Y``.  The weights depend only on the layout and the
    query, so one solve serves every layer; they are exact at the nodes
    (``w = e_i`` at node ``i``) and a partition of unity.  This is the
    flat-manifold coord-form analogue of a curved fit's surface: applied to a
    flat fit's per-layer node coords it reproduces label-form steering at the
    nodes and follows the learned layout between them.

    CPU fp32, once per steering compose.  Raises ``PoisednessError`` when the
    layout is not affinely poised (no interpolant exists).
    """
    weights = _core.rbf_cardinal_weights(np32(node_coords), np32(query).reshape(-1))
    return t32(weights)


__all__ = [
    "RbfFit",
    "RbfFitPlan",
    "check_smoothing",
    "eval_rbf",
    "eval_rbf_jacobian",
    "eval_rbf_jet",
    "rbf_cardinal_weights",
]
