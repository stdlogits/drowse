"""The fuzzy-manifold sigma field — a curved fit's tube thickness.

A node's corpus scatters off the mean surface; the off-surface (normal)
part of that within-node scatter is the tube thickness ``σ``.  The pipeline
computes each node's reduced within-node covariance from the retained
activation rows (:func:`drowse.fit.node_stats.compute_store_reduced_covariances`),
:func:`off_surface_vars` reduces it to one normal-space variance per node,
and :func:`fit_sigma_field` interpolates ``log σ`` with an RBF over the same
layout as the surface (both drowse-core's ``fit::tube``, in f64).  Soft ``onto`` steers into the tube and the monitor
reads it as the ``:membership`` channel.
"""
from __future__ import annotations

import torch

from drowse import _shadow

from drowse import _core
from drowse.geometry.coreconv import np32, subspace_to_core, t32
from drowse.geometry.domains import ManifoldDomain
from drowse.geometry.rbf import RbfFitPlan, check_smoothing
from drowse.geometry.subspace import LayerSubspace


@_shadow.mirror("tube.off_surface", lambda: __import__("drowse._shadow.tube", fromlist=["x"]).off_surface_vars, _shadow.cmp_values)
def off_surface_vars(
    covs: torch.Tensor, tangents: torch.Tensor, R: int, n: int,
) -> torch.Tensor:
    """Mean within-node variance in the off-surface (normal) directions.

    ``covs`` is ``(K, R, R)`` — each node's reduced within-node covariance —
    and ``tangents`` ``(K, R, n)`` its surface tangent.  Projects each
    covariance onto the normal complement of the *actual* tangent range (its
    numerical rank at ``torch.linalg.matrix_rank``'s fp32 tolerance) and
    returns ``tr(P cov)/(R − rank(t))`` per node: the scatter that lives off
    the surface (tangential scatter is the node sliding along it, not
    thickness).  Degenerates to the isotropic ``tr(cov)/R`` only when the
    tangent fills the reduced subspace.  Clamped non-negative.
    """
    if covs.ndim != 3 or covs.shape[-2:] != (R, R):
        raise ValueError(
            f"covariances must have shape (K, {R}, {R}), got {tuple(covs.shape)}"
        )
    if tangents.shape != (covs.shape[0], R, n):
        raise ValueError(
            f"tangents must have shape ({covs.shape[0]}, {R}, {n}), "
            f"got {tuple(tangents.shape)}"
        )
    out = _core.off_surface_vars(list(np32(covs)), list(np32(tangents)), R, n)
    return t32(out)


@_shadow.mirror("tube.sigma_field", lambda: __import__("drowse._shadow.tube", fromlist=["x"]).fit_sigma_field, _shadow.cmp_sigma, copy_args=True)
def fit_sigma_field(
    layer_subs: "dict[int, LayerSubspace]",
    domain: "ManifoldDomain",
    node_coords: torch.Tensor,
    node_covs: "list[dict[int, torch.Tensor]]",
    *,
    smoothing: float | str | None = "auto",
    floor_frac: float = 1e-3,
    rbf_plan: RbfFitPlan | None = None,
) -> dict[int, dict[str, float]]:
    """Attach a fuzzy-manifold ``log σ`` RBF to each curved layer (mutates them).

    Reduces the per-node within-node covariances (from
    :func:`drowse.fit.node_stats.compute_store_reduced_covariances`) to one
    off-surface ``σ`` per node per layer (:func:`off_surface_vars`), then fits a
    *separate* penalized ``r**3`` RBF over the **same normalized**
    ``node_params`` interpolating the per-node ``log σ`` and writes it onto
    ``sub.sigma_rbf_weights`` / ``sub.sigma_poly_coeffs``.  Returns
    ``{layer: {"sigma_mean", "sigma_min", "sigma_max", "lambda"}}`` for the
    sidecar.

    ``floor_frac`` floors each layer's per-node ``σ²`` at ``floor_frac × median``
    (the lower median) so a degenerate (single-sample / collapsed) node can't
    drive ``log σ → −∞``.  Smoothing defaults to GCV ``"auto"`` — the σ-field
    is noisier than the mean surface (a second-moment estimate from ~48
    samples), so a regularized interpolant is the right default; ``0`` makes
    it exact at the nodes.
    """
    if not layer_subs:
        return {}
    check_smoothing(smoothing)
    if rbf_plan is None:
        np_, _rw, _pc = next(iter(layer_subs.values())).rbf_params()
        rbf_plan = RbfFitPlan.build(np_, smoothing=smoothing)
    K = int(node_coords.shape[0])
    covs = {
        int(idx): [np32(node_covs[k][idx]) for k in range(K)]
        for idx in layer_subs
    }
    fitted, info = _core.fit_sigma_field(
        {int(idx): subspace_to_core(sub) for idx, sub in layer_subs.items()},
        domain.to_spec(), np32(node_coords), covs, rbf_plan.core,
        smoothing, float(floor_frac),
    )
    for idx, sub in layer_subs.items():
        parts = fitted[int(idx)]
        sub.sigma_rbf_weights = t32(parts["sigma_rbf_weights"]).to(sub.basis.device)
        sub.sigma_poly_coeffs = t32(parts["sigma_poly_coeffs"]).to(sub.basis.device)
    return {
        int(idx): {key: float(value) for key, value in record.items()}
        for idx, record in info.items()
    }


__all__ = ["fit_sigma_field", "off_surface_vars"]
