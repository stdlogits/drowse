"""Cross-model transfer of a fitted manifold's per-layer subspaces.

The math of ``manifold transfer`` (drowse-core's ``fit::transfer``, in f64): map each layer's frame through
a per-layer affine alignment (source → target activation space), keep the
runtime frame orthonormal in the *target* Mahalanobis metric by a Cholesky
reparameterization (with its dual read rows recomputed there), re-bake the
Mahalanobis share in the target metric, and re-solve curved origins against
the target neutral mean.  The alignment fit is :mod:`drowse.geometry.procrustes`;
folder I/O and orchestration live in :mod:`drowse.fit.transfer`.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from drowse import _shadow

from drowse import _core
from drowse.geometry.coreconv import (
    manifold_to_core,
    np32,
    np32_map,
    subspace_from_core,
    t32,
    whitener_core,
)
from drowse.geometry.manifold import Manifold
from drowse.geometry.procrustes import LayerAlignment

if TYPE_CHECKING:
    from drowse.geometry.whitener import LayerWhitener


@_shadow.mirror("transfer", lambda: __import__("drowse._shadow.transfer", fromlist=["x"]).transfer_manifold_subspaces, _shadow.cmp_manifold)
def transfer_manifold_subspaces(
    src: Manifold,
    alignment: Mapping[int, LayerAlignment],
    *,
    whitener: "LayerWhitener | None",
    target_layer_means: Mapping[int, torch.Tensor],
    from_model: str,
    to_model: str,
) -> Manifold:
    """Map a fitted manifold's per-layer subspaces into a target model's space.

    The pure-tensor core of the cross-model Procrustes transfer (the folder
    read/write orchestration stays in :func:`drowse.store.manifold_lifecycle.
    transfer_manifold`).  Takes the already-loaded **source** ``Manifold``, a
    per-layer affine alignment map (the compact factorized
    :class:`drowse.geometry.procrustes.LayerAlignment` returned by
    :func:`drowse.geometry.procrustes.fit_alignment`), and the **target** model's
    whitener, and returns a new
    ``Manifold`` whose subspaces live in target space.

    Means and manifold points use the affine map (linear factor plus fitted
    translation); basis rows (write vectors) and direction profiles use only
    its linear factor.  The source read rows are source-metric covectors and
    do not transfer: the mapped write rows ``B_raw`` are reparameterized to a
    target-Mahalanobis-orthonormal frame ``B_tgt = L⁻¹ B_raw`` (``L Lᵀ =
    B_raw Σ_tgt⁻¹ B_rawᵀ``) with reads ``L⁻¹ B_raw Σ_tgt⁻¹``, and every
    affine/RBF reduced-coordinate coefficient is transformed by the exact
    companion matrix ``L``, preserving world points. A collapsed source span
    is rejected.  ``L`` is orthogonal only where the alignment carries the
    source metric exactly onto the target's; otherwise a curved fit's scalar
    tube thickness turns anisotropic, which the σ-field cannot encode, so σ is
    rescaled by ``(Π sᵢ)^(1/R)`` (``sᵢ`` the singular values of ``L``): the
    volume-preserving isotropic approximation.  Layers the alignment doesn't
    cover drop.

    **Target-metric share re-bake (mandatory).**  The source fit's per-layer
    Mahalanobis ``share`` is a per-model quantity (``Σ`` belongs to
    ``from_model``), so it can't carry across.  The target ``whitener`` is
    **required** and must cover every transferred layer (all-or-nothing,
    mirroring the fit gate); the share is recomputed in target space via
    :func:`subspace_share` (``sqrt(Σ_k coordsᵀ (B_tgt Σ_tgt⁻¹ B_tgtᵀ) coords)``
    — the same formula the fit pipeline bakes).  A missing or non-covering
    whitener raises :class:`~drowse.errors.WhitenerError`; there is no
    Euclidean rebake. For curved layers, the target neutral mean is projected
    into the transferred frame and inverted on the transferred surface,
    yielding the target-model origin directly.

    Folder-level format guards (empty alignment, source fit missing) are the
    caller's concern; this function raises only
    :class:`~drowse.errors.WhitenerError` (missing / partial target whitener) and
    ``ValueError`` for unrepresentable geometry or when ``alignment`` covers
    none of the source's fitted layers.
    """
    src.validate_runtime_geometry()
    out = _core.transfer_manifold_subspaces(
        manifold_to_core(src),
        {
            int(layer): (np32(m.left), np32(m.right), np32(m.offset))
            for layer, m in alignment.items()
        },
        whitener_core(whitener),
        np32_map(target_layer_means),
        from_model,
        to_model,
    )
    transferred = replace(
        src,
        layers={
            int(layer): subspace_from_core(parts) for layer, parts in out.layers.items()
        },
        mahalanobis_share={int(layer): float(v) for layer, v in out.shares.items()},
        origin={int(layer): t32(v) for layer, v in out.origins.items()},
    )
    transferred.validate_runtime_geometry()
    return transferred


__all__ = ["transfer_manifold_subspaces"]
