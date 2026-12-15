"""Conversions between the torch geometry dataclasses and drowse-core.

drowse-core (``drowse._core``) owns the fit and metric math and the
canonical CPU form of a fitted manifold (:class:`drowse._core.Manifold`).
Torch keeps the device form: :class:`~drowse.geometry.manifold.Manifold`
and :class:`~drowse.geometry.subspace.LayerSubspace`, which the runtime
packs onto the model's device.  These helpers cross between the two:
arrays go in as fp32 numpy (core computes in f64) and come back as fp32
CPU tensors.
"""

from __future__ import annotations

import weakref
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
import torch

from drowse import _core

if TYPE_CHECKING:
    from drowse.geometry.manifold import Manifold
    from drowse.geometry.subspace import LayerSubspace

SUBSPACE_FIELDS = (
    "mean", "basis", "read", "node_params", "rbf_weights", "poly_coeffs",
    "coord_offset", "coord_scale", "node_coords", "affine_map",
    "sigma_rbf_weights", "sigma_poly_coeffs",
)


def np32(t: torch.Tensor) -> np.ndarray:
    """A contiguous fp32 CPU numpy array of ``t`` (a view when it already is one)."""
    return np.ascontiguousarray(t.detach().to(device="cpu", dtype=torch.float32).numpy())


def t32(a: np.ndarray) -> torch.Tensor:
    """An fp32 CPU tensor of a core result (always a fresh buffer)."""
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


def np32_map(tensors: Mapping[int, torch.Tensor]) -> dict[int, np.ndarray]:
    return {int(layer): np32(t) for layer, t in tensors.items()}


def subspace_to_core(sub: "LayerSubspace") -> dict[str, np.ndarray | None]:
    """The dict of fp32 arrays drowse-core reads a subspace from."""
    out: dict[str, np.ndarray | None] = {}
    for name in SUBSPACE_FIELDS:
        value = getattr(sub, name)
        out[name] = None if value is None else np32(value)
    return out


def subspace_from_core(parts: Mapping[str, Any]) -> "LayerSubspace":
    """A CPU fp32 :class:`LayerSubspace` from drowse-core's arrays."""
    from drowse.geometry.subspace import LayerSubspace

    fields: dict[str, Any] = {
        name: None if parts[name] is None else t32(parts[name])
        for name in SUBSPACE_FIELDS
    }
    return LayerSubspace(**fields)


def manifold_to_core(manifold: "Manifold") -> "_core.Manifold":
    """The canonical CPU form of a dataclass manifold."""
    return _core.Manifold(
        manifold.name,
        manifold.domain.to_spec(),
        list(manifold.node_labels),
        np32(manifold.node_coords),
        {int(layer): subspace_to_core(sub) for layer, sub in manifold.layers.items()},
        manifold.feature_space,
        list(manifold.node_roles),
        list(manifold.node_kinds),
        {int(layer): float(share) for layer, share in manifold.mahalanobis_share.items()},
        {int(layer): np32(origin) for layer, origin in manifold.origin.items()},
    )


#: Core manifolds by dataclass identity (a weak reference guards id reuse).
#: Registries replace a manifold rather than mutating it, so one conversion
#: serves every composition that reads the same object.
_CORE_MANIFOLDS: "OrderedDict[int, tuple[weakref.ref[Any], _core.Manifold]]" = OrderedDict()
_CORE_MANIFOLDS_SIZE = 16


def core_manifold(manifold: "Manifold") -> "_core.Manifold":
    """:func:`manifold_to_core`, memoized on the dataclass's identity."""
    key = id(manifold)
    hit = _CORE_MANIFOLDS.get(key)
    if hit is not None and hit[0]() is manifold:
        _CORE_MANIFOLDS.move_to_end(key)
        return hit[1]
    core = manifold_to_core(manifold)
    _CORE_MANIFOLDS[key] = (weakref.ref(manifold), core)
    while len(_CORE_MANIFOLDS) > _CORE_MANIFOLDS_SIZE:
        _CORE_MANIFOLDS.popitem(last=False)
    return core


def manifold_from_core(
    core: "_core.Manifold", *, metadata: dict[str, object] | None = None,
) -> "Manifold":
    """The torch dataclass (CPU fp32) built from a core manifold."""
    from drowse.geometry.domains import domain_from_spec
    from drowse.geometry.manifold import Manifold

    return Manifold(
        name=core.name,
        domain=domain_from_spec(core.domain),
        node_labels=list(core.node_labels),
        node_coords=t32(core.node_coords),
        layers={
            int(layer): subspace_from_core(parts)
            for layer, parts in core.layers.items()
        },
        feature_space=core.feature_space,
        metadata=dict(metadata or {}),
        node_roles=list(core.node_roles),
        node_kinds=list(core.node_kinds),
        mahalanobis_share={int(k): float(v) for k, v in core.shares.items()},
        origin={int(k): t32(v) for k, v in core.origins.items()},
    )


def whitener_core(whitener: Any) -> "_core.Whitener | None":
    """drowse-core's whitener behind a :class:`LayerWhitener` (or ``None``)."""
    return None if whitener is None else whitener.core


__all__ = [
    "core_manifold",
    "manifold_from_core",
    "manifold_to_core",
    "np32",
    "np32_map",
    "subspace_from_core",
    "subspace_to_core",
    "t32",
    "whitener_core",
]
