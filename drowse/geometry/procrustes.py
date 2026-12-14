"""Cross-model activation alignment: per-layer Procrustes / least squares.

Pure math with no persistence, computed in f64 by drowse-core
(``fit::procrustes``).  :func:`fit_alignment` fits a compact
affine map ``A_L(x) = M_L x + b_L`` per shared layer from two models' matched
neutral activations (orthogonal Procrustes at matched hidden dim, minimum-norm
least squares otherwise); :func:`alignment_quality` scores it as per-layer R².
The map is applied by ``geometry.transfer.transfer_manifold_subspaces``,
persisted by :mod:`drowse.store.alignment`, and orchestrated end to end by
:mod:`drowse.fit.transfer`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import torch

from drowse import _shadow

from drowse import _core
from drowse.errors import DrowseError
from drowse.geometry.coreconv import np32, np32_map, t32


@dataclass(frozen=True)
class LayerAlignment:
    """Compact affine source->target activation map for one layer.

    ``linear(x) = left @ (right @ x)`` stores a rank-``r`` map in
    ``O(r * (D_src + D_tgt))`` rather than materializing ``D_tgt * D_src``.
    ``offset`` is applied only to activation *points*.  Directions intentionally
    use the linear component alone.
    """

    left: torch.Tensor       # (D_tgt, r)
    right: torch.Tensor      # (r, D_src)
    offset: torch.Tensor     # (D_tgt,)

    def __post_init__(self) -> None:
        if self.left.ndim != 2 or self.right.ndim != 2 or self.offset.ndim != 1:
            raise ValueError("alignment factors must be 2-D, 2-D, and 1-D")
        if self.left.shape[1] != self.right.shape[0]:
            raise ValueError("alignment factor ranks do not match")
        if self.left.shape[0] != self.offset.shape[0]:
            raise ValueError("alignment offset does not match target dimension")
        if self.left.shape[1] == 0:
            raise ValueError("alignment rank must be positive")
        device = self.left.device
        object.__setattr__(
            self, "left", self.left.to(device=device, dtype=torch.float32).contiguous(),
        )
        object.__setattr__(
            self, "right", self.right.to(device=device, dtype=torch.float32).contiguous(),
        )
        object.__setattr__(
            self, "offset", self.offset.to(device=device, dtype=torch.float32).contiguous(),
        )

    @property
    def source_dim(self) -> int:
        return int(self.right.shape[1])

    @property
    def target_dim(self) -> int:
        return int(self.left.shape[0])

    @property
    def rank(self) -> int:
        return int(self.left.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.target_dim, self.source_dim)

    @property
    def device(self) -> torch.device:
        return self.left.device

    def apply_vector(self, value: torch.Tensor) -> torch.Tensor:
        value = value.to(device=self.device, dtype=torch.float32)
        return self.left @ (self.right @ value)

    def apply_vectors(self, value: torch.Tensor) -> torch.Tensor:
        """Apply the linear component to row-major ``(..., D_src)`` vectors."""
        value = value.to(device=self.device, dtype=torch.float32)
        return (value @ self.right.transpose(0, 1)) @ self.left.transpose(0, 1)

    def apply_points(self, value: torch.Tensor) -> torch.Tensor:
        value = value.to(device=self.device, dtype=torch.float32)
        return self.apply_vectors(value) + self.offset

    def to_dense(self) -> torch.Tensor:
        return self.left @ self.right


AlignmentMap = Mapping[int, LayerAlignment]


class AlignmentError(ValueError, DrowseError):
    """Raised when an alignment can't be fit (insufficient shared layers)."""

    def user_message(self) -> tuple[int, str]:
        return (422, str(self) or self.__class__.__name__)


@_shadow.mirror("procrustes.fit", lambda: __import__("drowse._shadow.procrustes", fromlist=["x"]).fit_alignment, _shadow.cmp_alignment)
def fit_alignment(
    src_acts: dict[int, torch.Tensor],
    tgt_acts: dict[int, torch.Tensor],
    *,
    min_shared_layers: int = 10,
    requested_layers: Iterable[int] | None = None,
    available_shared_layers: Iterable[int] | None = None,
) -> dict[int, LayerAlignment]:
    """Per-layer compact affine mapping ``A_L : ℝ^D_src → ℝ^D_tgt``.

    For each layer the two models share, fits ``A_L(x) = M_L x + b_L`` such
    that matched neutral activation *points* map source→target.  Directions
    use ``M_L`` alone, so translations never contaminate profile transfer.

    * **Same hidden dim:** evidence-supported orthogonal Procrustes, factored
      through economy QR row-space bases and a small ``<=N`` SVD.  No arbitrary
      unobserved ``D-N`` complement is invented.
    * **Different hidden dim:** minimum-norm least squares from the thin SVD of
      ``X_src``.  The result stays as rank-sized factors instead of a dense
      ``D_tgt × D_src`` matrix.

    The translation is ``b_L = mean_tgt - M_L mean_src``.  Returns compact
    :class:`LayerAlignment` objects over the shared-layer set; tensors are fp32
    on CPU.  Raises :class:`AlignmentError` when fewer than
    ``min_shared_layers`` layers are common to both models — partial
    alignment under that threshold tends to produce noisy transfers.
    """
    fitted = _core.fit_alignment(
        np32_map(src_acts),
        np32_map(tgt_acts),
        min_shared_layers=int(min_shared_layers),
        requested_layers=(
            None if requested_layers is None else [int(layer) for layer in requested_layers]
        ),
        available_shared_layers=(
            None if available_shared_layers is None
            else [int(layer) for layer in available_shared_layers]
        ),
    )
    return {
        int(layer): LayerAlignment(t32(left), t32(right), t32(offset))
        for layer, (left, right, offset) in fitted.items()
    }


@_shadow.mirror("procrustes.quality", lambda: __import__("drowse._shadow.procrustes", fromlist=["x"]).alignment_quality, _shadow.cmp_quality)
def alignment_quality(
    M: AlignmentMap,
    src_acts: dict[int, torch.Tensor],
    tgt_acts: dict[int, torch.Tensor],
) -> dict[int, float]:
    """Per-layer R² between the transferred src activations and tgt.

    For each layer ``L`` shared by ``M``, computes
    ``1 - ||X_tgt - X_src @ M_L^T||^2 / ||X_tgt||^2`` on centered data.
    Values near 1.0 mean the linear map captures the cross-model
    geometry; values near 0.0 mean transferred probes will be noisy.

    The median over shared layers becomes a transferred manifold sidecar's
    ``transfer_quality_estimate``; the full per-layer dict rides the
    alignment cache and the CLI JSON output.
    """
    return {
        int(layer): float(value)
        for layer, value in _core.alignment_quality(
            {
                int(layer): (np32(m.left), np32(m.right), np32(m.offset))
                for layer, m in M.items()
            },
            np32_map({layer: src_acts[layer] for layer in M}),
            np32_map({layer: tgt_acts[layer] for layer in M}),
        ).items()
    }
