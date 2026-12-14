"""Mahalanobis whitening: cosine similarity and LEACE-style projection.

Two extraction-time / analysis-time primitives keyed off the per-model
activation covariance:

* **Mahalanobis cosine** — cosine similarity in the whitened metric
  ``<u, v>_M = u^T Σ^{-1} v``.  Equivalent to plain cosine after applying
  the whitening transform ``W = Σ^{-1/2}``.  Predicts cross-domain probe
  generalization much better than plain cosine when activations have
  strongly anisotropic covariance — the metric automatically downweights
  alignment along high-variance directions where "alignment" is mostly
  shared base-rate variation rather than concept overlap.

* **LEACE projection** — the closed-form projector from Belrose et al.
  (NeurIPS 2023, arXiv 2306.03819) for a single concept direction::

        P_LEACE x = x - (x^T Σ^{-1} d / d^T Σ^{-1} d) · d

  Removes all linearly-decodable concept information along ``d`` from
  ``x`` with minimum collateral damage in the covariance norm.  Reduces
  to plain Gram-Schmidt projection when ``Σ = I``.

Storage discipline: **no new persistent cache.**  :class:`LayerWhitener`
is built from the immutable per-layer shards selected by the
``neutral_activations.json`` cache pointer under
``~/.drowse/models/<id>/`` (the per-layer centering mean is derived from
those neutrals as ``X.mean(0)`` — there is no separate ``layer_means`` cache).
The neutral corpus is a multiple of the 48 shared baseline prompts
(``capture._neutral_pairs``), so ``X ∈ ℝ^(N, D)`` per layer with ``N`` in
the low hundreds; ``Σ`` is rank-deficient (rank ≤ N-1), so we
ridge-regularize with
``λ_L = (||X_L||_F² / (N · D)) · ridge_scale`` (mean diagonal of the
sample covariance — a standard shrinkage target for the high-D, small-N
regime).  The full ``D × D`` inverse is never materialized; we apply
``Σ^{-1} v`` via the Woodbury identity::

        Σ_reg^{-1} v = (1/λ) [v - X^T K (X v)]
        K = (NλI_N + X X^T)^{-1}     # small N×N inverse, cached

Cost per ``Σ^{-1} v``: ``O(N D)`` (one ``X v`` matvec, one ``X^T (Kx)``
matvec).  Storage cost: ``X`` already on disk; ``K`` is ``N × N`` (tens of
KB per layer at these N), held in memory only.

The math is drowse-core's (``fit::whitener``, through ``drowse._core``): it
owns ``X`` (fp32), ``K`` (f64, by Cholesky) and the lazy whitening root,
and computes in f64.  This class is the torch face: tensors in, CPU
tensors of the input's dtype and shape out.

Every activation-space metric in drowse is this one — the Fisher subspace
fit and share bake, steering synthesis, ``~``/``|`` projection, monitor
reads, transfer, and ``manifold compare``.  Consumers require a whitener
covering every layer they touch (:meth:`LayerWhitener.covers_all`) and raise
:class:`~drowse.errors.WhitenerError` otherwise; there is no Euclidean path.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np
import torch

from drowse import _shadow

from drowse import _core
from drowse.errors import WhitenerError

# Default ridge multiplier.  ``ridge_scale=1.0`` sets λ to the mean
# diagonal of the un-regularized sample covariance — neither aggressive
# (would mask real anisotropy) nor sample-noisy (small λ over a rank-89
# Σ extrapolates badly along null-space directions).  Tunable via
# :meth:`LayerWhitener.from_neutral_activations`.
DEFAULT_RIDGE_SCALE = 1.0


def _f32(t: torch.Tensor) -> np.ndarray:
    """A contiguous fp32 CPU numpy view of ``t`` (copying only if needed)."""
    return np.ascontiguousarray(
        t.detach().to(device="cpu", dtype=torch.float32).numpy()
    )


def _rows(t: torch.Tensor, dim: int) -> np.ndarray:
    return _f32(t).reshape(-1, dim)


class LayerWhitener:
    """Per-layer Mahalanobis primitives over centered neutral activations.

    Holds drowse-core's whitener (:class:`drowse._core.Whitener`): the
    centered observations ``X_L ∈ ℝ^(N, D_L)`` and the small Woodbury
    inverses ``K_L = (NλI + X X^T)^{-1} ∈ ℝ^(N, N)`` per layer.  Every
    computation returns ``Σ_reg^{-1} v`` (or its relatives) without
    materializing ``D × D`` matrices.

    Layers without neutral activations are simply absent — callers that
    iterate via ``in`` / :attr:`layers` see only the covered set.
    """

    __slots__ = ("_core", "_dim", "_mean")

    def __init__(self, core: "_core.Whitener") -> None:
        self._core = core
        self._dim: dict[int, int] = {layer: core.dim(layer) for layer in core.layers()}
        self._mean = {
            layer: torch.from_numpy(core.mean(layer)) for layer in self._dim
        }

    # ---- construction --------------------------------------------------

    @classmethod
    @_shadow.mirror("whitener.fit", lambda: _shadow_old_whitener(), _shadow.cmp_whitener)
    def from_neutral_activations(
        cls,
        neutral_activations: Mapping[int, torch.Tensor],
        layer_means: Mapping[int, torch.Tensor],
        *,
        ridge_scale: float = DEFAULT_RIDGE_SCALE,
    ) -> "LayerWhitener":
        """Build a whitener from raw per-layer neutral activations.

        ``neutral_activations`` is ``{layer: [N, D] fp32 tensor}`` (the
        shape produced by :func:`drowse.fit.capture.compute_neutral_activations`).
        ``layer_means`` is ``{layer: [D]}`` — typically the cached means
        from the same activations (the session's neutral baseline).

        Layers present in ``neutral_activations`` but not in
        ``layer_means`` are skipped (centering would be undefined), as is a
        layer whose centered activations are non-finite (a corrupt or
        legacy-fp16-overflowed cache): it stays *uncovered*, so
        ``covers_all`` is False and consumers raise.  ``λ_L`` is the mean
        diagonal of the sample covariance ``‖X_c‖²_F / (N·D)`` times
        ``ridge_scale`` (``1.0`` for an all-zero layer, where Mahalanobis
        collapses to Euclidean).
        """
        if ridge_scale <= 0:
            raise WhitenerError(f"ridge_scale must be positive, got {ridge_scale!r}")
        acts: dict[int, np.ndarray] = {}
        means: dict[int, np.ndarray] = {}
        for layer, rows in neutral_activations.items():
            if layer not in layer_means:
                continue
            if rows.dim() != 2:
                mean = layer_means[layer].reshape(-1)
                raise WhitenerError(
                    f"layer {layer}: neutral activations shape {tuple(rows.shape)} "
                    f"does not match mean dim {mean.shape[0]}"
                )
            acts[int(layer)] = _f32(rows)
            means[int(layer)] = _f32(layer_means[layer].reshape(-1))
        if any(a.shape[1] != means[layer].shape[0] for layer, a in acts.items()):
            layer, a = next(
                (layer, a) for layer, a in acts.items()
                if a.shape[1] != means[layer].shape[0]
            )
            raise WhitenerError(
                f"layer {layer}: neutral activations shape {tuple(a.shape)} "
                f"does not match mean dim {means[layer].shape[0]}"
            )
        return cls(_core.Whitener.fit(acts, means, float(ridge_scale)))

    @classmethod
    def from_factors(
        cls,
        centered: Mapping[int, torch.Tensor],
        ridge: Mapping[int, float],
        layer_means: Mapping[int, torch.Tensor],
    ) -> "LayerWhitener":
        """A whitener from already-centered rows and ridges (fixtures);
        ``K`` is recomputed from them."""
        return cls(_core.Whitener.from_factors(
            {int(layer): _f32(x) for layer, x in centered.items()},
            {int(layer): float(lam) for layer, lam in ridge.items()},
            {int(layer): _f32(m.reshape(-1)) for layer, m in layer_means.items()},
        ))

    @property
    def core(self) -> "_core.Whitener":
        """The drowse-core whitener this wraps."""
        return self._core

    @property
    def layer_means(self) -> dict[int, torch.Tensor]:
        """Defensive copy of the neutral means defining this metric."""
        return {layer: mean.clone() for layer, mean in self._mean.items()}

    # ---- introspection -------------------------------------------------

    @property
    def layers(self) -> set[int]:
        """Layer indices the whitener covers."""
        return set(self._dim)

    def covers_all(self, layers: "Iterable[int]") -> bool:
        """True iff every layer in ``layers`` is covered.

        Backs the *all-or-nothing* metric gate shared by vector extraction
        and manifold fitting: the per-layer Mahalanobis and Euclidean
        scores live on different scales (``‖·‖_M`` carries a ``1/√λ_L``
        factor that ``‖·‖_2`` doesn't), so mixing metrics across the layers
        of one cross-layer-normalized share weight would compare
        incommensurable magnitudes.  Callers RAISE when this returns
        ``False`` (there is no Euclidean path); the gate is
        coverage-or-error.  Empty ``layers`` → ``True`` (vacuous).
        """
        return all(layer in self._dim for layer in layers)

    def ridge(self, layer: int) -> float:
        """Per-layer regularization parameter ``λ_L``."""
        self._require(layer)
        return self._core.ridge(layer)

    def _require(self, layer: int, *widths: int) -> int:
        """Return ``layer``'s hidden dim; raise ``WhitenerError`` if uncovered.

        ``widths`` are input last-dims to check against it.
        """
        dim = self._dim.get(layer)
        if dim is None:
            raise WhitenerError(f"whitener does not cover layer {layer}")
        if any(width != dim for width in widths):
            raise WhitenerError(
                f"layer {layer}: input dims {list(widths)} do not match "
                f"whitener dim {dim}"
            )
        return dim

    def __contains__(self, layer: object) -> bool:
        return layer in self._dim

    def __repr__(self) -> str:
        if not self._dim:
            return "LayerWhitener(empty)"
        first = next(iter(self._dim))
        return (
            f"LayerWhitener(layers={len(self._dim)}, "
            f"N={self._core.centered(first).shape[0]}, dtype=float32)"
        )

    # ---- core math -----------------------------------------------------

    def _rowwise(self, op: str, layer: int, v: torch.Tensor) -> torch.Tensor:
        dim = self._require(layer, int(v.shape[-1]))
        out = getattr(self._core, op)(layer, _rows(v, dim))
        return torch.from_numpy(out).reshape(v.shape).to(dtype=v.dtype)

    def apply_inv(self, layer: int, v: torch.Tensor) -> torch.Tensor:
        """Return ``Σ_L^{-1} v`` via Woodbury (no ``D × D`` inverse).

        Math::

            Σ_reg^{-1} v = (1/λ) [v - X^T K (X v)]
            K = (NλI + X X^T)^{-1}

        The last dimension is the hidden dimension; leading dimensions are
        batched through the same factors.  The output is a CPU tensor with
        ``v``'s dtype and shape.
        """
        return self._rowwise("apply_inv", layer, v)

    def apply(self, layer: int, v: torch.Tensor) -> torch.Tensor:
        """Return ``Σ_L v`` (the regularized covariance), the inverse of :meth:`apply_inv`.

        ``Σ_reg = λI + XᵀX/N``, applied as ``λv + Xᵀ(Xv)/N``: ``O(ND)``, no
        ``D × D`` matrix.  This is the index-raising map from a read
        (covector) to the write (vector) that moves it furthest per unit of
        Mahalanobis displacement — the lens atoms' steering direction.
        Output keeps ``v``'s dtype and shape (on CPU).
        """
        return self._rowwise("apply", layer, v)

    def woodbury_factors(
        self, layer: int, *, device: torch.device, dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Return ``(X, K, λ)`` for a layer, cast to ``device`` / ``dtype``.

        The three quantities that drive the Woodbury apply
        ``Σ_reg⁻¹ v = (1/λ)(v − Xᵀ K (X v))`` — the centered neutral
        observations ``X ∈ ℝ^(N, D)``, the small inverse
        ``K = (NλI + X Xᵀ)⁻¹ ∈ ℝ^(N, N)``, and the ridge ``λ``.  Exposed so
        a hot-path consumer (the trait monitor's Mahalanobis read) can
        precompute device-resident factors **once** at cache-build and run
        the per-token ``Σ⁻¹ h_c`` apply inline on-device.  ``apply_inv``
        stays the canonical analysis-time entry point; this is its hot-path
        companion.
        """
        self._require(layer)
        X = torch.from_numpy(self._core.centered(layer)).to(device=device, dtype=dtype)
        K = torch.from_numpy(self._core.small_inv(layer)).to(device=device, dtype=dtype)
        return X, K, float(self._core.ridge(layer))

    def subspace_gram(self, layer: int, basis: torch.Tensor) -> torch.Tensor:
        """Return the reduced-space inverse-covariance Gram ``B Σ_L^{-1} Bᵀ``.

        ``basis`` is ``(R, D)`` with rows spanning a subspace of the
        layer's activation space — typically a manifold's per-layer PCA
        frame.  The returned ``(R, R)`` matrix is the inverse covariance
        *restricted* to that subspace's reduced coordinates: for a reduced
        vector ``c ∈ ℝ^R`` whose model-space realization is ``Bᵀ c``,

            cᵀ (B Σ^{-1} Bᵀ) c = ‖Bᵀ c‖²_M = (Bᵀ c)ᵀ Σ^{-1} (Bᵀ c).

        Manifold steering uses this to whiten its per-layer share weight.
        Symmetrized; a CPU fp32 tensor.
        """
        dim = self._require(layer)
        if basis.dim() != 2 or basis.shape[1] != dim:
            raise WhitenerError(
                f"layer {layer}: basis shape {tuple(basis.shape)} does not match "
                f"whitener dim {dim}"
            )
        gram = self._core.subspace_gram(layer, _f32(basis))
        return torch.from_numpy(gram).to(torch.float32)

    def whiten(self, layer: int, rows: torch.Tensor) -> torch.Tensor:
        """Whitened coordinates ``W v`` of each row ``v``, ``W = Σ_L^{-1/2}``.

        Whitened rows' dot products are Mahalanobis:
        ``whiten(u) · whiten(v) = uᵀ Σ⁻¹ v``.  ``W`` is symmetric and low
        rank on the identity — from the thin SVD of ``X``,
        ``Σ_reg^{-1/2} = (1/√λ)(I − V diag(g) Vᵀ)`` with
        ``g = 1 − √(Nλ/(Nλ+s²))`` — never ``D × D``.  The output keeps
        ``rows``' dtype and shape (on CPU).
        """
        return self._rowwise("whiten", layer, rows)

    def whiten_dual(self, layer: int, rows: torch.Tensor) -> torch.Tensor:
        """Whitened coordinates ``Σ_L^{1/2} u`` of each *covector* row ``u``.

        The dual of :meth:`whiten`: a read ``u`` pairs with a vector ``v`` as
        ``u · v = (Σ^{1/2}u) · (Σ^{-1/2}v)``, so in whitened coordinates a
        covector carries ``Σ^{1/2}``, and dot products of dual-whitened rows
        are the dual metric ``uᵀ Σ u``.  Output keeps ``rows``' dtype and
        shape.
        """
        return self._rowwise("whiten_dual", layer, rows)

    def mahalanobis_norms(self, layer: int, rows: torch.Tensor) -> torch.Tensor:
        """Row norms ``sqrt(vᵢᵀ Σ_L⁻¹ vᵢ)`` of ``rows`` ``(B, D)`` in one apply.

        Returns a CPU fp32 ``(B,)`` tensor.  Finite-precision drift below zero
        on near-zero rows clamps to ``0``.
        """
        if rows.ndim != 2:
            raise WhitenerError(
                f"mahalanobis_norms expects (B, D) rows, got {tuple(rows.shape)}"
            )
        dim = self._require(layer, int(rows.shape[-1]))
        norms = self._core.mahalanobis_norms(layer, _rows(rows, dim))
        return torch.from_numpy(norms).to(torch.float32)

    def mahalanobis_norm(self, layer: int, v: torch.Tensor) -> float:
        """Return ``sqrt(v^T Σ_L^{-1} v)``."""
        return float(self.mahalanobis_norms(layer, v.reshape(1, -1))[0])

    def mahalanobis_cosine(
        self, layer: int, u: torch.Tensor, v: torch.Tensor,
    ) -> float:
        """Whitened cosine ``<u, v>_M / (||u||_M · ||v||_M)``.

        Returns ``0.0`` when either argument has near-zero Mahalanobis
        norm — same convention as plain cosine on near-zero vectors.
        """
        u32 = _f32(u).reshape(-1)
        v32 = _f32(v).reshape(-1)
        self._require(layer, int(u32.shape[0]), int(v32.shape[0]))
        return float(self._core.mahalanobis_cosine(layer, u32, v32))

    def leace_project(
        self,
        layer: int,
        base: torch.Tensor,
        onto: torch.Tensor,
        operator: str,
    ) -> torch.Tensor:
        """LEACE-style projection of ``base`` against ``onto``.

        For each shared layer::

            coef = <base, onto>_M / <onto, onto>_M
            proj = coef * onto

        - ``operator == "~"``  →  ``proj``  (Mahalanobis-aligned component).
        - ``operator == "|"``  →  ``base - proj``  (LEACE erasure of ``onto``).

        Reduces to plain Gram-Schmidt projection when ``Σ = I``.  Removes
        *linearly-decodable* information along ``onto`` rather than raw
        Euclidean overlap; for a single direction that's exactly the LEACE
        projector from Belrose et al. (2023).  An ``onto`` of near-zero
        Mahalanobis norm projects nothing: ``|`` passes ``base`` through,
        ``~`` gives zero.  Output dtype matches ``base`` (flattened, CPU).
        """
        if operator not in ("~", "|"):
            raise ValueError(f"unknown projection operator: {operator!r}")
        base32 = _f32(base).reshape(-1)
        onto32 = _f32(onto).reshape(-1)
        self._require(layer, int(base32.shape[0]), int(onto32.shape[0]))
        out = self._core.leace_project(layer, base32, onto32, operator)
        return torch.from_numpy(out).to(dtype=base.dtype)


__all__ = [
    "DEFAULT_RIDGE_SCALE",
    "LayerWhitener",
]


def _shadow_old_whitener() -> Any:
    from drowse._shadow.whitener import LayerWhitener as Old

    return lambda _cls, *args, **kwargs: Old.from_neutral_activations(*args, **kwargs)
