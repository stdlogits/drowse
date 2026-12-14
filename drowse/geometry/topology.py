"""Coordinate discovery and topology selection for discover-mode manifolds.

A discover-mode manifold folder supplies labeled node corpora and nothing
else: the coordinate system is *derived* per-model at fit time from the
node centroids.  This module owns that derivation and the geometry choice
that precedes it.

Two layers:

* **Coordinate derivation** — :func:`derive_pca_coords` (eigendecompose
  the consensus Gram, keep the smallest variance-crossing prefix) and
  :func:`derive_spectral_coords` (Laplacian eigenmaps over a symmetric
  k-NN graph, dimension picked at the eigenvalue-ratio cliff), dispatched
  by :func:`discover_coords`.  Both embed the same layer-agnostic
  consensus geometry; :func:`neutral_layout_coord` places the per-model
  neutral mean into a flat layout by landmark MDS so ``% 0,…,0`` reads as
  neutral.
* **Topology selection** (``fit_mode="auto"``) — :func:`select_topology`
  makes two deliberately decoupled decisions: flat-vs-curved by GCV in a
  shared whitened-reduced metric, and periodic axes by Vietoris-Rips H1
  persistent homology (:func:`_rips_h1_persistence` /
  :func:`_count_persistent_loops`) coordinated off the spectral
  eigenpairs, with :func:`_faint_cycle_coords` as the guarded
  single-cycle fallback for rings too thin for PH's hole-size threshold.

The math is drowse-core's (``fit::topology`` over the carried
``fit::kernel``, in f64); this module is the torch-facing surface and owns
the diagnostics dataclasses the sidecar serializes.  Everything here is pure
math on the ``(K, K)`` node scatter — no model, no IO.  The fit pipeline is
the one production consumer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from drowse import _shadow

from drowse import _core
from drowse.errors import ManifoldSpecError
from drowse.geometry.coreconv import np32, t32
from drowse.geometry.domains import ManifoldDomain, domain_from_spec
from drowse.geometry.rbf import RbfFitPlan, check_smoothing

if TYPE_CHECKING:
    from drowse.geometry.whitener import LayerWhitener


# ======================================================= coord discovery ===
#
# Derive node coordinates from per-node activation centroids when the user
# hasn't authored a coordinate system.  PCA is the safe linear default
# (reproduces the flat-subspace layout a user would author themselves once
# they knew the answer).  Spectral (Laplacian eigenmaps) recovers
# curved-manifold topology that PCA flattens.  Both feed the same downstream
# machinery: ``CustomDomain(k)`` with identity embedding, then per-layer
# ``subspace.fit_curved_subspace`` exactly as for authored manifolds.


@dataclass(frozen=True)
class PcaDiagnostics:
    """Diagnostics for a PCA coordinate derivation.

    Surfaced on the per-model sidecar so a user inspecting a fitted
    manifold can tell whether the chosen ``k`` was well-supported by
    the data (a sharp variance plateau) or compromised (variance still
    rising at the cap).
    """

    per_component_variance: torch.Tensor  # (max_dim,) normalized to sum to 1
    cumulative_variance: torch.Tensor     # (max_dim,)
    picked_k: int
    threshold: float


@dataclass(frozen=True)
class SpectralDiagnostics:
    """Diagnostics for a spectral (Laplacian-eigenmaps) coordinate derivation.

    The spectral gap is the one knob that says "the data has a clean
    k-dimensional structure" (large gap at ``picked_k``) versus "no
    clean cut, pick a dim by hand" (gaps flat across the candidate
    range).  Bandwidth + ``k_nn`` are recorded for reproducibility:
    both default to data-driven values (median k-NN distance,
    ``max(5, ceil(log K))``) when the user doesn't override.
    """

    eigenvalues: torch.Tensor  # (kept_count,) non-trivial spectrum, ascending
    picked_k: int
    # ``picked_k`` is chosen by the eigenvalue-*ratio* heuristic
    # (``argmax(λ_{k+1} / λ_k)`` over ``[1, max_dim]``), not the spec's
    # original absolute-gap form -- the absolute gap scales like k² on
    # S¹ (continuous-limit eigenvalues are quadratic in k) and pushes
    # the picker toward larger k.  ``gap_index`` is kept as an alias of
    # ``picked_k`` for diagnostic-render call sites that pre-date the
    # rename; ``gap_magnitude`` is still the *absolute* gap at
    # ``picked_k`` for the inspector's bar-chart annotation.
    gap_index: int             # == picked_k
    gap_magnitude: float       # eigenvalues[picked_k] - eigenvalues[picked_k - 1]
    bandwidth: float           # heat-kernel sigma actually used
    k_nn: int                  # number of nearest neighbors actually used
    component_count: int       # always 1 on success (disconnected graphs raise)
    # Authored-dimensionality floor.  ``heuristic_k`` is what the
    # eigenvalue-ratio cliff picked on its own; when ``min_dim`` is set and
    # exceeds it, ``picked_k`` is floored to ``min(min_dim, cap)`` and
    # ``pinned`` is True.  The cliff *undershoots* for a manifold whose
    # strongest mode dominates the spectrum (a small Fiedler value forces an
    # early ratio cliff), so the floor lets a known geometry (PAD's P×A×D)
    # survive a re-derivation that would otherwise collapse it.
    heuristic_k: int = 0       # ratio-cliff pick before the floor
    min_dim: int | None = None # author-declared floor (None = pure heuristic)
    pinned: bool = False       # True iff the floor raised picked_k


def _diagnostics(raw: dict[str, Any]) -> "PcaDiagnostics | SpectralDiagnostics":
    """The dataclass for drowse-core's diagnostics dict."""
    if raw["kind"] == "pca":
        return PcaDiagnostics(
            per_component_variance=t32(raw["per_component_variance"]),
            cumulative_variance=t32(raw["cumulative_variance"]),
            picked_k=int(raw["picked_k"]),
            threshold=float(raw["threshold"]),
        )
    picked = int(raw["picked_k"])
    return SpectralDiagnostics(
        eigenvalues=t32(raw["eigenvalues"]),
        picked_k=picked,
        gap_index=picked,
        gap_magnitude=float(raw["gap_magnitude"]),
        bandwidth=float(raw["bandwidth"]),
        k_nn=int(raw["k_nn"]),
        component_count=1,
        heuristic_k=int(raw["heuristic_k"]),
        min_dim=None if raw["min_dim"] is None else int(raw["min_dim"]),
        pinned=bool(raw["pinned"]),
    )


def _square(gram: torch.Tensor, what: str) -> torch.Tensor:
    if gram.dim() != 2 or gram.shape[0] != gram.shape[1]:
        raise ValueError(
            f"{what} needs a square (K, K) Gram, got shape {tuple(gram.shape)}"
        )
    return gram


@_shadow.mirror("topology.pca", lambda: __import__("drowse._shadow.topology", fromlist=["x"]).derive_pca_coords, _shadow.cmp_coords)
def derive_pca_coords(
    gram: torch.Tensor,
    *,
    max_dim: int = 8,
    var_threshold: float = 0.70,
) -> tuple[torch.Tensor, PcaDiagnostics]:
    """Derive node coordinates from the eigendecomposition of a centroid Gram.

    ``gram`` is the ``(K, K)`` symmetric-PSD Gram of the K node centroids.
    For a single layer it is ``X̃ X̃ᵀ`` (``X̃`` = node-mean-centered
    centroids), whose eigendecomposition is exactly the PCA of those
    centroids — eigenvalues are the component variances, eigenvectors
    scaled by ``√λ`` are the PCA scores ``U S``.  For the layer-agnostic
    fit it is the **signal-weighted consensus** Gram
    ``mean_L X̃_L Σ_L⁻¹ X̃_Lᵀ`` (whitened, averaged over every fit layer):
    the ``(K, K)`` Gram is the layer-invariant object, so averaging it is
    what lets the coordinate layout draw on all layers at once instead of
    one arbitrary reference layer.  A layer where the nodes aren't
    separated contributes a near-zero whitened Gram, so it drops out of
    the average on its own — no need to pick a layer band.

    Returns ``(coords, diagnostics)`` where ``coords`` is ``(K, k)`` and
    ``k`` is the smallest prefix whose cumulative variance crosses
    ``var_threshold``, capped at ``max_dim`` and floored at 1.

    Computed in f64 by drowse-core; coordinates return fp32.
    """
    _square(gram, "PCA coord derivation")
    coords, raw = _core.discover_coords(
        np32(gram), "pca", max_dim=int(max_dim), var_threshold=float(var_threshold),
    )
    diagnostics = _diagnostics(raw)
    assert isinstance(diagnostics, PcaDiagnostics)
    return t32(coords), diagnostics


@_shadow.mirror("topology.neutral_layout", lambda: __import__("drowse._shadow.topology", fromlist=["x"]).neutral_layout_coord, _shadow.cmp_values)
def neutral_layout_coord(
    node_coords: torch.Tensor,
    neutral_cross_gram: torch.Tensor,
) -> torch.Tensor:
    """Project the neutral baseline into a consensus-PCA node layout.

    :func:`derive_pca_coords` returns ``node_coords`` ``(K, k)`` centered on the
    **node mean** (PCA removes it), so the layout origin is the node centroid,
    not the neutral baseline.  This is the classical-MDS / kernel-PCA
    out-of-sample extension that locates neutral in the *same* layout:

    - ``node_coords`` are the ``U S`` scores, so ``node_coords @ node_coordsᵀ``
      reproduces the rank-``k`` consensus Gram ``Ḡ`` the layout was built from.
    - ``neutral_cross_gram`` ``(K,)`` is neutral's matching cross-Gram column —
      its node-mean-centered, whitened inner product with each node centroid in
      the *same* layer-averaged metric ``Ḡ`` uses
      (``gᵢ = mean_L (ν_L − μ_L)ᵀ Σ_L⁻¹ (c_{L,i} − μ_L)``).

    The landmark coordinate is then ``cₙ = node_coords⁺ g`` (``⁺`` the
    pseudo-inverse: ``cₙ[r] = (1/√λ_r) Σᵢ Uᵢᵣ gᵢ``).  Subtracting it from
    ``node_coords`` re-anchors the layout so neutral sits at the origin — a pure
    translation that leaves the inter-node geometry (and, via the
    translation-invariant cardinal weights, every steering target) unchanged.
    Returns ``(k,)`` fp32.
    """
    return t32(_core.neutral_layout_coord(
        np32(node_coords), np32(neutral_cross_gram.reshape(-1)),
    ))


@_shadow.mirror("topology.spectral", lambda: __import__("drowse._shadow.topology", fromlist=["x"]).derive_spectral_coords, _shadow.cmp_coords)
def derive_spectral_coords(
    gram: torch.Tensor,
    *,
    max_dim: int = 8,
    min_dim: int | None = None,
    k_nn: int | None = None,
    bandwidth: float | None = None,
) -> tuple[torch.Tensor, SpectralDiagnostics]:
    """Derive node coordinates from a Laplacian-eigenmaps spectral embedding.

    ``gram`` is the ``(K, K)`` symmetric-PSD centroid Gram (see
    :func:`derive_pca_coords`); the pairwise distances the graph is built
    from are read straight off it, ``d²_ij = G_ii + G_jj − 2 G_ij``.  For a
    single layer this is the plain Euclidean distance ``‖c_i − c_j‖``; for
    the layer-agnostic fit, where ``gram`` is the layer-averaged whitened
    consensus, it is the mean per-layer **Mahalanobis** distance — which is
    exactly the squared distance in the concatenated-whitened space, the
    same geometry :func:`derive_pca_coords` embeds linearly.  (``mean_L`` of
    ``diag(G_L) ⊕ diag(G_L) − 2 G_L`` equals ``diag(Ḡ) ⊕ diag(Ḡ) − 2 Ḡ``
    because the diagonal and the Gram are both linear in the layer average,
    so the consensus distance is recoverable from the consensus Gram alone.)

    Build a symmetric k-NN graph over those distances,
    heat-kernel weights ``W_ij = exp(-d_ij^2 / (2 sigma^2))``, the
    normalized Laplacian ``L = I - D^{-1/2} W D^{-1/2}``, eigendecompose
    (Jacobi, in f64), drop the smallest (trivial) eigenvalue,
    and take the next ``k`` eigenvector entries as coordinates.

    ``k`` is chosen by the **eigenvalue-ratio** heuristic: the index
    that maximizes ``λ_{k+1} / λ_k`` for ``1 <= k <= max_dim``.  This
    captures the structural cliff between "signal" and "noise"
    eigenvalues robustly across topologies — on a circle the cos/sin
    pair at the lowest frequency produces a clean ratio cliff between
    ``λ_2`` and ``λ_3``, picking ``k=2``.  Absolute gaps
    ``λ_{k+1} - λ_k`` would over-pick on S^1 because the eigenvalues
    scale ~ ``k²`` in the continuous limit, so the largest absolute
    gap lands at high ``k`` rather than the structural cliff.

    ``min_dim`` floors the picked dimension: when an author declares the
    intrinsic dimensionality (e.g. PAD is P×A×D, 3-D by construction), the
    ratio cliff can *undershoot* if one mode dominates the spectrum — a
    small first non-trivial (Fiedler) eigenvalue makes ``λ_2 / λ_1`` the
    largest ratio, picking ``k=1`` regardless of the true geometry. The
    floor raises ``picked_k`` to ``min(min_dim, cap)`` (it can't exceed the
    usable eigenvector budget) and the diagnostics record both the
    heuristic pick and that the floor fired. ``None`` (default) leaves the
    pick to the heuristic alone.

    Defaults: ``k_nn = max(5, ceil(log K))``, ``bandwidth = median
    k-NN distance``.  Both are recorded in the diagnostics.

    A disconnected k-NN graph raises :class:`ManifoldSpecError` with the
    component count — a degenerate heap with isolated centroids cannot
    be embedded by Laplacian eigenmaps.  Recommend the user raise
    ``k_nn`` or switch to PCA.

    Stays inside drowse's no-scipy rule.  Noisy below roughly 50 nodes
    (too few centroids for stable heat-kernel weights, spectral gap
    collapses into the eigenvalue noise floor); PCA is the right
    default at bundled-heap sizes.
    """
    _square(gram, "spectral coord derivation")
    K = int(gram.shape[0])
    if K < 4:
        raise ManifoldSpecError(
            f"spectral coord derivation needs >= 4 centroids, got {K}"
        )
    coords, raw = _core.discover_coords(
        np32(gram), "spectral", max_dim=int(max_dim),
        min_dim=None if min_dim is None else int(min_dim),
        k_nn=None if k_nn is None else int(k_nn),
        bandwidth=None if bandwidth is None else float(bandwidth),
    )
    diagnostics = _diagnostics(raw)
    assert isinstance(diagnostics, SpectralDiagnostics)
    return t32(coords), diagnostics


def discover_coords(
    gram: torch.Tensor,
    method: str,
    **kwargs: Any,
) -> tuple[torch.Tensor, PcaDiagnostics | SpectralDiagnostics]:
    """Dispatch to :func:`derive_pca_coords` or :func:`derive_spectral_coords`.

    Exists so the pipeline doesn't branch on method strings; downstream
    code builds the consensus ``(K, K)`` Gram once and calls
    ``discover_coords(gram, method, **fit_kwargs)``, and the diagnostics
    ride into the sidecar through the same seam regardless of method.  Both
    methods embed the *same* layer-averaged whitened Gram — PCA linearly
    (eigendecomposition), spectral locally (k-NN Laplacian eigenmaps over
    the distances read off it).
    """
    if method == "pca":
        return derive_pca_coords(gram, **kwargs)
    if method == "spectral":
        return derive_spectral_coords(gram, **kwargs)
    raise ValueError(
        f"unknown discover method {method!r} (expected 'pca' | 'spectral')"
    )


# ===================================================== topology selection ===


@dataclass(frozen=True)
class TopologyCandidate:
    """One scored candidate in :func:`select_topology`'s ranking."""

    name: str            # display name, e.g. "flat-pca", "spectral", "torus-T1"
    fit_mode: str        # resolved fit_mode: "pca" (flat) | "spectral" (curved)
    intrinsic_dim: int
    score: float         # summed GCV (lower = better); inf if unscorable
    viable: bool
    reason: str = ""     # why excluded / how chosen (e.g. periodic detection note)


@dataclass(frozen=True)
class TopologyChoice:
    """The winning topology + the full ranked candidate field (for the sidecar)."""

    winner_name: str
    fit_mode: str                  # "pca" | "spectral"
    coords: torch.Tensor           # (K, n) winner intrinsic coords
    domain: ManifoldDomain         # CustomDomain | BoxDomain (periodic)
    candidates: tuple[TopologyCandidate, ...]   # ranked best-first
    # The winner's coordinate diagnostics — ``PcaDiagnostics`` for a flat
    # winner, ``SpectralDiagnostics`` for a curved / periodic one (the
    # Laplacian eigenpairs the spectral/periodic embedding rode), or ``None``
    # when unavailable.  Lets an ``auto`` fit emit a diagnostics block so the
    # inspector renders the same bars a pinned ``pca``/``spectral`` fit does.
    diagnostics: "PcaDiagnostics | SpectralDiagnostics | None" = None
    # Curved winner's already-normalized, factorized layout plan.  Auto-mode
    # spends this work while scoring the candidate; the final per-layer fit can
    # reuse it instead of repeating QR/eigh/LU over the same node geometry.
    rbf_plan: "RbfFitPlan | None" = None
    # The per-layer whitened ``(basis, read)`` frames the scoring solved;
    # the final fit reuses them (``basis_override``).
    fisher_bases: "dict[int, tuple[torch.Tensor, torch.Tensor]]" = field(
        default_factory=dict,
    )


def _symmetric(distances: torch.Tensor) -> torch.Tensor:
    """``(D + Dᵀ)/2`` with a zero diagonal: ``cdist`` is symmetric only to
    rounding, and drowse-core checks symmetry exactly."""
    d = distances.detach().to(device="cpu", dtype=torch.float64)
    d = 0.5 * (d + d.T)
    return d.fill_diagonal_(0.0)


@_shadow.mirror("topology.ph_loops", lambda: __import__("drowse._shadow.topology", fromlist=["x"])._count_persistent_loops, _shadow.cmp_exact)
def _count_persistent_loops(
    distances: torch.Tensor,
    *,
    persistence_frac: float = 0.5,
    max_dim: int = 8,
) -> int:
    """Count candidate H1 bars in a bounded Rips window, not true Betti numbers.

    The window ends at twice the longest MST edge; a bar counts when its
    lifetime clears ``persistence_frac`` times its birth scale and the
    connectivity scale.  The periodic stage of :func:`select_topology` reads
    this count; it is exposed for diagnosis and tests.
    """
    return int(_core.count_persistent_loops(
        np32(_symmetric(distances)), float(persistence_frac), int(max_dim),
    ))


@_shadow.mirror("topology.faint_cycle", lambda: __import__("drowse._shadow.topology", fromlist=["x"])._faint_cycle_coords, lambda n, o: _shadow.cmp_exact(n is None, o is None))
def _faint_cycle_coords(distances: torch.Tensor) -> torch.Tensor | None:
    """The guarded faint single-cycle fallback: per-node angles, or ``None``.

    A faint ring (a small cyclic modulation on a near-equidistant heap)
    slips under persistent homology's hole-size threshold; a nearest-
    neighbour tour with closure, recall, contrast and antipode checks
    recovers its cyclic order instead.  Heuristic, not certified topology.
    """
    angles = _core.faint_cycle_coords(np32(_symmetric(distances)))
    return None if angles is None else t32(angles)


@_shadow.mirror("topology.select", lambda: __import__("drowse._shadow.topology", fromlist=["x"]).select_topology, _shadow.cmp_topology)
def select_topology(
    stacks: dict[int, torch.Tensor],
    layer_grams: dict[int, torch.Tensor],
    consensus_gram: torch.Tensor,
    *,
    whitener: "LayerWhitener",
    whitened_rows: dict[int, torch.Tensor] | None = None,
    max_dim: int = 8,
    smoothing: float | str = "auto",
    score_dim: int | None = None,
    k_nn: int | None = None,
    bandwidth: float | None = None,
    persistence_frac: float = 0.5,
) -> TopologyChoice:
    """Pick the manifold topology for a discover heap — flat vs curved vs periodic.

    Two decisions, deliberately decoupled to avoid the dimension bias that
    sinks naive reconstruction scoring (where more spectral coordinates always
    "fit" better, so the highest-dim candidate always wins):

    **(a) flat vs curved** — compare the flat affine fit (``pca`` mode, at its
    PCA variance-threshold dim) against the curved RBF fit (``spectral`` mode,
    floored to the *same* dim) by **GCV** in a shared per-layer whitened / Fisher
    reduced metric (``targets[L] = X̃_L · read_Lᵀ``, whitened coordinates).  GCV's ``(K − edf)²``
    denominator charges each mode for its own effective dof, so a more flexible
    candidate must earn its flexibility — a fair model-selection comparison
    rather than a coordinate-count race.  The curved candidate's dim is floored
    to the flat candidate's (``min_dim=k_flat``) because the spectral
    eigenvalue-ratio cliff systematically *undershoots* (one dominant Fiedler
    mode picks ``k=1``); without the floor the curved fit competes starved of
    coordinates and a curved manifold linearly embedded in a ``k_flat``-plane is
    mislabelled flat — the flat affine fit reconstructs it near-perfectly while
    the under-dimensioned curved fit cannot, even though a dim-matched curved fit
    *wins*.

    **(b) periodic axes** — independently, the periodic detector proposes
    periodic charts from bounded Vietoris–Rips H1 evidence and checked MDS or
    spectral coordinates, with a guarded
    single-cycle fallback (:func:`_faint_cycle_coords`) for faint rings whose
    hole is too thin to clear the persistence threshold.  Detected circles are
    *topology*, not surface shape — a circle can be linearly embedded yet still
    needs a periodic domain to steer around rather than across — so a confident
    candidate that also beats the mean-only GCV baseline routes to a periodic
    ``BoxDomain`` (the curved path). This is not a topology certificate. Spheres are
    **not** auto-selected (a speculative topology that's the least reliable to
    detect from few centroids); ``S^n`` is available as an *authored* domain only.

    Returns a :class:`TopologyChoice` carrying the winner's ``fit_mode`` /
    ``coords`` / ``domain`` plus the ranked candidate field for the sidecar.
    ``whitener`` must cover every fit layer (the caller gates on
    ``covers_all``).
    """
    check_smoothing(smoothing)
    raw = _core.select_topology(
        {int(L): np32(stacks[L]) for L in layer_grams},
        {int(L): np32(g) for L, g in layer_grams.items()},
        np32(consensus_gram),
        whitener.core,
        whitened_rows=(
            None if whitened_rows is None
            else {int(L): np32(rows) for L, rows in whitened_rows.items()}
        ),
        max_dim=int(max_dim),
        smoothing=smoothing,
        persistence_frac=float(persistence_frac),
        score_dim=None if score_dim is None else int(score_dim),
        k_nn=None if k_nn is None else int(k_nn),
        bandwidth=None if bandwidth is None else float(bandwidth),
    )
    plan = raw["rbf_plan"]
    return TopologyChoice(
        winner_name=raw["winner_name"],
        fit_mode=raw["fit_mode"],
        coords=t32(raw["coords"]),
        domain=domain_from_spec(raw["domain"]),
        candidates=tuple(
            TopologyCandidate(name, mode, int(dim), float(score), bool(viable), reason)
            for name, mode, dim, score, viable, reason in raw["candidates"]
        ),
        diagnostics=_diagnostics(raw["diagnostics"]),
        rbf_plan=None if plan is None else RbfFitPlan(plan),
        fisher_bases={
            int(L): (t32(basis), t32(read))
            for L, (basis, read) in raw["fisher_bases"].items()
        },
    )


__all__ = [
    "PcaDiagnostics",
    "SpectralDiagnostics",
    "TopologyCandidate",
    "TopologyChoice",
    "derive_pca_coords",
    "derive_spectral_coords",
    "discover_coords",
    "neutral_layout_coord",
    "select_topology",
]
