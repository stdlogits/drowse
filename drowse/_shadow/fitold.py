# Shadow copy (stage 2): the pre-core fit-stage Python (DLS, reduced
# covariances, the pipeline's geometry stage) as free functions over the old
# geometry modules, run beside drowse-core under DROWSE_CORE_SHADOW=1.
# Deleted with the shadow.
# ruff: noqa
# pyright: basic
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from drowse.errors import ManifoldSpecError
from drowse._shadow.topology import PcaDiagnostics, SpectralDiagnostics

LayerSubspace = Any
SaeBackend = Any
ActivationRowStore = Any


def compute_dls_axes(
    node_centroids: dict[int, torch.Tensor],
    bases: dict[int, torch.Tensor],
    layer_means: dict[int, torch.Tensor] | None,
) -> dict[int, set[int]]:
    """Per-axis Discriminative-Layer-Selection over **N node centroids**.

    The N-node generalization of the bipolar opposite-sign test (Dang & Ngo
    2026, Eq. 9) — the form a flat *subspace* of any node count uses.  Each
    layer carries its read rows ``[R, D]`` (``LayerSubspace.read``, the
    covectors that read an axis's coordinate) and ``node_centroids[L]`` is
    the ``[K, D]`` stack of that layer's per-node mean activations.  Every
    axis ``r`` is kept iff the node readings relative to the neutral
    baseline, ``{(c_i − ν)·p_r : i}``, **straddle zero** (both a negative and
    a positive present) — the axis then
    discriminates node *position* across the baseline rather than encoding a
    common offset / intensity every node shares.

    **N=2 parity (the spine invariant).**  With
    ``node_centroids[L] = stack([μ_pos, μ_neg])`` the straddle
    ``min < 0 < max`` is exactly the bipolar opposite-sign product test, bit
    for bit, so a 2-node subspace reproduces a difference-of-means steering
    vector's DLS keep set exactly (the ``R = 1`` layer set), and an N-node
    subspace (e.g. ``personas``) prunes per-axis the same way.

    Returns ``{layer: {kept axis indices}}``; a layer absent / mapped to an
    empty set is fully dropped.  ``layer_means`` ``None``/empty disables DLS
    (every axis of every layer kept).  A layer whose baseline ``ν`` is missing
    keeps every checkable axis conservatively (over-include rather than drop a
    real discriminative axis for missing data).  Degenerate (zero-norm) rows
    are dropped and excluded from the all-fail fallback; when no axis anywhere
    passes, falls back to the full checkable set.  The fit narrates that
    fallback (``fit.pipeline.dls_fit_note``); this function stays silent, so
    the degenerate axis is reported once.

    Args:
        node_centroids: per-layer ``[K, D]`` stack of node mean activations.
        bases: per-layer ``[R, D]`` read rows (one per candidate axis).
        layer_means: per-layer neutral baseline; ``None``/empty disables.
    """
    if layer_means is None or not layer_means:
        out: dict[int, set[int]] = {}
        for L in node_centroids:
            B = bases.get(L)
            r = int(B.shape[0]) if B is not None else 1
            out[L] = set(range(r))
        return out
    keep: dict[int, set[int]] = {}
    # ``checkable`` collects the (layer, axis) pairs we *attempted* the test
    # on — rows with a valid (non-degenerate) direction.  Rows skipped for
    # zero norm are excluded from the all-failed fallback.
    checkable: dict[int, set[int]] = {}
    any_pass = False
    for L in node_centroids:
        B = bases.get(L)
        if B is None:
            continue
        B32 = B.to(dtype=torch.float32, device="cpu").reshape(int(B.shape[0]), -1)
        mu_n = layer_means.get(L)
        mu_n_cpu = (
            mu_n.to(dtype=torch.float32, device="cpu").reshape(-1)
            if mu_n is not None
            else None
        )
        C = node_centroids[L].to(dtype=torch.float32, device="cpu")
        if C.ndim == 1:
            C = C.reshape(1, -1)
        C = C.reshape(int(C.shape[0]), -1)              # (K, D)
        norms = torch.linalg.vector_norm(B32, dim=1)
        valid = norms >= 1e-12
        layer_checkable = set(valid.nonzero(as_tuple=False).reshape(-1).tolist())
        layer_keep: set[int]
        if mu_n_cpu is None:
            # Baseline doesn't cover this layer. Conservative: keep every
            # non-degenerate axis rather than drop genuine signal.
            layer_keep = set(layer_checkable)
        elif layer_checkable:
            normalized = B32[valid] / norms[valid].unsqueeze(1)
            projs = (C - mu_n_cpu) @ normalized.transpose(0, 1)  # (K, R_valid)
            straddles = (projs.amin(dim=0) < 0.0) & (projs.amax(dim=0) > 0.0)
            valid_axes = valid.nonzero(as_tuple=False).reshape(-1)
            layer_keep = set(valid_axes[straddles].tolist())
        else:
            layer_keep = set()
        if layer_checkable:
            checkable[L] = layer_checkable
        if layer_keep:
            keep[L] = layer_keep
            any_pass = True
    if not any_pass:
        # Every checkable axis failed: the axis is degenerate on this model,
        # which the fit's DLS line says.  Keep the checkable set rather than
        # every layer; when nothing is checkable the fallback is empty and the
        # share-bake all-zero handler kicks in.
        return checkable
    return keep


def compute_store_reduced_covariances(
    store: ActivationRowStore,
    layer_subs: "dict[int, LayerSubspace]",
    *,
    row_chunk: int = 2048,
) -> list[dict[int, torch.Tensor]]:
    """Project a layer-major activation spool into per-node covariances.

    Streams each layer of the layer-major spool once in bounded row chunks,
    performs large projection GEMMs, and segments only the small ``(N,R)``
    results by the store's contiguous node boundaries (``N − 1`` denominator;
    zeros for a single-sample node).  Covariance is translation-invariant, so
    projecting raw rows is exactly equivalent to subtracting ``sub.mean`` first
    and then centering the reduced rows.
    """
    if row_chunk <= 0:
        raise ValueError("row_chunk must be > 0")
    if not set(layer_subs) <= set(store.layer_indices):
        raise ValueError(
            "activation-row store must cover every fitted subspace layer"
        )

    n_nodes = len(store.node_sizes)
    out: list[dict[int, torch.Tensor]] = [dict() for _ in range(n_nodes)]
    boundaries = [
        (offset, offset + size)
        for offset, size in zip(store.offsets, store.node_sizes, strict=True)
    ]
    for idx, sub in layer_subs.items():
        read_t = sub.read.to(device="cpu", dtype=torch.float32).transpose(0, 1)
        rank = sub.rank
        rows = store.flat_rows(idx)
        reduced_rows = torch.empty(store.total_rows, rank, dtype=torch.float32)
        mean = sub.mean.to(device="cpu", dtype=torch.float32)
        centered_buffer = torch.empty(
            min(row_chunk, store.total_rows), rows.shape[1], dtype=torch.float32,
        )
        for start in range(0, store.total_rows, row_chunk):
            end = min(start + row_chunk, store.total_rows)
            centered = centered_buffer[:end - start]
            # Center before projection for numerical stability at the large
            # common-mode offsets residual streams can carry. ``out=`` keeps
            # the operation bounded and out-of-place even when the source row
            # store is already fp32 (where ``.to(float32)`` would alias it).
            torch.sub(rows[start:end], mean, out=centered)
            reduced_rows[start:end] = centered @ read_t

        for k, (start, end) in enumerate(boundaries):
            size = end - start
            if size <= 1:
                cov = torch.zeros(rank, rank, dtype=torch.float32)
            else:
                node_reduced = reduced_rows[start:end]
                centered = node_reduced - node_reduced.mean(dim=0, keepdim=True)
                cov = centered.transpose(0, 1) @ centered / float(size - 1)
            out[k][idx] = cov
    return out


def _diagnostics_to_dict(
    diag: PcaDiagnostics | SpectralDiagnostics,
) -> dict[str, Any]:
    """Exhaustively serialize the current diagnostics tagged union."""
    if isinstance(diag, PcaDiagnostics):
        return {
            "per_component_variance": [
                float(x) for x in diag.per_component_variance.tolist()
            ],
            "cumulative_variance": [
                float(x) for x in diag.cumulative_variance.tolist()
            ],
            "picked_k": int(diag.picked_k),
            "threshold": float(diag.threshold),
        }
    out: dict[str, Any] = {
        "eigenvalues": [float(x) for x in diag.eigenvalues.tolist()],
        "picked_k": int(diag.picked_k),
        "gap_index": int(diag.gap_index),
        "gap_magnitude": float(diag.gap_magnitude),
        "bandwidth": float(diag.bandwidth),
        "k_nn": int(diag.k_nn),
        "component_count": int(diag.component_count),
        "heuristic_k": int(diag.heuristic_k),
        "pinned": bool(diag.pinned),
    }
    if diag.min_dim is not None:
        out["min_dim"] = int(diag.min_dim)
    return out



@dataclass(frozen=True)
class _WhitenedNodeGeometry:
    """Per-layer whitened between-node geometry over the pooled centroids.

    ``rows`` is ``Σ_L⁻¹ X̃_L`` and ``grams`` the symmetrized
    ``G_L = X̃_L Σ_L⁻¹ X̃_Lᵀ`` of the node-mean-centered centroids, computed
    once here because four later stages want them: discover coordinate
    derivation and topology scoring (whose consensus Gram is the mean of
    ``grams``), the Fisher basis in the per-layer fit, and the neutral-layout
    anchoring.

    ``node_spread`` is ``tr(G_L) = Σ_k ‖x̃_k‖²_M`` — the total whitened node
    spread at layer L in background-σ² units, comparable across layers.  It is
    a *diagnostic* layer profile (where does this concept live?), distinct from
    the apply-time ``mahalanobis_share``, which restricts the same idea to the
    steerable subspace: a layer with large ``tr(G_L)`` but a small share is one
    whose fitted subspace is dropping concept signal.
    """

    rows: dict[int, torch.Tensor]
    grams: dict[int, torch.Tensor]
    centroid_means: dict[int, torch.Tensor]
    node_spread: dict[int, float]


def _whitened_node_geometry(
    stacks: Mapping[int, torch.Tensor],
    fit_layers: Sequence[int],
    *,
    whitener: Any,
) -> _WhitenedNodeGeometry:
    """Whiten each layer's ``(K, D)`` centroid stack; see the dataclass."""
    rows: dict[int, torch.Tensor] = {}
    grams: dict[int, torch.Tensor] = {}
    centroid_means: dict[int, torch.Tensor] = {}

    def _one(idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Keep the full K×D temporaries in a short-lived frame; otherwise the
        # final loop iteration remains bound after the roster clears.
        raw = stacks[idx].to(torch.float32)
        centroid_mean = raw.mean(dim=0, keepdim=True)
        xc = raw - centroid_mean
        sinv_xc = whitener.apply_inv(idx, xc).to(torch.float32)
        gram = xc @ sinv_xc.transpose(0, 1)
        return sinv_xc, 0.5 * (gram + gram.transpose(0, 1)), centroid_mean

    for idx in fit_layers:
        rows[idx], grams[idx], centroid_means[idx] = _one(idx)
    return _WhitenedNodeGeometry(
        rows=rows,
        grams=grams,
        centroid_means=centroid_means,
        node_spread={
            idx: float(grams[idx].diagonal().sum()) for idx in fit_layers
        },
    )


@dataclass(frozen=True)
class _ResolvedGeometry:
    """The geometry a fit runs on, resolved before any layer is fit.

    ``fit_mode`` on disk is a *request*; this is the answer.  ``authored``
    supplies its own domain and coords, ``pca``/``spectral`` derive coords from
    the consensus Gram, and ``auto`` defers the whole
    flat-vs-curved-vs-periodic choice to ``select_topology``.  All three
    converge on the same things the per-layer fit needs: a domain, the shared
    node layout, its embedding, the resolved mode to branch on, the sidecar
    ``method``, and the discover provenance block — plus the curved-only knobs
    and, for ``auto``, the winner's precomputed artifacts.
    """

    domain: Any
    node_coords: torch.Tensor
    node_params: torch.Tensor
    #: What the per-layer fit branches on: ``mf.fit_mode`` verbatim for
    #: authored/pca/spectral, and what ``select_topology`` picked for ``auto``.
    effective_fit_mode: str
    method: str
    discover_metadata: dict[str, Any]
    #: Penalized-RBF λ selection for the curved surface.  ``None`` ⇒ exact
    #: interpolation — the authored contract (node = exact steering target) and
    #: the flat ``pca`` path, which has no RBF at all.
    curved_smoothing: float | str | None
    #: Curved-only per-layer PCA width cap.  A flat fit's subspace *is* its
    #: k-dim layout span, so the affine branch hard-sets ``n_components`` and
    #: ignores any override.
    max_subspace_dim_override: int | None
    #: ``auto``-only: the winner's already-factorized RBF plan and Fisher
    #: bases, carried out of topology scoring so the final layer fit doesn't
    #: repeat the layout QR/eigh/LU.
    rbf_plan: Any = None
    fisher_bases: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict,
    )


def _resolve_fit_geometry(
    mf: Any,
    *,
    K: int,
    fit_layers: Sequence[int],
    stacks: Mapping[int, torch.Tensor],
    layer_grams: Mapping[int, torch.Tensor],
    whitened_rows: dict[int, torch.Tensor],
    whitener: Any,
    sae_backend: "SaeBackend | None",
    progress: Callable[[str], None],
) -> _ResolvedGeometry:
    """Resolve the fit's geometry — the one step that differs by ``fit_mode``.

    Pure computation over the pooled centroid stacks: no locks, no IO, no
    publication.  Raises ``ValueError`` when the resolved intrinsic dim needs
    more nodes than the corpus carries (``k + 1`` to span a flat affine
    subspace, ``min_nodes(k) = 2k+1`` for a curved RBF surface).
    """
    from drowse.geometry.domains import CustomDomain, domain_from_spec
    from drowse._shadow.subspace import DEFAULT_N_COMPONENTS
    from drowse._shadow.topology import discover_coords, select_topology
    from drowse.store.manifold_schema import min_nodes, sanitize_hyperparams

    discover_metadata: dict[str, Any] = {}
    # ``max_subspace_dim`` caps the per-layer PCA subspace in the
    # **curved** fit (``fit_curved_subspace``; default
    # :data:`DEFAULT_N_COMPONENTS` = 64).  Smaller values constrain the
    # dim count that ``subspace_inject`` displaces at steer time — finer-
    # grained steering control at the cost of representing less per-layer
    # activation variance.  It is a *curved-only* knob: a flat (``pca``)
    # fit's per-layer subspace is exactly its k-dim layout span (the
    # affine span *is* the layout), so ``max_subspace_dim`` is not a
    # ``pca`` hyperparam — the affine branch hard-sets ``n_components`` to
    # the derived intrinsic dim and ignores any override.  Authored
    # manifolds don't currently route hyperparams so they inherit 64.
    max_subspace_dim_override: int | None = None
    # ``smoothing`` (curved discover only): penalized-RBF λ selection for
    # the per-layer surface.  ``None`` ⇒ exact interpolation — the authored
    # contract (node = exact steering target) and the flat ``pca`` path
    # (no RBF).  A curved ``spectral`` discover fit defaults to GCV
    # (``"auto"``), trading exactness for a surface that doesn't chase
    # noise in the per-node centroids.
    curved_smoothing: float | str | None = None

    # ``effective_fit_mode`` is the *resolved* geometry the per-layer fit
    # branches on: it equals ``mf.fit_mode`` for authored / pca / spectral,
    # and the topology ``select_topology`` picks for ``fit_mode="auto"``.
    effective_fit_mode = mf.fit_mode
    auto_rbf_plan = None
    auto_fisher_bases: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    if mf.fit_mode == "authored":
        domain = domain_from_spec(mf.domain)
        node_coords = torch.tensor(mf.node_coords, dtype=torch.float32)
        node_params = domain.embed(node_coords)
        method = "manifold_sae" if sae_backend is not None else "manifold_pca"
    elif mf.fit_mode == "auto":
        # Auto: pick the discover geometry per-model — flat (pca) vs curved
        # (spectral) by GCV, plus periodic (BoxDomain) axes via persistent
        # homology.  ``select_topology`` returns the resolved fit_mode +
        # coords + domain; the per-layer fit below runs unchanged on the
        # resolved mode.  Sphere is authored-only (not an auto candidate).
        st_hyper = sanitize_hyperparams("auto", dict(mf.hyperparams))
        consensus_gram = torch.stack(
            [layer_grams[idx] for idx in fit_layers]
        ).mean(dim=0)
        progress(
            f"Selecting topology across {len(fit_layers)} layers "
            f"({K} centroids)..."
        )
        choice = select_topology(
            {idx: stacks[idx] for idx in fit_layers},
            {idx: layer_grams[idx] for idx in fit_layers},
            consensus_gram,
            whitener=whitener,
            whitened_rows=whitened_rows,
            max_dim=int(st_hyper.get("max_dim", 8)),
            smoothing=st_hyper.get("smoothing", "auto"),
            persistence_frac=float(st_hyper.get("persistence_frac", 0.5)),
            score_dim=int(
                st_hyper.get("max_subspace_dim", DEFAULT_N_COMPONENTS)
            ),
        )
        effective_fit_mode = choice.fit_mode
        auto_rbf_plan = choice.rbf_plan
        auto_fisher_bases = choice.fisher_bases
        domain = choice.domain
        node_coords = choice.coords
        node_params = domain.embed(node_coords)
        k = int(node_coords.shape[1])
        floor = (k + 1) if effective_fit_mode == "pca" else min_nodes(k)
        if floor > K:
            raise ManifoldSpecError(
                f"auto manifold {mf.name!r}: resolved topology "
                f"{choice.winner_name!r} (k={k}) needs >= {floor} nodes, "
                f"got K={K}"
            )
        if effective_fit_mode == "spectral":
            curved_smoothing = st_hyper.get("smoothing", "auto")
        method = (
            "manifold_discover_sae" if sae_backend is not None
            else "manifold_discover_auto"
        )
        discover_metadata = {
            "fit_mode": "auto",
            "resolved_fit_mode": effective_fit_mode,
            "hyperparams": dict(st_hyper),
            "topology_winner": choice.winner_name,
            "topology_candidates": [
                {
                    "name": c.name,
                    "fit_mode": c.fit_mode,
                    "intrinsic_dim": c.intrinsic_dim,
                    "score": (c.score if math.isfinite(c.score) else None),
                    "viable": c.viable,
                    "reason": c.reason,
                }
                for c in choice.candidates
            ],
        }
        # Emit the winner's coordinate diagnostics (pca per-component
        # variance / spectral eigenvalues) so the inspector renders the
        # same bars a pinned pca/spectral fit does — the auto resolution
        # otherwise leaves the panel blank.
        if choice.diagnostics is not None:
            discover_metadata["diagnostics"] = _diagnostics_to_dict(
                choice.diagnostics
            )
    else:
        # Discover: derive coords from the per-node centroids, layer-
        # agnostically — there is no reference layer.  The same coords feed
        # the per-layer RBF as the manifold's intrinsic coordinates —
        # wrapped in a ``CustomDomain(k)`` with identity embed so the
        # existing fit machinery handles them unchanged.
        # Sanitize against the per-mode whitelist (single source of truth
        # in ``store.manifold_schema``) so a stale on-disk ``manifold.json`` carrying
        # a since-removed key (e.g. the old ``anchor_origin``) can't reach
        # ``discover_coords`` as an unexpected kwarg.  Author/CLI paths
        # already sanitize; this guards legacy + hand-edited folders.
        hyperparams = sanitize_hyperparams(mf.fit_mode, dict(mf.hyperparams))
        # ``max_subspace_dim`` is consumed by the curved per-layer fit,
        # not by ``discover_coords`` — pop it before the discover call so
        # the dispatcher doesn't get an unexpected kwarg.  (Sanitized out
        # of ``pca`` folders above; the affine branch ignores it regardless
        # — see the affine fit below.)
        if "max_subspace_dim" in hyperparams:
            max_subspace_dim_override = int(hyperparams.pop("max_subspace_dim"))
        # ``smoothing`` is consumed by the penalized curved fit
        # (``fit_curved_subspace`` → ``RbfFitPlan.fit``), not by
        # ``discover_coords`` — pop it before the dispatch so it isn't an
        # unexpected kwarg.  Only the curved (``spectral``) path has an RBF
        # surface to smooth; the flat (``pca``) path's affine span has no
        # interpolant, so smoothing never applies there.
        if mf.fit_mode == "spectral":
            curved_smoothing = hyperparams.pop("smoothing", "auto")
        else:
            hyperparams.pop("smoothing", None)
        # Consensus Gram: the mean over every fit layer of that layer's
        # whitened, node-mean-centered (K, K) Gram ``X̃_L Σ_L⁻¹ X̃_Lᵀ``
        # (the ``layer_grams`` already computed for the spread profile).
        # Whitening puts each layer in common (background-σ) units, so the
        # raw average is **signal-weighted** — a layer where the nodes
        # aren't separated contributes a near-zero Gram and drops out, while
        # a layer where the concept is strongly represented dominates.  PCA
        # eigendecomposes this Gram; spectral reads its pairwise distances.
        # The (K, K) Gram is the layer-invariant object, so this is exactly
        # the single-reference-layer derivation generalized to the whole
        # stack — ``%`` positions and node labels live in one coordinate
        # system distilled from all layers, wherever the concept's signal
        # happens to concentrate.
        progress(
            f"Deriving {mf.fit_mode} coords across {len(fit_layers)} "
            f"layers ({K} centroids)..."
        )
        consensus_gram = torch.stack(
            [layer_grams[idx] for idx in fit_layers]
        ).mean(dim=0)
        derived_coords, diagnostics = discover_coords(
            consensus_gram, method=mf.fit_mode, **hyperparams,
        )
        k = derived_coords.shape[1]
        # Node-count floor.  The curved (spectral) path fits an RBF
        # surface and needs the poisedness floor ``min_nodes(k) = 2k+1``.
        # The flat (``pca``) path fits an *affine* subspace with no RBF —
        # it only needs ``k+1`` affinely-independent centroids to span a
        # k-dim subspace, so a rank-1 (k=1) fit is valid at K=2: that is a
        # difference-of-means steering vector (ARCHITECTURE §3.1/§5.3, "a
        # vector = a 2-node fit_mode=pca folder").
        if mf.fit_mode == "pca":
            floor = k + 1
            floor_reason = "to span the affine subspace"
        else:
            floor = min_nodes(k)
            floor_reason = "for the RBF fit"
        if floor > K:
            raise ManifoldSpecError(
                f"discover manifold {mf.name!r}: picked k={k} needs "
                f">= {floor} nodes {floor_reason}, got K={K}"
            )
        # The derived coords come out PCA-mean-centered (origin = the node
        # centroid).  The per-layer fit below neutral-anchors each layer's
        # *real* reduced frame (coord 0 = neutral), and the shared display
        # layout is re-anchored on neutral in step 4a after the fit, so the
        # display/`%`-authoring origin matches the steer origin.
        domain = CustomDomain(k)
        node_coords = derived_coords
        node_params = derived_coords  # identity embedding
        method = (
            "manifold_discover_sae" if sae_backend is not None
            else f"manifold_discover_{mf.fit_mode}"
        )
        # Record what we ran with — fit_mode + hyperparams (with
        # any derived defaults filled in, e.g. spectral's resolved
        # ``k_nn``/``bandwidth``) + the diagnostics for the sidecar
        # and the inspector surfaces.
        resolved_hyperparams = dict(hyperparams)
        if max_subspace_dim_override is not None:
            resolved_hyperparams["max_subspace_dim"] = max_subspace_dim_override
        if curved_smoothing is not None:
            resolved_hyperparams["smoothing"] = curved_smoothing
        if isinstance(diagnostics, SpectralDiagnostics):
            resolved_hyperparams["k_nn"] = int(diagnostics.k_nn)
            resolved_hyperparams["bandwidth"] = float(
                diagnostics.bandwidth,
            )
        discover_metadata = {
            "fit_mode": mf.fit_mode,
            "hyperparams": resolved_hyperparams,
            "diagnostics": _diagnostics_to_dict(diagnostics),
        }

    return _ResolvedGeometry(
        domain=domain,
        node_coords=node_coords,
        node_params=node_params,
        effective_fit_mode=effective_fit_mode,
        method=method,
        discover_metadata=discover_metadata,
        curved_smoothing=curved_smoothing,
        max_subspace_dim_override=max_subspace_dim_override,
        rbf_plan=auto_rbf_plan,
        fisher_bases=auto_fisher_bases,
    )


def _fit_affine_layers(
    handle: Any,
    stacks: dict[int, torch.Tensor],
    whitened: "_WhitenedNodeGeometry",
    geometry: "_ResolvedGeometry",
    fit_layers: list[int],
    *,
    dls: bool,
) -> tuple[dict[int, "LayerSubspace"], dict[int, float]]:
    """Flat fit: a whitened/Fisher rank-``k`` affine subspace per layer.

    The steerable subspace is exactly the ``k``-dim layout span, so
    ``n_components`` is the layout width (no ``max_subspace_dim`` knob);
    the frame is neutral-anchored with real per-layer node coords.  DLS
    then keeps each axis whose node projections straddle neutral
    (``dls=False`` keeps every axis); a layer with no surviving axis drops.
    """
    from drowse.fit.capture import compute_dls_axes
    from drowse._shadow.subspace import fit_affine_subspace, subspace_share

    whitener = handle.whitener
    means = handle.layer_means
    width = int(geometry.node_coords.shape[1])
    raw_fits = {}
    for idx in fit_layers:
        fit = fit_affine_subspace(
            stacks[idx], neutral_mean=means[idx],
            whitener=whitener, layer=idx,
            whitened_gram=whitened.grams[idx],
            whitened_rows=whitened.rows[idx],
            orient_to=0,
            basis_override=geometry.fisher_bases.get(idx),
            n_components=width,
        )
        raw_fits[idx] = (fit.subspace, fit.mu_coords)
    kept = compute_dls_axes(
        {idx: stacks[idx] for idx in raw_fits},
        {idx: sub.read for idx, (sub, _mu) in raw_fits.items()},
        means if dls else None,
    )
    layer_subs: dict[int, LayerSubspace] = {}
    shares: dict[int, float] = {}
    for idx, (sub, mu_coords) in raw_fits.items():
        axes = sorted(kept.get(idx, set()))
        if not axes:
            continue
        if len(axes) < sub.rank:
            sub = sub.select_axes(axes)
            mu_coords = mu_coords[:, axes]
        layer_subs[idx] = sub
        # Per-layer budget = the μ-centered (anchor-independent) whitened
        # spread: signal spread, not where neutral sits.
        shares[idx] = subspace_share(
            mu_coords, sub.basis, whitener=whitener, layer=idx,
        )
    return layer_subs, shares


def _fit_curved_layers(
    handle: Any,
    stacks: dict[int, torch.Tensor],
    whitened: "_WhitenedNodeGeometry",
    geometry: "_ResolvedGeometry",
    fit_layers: list[int],
) -> tuple[
    dict[int, "LayerSubspace"], dict[int, float],
    dict[int, dict[str, float]], Any,
]:
    """Curved fit: a neutral-anchored RBF surface per layer.

    ``curved_smoothing`` is ``None`` for authored (exact interpolation:
    node = steering target) and the GCV / fixed-λ selector for spectral.
    """
    from drowse._shadow.rbf import RbfFitPlan
    from drowse._shadow.subspace import fit_curved_subspace, subspace_share

    whitener = handle.whitener
    means = handle.layer_means
    plan = geometry.rbf_plan or RbfFitPlan.build(
        geometry.node_params, smoothing=geometry.curved_smoothing,
    )
    extra: dict[str, Any] = {}
    if geometry.max_subspace_dim_override is not None:
        extra["n_components"] = geometry.max_subspace_dim_override
    layer_subs: dict[int, LayerSubspace] = {}
    shares: dict[int, float] = {}
    smoothing: dict[int, dict[str, float]] = {}
    for idx in fit_layers:
        fit = fit_curved_subspace(
            stacks[idx], plan,
            whitener=whitener, layer=idx,
            neutral_mean=means[idx],
            whitened_gram=whitened.grams[idx],
            whitened_rows=whitened.rows[idx],
            smoothing=geometry.curved_smoothing,
            basis_override=geometry.fisher_bases.get(idx),
            **extra,
        )
        layer_subs[idx] = fit.subspace
        # μ-centered share (NOT ``eval_rbf(node_params)`` — the surface is
        # neutral-anchored, so its node values aren't μ-centered).
        shares[idx] = subspace_share(
            fit.mu_coords, fit.subspace.basis, whitener=whitener, layer=idx,
        )
        if fit.rbf is not None:
            smoothing[idx] = fit.rbf.info()
    return layer_subs, shares, smoothing, plan


def _neutral_centered_layout(
    node_coords: torch.Tensor,
    whitened: "_WhitenedNodeGeometry",
    layer_means: Mapping[int, torch.Tensor],
    fit_layers: Sequence[int],
) -> torch.Tensor:
    """Re-anchor a flat fit's display layout on neutral (a pure translation).

    ``discover_coords`` centers the layout on the node centroid, so a
    coord-form ``% 0,…,0`` would mean "the average node".  Subtracting
    neutral's landmark-MDS projection into the consensus layout — from its
    whitened, node-mean-centered cross-Gram column
    ``gᵢ = mean_L (ν_L − μ_L)ᵀ Σ_L⁻¹ (c_{L,i} − μ_L)`` — makes ``% 0,…,0`` read
    as neutral and shares the geometry plot's origin.  Steering is unchanged:
    the affine push blends per-layer neutral-anchored coords with
    translation-invariant cardinal weights.
    """
    from drowse._shadow.topology import neutral_layout_coord

    cross_gram = torch.stack([
        whitened.rows[idx] @ (
            layer_means[idx].to(torch.float32).reshape(1, -1)
            - whitened.centroid_means[idx]
        ).reshape(-1)
        for idx in fit_layers
    ]).mean(dim=0)
    return (node_coords - neutral_layout_coord(node_coords, cross_gram)).contiguous()


def _neutral_origin(
    layer_subs: Mapping[int, "LayerSubspace"],
    domain: Any,
    node_coords: torch.Tensor,
    layer_means: Mapping[int, torch.Tensor],
) -> dict[int, torch.Tensor]:
    """Per-layer foot of the neutral mean on a curved surface, authoring coords.

    The cold-start foot seed.  Flat fits store none: neutral's foot on an
    affine subspace is reduced coord 0 (the ``!`` ablation target).
    """
    from drowse._shadow.invert import neutral_origin

    return {
        idx: neutral_origin(sub, domain, layer_means[idx], node_coords)
        for idx, sub in layer_subs.items()
    }
