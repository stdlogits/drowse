"""ManifoldExtractionPipeline — fit a steering manifold from an authored corpus.

The one extraction pipeline: a steering vector is the 2-node ``pca`` case of a
manifold, so concept extraction (``session.extract``) and manifold fitting
share it.  A fit runs four stages over small values:

1. **inputs** (:class:`FitInputs`) — the authoring snapshot taken under the
   folder lock (:mod:`drowse.fit.publish`), the token-exact
   :class:`CaptureIdentity`, the loaded-model fingerprints, the resolved SAE
   backend.  A fitted tensor whose sidecar matches all of it is served as is.
2. **capture** — per-node centroids (and, for curved fits, response rows) from
   the content-addressed :class:`~drowse.fit.capture_cache.CaptureCache`; only
   missing layers run one fit-wide model pass.
3. **geometry** — pure tensor work: the monopolar fold, or whitened node
   geometry → resolved topology → per-layer affine/curved subspaces →
   σ-field → origin.
4. **publish** — compare-and-swap against the authoring revision, then
   ``ManifoldExtracted``.

Dependencies are passed structurally via the :class:`ModelHandle` protocol
plus an :class:`EventBus`; ``DrowseSession`` satisfies the protocol, so
construction reads ``ManifoldExtractionPipeline(self, self.events)``.  The
session gates re-entry against generation before forwarding.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Protocol

import numpy as np
import torch

from drowse import _core
from drowse.events import EventBus, ManifoldExtracted
from drowse.fit import capture as _capture
from drowse.fit.capture_cache import CaptureCache
from drowse.geometry.manifold import MANIFOLD_FIT_POLICY_VERSION
from drowse.model.fingerprint import loaded_model_fingerprint
from drowse.model.layers import format_layer_indices, resolve_model_layers
from drowse.sae.backend import SaeBackend
from drowse.base.paths import tensor_filename
from drowse.fit.publish import (
    AuthoringSnapshot,
    assert_authoring_revision,
    fit_target_lock,
    load_published_fit,
    publish_fit_if_current,
    take_authoring_snapshot,
)
from drowse.errors import RequestError

if TYPE_CHECKING:
    from drowse.geometry.manifold import Manifold
    from drowse.geometry.subspace import LayerSubspace
    from drowse.store.manifold_folder import ManifoldFolder
    from drowse.store.manifold_schema import ManifoldSidecar
    from drowse.store.manifold_tensors import ActivationRowStore


# The capture identity's version, drowse-core's (``drowse-core/src/capture.rs``
# defines the digests, so a fit the browser makes is current here and the
# reverse).  It rides the fitted sidecar as ``capture_version`` so a load, a
# refit and the weight-free preflight check a stored identity under the
# schema it was built with.
MANIFOLD_CAPTURE_VERSION: int = _core.CAPTURE_VERSION

# Fits written before the identity moved into drowse-core (drowse 6.1.4 and
# earlier) record ``capture_version`` 3 and digests only Python could compute:
# a JSON header naming the loaded model (its id, torch class, config path,
# commit and fingerprint) ahead of the render, and each row as Python's
# ``repr``.  Nothing writes them now; the registry's load check,
# ``FitInputs.accepts`` and the preflight still verify them, so those fits
# stay current.
LEGACY_CAPTURE_VERSION = 3

# Fit modes whose geometry may come out curved and so needs response rows for
# the σ-field (``auto`` only if topology selection resolves curved).
_ROW_CONSUMING_MODES = frozenset({"authored", "spectral", "auto"})


class ModelIdentity(Protocol):
    """The loaded model a capture identity is rendered against."""

    @property
    def model_id(self) -> str: ...

    @property
    def model(self) -> torch.nn.Module: ...

    @property
    def tokenizer(self) -> Any: ...  # PreTrainedTokenizerBase


class ModelHandle(ModelIdentity, Protocol):
    """Read-only surface the pipeline needs from the live HF session.

    Held as a *handle*, not a copy — the pipeline must see the same model
    object the session uses; otherwise device-side state diverges.
    """

    @property
    def device(self) -> torch.device: ...

    @property
    def layers(self) -> torch.nn.ModuleList: ...

    @property
    def whitener(self) -> Any: ...

    @property
    def layer_means(self) -> dict[int, torch.Tensor]: ...


def _default_prompts() -> list[str]:
    """The shared baseline prompt set (looked up per call; tests substitute it)."""
    return list(_capture._load_baseline_prompts())


def baseline_prompts_sha256(
    baseline_prompts: "Sequence[str | list[dict[str, str]]]",
) -> str:
    """Digest the exact shared elicitation prompt set a fit paired rows against.

    Plain strings (the shared baseline set) and multi-turn message lists (a
    templated manifold's resolved contexts) hash through one canonical JSON
    encoding, so the channel means the same thing for both corpus sources.
    drowse-core computes it (Python's ``json.dumps(..., sort_keys=True,
    separators=(",", ":"))``, unchanged since version 3), as the browser does.
    """
    return _core.baseline_prompts_sha256(list(baseline_prompts))


def capture_render_sha256(
    node_groups: "Sequence[tuple[str, list[str]]]",
    prepared_rows: "Sequence[tuple[torch.Tensor, int]]",
) -> str:
    """Digest the tokenizer-render half of the capture identity.

    Exactly the node partition plus every rendered row's token ids and pool
    index — the part of ``capture_sha256`` that a tokenizer, the baseline
    prompts, and the node corpora reproduce with **no weights loaded**.  The
    complementary model-identity half rides ``model_fingerprint`` +
    ``model_source_fingerprint``, so together the two prove ``capture_sha256``
    equality without instantiating the transformer.  drowse-core computes it.
    """
    return _core.capture_render_sha256(
        [len(rows) for _label, rows in node_groups], _row_ids(prepared_rows),
    )


def _row_ids(
    prepared_rows: "Sequence[tuple[torch.Tensor, int]]",
) -> list[tuple[list[int], int]]:
    """Each prepared row as ``(token ids, pool index)``."""
    return [(ids[0].tolist(), int(content_end)) for ids, content_end in prepared_rows]


def _legacy_render_digest(
    node_sizes: Sequence[int],
    prepared_rows: "Sequence[tuple[torch.Tensor, int]]",
    digest: "Any",
) -> "Any":
    """Feed version 3's render bytes into ``digest``: the node sizes as JSON,
    then each row's ``repr((ids, pool))``."""
    digest.update(json.dumps(
        {"node_sizes": list(node_sizes)}, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8"))
    for ids, pool in _row_ids(prepared_rows):
        digest.update(repr((ids, pool)).encode("utf-8"))
    return digest


def legacy_capture_render_sha256(
    node_sizes: Sequence[int],
    prepared_rows: "Sequence[tuple[torch.Tensor, int]]",
) -> str:
    """A version-3 fit's ``capture_render_sha256`` (verified, never written)."""
    return _legacy_render_digest(node_sizes, prepared_rows, hashlib.sha256()).hexdigest()


def legacy_capture_sha256(
    model_header: Mapping[str, Any],
    node_sizes: Sequence[int],
    prepared_rows: "Sequence[tuple[torch.Tensor, int]]",
) -> str:
    """A version-3 fit's ``capture_sha256`` (verified, never written): the
    loaded-model header as JSON, then the render's bytes."""
    digest = hashlib.sha256(json.dumps(
        dict(model_header), sort_keys=True, separators=(",", ":"),
    ).encode("utf-8"))
    return _legacy_render_digest(node_sizes, prepared_rows, digest).hexdigest()


def prepare_capture_rows(
    tokenizer: Any,
    *,
    node_groups: "Sequence[tuple[str, list[str]]]",
    baseline_prompts: "Sequence[str | list[dict[str, str]]]",
    node_roles: "Sequence[str | None]",
    model_type: str | None,
) -> tuple[list[tuple[torch.Tensor, int]], str]:
    """Render + tokenize every fit row and digest that render.

    The single owner of the row flattening (``response[i]`` answers
    ``baseline_prompt[i % k]``, per-node role carried through) that both the
    live fit and the weight-free preflight must agree on byte-for-byte.  Needs
    a tokenizer, never a model.
    """
    from drowse.fit.capture import _prepare_capture_batch

    flat_prompts: list[str | list[dict[str, str]]] = []
    flat_responses: list[str] = []
    flat_roles: list[str | None] = []
    k_prompts = len(baseline_prompts)
    for (_label, responses), role in zip(node_groups, node_roles, strict=True):
        for row_idx, response in enumerate(responses):
            flat_prompts.append(baseline_prompts[row_idx % k_prompts])
            flat_responses.append(response)
            flat_roles.append(role)
    prepared_rows = _prepare_capture_batch(
        tokenizer, flat_prompts, flat_responses,
        roles=flat_roles, model_type=model_type,
    )
    return prepared_rows, capture_render_sha256(node_groups, prepared_rows)



def resolve_elicitation_prompts(
    mf: "ManifoldFolder",
) -> tuple[list[str | list[dict[str, str]]], str | None]:
    """The prompts a folder's node responses answer, plus the template digest.

    A templated manifold's corpus answers its template's multi-turn contexts;
    every other folder answers the shared baseline prompt set.
    """
    if mf.template_ref is None:
        return list(_default_prompts()), None
    from drowse.store.templates import resolve_template

    tmpl = resolve_template(mf.template_ref)
    return [context.messages() for context in tmpl.contexts], tmpl.sha256()


@dataclass(frozen=True)
class OfflineFitIdentity:
    """The fit-identity digests derivable with no model weights loaded.

    Every field is something :class:`ManifoldExtractionPipeline` would compute
    for the same folder, reproduced from the folder, the shared baseline
    prompts (or a templated manifold's resolved contexts), and a tokenizer.
    What is *not* here — the loaded-model fingerprint and therefore
    ``capture_sha256`` itself — is exactly what the preflight proves through
    the neutral cache's ``(source, loaded)`` fingerprint binding instead.
    """

    nodes_sha256: str
    baseline_prompts_sha256: str
    capture_render_sha256: str
    node_labels: tuple[str, ...]
    #: The same render as version 3 digested it, so a fit made before the
    #: identity moved into drowse-core is still provable.
    legacy_capture_render_sha256: str

    def capture_render_sha256_for(self, capture_version: object) -> str | None:
        """The render digest a sidecar of ``capture_version`` should hold."""
        if capture_version == MANIFOLD_CAPTURE_VERSION:
            return self.capture_render_sha256
        if capture_version == LEGACY_CAPTURE_VERSION:
            return self.legacy_capture_render_sha256
        return None


def offline_fit_identity(
    mf: "ManifoldFolder", *, tokenizer: Any, model_type: str | None,
) -> OfflineFitIdentity | None:
    """Recompute a folder's weight-free fit identity, or ``None`` if it cannot be.

    Returns ``None`` — never a partial answer — when any input the fit would
    consume cannot be reproduced offline: an unresolvable ``template_ref``, a
    templated corpus the fit would re-derive before hashing, per-node roles with
    no ``model_type`` to resolve their headers, or a tokenizer that cannot
    render.  A caller must treat ``None`` as "load the model", because a partial
    identity is precisely what would serve a stale fit after a corpus or
    baseline-prompt edit.
    """
    node_roles = mf.roles
    if any(role is not None for role in node_roles) and model_type is None:
        return None
    try:
        node_groups = mf.node_groups()
        baseline_prompts, template_sha = resolve_elicitation_prompts(mf)
        if mf.template_ref is not None:
            from drowse.store.templates import resolve_template

            # The fit re-derives (and rewrites) a drifted templated corpus
            # under the manifest lock before it hashes anything, so a mismatch
            # here means the on-disk corpus is not what the fit would hash.
            if dict(node_groups) != resolve_template(mf.template_ref).node_corpora():
                return None
        if not baseline_prompts:
            return None
        nodes_sha = mf.nodes_sha256(resolved_template_sha256=template_sha)
        rows, render_sha = prepare_capture_rows(
            tokenizer,
            node_groups=node_groups,
            baseline_prompts=baseline_prompts,
            node_roles=node_roles,
            model_type=model_type,
        )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return None
    return OfflineFitIdentity(
        nodes_sha256=nodes_sha,
        baseline_prompts_sha256=baseline_prompts_sha256(baseline_prompts),
        capture_render_sha256=render_sha,
        node_labels=tuple(label for label, _rows in node_groups),
        legacy_capture_render_sha256=legacy_capture_render_sha256(
            [len(group) for _label, group in node_groups], rows,
        ),
    )


@dataclass(frozen=True)
class CaptureIdentity:
    """Everything that determines a fit's residual activations, rendered once.

    ``capture_sha256`` digests the loaded model's fingerprint, the node
    partition, and every rendered row's token ids and pool index — never fit
    geometry or hyperparameters, so geometry-only refits share one cached
    capture.  The two weight-free halves (``capture_render_sha256``,
    ``baseline_prompts_sha256``) let a preflight prove it off-model.
    drowse-core computes all three, as the browser does.
    """

    node_groups: list[tuple[str, list[str]]]
    baseline_prompts: list[str | list[dict[str, str]]]
    prepared_rows: list[tuple[torch.Tensor, int]]
    node_roles: list[str | None]
    node_kinds: list[str | None]
    model_type: str | None
    capture_sha256: str
    capture_render_sha256: str
    baseline_prompts_sha256: str
    #: The loaded-model header version 3 hashed ahead of the render.
    legacy_model_header: dict[str, Any] = field(repr=False)

    @property
    def node_sizes(self) -> list[int]:
        return [len(rows) for _label, rows in self.node_groups]

    def matches(self, capture_version: object, capture_sha256: object) -> bool:
        """Whether a sidecar's recorded capture identity is this one.

        A current sidecar compares digests; a version-3 one, written before
        the identity moved into drowse-core, is checked against this capture
        as version 3 digested it.  Any other version is stale.
        """
        if capture_version == MANIFOLD_CAPTURE_VERSION:
            return capture_sha256 == self.capture_sha256
        if capture_version == LEGACY_CAPTURE_VERSION:
            return capture_sha256 == legacy_capture_sha256(
                self.legacy_model_header, self.node_sizes, self.prepared_rows,
            )
        return False


def prepare_manifold_capture_identity(
    handle: ModelIdentity,
    mf: "ManifoldFolder",
    model_fingerprint: str,
    *,
    node_groups: list[tuple[str, list[str]]] | None = None,
    baseline_prompts: list[str | list[dict[str, str]]] | None = None,
) -> CaptureIdentity:
    """Render/tokenize all fit rows and return their exact capture identity.

    ``node_groups`` / ``baseline_prompts`` pin an authoring snapshot; omitted,
    they are read from the folder (the steer-time staleness check).
    """
    model = handle.model
    base_model = getattr(model, "_orig_mod", model)
    config = getattr(base_model, "config", getattr(model, "config", None))
    groups = (
        [(label, list(rows)) for label, rows in node_groups]
        if node_groups is not None else mf.node_groups()
    )
    node_roles = mf.roles
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if any(role is not None for role in node_roles) and model_type is None:
        raise ValueError(
            f"manifold {mf.name!r} carries per-node roles but model config "
            "has no 'model_type' — cannot resolve role headers"
        )
    prompts = (
        list(baseline_prompts) if baseline_prompts is not None
        else resolve_elicitation_prompts(mf)[0]
    )
    prepared_rows, render_sha = prepare_capture_rows(
        handle.tokenizer,
        node_groups=groups,
        baseline_prompts=prompts,
        node_roles=node_roles,
        model_type=model_type,
    )
    return CaptureIdentity(
        node_groups=groups,
        baseline_prompts=prompts,
        prepared_rows=prepared_rows,
        node_roles=node_roles,
        node_kinds=mf.kinds,
        model_type=model_type,
        capture_sha256=_core.capture_sha256(render_sha, model_fingerprint),
        capture_render_sha256=render_sha,
        baseline_prompts_sha256=baseline_prompts_sha256(prompts),
        legacy_model_header={
            "model_id": handle.model_id,
            "model_class": (
                f"{type(base_model).__module__}.{type(base_model).__qualname__}"
            ),
            "commit": getattr(config, "_commit_hash", None),
            "name_or_path": getattr(config, "_name_or_path", None),
            "model_type": getattr(config, "model_type", None),
            "capture_version": LEGACY_CAPTURE_VERSION,
            "fingerprint": model_fingerprint,
        },
    )


def _diagnostics_to_dict(diag: Mapping[str, Any]) -> dict[str, Any]:
    """Serialize drowse-core's coordinate diagnostics for the sidecar."""
    if diag["kind"] == "pca":
        return {
            "per_component_variance": [float(x) for x in diag["per_component_variance"]],
            "cumulative_variance": [float(x) for x in diag["cumulative_variance"]],
            "picked_k": int(diag["picked_k"]),
            "threshold": float(diag["threshold"]),
        }
    out: dict[str, Any] = {
        "eigenvalues": [float(x) for x in diag["eigenvalues"]],
        "picked_k": int(diag["picked_k"]),
        # ``gap_index`` aliases ``picked_k`` for inspector call sites that
        # pre-date the rename; a disconnected graph raises, so one component.
        "gap_index": int(diag["picked_k"]),
        "gap_magnitude": float(diag["gap_magnitude"]),
        "bandwidth": float(diag["bandwidth"]),
        "k_nn": int(diag["k_nn"]),
        "component_count": 1,
        "heuristic_k": int(diag["heuristic_k"]),
        "pinned": bool(diag["pinned"]),
    }
    if diag["min_dim"] is not None:
        out["min_dim"] = int(diag["min_dim"])
    return out


@dataclass(frozen=True)
class _GeometryPlan:
    """What a fit asks drowse-core's geometry stage for, before any layer runs.

    ``fit_mode`` on disk is a *request*: ``authored`` supplies its own domain
    and coords, ``pca``/``spectral`` derive coords from the consensus Gram,
    and ``auto`` defers the flat-vs-curved-vs-periodic choice to topology
    selection.  ``knobs`` are the mode's request fields for
    ``_core.fit_geometry``; ``hyperparams`` the sanitized set the sidecar
    records (discover fills in the resolved spectral defaults afterwards).
    """

    knobs: dict[str, Any]
    hyperparams: dict[str, Any]


def _geometry_plan(mf: Any) -> _GeometryPlan:
    """Sanitize a folder's fit request into drowse-core's knobs.

    ``max_subspace_dim`` caps the per-layer PCA subspace of a **curved**
    discover fit (default 64); a flat fit's subspace is exactly its k-dim
    layout span, so it is not a ``pca`` hyperparam.  ``smoothing`` is the
    curved surface's penalized-RBF λ selection: ``spectral`` defaults to GCV
    (``"auto"``), the flat path has no RBF to smooth, and authored fits
    interpolate exactly (node = exact steering target).  Stale on-disk keys
    a mode does not consume are rejected by ``sanitize_hyperparams``.
    """
    from drowse.geometry.domains import domain_from_spec
    from drowse.geometry.subspace import DEFAULT_N_COMPONENTS
    from drowse.store.manifold_schema import sanitize_hyperparams

    if mf.fit_mode == "authored":
        return _GeometryPlan(
            knobs={
                "mode": "authored",
                "domain": domain_from_spec(mf.domain).to_spec(),
                "node_coords": np.asarray(mf.node_coords, dtype=np.float32),
            },
            hyperparams={},
        )
    if mf.fit_mode == "auto":
        st_hyper = sanitize_hyperparams("auto", dict(mf.hyperparams))
        return _GeometryPlan(
            knobs={
                "mode": "auto",
                "max_dim": int(st_hyper.get("max_dim", 8)),
                "smoothing": st_hyper.get("smoothing", "auto"),
                "persistence_frac": float(st_hyper.get("persistence_frac", 0.5)),
                "score_dim": int(st_hyper.get("max_subspace_dim", DEFAULT_N_COMPONENTS)),
            },
            hyperparams=dict(st_hyper),
        )
    hyperparams = sanitize_hyperparams(mf.fit_mode, dict(mf.hyperparams))
    knobs: dict[str, Any] = {"mode": mf.fit_mode, **hyperparams}
    resolved = dict(hyperparams)
    if mf.fit_mode == "spectral":
        smoothing = hyperparams.get("smoothing", "auto")
        knobs["smoothing"] = smoothing
        resolved["smoothing"] = smoothing
    else:
        knobs.pop("smoothing", None)
        resolved.pop("smoothing", None)
    return _GeometryPlan(knobs=knobs, hyperparams=resolved)


def _fit_method(fit_mode: str, sae: bool) -> str:
    """The sidecar ``method`` for a node fit."""
    if fit_mode == "authored":
        return "manifold_sae" if sae else "manifold_pca"
    if sae:
        return "manifold_discover_sae"
    return f"manifold_discover_{fit_mode}"


class _SigmaRows:
    """The σ-field's row source for drowse-core: the retained activation rows.

    ``prepare`` recaptures any curved layer the capture did not retain (and
    persists new rows); ``finish`` releases the spool once the covariances
    are taken.
    """

    def __init__(
        self,
        pipeline: "ManifoldExtractionPipeline",
        inputs: "FitInputs",
        captured: "_Captured",
        progress: Callable[[str], None],
    ) -> None:
        self._pipeline = pipeline
        self._inputs = inputs
        self._captured = captured
        self._progress = progress
        self._source: Any = None

    def prepare(self, layers: list[int]) -> None:
        from drowse.fit.node_stats import StoreRows

        store = self._pipeline._curved_rows(
            self._inputs, self._captured, sorted(layers), self._progress,
        )
        self._source = StoreRows(store)

    @property
    def node_sizes(self) -> list[int]:
        return self._source.node_sizes

    def stream(self, layer: int) -> Any:
        return self._source.stream(layer)

    def finish(self) -> None:
        self._source = None
        self._captured.close()


@dataclass(frozen=True)
class FitInputs:
    """Everything a fit of one target is computed from and keyed on."""

    snapshot: AuthoringSnapshot
    identity: CaptureIdentity
    tensor_path: Path
    model_fingerprint: str
    #: The exact checkpoint source the loader proved for these weights; ``None``
    #: for an in-memory or opaque model, which can then never be preflight-proven.
    model_source_fingerprint: str | None
    requested_layers: list[int]
    #: ``layer_indices`` was given explicitly (an SAE fit otherwise covers
    #: exactly the release's layers).
    layer_scope_explicit: bool
    sae_backend: SaeBackend | None
    #: The SAE revision the cache key compares (the request's, or the passed
    #: backend's own).
    sae_revision: str | None

    @property
    def manifold(self) -> "ManifoldFolder":
        return self.snapshot.manifold

    @property
    def feature_space(self) -> str:
        if self.sae_backend is None:
            return "raw"
        return f"sae-{self.sae_backend.release}"

    def accepts(self, sidecar: "ManifoldSidecar") -> bool:
        """Whether a published fit was computed from exactly these inputs.

        ``nodes_sha256`` folds in the corpus plus the domain/coords (authored)
        or fit_mode/hyperparams (discover); ``capture_sha256`` the rendered
        rows and loaded weights; the SAE revision does not ride the filename,
        so it is checked here.
        """
        backend = self.sae_backend
        release = backend.release if backend is not None else None
        if (
            sidecar.nodes_sha256 != self.snapshot.nodes_sha256
            or sidecar.model_fingerprint != self.model_fingerprint
            or not self.identity.matches(
                sidecar.capture_version, sidecar.capture_sha256,
            )
            or sidecar.fit_policy_version != MANIFOLD_FIT_POLICY_VERSION
            or sidecar.sae_release != release
        ):
            return False
        if backend is None:
            return (
                sidecar.sae_revision is None
                and sidecar.evaluated_layers == self.requested_layers
            )
        if sidecar.sae_fingerprint != backend.fingerprint:
            return False
        if self.sae_revision is not None and sidecar.sae_revision != self.sae_revision:
            return False
        if self.layer_scope_explicit:
            return sidecar.evaluated_layers == self.requested_layers
        return bool(sidecar.sae_full_coverage)

    def base_metadata(
        self, *, method: str, fitted_layers: list[int],
    ) -> dict[str, Any]:
        """The sidecar keys every fit writes."""
        ident = self.identity
        metadata: dict[str, Any] = {
            "method": method,
            "nodes_sha256": self.snapshot.nodes_sha256,
            "model_fingerprint": self.model_fingerprint,
            "model_source_fingerprint": self.model_source_fingerprint,
            "capture_sha256": ident.capture_sha256,
            "capture_version": MANIFOLD_CAPTURE_VERSION,
            "capture_render_sha256": ident.capture_render_sha256,
            "baseline_prompts_sha256": ident.baseline_prompts_sha256,
            "fitted_layers": fitted_layers,
            "fit_policy_version": MANIFOLD_FIT_POLICY_VERSION,
        }
        backend = self.sae_backend
        if backend is not None:
            metadata["sae_release"] = backend.release
            metadata["sae_revision"] = backend.revision
            metadata["sae_fingerprint"] = backend.fingerprint
            metadata["sae_ids_by_layer"] = dict(
                getattr(backend, "sae_ids_by_layer", {})
            )
            metadata["sae_full_coverage"] = not self.layer_scope_explicit
        # Per-node roles/kinds ride the sidecar for `manifold show` and the
        # inspectors, ``node_labels`` order; absent when no node carries one.
        if any(role is not None for role in ident.node_roles):
            metadata["node_roles"] = list(ident.node_roles)
        if any(kind is not None for kind in ident.node_kinds):
            metadata["node_kinds"] = list(ident.node_kinds)
        return metadata


@dataclass
class _Captured:
    """Resident capture for one fit: centroids plus optional response rows."""

    cache: CaptureCache
    stacks: dict[int, torch.Tensor]
    rows: "ActivationRowStore | None"
    #: Row layers already durable in the cache (loaded from it).
    durable_rows: set[int] = field(default_factory=set)

    def take_stacks(self) -> dict[int, torch.Tensor]:
        """Move centroid ownership to the caller, leaving no aliases here."""
        stacks, self.stacks = self.stacks, {}
        return stacks

    def close(self) -> None:
        if self.rows is not None:
            self.rows.close()
            self.rows = None


def _union_rows(
    first: "ActivationRowStore | None", second: "ActivationRowStore | None",
) -> "ActivationRowStore | None":
    if first is None or second is None:
        return first if second is None else second
    from drowse.store.manifold_tensors import ActivationRowStore

    return ActivationRowStore.combine_disjoint([first, second])


def _sae_reconstruct(
    backend: SaeBackend, layer: int, x: torch.Tensor, device: torch.device,
) -> torch.Tensor:
    """Round-trip ``(n, D)`` activations through one SAE layer, fp32 on CPU."""
    with torch.no_grad():
        features = backend.encode_layer(layer, x.to(device))
        return backend.decode_layer(layer, features).detach().to("cpu", torch.float32)


def dls_drop_note(name: str, kept: Sequence[int], evaluated: Sequence[int]) -> str | None:
    """One line naming the layers DLS dropped from a flat fit, or ``None``.

    ``evaluated`` is the fit's layer roster before DLS, ``kept`` the layers it
    kept.  A two-layer probe out of 36 is otherwise invisible until a scoped
    term is refused, so the fit (and serve's startup roster) says so.
    """
    kept_set = set(kept)
    dropped = [layer for layer in evaluated if layer not in kept_set]
    if not dropped or not kept_set:
        return None
    return (
        f"DLS kept {len(kept_set)} of {len(evaluated)} layers of '{name}' "
        f"({format_layer_indices(kept_set)}); at {format_layer_indices(dropped)} "
        f"its nodes sit on one side of the neutral mean on every axis"
    )


def dls_fit_note(
    name: str, evaluated: Sequence[int], layer_subs: Mapping[int, "LayerSubspace"],
) -> str | None:
    """The fit-time DLS narration of a flat fit's host-side layers.

    Besides the dropped layers (:func:`dls_drop_note`) it names the all-fail
    fallback: when no kept axis straddles the neutral mean (its neutral-
    anchored node coords never change sign), every layer survived only
    because nothing passed.
    """
    straddles = any(
        bool(((coords.amin(dim=0) < 0) & (coords.amax(dim=0) > 0)).any())
        for coords in (sub.node_coords for sub in layer_subs.values())
        if coords is not None and coords.numel()
    )
    if layer_subs and not straddles:
        return (
            f"DLS: at no layer of '{name}' do its nodes sit on both sides of "
            f"the neutral mean; all {len(layer_subs)} layers kept, so the axis "
            f"is degenerate on this model"
        )
    return dls_drop_note(name, sorted(layer_subs), evaluated)


def dls_load_note(name: str, manifold: "Manifold") -> str | None:
    """:func:`dls_drop_note` for a loaded fit, read from its sidecar metadata
    (``node_spread_per_layer`` keeps the pre-DLS roster); no tensor is read."""
    spread = manifold.metadata.get("node_spread_per_layer")
    if not isinstance(spread, Mapping):
        return None
    return dls_drop_note(
        name, sorted(manifold.layers), sorted(int(layer) for layer in spread),
    )


class ManifoldExtractionPipeline:
    """Fit a steering manifold for the handle's model from a manifold folder.

    Feature space: ``sae=None`` fits on residual-stream centroids.
    ``sae="<release>"`` (or a backend) reconstructs each centroid through the
    SAE before the fit and restricts the manifold to the SAE's covered layers.
    Either way the fitted :class:`~drowse.geometry.subspace.LayerSubspace` is
    model-space, so the steering hook never touches the SAE.
    """

    __slots__ = ("_events", "_handle")

    def __init__(self, model_handle: ModelHandle, events: EventBus) -> None:
        self._handle = model_handle
        self._events = events

    def fit(
        self,
        folder: str | Path,
        *,
        sae: str | SaeBackend | None = None,
        sae_revision: str | None = None,
        layer_indices: "Sequence[int] | str | None" = None,
        fit_mode: str | None = None,
        hyperparams: Mapping[str, object] | None = None,
        force: bool = False,
        on_progress: Callable[[str], None] | None = None,
        emit_event: bool = True,
        dls: bool = True,
    ) -> "Manifold":
        """Fit (or load the current fit of) ``folder`` for the handle's model.

        A published tensor whose sidecar matches every fit input short-circuits
        the forward passes; ``force=True`` bypasses it and re-pools the selected
        layers (the discover analogue of ``manifold extract -f``).  The lock is
        target-scoped, so two model/variant targets in one folder compute
        concurrently and readers keep the prior artifact; the folder lock is
        held only for the authoring snapshot and the final compare-and-swap.

        ``emit_event=False`` suppresses ``ManifoldExtracted`` for a caller that
        emits its own enriched event (the session's vector path).  ``dls=False``
        keeps every flat-fit axis instead of pruning to the ones whose node
        projections straddle the neutral baseline; curved fits never run DLS.
        """
        if sae_revision is not None and sae is None:
            raise RequestError("sae_revision requires an SAE release")
        progress = on_progress or (lambda _message: None)
        started = time.perf_counter()
        folder = Path(folder)
        release = sae if isinstance(sae, str) else (
            sae.release if sae is not None else None
        )
        target = folder / tensor_filename(self._handle.model_id, release=release)
        with fit_target_lock(folder, target):
            snapshot = take_authoring_snapshot(
                folder, target, fit_mode=fit_mode, hyperparams=hyperparams,
                default_prompts=_default_prompts,
            )
            return self._fit_snapshot(
                snapshot, target, sae=sae, sae_revision=sae_revision,
                layer_indices=layer_indices, force=force, progress=progress,
                emit_event=emit_event, dls=dls, started=started,
            )

    def _fit_snapshot(
        self,
        snapshot: AuthoringSnapshot,
        target: Path,
        *,
        sae: str | SaeBackend | None,
        sae_revision: str | None,
        layer_indices: "Sequence[int] | str | None",
        force: bool,
        progress: Callable[[str], None],
        emit_event: bool,
        dls: bool,
        started: float,
    ) -> "Manifold":
        """Everything after the authoring snapshot, under the target lock."""
        folder = target.parent
        inputs = self._fit_inputs(
            snapshot, target, sae=sae, sae_revision=sae_revision,
            layer_indices=layer_indices,
        )
        if not force:
            cached = load_published_fit(folder, target, inputs.accepts)
            if cached is not None:
                assert_authoring_revision(
                    folder, target, snapshot.revision, _default_prompts,
                )
                progress(f"Loaded cached manifold '{inputs.manifold.name}'.")
                if emit_event:
                    self._events.emit(ManifoldExtracted(
                        name=inputs.manifold.name, manifold=cached,
                        metadata=dict(cached.metadata),
                    ))
                return cached

        fit_layers = self._fit_layers(inputs)
        self._require_neutral_baseline(inputs.manifold.name, fit_layers)
        captured = self._capture(inputs, fit_layers, force=force, progress=progress)
        try:
            manifold, metadata = self._fit_geometry(
                inputs, captured, fit_layers, dls=dls, progress=progress,
            )
        finally:
            captured.close()
        publish_fit_if_current(
            folder, expected_revision=snapshot.revision, manifold=manifold,
            tensor_path=target, metadata=metadata,
            default_prompts=_default_prompts,
        )
        manifold.metadata.update(metadata)
        if emit_event:
            self._events.emit(ManifoldExtracted(
                name=manifold.name, manifold=manifold, metadata=metadata,
            ))
        progress(f"Fit complete in {time.perf_counter() - started:.1f}s.")
        return manifold

    # -- stage 1: inputs -----------------------------------------------------

    def _fit_inputs(
        self,
        snapshot: AuthoringSnapshot,
        tensor_path: Path,
        *,
        sae: str | SaeBackend | None,
        sae_revision: str | None,
        layer_indices: "Sequence[int] | str | None",
    ) -> FitInputs:
        handle = self._handle
        model = handle.model
        model_fingerprint = loaded_model_fingerprint(model, handle.model_id)
        # A string release resolves through SAELens metadata before a hit is
        # accepted (transform identity is part of the key); the backend stays
        # one-layer lazy, so a valid hit loads no SAE weights.
        backend: SaeBackend | None
        if isinstance(sae, str):
            from drowse.sae.backend import load_sae_backend

            backend = load_sae_backend(
                sae, revision=sae_revision, model_id=handle.model_id,
                device=handle.device,
            )
            key_revision = sae_revision
        else:
            backend = sae
            key_revision = sae.revision if sae is not None else None
        identity = prepare_manifold_capture_identity(
            handle, snapshot.manifold, model_fingerprint,
            node_groups=snapshot.node_groups,
            baseline_prompts=snapshot.baseline_prompts,
        )
        if backend is not None and any(r is not None for r in identity.node_roles):
            raise RequestError(
                "SAE-backed and role-baselined manifold fits are mutually exclusive"
            )
        source_fp = getattr(
            getattr(model, "_orig_mod", model), "_drowse_source_fingerprint", None,
        )
        return FitInputs(
            snapshot=snapshot,
            identity=identity,
            tensor_path=tensor_path,
            model_fingerprint=model_fingerprint,
            model_source_fingerprint=(
                source_fp if isinstance(source_fp, str) and source_fp else None
            ),
            requested_layers=resolve_model_layers(
                layer_indices, len(handle.layers),
            ),
            layer_scope_explicit=layer_indices is not None,
            sae_backend=backend,
            sae_revision=key_revision,
        )

    def _fit_layers(self, inputs: FitInputs) -> list[int]:
        """The layers to fit — validated against SAE coverage before any capture."""
        backend = inputs.sae_backend
        if backend is None:
            return inputs.requested_layers
        from drowse.errors import SaeCoverageError

        covered = set(backend.layers) & set(range(len(self._handle.layers)))
        if inputs.layer_scope_explicit:
            missing = sorted(set(inputs.requested_layers) - covered)
            if missing:
                raise SaeCoverageError(
                    f"SAE release {backend.release!r} does not cover "
                    f"requested layers {missing}"
                )
            return inputs.requested_layers
        if not covered:
            raise SaeCoverageError(
                f"SAE release {backend.release!r} covers no layers "
                f"of {self._handle.model_id}"
            )
        return sorted(covered)

    def _require_neutral_baseline(self, name: str, fit_layers: list[int]) -> None:
        """Gate the mandatory whitener + neutral means before the model pass."""
        from drowse.errors import WhitenerError

        whitener = self._handle.whitener
        if whitener is None or not whitener.covers_all(fit_layers):
            raise WhitenerError(
                f"manifold {name!r}: the Mahalanobis whitener must cover "
                f"every fit layer (regenerate the neutral activation cache "
                f"for {self._handle.model_id!r})"
            )
        missing = sorted(set(fit_layers) - set(self._handle.layer_means))
        if missing:
            raise WhitenerError(
                f"manifold {name!r}: neutral layer means must cover every "
                f"fit layer (missing {missing})"
            )

    # -- stage 2: capture ----------------------------------------------------

    def _capture(
        self,
        inputs: FitInputs,
        fit_layers: list[int],
        *,
        force: bool,
        progress: Callable[[str], None],
    ) -> _Captured:
        """Cached centroids (+ rows) for every fit layer, topping up misses.

        Response rows are retained only when the fit may come out curved and
        raw.  A pinned-curved fit captures and persists missing rows up front,
        sharing the centroid pass; ``auto`` spools rows only alongside missing
        centroids and leaves persistence and any gap to :meth:`_curved_rows`,
        so a fit that resolves flat never writes its speculative spool.
        ``force`` treats the selected layers as misses.
        """
        ident = inputs.identity
        mode = inputs.manifold.fit_mode
        cache = CaptureCache(
            self._handle.model_id, ident.capture_sha256, ident.node_sizes,
        )
        retain_rows = inputs.sae_backend is None and mode in _ROW_CONSUMING_MODES
        with cache.capturing():
            stacks = {} if force else cache.load_centroids(fit_layers)
            rows = (
                cache.load_rows(sorted(stacks))
                if retain_rows and not force else None
            )
            durable_rows = set(rows.layer_indices) if rows is not None else set()
            needed = set(fit_layers) - set(stacks)
            if retain_rows and mode != "auto":
                needed |= set(fit_layers) - durable_rows
            if needed:
                fresh, new_rows = self._run_capture(
                    ident, sorted(needed), retain_rows=retain_rows,
                    progress=progress,
                )
                stacks.update(fresh)
                rows = _union_rows(rows, new_rows)
                try:
                    cache.save_centroids(fresh)
                    if new_rows is not None and mode != "auto":
                        cache.save_rows(new_rows, new_rows.layer_indices)
                        durable_rows.update(new_rows.layer_indices)
                except (OSError, RuntimeError, ValueError) as exc:
                    # The capture is resident and valid; a cache write failure
                    # costs the next fit a recapture, never this fit.
                    progress(f"Activation capture cache write skipped: {exc}")
            elif fit_layers:
                progress("Reusing token-exact manifold activation capture cache...")
        try:
            cache.prune()
        except OSError as exc:
            progress(f"Activation capture cache prune skipped: {exc}")
        return _Captured(cache, stacks, rows, durable_rows)

    def _run_capture(
        self,
        ident: CaptureIdentity,
        layers: list[int],
        *,
        retain_rows: bool,
        progress: Callable[[str], None],
    ) -> tuple[dict[int, torch.Tensor], "ActivationRowStore | None"]:
        """One fit-wide batched model pass over every node row."""
        from drowse.fit.capture import _ReusablePooledCapture
        from drowse.fit.node_stats import compute_manifold_node_stats

        handle = self._handle
        started = time.perf_counter()
        n_rows = sum(ident.node_sizes)
        progress(
            f"Pooling {len(ident.node_groups)} nodes in fit-wide batches "
            f"({n_rows} responses, layers {layers})..."
        )
        with _ReusablePooledCapture(handle.model, handle.layers, layers) as context:
            centroids, rows = compute_manifold_node_stats(
                handle.model, handle.tokenizer, handle.layers, handle.device,
                ident.node_groups, ident.baseline_prompts,
                roles=ident.node_roles, model_type=ident.model_type,
                layer_indices=layers, retain_rows=retain_rows,
                prepared_rows=ident.prepared_rows,
                capture_context=context,
            )
        fresh = {
            idx: centroids.pop(idx).to(torch.float32).contiguous()
            for idx in layers
        }
        progress(
            f"Captured {n_rows} rows across {len(layers)} layers in "
            f"{time.perf_counter() - started:.1f}s."
        )
        return fresh, rows

    def _curved_rows(
        self,
        inputs: FitInputs,
        captured: _Captured,
        layers: list[int],
        progress: Callable[[str], None],
    ) -> "ActivationRowStore":
        """Rows for every curved layer, recapturing any gap; persist new rows."""
        with captured.cache.capturing():
            have = set(captured.rows.layer_indices) if captured.rows else set()
            missing = sorted(set(layers) - have)
            if missing:
                _centroids, extra = self._run_capture(
                    inputs.identity, missing, retain_rows=True, progress=progress,
                )
                captured.rows = _union_rows(captured.rows, extra)
            rows = captured.rows
            if rows is None:
                raise RuntimeError("curved raw manifold fit has no activation rows")
            fresh = sorted(set(rows.layer_indices) - captured.durable_rows)
            try:
                captured.cache.save_rows(rows, fresh)
                captured.durable_rows.update(fresh)
            except (OSError, RuntimeError, ValueError) as exc:
                progress(f"Activation-row cache write skipped: {exc}")
        return rows

    # -- stage 3: geometry ---------------------------------------------------

    def _fit_geometry(
        self,
        inputs: FitInputs,
        captured: _Captured,
        fit_layers: list[int],
        *,
        dls: bool,
        progress: Callable[[str], None],
    ) -> tuple["Manifold", dict[str, Any]]:
        """Run drowse-core's geometry stage over the pooled centroids.

        A 1-node ``pca`` folder is the concept against the neutral baseline
        (``concept − ν`` folded into a one-pole ray: no discover coords, no
        DLS).  K ≥ 2 nodes run whitened geometry → topology → per-layer
        subspaces (flat: whitened/Fisher affine + DLS + a neutral-centered
        layout; curved: a neutral-anchored RBF surface, its σ-field over the
        retained rows for raw fits, and the neutral origin).  Python keeps
        the SAE round trip, the row recapture, and the sidecar provenance.
        """
        from drowse.geometry.coreconv import manifold_from_core, np32

        mf = inputs.manifold
        handle = self._handle
        backend = inputs.sae_backend
        identity = inputs.identity
        n_nodes = len(identity.node_groups)
        monopolar = mf.fit_mode == "pca" and n_nodes == 1
        plan = _geometry_plan(mf)

        # Per-layer (K, D) fp32 centroid stacks, SAE-reconstructed when a
        # backend is set — one layer at a time, so no raw roster outlives its
        # decoded replacement.  drowse-core takes the request's stacks and
        # releases them before the row pass; no alias stays here.
        stacks = captured.take_stacks()
        core_stacks: dict[int, Any] = {}
        for idx in fit_layers:
            stack = stacks.pop(idx)
            if backend is not None:
                stack = _sae_reconstruct(backend, idx, stack, handle.device)
            core_stacks[idx] = np32(stack.reshape(n_nodes, -1))
            del stack
        stacks.clear()
        request: dict[str, Any] = {
            **plan.knobs,
            "name": mf.name,
            "stacks": core_stacks,
            "layer_means": {
                idx: np32(handle.layer_means[idx].reshape(-1)) for idx in fit_layers
            },
            "dls": dls,
            "node_labels": [label for label, _ in identity.node_groups],
            "node_roles": list(identity.node_roles),
            "node_kinds": list(identity.node_kinds),
            "feature_space": inputs.feature_space,
        }
        del core_stacks
        rows = (
            _SigmaRows(self, inputs, captured, progress)
            if backend is None and not monopolar else None
        )
        out = _core.fit_geometry(
            request, handle.whitener.core, rows=rows, progress=progress,
        )
        manifold = manifold_from_core(out["manifold"])

        if monopolar:
            metadata = inputs.base_metadata(
                method=(
                    "manifold_monopolar_sae" if backend is not None
                    else "manifold_monopolar"
                ),
                fitted_layers=list(fit_layers),
            )
            metadata.update({
                "fit_mode": mf.fit_mode,
                "hyperparams": dict(mf.hyperparams),
                "diagnostics": {},
            })
            return manifold, metadata

        effective = out["effective_fit_mode"]
        if effective == "pca" and dls:
            note = dls_fit_note(mf.name, fit_layers, manifold.layers)
            if note is not None:
                progress(note)
        # ``save_manifold`` derives ``fitted_layers`` from the tensor roster;
        # ``node_spread_per_layer`` keeps the complete evaluated roster, so
        # DLS-pruned layers stay distinguishable from never-fitted ones.
        metadata = inputs.base_metadata(
            method=_fit_method(mf.fit_mode, backend is not None),
            fitted_layers=sorted(manifold.layers),
        )
        # Diagnostic layer profile: the whitened between-node spread
        # ``tr(G_L)`` — surfaced by `manifold show`, consumed by nothing.
        metadata["node_spread_per_layer"] = {
            str(idx): float(out["node_spread"][idx]) for idx in fit_layers
        }
        if out["rbf_smoothing"]:
            # Penalized-RBF provenance (GCV λ + effective dof per layer).
            metadata["rbf_smoothing_per_layer"] = {
                str(idx): dict(info) for idx, info in out["rbf_smoothing"].items()
            }
        if out["sigma_field"]:
            # σ-field summary per layer; the σ-RBF tensors ride the safetensors.
            metadata["sigma_field_per_layer"] = {
                str(idx): dict(info) for idx, info in out["sigma_field"].items()
            }
        diagnostics = out["diagnostics"]
        if mf.fit_mode == "auto":
            metadata["fit_mode"] = "auto"
            metadata["resolved_fit_mode"] = effective
            metadata["hyperparams"] = plan.hyperparams
            metadata["topology_winner"] = out["topology_winner"]
            metadata["topology_candidates"] = [
                {
                    "name": name,
                    "fit_mode": fit_mode,
                    "intrinsic_dim": int(dim),
                    "score": float(score) if math.isfinite(score) else None,
                    "viable": bool(viable),
                    "reason": reason,
                }
                for name, fit_mode, dim, score, viable, reason in out["topology_candidates"]
            ]
            # The winner's coordinate diagnostics, so the inspector renders
            # the same bars a pinned pca/spectral fit does.
            if diagnostics is not None:
                metadata["diagnostics"] = _diagnostics_to_dict(diagnostics)
        elif mf.fit_mode != "authored":
            # Record what we ran with: the hyperparams with derived defaults
            # filled in (spectral's resolved ``k_nn`` / ``bandwidth``).
            hyperparams = dict(plan.hyperparams)
            if diagnostics["kind"] == "spectral":
                hyperparams["k_nn"] = int(diagnostics["k_nn"])
                hyperparams["bandwidth"] = float(diagnostics["bandwidth"])
            metadata["fit_mode"] = mf.fit_mode
            metadata["hyperparams"] = hyperparams
            metadata["diagnostics"] = _diagnostics_to_dict(diagnostics)
        return manifold, metadata
