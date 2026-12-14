"""Selector grammar used by manifold and subspace subcommands.

Kinds:
    name      : single concept; optionally scoped by namespace (Selector.namespace)
    tag       : concepts whose manifold.json tags contain this value
    namespace : all concepts under this namespace
    model     : resource scope (restrict operation to tensors for this model)
    all       : everything

Special alias: "default" -> namespace/default.

This module lives in ``store`` because both the lifecycle layer and the
session need the grammar; importing it from ``cli`` would invert the layer
dependency.  CLI runners parse argv with :func:`parse` and pass the resulting
:class:`Selector` instances down.

The bare-atom ladder (:func:`resolve_bare_atom` and its tiers) is
drowse-core's (``crates/drowse-core/src/selectors.rs``, shared with
drowse.ai); this module walks the manifold tree, hands the core a
:class:`drowse._core.SelectorIndex`, and keeps the result types.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from drowse import _core
from drowse._shadow import shadowed
from drowse.errors import RequestError
from drowse.base.integrity import NAME_REGEX
from drowse.base.paths import VARIANT_SUFFIX_RE, manifolds_dir


class SelectorError(RequestError):
    """Raised when a selector string cannot be parsed."""


class AmbiguousSelectorError(SelectorError):
    """Raised when a bare name matches multiple namespaces."""

    def user_message(self) -> tuple[int, str]:
        msg = str(self) or self.__class__.__name__
        # Suffix the canonical disambiguation tip — keeps the original
        # message (which already lists the colliding namespaces) but
        # nudges the user toward the fix.
        if "namespace/name" not in msg:
            msg = f"{msg} (disambiguate with namespace/name)"
        return (400, msg)


@dataclass
class Selector:
    kind: str          # "name" | "tag" | "namespace" | "model" | "all"
    value: Optional[str]
    namespace: Optional[str] = None  # only meaningful when kind == "name"


@dataclass
class ResolvedConcept:
    """An installed concept — a fitted/authored manifold (4.0).

    ``folder`` is the manifold folder (``~/.drowse/manifolds/<ns>/<name>/``);
    ``tags`` carries the manifold's category tags for ``tag:`` selectors.
    """
    namespace: str
    name: str
    folder: Path
    tags: list[str]


_VALID_PREFIXES = {"tag", "namespace", "model"}


def parse(raw: str) -> Selector:
    if raw == "all":
        return Selector(kind="all", value=None)
    if raw == "default":
        return Selector(kind="namespace", value="default")

    if ":" in raw:
        prefix, rest = raw.split(":", 1)
        if prefix in _VALID_PREFIXES:
            if not rest:
                raise SelectorError(f"empty value after '{prefix}:' in '{raw}'")
            return Selector(kind=prefix, value=rest)
        # Otherwise it's a name-with-variant; validate the variant and strip it.
        if not VARIANT_SUFFIX_RE.match(rest):
            raise SelectorError(f"unknown variant '{rest}' in '{raw}'")
        # Fall through to name validation with the variant stripped.
        raw = prefix

    if "/" in raw:
        ns, name = raw.split("/", 1)
        if not NAME_REGEX.match(name):
            raise SelectorError(f"invalid concept name '{name}' in '{raw}'")
        if not NAME_REGEX.match(ns):
            raise SelectorError(f"invalid namespace '{ns}' in '{raw}'")
        return Selector(kind="name", value=name, namespace=ns)

    if not NAME_REGEX.match(raw):
        raise SelectorError(f"invalid concept name '{raw}'")
    return Selector(kind="name", value=raw)


#: One installed manifold as the core indexes it:
#: ``(namespace, name, fit_mode, node_labels)``.
ManifoldEntry = tuple[str, str, str, list[str]]


@dataclass(frozen=True)
class _ManifoldIndex:
    """The selector views, all projected from a single tree walk.

    ``concepts`` is every installed manifold as a :class:`ResolvedConcept`;
    ``entries`` the same manifolds as the core reads them, and ``core`` the
    :class:`drowse._core.SelectorIndex` built from them, which answers the
    label and composite-name tiers.
    """

    concepts: list[ResolvedConcept]
    entries: list[ManifoldEntry]
    core: _core.SelectorIndex


# One memoized walk per manifolds root.  Walking opens and parses every
# ``manifold.json``, and a single compound steering expression hits every
# view, so the walk runs once and the views are projected from it.  The memo
# is keyed on a stat fingerprint of the tree, so a manifold created, installed,
# fitted, or removed by *another process* (a CLI run beside ``drowse serve``)
# is seen on the next resolve.  In-process mutators still call
# :func:`invalidate`, which covers changes inside one timestamp tick.
_index_cache: dict[Path, tuple[tuple[Any, ...], _ManifoldIndex]] = {}


def _tree_fingerprint(root: Path) -> tuple[Any, ...]:
    """Cheap identity of everything the index walk reads.

    The namespace / folder listings plus, per manifold, the ``manifold.json``
    inode + mtime (atomic replaces change the inode) and the ``nodes/``
    directory mtime (a completing corpus file makes a folder discoverable).
    About three ``stat`` calls per installed manifold.
    """
    def stamp(path: str) -> tuple[int, int] | None:
        try:
            st = os.stat(path)
        except OSError:
            return None
        return (st.st_ino, st.st_mtime_ns)

    try:
        namespaces = sorted(
            (entry.name, entry.path) for entry in os.scandir(root)
            if entry.is_dir() and NAME_REGEX.match(entry.name)
        )
    except OSError:
        return ()
    parts: list[Any] = []
    for ns_name, ns_path in namespaces:
        try:
            folders = sorted(
                (entry.name, entry.path) for entry in os.scandir(ns_path)
                if entry.is_dir() and NAME_REGEX.match(entry.name)
            )
        except OSError:
            continue
        for name, path in folders:
            parts.append((
                ns_name, name,
                stamp(os.path.join(path, "manifold.json")),
                stamp(os.path.join(path, "nodes")),
            ))
    return tuple(parts)


def _manifold_index() -> _ManifoldIndex:
    """Walk ``manifolds_dir()`` once per tree state and project the three views."""
    root = manifolds_dir()
    fingerprint = _tree_fingerprint(root)
    cached = _index_cache.get(root)
    if cached is not None and cached[0] == fingerprint:
        return cached[1]
    # ``manifold_authoring`` calls :func:`invalidate` from its mutators, so the
    # walk is imported at call time.
    from drowse.store.manifold_authoring import iter_manifold_folders

    folders = list(iter_manifold_folders())

    concepts = [
        ResolvedConcept(
            namespace=ns, name=mf.name, folder=mf.folder, tags=list(mf.tags or []),
        )
        for ns, mf in folders
    ]
    entries: list[ManifoldEntry] = [
        (ns, mf.name, mf.fit_mode, list(mf.node_labels)) for ns, mf in folders
    ]
    index = _ManifoldIndex(
        concepts=concepts, entries=entries, core=_core.SelectorIndex(entries),
    )
    _index_cache[root] = (fingerprint, index)
    return index


def selector_index() -> _core.SelectorIndex:
    """The core's view of the installed manifolds (memoized like every view)."""
    return _manifold_index().core


def invalidate() -> None:
    """Drop the memoized manifold walk.

    Every io mutator that can change the installed roster calls this itself
    (authoring, lifecycle, install/pull, bundled materialization), so callers
    carry no invalidation duty.
    """
    _index_cache.clear()


def all_concepts() -> list[ResolvedConcept]:
    """Every installed concept — i.e. every installed manifold (4.0).

    Concepts and steering manifolds are the same artifact now, so this reads
    the memoized ``manifolds_dir()`` walk (:func:`_manifold_index`, which goes
    through :func:`~drowse.store.manifold_authoring.iter_manifold_folders` and already
    skips malformed folders).
    """
    return _manifold_index().concepts


def resolve(selector: Selector) -> list[ResolvedConcept]:
    concepts = all_concepts()

    if selector.kind == "all":
        return concepts

    if selector.kind == "namespace":
        return [c for c in concepts if c.namespace == selector.value]

    if selector.kind == "tag":
        return [c for c in concepts if selector.value in c.tags]

    if selector.kind == "model":
        # ``model:X`` matches any concept (manifold) with a fitted tensor for X,
        # regardless of variant — raw or SAE.
        # parse() guarantees selector.value is non-None for kind="model".
        assert selector.value is not None
        from drowse.base.paths import parse_tensor_filename, safe_model_id
        sid = safe_model_id(selector.value)

        def _has_tensor(folder: Path) -> bool:
            for p in folder.glob("*.safetensors"):
                parsed = parse_tensor_filename(p.name)
                if parsed is not None and parsed[0] == sid:
                    return True
            return False

        return [c for c in concepts if _has_tensor(c.folder)]

    if selector.kind == "name":
        matches = [
            c for c in concepts
            if c.name == selector.value
            and (selector.namespace is None or c.namespace == selector.namespace)
        ]
        if len(matches) > 1 and selector.namespace is None:
            qualified = ", ".join(f"{c.namespace}/{c.name}" for c in matches)
            raise AmbiguousSelectorError(
                f"ambiguous concept '{selector.value}': matches {qualified}. "
                f"Specify with a namespace."
            )
        return matches

    raise SelectorError(f"unknown selector kind: {selector.kind}")


@shadowed("legacy_selectors.canonicalize_atom")
def canonicalize_atom(raw: str) -> tuple[str, str]:
    """Peel a ``:variant`` suffix and canonicalize a concept reference.

    Grammar: ``<name_part>[":"<variant>]`` where ``<variant>`` is ``raw``
    (the default when no suffix is present), ``sae`` (unique SAE variant),
    ``sae-<release>``, ``role``, ``role-<id>``, or ``from``/``from-<src>``.
    Returns ``(canonical, variant)`` — the canonicalized slug and the parsed
    variant.  Bipolar-pole alias resolution lives in the **manifold** tier (a
    bipolar concept is a 2-node ``pca`` manifold), so a bare pole resolves
    through the label tier of :func:`resolve_bare_atom` as an affine ``%``
    push; only the slug + variant peel remains here.

    Raises:
        SelectorError: when the ``:variant`` suffix doesn't match
            ``VARIANT_SUFFIX_RE``.
    """
    return _core.canonicalize_atom(raw)


@dataclass(frozen=True)
class ResolvedManifoldLabel:
    """A unique match for :func:`resolve_manifold_label`.

    Carries both the manifold's namespace-qualified name (the form a
    grammar ``%`` term consumes) and the bare label so the synthesized
    term reads naturally:  ``<manifold_key>%<label>``.
    """

    namespace: str
    manifold_name: str
    label: str

    @property
    def manifold_key(self) -> str:
        """``<ns>/<name>`` — the form the grammar uses to reference the manifold."""
        return f"{self.namespace}/{self.manifold_name}"


@shadowed("legacy_selectors.resolve_manifold_label")
def resolve_manifold_label(
    label: str, *, namespace: Optional[str] = None,
) -> Optional[ResolvedManifoldLabel]:
    """Resolve a bare label to (namespace, manifold, label) — or ``None``.

    Tier 1 of :func:`resolve_bare_atom`: the installed manifold (inside
    ``namespace`` when set) whose ``node_labels`` contains ``label``.  ``None``
    when nothing matches (the caller falls through to other tiers), and
    :class:`AmbiguousSelectorError` when several manifolds carry a node by
    that label.  The bare-pole/label collapse (a bipolar concept *is* a
    2-node manifold) lets ``persona`` (a manifold node) and ``angry`` (a
    bipolar pole) resolve through this one surface; a hit routes to a
    ``<manifold>%<label>`` :class:`~drowse.steering.grammar.ManifoldTerm`.

    The lookup is a folder scan, not a fitted-tensor check: a persona
    manifold authored on disk but never fitted still surfaces here.
    """
    hit = _core.resolve_manifold_label(selector_index(), label, namespace)
    return None if hit is None else ResolvedManifoldLabel(*hit)


@dataclass(frozen=True)
class ResolvedManifoldName:
    """A unique match for :func:`resolve_manifold_name`.

    A 2-node ``pca`` manifold reads as a steering vector: its bare *name*
    (the composite ``happy.sad``) resolves to ``pole_label`` = node 0, the
    ``orient_to=0`` (+) pole, so ``0.5 happy.sad`` steers toward ``happy``
    exactly as the bipolar vector did pre-4.0.
    """

    namespace: str
    manifold_name: str
    pole_label: str

    @property
    def manifold_key(self) -> str:
        """``<ns>/<name>`` — the form the grammar uses to reference the manifold."""
        return f"{self.namespace}/{self.manifold_name}"


@shadowed("legacy_selectors.resolve_manifold_name")
def resolve_manifold_name(
    name: str, *, namespace: Optional[str] = None,
) -> Optional[ResolvedManifoldName]:
    """Resolve a 2-node ``pca`` manifold *name* to its node-0 (+) pole.

    The vector-composite read path: ``happy.sad`` (the manifold name, which
    contains a ``.`` and so skips the bare-label tier) resolves to the
    ``happy`` pole.  Returns ``None`` on a miss (the caller falls through to
    other tiers), and raises :class:`AmbiguousSelectorError` when the same
    name lives in two namespaces and none was specified.
    """
    hit = _core.resolve_manifold_name(selector_index(), name, namespace)
    return None if hit is None else ResolvedManifoldName(*hit)


@dataclass(frozen=True)
class ResolvedBareAtom:
    """The outcome of :func:`resolve_bare_atom` — the bare-atom tier ladder.

    Exactly one of ``manifold`` / ``manifold_name`` / ``pole`` is set,
    discriminated by ``kind``:

    - ``"label"``: a manifold node-label hit — ``manifold`` is the
      :class:`ResolvedManifoldLabel` (the caller synthesizes a label-form
      ``<manifold>%<label>`` ``ManifoldTerm``).
    - ``"name"``: a 2-node ``pca`` manifold *name* hit — ``manifold_name`` is
      the :class:`ResolvedManifoldName` (the caller synthesizes a ``%``
      push to node 0, the ``orient_to=0`` + pole).
    - ``"pole"``: neither manifold tier matched — ``pole`` is the
      ``(canonical_slug, variant)`` pair from :func:`canonicalize_atom`, a
      plain vector concept.
    """

    kind: str  # "label" | "name" | "pole"
    manifold: Optional[ResolvedManifoldLabel] = None
    manifold_name: Optional[ResolvedManifoldName] = None
    pole: Optional[tuple[str, str]] = None


@shadowed("legacy_selectors.resolve_bare_atom")
def resolve_bare_atom(
    concept: str,
    *,
    namespace: Optional[str] = None,
    typed_namespace: Optional[str] = None,
    variant: str = "raw",
) -> ResolvedBareAtom:
    """Resolve a bare atom through the whole bare-atom tier ladder.

    The ladder is drowse-core's (``selectors::resolve_bare_atom``), the one
    the steering grammar runs for every bare atom.  In order:

    1. **manifold-label tier** (:func:`resolve_manifold_label`) — when the atom is a
       plain bare slug (``variant == "raw"``, no user-typed namespace, no
       bipolar ``.``), a hit on a manifold's node label routes to a label-form
       ``%`` push.  Cross-*manifold* label collisions raise
       :class:`AmbiguousSelectorError` here.
    2. **composite-name tier** (:func:`resolve_manifold_name`) — when
       ``variant == "raw"``, a name that *is* a 2-node ``pca`` manifold
       (``formal.casual`` — the ``.`` skips tier 1) routes to its node-0 (+)
       pole.  Scoped by the user-typed namespace when present, else
       ``namespace``.
    3. **pole canonicalization** (:func:`canonicalize_atom`) — neither manifold
       tier matched, so the atom is a plain vector concept: peel the
       ``:variant`` suffix + canonicalize the slug.

    ``namespace`` is the default (expression-level) namespace scope;
    ``typed_namespace`` is the namespace the user explicitly typed on the atom
    (``None`` for a bare reference).  The manifold tiers read the memoized
    index, which already skips malformed folders, and the index is read only
    when a manifold tier runs.

    Raises:
        AmbiguousSelectorError: a cross-namespace / cross-manifold collision in
            either manifold tier.
        SelectorError: an unknown ``:variant`` suffix (from tier 3).
    """
    hit = _core.resolve_bare_atom(
        concept, namespace, typed_namespace, variant, selector_index,
    )
    if hit[0] == "label":
        return ResolvedBareAtom(kind="label", manifold=ResolvedManifoldLabel(*hit[1:]))
    if hit[0] == "name":
        return ResolvedBareAtom(kind="name", manifold_name=ResolvedManifoldName(*hit[1:]))
    return ResolvedBareAtom(kind="pole", pole=(hit[1], hit[2]))
