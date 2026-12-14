"""Pre-core bare-atom ladder from ``drowse.store.selectors`` (shadow mode only).

Reads the same memoized walk (its ``entries``), so shadowing adds no walk.
"""
from __future__ import annotations

from typing import Optional

from drowse.base.paths import VARIANT_SUFFIX_RE
from drowse.naming import canonical_concept_name
from drowse.store.selectors import (
    AmbiguousSelectorError,
    ResolvedBareAtom,
    ResolvedManifoldLabel,
    ResolvedManifoldName,
    SelectorError,
    _manifold_index,
)


def _labels() -> list[ResolvedManifoldLabel]:
    return [
        ResolvedManifoldLabel(namespace=ns, manifold_name=name, label=label)
        for ns, name, _mode, labels in _manifold_index().entries
        for label in labels
    ]


def _names() -> list[ResolvedManifoldName]:
    return [
        ResolvedManifoldName(namespace=ns, manifold_name=name, pole_label=labels[0])
        for ns, name, mode, labels in _manifold_index().entries
        if mode == "pca" and len(labels) == 2
    ]


def canonicalize_atom(raw: str) -> tuple[str, str]:
    variant = "raw"
    if ":" in raw:
        name_part, maybe_variant = raw.rsplit(":", 1)
        if VARIANT_SUFFIX_RE.match(maybe_variant):
            variant = maybe_variant
            raw = name_part
        else:
            raise SelectorError(f"unknown variant '{maybe_variant}' in '{raw}'")
    return canonical_concept_name(raw), variant


def resolve_manifold_label(
    label: str, *, namespace: Optional[str] = None,
) -> Optional[ResolvedManifoldLabel]:
    matches = [
        m for m in _labels()
        if m.label == label and (namespace is None or m.namespace == namespace)
    ]
    if not matches:
        return None
    if len(matches) > 1:
        qualified = ", ".join(f"{m.manifold_key} (label '{m.label}')" for m in matches)
        raise AmbiguousSelectorError(
            f"ambiguous manifold label '{label}': matches {qualified}. "
            f"Specify the manifold explicitly as <ns>/<name>%{label}."
        )
    return matches[0]


def resolve_manifold_name(
    name: str, *, namespace: Optional[str] = None,
) -> Optional[ResolvedManifoldName]:
    matches = [
        m for m in _names()
        if m.manifold_name == name and (namespace is None or m.namespace == namespace)
    ]
    if not matches:
        return None
    if len(matches) > 1:
        qualified = ", ".join(m.manifold_key for m in matches)
        raise AmbiguousSelectorError(
            f"ambiguous manifold name '{name}': matches {qualified}. "
            f"Specify the namespace as <ns>/{name}."
        )
    return matches[0]


def resolve_bare_atom(
    concept: str,
    *,
    namespace: Optional[str] = None,
    typed_namespace: Optional[str] = None,
    variant: str = "raw",
) -> ResolvedBareAtom:
    if variant == "raw" and typed_namespace is None and "." not in concept:
        label_hit = resolve_manifold_label(concept, namespace=namespace)
        if label_hit is not None:
            return ResolvedBareAtom(kind="label", manifold=label_hit)
    if variant == "raw":
        name_hit = resolve_manifold_name(concept, namespace=typed_namespace or namespace)
        if name_hit is not None:
            return ResolvedBareAtom(kind="name", manifold_name=name_hit)
    raw = concept if variant == "raw" else f"{concept}:{variant}"
    return ResolvedBareAtom(kind="pole", pole=canonicalize_atom(raw))
