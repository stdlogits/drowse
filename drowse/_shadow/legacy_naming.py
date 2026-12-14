"""Pre-core ``drowse.naming`` rules (shadow mode only)."""
from __future__ import annotations

import re

from drowse.errors import UnitRefError
from drowse.naming import BIPOLAR_SEP, UNIT_NAMESPACES, UNIT_TYPES, UnitRef

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_UNIT_RE = re.compile(r"[Ll]([0-9]+)([A-Za-z])([0-9]+)")


def _slug(s: str) -> str:
    return _SLUG_RE.sub("_", s.strip().lower()).strip("_")


def canonical_concept_name(concept: str, baseline: str | None = None) -> str:
    if baseline is None:
        if BIPOLAR_SEP in concept:
            pos, neg = concept.split(BIPOLAR_SEP, 1)
            return f"{_slug(pos)}{BIPOLAR_SEP}{_slug(neg)}"
        return _slug(concept)
    return f"{_slug(concept)}{BIPOLAR_SEP}{_slug(baseline)}"


def parse_unit_ref(namespace: str, text: str) -> UnitRef:
    cls = UNIT_TYPES.get(namespace)
    if cls is None:
        raise UnitRefError(
            f"'{namespace}/' is not a unit namespace "
            f"(units: {', '.join(sorted(UNIT_NAMESPACES))})"
        )
    match = _UNIT_RE.fullmatch(text)
    if match is None or match.group(2).lower() != cls.letter:
        raise UnitRefError(
            f"'{namespace}/{text}' is not a well-formed {namespace}/ name; write "
            f"L<layer>{cls.letter}<index> (e.g. '{namespace}/{cls.example}')"
        )
    return cls(int(match.group(1)), int(match.group(3)))
