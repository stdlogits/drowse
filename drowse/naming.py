"""Concept naming rules — the on-disk slug, the bipolar-pole join, reserved
namespaces, and unit references.

Pure string rules, no model or IO, at the bottom of the layer order so the
store, the steering grammar and the session share one definition
(:func:`canonical_concept_name`, :data:`RESERVED_NAMESPACES`,
:func:`parse_unit_ref`).  drowse-core implements them
(``crates/drowse-core/src/naming.rs``); this module keeps the unit reference
classes Python code holds and delegates the rules.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from drowse import _core
from drowse._shadow import shadowed

BIPOLAR_SEP = "."

#: The reserved namespaces whose names are model units, the kinds
#: neuron-lens catalogs: MLP neurons (:class:`NeuronRef`), attention heads
#: (:class:`HeadRef`), attention neurons (:class:`AttnNeuronRef`), query
#: neurons (:class:`QueryNeuronRef`) and experts (:class:`ExpertRef`).  A unit
#: name carries its layer.
UNIT_NAMESPACES = frozenset(_core.UNIT_NAMESPACES)

#: Instrument namespaces: atoms under them name instrument units (J-/S-lens
#: tokens, SAE features, the model's units), not fitted concepts.  Their
#: names skip slug canonicalization and take no variant, and no manifold may
#: be authored under them.
RESERVED_NAMESPACES = frozenset(_core.RESERVED_NAMESPACES)


@shadowed("legacy_naming._slug")
def _slug(s: str) -> str:
    """Normalize a single pole label to `[a-z0-9_]`.

    Collapses any non-alphanumeric run to `_`. Never produces the bipolar
    separator `.` — that is reserved for joining two slugged poles in
    `canonical_concept_name`.
    """
    return _core.slug(s)


@shadowed("legacy_naming.canonical_concept_name")
def canonical_concept_name(concept: str, baseline: str | None = None) -> str:
    """Return the canonical on-disk name for a concept.

    Monopolar: `_slug(concept)`.
    Bipolar:   `f"{_slug(concept)}.{_slug(baseline)}"`.

    If `baseline` is None and `concept` already contains the bipolar
    separator `.`, the input is treated as a pre-composed bipolar name
    and each side is slugged independently. This makes `/steer happy.sad`
    and `/steer happy - sad` resolve to the same cache entry.
    """
    return _core.canonical_concept_name(concept, baseline)


# -- unit references ----------------------------------------------------------


@dataclass(frozen=True, order=True)
class _Unit:
    layer: int
    index: int

    namespace: ClassVar[str]
    letter: ClassVar[str]
    example: ClassVar[str]

    def __str__(self) -> str:
        return f"L{self.layer}{self.letter}{self.index}"

    @property
    def qualified(self) -> str:
        """The namespaced atom, ``<namespace>/L<layer><letter><index>``."""
        return f"{self.namespace}/{self}"


@dataclass(frozen=True, order=True)
class NeuronRef(_Unit):
    """MLP neuron ``index`` of block ``layer``: coordinate ``index`` of the
    down projection's input.  In a mixture-of-experts MLP the index runs
    over the experts' neurons, ``e·I + i`` for neuron ``i`` of expert ``e``
    (the shared expert's last).  ``str(ref)`` is the canonical ``L8n344``."""

    namespace: ClassVar[str] = "neuron"
    letter: ClassVar[str] = "n"
    example: ClassVar[str] = "L8n344"


@dataclass(frozen=True, order=True)
class HeadRef(_Unit):
    """Head ``index`` of block ``layer``'s token mixer: a query head of its
    attention, a value head of a linear-attention (Gated DeltaNet) layer.
    ``str(ref)`` is the canonical ``L20h17``."""

    namespace: ClassVar[str] = "head"
    letter: ClassVar[str] = "h"
    example: ClassVar[str] = "L20h17"


@dataclass(frozen=True, order=True)
class AttnNeuronRef(_Unit):
    """Attention neuron ``index`` of block ``layer``: coordinate ``index`` of
    a gated mixer's output projection's input, gate applied, so ``index =
    h·d_head + c`` is channel ``c`` of head ``h``.  ``str(ref)`` is the
    canonical ``L3a165`` (neuron-lens.com's ``/L3/a165``)."""

    namespace: ClassVar[str] = "attn"
    letter: ClassVar[str] = "a"
    example: ClassVar[str] = "L3a165"


@dataclass(frozen=True, order=True)
class QueryNeuronRef(_Unit):
    """Query neuron ``index`` of a Gated DeltaNet layer ``layer``: key
    channel ``c`` of key head ``h``, ``index = h·d_k + c``, a slot of the
    layer's recurrent state, written on its key side and read on its query
    side.  ``str(ref)`` is the canonical ``L7q440``."""

    namespace: ClassVar[str] = "query"
    letter: ClassVar[str] = "q"
    example: ClassVar[str] = "L7q440"


@dataclass(frozen=True, order=True)
class ExpertRef(_Unit):
    """Routed expert ``index`` of block ``layer``'s mixture-of-experts MLP
    (a unit as a head is: its neurons are the MLP's).  ``str(ref)`` is the
    canonical ``L5e12``."""

    namespace: ClassVar[str] = "expert"
    letter: ClassVar[str] = "e"
    example: ClassVar[str] = "L5e12"


UnitRef = NeuronRef | HeadRef | AttnNeuronRef | QueryNeuronRef | ExpertRef

#: The unit kinds with two poles, by the activation's sign (neurons,
#: attention neurons, query neurons); a head's or an expert's activation is a
#: norm, one-signed.
POLED_NAMESPACES = frozenset({"neuron", "attn", "query"})

UNIT_TYPES: dict[str, type[UnitRef]] = {
    cls.namespace: cls
    for cls in (NeuronRef, HeadRef, AttnNeuronRef, QueryNeuronRef, ExpertRef)
}
assert set(UNIT_TYPES) == UNIT_NAMESPACES


@shadowed("legacy_naming.parse_unit_ref")
def parse_unit_ref(namespace: str, text: str) -> UnitRef:
    """Parse the name after a unit namespace into its reference.

    Accepts ``L8n344``, ``L20h17``, ``L3a165``, ``L7q440`` or ``L5e12`` in
    any letter case (``l8N344``); leading zeros are dropped, so ``str`` of
    the result is the canonical form.  The letter must match the namespace
    (``neuron/`` ``n``, ``head/`` ``h``, ``attn/`` ``a``, ``query/`` ``q``,
    ``expert/`` ``e``).  Raises :class:`~drowse.errors.UnitRefError` (400)
    otherwise.  Whether the layer and index exist is checked against the
    model, not here.  A layer or index past 2**32 counts as malformed.
    """
    kind, layer, index = _core.parse_unit_ref(namespace, text)
    return UNIT_TYPES[kind](layer, index)
