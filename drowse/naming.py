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

BIPOLAR_SEP = "."

#: Instrument namespaces: atoms under them name instrument units (J-/S-lens
#: tokens, SAE features), not fitted concepts.  Their names skip slug
#: canonicalization and take no variant, and no manifold may be authored
#: under them.  A unit's layer (``L8/``) is reserved too:
#: :func:`is_reserved_namespace`.
RESERVED_NAMESPACES = frozenset(_core.RESERVED_NAMESPACES)


def is_unit_namespace(namespace: str) -> bool:
    """Whether ``namespace`` is a unit's layer, ``L<digits>`` (``L8``)."""
    return _core.is_unit_namespace(namespace)


def is_reserved_namespace(namespace: str) -> bool:
    """Whether atoms under ``namespace`` name instrument units: one of
    :data:`RESERVED_NAMESPACES`, or a unit's layer."""
    return _core.is_reserved_namespace(namespace)


def _slug(s: str) -> str:
    """Normalize a single pole label to `[a-z0-9_]`.

    Collapses any non-alphanumeric run to `_`. Never produces the bipolar
    separator `.` — that is reserved for joining two slugged poles in
    `canonical_concept_name`.
    """
    return _core.slug(s)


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
#
# A unit is written as neuron-lens.com addresses it, ``L<layer>/<id>``: a
# neuron's id in lower case, its kind and index (``L8/mlp344``), a block's in
# capitals, named by the weights it owns (a head ``L20/Q17``, an expert
# ``L24/MLP17``).  ``str(ref)`` is that canonical name.


@dataclass(frozen=True, order=True)
class _Unit:
    layer: int
    index: int

    kind: ClassVar[str]
    example: ClassVar[str]
    _token: ClassVar[str] = ""

    @property
    def token(self) -> str:
        """The id's kind token (``mlp``, ``ov``, ``qk``, ``Q``/``V``, ``MLP``)."""
        return self._token

    def __str__(self) -> str:
        return f"L{self.layer}/{self.token}{self.index}"


@dataclass(frozen=True, order=True)
class MlpNeuronRef(_Unit):
    """MLP neuron ``index`` of block ``layer``: coordinate ``index`` of the
    down projection's input.  In a mixture-of-experts MLP the index runs
    over the experts' neurons, ``e·I + i`` for neuron ``i`` of expert ``e``
    (the shared expert's last).  ``str(ref)`` is ``L8/mlp344``."""

    kind: ClassVar[str] = "mlp"
    example: ClassVar[str] = "L8/mlp344"
    _token: ClassVar[str] = "mlp"


@dataclass(frozen=True, order=True)
class HeadRef(_Unit):
    """Head ``index`` of block ``layer``'s token mixer: an attention layer's
    Q head (``L20/Q17``), or with ``deltanet`` a Gated DeltaNet's V head
    (``L21/V19``), each named by the weights it owns."""

    deltanet: bool = False

    kind: ClassVar[str] = "head"
    example: ClassVar[str] = "L20/Q17"

    @property
    def token(self) -> str:
        return "V" if self.deltanet else "Q"


@dataclass(frozen=True, order=True)
class OvNeuronRef(_Unit):
    """OV neuron ``index`` of block ``layer``: coordinate ``index`` of a
    gated mixer's output projection's input, gate applied, so ``index =
    h·d_head + c`` is channel ``c`` of head ``h``.  ``str(ref)`` is
    ``L3/ov165``."""

    kind: ClassVar[str] = "ov"
    example: ClassVar[str] = "L3/ov165"
    _token: ClassVar[str] = "ov"


@dataclass(frozen=True, order=True)
class QkNeuronRef(_Unit):
    """QK neuron ``index`` of a Gated DeltaNet layer ``layer``: key channel
    ``c`` of key head ``h``, ``index = h·d_k + c``, a slot of the layer's
    recurrent state, written on its key side and read on its query side.
    ``str(ref)`` is ``L7/qk440``."""

    kind: ClassVar[str] = "qk"
    example: ClassVar[str] = "L7/qk440"
    _token: ClassVar[str] = "qk"


@dataclass(frozen=True, order=True)
class ExpertRef(_Unit):
    """Routed expert ``index`` of block ``layer``'s mixture-of-experts MLP,
    an MLP of its own (a unit as a head is: its neurons are the MLP
    layer's).  ``str(ref)`` is ``L24/MLP17``."""

    kind: ClassVar[str] = "expert"
    example: ClassVar[str] = "L24/MLP17"
    _token: ClassVar[str] = "MLP"


UnitRef = MlpNeuronRef | HeadRef | OvNeuronRef | QkNeuronRef | ExpertRef

#: The unit kinds with two poles, by the activation's sign (MLP, OV and QK
#: neurons); a head's or an expert's activation is a norm, one-signed.
POLED_KINDS = frozenset({"mlp", "ov", "qk"})

UNIT_TYPES: dict[str, type[UnitRef]] = {
    cls.kind: cls
    for cls in (MlpNeuronRef, HeadRef, OvNeuronRef, QkNeuronRef, ExpertRef)
}

#: The unit kinds neuron-lens catalogs.
UNIT_KINDS = frozenset(UNIT_TYPES)


def parse_unit_ref(text: str) -> UnitRef:
    """Parse a unit's name, ``L<layer>/<id>``: ``L8/mlp344``, ``L3/ov165``,
    ``L7/qk440``, ``L20/Q17`` or ``L21/V19``, ``L24/MLP17``.  The kind
    token's case is exact (``mlp`` an MLP neuron, ``MLP`` an expert); leading
    zeros are dropped, so ``str`` of the result is canonical.  Raises
    :class:`~drowse.errors.UnitRefError` (400) otherwise.  Whether the unit
    exists, and a head's letter matches its layer, is checked against the
    model, not here.  A layer or index past 2**32 counts as malformed.
    """
    kind, layer, index, deltanet = _core.parse_unit_ref(text)
    if kind == "head":
        return HeadRef(layer, index, deltanet)
    return UNIT_TYPES[kind](layer, index)
