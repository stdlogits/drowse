"""Layer selectors: the one parser, formatter and resolver for layer choices.

A selector is ``None`` or ``"all"`` (every available layer), ``"workspace"``
(the 40-90% depth band), ``"sample"`` (nine evenly spaced layers, a readout
convenience that fits and steering refuse), or an explicit index list.  The
text form of a list is comma-separated entries, each an index (``12``) or an
inclusive range (``4-8``), so ``"4-8,20"`` is ``[4, 5, 6, 7, 8, 20]``.  The
CLI, the server, the lens runtime and lens fits, manifold fits and the
steering grammar's ``{…}`` layer clause all parse and resolve through here.

drowse-core implements them (``crates/drowse-core/src/layers.rs``, shared
with drowse.ai); these are the Python signatures.  Torch-free at import: the
CLI parses selectors before any model loads.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from drowse import _core
from drowse._shadow import shadowed
from drowse.errors import RequestError

#: The named selector modes.
LAYER_MODES = ("all", "workspace", "sample")
#: How many layers ``"sample"`` picks.
SAMPLE_COUNT: int = _core.SAMPLE_COUNT

LayerSelector = Sequence[int] | str | None


class LayerSelectorError(RequestError):
    """A malformed layer selector.

    ``offset`` is the character offset into the selector text where the
    failing entry starts (``None`` when the whole text is at fault), so a
    caller embedding the selector in a longer string can point at it.
    """

    def __init__(self, msg: str, *, offset: int | None = None) -> None:
        self.offset = offset
        super().__init__(msg)


def _selector_arg(selector: LayerSelector) -> str | list[int] | None:
    if selector is None or isinstance(selector, str):
        return selector
    return [int(layer) for layer in selector]


@shadowed("legacy_layers.parse_layer_selector")
def parse_layer_selector(
    text: str | None, *, allow_sample: bool = True,
) -> list[int] | str | None:
    """``"4-6,11"`` -> ``[4, 5, 6, 11]``; a mode passes through lower-cased.

    Entries keep their written order (a range expands in place).  ``None`` or
    blank text is ``None`` (the caller's default).  An empty entry, a
    negative index, a reversed range (``8-4``), a layer named twice, an index
    past ``2**20``, or ``sample`` when ``allow_sample`` is false raises
    :class:`LayerSelectorError` carrying the failing entry's offset.
    """
    return _core.parse_layer_selector(text, allow_sample)


@shadowed("legacy_layers.format_layer_indices")
def format_layer_indices(indices: Iterable[int]) -> str:
    """The canonical text of an index set: sorted, each maximal run of
    consecutive indices as ``a-b`` and a lone index as ``a`` (``"4-8,20"``).

    The inverse of :func:`parse_layer_selector` on index lists, up to order
    and duplicates.
    """
    return _core.format_layer_indices([int(i) for i in indices])


@shadowed("legacy_layers.workspace_layer_indices")
def workspace_layer_indices(candidates: Iterable[int], n_layers: int) -> list[int]:
    """The 40–90% depth band of ``candidates``, or all of them on a shallow model."""
    return _core.workspace_layer_indices([int(layer) for layer in candidates], int(n_layers))


@shadowed("legacy_layers.resolve_layer_selector")
def resolve_layer_selector(
    selector: LayerSelector,
    available: Iterable[int],
    *,
    n_layers: int,
    allow_sample: bool = True,
) -> list[int]:
    """Resolve ``selector`` against the ``available`` layers.

    ``available`` is what the selection draws from (a lens's fitted layers,
    or every source layer of a fit), ``n_layers`` the model depth that the
    workspace band is measured against.  An explicit list is returned as
    given, in order; callers that need a canonical set sort it themselves.
    """
    return _core.resolve_layer_selector(
        _selector_arg(selector), [int(layer) for layer in available],
        int(n_layers), allow_sample,
    )


@shadowed("legacy_layers.resolve_model_layers")
def resolve_model_layers(selector: LayerSelector, n_layers: int) -> list[int]:
    """Resolve a fit's layer request against every layer of an ``n_layers`` model.

    Returns the canonical sorted, de-duplicated index set.  A string parses
    through :func:`parse_layer_selector`; ``sample`` is refused; an empty
    request or an index outside ``[0, n_layers)`` raises ``RequestError``.  A
    manifold fit and its weight-free preflight (which resolves against the
    config's layer count) both resolve here, so a proof covers exactly the
    roster the fit would evaluate.
    """
    return _core.resolve_model_layers(_selector_arg(selector), int(n_layers))


__all__ = [
    "LAYER_MODES",
    "LayerSelector",
    "LayerSelectorError",
    "SAMPLE_COUNT",
    "format_layer_indices",
    "parse_layer_selector",
    "resolve_layer_selector",
    "resolve_model_layers",
    "workspace_layer_indices",
]
