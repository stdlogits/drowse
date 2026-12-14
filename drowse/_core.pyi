"""Type stubs for ``drowse._core``, drowse-core's Python binding.

Values cross as plain tuples; ``drowse.steering.grammar``,
``drowse.naming``, ``drowse.model.layers``, ``drowse.store.selectors`` and
``drowse.fit.bake`` convert them to the types Python code uses.  See
``crates/drowse-core-py/src/lib.rs``.
"""
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Literal

_Gate = tuple[str, str, float]
_Trigger = tuple[bool, bool, bool, bool, int | None, int | None, _Gate | None]
_Layers = tuple[int, ...] | Literal["workspace"] | None
_Position = str | tuple[float, ...]
_Entry = tuple[Any, ...]
_Part = tuple[
    str, Any, str, float, float, _Position | None, _Layers, str | None,
    Any, int | None, int | None, _Gate | None, tuple[str, Any, str] | None,
]

DEFAULT_COEFF: float
DEFAULT_ABLATION_COEFF: float
MANIFOLD_COMPOSE_MSG: str
UNIT_NAMESPACES: list[str]
RESERVED_NAMESPACES: list[str]
SAMPLE_COUNT: int
MAX_LAYER: int

class SelectorIndex:
    def __init__(self, entries: Sequence[tuple[str, str, str, Sequence[str]]]) -> None: ...
    def __len__(self) -> int: ...

def parse_expr(
    text: str,
    namespace: str | None = None,
    profile_names: Iterable[str] | None = None,
    index: Callable[[], SelectorIndex] | None = None,
) -> list[_Entry]: ...
def format_expr(entries: Sequence[_Entry], default: _Trigger) -> str: ...
def term_parts(entries: Sequence[_Entry], default: _Trigger) -> list[_Part]: ...
def referenced_selectors(text: str) -> list[tuple[str | None, str, str]]: ...
def merge_terms(expression: str) -> list[tuple[str, str, str, float]]: ...
def split_layer_clause(key: str) -> tuple[str, _Layers]: ...
def format_layer_clause(layers: _Layers | Sequence[int] = None) -> str: ...
def parse_layer_selector(
    text: str | None, allow_sample: bool = True,
) -> list[int] | str | None: ...
def format_layer_indices(indices: Sequence[int]) -> str: ...
def workspace_layer_indices(candidates: Sequence[int], n_layers: int) -> list[int]: ...
def resolve_layer_selector(
    selector: str | Sequence[int] | None,
    available: Sequence[int],
    n_layers: int,
    allow_sample: bool = True,
) -> list[int]: ...
def resolve_model_layers(selector: str | Sequence[int] | None, n_layers: int) -> list[int]: ...
def slug(s: str) -> str: ...
def canonical_concept_name(concept: str, baseline: str | None = None) -> str: ...
def parse_unit_ref(namespace: str, text: str) -> tuple[str, int, int]: ...
def canonicalize_atom(raw: str) -> tuple[str, str]: ...
def resolve_manifold_label(
    index: SelectorIndex, label: str, namespace: str | None = None,
) -> tuple[str, str, str] | None: ...
def resolve_manifold_name(
    index: SelectorIndex, name: str, namespace: str | None = None,
) -> tuple[str, str, str] | None: ...
def resolve_bare_atom(
    concept: str,
    namespace: str | None = None,
    typed_namespace: str | None = None,
    variant: str = "raw",
    index: Callable[[], SelectorIndex] | None = None,
) -> tuple[str, str, str, str] | tuple[str, str, str]: ...
