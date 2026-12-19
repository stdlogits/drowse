"""The units runtime: one loaded model's units as addressable parts.

Resolves a :data:`~drowse.naming.UnitRef` against the model (its anatomy,
:mod:`drowse.model.anatomy`, discovered once inside the exclusive section;
the dense block description of :mod:`drowse.model.blocks` where a read needs
it) and the neutral unit statistics (:mod:`drowse.units.stats`), and answers
what the rest of drowse needs of a unit:

- :meth:`UnitsRuntime.check` — the reference exists (``UnitIndexError``, 400,
  naming the valid range or why the layer has no such units);
- :meth:`UnitsRuntime.site` — where its activation lives and its neutral
  mean, for mean-ablation and for the probe tap: a coordinate span of a
  module's input (a dense neuron's of the down projection, a head's or an
  OV neuron's of the mixer's output projection), or a sparse layer's
  experts module, whose input (with the model's routing) the activation is
  recomputed from (a sparse neuron, an expert);
- :meth:`UnitsRuntime.write_profile` — an MLP neuron's or an OV neuron's
  ``+``-pole write at its layer, the one-layer direction a push steers along.

A QK neuron's activation lives inside its DeltaNet's recurrence: it is
read from its weights and the catalog, and a site asks for it refuse
(:class:`UnitsUnavailableError`, 422).  A model whose anatomy is refused
answers every call with :class:`~drowse.errors.UnsupportedBlockError` (422);
a described model whose neutral cache recorded units as unavailable raises
:class:`UnitsUnavailableError` (422).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

from drowse.base.exclusive import ExclusiveGuard
from drowse.errors import DrowseError
from drowse.model.anatomy import Anatomy, LayerAnatomy, SparseMLP, model_anatomy
from drowse.model.blocks import BlockSpec, ModelSpec, model_spec
from drowse.model.units import UnitIndexError, attn_neuron_write, neuron_write
from drowse.naming import (
    UNIT_TYPES,
    ExpertRef,
    HeadRef,
    MlpNeuronRef,
    OvNeuronRef,
    QkNeuronRef,
    UnitRef,
    is_unit_namespace,
    parse_unit_ref,
)
from drowse.units.catalog import UnitCatalog, UnitCatalogError
from drowse.units.stats import UnitScales, UnitStats

UnitKind = Literal["mlp", "head", "ov", "qk", "expert"]


class UnitsUnavailableError(RuntimeError, DrowseError):
    """The model's units cannot be read or ablated: its neutral cache holds no
    unit statistics, or the unit's activation is not tapped (``reason`` says
    why).  422."""

    def user_message(self) -> tuple[int, str]:
        return (422, str(self) or self.__class__.__name__)


@dataclass(frozen=True, eq=False)
class UnitSite:
    """Where one unit's activation lives, with its neutral mean (fp32, CPU).

    A dense site is coordinates ``[start, stop)`` of ``module``'s input
    (``width`` wide): a dense neuron's one coordinate of the down
    projection's, a head's ``head_dim`` slice or an OV neuron's one
    coordinate of the mixer's output projection's.  A ``sparse`` site is a
    sparse layer's experts module: a neuron ``start`` (of ``width = d_ff``)
    or an expert ``start`` (of ``width = n_experts``, its mean the expert's
    mean output ``[d]``), whose activation is recomputed from the module's
    input and the model's routing.
    """

    ref: UnitRef
    kind: UnitKind
    layer: int
    module: nn.Module
    start: int
    stop: int
    width: int
    mean: torch.Tensor
    sparse: bool = False
    anatomy: LayerAnatomy | None = None


class UnitsRuntime:
    """One model's units: discovery, validation, sites, write directions and
    reading scales.

    ``stats`` returns the resident neutral unit statistics, building the
    neutral baseline when absent, or raises :class:`UnitsUnavailableError`;
    it runs inside this runtime's exclusive section, like the discovery.
    ``catalog`` returns the bound neuron-lens catalog (or ``None``), whose
    ``act_top`` is the reading scale when there is one (:meth:`scales`).
    """

    def __init__(
        self,
        *,
        model: Any,
        device: torch.device,
        exclusive: ExclusiveGuard,
        stats: Callable[[], UnitStats],
        catalog: Callable[[], UnitCatalog | None] = lambda: None,
    ) -> None:
        self._model = getattr(model, "_orig_mod", model)
        self._device = device
        self._exclusive = exclusive
        self._stats = stats
        self._catalog = catalog
        self._spec: ModelSpec | None = None
        self._anatomy: Anatomy | None = None

    # ------------------------------------------------------------- model

    def anatomy(self) -> Anatomy:
        """The model's anatomy, discovered once (the first call takes the
        exclusive section: discovery probes the norms).  A model it refuses
        raises :class:`~drowse.errors.UnsupportedBlockError` (422) every
        time."""
        found = self._anatomy
        if found is not None:
            return found
        with self._exclusive(
            "unit lookup called while another model use is in flight; retry shortly",
        ):
            found = model_anatomy(self._model)
        self._anatomy = found
        return found

    def spec(self) -> ModelSpec:
        """The model's dense block description, discovered once: what the
        reads that model a whole attention block need (a head's OV map and
        inputs).  A model it refuses raises
        :class:`~drowse.errors.UnsupportedBlockError` (422) every time.  The
        loom's token anatomy and unit activity read the :meth:`anatomy`."""
        spec = self._spec
        if spec is not None:
            return spec
        with self._exclusive(
            "unit lookup called while another model use is in flight; retry shortly",
        ):
            spec = model_spec(self._model)
        self._spec = spec
        return spec

    @property
    def n_layers(self) -> int:
        return self.anatomy().n_layers

    @property
    def device(self) -> torch.device:
        return self._device

    def stats(self) -> UnitStats:
        """The neutral unit statistics (raises :class:`UnitsUnavailableError`)."""
        self.anatomy()
        with self._exclusive(
            "unit statistics requested while another model use is in flight; "
            "retry shortly",
        ):
            return self._stats()

    def scales(self, *, stats: UnitStats | None = None) -> UnitScales:
        """What every ``activation_over_scale`` divides by: the bound
        catalog's ``act_top`` (``source="catalog"``), else the neutral
        statistics' (``"neutral"``, relative to the neutral text).  Units
        must be available either way (the means and sites are neutral); a
        catalog whose tables do not fit the model is a
        :class:`~drowse.units.catalog.UnitCatalogError`."""
        stats = self.stats() if stats is None else stats
        catalog = self._catalog()
        if catalog is None:
            return stats.reading_scales
        scales = catalog.reading_scales
        anatomy = self.anatomy()
        if len(scales.layers) != anatomy.n_layers:
            raise UnitCatalogError(
                f"the bound catalog has {len(scales.layers)} layers; the model "
                f"has {anatomy.n_layers}"
            )
        for lay in anatomy.layers:
            layer = scales.layer(lay.layer)
            mixer = lay.mixer
            expected = {
                "MLP neuron poles": ((2, lay.d_ff), tuple(layer.neuron.shape)),
                "heads": ((mixer.n_heads,), tuple(layer.head.shape)),
                "OV neuron poles": (
                    (2, mixer.width if mixer.gated else 0), tuple(layer.attn.shape),
                ),
                "experts": (
                    (lay.mlp.n_experts if isinstance(lay.mlp, SparseMLP) else 0,),
                    tuple(layer.expert.shape),
                ),
            }
            for what, (want, got) in expected.items():
                if want != got:
                    raise UnitCatalogError(
                        f"the bound catalog's L{lay.layer} has {got} {what}; the "
                        f"model has {want}"
                    )
        return scales

    def layer(self, layer: int) -> LayerAnatomy:
        """Layer ``layer``'s anatomy; a layer outside the model is a 400."""
        anatomy = self.anatomy()
        layer = int(layer)
        if not 0 <= layer < anatomy.n_layers:
            raise UnitIndexError(
                f"layer {layer} is outside the model ({anatomy.n_layers} blocks, "
                f"0..{anatomy.n_layers - 1})"
            )
        return anatomy.layers[layer]

    def block(self, layer: int) -> BlockSpec:
        """Block ``layer``'s dense description (a 400 outside the model, a
        422 when the model's blocks are not dense)."""
        lay = self.layer(layer)
        return self.spec().blocks[lay.layer]

    def count(self, kind: str, layer: int) -> int:
        """How many ``kind`` units layer ``layer`` has (0: none of the kind)."""
        lay = self.layer(layer)
        mixer, mlp = lay.mixer, lay.mlp
        return {
            "mlp": lay.d_ff,
            "head": mixer.n_heads,
            "ov": mixer.width if mixer.gated else 0,
            "qk": mixer.query_width,
            "expert": mlp.n_experts if isinstance(mlp, SparseMLP) else 0,
        }[kind]

    def ref(self, kind: str, layer: int, index: int) -> UnitRef:
        """The ``kind`` unit ``index`` of layer ``layer``, a head named by its
        layer's mixer (a Gated DeltaNet's V head, else a Q head)."""
        if kind == "head":
            return HeadRef(layer, index, self.layer(layer).mixer.deltanet)
        return UNIT_TYPES[kind](layer, index)

    def check(self, ref: UnitRef) -> UnitRef:
        """``ref`` itself, once its layer and index exist in the model and a
        head's letter is its layer's (400)."""
        kind = ref.kind
        count = self.count(kind, ref.layer)
        noun = _NOUNS[kind]
        if count == 0:
            raise UnitIndexError(f"{ref}: block {ref.layer} has no {noun}s ({_WHY_NONE[kind]})")
        if not 0 <= ref.index < count:
            raise UnitIndexError(
                f"{noun} {ref.index} is outside block {ref.layer} "
                f"({count} {noun}s, 0..{count - 1})"
            )
        if isinstance(ref, HeadRef) and ref.deltanet != self.layer(ref.layer).mixer.deltanet:
            right = HeadRef(ref.layer, ref.index, not ref.deltanet)
            mixer = "a Gated DeltaNet layer, whose heads are V heads" if right.deltanet else (
                "an attention layer, whose heads are Q heads"
            )
            raise UnitIndexError(f"{ref}: layer {ref.layer} is {mixer} ({right})")
        return ref

    def parse(self, selector: str) -> UnitRef:
        """``L8/mlp344`` / ``L20/Q17`` / ... → its checked reference."""
        return self.check(parse_unit_ref(selector))

    # ------------------------------------------------------------- sites

    def site(self, ref: UnitRef, *, stats: UnitStats | None = None) -> UnitSite:
        """Where ``ref``'s activation lives and its neutral mean."""
        self.check(ref)
        if isinstance(ref, QkNeuronRef):
            raise UnitsUnavailableError(
                f"{str(ref)}: a QK neuron's activation lives inside its "
                "DeltaNet's recurrence; it is read from its weights and the "
                "catalog, and is not tapped, gated on or ablated yet"
            )
        lay = self.layer(ref.layer)
        layer_stats = (self.stats() if stats is None else stats).layer(ref.layer)
        mixer, mlp = lay.mixer, lay.mlp
        n = ref.index
        if isinstance(ref, MlpNeuronRef):
            if isinstance(mlp, SparseMLP):
                return UnitSite(
                    ref=ref, kind="mlp", layer=ref.layer, module=mlp.experts,
                    start=n, stop=n + 1, width=lay.d_ff,
                    mean=layer_stats.neuron_mean[n : n + 1].clone(), sparse=True, anatomy=lay,
                )
            return UnitSite(
                ref=ref, kind="mlp", layer=ref.layer, module=mlp.down,
                start=n, stop=n + 1, width=lay.d_ff,
                mean=layer_stats.neuron_mean[n : n + 1].clone(), anatomy=lay,
            )
        if isinstance(ref, ExpertRef):
            assert isinstance(mlp, SparseMLP)
            return UnitSite(
                ref=ref, kind="expert", layer=ref.layer, module=mlp.experts,
                start=n, stop=n + 1, width=mlp.n_experts,
                mean=layer_stats.expert_mean[n].clone(), sparse=True, anatomy=lay,
            )
        if isinstance(ref, OvNeuronRef):
            return UnitSite(
                ref=ref, kind="ov", layer=ref.layer, module=mixer.out,
                start=n, stop=n + 1, width=mixer.width,
                mean=layer_stats.attn_mean[n : n + 1].clone(), anatomy=lay,
            )
        assert isinstance(ref, HeadRef)
        hd = mixer.head_dim
        return UnitSite(
            ref=ref, kind="head", layer=ref.layer, module=mixer.out,
            start=n * hd, stop=(n + 1) * hd, width=mixer.width,
            mean=layer_stats.head_mean[n].clone(), anatomy=lay,
        )

    def write_profile(self, ref: MlpNeuronRef | OvNeuronRef) -> dict[int, torch.Tensor]:
        """An MLP neuron's or an OV neuron's ``+``-pole write at its layer,
        fp32 on the session device: the one-layer profile a push folds and
        steers along (pushed at the layer's output, like every one-layer
        atom: an OV neuron's own MLP does not read it)."""
        self.check(ref)
        lay = self.layer(ref.layer)
        write = (
            neuron_write(lay, ref.index) if isinstance(ref, MlpNeuronRef)
            else attn_neuron_write(lay, ref.index)
        )
        return {ref.layer: write.to(device=self._device, dtype=torch.float32)}


_NOUNS = {
    "mlp": "MLP neuron", "head": "head", "ov": "OV neuron",
    "qk": "QK neuron", "expert": "expert",
}
_WHY_NONE = {
    "mlp": "an empty MLP",
    "head": "a mixer without heads",
    "ov": "its mixer's output is not gated",
    "qk": "it is not a Gated DeltaNet layer",
    "expert": "its MLP is dense",
}


def unit_ref(selector: str) -> UnitRef | None:
    """``selector``'s unit reference when it names one (its namespace is a
    layer, ``L8/``), else ``None``; a malformed unit name raises (400)."""
    namespace, sep, _ = selector.partition("/")
    if not sep or not is_unit_namespace(namespace):
        return None
    return parse_unit_ref(selector)


__all__ = [
    "UnitKind",
    "UnitSite",
    "UnitsRuntime",
    "UnitsUnavailableError",
    "unit_ref",
]
