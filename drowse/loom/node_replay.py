"""Node replay: one forward over a loom node's tokens, tapped inside every block.

:class:`NodeReplayer` rebuilds a node's forward the way every token readout
does (:meth:`drowse.loom.replay.TokenReplayer.forward`: the node's prompt
render plus its raw decode record, under the node recipe's steering unless
the caller asks for the unsteered counterfactual, inside the exclusive
section) and runs it once with taps where the model's parts meet the
residual: each block's input, its ``mid`` residual (after attention, the
MLP's input), its output before and after the steering hooks, the down
projection's input (the neurons) and output, and the output projection's
input (the heads' ``z``) and output.  Eager attention is switched on for the
forward only when attention patterns are asked for.  The forward stops after
the last block: nothing here needs the vocabulary head over every position.

Two reads are built on it:

- :meth:`NodeReplayer.token_anatomy` — one token, every layer (plan section E
  and "a9's lens correction"): what the residual reads as, what attention and
  the MLP added, which neurons and heads pushed the token, and where the top
  heads looked.  Returned inside the one measurement envelope
  (``scope="replay"``, the envelope's ``anatomy`` key).
- :meth:`NodeReplayer.unit_activity` — every token, every unit: each neuron's
  activation and each head's write norm over its reading scale (the units
  family's ``activation_over_scale``), reduced on the device to the top units
  by peak, the traces of requested units and one token's whole population.

**Positions.**  Raw token ``i`` is *produced* at position ``prompt_length +
i − 1`` (its input is the token before it), so a token's anatomy and its
unit activity are those of its producing forward, exactly as its loom row's
live readings and the families' token readouts are.  An authored turn's
captured prompt row is produced at the position before its place in the
capture's render, and the whole turn reads in one prefill
(:meth:`~drowse.loom.replay.ReplayForward.spans`).  Position 0 is the
attention sink: unit activity there is out of distribution (the unit
statistics never count it) and is reported as 0 and excluded from the peaks,
as the units runtime excludes it.  Every value reads over the unit's reading
scale (:class:`~drowse.units.stats.UnitScales`: the bound catalog's
``act_top``, else the neutral statistics', blended with a floor that never
collapses), so a pole that barely fired on the neutral corpus ranks by how
hard it fires, not by a near-zero divisor, and every unit ranks.  Unit
activity names the scale's source (``scale``), the anatomy too
(``units_scale``).

**Triggers.**  Generation runs the prompt as one prefill forward and then
one decode forward per token, and a term's trigger decides per forward
whether it fires.  When every open term fires everywhere (``Trigger.BOTH``,
the default) one forward over the node is exact.  Otherwise the replay runs
the prefill and then the decode positions in KV-cached forwards, one per run
of positions where every trigger fires the same way, with the trigger
context set as generation set it (:func:`~drowse.loom.replay.replay_segments`).  A probe gate
(the generation's live probe scores) or, on a family that thinks, a
thinking-phase window (``@after``, ``@thinking``) depends on state the node
does not record, so a replay under one refuses
(:class:`~drowse.errors.SteeringCompositionError`, 422).

Every result leaves the device in one transfer (the lens reads, the
contributions, the patterns, the context ids and the flags are packed
together).
"""

from __future__ import annotations

import base64
import math
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
import torch.nn as nn
from typing_extensions import TypedDict

from drowse.errors import RequestError, UnsupportedBlockError
from drowse.lens.read import LensRead, VectorRead
from drowse.loom.ops import resolve_prompt_anchor, resolve_token_anchor
from drowse.loom.replay import (
    ReplayForward,
    ReplaySegment,
    _ReplayStop,
    ReplayWindow,
    TokenReplayer,
    drive_segments,
)
from drowse.model.anatomy import Anatomy, DenseMLP, LayerAnatomy, Norm, SparseMLP, proj_weight
from drowse.model.layers import LayerSelector, resolve_model_layers
from drowse.model.readout import get_logit_softcap, get_unembedding
from drowse.model.units import head_write_matrix
from drowse.naming import HeadRef, MlpNeuronRef, UnitRef
from drowse.readout.measurements import (
    AnatomyLayer,
    AnatomyPattern,
    AnatomyUnit,
    LensReadDict,
    MeasurementsEnvelope,
    TokenAnatomy,
    build_measurements,
)
from drowse.readout.types import ScalarReading
from drowse.units.capture import SCALE_FLOOR
from drowse.units.runtime import UnitsUnavailableError
from drowse.units.stats import UNIT_POSITIONS_FROM, UnitScales

if TYPE_CHECKING:
    from drowse.lens.instrument import LensInstrument
    from drowse.loom.tree import LoomTree
    from drowse.model.chat import ChatTraits
    from drowse.steering.hooks import SteeringManager
    from drowse.units.runtime import UnitsRuntime

#: ``activation_over_scale``: the units family's probe unit.
UNIT_ACTIVITY_UNIT = "activation_over_scale"
#: The population encoding: IEEE float16, little-endian, base64 (RFC 4648),
#: one value per neuron (in index order) or head; values beyond the float16
#: range are clamped to ±65504.
POPULATION_ENCODING = "float16-le-base64"
_F16_MAX = 65504.0
#: Fp32 column chunk for a vector times a model-dtype weight.
_COLUMN_CHUNK = 4096


# --------------------------------------------------------------------------
# Wire shapes (unit activity; the anatomy's live in readout/measurements.py)
# --------------------------------------------------------------------------

class ActivityToken(TypedDict):
    raw_index: int
    token_id: int
    token: str


class ActivityPeak(TypedDict):
    """One unit's peak over the node: its signed value (over scale) at the
    token where ``|value|`` peaks, and the catalog's label of the pole that
    peaked (a head's label), ``None`` without a bound catalog or a row (the
    session fills it; the replay leaves it ``None``)."""

    unit: str
    kind: Literal["mlp", "head"]
    layer: int
    index: int
    peak: float
    raw_index: int
    label: dict[str, Any] | None


class PopulationLayer(TypedDict):
    """One layer's whole population at one token, packed
    (:data:`POPULATION_ENCODING`): ``neurons`` has ``d_ff`` values, ``heads``
    ``n_heads``."""

    layer: int
    neurons: str
    heads: str
    n_neurons: int
    n_heads: int


class ActivityPopulation(TypedDict):
    raw_index: int
    encoding: str
    layers: list[PopulationLayer]


class ActivityScale(TypedDict):
    """Where unit activity's values divide by: the bound neuron-lens catalog's
    ``act_top`` (``"catalog"``) or the neutral statistics' (``"neutral"``,
    relative to the neutral text), with which (``detail``)."""

    source: Literal["catalog", "neutral"]
    detail: str


class UnitActivityJSON(TypedDict):
    """Unit activity over a node's tokens (:meth:`NodeReplayer.unit_activity`).

    ``tokens`` are the node's raw tokens, each read at its producing forward;
    ``sink_raw_index`` names the token produced at the attention sink
    (position 0), whose values are 0 and never peak, or is ``None``.
    ``traces`` maps each requested unit to one value per token.  Every value
    is over the unit's reading scale, whose source ``scale`` names
    (``{"source": "catalog" | "neutral", "detail"}``,
    :meth:`~drowse.units.stats.UnitScales.describe`), and ``top`` ranks every
    unit by it.
    """

    node_id: str
    steering: str | None
    unit: str
    scale: ActivityScale
    tokens: list[ActivityToken]
    sink_raw_index: int | None
    top: list[ActivityPeak]
    traces: dict[str, list[float]]
    population: ActivityPopulation | None


# --------------------------------------------------------------------------
# The tapped forward
# --------------------------------------------------------------------------

def _first(output: Any) -> torch.Tensor:
    return output if isinstance(output, torch.Tensor) else output[0]


def _row(x: torch.Tensor, position: int) -> torch.Tensor:
    """``x[0, position]`` as a fresh fp32 copy (a later in-place hook cannot
    reach it)."""
    return x[0, position].to(dtype=torch.float32, copy=True)


def replay_anatomy(anatomy: Anatomy) -> Anatomy:
    """``anatomy``, after checking the replay can read every layer of it.

    The replay reads a layer through its anatomy
    (:mod:`drowse.model.anatomy`), the description the units family's reads
    already use, so RMSNorm and LayerNorm blocks, rotary and learned
    positions, gated and ungated MLPs, ``nn.Linear`` and GPT-2's ``Conv1D``
    projections, and sequential and parallel (GPT-NeoX) residuals all read
    alike.  It needs softmax attention, whose heads it ranks and whose
    patterns it returns, and a dense MLP, whose neurons are the down
    projection's input: a Gated DeltaNet mixer or a mixture-of-experts MLP
    raises :class:`~drowse.errors.UnsupportedBlockError` (422) naming the
    layer.
    """
    for lay in anatomy.layers:
        if lay.mixer.deltanet:
            raise UnsupportedBlockError(
                "Gated DeltaNet mixer ('linear_attn'); the node replay reads softmax "
                "attention layers",
                layer=lay.layer,
            )
        if isinstance(lay.mlp, SparseMLP):
            raise UnsupportedBlockError(
                "mixture-of-experts MLP ('mlp.experts'); the node replay reads dense MLPs",
                layer=lay.layer,
            )
        if lay.parallel and lay.mixer_out_norm is not None:
            raise UnsupportedBlockError(
                "a parallel block with a norm on its attention output; the replay "
                "reads a parallel block's attention write as its output projection's",
                layer=lay.layer,
            )
    return anatomy


def _down(lay: LayerAnatomy) -> nn.Module:
    """The layer's down projection, whose input is its neurons
    (:func:`replay_anatomy` admits dense MLPs only)."""
    return cast(DenseMLP, lay.mlp).down


@contextmanager
def eager_attention(anatomy: Anatomy, enabled: bool) -> Iterator[None]:
    """Run the forward under eager attention (whose modules return their
    probabilities), restoring the model's implementation after."""
    config = getattr(anatomy.layers[0].mixer.module, "config", None) if enabled else None
    current = getattr(config, "_attn_implementation", None)
    if config is None or current == "eager":
        yield
        return
    setattr(config, "_attn_implementation", "eager")
    try:
        yield
    finally:
        setattr(config, "_attn_implementation", current)


@contextmanager
def _registered(handles: list[Any]) -> Iterator[list[Any]]:
    try:
        yield handles
    finally:
        for handle in handles:
            handle.remove()


@dataclass
class TokenTaps:
    """What one forward carries at one position ``p``, fp32 on the device.

    ``block_in[L]`` is the residual entering block ``L``; ``mid[L]`` the
    residual after its attention (a parallel block's input plus its
    attention's write, since its MLP reads the input); ``out_pre[L]`` its
    output before the steering hooks and ``out[L]`` after them (what block
    ``L + 1`` reads).
    ``acts[L]`` is the down projection's input (the neurons), ``mlp_out[L]``
    its output; ``z[L]`` the output projection's input (the heads' ``z``),
    ``attn_out[L]`` its output.  ``patterns[L]`` is ``[n_heads, p + 1]``,
    each head's attention from ``p`` over the context (eager attention only).
    """

    block_in: torch.Tensor
    mid: torch.Tensor
    out_pre: torch.Tensor
    out: torch.Tensor
    acts: list[torch.Tensor]
    mlp_out: list[torch.Tensor]
    z: list[torch.Tensor]
    attn_out: list[torch.Tensor]
    patterns: list[torch.Tensor] | None

    @property
    def attention_write(self) -> torch.Tensor:
        """``mid − block_in``: what attention added, ``[L, d]``."""
        return self.mid - self.block_in

    @property
    def mlp_write(self) -> torch.Tensor:
        """``out_pre − mid``: what the MLP added (the block's whole change
        after ``mid``, with Gemma 4's per-layer scalar), ``[L, d]``."""
        return self.out_pre - self.mid

    @property
    def steering_write(self) -> torch.Tensor:
        """``out − out_pre``: what the steering hooks added, ``[L, d]``."""
        return self.out - self.out_pre


def tap_token(
    model: nn.Module, anatomy: Anatomy, ids: torch.Tensor, position: int,
    *, patterns: bool,
    segments: Sequence[ReplaySegment] | None = None,
    steering: "SteeringManager | None" = None,
) -> TokenTaps:
    """The forward of ``ids`` ``[1, T]`` tapped at ``position``.

    ``patterns`` needs the attention modules to return their probabilities
    (run it under :func:`eager_attention`).  Each hook copies one row; the
    block-output tap sits before the steering hooks (``prepend``) and after
    them, so the two together isolate the injection.  Every projection tap
    is a forward hook, so it sees the input the module used (after a unit
    ablation's pre-hook).  ``segments`` (:func:`~drowse.loom.replay.replay_segments`, default
    one forward over ``ids``) splits the forward as generation's triggers
    did, driving ``steering``; ``position`` lies in the last one, the only
    one tapped.
    """
    layers = anatomy.layers
    n = len(layers)
    p = int(position)
    plan = (
        tuple(segments) if segments is not None
        else (ReplaySegment(0, int(ids.shape[1]), prefill=False, gen_step=0),)
    )
    if not plan[-1].start <= p < plan[-1].stop:
        raise ValueError(f"position {p} is outside the replay's last forward")
    window = ReplayWindow()

    def here() -> int | None:
        """``position``'s row in the running forward (only the last is tapped)."""
        return p - window.start if window.final else None

    first: dict[str, torch.Tensor] = {}
    mid: dict[int, torch.Tensor] = {}
    pre: dict[int, torch.Tensor] = {}
    post: dict[int, torch.Tensor] = {}
    acts: dict[int, torch.Tensor] = {}
    mlp_out: dict[int, torch.Tensor] = {}
    zs: dict[int, torch.Tensor] = {}
    attn_out: dict[int, torch.Tensor] = {}
    rows: dict[int, torch.Tensor] = {}

    def block_input(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        row = here()
        if row is None:
            return
        h = args[0] if args else kwargs["hidden_states"]
        first["h"] = _row(h, row)

    def tap(layer: int, store: dict[int, torch.Tensor], *, out: bool = False, stop: bool = False) -> Any:
        def hook(_m: nn.Module, args: tuple[Any, ...], output: Any) -> None:
            row = here()
            if row is None:
                return
            store[layer] = _row(_first(output) if out else args[0], row)
            if stop:
                raise _ReplayStop()
        return hook

    def pair(layer: int, inputs: dict[int, torch.Tensor], outputs: dict[int, torch.Tensor]) -> Any:
        def hook(_m: nn.Module, args: tuple[Any, ...], output: Any) -> None:
            row = here()
            if row is None:
                return
            inputs[layer] = _row(args[0], row)
            outputs[layer] = _row(_first(output), row)
        return hook

    def pattern(layer: int) -> Any:
        def hook(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
            row = here()
            if row is None:
                return
            weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            if weights is None:
                raise RuntimeError(
                    f"block {layer}'s attention returned no probabilities; patterns "
                    "need eager attention"
                )
            # Keys span the cache and this forward: ``[0, p]`` is the context.
            rows[layer] = weights[0, :, row, : p + 1].to(dtype=torch.float32, copy=True)
        return hook

    handles: list[Any] = [
        layers[0].module.register_forward_pre_hook(block_input, with_kwargs=True),
    ]
    with _registered(handles):
        for lay in layers:
            L = lay.layer
            handles.append(lay.module.register_forward_hook(tap(L, pre, out=True), prepend=True))
            handles.append(lay.module.register_forward_hook(
                tap(L, post, out=True, stop=L == n - 1),
            ))
            if not lay.parallel:
                handles.append(lay.mid_point.register_forward_hook(tap(L, mid)))
            handles.append(_down(lay).register_forward_hook(pair(L, acts, mlp_out)))
            handles.append(lay.mixer.out.register_forward_hook(pair(L, zs, attn_out)))
            if patterns:
                handles.append(lay.mixer.module.register_forward_hook(pattern(L)))
        drive_segments(model, ids, plan, steering, window)
    if "h" not in first or len(post) != n or len(attn_out) != n:
        raise RuntimeError("the replay forward did not reach every block")
    out = torch.stack([post[L] for L in range(n)])
    block_in = torch.cat([first["h"][None], out[:-1]])
    for lay in layers:
        if lay.parallel:
            # Both sublayers read the block's input: the residual after the
            # attention is the input plus the attention's write (its output
            # projection's output, bias included).
            mid[lay.layer] = block_in[lay.layer] + attn_out[lay.layer]
    if len(mid) != n:
        raise RuntimeError("the replay forward did not reach every block")
    return TokenTaps(
        block_in=block_in,
        mid=torch.stack([mid[L] for L in range(n)]),
        out_pre=torch.stack([pre[L] for L in range(n)]),
        out=out,
        acts=[acts[L] for L in range(n)],
        mlp_out=[mlp_out[L] for L in range(n)],
        z=[zs[L] for L in range(n)],
        attn_out=[attn_out[L] for L in range(n)],
        patterns=[rows[L] for L in range(n)] if patterns else None,
    )


# --------------------------------------------------------------------------
# Unit math on the anatomy
# --------------------------------------------------------------------------

def _vec_mat(v: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``v @ weight`` in fp32 for a model-dtype ``weight`` ``[d, n]`` (a
    ``Conv1D``'s transposed view too), chunked over columns so the fp32 copy
    stays small."""
    v = v.to(device=weight.device, dtype=torch.float32)
    out = torch.empty(int(weight.shape[1]), dtype=torch.float32, device=weight.device)
    for start in range(0, int(weight.shape[1]), _COLUMN_CHUNK):
        stop = start + _COLUMN_CHUNK
        out[start:stop] = v @ weight[:, start:stop].detach().to(torch.float32)
    return out


def _norm_scale(norm: Norm | None, row: torch.Tensor) -> torch.Tensor:
    """An output norm's per-position scale (its ``rsqrt``, held constant:
    the LN rule), or 1 without one."""
    if norm is None:
        return torch.ones((), dtype=torch.float32, device=row.device)
    return norm.rscale(row)


def _write_cotangent(lay: LayerAnatomy, g: torch.Tensor, norm: Norm | None) -> torch.Tensor:
    """``g`` as it reads a write landing through ``norm`` (its gain; none:
    1), centred under LayerNorms, where the mean of a write reaches no
    reader (:func:`drowse.model.units.neuron_writes`' convention)."""
    g = g.float()
    if norm is not None:
        g = g * norm.gain(device=g.device)
    return g - g.mean() if lay.centred else g


def neuron_contributions(
    lay: LayerAnatomy, g_out: torch.Tensor, acts: torch.Tensor, mlp_out: torch.Tensor,
) -> torch.Tensor:
    """Each neuron's direct contribution to a logit through ``g_out``, ``[d_ff]``.

    ``act_n · (g · write_n)`` with ``write_n = s · γ_out ⊙ W_down[:, n] · r``
    (centred under LayerNorms): ``s`` the per-layer scalar, ``γ_out``/``r``
    the MLP output norm's gain and per-position scale (Gemma's sandwich;
    absent: 1).  ``g_out`` is the logit's cotangent at the block's output
    (``J_Lᵀ u``).
    """
    g = _write_cotangent(lay, g_out, lay.mlp_out_norm)
    r = _norm_scale(lay.mlp_out_norm, mlp_out) * lay.scale()
    return acts.float() * _vec_mat(g, proj_weight(_down(lay))) * r


def head_contributions(
    lay: LayerAnatomy, g_mid: torch.Tensor, z: torch.Tensor, attn_out: torch.Tensor,
) -> torch.Tensor:
    """Each head's direct contribution through ``g_mid`` (the logit's
    cotangent at the block's ``mid``), ``[n_heads]``:
    ``Σ_i (γ ⊙ g · W_O)[h·hd + i] · z[h·hd + i] · r`` (centred under
    LayerNorms)."""
    mixer = lay.mixer
    g = _write_cotangent(lay, g_mid, lay.mixer_out_norm)
    per = _vec_mat(g, proj_weight(mixer.out)) * z.float()
    r = _norm_scale(lay.mixer_out_norm, attn_out)
    return per.reshape(mixer.n_heads, mixer.head_dim).sum(dim=1) * r


def head_write_norms(lay: LayerAnatomy, z: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
    """``‖W_O^h z_h‖`` per head (times the sandwich scale), ``[n_heads]``: the
    units family's head firing (a deliberate Euclidean read of a scalar)."""
    mixer = lay.mixer
    grams = _grams(lay, z.device)
    zh = z.float().reshape(mixer.n_heads, mixer.head_dim)
    norm = torch.einsum("hi,hij,hj->h", zh, grams, zh).clamp_min(0.0).sqrt()
    return norm * _norm_scale(lay.mixer_out_norm, attn_out)


_GRAMS: "weakref.WeakKeyDictionary[nn.Module, dict[str, torch.Tensor]]" = weakref.WeakKeyDictionary()


def _grams(lay: LayerAnatomy, device: torch.device) -> torch.Tensor:
    """``[n_heads, hd, hd]`` write grams ``W_O^hᵀ W_O^h`` (with the sandwich
    gain, centred under LayerNorms: :func:`~drowse.model.units.head_write_matrix`),
    fp32 on ``device``, built once per output projection and device."""
    per_device = _GRAMS.setdefault(lay.mixer.out, {})
    cached = per_device.get(str(device))
    if cached is None:
        cached = torch.stack([
            (lambda m: m.T @ m)(head_write_matrix(lay, h))
            for h in range(lay.mixer.n_heads)
        ]).to(device=device, dtype=torch.float32)
        per_device[str(device)] = cached
    return cached


def unembed_cotangent(
    model: nn.Module, anatomy: Anatomy, h_final: torch.Tensor, token_id: int,
) -> torch.Tensor:
    """The cotangent of ``token_id``'s logit at the final residual, ``[d]``.

    ``u = c' · r · γ ⊙ W_U[v]``: the final norm linearized at ``h_final``
    with its scale ``r`` held constant (the LN rule the RelP lenses read
    under), ``γ`` its gain, centred under a LayerNorm final norm (which
    removes the residual's mean), and ``c' = 1 − tanh²(z/c)`` the final
    softcap's slope at the token's logit (1 without a cap).
    """
    h = h_final.float()
    norm = anatomy.final_norm
    row = get_unembedding(cast(Any, model))[int(token_id)].detach().to(
        device=h.device, dtype=torch.float32,
    )
    gain = norm.gain(device=h.device)
    r = norm.rscale(h)
    u = r * gain * row
    if norm.centred:
        u = u - u.mean()
    cap = get_logit_softcap(cast(Any, model))
    if cap is not None:
        x = h - h.mean() if norm.centred else h
        normed = x * r * gain
        bias = getattr(norm.module, "bias", None)
        if isinstance(bias, torch.Tensor):
            normed = normed + bias.detach().to(device=h.device, dtype=torch.float32)
        logit = normed @ row
        u = u * (1.0 - torch.tanh(logit / float(cap)).pow(2))
    return u


# --------------------------------------------------------------------------
# One packed transfer
# --------------------------------------------------------------------------

_Slot = tuple[int, tuple[int, ...]]


class _Pack:
    """Device tensors flattened into one fp32 vector for a single host copy."""

    def __init__(self, device: torch.device) -> None:
        self._parts: list[torch.Tensor] = []
        self._size = 0
        self._device = device

    def add(self, tensor: torch.Tensor) -> _Slot:
        flat = tensor.detach().to(device=self._device, dtype=torch.float32).reshape(-1)
        slot = (self._size, tuple(int(dim) for dim in tensor.shape))
        self._parts.append(flat)
        self._size += int(flat.numel())
        return slot

    def host(self) -> torch.Tensor:
        """The one device-to-host transfer."""
        if not self._parts:
            return torch.zeros(0)
        return torch.cat(self._parts).cpu()


def _take(host: torch.Tensor, slot: _Slot) -> torch.Tensor:
    start, shape = slot
    return host[start:start + math.prod(shape)].reshape(shape)


def encode_population(values: torch.Tensor) -> str:
    """``values`` as :data:`POPULATION_ENCODING` (clamped to the float16 range)."""
    half = values.float().clamp(-_F16_MAX, _F16_MAX).to(torch.float16).cpu()
    return base64.b64encode(half.numpy().astype("<f2").tobytes()).decode("ascii")


def decode_population(text: str) -> torch.Tensor:
    """The inverse of :func:`encode_population`, fp32."""
    import numpy as np

    raw = np.frombuffer(base64.b64decode(text), dtype="<f2")
    return torch.from_numpy(raw.astype("float32"))


def _unit_name(kind: str, layer: int, index: int) -> str:
    # The replay refuses Gated DeltaNet layers, so every head here is a Q head.
    ref: UnitRef = MlpNeuronRef(layer, index) if kind == "mlp" else HeadRef(layer, index)
    return str(ref)


def anatomy_unit(
    kind: str, layer: int, index: int, contribution: float, activation: float | None,
    over_scale: float | None,
) -> AnatomyUnit:
    """One unit of a token anatomy, rounded as the envelope carries it."""
    return {
        "unit": _unit_name(kind, layer, index),
        "kind": "mlp" if kind == "mlp" else "head",
        "layer": int(layer),
        "index": int(index),
        "contribution": round(float(contribution), 6),
        "activation": None if activation is None else round(float(activation), 6),
        "activation_over_scale": None if over_scale is None else round(float(over_scale), 6),
    }


def anatomy_layer(
    layer: int,
    reads_as: LensRead,
    attention: LensRead,
    mlp: LensRead,
    steering: LensRead | None,
    neurons: Sequence[AnatomyUnit],
    heads: Sequence[AnatomyUnit],
) -> AnatomyLayer:
    """One layer of a token anatomy from its four lens reads and its units."""
    return {
        "layer": int(layer),
        "depth": round(reads_as.depth, 6),
        "reads_as": _read_dict(reads_as),
        "attention": _read_dict(attention),
        "mlp": _read_dict(mlp),
        "steering": None if steering is None else _read_dict(steering),
        "neurons": list(neurons),
        "heads": list(heads),
    }


def anatomy_pattern(
    layer: int, head: int, contribution: float, weights: Sequence[float],
) -> AnatomyPattern:
    """A top head's attention row, rounded as the envelope carries it."""
    return {
        "unit": _unit_name("head", layer, head),
        "layer": int(layer),
        "head": int(head),
        "contribution": round(float(contribution), 6),
        "weights": [round(float(w), 6) for w in weights],
    }


def token_anatomy_record(
    *,
    raw_index: int,
    token_id: int,
    token: str,
    position: int,
    prompt_length: int,
    probability: float,
    sources: Mapping[str, str | None],
    steering: str | None,
    layers: Sequence[AnatomyLayer],
    units: Sequence[AnatomyUnit],
    units_absent: str | None,
    units_scale: Literal["catalog", "neutral"] | None,
    patterns: Sequence[AnatomyPattern] | None,
    context: Sequence[str] | None,
) -> TokenAnatomy:
    """The envelope's ``anatomy`` record (:class:`TokenAnatomy`); ``units_scale``
    names the source of the unit rows' ``activation_over_scale`` (``None``
    without reading scales)."""
    return {
        "token": {
            "raw_index": int(raw_index),
            "token_id": int(token_id),
            "token": str(token),
            "position": int(position),
            "prompt_length": int(prompt_length),
            "probability": round(float(probability), 6),
        },
        "binding": {"sources": dict(sources), "steering": steering},
        "layers": list(layers),
        "units": list(units),
        "units_absent": units_absent,
        "units_scale": units_scale,
        "patterns": None if patterns is None else list(patterns),
        "context": None if context is None else list(context),
    }


class _FlatUnits:
    """A flat index over every unit of some layers (``[(kind, layer,
    width)…]`` in order), mapped back to ``(kind, layer, index)``."""

    def __init__(self, groups: Sequence[tuple[str, int, int]]) -> None:
        self._starts: list[tuple[int, str, int]] = []
        start = 0
        for kind, layer, width in groups:
            self._starts.append((start, kind, layer))
            start += int(width)
        self.size = start

    def unit(self, flat: int) -> tuple[str, int, int]:
        for begin, kind, layer in reversed(self._starts):
            if flat >= begin:
                return kind, layer, flat - begin
        raise ValueError(f"flat unit index {flat} is out of range")


# --------------------------------------------------------------------------
# The engine
# --------------------------------------------------------------------------

class NodeReplayer:
    """Token anatomy and unit activity over a loom node's replayed forward.

    Dependencies: the session's :class:`TokenReplayer` (anchor, render,
    steering scope, exclusive section), the model, the lens instrument (its
    resident R and S lenses, its read planning and neutral means), the units
    runtime (the anatomy and the neutral unit statistics), the
    tokenizer, the loom tree getter, the chat facts (whether the family can
    think), the steering manager and the triggers of every open steering
    term (read inside the replay's scope).
    """

    def __init__(
        self,
        *,
        replayer: TokenReplayer,
        model: Any,
        lens: "LensInstrument",
        units: "UnitsRuntime",
        tokenizer: Any,
        tree: Callable[[], "LoomTree"],
        traits: "ChatTraits",
        steering: "SteeringManager",
    ) -> None:
        self._replayer = replayer
        self._model = getattr(model, "_orig_mod", model)
        self._lens = lens
        self._units = units
        self._tokenizer = tokenizer
        self._tree = tree
        self._traits = traits
        self._steering = steering

    def _segments(self, forward: ReplayForward) -> tuple[ReplaySegment, ...]:
        """The forwards replaying ``forward`` as the open steering fired
        during generation (the token replay's
        :meth:`~drowse.loom.replay.TokenReplayer.segments`, which every
        family's token readout runs through too)."""
        return self._replayer.segments(forward)

    def _patterns_readable(self) -> bool:
        """Whether a head can be ranked, so a pattern returned: the R lens
        holds a layer at ``mid`` (heads are read through ``J`` there)."""
        lens = self._lens.resident()
        if lens is None or "mid" not in set(getattr(lens, "sites", ("out",))):
            return False
        return bool(list(lens.layers("mid")))

    def _decode(self, token_id: int) -> str:
        return str(self._tokenizer.decode([int(token_id)]))

    # ------------------------------------------------------------ anatomy

    def token_anatomy(
        self,
        node_id: str,
        raw_index: int,
        *,
        k: int = 8,
        units: int = 8,
        patterns: int = 4,
        apply_steering: bool = True,
        raw: bool = False,
    ) -> MeasurementsEnvelope:
        """One token, every layer, as the ``scope="replay"`` envelope.

        Per layer: the residual at ``out`` read through both lens families
        (``reads_as``; its S half centred on the neutral out mean), what
        attention added (``mid − block input``, read at ``mid`` as a
        direction), what the MLP added (``out − mid`` before the steering
        hooks, read at ``out`` as a direction), what steering added (the
        hooks' injection, read at ``out``; ``None`` where nothing was
        injected), and the top ``units`` neurons and heads by direct
        contribution to the token's logit through the R lens (``act_n · g_L ·
        w_n``, ``g_L = J_Lᵀ u`` with ``u`` the token's norm-linearized
        unembedding row; heads through ``J`` at ``mid``).  Across layers the
        top ``units`` units, and the attention from the token's producing
        position of the top ``patterns`` heads (0, or an R lens with no
        ``mid`` layer to rank heads by: none, and no eager attention).  The
        envelope's lens channel carries the attached ``jlens/`` and
        ``slens/`` probes' readings of the same residual (as a live token
        scores them; a loom row keeps only their values).  The
        forward runs as generation's triggers ran it (:func:`~drowse.loom.replay.replay_segments`).
        Raises ``UnsupportedBlockError`` (422) for a layer the replay cannot
        read (:func:`replay_anatomy`) and ``SteeringCompositionError`` (422) for
        steering whose firing the node does not record; without an R lens the
        contributions are absent (``units_absent`` says why).
        """
        if not 1 <= int(k) <= 256:
            raise RequestError("k must be in [1, 256]")
        if not 1 <= int(units) <= 64:
            raise RequestError("units must be in [1, 64]")
        if not 0 <= int(patterns) <= 16:
            raise RequestError("patterns must be in [0, 16]")
        parts = replay_anatomy(self._units.anatomy())
        if self._lens.resident_input() is not None:
            # The centring mean is resident before the steering scope opens
            # (a neutral build refuses inside one).
            self._lens.neutral_mean("out", 0)
        # The unit rows' over-scale values need the reading scales (the
        # neutral statistics loaded, like the means, before the scope opens);
        # a model without them still has an anatomy, with those values None.
        try:
            unit_scales: UnitScales | None = self._units.scales()
        except UnitsUnavailableError:
            unit_scales = None

        def run(forward: ReplayForward) -> tuple[TokenAnatomy, dict[str, ScalarReading]]:
            segments = self._segments(forward)
            # Eager attention and the pattern taps only when a pattern can be
            # returned (a head ranked through the R lens at ``mid``).
            tapped = patterns > 0 and self._patterns_readable()
            with eager_attention(parts, tapped):
                taps = tap_token(
                    self._model, parts, forward.ids, forward.position, patterns=tapped,
                    segments=segments, steering=self._steering,
                )
            with torch.inference_mode():
                anatomy = self._anatomy(
                    parts, taps, forward, k=int(k), units=int(units), patterns=int(patterns),
                    unit_scales=unit_scales,
                )
                # The lens probes read the residual each block wrote (after
                # the steering), as the live capture does.
                probes = self._lens.score_probes(
                    {L: taps.out[L] for L in range(int(taps.out.shape[0]))},
                )
            return anatomy, probes

        token, (anatomy, probe_readings) = self._replayer.forward(
            node_id, raw_index, run=run, apply_steering=apply_steering, raw=raw,
            label="session.token_anatomy",
        )
        anatomy["binding"]["steering"] = token.steering
        return {"measurements": build_measurements(
            scope="replay", provenance="replayed", anatomy=anatomy,
            lens_readings=probe_readings or None,
            lens_sources=anatomy["binding"]["sources"],
            steering=token.steering,
        )}

    def _anatomy(
        self, parts: Anatomy, taps: TokenTaps, forward: ReplayForward,
        *, k: int, units: int, patterns: int, unit_scales: UnitScales | None,
    ) -> TokenAnatomy:
        n = parts.n_layers
        device = taps.out.device
        token_id = int(forward.raw_ids[forward.raw_index])
        lens = self._lens
        pack = _Pack(device)
        requests: list[VectorRead] = []
        for L in range(n):
            requests.append(VectorRead(taps.out[L], L, "out", "residual"))
            requests.append(VectorRead(taps.attention_write[L], L, "mid", "direction"))
            requests.append(VectorRead(taps.mlp_write[L], L, "out", "direction"))
            requests.append(VectorRead(taps.steering_write[L], L, "out", "direction"))
        pending = lens.plan_reads(requests, k=k)
        reads_slot = pack.add(pending.tensor)
        injected_slot = pack.add((taps.steering_write.abs().amax(dim=1) > 0).float())
        logits = lens.runtime.readout_modules()[1](taps.out[-1][None])[0].float()
        prob_slot = pack.add(logits.log_softmax(-1)[token_id].exp().reshape(1))

        contributions = self._contributions(parts, taps, token_id)
        absent: str | None = None
        # (contribution, index, raw activation[, over the soft scale]) per layer.
        neuron_slots: dict[int, tuple[_Slot, ...]] = {}
        head_slots: dict[int, tuple[_Slot, ...]] = {}
        flat = _FlatUnits(())
        top_slots: tuple[_Slot, _Slot] | None = None
        pattern_slots: tuple[_Slot, _Slot, _Slot] | None = None
        context_slot: _Slot | None = None
        if isinstance(contributions, str):
            absent = contributions
        else:
            neuron_c, head_c = contributions
            # The units family's own number beside the raw one: over the reading
            # scale, as probes and unit activity read (None without unit stats).
            for L, c in neuron_c.items():
                idx = c.abs().topk(min(units, int(c.numel()))).indices
                act = taps.acts[L][idx].float()
                slots = [pack.add(c[idx]), pack.add(idx), pack.add(act)]
                if unit_scales is not None:
                    scale = unit_scales.layer(L).neuron.to(act.device)
                    pole = torch.where(act >= 0, scale[0][idx], scale[1][idx])
                    slots.append(pack.add(act / pole.clamp_min(SCALE_FLOOR)))
                neuron_slots[L] = tuple(slots)
            for L, c in head_c.items():
                idx = c.abs().topk(min(units, int(c.numel()))).indices
                norms = head_write_norms(parts.layers[L], taps.z[L], taps.attn_out[L])[idx].float()
                slots = [pack.add(c[idx]), pack.add(idx), pack.add(norms)]
                if unit_scales is not None:
                    scale = unit_scales.layer(L).head.to(norms.device)[idx]
                    slots.append(pack.add(norms / scale.clamp_min(SCALE_FLOOR)))
                head_slots[L] = tuple(slots)
            groups = [("mlp", L, int(c.numel())) for L, c in neuron_c.items()]
            groups += [("head", L, int(c.numel())) for L, c in head_c.items()]
            flat = _FlatUnits(groups)
            every = torch.cat([*neuron_c.values(), *head_c.values()])
            best = every.abs().topk(min(units, int(every.numel()))).indices
            top_slots = (pack.add(every[best]), pack.add(best))
            if patterns > 0 and taps.patterns is not None and head_c:
                heads = torch.cat(list(head_c.values()))
                chosen = heads.abs().topk(min(patterns, int(heads.numel()))).indices
                rows = torch.cat([taps.patterns[L] for L in head_c])          # [ΣH, T]
                base = sum(int(c.numel()) for c in neuron_c.values())
                pattern_slots = (
                    pack.add(rows[chosen]), pack.add(chosen + base), pack.add(heads[chosen]),
                )
                # The context's ids ride the same transfer (fp32 holds every
                # id below 2**24 exactly: every vocabulary).
                context_slot = pack.add(forward.ids[0])

        host = pack.host()
        reads = pending.finish(_take(host, reads_slot))
        injected = _take(host, injected_slot).tolist()
        probability = float(_take(host, prob_slot)[0])

        layers: list[AnatomyLayer] = []
        for L in range(n):
            reads_as, attention, mlp, steering = (reads[4 * L + i][0] for i in range(4))
            neurons: list[AnatomyUnit] = []
            heads_out: list[AnatomyUnit] = []
            if L in neuron_slots:
                c, idx, act, *over = (_take(host, slot).tolist() for slot in neuron_slots[L])
                scaled = over[0] if over else [None] * len(c)
                neurons = [
                    anatomy_unit("mlp", L, int(i), v, a, o)
                    for v, i, a, o in zip(c, idx, act, scaled, strict=True)
                ]
            if L in head_slots:
                c, idx, norm, *over = (_take(host, slot).tolist() for slot in head_slots[L])
                scaled = over[0] if over else [None] * len(c)
                heads_out = [
                    anatomy_unit("head", L, int(i), v, w, o)
                    for v, i, w, o in zip(c, idx, norm, scaled, strict=True)
                ]
            layers.append(anatomy_layer(
                L, reads_as, attention, mlp, steering if injected[L] > 0 else None,
                neurons, heads_out,
            ))

        top_units: list[AnatomyUnit] = []
        if top_slots is not None:
            values, flat_idx = (_take(host, slot).tolist() for slot in top_slots)
            for value, index in zip(values, flat_idx, strict=True):
                kind, L, unit = flat.unit(int(index))
                top_units.append(anatomy_unit(kind, L, unit, value, None, None))
        pattern_rows: list[AnatomyPattern] | None = None
        if pattern_slots is not None:
            rows_host = _take(host, pattern_slots[0])
            flat_heads = _take(host, pattern_slots[1]).tolist()
            values = _take(host, pattern_slots[2]).tolist()
            pattern_rows = []
            for row, index, value in zip(rows_host, flat_heads, values, strict=True):
                _kind, L, head = flat.unit(int(index))
                pattern_rows.append(anatomy_pattern(L, head, value, row.tolist()))
        return token_anatomy_record(
            raw_index=forward.raw_index,
            token_id=token_id,
            token=self._decode(token_id),
            position=forward.position,
            prompt_length=forward.prompt_length,
            probability=probability,
            sources={"R": lens.runtime.source, "S": lens.input_runtime.source},
            steering=None,
            layers=layers,
            units=top_units,
            units_absent=absent,
            units_scale=None if unit_scales is None else unit_scales.source,
            patterns=pattern_rows,
            context=(
                [self._decode(int(t)) for t in _take(host, context_slot).tolist()]
                if context_slot is not None else None
            ),
        )

    def _contributions(
        self, parts: Anatomy, taps: TokenTaps, token_id: int,
    ) -> "tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]] | str":
        """``({layer: neuron contributions}, {layer: head contributions})`` at
        the layers the R lens reads (neurons through ``J`` at ``out``, heads
        at ``mid``), or why there are none."""
        lens = self._lens.resident()
        if lens is None:
            return (
                "no R-family lens is selected: the units that pushed the token "
                "are read through it (fetch or fit one)"
            )
        n = parts.n_layers
        device = taps.out.device
        u = unembed_cotangent(self._model, parts, taps.out[-1], token_id)
        sites = set(getattr(lens, "sites", ("out",)))

        def cotangents(site: str) -> dict[int, torch.Tensor]:
            if site not in sites:
                return {}
            layers = sorted(int(layer) for layer in lens.layers(site))
            if not layers:
                return {}
            stack = self._lens.runtime.transport_stack(lens, layers, device, site=site)
            g = torch.einsum("lij,i->lj", stack, u)                  # J_Lᵀ u, [L, d]
            return {layer: g[i] for i, layer in enumerate(layers)}

        g_out = cotangents("out")
        g_mid = cotangents("mid")
        # From the lens's target on the transport is the identity, the logit
        # lens (drowse.lens.read.output_transport, the reads' rule): the last
        # block's out for a whole-model lens, the last two blocks' out and the
        # last block's mid for the penultimate R-lens of record.
        for site, cot in (("out", g_out), ("mid", g_mid)):
            if cot:
                for layer in lens.logit_layers(site, n):
                    cot[layer] = u
        neuron_c = {
            L: neuron_contributions(parts.layers[L], g, taps.acts[L], taps.mlp_out[L])
            for L, g in sorted(g_out.items())
        }
        head_c = {
            L: head_contributions(parts.layers[L], g, taps.z[L], taps.attn_out[L])
            for L, g in sorted(g_mid.items())
        }
        if not neuron_c and not head_c:
            return "the R lens holds no layer at either site"
        return neuron_c, head_c

    # ------------------------------------------------------------ activity

    def unit_activity(
        self,
        node_id: str,
        *,
        top: int = 32,
        units: Sequence[str] = (),
        raw_index: int | None = None,
        layers: LayerSelector = None,
        apply_steering: bool = True,
        raw: bool = False,
    ) -> UnitActivityJSON:
        """Every neuron's and head's activity over a node's tokens.

        Each token is read at its producing forward, in the units family's
        unit (``activation_over_scale``: a neuron's activation over its
        pole's reading scale, signed; a head's write norm over its
        own), from one replay forward.  Returns the ``top`` neurons
        and the ``top`` heads across the node, each kind ranked by its own
        peak ``|value|``, with their peak token, the
        per-token trace of each unit in ``units``, and, with ``raw_index``,
        that token's whole population at ``layers`` (default every layer),
        packed (:data:`POPULATION_ENCODING`).  The forward runs as generation's triggers ran it
        (:func:`~drowse.loom.replay.replay_segments`).  An authored turn's
        tokens are its captured prompt rows (thinking, then visible), read
        at their producing positions in one prefill through the node's
        prompt capture, under the capture's steering (the token readouts'
        replay); an earlier turn edited since the capture refuses it (400).
        Raises ``UnitsUnavailableError`` (422)
        when the model has no unit statistics, ``UnsupportedBlockError``
        (422) for a layer the replay cannot read (:func:`replay_anatomy`),
        ``SteeringCompositionError`` (422) for steering whose firing the node
        does not record, and a 400 for a malformed or out-of-range unit.
        """
        if not 1 <= int(top) <= 1024:
            raise RequestError("top must be in [1, 1024]")
        if layers is not None and raw_index is None:
            raise RequestError("layers selects a population, which needs raw_index")
        refs = [self._units.parse(selector) for selector in units]
        if len({str(ref) for ref in refs}) != len(refs):
            raise RequestError("units names a unit twice")
        last = self._last_row(node_id, raw_index)
        parts = replay_anatomy(self._units.anatomy())
        scales = self._units.scales()
        pop_layers = (
            resolve_model_layers(layers, parts.n_layers) if raw_index is not None else []
        )

        def run(forward: ReplayForward) -> UnitActivityJSON:
            return self._activity(
                parts, scales, forward, self._segments(forward), top=int(top), refs=refs,
                population=None if raw_index is None else int(raw_index),
                pop_layers=pop_layers,
            )

        token, result = self._replayer.forward(
            node_id, last, run=run,
            apply_steering=apply_steering, raw=raw, label="session.unit_activity",
        )
        result["node_id"] = node_id
        result["steering"] = token.steering
        return result

    def _last_row(self, node_id: str, raw_index: int | None) -> int:
        """The row whose producing forward covers every row of the node (its
        last in the token stream), after checking ``raw_index`` addresses
        one.  A generated node's rows are its raw decode record; an authored
        turn's are its captured prompt rows (thinking, then visible), which
        replay through its prompt capture as one prefill.  A render's first
        token (no position produces it) is a row like any other for the
        whole turn and refuses only as the asked population."""
        tree = self._tree()
        label = "session.unit_activity"
        at = 0 if raw_index is None else int(raw_index)
        if tree.get(node_id).recipe is not None:
            return len(resolve_token_anchor(tree, node_id, at, label=label).raw_ids) - 1
        prompt = resolve_prompt_anchor(
            tree, node_id, at, label=label, produced=raw_index is not None,
        )
        first, position = max(prompt.runs, key=lambda run: run[1])
        stops = [row for row, _ in prompt.runs if row > first]
        return (min(stops) if stops else len(prompt.token_ids)) - 1

    def _activity(
        self, parts: Anatomy, scales: UnitScales, forward: ReplayForward,
        segments: Sequence[ReplaySegment],
        *, top: int, refs: Sequence[UnitRef], population: int | None,
        pop_layers: Sequence[int],
    ) -> UnitActivityJSON:
        layers = parts.layers
        n = len(layers)
        ids = forward.ids
        device = ids.device
        count = len(forward.raw_ids)
        # Each span of token rows is read at consecutive producing positions
        # (a generated node: one span after its prompt; an authored turn: its
        # thinking rows, then its visible rows).  The rows produced before
        # ``UNIT_POSITIONS_FROM`` sit on the attention sink (host arithmetic:
        # nothing about them is read back from the device).  A render's first
        # token (an authored first turn rendered with no BOS) has no producing
        # position, so no forward column holds it: it reads 0 like the sink.
        spans = forward.spans()
        at_sink = [False] * count
        unproduced: list[tuple[int, int]] = []
        for r_first, r_stop, at in spans:
            for row in range(r_first, r_stop):
                at_sink[row] = at + row - r_first < UNIT_POSITIONS_FROM
            if at < 0:
                unproduced.append((r_first, min(r_stop, r_first - at)))
        n_sink = sum(at_sink)
        sink = torch.tensor(at_sink, dtype=torch.bool, device=device)            # [N]
        window = ReplayWindow()
        wanted = {int(layer) for layer in pop_layers}
        picks: dict[tuple[str, int], list[int]] = {}
        for ref in refs:
            kind = "mlp" if isinstance(ref, MlpNeuronRef) else "head"
            picks.setdefault((kind, ref.layer), []).append(ref.index)
        peaks: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        traces: dict[tuple[str, int], list[tuple[int, torch.Tensor]]] = {}
        pops: dict[tuple[str, int], torch.Tensor] = {}
        seen: dict[tuple[str, int], int] = {}

        def rows_here() -> list[tuple[int, int, int]]:
            """The token rows the running forward holds, as ``(r0, r1,
            column of r0)`` pieces, one per span it reaches."""
            pieces: list[tuple[int, int, int]] = []
            for r_first, r_stop, at in spans:
                r0 = r_first + max(0, window.start - at)
                r1 = min(r_stop, r_first + window.stop - at)
                if r1 > r0:
                    pieces.append((r0, r1, at + r0 - r_first - window.start))
            return pieces

        def reduce(key: tuple[str, int], values: torch.Tensor, r0: int) -> None:
            """``values`` ``[rows, units]`` for token rows ``r0…``, merged into
            the running peaks (the sink's rows read 0 and never peak)."""
            rows = int(values.shape[0])
            at_sink = sink[r0:r0 + rows, None]
            values = values.masked_fill(at_sink, 0.0)
            rank = values.abs().masked_fill(at_sink, -1.0)
            best, at = rank.max(dim=0)
            signed = values.gather(0, at[None])[0]
            at = at + r0
            held = peaks.get(key)
            if held is not None:       # an earlier forward's rows: the larger wins
                better = best > held[2]
                signed = torch.where(better, signed, held[0])
                at = torch.where(better, at, held[1])
                best = torch.where(better, best, held[2])
            peaks[key] = (signed, at, best)
            seen[key] = seen.get(key, 0) + rows
            chosen = picks.get(key)
            if chosen:
                traces.setdefault(key, []).append(
                    (r0, values[:, torch.tensor(chosen, device=values.device)]),
                )
            if population is not None and key[1] in wanted and r0 <= population < r0 + rows:
                pops[key] = values[population - r0]

        # A unit reads its site before the forward's writes there, as the
        # live tap does (``drowse.units.capture``): the activations come from
        # pre-hooks registered ahead of the steering's unit ablations; a
        # head's sandwich-norm scale comes from the projection's output.
        def neuron_hook(lay: LayerAnatomy) -> Any:
            layer_scales = scales.layer(lay.layer)
            plus = layer_scales.neuron[0].to(device)
            minus = layer_scales.neuron[1].to(device)
            last = lay.layer == n - 1

            def hook(_m: nn.Module, args: tuple[Any, ...]) -> None:
                for r0, r1, col in rows_here():
                    act = args[0][0, col:col + r1 - r0].float()                  # [rows, d_ff]
                    scale = torch.where(act >= 0, plus, minus)
                    reduce(("mlp", lay.layer), act / scale.clamp_min(SCALE_FLOOR), r0)
                if last and window.final:   # the last tap: nothing after it is read
                    raise _ReplayStop()
            return hook

        def head_hooks(lay: LayerAnatomy) -> tuple[Any, Any]:
            mixer = lay.mixer
            scale = scales.layer(lay.layer).head.to(device).clamp_min(SCALE_FLOOR)
            grams = _grams(lay, device)
            out_norm = lay.mixer_out_norm
            pending: list[tuple[int, int, int, torch.Tensor]] = []

            def read(_m: nn.Module, args: tuple[Any, ...]) -> None:
                for r0, r1, col in rows_here():
                    z = args[0][0, col:col + r1 - r0].float()
                    zh = z.reshape(-1, mixer.n_heads, mixer.head_dim)
                    norm = torch.einsum("nhi,hij,nhj->nh", zh, grams, zh).clamp_min(0.0).sqrt()
                    if out_norm is None:
                        reduce(("head", lay.layer), norm / scale, r0)
                    else:
                        pending.append((r0, r1, col, norm))

            def rescale(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
                assert out_norm is not None
                for r0, r1, col, norm in pending:
                    o = _first(output)[0, col:col + r1 - r0].float()
                    norm = norm * out_norm.rscale(o)[:, None]
                    reduce(("head", lay.layer), norm / scale, r0)
                pending.clear()

            return read, (None if out_norm is None else rescale)

        handles: list[Any] = []
        with _registered(handles), torch.inference_mode():
            for lay in layers:
                handles.append(_down(lay).register_forward_pre_hook(neuron_hook(lay), prepend=True))
                read, rescale = head_hooks(lay)
                handles.append(lay.mixer.out.register_forward_pre_hook(read, prepend=True))
                if rescale is not None:
                    handles.append(lay.mixer.out.register_forward_hook(rescale))
            drive_segments(self._model, ids, segments, self._steering, window)
            for key in list(peaks):
                width = int(peaks[key][0].numel())
                for r0, r1 in unproduced:
                    reduce(key, torch.zeros(r1 - r0, width, device=device), r0)
            if len(seen) != 2 * n or any(rows != count for rows in seen.values()):
                raise RuntimeError("the replay forward did not reach every unit at every token")
            order = [(kind, L) for L in range(n) for kind in ("mlp", "head")]
            flat = _FlatUnits([(kind, L, int(peaks[(kind, L)][0].numel())) for kind, L in order])
            signed = torch.cat([peaks[key][0] for key in order])
            at = torch.cat([peaks[key][1] for key in order])
            rank = torch.cat([peaks[key][2] for key in order])
            # Each kind ranks on its own: a neuron's activation over its pole's
            # scale and a head's write norm over its own are different
            # quantities, and on a model whose neurons run hotter one list
            # would hold no head at all.
            is_head = torch.cat([
                torch.full((int(peaks[key][0].numel()),), kind == "head", dtype=torch.bool, device=device)
                for key in order for kind in (key[0],)
            ])
            best = torch.cat([
                masked.topk(min(top, int(count_kind))).indices
                for masked, count_kind in (
                    (rank.masked_fill(is_head, -2.0), int((~is_head).sum())),
                    (rank.masked_fill(~is_head, -2.0), int(is_head.sum())),
                )
                if count_kind
            ])
            pack = _Pack(device)
            top_slots = (
                pack.add(signed[best]), pack.add(best), pack.add(at[best]), pack.add(rank[best]),
            )
            trace_slots = {
                key: pack.add(torch.cat([part for _r0, part in sorted(parts, key=lambda p: p[0])]))
                for key, parts in traces.items()
            }
            pop_slots = {key: pack.add(value) for key, value in pops.items()}
            host = pack.host()

        values, flat_idx, peak_at, ranked = (_take(host, slot).tolist() for slot in top_slots)
        peaks_out: list[ActivityPeak] = []
        for value, index, row, key in zip(values, flat_idx, peak_at, ranked, strict=True):
            if key < 0:      # no scaled, non-sink value anywhere: never ranks
                continue
            kind, L, unit = flat.unit(int(index))
            peaks_out.append({
                "unit": _unit_name(kind, L, unit),
                "kind": "mlp" if kind == "mlp" else "head",
                "layer": L,
                "index": unit,
                "peak": round(float(value), 6),
                "raw_index": int(row),
                "label": None,
            })
        traces_out: dict[str, list[float]] = {}
        for ref in refs:
            key = ("mlp" if isinstance(ref, MlpNeuronRef) else "head", ref.layer)
            column = _take(host, trace_slots[key])[:, picks[key].index(ref.index)]
            traces_out[str(ref)] = [round(float(v), 6) for v in column.tolist()]
        population_out: ActivityPopulation | None = None
        if population is not None:
            population_out = {
                "raw_index": population,
                "encoding": POPULATION_ENCODING,
                "layers": [
                    {
                        "layer": L,
                        "neurons": encode_population(_take(host, pop_slots[("mlp", L)])),
                        "heads": encode_population(_take(host, pop_slots[("head", L)])),
                        "n_neurons": pop_slots[("mlp", L)][1][0],
                        "n_heads": pop_slots[("head", L)][1][0],
                    }
                    for L in sorted(wanted)
                ],
            }
        return {
            "node_id": "",
            "steering": None,
            "unit": UNIT_ACTIVITY_UNIT,
            "scale": cast(ActivityScale, scales.describe()),
            "tokens": [
                {"raw_index": i, "token_id": int(t), "token": self._decode(int(t))}
                for i, t in enumerate(forward.raw_ids)
            ],
            "sink_raw_index": at_sink.index(True) if n_sink > 0 else None,
            "top": peaks_out,
            "traces": traces_out,
            "population": population_out,
        }


def _read_dict(read: LensRead) -> LensReadDict:
    return cast(LensReadDict, read.to_dict())


__all__ = [
    "ActivityPeak",
    "ActivityScale",
    "ActivityPopulation",
    "ActivityToken",
    "NodeReplayer",
    "POPULATION_ENCODING",
    "PopulationLayer",
    "TokenTaps",
    "UNIT_ACTIVITY_UNIT",
    "anatomy_layer",
    "anatomy_pattern",
    "anatomy_unit",
    "UnitActivityJSON",
    "decode_population",
    "eager_attention",
    "encode_population",
    "head_contributions",
    "head_write_norms",
    "neuron_contributions",
    "replay_anatomy",
    "tap_token",
    "token_anatomy_record",
    "unembed_cotangent",
]
