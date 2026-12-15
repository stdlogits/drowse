"""Unit directions: what each unit kind reads and writes, from the weights.

Pure functions of a layer's :class:`~drowse.model.anatomy.LayerAnatomy` (the
head *input* rows of :func:`head_read_rows` of a dense
:class:`~drowse.model.blocks.BlockSpec`), in fp32 on CPU, with the
definitions neuron-lens catalogs (``design.md`` "The units",
``neuron_lens/attn_neurons.py``, ``query_neurons.py``, ``experts.py``):

- **Neuron** ``n`` of layer ``L`` is coordinate ``n`` of the MLP's down
  projection input, ``act = act(a·x̂)(b·x̂)`` (an ungated MLP's, GPT-NeoX's,
  ``act(a·x̂)``: one pole).  A sparse layer's neurons are its experts' side by
  side, then its shared expert's, ``n = e·I + i``; a routed neuron's
  activation carries its routing weight, a shared one its gate.  Its
  **write** is what one unit of ``act`` adds to the residual at the layer's
  output: ``s · γ_out ⊙ W_down[:, n]`` (``γ_out`` the MLP output norm's gain
  where there is one, its per-position scale held constant, the LN rule;
  ``s`` the per-layer scalar).  Its read rows are ``a = γ_in ⊙ W_gate[n]``
  and ``b = γ_in ⊙ W_up[n]``.  ``act`` takes both signs, so a neuron has two
  **poles**: ``+`` writes ``+w`` and reads along ``â + b̂``, ``−`` writes
  ``−w`` and reads along ``â − b̂`` (an ungated neuron's ``±â``).
- **Head** ``h`` is its ``head_dim`` slice of the mixer's output projection
  input (a Gated DeltaNet's value head); it writes ``γ_mix_out ⊙
  W_O[:, h·hd:(h+1)·hd] z`` into the residual at ``mid``.
- **Attention neuron** ``n = h·hd + c`` is one coordinate of a gated mixer's
  output projection input: it writes ``γ_mix_out ⊙ W_O[:, n]`` at ``mid``,
  reads its **value** row (its key-value head's ``W_V`` row; a DeltaNet's own,
  its convolution's taps summed) at the positions its head attends to, and
  its **gate** row (``q_proj``'s gate half; a DeltaNet's ``z``) at its own.
- **Query neuron** ``n = h·d_k + c`` is channel ``c`` of a DeltaNet key head:
  its **key** row writes the memory's slot ``c`` where it fires, its
  **query** row reads it back (each projection row times its convolution's
  taps summed).  Its write into the residual depends on what the context
  stored, so it has no fixed write direction.
- An **expert** is the sum of its neurons' writes: no single direction.

Where the residual's norms are LayerNorms (GPT-NeoX, GPT-2), a write's mean reaches
no reader, so writes are centred over ``d`` and read rows too.  Indices are
checked against the layer (:class:`UnitIndexError`, 400); whether a reference
names a layer of the model is the caller's check.
"""

from __future__ import annotations

from typing import Literal, NamedTuple, cast

import torch

from drowse.errors import RequestError
from drowse.model.anatomy import DenseMLP, LayerAnatomy, Norm, SparseMLP, proj_weight
from drowse.model.blocks import BlockSpec

Pole = Literal["+", "-"]


class UnitIndexError(RequestError):
    """A unit index outside its layer (400)."""


def _rows(weight: torch.Tensor, rows: slice | torch.Tensor) -> torch.Tensor:
    """Rows of a (possibly device, low-precision) weight as fp32 CPU, sliced first."""
    return weight.detach()[rows].to(device="cpu", dtype=torch.float32)


def _check(kind: str, index: int, count: int, layer: int) -> int:
    index = int(index)
    if not 0 <= index < count:
        raise UnitIndexError(
            f"{kind} {index} is outside block {layer} "
            f"({count} {kind}s, 0..{count - 1})"
        )
    return index


def _pole_sign(pole: Pole) -> float:
    if pole == "+":
        return 1.0
    if pole == "-":
        return -1.0
    raise ValueError(f"pole must be '+' or '-', got {pole!r}")


def _centred(lay: LayerAnatomy) -> bool:
    return any(
        norm is not None and norm.centred
        for norm in (lay.mixer_in_norm, lay.mixer_out_norm, lay.mlp_in_norm, lay.mlp_out_norm)
    )


def _gain(norm: Norm | None) -> torch.Tensor | None:
    return None if norm is None else norm.gain(device="cpu")


def _unit(rows: torch.Tensor) -> torch.Tensor:
    return rows / rows.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _as_written(lay: LayerAnatomy, write: torch.Tensor, gain: torch.Tensor | None, *, scalar: bool) -> torch.Tensor:
    """Columns ``[d, n]`` as the residual sees them: centred under
    LayerNorms, times an output norm's gain and the layer scalar."""
    if _centred(lay):
        write = write - write.mean(0, keepdim=True)
    if gain is not None:
        write = gain[:, None] * write
    return write * lay.scale() if scalar else write


def _as_read(lay: LayerAnatomy, rows: torch.Tensor, norm: Norm | None) -> torch.Tensor:
    """Rows ``[n, d]`` read at a norm's input: times its gain, centred under
    LayerNorms."""
    gain = _gain(norm)
    if gain is not None:
        rows = rows * gain
    return rows - rows.mean(-1, keepdim=True) if _centred(lay) else rows


# -- neurons ----------------------------------------------------------------------

def _down_columns(mlp: DenseMLP | SparseMLP, columns: slice | torch.Tensor) -> torch.Tensor:
    """``W_down[:, columns]`` ``[d, k]`` over a dense MLP or a sparse layer's
    neurons (``e·I + i`` routed, then the shared expert's)."""
    if isinstance(mlp, DenseMLP):
        return _rows(proj_weight(mlp.down).T, columns).T
    ids = torch.arange(mlp.d_ff)[columns]
    routed = mlp.n_experts * mlp.expert_dim
    out = torch.empty(int(mlp.down.shape[1]), len(ids), dtype=torch.float32)
    inside = ids < routed
    if bool(inside.any()):
        e, i = ids[inside] // mlp.expert_dim, ids[inside] % mlp.expert_dim
        out[:, inside] = mlp.down.detach()[e, :, i].to(device="cpu", dtype=torch.float32).T
    if bool((~inside).any()):
        assert mlp.shared is not None
        out[:, ~inside] = _rows(proj_weight(mlp.shared.down).T, ids[~inside] - routed).T
    return out


def _writes(lay: LayerAnatomy, columns: slice | torch.Tensor) -> torch.Tensor:
    return _as_written(lay, _down_columns(lay.mlp, columns), _gain(lay.mlp_out_norm), scalar=True)


def neuron_writes(lay: LayerAnatomy) -> torch.Tensor:
    """Every neuron's ``+``-pole write, ``[d_model, d_ff]`` (column ``n``)."""
    return _writes(lay, slice(None))


def neuron_write(lay: LayerAnatomy, n: int) -> torch.Tensor:
    """Neuron ``n``'s ``+``-pole write ``s · γ_out ⊙ W_down[:, n]``, ``[d_model]``."""
    n = _check("neuron", n, lay.d_ff, lay.layer)
    return _writes(lay, slice(n, n + 1))[:, 0]


def _gate_up_rows(mlp: DenseMLP | SparseMLP, rows: slice) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(mlp, DenseMLP):
        a = _rows(proj_weight(mlp.gate), rows)
        return a, None if mlp.up is None else _rows(proj_weight(mlp.up), rows)
    ids = torch.arange(mlp.d_ff)[rows]
    routed = mlp.n_experts * mlp.expert_dim
    d = int(mlp.gate_up.shape[2])
    a = torch.empty(len(ids), d, dtype=torch.float32)
    b = torch.empty(len(ids), d, dtype=torch.float32)
    inside = ids < routed
    if bool(inside.any()):
        e, i = ids[inside] // mlp.expert_dim, ids[inside] % mlp.expert_dim
        gate_up = mlp.gate_up.detach()
        a[inside] = gate_up[e, i].to(device="cpu", dtype=torch.float32)
        b[inside] = gate_up[e, mlp.expert_dim + i].to(device="cpu", dtype=torch.float32)
    if bool((~inside).any()):
        assert mlp.shared is not None and mlp.shared.up is not None
        shared = ids[~inside] - routed
        a[~inside] = _rows(proj_weight(mlp.shared.gate), shared)
        b[~inside] = _rows(proj_weight(mlp.shared.up), shared)
    return a, b


def _read_rows(lay: LayerAnatomy, rows: slice) -> tuple[torch.Tensor, torch.Tensor]:
    a, b = _gate_up_rows(lay.mlp, rows)
    a = _unit(_as_read(lay, a, lay.mlp_in_norm))
    if b is None:  # ungated: one read row, the activation's own input
        return a, torch.zeros_like(a)
    return a, _unit(_as_read(lay, b, lay.mlp_in_norm))


def neuron_read_rows(lay: LayerAnatomy) -> tuple[torch.Tensor, torch.Tensor]:
    """``(â, b̂)``: every neuron's unit gate and up rows times ``γ_in``,
    ``[d_ff, d_model]`` (an ungated MLP's ``b̂`` is zero)."""
    return _read_rows(lay, slice(None))


def neuron_reads(lay: LayerAnatomy, pole: Pole) -> torch.Tensor:
    """Every neuron's read direction ``â ± b̂`` for ``pole``, ``[d_ff, d_model]``
    (ungated: ``±â``)."""
    sign = _pole_sign(pole)
    a, b = neuron_read_rows(lay)
    return a + sign * b if lay.mlp.poles == 2 else sign * a


def neuron_read(lay: LayerAnatomy, n: int, pole: Pole) -> torch.Tensor:
    """Neuron ``n``'s read direction for ``pole``: ``â + b̂`` or ``â − b̂``
    (ungated: ``±â``), ``[d_model]``."""
    n = _check("neuron", n, lay.d_ff, lay.layer)
    sign = _pole_sign(pole)
    a, b = _read_rows(lay, slice(n, n + 1))
    return a[0] + sign * b[0] if lay.mlp.poles == 2 else sign * a[0]


# -- heads and attention neurons ------------------------------------------------------

def attn_neuron_writes(lay: LayerAnatomy) -> torch.Tensor:
    """Every output projection input coordinate's write ``γ_mix_out ⊙ W_O[:, n]``,
    ``[d_model, n_heads·head_dim]``, as it lands at ``mid`` (before the
    layer scalar)."""
    return _as_written(lay, _rows(proj_weight(lay.mixer.out), slice(None)), _gain(lay.mixer_out_norm), scalar=False)


def attn_neuron_write(lay: LayerAnatomy, n: int) -> torch.Tensor:
    """Attention neuron ``n``'s write ``γ_mix_out ⊙ W_O[:, n]``, ``[d_model]``."""
    n = _check("attention neuron", n, lay.mixer.width, lay.layer)
    write = _rows(proj_weight(lay.mixer.out).T, slice(n, n + 1)).T
    return _as_written(lay, write, _gain(lay.mixer_out_norm), scalar=False)[:, 0]


def head_write_matrix(lay: LayerAnatomy, h: int) -> torch.Tensor:
    """Head ``h``'s write ``γ_mix_out ⊙ W_O[:, h·hd:(h+1)·hd]``,
    ``[d_model, head_dim]``: ``W_O^h z`` for the head's output ``z`` as it
    lands at ``mid``."""
    mixer = lay.mixer
    h = _check("head", h, mixer.n_heads, lay.layer)
    hd = mixer.head_dim
    write = _rows(proj_weight(mixer.out).T, slice(h * hd, (h + 1) * hd)).T
    return _as_written(lay, write, _gain(lay.mixer_out_norm), scalar=False).contiguous()


def _conv_taps(mix: torch.nn.Module) -> torch.Tensor:
    """A DeltaNet's convolution summed over its taps, per channel ``[C]``:
    the weight reads' stand-in for a token held over the window."""
    conv = cast(torch.nn.Conv1d, getattr(mix, "conv1d"))
    return conv.weight.detach().to(device="cpu", dtype=torch.float32).flatten(1).sum(1)


def _delta_rows(lay: LayerAnatomy) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A DeltaNet's query, key and value rows ``[C_q, d]``, ``[C_k, d]``,
    ``[C_v, d]``, each times its channel's summed taps (fp32 CPU, before any
    norm gain)."""
    mix = lay.mixer.module
    fused = getattr(mix, "in_proj_qkv", None)
    if fused is not None:
        qkv = _rows(fused.weight, slice(None))
    else:
        qkv = torch.cat([
            _rows(getattr(mix, f"{side}_proj").weight, slice(None)) for side in "qkv"
        ])
    qkv = qkv * _conv_taps(mix)[:, None]
    key_width = lay.mixer.n_kv_heads * lay.mixer.key_dim
    q, k, v = qkv.split([key_width, key_width, lay.mixer.width])
    return q, k, v


class AttnRows(NamedTuple):
    """Every attention neuron's read rows at the mixer's input, ``[n, d]``,
    times its input norm's gain: ``value`` (at the positions its head
    attends to) and ``gate`` (at its own)."""

    value: torch.Tensor
    gate: torch.Tensor


def attn_neuron_rows(lay: LayerAnatomy) -> AttnRows:
    """The value and gate rows of a gated layer's attention neurons."""
    mixer = lay.mixer
    if not mixer.gated:
        raise UnitIndexError(f"layer {lay.layer}'s mixer is not gated: it has no attention neurons")
    mix, hd = mixer.module, mixer.head_dim
    if mixer.deltanet:
        value = _delta_rows(lay)[2]
        z = getattr(mix, "in_proj_z", None) or getattr(mix, "g_proj")
        gate = _rows(z.weight, slice(None))
    else:
        heads = torch.arange(mixer.n_heads)
        kv = heads // max(1, mixer.n_heads // mixer.n_kv_heads)
        v_proj = getattr(mix, "v_proj", None) or getattr(mix, "k_proj")
        rows = (kv[:, None] * hd + torch.arange(hd)).flatten()
        value = _rows(v_proj.weight, rows)
        own = getattr(mix, "attn_gate", None)
        if own is not None:
            gate = _rows(own.weight, slice(None))
        else:
            q = _rows(getattr(mix, "q_proj").weight, slice(None))
            gate = q.view(mixer.n_heads, 2 * hd, -1)[:, hd:].reshape(-1, q.shape[-1])
    return AttnRows(
        value=_as_read(lay, value, lay.mixer_in_norm),
        gate=_as_read(lay, gate, lay.mixer_in_norm),
    )


class QueryRows(NamedTuple):
    """Every query neuron's rows at the mixer's input, ``[n, d]``, times the
    input norm's gain and the convolution's summed taps: ``key`` (writes
    its slot) and ``query`` (reads it back)."""

    key: torch.Tensor
    query: torch.Tensor


def query_neuron_rows(lay: LayerAnatomy) -> QueryRows:
    """The key and query rows of a DeltaNet layer's query neurons."""
    if not lay.mixer.deltanet:
        raise UnitIndexError(f"layer {lay.layer} is not a Gated DeltaNet layer: it has no query neurons")
    q, k, _v = _delta_rows(lay)
    return QueryRows(
        key=_as_read(lay, k, lay.mixer_in_norm), query=_as_read(lay, q, lay.mixer_in_norm),
    )


# -- dense head inputs ------------------------------------------------------------

class HeadReads(NamedTuple):
    """One query head's read rows as the residual sees them, ``[head_dim, d_model]``."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor


def head_read_rows(spec: BlockSpec, h: int) -> HeadReads:
    """Head ``h``'s query, key and value rows times ``γ_attn`` (its KV head's
    for k, v), on a dense block's description."""
    attn = spec.attn
    h = _check("head", h, attn.n_heads, spec.layer)
    hd = attn.head_dim
    kv = attn.kv_head(h)
    gain = spec.attn_in_norm.gain(device="cpu")
    rows = slice(kv * hd, (kv + 1) * hd)
    key = _rows(attn.k.weight, rows) * gain
    value = key.clone() if attn.v is None else _rows(attn.v.weight, rows) * gain
    return HeadReads(
        query=_rows(attn.q.weight, slice(h * hd, (h + 1) * hd)) * gain,
        key=key,
        value=value,
    )


__all__ = [
    "AttnRows",
    "HeadReads",
    "Pole",
    "QueryRows",
    "UnitIndexError",
    "attn_neuron_rows",
    "attn_neuron_write",
    "attn_neuron_writes",
    "head_read_rows",
    "head_write_matrix",
    "neuron_read",
    "neuron_read_rows",
    "neuron_reads",
    "neuron_write",
    "neuron_writes",
    "query_neuron_rows",
]
