"""Every decoder layer's anatomy: what reads, gates and ablates units consume.

:mod:`drowse.model.blocks` describes a *dense* block exactly enough for lens
transport and refuses everything else.  Units need less: where each part
sits, which norm surrounds it, and how wide each unit population is.  This
module reads that from the module tree for every family neuron-lens
catalogs, following its ``anatomy.parts`` (``neuron_lens/anatomy.py``), so a
family built from known parts needs no branch of its own.

Three layouts of norms, by which modules a layer has:

- **pre-norm**: the mixer reads ``input_layernorm``, the MLP
  ``post_attention_layernorm`` (Qwen3, Qwen3.5, GPT-NeoX's parallel blocks,
  Olmo Hybrid's DeltaNet layers); GPT-2 names them ``ln_1`` and ``ln_2``;
- **sandwich** (Gemma): ``post_attention_layernorm`` norms the mixer's output,
  ``pre_feedforward_layernorm`` the MLP's input and
  ``post_feedforward_layernorm`` its output, and Gemma 4's ``layer_scalar``
  multiplies the layer's output;
- **outputs only** (OLMo 3, Olmo Hybrid's attention layers): no
  ``input_layernorm``; ``post_attention_layernorm`` and
  ``post_feedforward_layernorm`` norm the sublayers' outputs, and each sublayer
  reads the residual itself.

The mixer is softmax attention (``self_attn``; GPT-NeoX's ``attention``,
GPT-2's ``attn``) or a Gated DeltaNet (``linear_attn``).  Either writes through
one output projection (``o_proj``, ``out_proj``, ``dense``, ``c_proj``) whose
input is its heads' outputs side by side: a DeltaNet's heads are its value
heads.  A *gated* mixer multiplies each
of those coordinates by its own gate (Qwen3.5's attention, whose ``q_proj``
holds per head the query rows and then the gate's; every DeltaNet's
``silu(z)``), so each coordinate is an attention neuron.

The MLP is dense (``gate``/``up``/``down``; GPT-NeoX's ungated
``dense_h_to_4h``/``dense_4h_to_h`` and GPT-2's ``c_fc``/``c_proj``, one pole)
or sparse (routed experts in
3-D ``gate_up_proj``/``down_proj`` tensors, a top-k router, and Qwen3.5's
shared expert behind a sigmoid gate): a sparse layer's neurons are its
experts' side by side, then the shared expert's, ``n = e · I + i``.

A projection is an ``nn.Linear`` or GPT-2's ``Conv1D``, which computes
``x @ W + b`` with ``W`` stored ``[in, out]``: :func:`proj_weight` gives
either as ``[out, in]``, and :func:`proj_in` / :func:`proj_out` their widths.
GPT-2's fused ``c_attn`` holds the query, key and value blocks one after
another, each ``n_heads · head_dim`` wide (GPT-NeoX's interleaves them per
head).

Discovery reads module presence and shapes; only norm gains probe (the
``1 + w`` convention, :func:`drowse.model.blocks._norm_spec`).  What a
family's layer holds that this does not name is simply not a unit.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch
import torch.nn as nn

from drowse.errors import UnsupportedBlockError
from drowse.model.arch import get_layers

MixerKind = Literal["attention", "deltanet"]


def _conv1d() -> type | None:
    try:
        from transformers.pytorch_utils import Conv1D
    except ImportError:  # pragma: no cover - transformers always has it
        return None
    return Conv1D


_CONV1D = _conv1d()


def _is_conv1d(module: Any) -> bool:
    return _CONV1D is not None and isinstance(module, _CONV1D)


def proj_weight(module: nn.Module) -> torch.Tensor:
    """A projection's weight as ``[out, in]``: an ``nn.Linear``'s own, a
    ``Conv1D``'s transposed (a view, no copy)."""
    weight = cast(torch.Tensor, module.weight)
    return weight.T if _is_conv1d(module) else weight


def proj_in(module: nn.Module) -> int:
    """A projection's input width."""
    return int(proj_weight(module).shape[1])


def proj_out(module: nn.Module) -> int:
    """A projection's output width."""
    return int(proj_weight(module).shape[0])


@dataclass(frozen=True, eq=False)
class Norm:
    """A residual norm: an RMSNorm (``x·rsqrt(mean(x²)+eps)·(offset + w)``) or
    GPT-NeoX's LayerNorm (``centred``: it subtracts the mean first)."""

    module: nn.Module
    dim: int
    centred: bool
    offset: float
    weighted: bool

    def gain(
        self, *, device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """The per-channel multiplier ``offset + w``, ``[dim]``."""
        weight = getattr(self.module, "weight", None)
        if not self.weighted or not isinstance(weight, torch.Tensor):
            return torch.ones(self.dim, dtype=dtype, device=device)
        return weight.detach().to(device=device, dtype=dtype) + self.offset

    @property
    def eps(self) -> float:
        eps = getattr(self.module, "variance_epsilon", getattr(self.module, "eps", 1e-6))
        return float(eps)

    def rscale(self, x: torch.Tensor) -> torch.Tensor:
        """``rsqrt`` of the norm's denominator at each row of ``x`` (fp32,
        ``[...]``): the per-position scale the LN rule holds constant."""
        xf = x.float()
        if self.centred:
            xf = xf - xf.mean(-1, keepdim=True)
        return torch.rsqrt(xf.pow(2).mean(-1) + self.eps)


@dataclass(frozen=True, eq=False)
class Mixer:
    """A layer's token mixer, as its units see it."""

    module: nn.Module
    kind: MixerKind
    #: The output projection (``nn.Linear`` or ``Conv1D``, :func:`proj_weight`):
    #: its input is the heads' outputs side by side.
    out: nn.Module
    #: Heads writing through ``out`` (a DeltaNet's value heads).
    n_heads: int
    #: A head's width at ``out``'s input (a DeltaNet's value head size).
    head_dim: int
    #: Key-value heads (a DeltaNet's key heads).
    n_kv_heads: int
    #: A query or key head's width (a DeltaNet's ``d_k``; else ``head_dim``).
    key_dim: int
    #: Each ``out`` input coordinate has its own gate: an attention neuron.
    gated: bool
    #: Gated attention's gate rows sit in ``q_proj``, per head after the query's.
    gate_in_q: bool

    @property
    def width(self) -> int:
        """``out``'s input width, ``n_heads · head_dim``."""
        return self.n_heads * self.head_dim

    @property
    def deltanet(self) -> bool:
        return self.kind == "deltanet"

    def kv_head(self, head: int) -> int:
        """The key-value (DeltaNet: key) head head ``head`` reads."""
        return head // max(1, self.n_heads // self.n_kv_heads)

    @property
    def query_width(self) -> int:
        """A DeltaNet's query neurons, ``key heads · d_k`` (0 for attention)."""
        return self.n_kv_heads * self.key_dim if self.deltanet else 0


@dataclass(frozen=True, eq=False)
class DenseMLP:
    """``down(act(gate(x)) · up(x))``, or ungated ``down(act(gate(x)))``
    (GPT-NeoX: ``up`` is ``None``, one pole)."""

    module: nn.Module
    #: Projections, ``nn.Linear`` or ``Conv1D`` (:func:`proj_weight`).
    gate: nn.Module
    up: nn.Module | None
    down: nn.Module
    act: Callable[[torch.Tensor], torch.Tensor]
    d_ff: int

    @property
    def poles(self) -> int:
        """Two for a gated MLP (``up`` takes both signs), one ungated."""
        return 2 if self.up is not None else 1


@dataclass(frozen=True, eq=False)
class SparseMLP:
    """Routed experts and an optional shared expert (Qwen3-MoE, Qwen3.5)."""

    module: nn.Module
    router: nn.Module
    #: ``gate_up_proj`` ``[E, 2I, d]`` and ``down_proj`` ``[E, d, I]``.
    experts: nn.Module
    n_experts: int
    expert_dim: int
    top_k: int
    act: Callable[[torch.Tensor], torch.Tensor]
    shared: DenseMLP | None
    #: The shared expert's sigmoid gate (``None``: it always writes in full).
    shared_gate: nn.Linear | None

    @property
    def d_ff(self) -> int:
        """Neurons: ``E · I`` routed, then the shared expert's."""
        return self.n_experts * self.expert_dim + (0 if self.shared is None else self.shared.d_ff)

    @property
    def poles(self) -> int:
        return 2

    @property
    def gate_up(self) -> torch.Tensor:
        return cast(torch.Tensor, getattr(self.experts, "gate_up_proj"))

    @property
    def down(self) -> torch.Tensor:
        return cast(torch.Tensor, getattr(self.experts, "down_proj"))


MLP = DenseMLP | SparseMLP


@dataclass(frozen=True, eq=False)
class LayerAnatomy:
    """One decoder layer's parts (module docstring)."""

    layer: int
    module: nn.Module
    #: The mixer's input norm (``None``: it reads the residual itself).
    mixer_in_norm: Norm | None
    #: The norm on the mixer's output (sandwich and outputs-only layers).
    mixer_out_norm: Norm | None
    #: The MLP's input norm (``None``: it reads the residual itself).
    mlp_in_norm: Norm | None
    #: The norm on the MLP's output.
    mlp_out_norm: Norm | None
    mixer: Mixer
    mlp: MLP
    #: What multiplies the layer's output (Gemma 4's ``layer_scalar``).
    scalar: torch.Tensor | None
    #: Both sublayers read the layer's input (GPT-NeoX).
    parallel: bool

    @property
    def mid_point(self) -> nn.Module:
        """The module whose input is the residual the MLP reads (``mid``): its
        input norm, or the MLP where it has none.  A forward pre-hook there
        sees ``mid`` as ``args[0]``."""
        return self.mlp_in_norm.module if self.mlp_in_norm is not None else self.mlp.module

    @property
    def sparse(self) -> bool:
        return isinstance(self.mlp, SparseMLP)

    @property
    def centred(self) -> bool:
        """Whether the residual's norms here are LayerNorms (GPT-2, GPT-NeoX):
        each subtracts its input's mean, so the mean of a write reaches no
        reader, and writes and cotangents are read centred over ``d``."""
        return any(
            norm is not None and norm.centred
            for norm in (self.mixer_in_norm, self.mixer_out_norm, self.mlp_in_norm, self.mlp_out_norm)
        )

    @property
    def d_ff(self) -> int:
        return self.mlp.d_ff

    def scale(self) -> float:
        """The per-layer residual multiplier (1.0 when the layer has none)."""
        return 1.0 if self.scalar is None else float(self.scalar.detach().reshape(()))


@dataclass(frozen=True, eq=False)
class Anatomy:
    """The model's layers, the residual's first term and the final norm."""

    embed: nn.Embedding
    embed_scale: float
    d_model: int
    layers: tuple[LayerAnatomy, ...]
    final_norm: Norm

    @property
    def n_layers(self) -> int:
        return len(self.layers)


# -- discovery --------------------------------------------------------------------

_ANATOMIES: weakref.WeakKeyDictionary[nn.Module, tuple[tuple[tuple[nn.Module, type], ...], Anatomy]] = (
    weakref.WeakKeyDictionary()
)
_LOCK = threading.Lock()


def model_anatomy(model: Any) -> Anatomy:
    """Describe ``model``'s layers, or raise
    :class:`~drowse.errors.UnsupportedBlockError` for a layer whose mixer,
    MLP or norms are none of the known parts.

    Memoized per live model (as :func:`~drowse.model.blocks.model_spec`); the
    first call probes each norm on a small CPU-sized input on the model's
    device, so make it inside the session's exclusive section.
    """
    from drowse.model.blocks import _structure

    model = getattr(model, "_orig_mod", model)
    structure = _structure(model)
    with _LOCK:
        cached = _ANATOMIES.get(model)
    if cached is not None and cached[0] == structure:
        return cached[1]
    found = _discover(model)
    with _LOCK:
        _ANATOMIES[model] = (structure, found)
    return found


def _discover(model: Any) -> Anatomy:
    from drowse.model.blocks import _embed_scale
    from drowse.model.readout import get_final_norm

    embed = model.get_input_embeddings()
    if not isinstance(embed, nn.Embedding):
        raise UnsupportedBlockError(
            f"input embedding is {type(embed).__name__}, not an nn.Embedding"
        )
    d_model = int(embed.weight.shape[1])
    layers = tuple(
        _layer(index, block, d_model) for index, block in enumerate(get_layers(model))
    )
    final = _norm(get_final_norm(model), d_model, "final norm", None)
    if final is None:  # pragma: no cover - get_final_norm raises first
        raise UnsupportedBlockError("the model has no final norm")
    return Anatomy(
        embed=embed, embed_scale=_embed_scale(embed), d_model=d_model, layers=layers,
        final_norm=final,
    )


_LAYERS: weakref.WeakKeyDictionary[nn.Module, LayerAnatomy] = weakref.WeakKeyDictionary()


def layer_anatomy(block: nn.Module, index: int, d_model: int) -> LayerAnatomy:
    """One decoder layer's anatomy from its module alone (memoized per
    module), for a caller holding a layer but not its model."""
    with _LOCK:
        hit = _LAYERS.get(block)
    if hit is not None and hit.layer == index:
        return hit
    found = _layer(index, block, d_model)
    with _LOCK:
        _LAYERS[block] = found
    return found


def _child(module: nn.Module, path: str) -> Any:
    for name in path.split("."):
        module = getattr(module, name, None)  # type: ignore[assignment]
        if module is None:
            return None
    return module


def _norm(module: Any, dim: int, where: str, layer: int | None) -> Norm | None:
    if module is None:
        return None
    if isinstance(module, nn.LayerNorm):
        return Norm(
            module=module, dim=dim, centred=True, offset=0.0,
            weighted=module.weight is not None,
        )
    from drowse.model.blocks import _norm_spec

    spec = _norm_spec(module, dim, where, layer=layer)
    return Norm(
        module=module, dim=dim, centred=False, offset=spec.offset, weighted=spec.weighted,
    )


def _layer(index: int, block: nn.Module, d_model: int) -> LayerAnatomy:
    has = lambda path: _child(block, path) is not None  # noqa: E731
    pre_ffn = next((n for n in ("pre_feedforward_layernorm", "ffn_layernorm") if has(n)), None)
    names: tuple[str | None, str | None, str | None, str | None]
    if pre_ffn is not None:
        names = ("input_layernorm", "post_attention_layernorm", pre_ffn, "post_feedforward_layernorm")
    elif has("ln_1"):  # GPT-2's pre-norm
        names = ("ln_1", None, "ln_2", None)
    elif not has("input_layernorm"):
        names = (None, "post_attention_layernorm", None, "post_feedforward_layernorm")
    else:
        names = ("input_layernorm", None, "post_attention_layernorm", None)
    where = ("mixer input norm", "mixer output norm", "MLP input norm", "MLP output norm")
    n1, post1, n2, post2 = (
        None if name is None else _norm(_child(block, name), d_model, w, index)
        for name, w in zip(names, where, strict=True)
    )
    mixer_name = next((m for m in ("linear_attn", "self_attn", "attention", "attn") if has(m)), None)
    if mixer_name is None:
        raise UnsupportedBlockError(
            "layer has no attention or Gated DeltaNet mixer ('self_attn', "
            "'linear_attn', 'attention', 'attn')",
            layer=index,
        )
    mlp_module = _child(block, "mlp")
    if not isinstance(mlp_module, nn.Module):
        raise UnsupportedBlockError("layer has no 'mlp'", layer=index)
    scalar = getattr(block, "layer_scalar", None)
    return LayerAnatomy(
        layer=index,
        module=block,
        mixer_in_norm=n1,
        mixer_out_norm=post1,
        mlp_in_norm=n2,
        mlp_out_norm=post2,
        mixer=_mixer(index, _child(block, mixer_name), mixer_name, d_model),
        mlp=_mlp(index, mlp_module, d_model),
        scalar=scalar if isinstance(scalar, torch.Tensor) and scalar.numel() == 1 else None,
        parallel=bool(getattr(block, "use_parallel_residual", False)),
    )


def _linear(module: Any, what: str, layer: int) -> nn.Linear:
    if not isinstance(module, nn.Linear):
        raise UnsupportedBlockError(f"{what} is missing or not an nn.Linear", layer=layer)
    return cast(nn.Linear, _projection(module, what, layer))


def _projection(module: Any, what: str, layer: int) -> nn.Module:
    """An ``nn.Linear`` or ``Conv1D`` holding real weights."""
    if not (isinstance(module, nn.Linear) or _is_conv1d(module)):
        raise UnsupportedBlockError(
            f"{what} is missing or not an nn.Linear or Conv1D", layer=layer,
        )
    if not module.weight.is_floating_point():
        # bitsandbytes' Linear4bit / Linear8bitLt subclass nn.Linear but hold
        # packed integer weights: reading their rows would read bytes.
        raise UnsupportedBlockError(
            f"{what} holds quantized weights ({type(module).__name__}, "
            f"{module.weight.dtype}); the anatomy reads real weights",
            layer=layer,
        )
    return module


def _mixer(index: int, mix: nn.Module, name: str, d_model: int) -> Mixer:
    out_name = next(
        (p for p in ("o_proj", "out_proj", "dense", "c_proj") if _child(mix, p) is not None), None,
    )
    if out_name is None:
        raise UnsupportedBlockError(f"'{name}' has no output projection", layer=index)
    out = _projection(_child(mix, out_name), f"{name}.{out_name}", index)
    if name == "linear_attn":
        n_v = int(getattr(mix, "num_v_heads"))
        n_k = int(getattr(mix, "num_k_heads"))
        dv = int(getattr(mix, "head_v_dim"))
        dk = int(getattr(mix, "head_k_dim"))
        if proj_in(out) != n_v * dv:
            raise UnsupportedBlockError(
                f"DeltaNet output projection takes {proj_in(out)}, not "
                f"{n_v} value heads x {dv}",
                layer=index,
            )
        return Mixer(
            module=mix, kind="deltanet", out=out, n_heads=n_v, head_dim=dv,
            n_kv_heads=n_k, key_dim=dk, gated=True, gate_in_q=False,
        )
    hd = getattr(mix, "head_dim", None) or getattr(mix, "head_size", None)
    if not isinstance(hd, int) or hd <= 0:
        raise UnsupportedBlockError(f"'{name}' exposes no head size", layer=index)
    heads, rem = divmod(proj_in(out), hd)
    if rem:
        raise UnsupportedBlockError(
            f"attention output projection takes {proj_in(out)}, not a "
            f"multiple of head_dim {hd}",
            layer=index,
        )
    # Fused query, key and value: GPT-NeoX's per head, GPT-2's as three blocks.
    fused_name = next((p for p in ("query_key_value", "c_attn") if _child(mix, p) is not None), None)
    if fused_name is not None:
        fused = _projection(_child(mix, fused_name), f"{name}.{fused_name}", index)
        if proj_out(fused) != 3 * heads * hd:
            raise UnsupportedBlockError(
                f"fused qkv projection has {proj_out(fused)} rows, not query, key and "
                f"value for {heads} heads of {hd}",
                layer=index,
            )
        return Mixer(
            module=mix, kind="attention", out=out, n_heads=heads, head_dim=hd,
            n_kv_heads=heads, key_dim=hd, gated=False, gate_in_q=False,
        )
    q = _linear(_child(mix, "q_proj"), f"{name}.q_proj", index)
    k = _linear(_child(mix, "k_proj"), f"{name}.k_proj", index)
    gate_in_q = q.out_features == 2 * heads * hd
    own_gate = _child(mix, "attn_gate") is not None
    if not gate_in_q and q.out_features != heads * hd:
        raise UnsupportedBlockError(
            f"q projection has {q.out_features} rows for {heads} heads of {hd}",
            layer=index,
        )
    return Mixer(
        module=mix, kind="attention", out=out, n_heads=heads, head_dim=hd,
        n_kv_heads=max(1, k.out_features // hd), key_dim=hd,
        gated=gate_in_q or own_gate, gate_in_q=gate_in_q,
    )


def _mlp(index: int, mlp: nn.Module, d_model: int) -> MLP:
    experts = _child(mlp, "experts")
    if experts is not None:
        gate_up = getattr(experts, "gate_up_proj", None)
        down = getattr(experts, "down_proj", None)
        router = _child(mlp, "gate")
        if not (isinstance(gate_up, torch.Tensor) and isinstance(down, torch.Tensor)) or router is None:
            raise UnsupportedBlockError(
                "sparse MLP without fused 3-D expert weights ('experts.gate_up_proj', "
                "'experts.down_proj') and a router ('gate')",
                layer=index,
            )
        n_experts, two_i, d = (int(s) for s in gate_up.shape)
        if d != d_model or two_i % 2 or tuple(down.shape) != (n_experts, d_model, two_i // 2):
            raise UnsupportedBlockError("expert weights do not chain d→2I, I→d", layer=index)
        top_k = getattr(router, "top_k", None)
        act = getattr(experts, "act_fn", None)
        if not isinstance(top_k, int) or not callable(act):
            raise UnsupportedBlockError("router exposes no top_k or experts no act_fn", layer=index)
        shared_module = _child(mlp, "shared_expert")
        shared = None if shared_module is None else _dense(index, shared_module, d_model)
        shared_gate = _child(mlp, "shared_expert_gate")
        return SparseMLP(
            module=mlp, router=router, experts=experts, n_experts=n_experts,
            expert_dim=two_i // 2, top_k=top_k,
            act=cast(Callable[[torch.Tensor], torch.Tensor], act), shared=shared,
            shared_gate=None if shared_gate is None else _linear(shared_gate, "mlp.shared_expert_gate", index),
        )
    return _dense(index, mlp, d_model)


def _dense(index: int, mlp: nn.Module, d_model: int) -> DenseMLP:
    gate = _child(mlp, "gate_proj")
    up: nn.Module | None = None
    if gate is not None:
        up = _linear(_child(mlp, "up_proj"), "mlp.up_proj", index)
        down = _child(mlp, "down_proj")
        act = getattr(mlp, "act_fn", None)
    elif _child(mlp, "c_fc") is not None:  # GPT-2
        gate, down = _child(mlp, "c_fc"), _child(mlp, "c_proj")
        act = getattr(mlp, "act", None)
    else:  # GPT-NeoX
        gate, down = _child(mlp, "dense_h_to_4h"), _child(mlp, "dense_4h_to_h")
        act = getattr(mlp, "act", None)
    gate = _projection(gate, "MLP input projection", index)
    down = _projection(down, "MLP output projection", index)
    if not callable(act):
        raise UnsupportedBlockError("MLP has no activation", layer=index)
    d_ff = proj_out(gate)
    if proj_in(down) != d_ff or (up is not None and proj_out(up) != d_ff):
        raise UnsupportedBlockError("MLP projections do not chain d→d_ff→d", layer=index)
    return DenseMLP(
        module=mlp, gate=gate, up=up, down=down,
        act=cast(Callable[[torch.Tensor], torch.Tensor], act), d_ff=d_ff,
    )


def experts_call(
    args: tuple[Any, ...], kwargs: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A sparse layer's experts call as ``(x [N, d], top-k index [N, k],
    top-k weights [N, k])``, passed by position or by name."""
    names = ("hidden_states", "top_k_index", "top_k_weights")
    values = (*args, *(kwargs[name] for name in names[len(args):]))
    x, idx, weight = values[:3]
    x = x.reshape(-1, x.shape[-1])
    return x, idx.reshape(x.shape[0], -1), weight.reshape(x.shape[0], -1)


__all__ = [
    "MLP",
    "Anatomy",
    "DenseMLP",
    "LayerAnatomy",
    "Mixer",
    "MixerKind",
    "Norm",
    "SparseMLP",
    "experts_call",
    "layer_anatomy",
    "model_anatomy",
    "proj_in",
    "proj_out",
    "proj_weight",
]
