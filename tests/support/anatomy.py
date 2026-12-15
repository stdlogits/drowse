"""Tiny decoders of every family neuron-lens catalogs that the dense block
description refuses: hybrids (Gated DeltaNet beside gated or outputs-only
attention), sparse MLPs (routed experts, a shared expert), outputs-only
norms, GPT-NeoX's parallel blocks and GPT-2's transposed ``Conv1D``
projections.

:func:`tiny_model` builds the genuine ``transformers`` architecture from a
small config (4 layers x 32 wide, eager attention, fp32) and re-draws every
weight at random, norms near 1 (Qwen3.5's zero-centred ones near 0), so a
read that drops a gain or a gate changes the numbers.
"""

from __future__ import annotations

from typing import Any

import torch
import transformers

__all__ = ["UNIT_FAMILIES", "lay", "tiny_model"]


def lay(block: Any) -> Any:
    """A dense block description's layer anatomy (what the unit direction
    functions take)."""
    from drowse.model.anatomy import layer_anatomy

    return layer_anatomy(block.module, block.layer, block.d_model)

_BASE: dict[str, Any] = dict(
    vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    attention_dropout=0.0,
)
_LINEAR: dict[str, Any] = dict(
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
    linear_value_head_dim=8, linear_conv_kernel_dim=4,
    layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention"],
)
_MROPE: dict[str, Any] = {
    "rope_parameters": {
        "rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 0.25,
        "mrope_section": [1, 1, 0], "mrope_interleaved": True,
    },
}
_EXPERTS: dict[str, Any] = dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=12)

#: Per-family config overrides.
UNIT_FAMILIES: dict[str, dict[str, Any]] = {
    "qwen3_5_text": {**_LINEAR, **_MROPE},
    "qwen3_5_moe_text": {**_LINEAR, **_MROPE, **_EXPERTS, "shared_expert_intermediate_size": 12},
    "qwen3_moe": {**_EXPERTS, "decoder_sparse_step": 1},
    "olmo3": {
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "sliding_window": 3,
    },
    "olmo_hybrid": dict(_LINEAR),
    "gpt_neox": {"rotary_pct": 0.25, "use_parallel_residual": True},
    # GPT-2: Conv1D projections, a fused [q | k | v] c_attn, LayerNorms named ln_*.
    "gpt2": {"n_inner": 48, "activation_function": "gelu_new"},
}

_ZERO_CENTRED = ("Qwen3_5RMSNorm", "Qwen3_5MoeRMSNorm")


def tiny_model(model_type: str, *, seed: int = 0, **overrides: Any) -> Any:
    """An fp32 tiny ``model_type`` with every weight re-drawn at random."""
    settings = {**_BASE, **UNIT_FAMILIES[model_type], **overrides}
    config = transformers.AutoConfig.for_model(model_type, **settings)
    model = transformers.AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    model = model.float().eval().requires_grad_(False)
    gen = torch.Generator().manual_seed(seed)
    zero_centred = {
        f"{name}.weight" for name, module in model.named_modules()
        if type(module).__name__ in _ZERO_CENTRED
    }
    with torch.no_grad():
        for name, tensor in model.named_parameters():
            if not tensor.is_floating_point():
                continue
            noise = torch.randn(tensor.shape, generator=gen)
            if name in zero_centred:
                tensor.copy_(0.3 * noise)
            elif "norm" in name or (".ln_" in name and name.endswith(".weight")):
                tensor.copy_(0.8 + 0.3 * noise)
            elif name.endswith(("A_log", "dt_bias")):
                tensor.copy_(0.5 * noise)
            else:
                tensor.copy_(0.3 * noise)
    return model
