"""The anatomy every unit reads: each family's mixers, MLPs and norms, and
the mid point whose input is the residual the MLP reads."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from drowse.model.anatomy import (
    DenseMLP,
    SparseMLP,
    model_anatomy,
    proj_in,
    proj_out,
    proj_weight,
)
from tests.support.anatomy import UNIT_FAMILIES, tiny_model
from tests.support.blocks import tiny_dense_model

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def test_every_family_is_described() -> None:
    kinds = {}
    for model_type in UNIT_FAMILIES:
        anatomy = model_anatomy(tiny_model(model_type))
        kinds[model_type] = [
            (lay.mixer.kind, lay.mixer.gated, type(lay.mlp).__name__) for lay in anatomy.layers
        ]
    hybrid = [("deltanet", True), ("deltanet", True), ("attention", True), ("deltanet", True)]
    assert [k[:2] for k in kinds["qwen3_5_text"]] == hybrid
    assert {k[2] for k in kinds["qwen3_5_moe_text"]} == {"SparseMLP"}
    # Olmo Hybrid's attention is ungated: only its DeltaNet layers have attention neurons.
    assert [k[1] for k in kinds["olmo_hybrid"]] == [True, True, False, True]
    assert {k for k in kinds["qwen3_moe"]} == {("attention", False, "SparseMLP")}
    assert {k for k in kinds["gpt_neox"]} == {("attention", False, "DenseMLP")}
    assert {k for k in kinds["gpt2"]} == {("attention", False, "DenseMLP")}


def test_norm_layouts_and_widths() -> None:
    olmo = model_anatomy(tiny_model("olmo3")).layers[0]
    assert olmo.mixer_in_norm is None and olmo.mlp_in_norm is None
    assert olmo.mixer_out_norm is not None and olmo.mlp_out_norm is not None
    assert olmo.mid_point is olmo.mlp.module
    neox = model_anatomy(tiny_model("gpt_neox")).layers[1]
    assert neox.parallel and neox.mlp_in_norm is not None and neox.mlp_in_norm.centred
    assert isinstance(neox.mlp, DenseMLP) and neox.mlp.poles == 1
    q35 = model_anatomy(tiny_model("qwen3_5_moe_text"))
    delta, attn = q35.layers[0].mixer, q35.layers[2].mixer
    assert (delta.n_heads, delta.head_dim, delta.n_kv_heads, delta.key_dim) == (4, 8, 2, 8)
    assert delta.query_width == 16 and attn.query_width == 0 and attn.gate_in_q
    mlp = q35.layers[0].mlp
    assert isinstance(mlp, SparseMLP)
    assert (mlp.n_experts, mlp.expert_dim, mlp.top_k, mlp.d_ff) == (4, 12, 2, 4 * 12 + 12)
    assert mlp.shared is not None and mlp.shared_gate is not None
    # Qwen3.5's zero-centred norms scale by 1 + w.
    norm = q35.layers[0].mlp_in_norm
    assert norm is not None and norm.offset == 1.0
    weight = norm.module.weight
    assert isinstance(weight, torch.Tensor)
    torch.testing.assert_close(norm.gain(), 1 + weight.float())


def test_gpt2_reads_through_its_conv1d_projections() -> None:
    """GPT-2's ``Conv1D`` stores ``W`` as ``[in, out]``: the anatomy finds its
    parts under GPT-2's names, and ``proj_weight`` turns each projection into
    the ``[out, in]`` an ``nn.Linear`` would hold, so ``x @ Wᵀ + b`` is the
    module's own output."""
    model = tiny_model("gpt2")
    block = model.transformer.h[1]
    lay = model_anatomy(model).layers[1]
    assert lay.mixer_in_norm is not None and lay.mixer_in_norm.module is block.ln_1
    assert lay.mlp_in_norm is not None and lay.mid_point is block.ln_2
    assert lay.mixer_in_norm.centred and lay.mixer_out_norm is None and lay.mlp_out_norm is None
    assert not lay.parallel
    mixer = lay.mixer
    assert mixer.out is block.attn.c_proj
    assert (mixer.n_heads, mixer.head_dim, mixer.n_kv_heads, mixer.gated) == (4, 8, 4, False)
    assert isinstance(lay.mlp, DenseMLP)
    assert lay.mlp.gate is block.mlp.c_fc and lay.mlp.up is None and lay.mlp.down is block.mlp.c_proj
    assert (lay.mlp.d_ff, lay.mlp.poles) == (48, 1)
    x = torch.randn(5, 48, generator=torch.Generator().manual_seed(0))
    for module, width in ((block.attn.c_attn, 32), (block.attn.c_proj, 32), (block.mlp.c_fc, 32),
                          (block.mlp.c_proj, 48)):
        assert proj_in(module) == width
        weight = proj_weight(module)
        assert weight.shape == (proj_out(module), width)
        torch.testing.assert_close(x[:, :width] @ weight.T + module.bias, module(x[:, :width]))
    assert proj_out(block.attn.c_attn) == 3 * 32


@pytest.mark.parametrize("model_type", ["qwen3_5_text", "olmo3", "qwen3_moe", "olmo_hybrid", "gpt2"])
def test_the_mid_point_sees_the_residual_the_mlp_reads(model_type: str) -> None:
    """A serial layer's output is its mid residual plus the MLP's write
    (through its output norm), so the mid point's input is what the lens's
    ``mid`` reads."""
    model = tiny_model(model_type)
    anatomy = model_anatomy(model)
    mids: dict[int, torch.Tensor] = {}
    mlp_outs: dict[int, torch.Tensor] = {}
    outs: dict[int, torch.Tensor] = {}
    handles = []

    def keep(store: dict[int, torch.Tensor], layer: int, *, inputs: bool) -> Any:
        def hook(_m: Any, args: Any, output: Any = None) -> None:
            value = args[0] if inputs else output
            store[layer] = value[0] if isinstance(value, tuple) else value
        return hook

    for lay in anatomy.layers:
        L = lay.layer
        handles.append(lay.mid_point.register_forward_pre_hook(keep(mids, L, inputs=True)))
        writer = lay.mlp_out_norm.module if lay.mlp_out_norm is not None else lay.mlp.module
        handles.append(writer.register_forward_hook(keep(mlp_outs, L, inputs=False)))
        handles.append(lay.module.register_forward_hook(keep(outs, L, inputs=False)))
    model(torch.arange(3, 11)[None])
    for handle in handles:
        handle.remove()
    for L in range(anatomy.n_layers):
        torch.testing.assert_close(outs[L], mids[L] + mlp_outs[L])


def test_a_dense_model_agrees_with_its_block_description() -> None:
    from drowse.model.blocks import model_spec

    model = tiny_dense_model("gemma4_text")
    anatomy, spec = model_anatomy(model), model_spec(model)
    for lay, block in zip(anatomy.layers, spec.blocks, strict=True):
        assert lay.mixer.out is block.attn.o and lay.mixer.n_heads == block.n_heads
        assert isinstance(lay.mlp, DenseMLP) and lay.mlp.down is block.mlp.down
        assert lay.mid_point is block.mlp_in_norm.module
        assert lay.mixer_out_norm is not None and block.attn_out_norm is not None
        torch.testing.assert_close(lay.mixer_out_norm.gain(), block.attn_out_norm.gain())
        assert lay.scale() == block.scale()
    assert anatomy.embed_scale == spec.embed_scale
