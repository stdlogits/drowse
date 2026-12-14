"""Units on every family neuron-lens catalogs (hybrid, sparse, outputs-only
norms, GPT-NeoX): directions from the weights, the tap's activations, the
neutral statistics and mean-ablation, each against an independent definition
on a tiny random model (:mod:`tests.support.anatomy`).

A unit's activation is the coefficient of its write in its sublayer's output,
so removing the write (a down column, an output projection column) changes
the output by exactly ``activation × write``; an expert ablated to a zero mean
is its routing weight zeroed.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from drowse.model.anatomy import SparseMLP, experts_call, model_anatomy
from drowse.model.units import (
    UnitIndexError,
    attn_neuron_rows,
    attn_neuron_write,
    head_write_matrix,
    neuron_write,
    query_neuron_rows,
)
from drowse.naming import AttnNeuronRef, ExpertRef, HeadRef, NeuronRef
from drowse.steering.hooks import SteeringManager, SteeringPlan
from drowse.units.capture import TapUnit, UnitTap
from drowse.units.runtime import UnitSite
from drowse.units.stats import UnitStatsAccumulator
from tests.support.anatomy import UNIT_FAMILIES, tiny_model

SPARSE = [f for f in UNIT_FAMILIES if f in ("qwen3_moe", "qwen3_5_moe_text")]
GATED = [f for f in UNIT_FAMILIES if f in ("qwen3_5_text", "qwen3_5_moe_text", "olmo_hybrid")]


def _ids(seed: int = 3, n: int = 10) -> torch.Tensor:
    return torch.randint(3, 64, (1, n), generator=torch.Generator().manual_seed(seed))


def _site(lay: Any, ref: Any) -> UnitSite:
    """A site with a zero mean (what the tap needs; ablation sets its own)."""
    mixer, mlp = lay.mixer, lay.mlp
    if isinstance(ref, NeuronRef):
        sparse = isinstance(mlp, SparseMLP)
        return UnitSite(ref, "neuron", ref.layer, mlp.experts if sparse else mlp.down,
                        ref.index, ref.index + 1, lay.d_ff, torch.zeros(1), sparse=sparse, anatomy=lay)
    if isinstance(ref, ExpertRef):
        return UnitSite(ref, "expert", ref.layer, mlp.experts, ref.index, ref.index + 1,
                        mlp.n_experts, torch.zeros(lay.mixer.out.out_features), sparse=True, anatomy=lay)
    if isinstance(ref, AttnNeuronRef):
        return UnitSite(ref, "attn", ref.layer, mixer.out, ref.index, ref.index + 1,
                        mixer.width, torch.zeros(1), anatomy=lay)
    hd = mixer.head_dim
    return UnitSite(ref, "head", ref.layer, mixer.out, ref.index * hd, (ref.index + 1) * hd,
                    mixer.width, torch.zeros(hd), anatomy=lay)


def _refs(an: Any) -> list[Any]:
    refs: list[Any] = []
    for lay in an.layers:
        L = lay.layer
        refs += [NeuronRef(L, 0), NeuronRef(L, lay.d_ff - 1), HeadRef(L, lay.mixer.n_heads - 1)]
        if lay.mixer.gated:
            refs.append(AttnNeuronRef(L, lay.mixer.width - 3))
        if isinstance(lay.mlp, SparseMLP):
            refs += [ExpertRef(L, e) for e in range(lay.mlp.n_experts)]
    return refs


@pytest.mark.parametrize("family", UNIT_FAMILIES)
def test_the_tap_reads_each_units_coefficient_of_its_write(family: str) -> None:
    model = tiny_model(family)
    an = model_anatomy(model)
    refs = _refs(an)
    units = [
        TapUnit(ref.qualified, _site(an.layers[ref.layer], ref),
                torch.ones(2) if isinstance(ref, (NeuronRef, AttnNeuronRef)) else torch.ones(()))
        for ref in refs
    ]
    tap = UnitTap(units, device=torch.device("cpu"), dtype=torch.float32, depth=2, scale_source="neutral")
    caps: dict[Any, Any] = {}

    def keep(key: Any) -> Any:
        def hook(_m: Any, args: Any, kwargs: Any, out: Any) -> None:
            caps[key] = (args, kwargs, out)
        return hook

    handles = []
    for lay in an.layers:
        handles.append(lay.mixer.out.register_forward_hook(keep(("out", lay.layer)), with_kwargs=True))
        module = lay.mlp.experts if isinstance(lay.mlp, SparseMLP) else lay.mlp.down
        handles.append(module.register_forward_hook(keep(("mlp", lay.layer)), with_kwargs=True))
    tap.attach()
    with torch.no_grad():
        model(_ids())
    tap.detach()
    for handle in handles:
        handle.remove()
    got = tap.values_at(0)
    assert got is not None
    raw = dict(zip(tap.names, got[1].tolist(), strict=True))
    for ref in refs:
        lay = an.layers[ref.layer]
        if isinstance(ref, (HeadRef, AttnNeuronRef)):
            args, _kw, out = caps[("out", ref.layer)]
            z = args[0][0, -1]
            if isinstance(ref, AttnNeuronRef):
                assert raw[ref.qualified] == pytest.approx(float(z[ref.index]), abs=1e-6)
                continue
            hd = lay.mixer.head_dim
            write = head_write_matrix(lay, ref.index) @ z[ref.index * hd:(ref.index + 1) * hd]
            if lay.mixer_out_norm is not None:
                write = write * lay.mixer_out_norm.rscale(out[0, -1:])[0]
            assert raw[ref.qualified] == pytest.approx(float(write.norm()), rel=1e-4, abs=1e-6)
            continue
        mlp = lay.mlp
        if not isinstance(mlp, SparseMLP):
            args, _kw, _out = caps[("mlp", ref.layer)]
            assert raw[ref.qualified] == pytest.approx(float(args[0][0, -1, ref.index]), abs=1e-6)
            continue
        args, kwargs, out = caps[("mlp", ref.layer)]
        x, idx, w = experts_call(args, kwargs)
        x, idx, w = x[-1:], idx[-1:], w[-1:]
        full = mlp.experts(x, idx, w)
        if isinstance(ref, ExpertRef):
            without = mlp.experts(x, idx, torch.where(idx == ref.index, torch.zeros_like(w), w))
            assert raw[ref.qualified] == pytest.approx(float((full - without).norm()), rel=1e-4, abs=1e-6)
            continue
        # A neuron: its down column removed, the output moves by act × column.
        routed = mlp.n_experts * mlp.expert_dim
        if ref.index >= routed:
            assert mlp.shared is not None
            shared = mlp.shared
            assert shared.up is not None
            gate = torch.sigmoid(mlp.shared_gate(x)) if mlp.shared_gate is not None else 1.0
            act = (shared.act(shared.gate(x)) * shared.up(x))[0, ref.index - routed] * gate
            assert raw[ref.qualified] == pytest.approx(float(act), rel=1e-4, abs=1e-6)
            continue
        e, i = divmod(ref.index, mlp.expert_dim)
        saved = mlp.down.data[e, :, i].clone()
        mlp.down.data[e, :, i] = 0
        without = mlp.experts(x, idx, w)
        mlp.down.data[e, :, i] = saved
        coeff = (full - without)[0] @ saved / saved.pow(2).sum()
        assert raw[ref.qualified] == pytest.approx(float(coeff), rel=1e-4, abs=1e-6)


@pytest.mark.parametrize("family", SPARSE)
def test_a_sparse_ablation_is_the_activation_replaced(family: str) -> None:
    """At a zero mean, ablating an expert zeroes its routing weight and
    ablating a neuron zeroes its gate row; the attention sink's row keeps
    the model's own output."""
    model = tiny_model(family)
    an = model_anatomy(model)
    lay = an.layers[1]
    mlp = lay.mlp
    assert isinstance(mlp, SparseMLP)
    caps: dict[str, Any] = {}

    def keep(_m: Any, args: Any, kwargs: Any, out: Any) -> None:
        caps["call"], caps["out"] = experts_call(args, kwargs), out.detach().clone()

    handle = mlp.experts.register_forward_hook(keep, with_kwargs=True)
    with torch.no_grad():
        model(_ids())
    handle.remove()
    x, idx, w = caps["call"]
    e = int(idx[3, 0])
    n = e * mlp.expert_dim + 2
    plan = SteeringPlan()
    for ref in (ExpertRef(1, e), NeuronRef(1, n)):
        site = _site(lay, ref)
        plan.add_unit_ablation(
            ref.qualified, module=site.module, start=site.start, stop=site.stop, width=site.width,
            mean=site.mean, coeff=1.0, sparse=mlp, kind=site.kind,
        )
    manager = SteeringManager()
    manager.install(plan, torch.nn.ModuleList(), torch.device("cpu"), torch.float32)
    handle = mlp.experts.register_forward_hook(keep, with_kwargs=True)
    with torch.no_grad():
        model(_ids())
    handle.remove()
    manager.clear_all()
    saved = mlp.gate_up.data[e, 2].clone()
    mlp.gate_up.data[e, 2] = 0
    with torch.no_grad():
        want = mlp.experts(x, idx, torch.where(idx == e, torch.zeros_like(w), w))
    mlp.gate_up.data[e, 2] = saved
    # The neuron is the expert's: the expert ablated whole, its neuron's term
    # rides on the expert's (both corrections are on the model's activations).
    neuron = _site(lay, NeuronRef(1, n))
    assert neuron.sparse
    torch.testing.assert_close(caps["out"][1:], (want + _neuron_extra(mlp, x, idx, w, e))[1:], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(caps["out"][0], mlp.experts(x[:1], idx[:1], w[:1])[0], rtol=1e-4, atol=1e-5)


def _neuron_extra(mlp: SparseMLP, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, e: int) -> torch.Tensor:
    """The neuron's own correction, ``−a · W_down[:, n]``, beside the expert's
    (each is computed on the model's activations)."""
    g, u = torch.nn.functional.linear(x, mlp.gate_up[e]).chunk(2, dim=-1)
    rho = (w * (idx == e)).sum(-1, keepdim=True)
    act = (mlp.act(g) * u)[:, 2:3] * rho
    return -act * mlp.down[e, :, 2]


@pytest.mark.parametrize("family", UNIT_FAMILIES)
def test_neutral_statistics_cover_every_kind(family: str) -> None:
    model = tiny_model(family)
    an = model_anatomy(model)
    acc = UnitStatsAccumulator(an, device=torch.device("cpu"), k=2)
    lens = [9, 7]
    ids = torch.randint(3, 64, (2, 9), generator=torch.Generator().manual_seed(1))
    mask = (torch.arange(9)[None] < torch.tensor(lens)[:, None]).long()
    with acc:
        acc.begin_chunk(lens)
        with torch.no_grad():
            model(input_ids=ids, attention_mask=mask)
        acc.commit_chunk()
    assert acc.failure is None
    stats = acc.finish()
    for lay in an.layers:
        row = stats.layer(lay.layer)
        assert row.neuron_scale.shape == (2, lay.d_ff) and bool((row.neuron_scale >= 0).all())
        assert row.head_mean.shape == (lay.mixer.n_heads, lay.mixer.head_dim)
        assert row.attn_scale.shape == (2, lay.mixer.width if lay.mixer.gated else 0)
        n_experts = lay.mlp.n_experts if isinstance(lay.mlp, SparseMLP) else 0
        assert row.expert_mean.shape[0] == n_experts and row.expert_scale.shape == (n_experts,)
        if lay.mixer.gated:
            assert bool((row.attn_scale > 0).any())


@pytest.mark.parametrize("family", GATED)
def test_attention_and_query_neuron_directions(family: str) -> None:
    model = tiny_model(family)
    an = model_anatomy(model)
    for lay in an.layers:
        mixer = lay.mixer
        if not mixer.gated:  # Olmo Hybrid's attention layers
            with pytest.raises(UnitIndexError, match="not gated"):
                attn_neuron_rows(lay)
        else:
            out = mixer.out.weight.detach().float()
            gain = 1.0 if lay.mixer_out_norm is None else lay.mixer_out_norm.gain(device="cpu")[:, None]
            torch.testing.assert_close(attn_neuron_write(lay, 5), (gain * out)[:, 5])
            rows = attn_neuron_rows(lay)
            assert rows.value.shape == rows.gate.shape == (mixer.width, an.d_model)
        if mixer.deltanet:
            q = query_neuron_rows(lay)
            assert q.key.shape == q.query.shape == (mixer.query_width, an.d_model)
        else:
            with pytest.raises(UnitIndexError, match="no query neurons"):
                query_neuron_rows(lay)
    sparse = isinstance(an.layers[0].mlp, SparseMLP)
    if sparse:
        mlp = an.layers[0].mlp
        assert isinstance(mlp, SparseMLP)
        e, i = 1, 3
        torch.testing.assert_close(neuron_write(an.layers[0], e * mlp.expert_dim + i), mlp.down[e, :, i].float())


def test_a_mixer_carrying_heads_and_attention_neurons_advances_the_tap_once() -> None:
    """Two hooks on the last module a forward touches (a gated mixer's heads
    and its attention neurons) still count one forward each."""
    model = tiny_model("qwen3_5_text")
    an = model_anatomy(model)
    lay = an.layers[-1]
    refs = [HeadRef(lay.layer, 1), AttnNeuronRef(lay.layer, 9)]
    units = [
        TapUnit(ref.qualified, _site(lay, ref), torch.ones(2) if isinstance(ref, AttnNeuronRef) else torch.ones(()))
        for ref in refs
    ]
    tap = UnitTap(units, device=torch.device("cpu"), dtype=torch.float32, depth=4, scale_source="neutral")
    seen: list[torch.Tensor] = []
    handle = lay.mixer.out.register_forward_pre_hook(lambda _m, args: seen.append(args[0][0, -1].clone()))
    tap.attach()
    with torch.no_grad():
        for seed in (1, 2):
            model(_ids(seed))
    tap.detach()
    handle.remove()
    assert tap.forwards == 2
    for fwd in (0, 1):
        got = tap.values_at(fwd)
        assert got is not None
        assert float(got[1][1]) == pytest.approx(float(seen[fwd][9]), abs=1e-6)
        assert float(got[1][0]) > 0
