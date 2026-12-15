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

from drowse.model.anatomy import SparseMLP, experts_call, model_anatomy, proj_out, proj_weight
from drowse.model.units import (
    UnitIndexError,
    attn_neuron_rows,
    attn_neuron_write,
    head_write_matrix,
    neuron_write,
    query_neuron_rows,
)
from drowse.naming import AttnNeuronRef, ExpertRef, HeadRef, NeuronRef
from drowse.steering.composer import PlanBuilder
from drowse.steering.hooks import SteeringManager
from drowse.steering.triggers import Trigger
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
                        mlp.n_experts, torch.zeros(proj_out(lay.mixer.out)), sparse=True, anatomy=lay)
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


@pytest.mark.parametrize("expert_coeff", [1.0, 0.5])
@pytest.mark.parametrize("family", SPARSE)
def test_a_sparse_ablation_is_the_activation_replaced(family: str, expert_coeff: float) -> None:
    """At a zero mean, ablating an expert scales its routing weight by
    ``1 − α`` and ablating a neuron zeroes its gate row; an expert ablated
    with one of its own neurons scales the neuron's edit too (the neuron is
    computed inside the expert, as melatonin runs it), and the attention
    sink's row keeps the model's own output."""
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
    builder = PlanBuilder(n_layers=4)
    builder.add_unit_ablation(ExpertRef(1, e).qualified, _site(lay, ExpertRef(1, e)), expert_coeff)
    builder.add_unit_ablation(NeuronRef(1, n).qualified, _site(lay, NeuronRef(1, n)), 1.0)
    plan = builder.build()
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
        want = mlp.experts(x, idx, torch.where(idx == e, (1.0 - expert_coeff) * w, w))
    mlp.gate_up.data[e, 2] = saved
    neuron = _site(lay, NeuronRef(1, n))
    assert neuron.sparse
    torch.testing.assert_close(caps["out"][1:], want[1:], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(caps["out"][0], mlp.experts(x[:1], idx[:1], w[:1])[0], rtol=1e-4, atol=1e-5)


def _tap_raw(model: Any, units: list[TapUnit], manager: SteeringManager | None = None) -> dict[str, float]:
    """One forward's raw readings of ``units``, the tap fed ``manager``'s
    neuron keeps."""
    tap = UnitTap(
        units, device=torch.device("cpu"), dtype=torch.float32, depth=2, scale_source="neutral",
        neuron_keep=None if manager is None else manager.expert_neuron_keep,
    )
    tap.attach()
    try:
        with torch.no_grad():
            model(_ids())
    finally:
        tap.detach()
    got = tap.values_at(0)
    assert got is not None
    return dict(zip(tap.names, got[1].tolist(), strict=True))


def _unit(lay: Any, ref: Any) -> TapUnit:
    scale = torch.ones(2) if isinstance(ref, (NeuronRef, AttnNeuronRef)) else torch.ones(())
    return TapUnit(ref.qualified, _site(lay, ref), scale)


@pytest.mark.parametrize("family", UNIT_FAMILIES)
def test_the_tap_reads_a_unit_before_its_own_ablation(family: str) -> None:
    """A gate describes the model's state, not our intervention's echo
    (DESIGN.md §8, decision 12): each unit, ablated whole to a zero mean,
    reads what it reads unsteered.  A head behind a normed mixer keeps the
    output row's scale, which the projection makes from the ablated input."""
    model = tiny_model(family)
    an = model_anatomy(model)
    lay = an.layers[1]
    read = 0
    for ref in _refs(an):
        if ref.layer != 1:
            continue
        unit = _unit(lay, ref)
        clean = _tap_raw(model, [unit])[ref.qualified]
        if clean == pytest.approx(0.0, abs=1e-6):
            continue  # a routed unit its expert's router passed over: nothing to ablate
        read += 1
        builder = PlanBuilder(n_layers=len(an.layers))
        builder.add_unit_ablation(ref.qualified, _site(lay, ref), 1.0)
        manager = SteeringManager()
        manager.install(builder.build(), torch.nn.ModuleList(), torch.device("cpu"), torch.float32)
        outs: list[torch.Tensor] = []
        handle = lay.mixer.out.register_forward_hook(lambda _m, _a, out: outs.append(out[0, -1].clone()))
        try:
            got = _tap_raw(model, [unit], manager)[ref.qualified]
        finally:
            handle.remove()
            manager.clear_all()
        if isinstance(ref, HeadRef) and lay.mixer_out_norm is not None:
            # The z part is the clean one; the scale is the ablated output's.
            clean_outs: list[torch.Tensor] = []
            handle = lay.mixer.out.register_forward_hook(
                lambda _m, _a, out: clean_outs.append(out[0, -1].clone()),
            )
            with torch.no_grad():
                model(_ids())
            handle.remove()
            norm = lay.mixer_out_norm
            clean = clean / float(norm.rscale(clean_outs[0][None])[0]) * float(norm.rscale(outs[0][None])[0])
        assert got == pytest.approx(clean, rel=1e-4, abs=1e-6), ref.qualified
    assert read >= 3


@pytest.mark.parametrize("family", SPARSE)
def test_an_experts_read_sees_its_own_neurons_ablation(family: str) -> None:
    """A neuron's ablation is at an earlier site than its expert's output
    (melatonin's ``mlp.act`` before ``mlp.expert_norm``): the expert reads
    as computed without the neuron, and an expert of another layer, or an
    ablation of a gate that is shut, leaves it alone."""
    model = tiny_model(family)
    an = model_anatomy(model)
    lay = an.layers[1]
    mlp = lay.mlp
    assert isinstance(mlp, SparseMLP)
    caps: dict[str, Any] = {}

    def keep(_m: Any, args: Any, kwargs: Any, _out: Any) -> None:
        caps["call"] = experts_call(args, kwargs)

    handle = mlp.experts.register_forward_hook(keep, with_kwargs=True)
    with torch.no_grad():
        model(_ids())
    handle.remove()
    x, idx, w = caps["call"]
    e = int(idx[-1, 0])
    # The expert's neuron writing the most at the last row.
    g, u = torch.nn.functional.linear(x[-1], mlp.gate_up[e]).chunk(2)
    i = int(((mlp.act(g) * u).abs() * mlp.down[e].norm(dim=0)).argmax())
    n = e * mlp.expert_dim + i
    unit = _unit(lay, ExpertRef(1, e))
    clean = _tap_raw(model, [unit])[unit.name]

    def read_under(trigger: Trigger, *, response: bool) -> float:
        builder = PlanBuilder(n_layers=len(an.layers))
        builder.add_unit_ablation(NeuronRef(1, n).qualified, _site(lay, NeuronRef(1, n)), 1.0, trigger=trigger)
        manager = SteeringManager()
        manager.install(builder.build(), torch.nn.ModuleList(), torch.device("cpu"), torch.float32)
        try:
            manager.begin_forward(prefill=not response, gen_step=0)
            return _tap_raw(model, [unit], manager)[unit.name]
        finally:
            manager.clear_all()

    saved = mlp.down.data[e, :, i].clone()
    mlp.down.data[e, :, i] = 0
    with torch.no_grad():
        full = mlp.experts(x[-1:], idx[-1:], w[-1:])
        without = mlp.experts(x[-1:], idx[-1:], torch.where(idx[-1:] == e, torch.zeros_like(w[-1:]), w[-1:]))
    mlp.down.data[e, :, i] = saved
    want = float((full - without).norm())
    assert want != pytest.approx(clean, rel=1e-2)
    assert read_under(Trigger.BOTH, response=True) == pytest.approx(want, rel=1e-4, abs=1e-6)
    assert read_under(Trigger.GENERATED_ONLY, response=False) == pytest.approx(clean, rel=1e-4, abs=1e-6)


@pytest.mark.parametrize("family", SPARSE)
def test_groups_under_two_controls_compose_as_one(family: str) -> None:
    """An expert ablated under one control and its own neuron under another
    run, when both fire, as the two in one group do: keeps multiply along
    the nesting, biases add."""
    model = tiny_model(family)
    an = model_anatomy(model)
    lay = an.layers[1]
    mlp = lay.mlp
    assert isinstance(mlp, SparseMLP)
    e = 1
    n = e * mlp.expert_dim + 2
    mean = torch.linspace(-0.1, 0.1, proj_out(lay.mixer.out))

    def site(ref: Any) -> UnitSite:
        base = _site(lay, ref)
        return UnitSite(
            base.ref, base.kind, base.layer, base.module, base.start, base.stop, base.width,
            mean if isinstance(ref, ExpertRef) else torch.tensor([0.05]),
            sparse=True, anatomy=lay,
        )

    def outputs(expert_trigger: Trigger) -> torch.Tensor:
        builder = PlanBuilder(n_layers=len(an.layers))
        builder.add_unit_ablation(ExpertRef(1, e).qualified, site(ExpertRef(1, e)), 0.5, trigger=expert_trigger)
        builder.add_unit_ablation(NeuronRef(1, n).qualified, site(NeuronRef(1, n)), 0.75)
        plan = builder.build()
        manager = SteeringManager()
        manager.install(plan, torch.nn.ModuleList(), torch.device("cpu"), torch.float32)
        got: list[torch.Tensor] = []
        handle = mlp.experts.register_forward_hook(lambda _m, _a, out: got.append(out.clone()))
        try:
            manager.begin_forward(prefill=False, gen_step=1, sink_column=None)
            with torch.no_grad():
                model(_ids())
        finally:
            handle.remove()
            manager.clear_all()
        assert len(plan.program.controls) == (1 if expert_trigger is Trigger.BOTH else 2)
        return got[0]

    torch.testing.assert_close(outputs(Trigger.GENERATED_ONLY), outputs(Trigger.BOTH), rtol=1e-5, atol=1e-6)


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
            out = proj_weight(mixer.out).detach().float()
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
