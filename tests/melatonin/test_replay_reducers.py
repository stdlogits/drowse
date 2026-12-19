"""Live Metal/WebGPU parity for drowse-core's on-device replay reducers.

Tests three layers of parity through ``melatonin_native``:

1. **Standalone WGSL kernels** via ``melatonin.run_custom_wgsl``:
   - ``replay_head_gram.wgsl`` across all four ``(gamma, centred)`` flag
     combinations and non-16-aligned dimensions;
   - ``replay_neuron.wgsl`` and ``replay_head.wgsl`` (``head_norms``,
     ``head_sandwich_scale``, ``head_peak_reduce``): sink/unproduced row
     exclusion, strict ``>`` tie-breaking within and across chunks, valid
     zero-valued peaks, multi-span gaps, and scale floor clamping.
2. **Steered and unsteered node replay** via ``Program.to_activity_wire`` on
   the tiny ``parity_rigs`` checkpoints (``qwen3``, ``gemma3_text``, ``gpt2``)
   against native ``DrowseSession.unit_activity``: pre-write read order on
   self-ablated units, post-write sandwich ``attn.proj`` scaling on
   ``gemma3_text``, windowed and probe-gated multi-segment replays, out-of-span
   all-false frames, and ``Session.reset()`` in-place state zeroing.
3. **Real-checkpoint live parity** across all four target models (cached
   offline in ``~/.cache/huggingface/hub``): ``EleutherAI/pythia-70m``,
   ``openai-community/gpt2``, ``google/gemma-3-270m``, and quantized
   ``stdlogits/drowse-web-gemma3-1b`` (against ``mlc_q4_torch.py``).
"""

from __future__ import annotations

import glob
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

mn = pytest.importorskip("melatonin_native")

from drowse import _core  # noqa: E402
from drowse.generation.melatonin import layer_sites, unit_gates  # noqa: E402
from drowse.generation.sampling import SamplingConfig  # noqa: E402
from drowse.loom.node_replay import decode_population  # noqa: E402
from drowse.loom.replay import replay_segments  # noqa: E402
from drowse.model.anatomy import model_anatomy  # noqa: E402
from drowse.model.units import head_write_matrix  # noqa: E402
from drowse.steering.triggers import Trigger  # noqa: E402

pytestmark = pytest.mark.melatonin


def _rel(a: np.ndarray | float, b: np.ndarray | float) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    denom = max(float(np.abs(bb).max()), 1e-12)
    return float(np.abs(aa - bb).max() / denom)


def _compute_gpu_head_grams(
    m_model: Any,
) -> tuple[list[np.ndarray], list[float | None]]:
    """Compute every layer's ``[H, hd, hd]`` head write Gram matrices on GPU
    using ``_core.pack_head_gram`` + ``melatonin.run_custom_wgsl``."""
    n_layers = int(m_model.info["num_layers"])
    d_model = int(m_model.info["hidden_size"])
    n_heads = int(m_model.info["num_attention_heads"])
    head_dim = int(m_model.info["head_dim"])
    norm_sites = set(m_model.norm_sites())
    centred = m_model.norm_weights("blocks.0.ln1")["kind"] == "layer_norm"
    grams: list[np.ndarray] = []
    eps_list: list[float | None] = []
    head_ids = list(range(n_heads))
    for layer in range(n_layers):
        hw = m_model.head_weights(layer, head_ids)
        o = np.asarray(hw["o"], dtype=np.float32).reshape(n_heads * head_dim, d_model)
        post_site = f"blocks.{layer}.attn.post_norm"
        if post_site in norm_sites:
            nw = m_model.norm_weights(post_site)
            gamma = np.asarray(nw["weight"], dtype=np.float32)
            eps_list.append(float(nw["eps"]))
        else:
            gamma = None
            eps_list.append(None)
        k = _core.pack_head_gram(n_heads, head_dim, d_model, gamma=gamma, centred=centred)
        _, st = mn.run_custom_wgsl(
            k.source, o, entry_point=k.entry_point,
            params=k.params if k.params.size else None,
            uniforms=k.uniforms,
            state=np.zeros(k.state_len, dtype=np.float32),
            workgroups=k.workgroups,
        )
        grams.append(np.asarray(st, dtype=np.float32).reshape(n_heads, head_dim, head_dim))
    return grams, eps_list


def _run_wire_action_standalone(
    action: dict[str, Any],
    buffers: list[np.ndarray],
    data: np.ndarray,
    state: np.ndarray,
    *,
    pos_offset: int = 0,
) -> np.ndarray:
    """Execute one ``custom_wgsl`` wire action standalone through ``run_custom_wgsl``."""
    wg = action["workgroups"]
    if wg["kind"] == "per_row":
        wg_arg: Any = "per_row"
    elif wg["kind"] == "explicit":
        wg_arg = tuple(wg["dims"])
    else:
        wg_arg = "auto"
    buf = buffers[action["params_buf_idx"]]
    _, out_state = mn.run_custom_wgsl(
        action["source"], data,
        entry_point=action["entry_point"],
        params=buf if buf.size else None,
        uniforms=action["uniforms"],
        state=state,
        workgroups=wg_arg,
        pos_offset=pos_offset,
    )
    assert out_state is not None
    return np.asarray(out_state, dtype=np.float32)


# ------------------------------------------------ 1. Standalone WGSL kernels


@pytest.mark.parametrize("has_gamma", [False, True])
@pytest.mark.parametrize("centred", [False, True])
@pytest.mark.parametrize("n_heads,head_dim,d_model", [(3, 20, 37), (4, 64, 128)])
def test_head_gram_kernel_matches_numpy(
    has_gamma: bool, centred: bool, n_heads: int, head_dim: int, d_model: int,
) -> None:
    rng = np.random.default_rng(100 + int(has_gamma) * 10 + int(centred) + head_dim)
    o = rng.normal(0.0, 0.4, size=(n_heads, head_dim, d_model)).astype(np.float32)
    gamma = rng.uniform(0.5, 1.5, size=(d_model,)).astype(np.float32) if has_gamma else None

    k = _core.pack_head_gram(n_heads, head_dim, d_model, gamma=gamma, centred=centred)
    _, st = mn.run_custom_wgsl(
        k.source, o.reshape(n_heads * head_dim, d_model),
        entry_point=k.entry_point,
        params=k.params if k.params.size else None,
        uniforms=k.uniforms,
        state=np.zeros(k.state_len, dtype=np.float32),
        workgroups=k.workgroups,
    )
    got = np.asarray(st, dtype=np.float32).reshape(n_heads, head_dim, head_dim)

    # Exact f64 reference matching head_write_matrix: centre over d_model, then * gamma.
    ref = np.zeros_like(got)
    for h in range(n_heads):
        m = o[h].astype(np.float64)
        if centred:
            m = m - m.mean(axis=1, keepdims=True)
        if gamma is not None:
            m = m * gamma.astype(np.float64)[None, :]
        ref[h] = (m @ m.T).astype(np.float32)

    assert _rel(got, ref) <= 1e-6
    # Bit-exact symmetry across (a, b) and (b, a).
    assert np.array_equal(got, np.swapaxes(got, 1, 2))


def test_neuron_and_head_reducers_edge_cases_standalone() -> None:
    """Verify sink/unproduced exclusion, strict ``>`` tie-breaking within and
    across chunks, valid zero peaks, multi-span gaps, scale floor clamping,
    and sandwich norm scaling through ``run_custom_wgsl``."""
    d_ff, n_heads, head_dim, d_model = 5, 2, 4, 8
    eps = 1e-5
    grams = np.stack([np.eye(head_dim, dtype=np.float32), 2.0 * np.eye(head_dim, dtype=np.float32)])
    layer_cfg = [{
        "deltanet": False,
        "d_ff": d_ff,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "attn_out_norm_eps": eps,
        "neuron_scale_plus": np.array([1.0, 2.0, 1.0, 0.0, 1.0], dtype=np.float32),
        "neuron_scale_minus": np.array([0.5, 2.0, 1.0, 1.0, 1.0], dtype=np.float32),
        "head_scale": np.array([1.0, 2.0], dtype=np.float32),
        "head_grams": grams.reshape(-1),
    }]
    # 6 node rows across 2 spans:
    #   span 0: rows [0, 1, 2) -> abs pos [-1, 0, 1)  (row 0 unproduced, row 1 sink, row 2 valid @ pos 1)
    #   span 1: rows [3, 4, 5) -> abs pos [4, 5, 6)   (gap at pos 2, 3 skipped)
    spans = [(0, 3, -1), (3, 3, 4)]
    wire = _core.build_activity_wire(
        layer_cfg, 6, spans,
        traces=[("mlp", 0, 0), ("mlp", 0, 2), ("head", 0, 1)],
        population_row=3,
    )
    body = json.loads(wire.json)
    actions = body["actions"]
    # L0 sandwich actions: [head_norms, head_sandwich_scale, head_peak_reduce, neuron]
    assert [a["entry_point"] for a in actions] == [
        "head_norms", "head_sandwich_scale", "head_peak_reduce", "main",
    ]

    # Build a 7-token sequence (abs positions 0..6):
    # - pos 0 (row 1, sink): huge values must be ignored completely!
    # - pos 1 (row 2): n0 = -1.5 (/-0.5 -> -3.0), n1 = 4.0 (/2 -> 2.0), n2 = 0.0 (valid zero!), n3 = 1e-6 (/1e-6 -> 1.0)
    # - pos 2, 3 (outside spans): huge values must be ignored!
    # - pos 4 (row 3, pop row): n0 = 3.0 (/1 -> 3.0, tie with row 2 -> row 2 keeps!), n1 = -4.0 (/2 -> -2.0, tie -> row 2 keeps!), n2 = 0.0 (tie -> row 2 keeps!)
    # - pos 5 (row 4): n0 = -1.75 (/0.5 -> -3.5, beats 3.0 -> row 4 wins!)
    # - pos 6 (row 5): n0 = 3.5 (tie with row 4 -> row 4 keeps!)
    act = np.zeros((7, d_ff), dtype=np.float32)
    act[0] = 999.0
    act[1] = [-1.5, 4.0, 0.0, 1e-6, -2.0]
    act[2] = 888.0
    act[3] = -777.0
    act[4] = [3.0, -4.0, 0.0, 0.0, 2.0]
    act[5] = [-1.75, 1.0, 0.0, 0.0, 0.0]
    act[6] = [3.5, 0.0, 0.0, 0.0, 0.0]

    z = np.zeros((7, n_heads * head_dim), dtype=np.float32)
    z[0] = 999.0
    z[1, :head_dim] = [1.0, 0.0, 0.0, 0.0]  # h0 raw norm = 1.0
    z[1, head_dim:] = [1.0, 1.0, 0.0, 0.0]  # h1 raw norm = sqrt(2 * 2) = 2.0
    z[4, :head_dim] = [1.0, 0.0, 0.0, 0.0]  # tie with pos 1 if same r_ao
    z[4, head_dim:] = [2.0, 0.0, 0.0, 0.0]  # h1 raw norm = sqrt(2 * 4) = sqrt(8)
    attn_o = np.ones((7, d_model), dtype=np.float32)  # mean(o^2) = 1.0 -> r_ao = rsqrt(1 + eps)

    # Split into 2 chunks: [0..4) (pos_offset=0) then [4..7) (pos_offset=4)!
    state = np.zeros(wire.state_len, dtype=np.float32)
    for start, stop in ((0, 4), (4, 7)):
        state = _run_wire_action_standalone(actions[0], wire.buffers, z[start:stop], state, pos_offset=start)
        state = _run_wire_action_standalone(actions[1], wire.buffers, attn_o[start:stop], state, pos_offset=start)
        state = _run_wire_action_standalone(actions[2], wire.buffers, attn_o[start:stop], state, pos_offset=start)
        state = _run_wire_action_standalone(actions[3], wire.buffers, act[start:stop], state, pos_offset=start)

    res = wire.decode(state, top=10)
    neurons = {p["index"]: p for p in res["top"] if p["kind"] == "mlp"}
    heads = {p["index"]: p for p in res["top"] if p["kind"] == "head"}

    # Neuron tie-breaking & clamping:
    assert neurons[0]["raw_index"] == 4 and pytest.approx(neurons[0]["peak"], rel=1e-6) == -3.5
    assert neurons[1]["raw_index"] == 2 and pytest.approx(neurons[1]["peak"], rel=1e-6) == 2.0
    assert neurons[2]["raw_index"] == 2 and neurons[2]["peak"] == 0.0  # valid 0 ranks at earliest valid row!
    assert neurons[3]["raw_index"] == 2 and pytest.approx(neurons[3]["peak"], rel=1e-5) == 1.0  # clamped floor 1e-6
    assert neurons[4]["raw_index"] == 2 and pytest.approx(neurons[4]["peak"], rel=1e-6) == -2.0  # tie row 2 vs 3 -> row 2

    # Head tie-breaking & sandwich scaling:
    r_ao = 1.0 / np.sqrt(1.0 + eps)
    assert heads[0]["raw_index"] == 2 and pytest.approx(heads[0]["peak"], rel=1e-6) == 1.0 * r_ao
    assert heads[1]["raw_index"] == 3 and pytest.approx(heads[1]["peak"], rel=1e-6) == (np.sqrt(8.0) * r_ao) / 2.0

    # Traces: unproduced row 0 and sink row 1 must both be exact 0.0.
    tr_n0, tr_n2, tr_h1 = res["traces"]
    np.testing.assert_allclose(tr_n0, [0.0, 0.0, -3.0, 3.0, -3.5, 3.5], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(tr_n2, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        tr_h1, [0.0, 0.0, (2.0 * r_ao) / 2.0, (np.sqrt(8.0) * r_ao) / 2.0, 0.0, 0.0],
        rtol=1e-6, atol=1e-6,
    )

    # Population at row 3 (abs pos 4):
    pop = res["population"]["layers"][0]
    np.testing.assert_allclose(pop["neurons"], [3.0, -2.0, 0.0, 0.0, 2.0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(pop["heads"], [1.0 * r_ao, (np.sqrt(8.0) * r_ao) / 2.0], rtol=1e-6, atol=1e-6)


def test_all_sink_node_drops_every_unit_from_top() -> None:
    """When every node row is sink/unproduced (abs_pos < 1), decode drops all units."""
    wire = _core.build_activity_wire(
        [{
            "deltanet": False,
            "d_ff": 4, "n_heads": 2, "head_dim": 4, "attn_out_norm_eps": None,
            "neuron_scale_plus": np.ones(4, dtype=np.float32),
            "neuron_scale_minus": np.ones(4, dtype=np.float32),
            "head_scale": np.ones(2, dtype=np.float32),
            "head_grams": np.zeros(2 * 4 * 4, dtype=np.float32),
        }],
        2, [(0, 2, -1)], traces=[("mlp", 0, 1)], population_row=1,
    )
    body = json.loads(wire.json)
    state = np.zeros(wire.state_len, dtype=np.float32)
    z = np.full((1, 8), 50.0, dtype=np.float32)
    act = np.full((1, 4), 50.0, dtype=np.float32)
    state = _run_wire_action_standalone(body["actions"][0], wire.buffers, z, state, pos_offset=0)
    state = _run_wire_action_standalone(body["actions"][1], wire.buffers, z, state, pos_offset=0)
    state = _run_wire_action_standalone(body["actions"][2], wire.buffers, act, state, pos_offset=0)
    res = wire.decode(state, top=10)
    assert res["top"] == []
    np.testing.assert_array_equal(res["traces"][0], [0.0, 0.0])
    np.testing.assert_array_equal(res["population"]["layers"][0]["neurons"], np.zeros(4))
    np.testing.assert_array_equal(res["population"]["layers"][0]["heads"], np.zeros(2))


# ------------------------------------ 2. Steered live parity on parity_rigs


def _build_session_activity_layers(session: Any, m_model: Any) -> list[dict[str, Any]]:
    scales = session.units.runtime.scales()
    grams, eps_list = _compute_gpu_head_grams(m_model)
    n_layers = int(m_model.info["num_layers"])
    d_ff = int(m_model.info["intermediate_size"])
    n_heads = int(m_model.info["num_attention_heads"])
    head_dim = int(m_model.info["head_dim"])
    out = []
    for layer in range(n_layers):
        ls = scales.layer(layer)
        out.append({
            "deltanet": False,
            "d_ff": d_ff,
            "n_heads": n_heads,
            "head_dim": head_dim,
            "attn_out_norm_eps": eps_list[layer],
            "neuron_scale_plus": ls.neuron[0].numpy().astype(np.float32),
            "neuron_scale_minus": ls.neuron[1].numpy().astype(np.float32),
            "head_scale": ls.head.numpy().astype(np.float32),
            "head_grams": grams[layer].reshape(-1),
        })
    return out


def _score_wire_reads(
    program: _core.Program,
    wire: _core.ActivityWire,
    reads: dict[str, Any],
    u_gates: dict[str, Any],
    probes: dict[str, Any],
) -> dict[str, float]:
    out: dict[str, float] = {}
    wire_reads = wire.reads()
    probe_names = [probe for probe, _ in program.reads()]
    unit_values: dict[int, float] = {}
    for key, idx, _chan in program.gate_sources():
        read = wire_reads[idx]
        probe = probe_names[idx]
        if read["kind"] == "unit":
            gate = u_gates.get(probe)
            if gate is None:
                continue
            if idx not in unit_values:
                proj = read["proj_tag"]
                unit_values[idx] = gate.value(
                    reads[read["tag"]], None if proj is None else reads[proj],
                )
            out[key] = unit_values[idx]
        elif read["kind"] == "residual":
            hidden = {
                layer: np.asarray(reads[tag], dtype=np.float32).reshape(-1)
                for layer, tag in read["layers"]
            }
            val = probes[probe].gate_value(hidden, key)
            if val is not None:
                out[key] = float(val)
    return out


@pytest.mark.parametrize(
    "family,expr",
    [
        ("qwen3", None),
        ("qwen3", "!L1/mlp3 + !L2/Q0 + 0.4 a"),
        ("qwen3", "0.5 a@after:2 + !L1/mlp3@when:L1/mlp3>0.1 + 0.4 b@when:L1/Q1>0.3"),
        ("gemma3_text", None),
        ("gemma3_text", "!L1/mlp3 + 0.5 !L1/Q1 + !a"),
        ("gemma3_text", "0.6 a@when:L1/Q1>0.3 + !L2/mlp5@when:L1/mlp3>0.1 + 0.3 b@after:3"),
        ("gpt2", None),
        ("gpt2", "!L1/mlp3 + !L1/Q1 + 0.4 a"),
    ],
)
def test_live_steered_replay_matches_native_unit_activity(
    parity_rigs: dict[str, Any], family: str, expr: str | None,
) -> None:
    """Compare ``build_activity_wire`` / ``Program.to_activity_wire`` on
    melatonin against native ``DrowseSession.unit_activity`` on a real loom
    node (including self-ablated units, sandwich-norm head ablation, GPT-2's
    LayerNorm-centred head writes, windowed and probe-gated multi-segment
    replays, and ``Session.reset()`` reuse)."""
    session, m_model = parity_rigs[family]
    session.tree.reset()
    sampling = SamplingConfig(temperature=0.0, max_tokens=10)
    session.generate("Hello there, how are you?", steering=expr, raw=True, sampling=sampling)
    node_id = session.tree.active_node_id
    assert node_id is not None

    trace_units = ["L1/mlp3", "L1/Q1", "L2/mlp5"]
    pop_row = 4
    native = session.unit_activity(
        node_id, top=16, units=trace_units, raw_index=pop_row, apply_steering=True, raw=True,
    )

    # Reconstruct exact producing ids & segments as NodeReplayer did.
    node = session.tree.get(node_id)
    assert node.raw_token_ids is not None
    raw_ids = list(node.raw_token_ids)
    # Use TokenReplayer's exact producing forward for zero ambiguity.
    captured: dict[str, Any] = {}
    session._node_replay._replayer.forward(
        node_id, len(raw_ids) - 1,
        run=lambda fwd: captured.update({
            "ids": fwd.ids[0].tolist(),
            "prompt_length": fwd.prompt_length,
            "spans": [(r0, r1 - r0, at) for r0, r1, at in fwd.spans()],
        }),
        apply_steering=False, raw=True, label="test",
    )
    ids = captured["ids"]
    prompt_len = captured["prompt_length"]
    spans = captured["spans"]
    layers_cfg = _build_session_activity_layers(session, m_model)
    trace_specs = [("mlp", 1, 3), ("head", 1, 1), ("mlp", 2, 5)]

    if expr is None:
        wire = _core.build_activity_wire(
            layers_cfg, len(raw_ids), spans, traces=trace_specs, population_row=pop_row,
        )
        prep = m_model.prepare_hooks_from_wire(wire.json, wire.buffers)
        sess = m_model.new_session(len(ids) + 16)
        m_model.forward_prepared([ids], prepared=prep, session=sess, return_logits=False)
        m_res = wire.decode(sess.read_state(wire.state_slot), top=16)

        # Verify Session.reset() zeroes "drowse.activity" cleanly for a second run.
        sess.reset()
        m_model.forward_prepared([ids[:prompt_len]], prepared=prep, session=sess, return_logits=False)
        m_model.forward_prepared([ids[prompt_len:]], prepared=prep, session=sess, return_logits=False)
        m_res2 = wire.decode(sess.read_state(wire.state_slot), top=16)
        assert [p["unit"] for p in m_res2["top"]] == [p["unit"] for p in m_res["top"]]
        assert _rel(m_res2["traces"][0], m_res["traces"][0]) <= 1e-5
    else:
        with session.steering(expr):
            plan = session._steering.plan
            assert plan is not None
            program = plan.program
            u_gates = unit_gates(session, program)
            probes = {n: p.core for n, p in session.monitor.attached_probes().items()}
            triggers = tuple(Trigger.from_wire(c) for c in program.controls)
        wire = program.to_activity_wire(
            layers_cfg, len(raw_ids), spans,
            int(m_model.info["hidden_size"]), layer_sites(m_model),
            traces=trace_specs, population_row=pop_row,
            residual_probes={n: p.layers for n, p in probes.items()},
        )
        # Verify out-of-span silent frame leaves all replay reducers + gate reads active.
        silent_mask = wire.mask([False] * len(program.controls))
        assert all(silent_mask[:wire.replay_actions])
        assert not all(silent_mask[wire.replay_actions:])

        prep = m_model.prepare_hooks_from_wire(wire.json, wire.buffers)
        sess = m_model.new_session(len(ids) + 16)
        gated = any(c[6] is not None for c in program.controls)
        segs = replay_segments(
            prompt_len, len(ids), triggers, can_think=False, ends_prompt=True,
            gate=(lambda _s: {}) if gated else None,
        )
        scores: dict[str, float] | None = None
        for seg in segs:
            frame = program.frame(
                prefill=seg.prefill, thinking=False, gen_step=seg.gen_step, scores=scores,
                ends_prompt=seg.ends_prompt, rows=seg.stop - seg.start,
            )
            prep.set_active(wire.mask(frame))
            out, _ = m_model.forward_prepared(
                [ids[seg.start:seg.stop]], prepared=prep, session=sess, return_logits=False,
            )
            scores = _score_wire_reads(program, wire, out.reads, u_gates, probes)
        m_res = wire.decode(sess.read_state(wire.state_slot), top=16)

    # Compare top-16 neurons + top-16 heads against native session.unit_activity.
    _assert_same_peaks(m_res["top"], native["top"])

    # Compare traces (including self-ablated units: pre-write read order!).
    for idx, name in enumerate(trace_units):
        m_tr = np.asarray(m_res["traces"][idx], dtype=np.float64)
        n_tr = np.asarray(native["traces"][name], dtype=np.float64)
        assert _rel(m_tr, n_tr) <= 2e-5

    # Compare population against native's float16-decoded population.
    assert native["population"] is not None
    assert m_res["population"] is not None
    assert m_res["population"]["raw_index"] == native["population"]["raw_index"]
    for m_pl, n_pl in zip(m_res["population"]["layers"], native["population"]["layers"], strict=True):
        assert m_pl["layer"] == n_pl["layer"]
        # Native encodes population to float16-le-base64; clamp & quantize melatonin f32 to f16 for exact comparison.
        m_n_f16 = np.clip(m_pl["neurons"], -65504.0, 65504.0).astype(np.float16).astype(np.float32)
        m_h_f16 = np.clip(m_pl["heads"], -65504.0, 65504.0).astype(np.float16).astype(np.float32)
        n_n = decode_population(n_pl["neurons"]).numpy()
        n_h = decode_population(n_pl["heads"]).numpy()
        assert _rel(m_n_f16, n_n) <= 2e-3  # float16 step tolerance (~1e-3)
        assert _rel(m_h_f16, n_h) <= 2e-3


def _assert_same_peaks(m_top: list[dict[str, Any]], n_top: list[dict[str, Any]]) -> None:
    """Melatonin's top peaks are native's, rank by rank. Units whose peaks tie
    (GPT-2's GELU floors many tiny-model neurons at the same value) may come
    in either order, and at a kind's cut either of them may be kept."""
    def close(a: float, b: float) -> bool:
        return abs(round(a, 6) - b) <= max(1e-4, 2e-5 * abs(b))

    assert [p["kind"] for p in m_top] == [p["kind"] for p in n_top]
    native = {p["unit"]: p for p in n_top}
    last = {p["kind"]: p for p in n_top}
    for mp, np_entry in zip(m_top, n_top, strict=True):
        assert close(mp["peak"], np_entry["peak"]), (mp, np_entry)
        mine = native.get(mp["unit"])
        if mine is None:
            assert close(abs(mp["peak"]), abs(last[mp["kind"]]["peak"])), mp
        else:
            assert mine["raw_index"] == mp["raw_index"] and close(mp["peak"], mine["peak"]), (mp, mine)


def test_gpt2_steered_replay_matches_torch_hooks(parity_rigs: dict[str, Any]) -> None:
    """Steered GPT-2 replay (Conv1D projections + LayerNorm-centred head grams
    + self-ablated pre-write unit reads) matches torch hooks."""
    session, m_model = parity_rigs["gpt2"]
    expr = "!L1/mlp3 + !L1/Q1 + 0.4 a"
    ids = [1, 5, 12, 19, 24, 31, 42, 7, 15, 28, 33, 9]
    spans = [(0, len(ids), 0)]
    pop_row = 5
    trace_specs = [("mlp", 1, 3), ("head", 1, 1), ("mlp", 2, 5)]

    specs = _torch_layer_specs(session.model, is_mlc=False)
    n_layers = len(specs)
    d_ff = int(m_model.info["intermediate_size"])
    n_heads = int(m_model.info["num_attention_heads"])
    head_dim = int(m_model.info["head_dim"])
    rng = np.random.default_rng(77)
    n_plus = [rng.uniform(0.5, 2.5, size=d_ff).astype(np.float32) for _ in range(n_layers)]
    n_minus = [rng.uniform(0.5, 2.5, size=d_ff).astype(np.float32) for _ in range(n_layers)]
    h_scale = [rng.uniform(0.5, 2.5, size=n_heads).astype(np.float32) for _ in range(n_layers)]

    with session.steering(expr):
        plan = session._steering.plan
        assert plan is not None
        program = plan.program
        session._steering.begin_forward(prefill=False, gen_step=0, sink_column=0, scores={})
        t_np, t_hp, t_traces, t_pop_n, t_pop_h = _torch_activity_reference(
            session.model, specs, ids, spans, n_plus, n_minus, h_scale, trace_specs, pop_row,
        )
        session._steering.reset()

    grams, eps_list = _compute_gpu_head_grams(m_model)
    layers_cfg = [
        {
            "deltanet": False,
            "d_ff": d_ff,
            "n_heads": n_heads,
            "head_dim": head_dim,
            "attn_out_norm_eps": eps_list[layer],
            "neuron_scale_plus": n_plus[layer],
            "neuron_scale_minus": n_minus[layer],
            "head_scale": h_scale[layer],
            "head_grams": grams[layer].reshape(-1),
        }
        for layer in range(n_layers)
    ]
    wire = program.to_activity_wire(
        layers_cfg, len(ids), spans,
        int(m_model.info["hidden_size"]), layer_sites(m_model),
        traces=trace_specs, population_row=pop_row,
    )
    prep = m_model.prepare_hooks_from_wire(wire.json, wire.buffers)
    frame = program.frame(prefill=False, thinking=False, gen_step=0, scores=None)
    prep.set_active(wire.mask(frame))
    sess = m_model.new_session(len(ids) + 16)
    m_model.forward_prepared([ids], prepared=prep, session=sess, return_logits=False)
    m_res = wire.decode(sess.read_state(wire.state_slot), top=16)

    assert m_res["population"] is not None
    for idx, tr in enumerate(trace_specs):
        assert _rel(m_res["traces"][idx], t_traces[tr]) <= 2e-5
    for layer in range(n_layers):
        assert _rel(m_res["population"]["layers"][layer]["neurons"], t_pop_n[layer]) <= 2e-5
        assert _rel(m_res["population"]["layers"][layer]["heads"], t_pop_h[layer]) <= 2e-5
    _assert_top_parity(m_res["top"], t_np, t_hp, n_layers, d_ff, n_heads, top=16, val_tol=2e-5)


def _assert_top_parity(
    m_top: list[dict[str, Any]],
    n_peaks: dict[int, Any],
    h_peaks: dict[int, Any],
    n_layers: int,
    d_ff: int,
    n_heads: int,
    *,
    top: int,
    val_tol: float,
) -> None:
    t_n_top = sorted(
        [
            (float(n_peaks[L][2][i]), L, i, float(n_peaks[L][0][i]), int(n_peaks[L][1][i]))
            for L in range(n_layers) for i in range(d_ff) if n_peaks[L][2][i] >= 0
        ],
        key=lambda e: (-e[0], e[1], e[2]),
    )[:top]
    t_h_top = sorted(
        [
            (float(h_peaks[L][2][i]), L, i, float(h_peaks[L][0][i]), int(h_peaks[L][1][i]))
            for L in range(n_layers) for i in range(n_heads) if h_peaks[L][2][i] >= 0
        ],
        key=lambda e: (-e[0], e[1], e[2]),
    )[:top]
    m_n_top = [p for p in m_top if p["kind"] == "mlp"]
    m_h_top = [p for p in m_top if p["kind"] == "head"]
    assert [(p["layer"], p["index"], p["raw_index"]) for p in m_n_top] == [
        (e[1], e[2], e[4]) for e in t_n_top
    ]
    assert [(p["layer"], p["index"], p["raw_index"]) for p in m_h_top] == [
        (e[1], e[2], e[4]) for e in t_h_top
    ]
    assert max(_rel(p["peak"], e[3]) for p, e in zip(m_n_top, t_n_top, strict=True)) <= val_tol
    assert max(_rel(p["peak"], e[3]) for p, e in zip(m_h_top, t_h_top, strict=True)) <= val_tol


# ---------------------------- 3. Full-model real-checkpoint parity (4 models)


def _cached_snapshot(repo: str) -> Path | None:
    slug = repo.replace("/", "--")
    matches = sorted(glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{slug}/snapshots/*")))
    return Path(matches[-1]) if matches else None


def _load_mlc_q4_torch() -> Any:
    path = Path.home() / "Work" / "drowse.ai" / "browser-runtime" / "mlc_q4_torch.py"
    if not path.is_file():
        pytest.skip(f"mlc_q4_torch oracle not found at {path}")
    spec = importlib.util.spec_from_file_location("mlc_q4_torch", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _torch_layer_specs(t_model: Any, is_mlc: bool) -> list[tuple[int, Any, Any, int, int, float | None, np.ndarray]]:
    if not is_mlc:
        anat = model_anatomy(t_model)
        specs = []
        for lay in anat.layers:
            g_t = torch.stack([
                (lambda m: m.T @ m)(head_write_matrix(lay, h))
                for h in range(lay.mixer.n_heads)
            ]).numpy()
            eps = None if lay.mixer_out_norm is None else float(lay.mixer_out_norm.eps)
            specs.append((lay.layer, lay.mlp.down, lay.mixer.out, lay.mixer.n_heads, lay.mixer.head_dim, eps, g_t))
        return specs
    specs = []
    cfg = t_model.config
    n_heads = int(cfg.num_attention_heads)
    head_dim = int(cfg.head_dim)
    for layer_idx, blk in enumerate(t_model.model.layers):
        w_o = blk.self_attn.o_proj.weight.detach().float().cpu()
        gamma = blk.post_attention_layernorm.weight.detach().float().cpu()
        eps = float(blk.post_attention_layernorm.variance_epsilon)
        gs = [
            (gamma[:, None] * w_o[:, h * head_dim:(h + 1) * head_dim]).T
            @ (gamma[:, None] * w_o[:, h * head_dim:(h + 1) * head_dim])
            for h in range(n_heads)
        ]
        specs.append((layer_idx, blk.mlp.down_proj, blk.self_attn.o_proj, n_heads, head_dim, eps, torch.stack(gs).numpy()))
    return specs


def _torch_activity_reference(
    t_model: Any,
    layer_specs: list[tuple[int, Any, Any, int, int, float | None, np.ndarray]],
    ids: list[int],
    spans: list[tuple[int, int, int]],
    n_plus: list[np.ndarray],
    n_minus: list[np.ndarray],
    h_scale: list[np.ndarray],
    traces: list[tuple[str, int, int]],
    pop_row: int,
) -> tuple[dict[int, Any], dict[int, Any], dict[tuple[str, int, int], np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    count = sum(r for _, r, _ in spans)
    pos_to_row: dict[int, int] = {}
    for first_row, rows, first_pos in spans:
        for i in range(rows):
            pos = first_pos + i
            if pos >= 1:
                pos_to_row[pos] = first_row + i
    neuron_peaks: dict[int, Any] = {}
    head_peaks: dict[int, Any] = {}
    trace_vals = {tr: np.zeros(count, dtype=np.float32) for tr in traces}
    pop_neurons: dict[int, np.ndarray] = {}
    pop_heads: dict[int, np.ndarray] = {}
    handles: list[Any] = []
    for layer_idx, down_mod, o_mod, n_heads, head_dim, eps, g_t in layer_specs:
        def make_n(
            L: int = layer_idx,
            sp: np.ndarray = np.maximum(n_plus[layer_idx], _core.UNIT_SCALE_FLOOR),
            sm: np.ndarray = np.maximum(n_minus[layer_idx], _core.UNIT_SCALE_FLOOR),
        ) -> Any:
            def hook(_m: Any, args: Any) -> None:
                x = args[0][0].detach().float().cpu().numpy()
                bv = np.zeros(x.shape[1], dtype=np.float32)
                br = np.full(x.shape[1], -1, dtype=np.int32)
                brk = np.full(x.shape[1], -1.0, dtype=np.float32)
                for t in range(x.shape[0]):
                    row = pos_to_row.get(t)
                    if row is None:
                        continue
                    act = x[t]
                    val = act / np.where(act >= 0.0, sp, sm)
                    rk = np.abs(val)
                    better = rk > brk
                    bv = np.where(better, val, bv)
                    br = np.where(better, row, br)
                    brk = np.where(better, rk, brk)
                    for tr in traces:
                        if tr[0] == "mlp" and tr[1] == L:
                            trace_vals[tr][row] = val[tr[2]]
                    if row == pop_row:
                        pop_neurons[L] = val.copy()
                neuron_peaks[L] = (bv, br, brk)
            return hook

        handles.append(down_mod.register_forward_pre_hook(make_n(), prepend=True))

        def make_h(
            L: int = layer_idx,
            nh: int = n_heads,
            hd: int = head_dim,
            out_eps: float | None = eps,
            gram: np.ndarray = g_t,
            hs: np.ndarray = np.maximum(h_scale[layer_idx], _core.UNIT_SCALE_FLOOR),
        ) -> tuple[Any, Any]:
            pending: dict[str, np.ndarray] = {}

            def finish(norm: np.ndarray) -> None:
                bv = np.zeros(nh, dtype=np.float32)
                br = np.full(nh, -1, dtype=np.int32)
                brk = np.full(nh, -1.0, dtype=np.float32)
                for t in range(norm.shape[0]):
                    row = pos_to_row.get(t)
                    if row is None:
                        continue
                    val = norm[t] / hs
                    rk = np.abs(val)
                    better = rk > brk
                    bv = np.where(better, val, bv)
                    br = np.where(better, row, br)
                    brk = np.where(better, rk, brk)
                    for tr in traces:
                        if tr[0] == "head" and tr[1] == L:
                            trace_vals[tr][row] = val[tr[2]]
                    if row == pop_row:
                        pop_heads[L] = val.copy()
                head_peaks[L] = (bv, br, brk)

            def pre(_m: Any, args: Any) -> None:
                z = args[0][0].detach().float().cpu().numpy()
                zh = z.reshape(z.shape[0], nh, hd)
                q = np.einsum("thi,hij,thj->th", zh, gram, zh)
                norm = np.sqrt(np.maximum(q, 0.0))
                if out_eps is None:
                    finish(norm)
                else:
                    pending["norm"] = norm

            def post(_m: Any, _args: Any, output: Any) -> None:
                assert out_eps is not None
                out = output if isinstance(output, torch.Tensor) else output[0]
                o = out[0].detach().float().cpu().numpy()
                r_ao = 1.0 / np.sqrt(np.mean(o * o, axis=-1, keepdims=True) + float(out_eps))
                finish(pending.pop("norm") * r_ao)

            return pre, (None if out_eps is None else post)

        pre_h, post_h = make_h()
        handles.append(o_mod.register_forward_pre_hook(pre_h, prepend=True))
        if post_h is not None:
            handles.append(o_mod.register_forward_hook(post_h))
    try:
        with torch.inference_mode():
            t_model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return neuron_peaks, head_peaks, trace_vals, pop_neurons, pop_heads


@pytest.mark.parametrize(
    "repo,is_mlc,val_tol",
    [
        # Pythia uses exact erf GELU in torch vs polynomial erf in melatonin (~2.5e-4 max trace rel).
        ("EleutherAI/pythia-70m", False, 5e-4),
        ("openai-community/gpt2", False, 2e-5),
        ("google/gemma-3-270m", False, 2e-5),
        ("stdlogits/drowse-web-gemma3-1b", True, 3e-5),
    ],
    ids=["pythia-70m", "gpt2", "gemma3-270m", "gemma3-1b-q4"],
)
def test_real_model_replay_activity_parity(repo: str, is_mlc: bool, val_tol: float) -> None:
    """Chunked 2-forward replay on melatonin vs CPU fp32 torch oracle across
    pythia-70m, gpt2, gemma3-270m, and MLC q4 gemma3-1b."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = _cached_snapshot(repo)
    if path is None:
        pytest.skip(f"cached snapshot for {repo} not found")

    m_model = mn.Model.load(str(path))
    if is_mlc:
        t_model = _load_mlc_q4_torch().build_transformers_model(path, device="cpu")
    else:
        t_model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.float32)
        t_model.eval()

    layer_specs = _torch_layer_specs(t_model, is_mlc)
    m_grams, eps_list = _compute_gpu_head_grams(m_model)
    max_gram_rel = max(
        _rel(m_grams[L], g_t) for L, _, _, _, _, _, g_t in layer_specs
    )
    assert max_gram_rel <= 1e-6, f"{repo}: head gram rel {max_gram_rel:.3e}"

    rng = np.random.default_rng(42)
    n_layers = len(layer_specs)
    d_ff = int(m_model.info["intermediate_size"])
    n_heads = int(m_model.info["num_attention_heads"])
    head_dim = int(m_model.info["head_dim"])
    n_plus = [rng.uniform(0.5, 3.0, size=d_ff).astype(np.float32) for _ in range(n_layers)]
    n_minus = [rng.uniform(0.5, 3.0, size=d_ff).astype(np.float32) for _ in range(n_layers)]
    h_scale = [rng.uniform(0.5, 3.0, size=n_heads).astype(np.float32) for _ in range(n_layers)]

    tok = AutoTokenizer.from_pretrained(str(path))
    ids = tok.encode(
        "The quick brown fox jumps over the lazy dog while studying neural activations across layers."
    )[:24]
    spans = [(0, len(ids), 0)]  # includes sink pos 0 at row 0
    traces = [
        ("mlp", 0, 5),
        ("mlp", n_layers - 1, d_ff - 1),
        ("head", 0, 0),
        ("head", n_layers - 1, n_heads - 1),
    ]
    pop_row = 7
    layers_cfg = [
        {
            "deltanet": False,
            "d_ff": d_ff,
            "n_heads": n_heads,
            "head_dim": head_dim,
            "attn_out_norm_eps": eps_list[L],
            "neuron_scale_plus": n_plus[L],
            "neuron_scale_minus": n_minus[L],
            "head_scale": h_scale[L],
            "head_grams": m_grams[L].reshape(-1),
        }
        for L in range(n_layers)
    ]

    wire = _core.build_activity_wire(
        layers_cfg, len(ids), spans, traces=traces, population_row=pop_row,
    )
    prep = m_model.prepare_hooks_from_wire(wire.json, wire.buffers)
    sess = m_model.new_session(len(ids) + 16)
    # Chunked 2-segment replay to exercise StateBank persistence across forwards.
    m_model.forward_prepared([ids[:11]], prepared=prep, session=sess, return_logits=False)
    m_model.forward_prepared([ids[11:]], prepared=prep, session=sess, return_logits=False)
    m_res = wire.decode(sess.read_state(wire.state_slot), top=32)

    n_peaks, h_peaks, t_traces, t_pop_n, t_pop_h = _torch_activity_reference(
        t_model, layer_specs, ids, spans, n_plus, n_minus, h_scale, traces, pop_row,
    )

    for idx, tr in enumerate(traces):
        assert m_res["traces"][idx][0] == 0.0
        assert _rel(m_res["traces"][idx], t_traces[tr]) <= val_tol

    assert m_res["population"] is not None
    assert m_res["population"]["raw_index"] == pop_row
    for pl in m_res["population"]["layers"]:
        L = pl["layer"]
        assert _rel(pl["neurons"], t_pop_n[L]) <= val_tol
        assert _rel(pl["heads"], t_pop_h[L]) <= val_tol

    _assert_top_parity(m_res["top"], n_peaks, h_peaks, n_layers, d_ff, n_heads, top=32, val_tol=val_tol)
