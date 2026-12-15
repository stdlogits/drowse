"""The melatonin wire through drowse._core, pinned for the browser binding.

``tests/fixtures/melatonin_wire.json`` holds a handful of steering programs as
inputs (a model's neutral means and whitener rows, two stored manifolds, and
each program's terms, target sites and gate-score grid) with what the Python
binding builds from them: the program's controls, gate keys and reads, the
wire's JSON (by sha256) and buffers (by length and sha256 of their
little-endian f32 bytes), the curved kernels, and the frame and active mask
at every point of the grid. It also pins geometry-probe and unit-gate scores,
geometry-probe host readings (cold, warm-started and bare) and the compose
functions the term editor uses.

``crates/drowse-core-wasm/tests/melatonin_wire.mjs`` rebuilds every case
through the wasm binding and asserts the same outputs, byte for byte;
``tests/steering/test_melatonin_wire_identity.py`` rebuilds them through this
module and asserts the committed outputs still hold. The inputs are the
source of truth on both sides (the curved manifold comes from a torch fit,
which need not repeat to the bit across platforms), so regenerate the whole
fixture only when the program or wire format changes::

    python -m tests.support.wire_identity

Encodings: layer-keyed maps have string keys; a score is a number, ``"nan"``
or absent; a frame is a string of fire codes (``0`` off, ``1`` every row,
``2`` the last row) and a mask one of ``0``/``1``; floats are exact
(every f32 input is an f32 value, and JSON round-trips f64).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from drowse import _core

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "melatonin_wire.json"

N_LAYERS = 4
D = 8
#: One head's width at `attn.z`, and the number of heads.
HEAD_DIM = 2
N_HEADS = 4

#: ``[prefill, ends_prompt, rows, thinking, gen_step]``: a prompt chunk short
#: of the end, the prompt's end (several rows, in each phase, and one row),
#: then decode steps.
_STATES = [
    [True, False, 4, False, 0],
    [True, True, 4, False, 0],
    [True, True, 4, True, 0],
    [True, True, 1, False, 0],
    [False, False, 1, False, 0],
    [False, False, 1, False, 1],
    [False, False, 1, True, 1],
    [False, False, 1, False, 3],
    [False, False, 1, True, 6],
    [False, False, 1, False, 40],
]

_BOTH: dict[str, Any] = {
    "prompt": True, "generated": True, "thinking": True, "response": True,
    "first_n": None, "after_n": None, "gate": None,
}


def _control(**fields: Any) -> dict[str, Any]:
    return {**_BOTH, **fields}


def _gate(probe: str, op: str, threshold: float, **fields: Any) -> dict[str, Any]:
    return _control(prompt=False, gate={"probe": probe, "op": op, "threshold": threshold}, **fields)


# ------------------------------------------------------------------ inputs ---


def _grid(x: np.ndarray) -> np.ndarray:
    """Round to multiples of 1/1024: exact in f32 and short in JSON."""
    return np.round(np.asarray(x, dtype=np.float64) * 1024.0) / 1024.0


def _f32(x: Any) -> Any:
    """Nested lists of the f32 values of ``x`` (as Python floats)."""
    return np.asarray(x, dtype=np.float32).astype(np.float64).tolist()


def _layers(values: dict[int, Any]) -> dict[str, Any]:
    return {str(layer): value for layer, value in sorted(values.items())}


def _model() -> dict[str, Any]:
    rng = np.random.default_rng(5)
    means: dict[int, Any] = {}
    activations: dict[int, Any] = {}
    for layer in range(N_LAYERS):
        mean = _grid(rng.normal(scale=0.5, size=D))
        scale = 0.5 + rng.uniform(size=D)
        rows = _grid(mean + rng.normal(size=(24, D)) * scale)
        means[layer] = mean.tolist()
        activations[layer] = rows.tolist()
    return {
        "n_layers": N_LAYERS, "d_model": D, "ridge_scale": 1.0,
        "means": _layers(means), "activations": _layers(activations),
    }


def _manifold_parts(manifold: _core.Manifold) -> dict[str, Any]:
    layers = {}
    for layer, parts in manifold.layers.items():
        layers[layer] = {
            name: None if value is None else _f32(value) for name, value in parts.items()
        }
    return {
        "name": manifold.name,
        "domain": manifold.domain,
        "node_labels": list(manifold.node_labels),
        "node_coords": _f32(manifold.node_coords),
        "layers": _layers(layers),
        "feature_space": manifold.feature_space,
        "node_roles": list(manifold.node_roles),
        "node_kinds": list(manifold.node_kinds),
        "shares": _layers(dict(manifold.shares)),
        "origins": _layers({k: _f32(v) for k, v in manifold.origins.items()}),
    }


def _fan(model: dict[str, Any], whitener: _core.Whitener) -> dict[str, Any]:
    """A flat 2-D manifold over three nodes, fitted per layer at its own scale."""
    from drowse.geometry.domains import CustomDomain

    spread = _grid(np.random.default_rng(11).normal(size=(3, D)))
    layers = {}
    for layer, scale in enumerate((1.0, 3.0, 2.0, 0.5)):
        mean = np.asarray(model["means"][str(layer)], dtype=np.float32)
        parts, *_ = _core.fit_affine_subspace(
            (mean + scale * spread).astype(np.float32), neutral_mean=mean, n_components=2,
            whitener=whitener, layer=layer,
        )
        layers[layer] = parts
    manifold = _core.Manifold(
        "fan", CustomDomain(2).to_spec(), ["n0", "n1", "n2"],
        np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]], dtype=np.float32), layers,
        "raw", ["pirate", None, "critic"], [None] * 3, dict.fromkeys(layers, 1.0),
    )
    return _manifold_parts(manifold)


def _curve() -> dict[str, Any]:
    from drowse.geometry.coreconv import manifold_to_core
    from tests.support.curved import curved_stack_manifold

    return _manifold_parts(manifold_to_core(curved_stack_manifold(N_LAYERS)))


def _vec(rng: np.random.Generator, size: int = D, scale: float = 1.0) -> list[float]:
    return _grid(rng.normal(scale=scale, size=size)).tolist()


def _cases() -> list[dict[str, Any]]:
    rng = np.random.default_rng(7)
    dense = [[HEAD_DIM, False, False]] * N_LAYERS
    normed = [[HEAD_DIM, True, False], [HEAD_DIM, False, False], [HEAD_DIM, True, False],
              [HEAD_DIM, False, False]]
    width = N_HEADS * HEAD_DIM
    return [
        {
            "name": "affine",
            "terms": [
                {"op": "vector", "name": "a", "alpha": 0.5,
                 "directions": _layers({1: _vec(rng), 2: _vec(rng)})},
                {"op": "push", "coeff": 1.0,
                 "basis": _layers({1: np.eye(D)[:2].tolist(), 3: [_vec(rng)]}),
                 "coords": _layers({1: [0.5, -0.25], 3: [0.75]})},
                {"op": "manifold", "name": "fan", "manifold": "fan", "position": "n1",
                 "along": 0.5, "layers": [1, 2], "term": "fan%n1{1-2}"},
                {"op": "manifold", "name": "fan", "manifold": "fan", "position": [0.0, 1.0],
                 "along": 0.5, "layers": [0, 3], "term": "fan%0,1{0,3}"},
                {"op": "vector", "name": "b", "alpha": -0.3, "layers": "workspace",
                 "control": _control(prompt=False, first_n=4),
                 "directions": _layers({k: _vec(rng) for k in range(N_LAYERS)})},
            ],
            "sites": {"d_model": D, "layers": dense},
        },
        {
            "name": "ablation",
            "terms": [
                {"op": "ablation", "name": "c", "coeff": 1.0, "layers": [1, 3],
                 "directions": _layers({k: _vec(rng) for k in range(N_LAYERS)})},
                {"op": "ablate", "coeff": 0.5, "control": _control(generated=False),
                 "directions": _layers({2: [_vec(rng), _vec(rng)]})},
                {"op": "ablate", "coeff": 1.0, "control": _control(prompt=False, after_n=2),
                 "directions": _layers({0: _vec(rng)})},
                {"op": "vector", "name": "d", "alpha": 0.25,
                 "control": _control(prompt=False, response=False),
                 "directions": _layers({2: _vec(rng)})},
            ],
            "sites": {"d_model": D, "layers": dense},
        },
        {
            "name": "dense_units",
            "terms": [
                {"op": "unit", "name": "neuron/L1n3", "coeff": 1.0,
                 "unit": {"layer": 1, "point": "mlp.act", "start": 3, "stop": 4, "width": 16,
                          "mean": _vec(rng, 1)}},
                {"op": "unit", "name": "head/L2h1", "coeff": 0.6,
                 "control": _control(prompt=False),
                 "unit": {"layer": 2, "point": "attn.z", "start": HEAD_DIM,
                          "stop": 2 * HEAD_DIM, "width": width, "mean": _vec(rng, HEAD_DIM)}},
                {"op": "unit", "name": "head/L2h3", "coeff": 1.0,
                 "control": _gate("neuron/L1n3", ">", 0.5),
                 "unit": {"layer": 2, "point": "attn.z", "start": 3 * HEAD_DIM,
                          "stop": 4 * HEAD_DIM, "width": width, "mean": _vec(rng, HEAD_DIM)}},
                {"op": "vector", "name": "a", "alpha": 0.3,
                 "control": _gate("head/L2h1", ">", 0.5),
                 "directions": _layers({3: _vec(rng)})},
            ],
            "sites": {"d_model": D, "layers": normed},
        },
        {
            "name": "sparse_units",
            "terms": [
                {"op": "unit", "name": "neuron/L2n5", "coeff": 1.0,
                 "unit": {"layer": 2, "point": "mlp.experts", "start": 5, "stop": 6,
                          "width": 64, "mean": _vec(rng, 1)}},
                {"op": "unit", "name": "neuron/L2n9", "coeff": 0.5,
                 "unit": {"layer": 2, "point": "mlp.experts", "start": 9, "stop": 10,
                          "width": 64, "mean": _vec(rng, 1)}},
                {"op": "unit", "name": "expert/L2e1", "coeff": 0.5,
                 "control": _gate("expert/L3e2", ">", 0.2),
                 "unit": {"layer": 2, "point": "mlp.experts", "expert": True, "start": 1,
                          "stop": 2, "width": 4, "mean": _vec(rng)}},
                {"op": "unit", "name": "neuron/L1n5", "coeff": 1.0,
                 "unit": {"layer": 1, "point": "mlp.experts", "start": 5, "stop": 6,
                          "width": 64, "mean": _vec(rng, 1)}},
            ],
            "sites": {"d_model": D, "layers": dense},
            "down": True,
        },
        {
            "name": "gated",
            "terms": [
                {"op": "vector", "name": "a", "alpha": 0.5,
                 "control": _gate("curve[0]", ">", 0.1),
                 "directions": _layers({1: _vec(rng), 2: _vec(rng)})},
                {"op": "ablation", "name": "c", "coeff": 1.0,
                 "control": _gate("curve@n1", "<", 0.5, first_n=8),
                 "directions": _layers({2: _vec(rng)})},
                {"op": "vector", "name": "e", "alpha": -0.4,
                 "control": _gate("curve:fraction", ">=", 0.0, thinking=False),
                 "directions": _layers({0: _vec(rng)})},
                {"op": "vector", "name": "f", "alpha": 0.2,
                 "control": _gate("neuron/L1n3", "<=", -0.25, after_n=1),
                 "directions": _layers({3: _vec(rng)})},
                {"op": "vector", "name": "g", "alpha": 0.2,
                 "control": _gate("jlens/#12", ">", 1.5),
                 "directions": _layers({3: _vec(rng)})},
                {"op": "push", "coeff": 0.5, "control": _gate("curve[0]", ">", 0.1),
                 "basis": _layers({1: [_vec(rng)]}), "coords": _layers({1: [1.0]})},
            ],
            "sites": {"d_model": D, "layers": dense, "residual_probes": {"curve": [1, 2]}},
        },
        {
            "name": "curved",
            "terms": [
                {"op": "manifold", "name": "curve", "manifold": "curve", "position": "n1",
                 "along": 0.6, "onto": 0.3},
                {"op": "vector", "name": "a", "alpha": 0.25,
                 "directions": _layers({0: _vec(rng), 2: _vec(rng)})},
            ],
            "sites": {"d_model": D, "layers": dense},
        },
        {
            "name": "curved_gated",
            "terms": [
                {"op": "manifold", "name": "curve", "manifold": "curve", "position": [0.25],
                 "along": 0.8, "layers": [0, 1], "term": "curve%0.25{0-1}",
                 "control": _gate("curve:membership", ">", 0.5)},
                {"op": "manifold", "name": "curve", "manifold": "curve", "position": "n3",
                 "along": 0.4, "onto": 0.5, "layers": [2, 3], "term": "curve%n3{2-3}",
                 "control": _control(prompt=False)},
            ],
            "sites": {"d_model": D, "layers": dense, "residual_probes": {"curve": [0, 3]}},
        },
        {
            "name": "reads",
            "terms": [
                {"op": "vector", "name": "a", "alpha": 0.5,
                 "control": _gate("head/L0h1", ">", 0.5),
                 "directions": _layers({1: _vec(rng)})},
                {"op": "vector", "name": "b", "alpha": 0.5,
                 "control": _gate("head/L1h0", ">", 0.5),
                 "directions": _layers({1: _vec(rng)})},
                {"op": "vector", "name": "c", "alpha": 0.5,
                 "control": _gate("attn/L2a3", ">", 0.5),
                 "directions": _layers({1: _vec(rng)})},
                {"op": "vector", "name": "d", "alpha": 0.5,
                 "control": _gate("fan~n2", ">", 0.5),
                 "directions": _layers({1: _vec(rng)})},
                {"op": "vector", "name": "e", "alpha": 0.5,
                 "control": _gate("fan[1]", ">", 0.5),
                 "directions": _layers({2: _vec(rng)})},
                {"op": "vector", "name": "f", "alpha": 0.5,
                 "control": _gate("mood", ">", 0.5),
                 "directions": _layers({2: _vec(rng)})},
            ],
            "sites": {"d_model": D, "layers": normed,
                      "residual_probes": {"fan": [0, 1, 2, 3]}},
        },
        {"name": "empty", "terms": [], "sites": {"d_model": D, "layers": dense}},
    ]


def _score_sets(keys: list[str]) -> list[dict[str, Any]]:
    """Every key missing, NaN, low, high, at its threshold, and mixed."""
    sets: list[dict[str, Any]] = [{}, dict.fromkeys(keys, "nan"), dict.fromkeys(keys, -1.0),
                                  dict.fromkeys(keys, 2.0), dict.fromkeys(keys, 0.5)]
    sets.append({k: [0.75, "nan", -0.25, 0.1][i % 4] for i, k in enumerate(keys)})
    sets.append({k: 0.0 for i, k in enumerate(keys) if i % 2})
    return sets


def _probe_inputs(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    for name, keys in (
        ("curve", ["curve", "curve[0]", "curve[3]", "curve:fraction", "curve:membership",
                   "curve@n1", "curve~n2", "curve@nope"]),
        ("fan", ["fan", "fan[1]", "fan:fraction", "fan:membership", "fan@n0", "fan~n2"]),
    ):
        for top_n in (3, -1):
            hidden = [_layers({k: _vec(rng, scale=2.0) for k in range(N_LAYERS)})
                      for _ in range(3)]
            out.append({"manifold": name, "top_n": top_n, "keys": keys, "hidden": hidden})
    return out


def _unit_gate_inputs(rng: np.random.Generator) -> list[dict[str, Any]]:
    m = _grid(rng.normal(size=(6, 3)))
    gram = (m.T @ m).tolist()
    return [
        {"kind": "neuron", "scale": [2.0, 4.0], "act": [1.0]},
        {"kind": "neuron", "scale": [2.0, 4.0], "act": [-2.0]},
        {"kind": "neuron", "scale": [0.0, 1e-9], "act": [-3e-6]},
        {"kind": "attn", "scale": [0.5, 0.25], "act": [0.375]},
        {"kind": "expert", "scale": [0.0], "act": [3e-6]},
        {"kind": "expert", "scale": ["nan"], "act": [1.0]},
        {"kind": "head", "scale": [1.5], "gram": gram, "act": _vec(rng, 3)},
        {"kind": "head", "scale": [0.75], "gram": gram, "norm": [6.0, 1e-6],
         "act": _vec(rng, 3), "proj": _vec(rng, 6)},
        {"kind": "head", "scale": [2.0], "gram": [[1.0, 0.0], [0.0, -4.0]], "act": [0.5, 1.0]},
    ]


def _function_inputs() -> dict[str, Any]:
    return {
        "select_term_layers": [
            {"term": "a{1-2}", "fitted": [0, 1, 2, 3], "layers": [1, 2]},
            {"term": "a", "fitted": [0, 2], "layers": None},
            {"term": "a{workspace}", "fitted": [0, 1, 2, 3], "layers": "workspace"},
        ],
        "term_layers": [
            {"name": "neuron/L2n1", "source": {"kind": "unit", "layer": 2}, "layers": None},
            {"name": "!c", "source": {"kind": "ablation", "fitted": [0, 1, 3]}, "layers": [1]},
            {"name": "fan%n1", "source": {"kind": "manifold", "manifold": "fan",
                                          "position": "n1"}, "layers": None},
            {"name": "fan%0,1", "source": {"kind": "manifold", "manifold": "fan",
                                           "position": [0.0, 1.0]}, "layers": [0, 3]},
            {"name": "curve%n2", "source": {"kind": "manifold", "manifold": "curve",
                                            "position": "n2"}, "layers": "workspace"},
            {"name": "a", "source": {"kind": "push", "directions": _layers(
                {0: [1.0] * D, 2: [0.5, -0.5] * (D // 2)})}, "layers": None},
        ],
        "resolve_scope_role": [
            [{"kind": "additive", "key": "a"}, {"kind": "other"}],
            [{"kind": "additive", "key": "a:role-pirate{1-2}"}, {"kind": "additive", "key": "b"}],
            [{"kind": "manifold", "manifold": "fan", "position": "n0", "coeff": 0.5},
             {"kind": "manifold", "manifold": "fan", "position": [-0.9, -1.1], "coeff": -0.8}],
            [{"kind": "manifold", "manifold": None, "position": "n1", "coeff": 0.5},
             {"kind": "additive", "key": "b:role-critic"},
             {"kind": "manifold", "manifold": "fan", "position": "n0", "coeff": 0.5}],
            [{"kind": "additive", "key": "a:role-pirate"}, {"kind": "additive", "key": "b:role-x"}],
        ],
        "affine_manifold_push": [
            {"manifold": "fan", "position": "n2"},
            {"manifold": "fan", "position": [0.5, -0.5]},
        ],
    }


def _error_inputs() -> list[dict[str, Any]]:
    """Programs and targets each binding must refuse with the same error."""
    dense = [[HEAD_DIM, False, False]] * N_LAYERS
    vector = {"op": "vector", "name": "a", "alpha": 0.5,
              "directions": _layers({1: [0.5] * D})}
    sparse = {"op": "unit", "name": "neuron/L2n5", "coeff": 1.0,
              "unit": {"layer": 2, "point": "mlp.experts", "start": 5, "stop": 6,
                       "width": 64, "mean": [0.5]}}
    curve = {"op": "manifold", "name": "curve", "manifold": "curve", "along": 0.5}
    return [
        {"name": "wide_target", "terms": [vector], "sites": {"d_model": 16, "layers": dense}},
        {"name": "short_target", "terms": [vector],
         "sites": {"d_model": D, "layers": dense[:3]}},
        {"name": "no_down_column", "terms": [sparse], "sites": {"d_model": D, "layers": dense}},
        {"name": "normed_mlp", "terms": [sparse],
         "sites": {"d_model": D, "layers": [[HEAD_DIM, False, True]] * N_LAYERS},
         "sparse_down": _layers({2: {"5": [0.25] * D}})},
        {"name": "headless", "terms": [{**vector, "control": _gate("head/L1h0", ">", 0.5)}],
         "sites": {"d_model": D, "layers": [[0, False, False]] * N_LAYERS}},
        {"name": "overlap", "terms": [{**curve, "position": "n1"}, {**curve, "position": "n3"}],
         "sites": {"d_model": D, "layers": dense}},
        {"name": "unknown_label", "terms": [{**curve, "position": "nope"}],
         "sites": {"d_model": D, "layers": dense}},
        {"name": "out_of_range", "terms": [{**vector, "layers": [7]}],
         "sites": {"d_model": D, "layers": dense}},
    ]


def build_inputs() -> dict[str, Any]:
    """The fixture's inputs, built afresh (curved fits go through torch)."""
    model = _model()
    whitener = whitener_of(model)
    rng = np.random.default_rng(13)
    return {
        "model": model,
        "manifolds": {"fan": _fan(model, whitener), "curve": _curve()},
        "states": _STATES,
        "cases": _cases(),
        "probes": _probe_inputs(rng),
        "unit_gates": _unit_gate_inputs(rng),
        "functions": _function_inputs(),
        "errors": _error_inputs(),
    }


# ------------------------------------------------- inputs through drowse._core ---


def _int_keys(values: dict[str, Any], of: Any = lambda v: v) -> dict[int, Any]:
    return {int(k): of(v) for k, v in values.items()}


def _num(value: Any) -> float:
    return math.nan if value == "nan" else float(value)


def _arr(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def whitener_of(model: dict[str, Any]) -> _core.Whitener:
    return _core.Whitener.fit(
        _int_keys(model["activations"], lambda v: np.asarray(v, dtype=np.float32)),
        _int_keys(model["means"], lambda v: np.asarray(v, dtype=np.float32)),
        model["ridge_scale"],
    )


def manifold_of(parts: dict[str, Any]) -> _core.Manifold:
    def f32(value: Any) -> np.ndarray | None:
        return None if value is None else np.asarray(value, dtype=np.float32)

    return _core.Manifold(
        parts["name"], parts["domain"], parts["node_labels"], f32(parts["node_coords"]),
        _int_keys(parts["layers"], lambda sub: {k: f32(v) for k, v in sub.items()}),
        parts["feature_space"], parts["node_roles"], parts["node_kinds"],
        _int_keys(parts["shares"], float), _int_keys(parts["origins"], f32),
    )


def _trigger(control: dict[str, Any] | None) -> tuple[Any, ...] | None:
    if control is None:
        return None
    gate = control["gate"]
    return (
        control["prompt"], control["generated"], control["thinking"], control["response"],
        control["first_n"], control["after_n"],
        None if gate is None else (gate["probe"], gate["op"], gate["threshold"]),
    )


def _control_json(trigger: tuple[Any, ...]) -> dict[str, Any]:
    prompt, generated, thinking, response, first_n, after_n, gate = trigger
    return {
        "prompt": prompt, "generated": generated, "thinking": thinking, "response": response,
        "first_n": first_n, "after_n": after_n,
        "gate": None if gate is None else {"probe": gate[0], "op": gate[1], "threshold": gate[2]},
    }


def _scope(layers: Any) -> Any:
    return tuple(layers) if isinstance(layers, list) else layers


def _position(position: Any) -> Any:
    return tuple(position) if isinstance(position, list) else position


def _channel_json(channel: tuple[str, Any]) -> dict[str, Any]:
    kind, arg = channel
    if kind == "axis":
        return {"kind": "axis", "index": arg}
    if kind in ("distance", "assignment"):
        return {"kind": kind, "label": arg}
    return {"kind": kind}


def _wire_read_json(read: dict[str, Any]) -> dict[str, Any]:
    if read["kind"] == "unit":
        kind, layer, index = read["unit"]
        return {"kind": "unit", "unit": {"kind": kind, "layer": layer, "index": index},
                "tag": read["tag"], "proj_tag": read["proj_tag"]}
    if read["kind"] == "residual":
        return {"kind": "residual", "layers": [list(entry) for entry in read["layers"]]}
    return dict(read)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _f32_digest(values: Any) -> dict[str, Any]:
    array = np.ascontiguousarray(values, dtype="<f4")
    return {"len": int(array.size), "sha256": _sha(array.tobytes())}


def _bits(flags: Any) -> str:
    return "".join("1" if flag else "0" for flag in flags)


def _codes(frame: Any) -> str:
    return "".join(str(int(code)) for code in frame)


def _number_out(value: float | None) -> Any:
    if value is None:
        return None
    return "nan" if math.isnan(value) else value


def _compose(case: dict[str, Any], model: dict[str, Any], whitener: _core.Whitener,
             manifolds: dict[str, _core.Manifold]) -> _core.Program:
    composer = _core.Composer(model["n_layers"], _int_keys(model["means"], _arr), whitener)
    for term in case["terms"]:
        op, trigger = term["op"], _trigger(term.get("control"))
        if op == "push":
            composer.add_push(_int_keys(term["basis"], _arr), _int_keys(term["coords"], _arr),
                              term["coeff"], trigger)
        elif op == "ablate":
            composer.add_ablate(_int_keys(term["directions"], _arr), term["coeff"], trigger)
        elif op in ("vector", "ablation"):
            add = composer.add_vector if op == "vector" else composer.add_ablation
            add(term["name"], _int_keys(term["directions"], _arr),
                term["alpha"] if op == "vector" else term["coeff"], trigger,
                _scope(term.get("layers")))
        elif op == "manifold":
            composer.add_manifold(
                term["name"], manifolds[term["manifold"]], _position(term["position"]),
                term["along"], term.get("onto", 0.0), trigger, _scope(term.get("layers")),
                term.get("term"),
            )
        elif op == "unit":
            unit = term["unit"]
            composer.add_unit(term["name"], unit["layer"], unit["point"], unit["start"],
                              unit["stop"], unit["width"], _arr(unit["mean"]), term["coeff"],
                              trigger, unit.get("expert", False))
        else:
            raise ValueError(f"unknown term op {op!r}")
    return composer.finish()


def sparse_down(case: dict[str, Any], program: _core.Program) -> dict[str, Any] | None:
    """Deterministic down columns for the neurons the program needs."""
    if not case.get("down"):
        return None
    return _layers({
        layer: {str(n): _grid(np.cos(np.arange(D) * 0.7 + n + 0.3 * layer)).tolist()
                for n in neurons}
        for layer, neurons in program.melatonin_down_needed().items()
    })


def _wire_out(wire: _core.MelatoninWire) -> dict[str, Any]:
    body = json.loads(wire.json)
    for action in body["actions"]:
        if "source" in action:
            action["source"] = "sha256:" + _sha(action["source"].encode())
    return {
        "json_sha256": _sha(wire.json.encode()),
        "state_slots": body.get("state_slots", {}),
        "actions": body["actions"],
        "buffers": [_f32_digest(b) for b in wire.buffers],
        "num_actions": wire.num_actions,
        "action_controls": wire.action_controls,
        "action_last": wire.action_last,
        "control_actions": wire.control_actions,
        "reads": [_wire_read_json(r) for r in wire.reads()],
        "state": [{"slot": slot, "len": n} for slot, n in wire.state],
    }


def _wire(program: _core.Program, case: dict[str, Any]) -> _core.MelatoninWire:
    sites = case["sites"]
    down = case.get("sparse_down")
    return program.to_melatonin_wire(
        sites["d_model"], [tuple(layer) for layer in sites["layers"]],
        sites.get("residual_probes"),
        None if down is None else _int_keys(
            down, lambda cols: _int_keys(cols, lambda c: np.asarray(c, dtype=np.float32))),
    )


def case_outputs(case: dict[str, Any], inputs: dict[str, Any], whitener: _core.Whitener,
                 manifolds: dict[str, _core.Manifold]) -> dict[str, Any]:
    """One case's program, wire, curved kernels and frame/mask grid."""
    program = _compose(case, inputs["model"], whitener, manifolds)
    wire = _wire(program, case)
    curved = []
    for layer in program.layers():
        for index, op in enumerate(program.residual(layer)):
            if op["kind"] != "curved":
                continue
            source, entry, params, state_len, uniforms = program.pack_curved(layer, index)
            curved.append({"layer": layer, "index": index,
                           "source_sha256": _sha(source.encode()), "entry_point": entry,
                           "params": _f32_digest(params), "state_len": state_len,
                           "uniforms": list(uniforms)})
    frames = []
    for prefill, ends_prompt, rows, thinking, gen_step in inputs["states"]:
        for scores in case["scores"]:
            frame = program.frame(prefill, thinking, gen_step,
                                  {k: _num(v) for k, v in scores.items()},
                                  ends_prompt=ends_prompt, rows=rows)
            frames.append(_codes(frame) + "|" + _bits(wire.mask(frame)))
    return {
        "program": {
            "format": program.format, "n_layers": program.n_layers,
            "d_model": program.d_model, "is_empty": not program,
            "controls": [_control_json(c) for c in program.controls],
            "gate_keys": program.gate_keys, "state_lens": program.state_lens,
            "layers": program.layers(),
            "reads": [{"probe": probe, "channels": [_channel_json(c) for c in channels]}
                      for probe, channels in program.reads()],
            "gate_sources": [{"key": key, "read": read, "channel": _channel_json(channel)}
                             for key, read, channel in program.gate_sources()],
            "down_needed": {str(k): v for k, v in program.melatonin_down_needed().items()},
        },
        "wire": _wire_out(wire),
        "curved": curved,
        "frames": frames,
    }


def probe_outputs(probe: dict[str, Any], whitener: _core.Whitener,
                  manifolds: dict[str, _core.Manifold]) -> list[list[Any]]:
    """Each hidden state's gate value for each key."""
    attached = _core.GeometryProbe(probe["manifold"], manifolds[probe["manifold"]], whitener,
                                   probe["top_n"])
    return [
        [_number_out(attached.gate_value(_int_keys(hidden, _arr), key)) for key in probe["keys"]]
        for hidden in probe["hidden"]
    ]


def _reading_json(value: Any) -> Any:
    """A read's dict in the fixture's encoding: lists, string layer keys, ``"nan"``."""
    if isinstance(value, dict):
        return {str(key): _reading_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_reading_json(item) for item in value]
    if isinstance(value, float):
        return _number_out(value)
    return value


def probe_read_outputs(probe: dict[str, Any], whitener: _core.Whitener,
                       manifolds: dict[str, _core.Manifold]) -> list[dict[str, Any]]:
    """Each hidden state's host reading, in order: whole (with the depth axis and the
    per-layer whitened queries), warm-started from the previous state's feet, and bare
    (no foot, distances or traces)."""
    attached = _core.GeometryProbe(probe["manifold"], manifolds[probe["manifold"]], whitener,
                                   probe["top_n"])
    out = []
    feet = None
    for hidden in probe["hidden"]:
        state = _int_keys(hidden, _arr)
        whole = attached.read(state, n_layers=N_LAYERS, subspace=True)
        warm = None if feet is None else attached.read(
            state, n_layers=N_LAYERS, warm=[np.asarray(foot) for foot in feet])
        bare = attached.read(state, foot=False, distances=False, traces=False)
        feet = whole["feet"]
        out.append({"whole": _reading_json(whole), "warm": _reading_json(warm),
                    "bare": _reading_json(bare)})
    return out


def unit_gate_output(gate: dict[str, Any]) -> Any:
    unit = _core.UnitGate(
        gate["kind"], [_num(s) for s in gate["scale"]],
        None if gate.get("gram") is None else _arr(gate["gram"]),
        None if gate.get("norm") is None else tuple(gate["norm"]),
    )
    proj = gate.get("proj")
    return _number_out(unit.value(_arr(gate["act"]), None if proj is None else _arr(proj)))


def function_outputs(functions: dict[str, Any], inputs: dict[str, Any],
                     whitener: _core.Whitener,
                     manifolds: dict[str, _core.Manifold]) -> dict[str, Any]:
    model = inputs["model"]
    means = _int_keys(model["means"], _arr)

    def source(spec: dict[str, Any]) -> tuple[Any, ...]:
        kind = spec["kind"]
        if kind == "unit":
            return ("unit", spec["layer"])
        if kind == "ablation":
            return ("ablation", spec["fitted"])
        if kind == "manifold":
            return ("manifold", manifolds[spec["manifold"]], _position(spec["position"]))
        return ("push", _int_keys(spec["directions"], _arr))

    def entry(spec: dict[str, Any]) -> tuple[Any, ...]:
        if spec["kind"] == "additive":
            return ("additive", spec["key"])
        if spec["kind"] == "manifold":
            manifold = None if spec["manifold"] is None else manifolds[spec["manifold"]]
            return ("manifold", manifold, _position(spec["position"]), spec["coeff"])
        return ("other",)

    def push(spec: dict[str, Any]) -> dict[str, Any]:
        basis, coords = _core.affine_manifold_push(manifolds[spec["manifold"]],
                                                   _position(spec["position"]))
        return {
            "basis": {str(k): [_f64_digest(row) for row in np.atleast_2d(v)]
                      for k, v in basis.items()},
            "coords": {str(k): np.asarray(v, dtype=np.float64).tolist()
                       for k, v in coords.items()},
        }

    return {
        "select_term_layers": [
            _core.select_term_layers(s["term"], s["fitted"], _scope(s["layers"]),
                                     model["n_layers"])
            for s in functions["select_term_layers"]
        ],
        "term_layers": [
            dict(zip(("fitted", "share", "layers"), _core.term_layers(
                s["name"], source(s["source"]), _scope(s["layers"]), model["n_layers"],
                means, whitener,
            )))
            for s in functions["term_layers"]
        ],
        "resolve_scope_role": [
            _refused(lambda: dict(zip(
                ("role", "notes"), _core.resolve_scope_role([entry(e) for e in entries]),
            )))
            for entries in functions["resolve_scope_role"]
        ],
        "affine_manifold_push": [push(s) for s in functions["affine_manifold_push"]],
    }


def _refused(call: Any) -> Any:
    """``call()``, or the error it raises as ``{"error": class, "message": str}``."""
    try:
        return call()
    except Exception as error:  # every refusal is pinned by its class name
        # A KeyError subclass's str() quotes its message; the browser's doesn't.
        args = error.args
        message = args[0] if len(args) == 1 and isinstance(args[0], str) else str(error)
        return {"error": type(error).__name__, "message": message}


def error_output(spec: dict[str, Any], inputs: dict[str, Any], whitener: _core.Whitener,
                 manifolds: dict[str, _core.Manifold]) -> dict[str, Any]:
    """The refusal composing ``spec`` or emitting its wire raises."""
    def run() -> Any:
        program = _compose(spec, inputs["model"], whitener, manifolds)
        _wire(program, spec)
        return None

    out = _refused(run)
    if out is None:
        raise AssertionError(f"error case {spec['name']!r} was not refused")
    return out


def _f64_digest(values: Any) -> dict[str, Any]:
    array = np.ascontiguousarray(values, dtype="<f8")
    return {"len": int(array.size), "sha256": _sha(array.tobytes())}


def outputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """Everything the fixture pins, computed through drowse._core."""
    whitener = whitener_of(inputs["model"])
    manifolds = {name: manifold_of(parts) for name, parts in inputs["manifolds"].items()}
    return {
        "cases": {case["name"]: case_outputs(case, inputs, whitener, manifolds)
                  for case in inputs["cases"]},
        "probes": [probe_outputs(p, whitener, manifolds) for p in inputs["probes"]],
        "probe_reads": [probe_read_outputs(p, whitener, manifolds) for p in inputs["probes"]],
        "unit_gates": [unit_gate_output(g) for g in inputs["unit_gates"]],
        "functions": function_outputs(inputs["functions"], inputs, whitener, manifolds),
        "errors": {spec["name"]: error_output(spec, inputs, whitener, manifolds)
                   for spec in inputs["errors"]},
    }


def build_fixture() -> dict[str, Any]:
    inputs = build_inputs()
    whitener = whitener_of(inputs["model"])
    manifolds = {name: manifold_of(parts) for name, parts in inputs["manifolds"].items()}
    for case in inputs["cases"]:
        program = _compose(case, inputs["model"], whitener, manifolds)
        down = sparse_down(case, program)
        case.pop("down", None)
        if down is not None:
            case["sparse_down"] = down
        case["scores"] = _score_sets(program.gate_keys)
    return {"inputs": inputs, "outputs": outputs(inputs)}


def main() -> None:
    fixture = build_fixture()
    FIXTURE_PATH.write_text(json.dumps(fixture, indent=1, sort_keys=False) + "\n")
    sys.stderr.write(f"wrote {FIXTURE_PATH}\n")


if __name__ == "__main__":
    main()
