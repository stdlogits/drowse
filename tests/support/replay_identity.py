"""Replay reducer bindings through drowse._core, pinned for the browser binding.

``tests/fixtures/replay_reducers.json`` pins:

- ``pack_head_gram`` across all four ``(gamma, centred)`` combinations and
  non-16-aligned dimensions (source sha256, entry point, uniforms, workgroups,
  state_len, and params digest);
- ``build_activity_wire`` (unsteered, mixed sandwich/non-sandwich layers,
  multi-span including negative/sink positions, traces, partial and full
  population) and ``Program.to_activity_wire`` (steered with dense unit
  ablations, affine residual push/ablation, curved write, and unit/geometry
  gates, including an out-of-span all-false frame);
- ``ActivityWire.decode`` over deterministic synthetic state buffers exercising
  tie-breaking, rank-0 valid peaks, rank-(-1) drops, traces and population;
- refusal cases (``RequestError``, ``ValueError``, ``UnexecutableProgramError``).

``crates/drowse-core-wasm/tests/replay_reducers.mjs`` rebuilds every case
through the wasm binding and asserts byte-for-byte equality;
``tests/steering/test_replay_reducers_identity.py`` asserts the Python binding
still reproduces the committed fixture. Regenerate after a deliberate change::

    python -m tests.support.replay_identity
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from drowse import _core
from tests.support import wire_identity

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "replay_reducers.json"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _f32_digest(arr: Any) -> dict[str, Any]:
    raw = np.ascontiguousarray(arr, dtype="<f4")
    return {"len": int(raw.size), "sha256": _sha(raw.tobytes())}


def _bits(flags: list[bool]) -> str:
    return "".join("1" if f else "0" for f in flags)


def _grid(rng: np.random.Generator, shape: tuple[int, ...], lo: float, hi: float) -> list[float]:
    vals = np.round(rng.uniform(lo, hi, size=shape) * 256.0) / 256.0
    return np.asarray(vals, dtype=np.float32).reshape(-1).astype(np.float64).tolist()


def _wire_digest(wire: _core.ActivityWire) -> dict[str, Any]:
    body = json.loads(wire.json)
    for action in body["actions"]:
        if "source" in action:
            action["source"] = f"sha256:{_sha(action['source'].encode('utf-8'))}"
    canonical = json.dumps(body, separators=(",", ":"), sort_keys=False)
    return {
        "json_sha256": _sha(canonical.encode("utf-8")),
        "buffers": [_f32_digest(b) for b in wire.buffers],
        "state_slot": wire.state_slot,
        "state_len": wire.state_len,
        "replay_actions": wire.replay_actions,
        "num_actions": wire.num_actions,
        "control_actions": wire.control_actions,
        "state": [[slot, length] for slot, length in wire.state],
        "reads": [wire_identity._wire_read_json(r) for r in wire.reads()],
    }


def _decode_out(res: dict[str, Any]) -> dict[str, Any]:
    pop = res["population"]
    return {
        "top": res["top"],
        "traces": [_f32_digest(t) for t in res["traces"]],
        "population": None if pop is None else {
            "raw_index": pop["raw_index"],
            "layers": [
                {
                    "layer": pl["layer"],
                    "neurons": _f32_digest(pl["neurons"]),
                    "heads": _f32_digest(pl["heads"]),
                }
                for pl in pop["layers"]
            ],
        },
    }


def _make_inputs() -> dict[str, Any]:
    rng = np.random.default_rng(2026)

    head_grams = [
        {"name": "plain", "n_heads": 2, "head_dim": 4, "d_model": 8, "gamma": None, "centred": False},
        {
            "name": "sandwich", "n_heads": 3, "head_dim": 20, "d_model": 24,
            "gamma": _grid(rng, (24,), 0.5, 1.5), "centred": False,
        },
        {"name": "layernorm", "n_heads": 4, "head_dim": 6, "d_model": 12, "gamma": None, "centred": True},
        {
            "name": "both", "n_heads": 2, "head_dim": 8, "d_model": 10,
            "gamma": _grid(rng, (10,), 0.25, 2.0), "centred": True,
        },
    ]

    # Unsteered 2-layer plan: L0 non-sandwich, L1 sandwich; multi-span with sink & unproduced rows.
    u_layers = [
        {
            "deltanet": False, "d_ff": 4, "n_heads": 2, "head_dim": 2, "attn_out_norm_eps": None,
            "neuron_scale_plus": [1.0, 2.0, 0.0, 0.5],
            "neuron_scale_minus": [0.5, 1.5, 1e-8, 2.0],
            "head_scale": [1.0, 0.0],
            "head_grams": _grid(rng, (2, 2, 2), -1.0, 1.0),
        },
        {
            "deltanet": False, "d_ff": 3, "n_heads": 2, "head_dim": 2, "attn_out_norm_eps": 1e-6,
            "neuron_scale_plus": [1.25, 0.75, 2.0],
            "neuron_scale_minus": [1.0, 1.0, 0.5],
            "head_scale": [0.5, 1.5],
            "head_grams": _grid(rng, (2, 2, 2), -1.0, 1.0),
        },
    ]
    u_state_len = (2 * 4 + 2 * 3) + (2 * 2 + 2 * 2) + (3 * 6) + (3 + 2) + (6 * 2)
    u_state = [0.0] * u_state_len
    # L0 neurons (off=0, d_ff=4): n0=-2.0@row1, n1=2.0@row3 (tie -> L0/mlp0 first), n2=0.0@row2 (valid 0), n3=never seen
    u_state[0], u_state[4] = -2.0, 2.0
    u_state[1], u_state[5] = 2.0, 4.0
    u_state[2], u_state[6] = 0.0, 3.0
    # L1 neurons (off=8, d_ff=3): n0=3.25@row4, n1=-3.25@row5 (tie -> L1/mlp0 first)
    u_state[8], u_state[11] = 3.25, 5.0
    u_state[9], u_state[12] = -3.25, 6.0
    # Heads: L0 off=14 (H=2): h0=1.5@row2; L1 off=18 (H=2): h0=1.5@row1 (tie -> L0/Q0 first), h1=4.0@row5
    u_state[14], u_state[16] = 1.5, 3.0
    u_state[18], u_state[20] = 1.5, 2.0
    u_state[19], u_state[21] = 4.0, 6.0
    # Traces (off=22, 3 traces * 6 rows)
    u_state[22 + 1] = -2.0
    u_state[22 + 6 + 4] = 3.25
    u_state[22 + 12 + 5] = 4.0
    # Population for L1 (off=40, 3 neurons + 2 heads)
    u_state[40:43] = [0.5, -1.25, 0.25]
    u_state[43:45] = [1.5, 2.5]

    # Steered 4-layer plan compatible with wire_identity's shared model (n_layers=4, d=8, head_dim=2).
    s_layers = [
        {
            "deltanet": False, "d_ff": 6, "n_heads": 4, "head_dim": 2,
            "attn_out_norm_eps": 1e-6 if L == 1 else None,
            "neuron_scale_plus": _grid(rng, (6,), 0.5, 2.0),
            "neuron_scale_minus": _grid(rng, (6,), 0.5, 2.0),
            "head_scale": _grid(rng, (4,), 0.5, 2.0),
            "head_grams": _grid(rng, (4, 2, 2), -0.5, 0.5),
        }
        for L in range(wire_identity.N_LAYERS)
    ]

    wire_fix = json.loads(wire_identity.FIXTURE_PATH.read_text())
    gated_case = next(c for c in wire_fix["inputs"]["cases"] if c["name"] == "gated")

    errors = [
        {"name": "gram_zero_dim", "op": "head_gram", "n_heads": 0, "head_dim": 4, "d_model": 8, "gamma": None, "centred": False},
        {"name": "gram_bad_gamma", "op": "head_gram", "n_heads": 2, "head_dim": 4, "d_model": 8, "gamma": [1.0, 2.0], "centred": False},
        {
            "name": "duplicate_trace", "op": "activity",
            "layers": u_layers, "row_count": 6, "spans": [[0, 6, 1]],
            "traces": [["mlp", 0, 1], ["mlp", 0, 1]], "population_row": None, "population_layers": [],
        },
        {
            "name": "pop_layers_without_row", "op": "activity",
            "layers": u_layers, "row_count": 6, "spans": [[0, 6, 1]],
            "traces": [], "population_row": None, "population_layers": [0],
        },
        {
            "name": "head_dim_too_large", "op": "activity",
            "layers": [{
                "deltanet": False, "d_ff": 0, "n_heads": 1, "head_dim": _core.REPLAY_MAX_HEAD_DIM + 1,
                "attn_out_norm_eps": None,
                "neuron_scale_plus": [], "neuron_scale_minus": [],
                "head_scale": [1.0],
                "head_grams": [],
            }],
            "row_count": 2, "spans": [[0, 2, 1]],
            "traces": [], "population_row": None, "population_layers": [],
        },
        {
            "name": "bad_state_len", "op": "decode", "state": [0.0, 0.0], "top": 4,
        },
    ]

    return {
        "head_grams": head_grams,
        "unsteered": {
            "layers": u_layers,
            "row_count": 6,
            "spans": [[0, 2, -1], [2, 4, 3]],
            "traces": [["mlp", 0, 0], ["mlp", 1, 0], ["head", 1, 1]],
            "population_row": 4,
            "population_layers": [1],
            "decode_state": u_state,
            "decode_top": 3,
        },
        "steered": {
            "layers": s_layers,
            "row_count": 5,
            "spans": [[0, 5, 2]],
            "traces": [["mlp", 1, 3], ["head", 2, 0]],
            "population_row": 2,
            "population_layers": [],
            "case": gated_case,
            "sites": {
                "d_model": wire_identity.D,
                "layers": [[2, L == 1, False] for L in range(wire_identity.N_LAYERS)],
                "residual_probes": gated_case["sites"]["residual_probes"],
            },
            "frames": [
                [True, True, True, True, True, True],
                [True, False, True, False, True, False],
                [False, False, False, False, False, False],  # out-of-span silent frame: reducers & reads stay on!
            ],
        },
        "errors": errors,
    }


def head_gram_output(spec: dict[str, Any]) -> dict[str, Any]:
    k = _core.pack_head_gram(
        spec["n_heads"], spec["head_dim"], spec["d_model"],
        gamma=spec["gamma"], centred=spec["centred"],
    )
    return {
        "source_sha256": _sha(k.source.encode("utf-8")),
        "entry_point": k.entry_point,
        "params": _f32_digest(k.params),
        "uniforms": k.uniforms,
        "workgroups": list(k.workgroups),
        "state_len": k.state_len,
    }


def unsteered_output(spec: dict[str, Any]) -> dict[str, Any]:
    wire = _core.build_activity_wire(
        spec["layers"], spec["row_count"],
        [tuple(s) for s in spec["spans"]],
        traces=[tuple(t) for t in spec["traces"]],
        population_row=spec["population_row"],
        population_layers=spec["population_layers"],
    )
    return {
        "wire": _wire_digest(wire),
        "mask": _bits(wire.mask()),
        "decoded": _decode_out(wire.decode(spec["decode_state"], top=spec["decode_top"])),
    }


def steered_output(spec: dict[str, Any]) -> dict[str, Any]:
    wire_fix = json.loads(wire_identity.FIXTURE_PATH.read_text())
    w_in = wire_fix["inputs"]
    whitener = wire_identity.whitener_of(w_in["model"])
    manifolds = {n: wire_identity.manifold_of(p) for n, p in w_in["manifolds"].items()}
    program = wire_identity._compose(spec["case"], w_in["model"], whitener, manifolds)
    sites = spec["sites"]
    wire = program.to_activity_wire(
        spec["layers"], spec["row_count"],
        [tuple(s) for s in spec["spans"]],
        sites["d_model"],
        [tuple(row) for row in sites["layers"]],
        traces=[tuple(t) for t in spec["traces"]],
        population_row=spec["population_row"],
        population_layers=spec["population_layers"],
        residual_probes=sites["residual_probes"],
    )
    return {
        "wire": _wire_digest(wire),
        "masks": [_bits(wire.mask(frame)) for frame in spec["frames"]],
    }


def error_output(spec: dict[str, Any], unsteered_spec: dict[str, Any]) -> dict[str, str]:
    try:
        if spec["op"] == "head_gram":
            _core.pack_head_gram(
                spec["n_heads"], spec["head_dim"], spec["d_model"],
                gamma=spec["gamma"], centred=spec["centred"],
            )
        elif spec["op"] == "activity":
            _core.build_activity_wire(
                spec["layers"], spec["row_count"],
                [tuple(s) for s in spec["spans"]],
                traces=[tuple(t) for t in spec["traces"]],
                population_row=spec["population_row"],
                population_layers=spec["population_layers"],
            )
        elif spec["op"] == "decode":
            wire = _core.build_activity_wire(
                unsteered_spec["layers"], unsteered_spec["row_count"],
                [tuple(s) for s in unsteered_spec["spans"]],
                traces=[tuple(t) for t in unsteered_spec["traces"]],
                population_row=unsteered_spec["population_row"],
                population_layers=unsteered_spec["population_layers"],
            )
            wire.decode(spec["state"], top=spec["top"])
        else:
            raise AssertionError(f"unknown error op {spec['op']}")
    except Exception as exc:  # noqa: BLE001 — fixture records exact exception class
        return {"error": type(exc).__name__, "message": str(exc)}
    raise AssertionError(f"expected refusal for {spec['name']}")


def build_fixture() -> dict[str, Any]:
    inputs = _make_inputs()
    outputs = {
        "constants": {
            "ACTIVITY_STATE_SLOT": _core.ACTIVITY_STATE_SLOT,
            "REPLAY_MAX_HEAD_DIM": _core.REPLAY_MAX_HEAD_DIM,
        },
        "head_grams": {g["name"]: head_gram_output(g) for g in inputs["head_grams"]},
        "unsteered": unsteered_output(inputs["unsteered"]),
        "steered": steered_output(inputs["steered"]),
        "errors": {e["name"]: error_output(e, inputs["unsteered"]) for e in inputs["errors"]},
    }
    return {"format": 1, "inputs": inputs, "outputs": outputs}


def main() -> None:
    fixture = build_fixture()
    FIXTURE_PATH.write_text(json.dumps(fixture, indent=2) + "\n")


if __name__ == "__main__":
    main()
