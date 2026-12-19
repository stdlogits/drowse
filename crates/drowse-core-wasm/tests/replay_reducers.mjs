// The browser binding builds what tests/fixtures/replay_reducers.json pins.
//
// Shared with tests/steering/test_replay_reducers_identity.py so Python
// (drowse._core) and WASM (@stdlogits/drowse/core) agree byte for byte on
// head-gram kernels, unsteered and steered activity wires, masks, decoding
// and refusals.

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

import * as core from "../dist/drowse_core_wasm.js";

core.initSync({
  module: readFileSync(new URL("../dist/drowse_core_wasm_bg.wasm", import.meta.url)),
});

const FIXTURE = JSON.parse(
  readFileSync(new URL("../../../tests/fixtures/replay_reducers.json", import.meta.url), "utf8"),
);
const WIRE_FIXTURE = JSON.parse(
  readFileSync(new URL("../../../tests/fixtures/melatonin_wire.json", import.meta.url), "utf8"),
);
const INPUTS = FIXTURE.inputs;
const EXPECTED = FIXTURE.outputs;

const sha = (bytes) => createHash("sha256").update(bytes).digest("hex");
const bytesOf = (typed) => Buffer.from(typed.buffer, typed.byteOffset, typed.byteLength);
const f32Digest = (values) => {
  const typed = values instanceof Float32Array ? values : Float32Array.from(values);
  return { len: typed.length, sha256: sha(bytesOf(typed)) };
};
const bits = (flags) => Array.from(flags, (flag) => (flag ? "1" : "0")).join("");
const plain = (value) => JSON.parse(JSON.stringify(value));

function refused(call) {
  try {
    return call();
  } catch (error) {
    return { error: error.name, message: error.message };
  }
}

function planOf(spec) {
  return {
    layers: spec.layers.map((l) => ({
      deltanet: l.deltanet,
      dFf: l.d_ff,
      nHeads: l.n_heads,
      headDim: l.head_dim,
      attnOutNormEps: l.attn_out_norm_eps,
      neuronScalePlus: Float32Array.from(l.neuron_scale_plus),
      neuronScaleMinus: Float32Array.from(l.neuron_scale_minus),
      headScale: Float32Array.from(l.head_scale),
      headGrams: Float32Array.from(l.head_grams),
    })),
    rowCount: spec.row_count,
    spans: spec.spans.map(([firstRow, rows, firstPosition]) => ({
      firstRow,
      rows,
      firstPosition,
    })),
    traces: spec.traces.map(([kind, layer, index]) => ({ kind, layer, index })),
    populationRow: spec.population_row,
    populationLayers: spec.population_layers,
  };
}

function wireDigest(wire) {
  const body = JSON.parse(wire.json);
  for (const action of body.actions) {
    if ("source" in action) action.source = `sha256:${sha(action.source)}`;
  }
  return {
    json_sha256: sha(JSON.stringify(body)),
    buffers: wire.buffers.map(f32Digest),
    state_slot: wire.stateSlot,
    state_len: wire.stateLen,
    replay_actions: wire.replayActions,
    num_actions: wire.numActions,
    control_actions: plain(wire.controlActions),
    state: wire.state.map((s) => [s.slot, s.len]),
    reads: plain(wire.reads()),
  };
}

function decodeOut(res) {
  return {
    top: plain(res.top),
    traces: res.traces.map(f32Digest),
    population:
      res.population === null
        ? null
        : {
            raw_index: res.population.raw_index,
            layers: res.population.layers.map((pl) => ({
              layer: pl.layer,
              neurons: f32Digest(pl.neurons),
              heads: f32Digest(pl.heads),
            })),
          },
  };
}

function composeCase(spec) {
  const { model, manifolds } = WIRE_FIXTURE.inputs;
  const fit = new core.WhitenerFit();
  for (const [layer, rows] of Object.entries(model.activations)) {
    fit.addLayer(Number(layer), Float32Array.from(rows.flat()), Float32Array.from(model.means[layer]));
  }
  const whitener = fit.finish(model.ridge_scale);
  const mfds = Object.fromEntries(
    Object.entries(manifolds).map(([name, parts]) => [name, core.Manifold.fromParts(parts)]),
  );
  const composer = new core.Composer(model.n_layers, model.means, whitener);
  for (const term of spec.terms) {
    const control = term.control ?? null;
    switch (term.op) {
      case "push":
        composer.addPush(term.basis, term.coords, term.coeff, { control });
        break;
      case "ablate":
        composer.addAblate(term.directions, term.coeff, { control });
        break;
      case "vector":
        composer.addVector(term.name, term.directions, term.alpha, { control, layers: term.layers });
        break;
      case "ablation":
        composer.addAblation(term.name, term.directions, term.coeff, { control, layers: term.layers });
        break;
      case "manifold":
        composer.addManifold(term.name, mfds[term.manifold], term.position, term.along, {
          onto: term.onto,
          control,
          layers: term.layers,
          term: term.term,
        });
        break;
      case "unit":
        composer.addUnit(term.name, term.unit, term.coeff, { control });
        break;
      default:
        throw new Error(`unknown term op ${term.op}`);
    }
  }
  return composer.finish();
}

test("replay constants match pinned fixture", () => {
  const c = core.constants();
  assert.equal(c.ACTIVITY_STATE_SLOT, EXPECTED.constants.ACTIVITY_STATE_SLOT);
  assert.equal(c.REPLAY_MAX_HEAD_DIM, EXPECTED.constants.REPLAY_MAX_HEAD_DIM);
});

for (const spec of INPUTS.head_grams) {
  test(`packHeadGram(${spec.name}) matches pinned fixture`, () => {
    const k = core.packHeadGram(spec.n_heads, spec.head_dim, spec.d_model, {
      gamma: spec.gamma === null ? null : Float32Array.from(spec.gamma),
      centred: spec.centred,
    });
    const got = {
      source_sha256: sha(k.source),
      entry_point: k.entryPoint,
      params: f32Digest(k.params),
      uniforms: Array.from(k.uniforms),
      workgroups: Array.from(k.workgroups),
      state_len: k.stateLen,
    };
    assert.deepEqual(got, EXPECTED.head_grams[spec.name]);
  });
}

test("unsteered buildActivityWire and decode match pinned fixture", () => {
  const spec = INPUTS.unsteered;
  const wire = core.buildActivityWire(planOf(spec));
  const got = {
    wire: wireDigest(wire),
    mask: bits(wire.mask()),
    decoded: decodeOut(wire.decode(Float32Array.from(spec.decode_state), spec.decode_top)),
  };
  assert.deepEqual(got, EXPECTED.unsteered);
});

test("steered Program.toActivityWire and masks match pinned fixture", () => {
  const spec = INPUTS.steered;
  const program = composeCase(spec.case);
  const wire = program.toActivityWire(planOf(spec), {
    dModel: spec.sites.d_model,
    layers: spec.sites.layers.map(([headDim, attnProj, mlpProj]) => ({
      headDim,
      attnProj,
      mlpProj,
    })),
    residualProbes: spec.sites.residual_probes,
  });
  const got = {
    wire: wireDigest(wire),
    masks: spec.frames.map((f) => bits(wire.mask(Uint8Array.from(f, (v) => (v ? 1 : 0))))),
  };
  assert.deepEqual(got, EXPECTED.steered);
});

for (const spec of INPUTS.errors) {
  test(`refusal ${spec.name} matches pinned fixture`, () => {
    const got = refused(() => {
      if (spec.op === "head_gram") {
        core.packHeadGram(spec.n_heads, spec.head_dim, spec.d_model, {
          gamma: spec.gamma,
          centred: spec.centred,
        });
      } else if (spec.op === "activity") {
        core.buildActivityWire(planOf(spec));
      } else if (spec.op === "decode") {
        const wire = core.buildActivityWire(planOf(INPUTS.unsteered));
        wire.decode(Float32Array.from(spec.state), spec.top);
      } else {
        throw new Error(`unknown error op ${spec.op}`);
      }
    });
    assert.deepEqual(got, EXPECTED.errors[spec.name]);
  });
}
