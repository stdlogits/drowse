// The runtime surface's own contract: handles, argument forms and refusals.
// What it computes is pinned to the Python binding by melatonin_wire.mjs.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import * as core from "../dist/drowse_core_wasm.js";

core.initSync({
  module: readFileSync(new URL("../dist/drowse_core_wasm_bg.wasm", import.meta.url)),
});

const D = 4;
const LAYERS = 2;
const MEANS = { 0: [0, 0, 0, 0], 1: [0.5, 0, 0, 0] };

function whitener() {
  const fit = new core.WhitenerFit();
  for (const [layer, mean] of Object.entries(MEANS)) {
    const rows = [];
    for (let r = 0; r < 12; r += 1) {
      for (let c = 0; c < D; c += 1) rows.push(mean[c] + Math.sin(r * 1.3 + c * 0.7 + Number(layer)) * (1 + c));
    }
    fit.addLayer(Number(layer), Float32Array.from(rows), Float32Array.from(mean));
  }
  return fit.finish();
}

const SITES = { dModel: D, layers: [{ headDim: 1 }, { headDim: 1 }] };
const GATED = {
  prompt: false, generated: true, thinking: true, response: true,
  first_n: null, after_n: null, gate: { probe: "neuron/L0n1", op: ">", threshold: 0.5 },
};

test("a whitener passed to a composer stays usable, and is optional", () => {
  const w = whitener();
  const composer = new core.Composer(LAYERS, new Map(Object.entries(MEANS).map(([k, v]) => [Number(k), v])), w);
  composer.addVector("a", { 1: Float64Array.from([1, 0, 0, 0]) }, 0.5);
  assert.equal(composer.finish().isEmpty, false);
  assert.deepEqual(Array.from(w.layers()), [0, 1]);
  assert.equal(w.dim(1), D);
  const bare = new core.Composer(LAYERS, {});
  bare.addUnit("neuron/L0n1", { layer: 0, point: "mlp.act", start: 1, stop: 2, width: 8, mean: [0.25] }, 1);
  assert.deepEqual(Array.from(bare.finish().layers()), [0]);
});

test("a composer finishes once", () => {
  const composer = new core.Composer(LAYERS, MEANS, whitener());
  composer.finish();
  assert.throws(() => composer.finish(), { name: "TypeError", message: /already finished/ });
  assert.throws(() => composer.addVector("a", { 0: [1, 0, 0, 0] }, 1), /already finished/);
});

test("matrices cross as rows; a bare vector is one row", () => {
  const twice = (directions) => {
    const composer = new core.Composer(LAYERS, MEANS, whitener());
    composer.addAblate(directions, 1);
    return composer.finish().toMelatoninWire(SITES).json;
  };
  assert.equal(twice({ 0: [1, 0, 0, 0] }), twice({ 0: [[1, 0, 0, 0]] }));
  const composer = new core.Composer(LAYERS, MEANS, whitener());
  assert.throws(() => composer.addAblate({ 0: [[1, 0, 0, 0], [1, 0]] }, 1), { name: "TypeError", message: /rows differ/ });
  assert.throws(() => composer.addVector("a", { x: [1, 0, 0, 0] }, 1), { name: "TypeError", message: /layer indices/ });
  assert.throws(() => composer.addVector("a", { 0: [1, 0, 0, 0] }, 1, { bogus: 1 }), { name: "TypeError" });
});

test("frames take aligned or keyed scores; a missing score leaves its gate shut", () => {
  const composer = new core.Composer(LAYERS, MEANS, whitener());
  composer.addVector("a", { 1: [1, 0, 0, 0] }, 0.5, { control: GATED });
  composer.addUnit("neuron/L0n1", { layer: 0, point: "mlp.act", start: 1, stop: 2, width: 8, mean: [0] }, 1);
  const program = composer.finish();
  assert.deepEqual(program.gateKeys, ["neuron/L0n1"]);
  assert.deepEqual(program.gateSources(), [{ key: "neuron/L0n1", read: 0, channel: { kind: "axis", index: 0 } }]);
  assert.deepEqual(program.reads(), [{ probe: "neuron/L0n1", channels: [{ kind: "axis", index: 0 }] }]);
  const open = Uint8Array.from([1, 1]);
  const shut = Uint8Array.from([1, 0]);
  assert.deepEqual(program.frame(false, false, 1, [0.9]), open);
  assert.deepEqual(program.frame(false, false, 1, Float64Array.from([0.9])), open);
  assert.deepEqual(program.frame(false, false, 1, { "neuron/L0n1": 0.9 }), open);
  assert.deepEqual(program.frame(false, false, 1, [null]), shut);
  assert.deepEqual(program.frame(false, false, 1, [NaN]), shut);
  assert.deepEqual(program.frame(false, false, 1, {}), shut);
  assert.deepEqual(program.frame(false, false, 1), shut);
  assert.deepEqual(program.frame(true, false, 0, [0.9]), shut, "a gate never fires in the prefill");
  assert.deepEqual(program.frame(true, false, 0, [0.9], true, 4), shut, "nor at the prompt's end");
  assert.equal(core.triggerFires(GATED, false, false, 1, { "neuron/L0n1": 0.9 }), true);
  assert.equal(core.triggerFires(GATED, false, false, 1, new Map([["neuron/L0n1", 0.1]])), false);
  assert.equal(core.triggerFires(GATED, false, false, 1), false);

  const wire = program.toMelatoninWire(SITES);
  assert.equal(wire.numActions, wire.actionControls.length);
  assert.deepEqual(wire.reads(), [
    { kind: "unit", unit: { kind: "neuron", layer: 0, index: 1 }, tag: "drowse.read.0", proj_tag: null },
  ]);
  assert.deepEqual(wire.state, []);
  assert.ok(wire.buffers.every((b) => b instanceof Float32Array));
  assert.equal(wire.mask(open).length, wire.numActions);
  assert.throws(() => wire.mask(Uint8Array.from([1])), { name: "ValueError" });
  assert.throws(() => program.packCurved(1), { name: "ValueError", message: /not curved/ });
  assert.throws(() => program.packCurved(0, 5), { name: "ValueError", message: /no residual write/ });
});

test("unit gates read a tap's readback", () => {
  const neuron = new core.UnitGate("neuron", [2, 4]);
  assert.equal(neuron.kind, "neuron");
  assert.deepEqual(Array.from(neuron.scale), [2, 4]);
  assert.equal(neuron.value([1]), 0.5);
  assert.equal(neuron.value(Float32Array.from([-2])), -0.5);
  const head = new core.UnitGate("head", [1], [[4, 0], [0, 1]], [4, 0]);
  assert.equal(head.value([1, 0], [2, 2, 2, 2]), 1);
  assert.throws(() => new core.UnitGate("query", [1, 1]), { name: "ValueError", message: /query/ });
  assert.throws(() => new core.UnitGate("neuron", [1]), { name: "ValueError", message: /2 scale/ });
  assert.throws(() => new core.UnitGate("nope", [1]), { name: "TypeError" });
});

test("gate keys parse, and families refuse channels they never produce", () => {
  assert.deepEqual(core.parseGateRef("curve@n1"), { probe: "curve", channel: { kind: "distance", label: "n1" } });
  assert.deepEqual(core.parseGateRef("x[2]"), { probe: "x", channel: { kind: "axis", index: 2 } });
  core.validateGateChannel("x:fraction", "geometry");
  assert.throws(() => core.validateGateChannel("x:fraction", "lens"), {
    name: "UnsupportedProbeChannelError",
    message: "probe gate 'x:fraction' references the subspace fraction channel, which a lens probe does not produce",
  });
  assert.throws(() => core.validateGateChannel("x", "nope"), { name: "TypeError" });
});

test("reading scales and lens weights answer as the Python binding does", () => {
  const tables = [Float32Array.from([0, 1, 2, 3]), Float32Array.from([0, 0, 0, 0])];
  const scales = core.unitReadingScales(tables, true);
  assert.deepEqual(Array.from(scales[0]), Array.from(Float32Array.from([0.5, 1.118034, 2.0615528, 3.0413814])));
  assert.deepEqual(Array.from(scales[1]), [0.5, 0.5, 0.5, 0.5]);
  assert.equal(core.typicalScale(tables[0]), 2);
  assert.deepEqual(Array.from(core.softScale(tables[0], 2)), Array.from(scales[0]));
  assert.deepEqual(core.lensKindWeights(5), [[1, 0], [0.49999999999999994, 0.5], [0, 1], [0, 1], [0, 1]]);
  assert.deepEqual(Array.from(core.lensSWeights([0, 1, 4], 5)), [0.6666666666666666, 0.3333333333333333, 0]);
  assert.equal(core.layerDepth(2, 5), 0.5);
  assert.throws(() => core.lensKindWeights(5, 0.5, 0.2), {
    name: "ValueError", message: "a lens band needs 0 <= lo <= hi <= 1, got (0.5, 0.2)",
  });
  const raised = core.raiseReads("a", whitener(), { 1: [1, 0, 0, 0] });
  assert.deepEqual(Object.keys(raised), ["1"]);
  assert.ok(raised[1] instanceof Float64Array && raised[1].length === D);
});

test("the constants carry composition's and the read side's", () => {
  const c = core.constants();
  for (const key of [
    "PROGRAM_FORMAT", "HOOK_WIRE_FORMAT", "SUBSPACE_GAIN", "MANIFOLD_ALONG_GAIN", "MANIFOLD_ONTO_GAIN",
    "CURVED_ORTHO_TOL", "NORM_CAP", "DEFAULT_NEAREST_TOP_N", "SCALE_FLOOR_SHARE", "UNIT_SCALE_FLOOR",
    "DEFAULT_BAND_LO", "DEFAULT_BAND_HI",
  ]) {
    assert.equal(typeof c[key], "number", key);
  }
  assert.equal(c.HOOK_WIRE_FORMAT, 1);
  assert.equal(c.UNIT_SCALE_FLOOR, 1e-6);
  assert.equal(typeof c.NEUTRAL_LABEL, "string");
});

test("a misspelt option or site key is refused, not defaulted", () => {
  const composer = new core.Composer(LAYERS, MEANS, whitener());
  assert.throws(() => composer.addVector("a", { 0: [1, 0, 0, 0] }, 1, { layer: [0] }), {
    name: "TypeError", message: /unknown key "layer"/,
  });
  composer.addVector("a", { 0: [1, 0, 0, 0] }, 1);
  const program = composer.finish();
  assert.throws(() => program.toMelatoninWire({ ...SITES, residualProbe: {} }), { name: "TypeError" });
  assert.throws(() => program.toMelatoninWire({ dModel: D, layers: [{ head_dim: 1 }, { headDim: 1 }] }), {
    name: "TypeError",
  });
});
