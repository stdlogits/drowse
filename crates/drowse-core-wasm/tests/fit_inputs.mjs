// The two inputs a browser fit gives the core: a whitener built from a hosted
// pack's low-rank factors (WhitenerFactors), and a σ-field from per-node
// covariances the host streams itself (Manifold.covarianceAccumulator and
// fitSigmaField), which must equal the rows path bit for bit.
// Run: node --test crates/drowse-core-wasm/tests/

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import * as core from "../dist/drowse_core_wasm.js";

core.initSync({ module: readFileSync(new URL("../dist/drowse_core_wasm_bg.wasm", import.meta.url)) });

const D = 16;
const K = 12;
const PER_NODE = 4;
const NEUTRAL = 48;
const layers = [3, 4];

// mulberry32: a seeded uniform source, so the test data is fixed.
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const random = rng(11);
const noise = (scale) => Array.from({ length: D }, () => scale * (random() + random() + random() - 1.5));
const mean = noise(1);

// Anisotropic neutral rows per layer, and their f32 sample mean (a session's `X.mean(0)`).
const neutral = new Map(layers.map((layer) => {
  const rows = [];
  for (let i = 0; i < NEUTRAL; i += 1) rows.push(...noise(0.5).map((x, j) => mean[j] + x * (1 + 4 * Math.exp(-j / 4))));
  return [layer, Float32Array.from(rows)];
}));
const sampleMean = (rows) => Float32Array.from({ length: D }, (_, j) => {
  let sum = 0;
  for (let i = 0; i < NEUTRAL; i += 1) sum += rows[i * D + j];
  return sum / NEUTRAL;
});

function rowWhitener() {
  const fit = new core.WhitenerFit();
  for (const layer of layers) fit.addLayer(layer, neutral.get(layer), sampleMean(neutral.get(layer)));
  return fit.finish();
}

const circle = new Map(layers.map((layer) => {
  const centroids = [];
  const rows = [];
  for (let k = 0; k < K; k += 1) {
    const theta = (2 * Math.PI * k) / K;
    const c = mean.map((m, j) => m + (j === 0 ? 3 * Math.cos(theta) : j === 1 ? 3 * Math.sin(theta) : 0));
    const jitter = noise(0.03);
    centroids.push(...c.map((x, j) => x + jitter[j]));
    for (let r = 0; r < PER_NODE; r += 1) rows.push(...noise(0.2).map((x, j) => x + c[j]));
  }
  return [layer, { centroids: Float32Array.from(centroids), rows: Float32Array.from(rows) }];
}));

function circleInputs(withRows) {
  const inputs = new core.FitInputs();
  if (withRows) inputs.setNodeSizes(Uint32Array.from({ length: K }, () => PER_NODE));
  for (const layer of layers) {
    inputs.setStack(layer, circle.get(layer).centroids, K);
    inputs.setLayerMean(layer, Float32Array.from(mean));
    if (withRows) inputs.setRows(layer, circle.get(layer).rows);
  }
  return inputs;
}

const request = { name: "ring", mode: "auto", node_labels: Array.from({ length: K }, (_, k) => `n${k}`), max_dim: 3 };

test("a whitener from a pack's low-rank factors is the one its rows give", () => {
  const fromRows = rowWhitener();
  const factors = new core.WhitenerFactors();
  for (const layer of layers) {
    // The hosted core pack's whitener: the kernel's eigenbasis of the same rows.
    const fit = core.fitMahalanobisWhitener(Float64Array.from(neutral.get(layer)), NEUTRAL, D, 1);
    factors.addLayer(layer, Float32Array.from(fit.mean()), fit.basis(), fit.eigenvalues(), fit.ridge);
    fit.free();
  }
  const fromFactors = factors.finish();
  assert.deepEqual([...fromFactors.layers()], layers);
  for (const layer of layers) {
    assert.ok(Math.abs(fromFactors.ridge(layer) - fromRows.ridge(layer)) <= 1e-6 * fromRows.ridge(layer));
    const probes = Float64Array.from([...noise(1), ...noise(1), ...noise(1)]);
    const a = fromRows.applyInv(layer, probes);
    const b = fromFactors.applyInv(layer, probes);
    const scale = Math.max(...a.map(Math.abs));
    for (let i = 0; i < a.length; i += 1) assert.ok(Math.abs(a[i] - b[i]) <= 1e-5 * scale, `layer ${layer} Σ⁻¹[${i}]`);
  }
});

test("a rank-0 layer is the ridge, and malformed factors throw WhitenerError", () => {
  const factors = new core.WhitenerFactors();
  factors.addLayer(0, Float32Array.from([0.5, 0.5]), new Float64Array(), new Float64Array(), 2);
  assert.deepEqual([...factors.finish().applyInv(0, Float64Array.from([2, -4]))], [1, -2]);
  const bad = new core.WhitenerFactors();
  bad.addLayer(0, Float32Array.from([0, 0]), Float64Array.from([1, 0, 0]), Float64Array.from([1]), 1);
  assert.throws(() => bad.finish(), (error) => error.name === "WhitenerError");
});

test("covariances streamed in chunks give the σ-field the rows path gives, bit for bit", () => {
  const whitener = rowWhitener();
  const withRows = core.fitGeometry(request, circleInputs(true), whitener);
  assert.deepEqual([...withRows.sigmaLayers()], []);
  const staged = core.fitGeometry(request, circleInputs(false), whitener);
  assert.deepEqual(staged.provenance.sigma_field, {});
  assert.deepEqual([...staged.sigmaLayers()], [...withRows.layers()]);
  const covariances = new Map();
  for (const layer of staged.sigmaLayers()) {
    const accumulator = staged.covarianceAccumulator(layer, Uint32Array.from({ length: K }, () => PER_NODE));
    const rows = circle.get(layer).rows;
    // Uneven chunks, as the activation spool reads them.
    let start = 0;
    for (const size of [5, 1, 17, K * PER_NODE]) {
      const end = Math.min(start + size, K * PER_NODE);
      if (end > start) accumulator.append(rows.subarray(start * D, end * D), start, end - start);
      start = end;
    }
    covariances.set(layer, accumulator.finalize());
    accumulator.free();
  }
  staged.fitSigmaField(covariances);
  assert.deepEqual([...staged.sigmaLayers()], []);
  assert.deepEqual(staged.provenance, withRows.provenance);
  for (const layer of withRows.layers()) {
    const a = withRows.layer(layer);
    const b = staged.layer(layer);
    for (const key of Object.keys(a)) assert.deepEqual(b[key], a[key], `layer ${layer} ${key}`);
    assert.deepEqual(staged.origin(layer), withRows.origin(layer));
  }
  assert.throws(() => staged.fitSigmaField(covariances), /no pending σ-field/);
});

test("a σ-field missing a layer's covariances throws and stays pending", () => {
  const staged = core.fitGeometry(request, circleInputs(false), rowWhitener());
  const [first] = staged.sigmaLayers();
  assert.throws(() => staged.fitSigmaField(new Map([[first, new Float64Array(0)]])));
  assert.deepEqual([...staged.sigmaLayers()], layers);
});

test("an authored fit takes the subspace rank cap", () => {
  const authored = (cap) => core.fitGeometry({
    name: "ring",
    mode: "authored",
    node_labels: request.node_labels,
    domain: { type: "box", axes: [{ name: "theta", periodic: true, period: 2 * Math.PI, lo: 0, hi: 1 }] },
    node_coords: Array.from({ length: K }, (_, k) => [(2 * Math.PI * k) / K]),
    ...(cap === null ? {} : { max_subspace_dim: cap }),
  }, circleInputs(false), rowWhitener());
  const capped = authored(3);
  assert.equal(capped.provenance.effective_fit_mode, "authored");
  for (const layer of capped.layers()) assert.equal(capped.layer(layer).rank, 3);
  const uncapped = authored(null);
  for (const layer of uncapped.layers()) assert.ok(uncapped.layer(layer).rank > 3);
});
