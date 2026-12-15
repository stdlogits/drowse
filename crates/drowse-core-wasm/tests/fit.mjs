// The fit surface of the committed wasm build: a whitener from neutral
// activations, fitGeometry on a noisy circle (the auto contest, the RBF
// surface, the σ-field, the neutral origin) and a flat pole pair, the
// manifold handle's arrays, typed errors, and the two kernel exports drowse.ai calls.
// Run: node --test crates/drowse-core-wasm/tests/

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import * as core from "../dist/drowse_core_wasm.js";

core.initSync({ module: readFileSync(new URL("../dist/drowse_core_wasm_bg.wasm", import.meta.url)) });

const D = 16;
const K = 12;
const PER_NODE = 4;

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

const random = rng(7);
const noise = (scale) => Array.from({ length: D }, () => scale * (random() + random() + random() - 1.5));

function whitenerFor(layers, mean) {
  const fit = new core.WhitenerFit();
  for (const layer of layers) {
    const rows = [];
    for (let i = 0; i < 48; i += 1) rows.push(...noise(0.5).map((x, j) => x + mean[j]));
    fit.addLayer(layer, Float32Array.from(rows), Float32Array.from(mean));
  }
  return fit.finish();
}

function circleInputs(layers, mean) {
  const inputs = new core.FitInputs();
  inputs.setNodeSizes(Uint32Array.from({ length: K }, () => PER_NODE));
  for (const layer of layers) {
    const centroids = [];
    const rows = [];
    for (let k = 0; k < K; k += 1) {
      const theta = (2 * Math.PI * k) / K;
      const c = mean.map((m, j) => m + (j === 0 ? 3 * Math.cos(theta) : j === 1 ? 3 * Math.sin(theta) : 0));
      const jitter = noise(0.03);
      centroids.push(...c.map((x, j) => x + jitter[j]));
      for (let r = 0; r < PER_NODE; r += 1) rows.push(...noise(0.2).map((x, j) => x + c[j]));
    }
    inputs.setStack(layer, Float32Array.from(centroids), K);
    inputs.setLayerMean(layer, Float32Array.from(mean));
    inputs.setRows(layer, Float32Array.from(rows));
  }
  return inputs;
}

const mean = noise(1);
const layers = [3, 4];
const whitener = whitenerFor(layers, mean);
const labels = Array.from({ length: K }, (_, k) => `n${k}`);

test("the whitener covers its layers and inverts its own action", () => {
  assert.deepEqual([...whitener.layers()], layers);
  assert.equal(whitener.dim(3), D);
  assert.ok(whitener.ridge(3) > 0);
  const v = Float64Array.from(noise(1));
  const back = whitener.apply(3, whitener.applyInv(3, v));
  for (let j = 0; j < D; j += 1) assert.ok(Math.abs(back[j] - v[j]) < 1e-9);
  assert.ok(Math.abs(whitener.mahalanobisCosine(3, v, v) - 1) < 1e-12);
});

test("an auto fit of a circle is periodic, curved and anchored", () => {
  const progress = [];
  const manifold = core.fitGeometry(
    { name: "ring", mode: "auto", node_labels: labels, max_dim: 3 },
    circleInputs(layers, mean),
    whitener,
    (line) => progress.push(line),
  );
  const p = manifold.provenance;
  assert.equal(p.effective_fit_mode, "spectral");
  assert.equal(p.topology_winner, "torus-T1");
  assert.ok(p.topology_candidates.some((c) => c.name === "flat-pca"));
  assert.deepEqual(Object.keys(p.rbf_smoothing), ["3", "4"]);
  assert.deepEqual(Object.keys(p.sigma_field), ["3", "4"]);
  assert.ok(progress.length > 0);
  assert.deepEqual([...manifold.layers()], layers);
  assert.deepEqual(manifold.nodeLabels, labels);
  assert.equal(manifold.coordDim, 1);
  assert.equal(manifold.nodeCoords().length, K);
  const layer = manifold.layer(3);
  assert.ok(layer.basis instanceof Float32Array);
  assert.equal(layer.basis.length, layer.rank * D);
  assert.equal(layer.read.length, layer.rank * D);
  assert.equal(layer.node_count, K);
  assert.equal(layer.rbf_weights.length, K * layer.rank);
  assert.ok(layer.sigma_rbf_weights instanceof Float32Array);
  assert.equal(manifold.origin(3).length, 1);
  assert.equal(manifold.domain.type, "box");
  assert.equal(manifold.domain.axes[0].periodic, true);
});

test("a pole pair fits flat, one axis per kept layer", () => {
  const inputs = new core.FitInputs();
  for (const layer of layers) {
    const plus = mean.map((m, j) => m + (j === 2 ? 2 : 0) + 0.05 * random());
    const minus = mean.map((m, j) => m - (j === 2 ? 2 : 0) + 0.05 * random());
    inputs.setStack(layer, Float32Array.from([...plus, ...minus]), 2);
    inputs.setLayerMean(layer, Float32Array.from(mean));
  }
  const manifold = core.fitGeometry(
    { name: "pole", mode: "pca", node_labels: ["plus", "minus"], max_dim: 1, var_threshold: 0.7 },
    inputs,
    whitener,
  );
  assert.equal(manifold.provenance.effective_fit_mode, "pca");
  for (const layer of manifold.layers()) {
    const arrays = manifold.layer(layer);
    assert.equal(arrays.rank, 1);
    assert.equal(arrays.rbf_weights, null);
    assert.ok(manifold.share(layer) > 0);
  }
});

test("fit failures throw the typed errors", () => {
  const inputs = new core.FitInputs();
  for (const layer of layers) {
    inputs.setStack(layer, Float32Array.from([...noise(1), ...noise(1), ...noise(1)]), 3);
    inputs.setLayerMean(layer, Float32Array.from(mean));
  }
  assert.throws(
    () => core.fitGeometry({ name: "few", mode: "spectral", node_labels: ["a", "b", "c"] }, inputs, whitener),
    (error) => error.name === "ManifoldSpecError" && error.kind === "manifold_spec" && /4 centroids/.test(error.message),
  );
  const fit = new core.WhitenerFit();
  fit.addLayer(0, Float32Array.from(noise(1)), Float32Array.from(mean));
  assert.throws(() => fit.finish(-1), (error) => error.name === "WhitenerError");
});

test("the kernel exports drowse.ai calls run and throw typed errors", () => {
  const values = Float64Array.from([1, 2, 3, 4, 5, 6]);
  const means = core.groupRowMeans(values, 3, 2, Uint32Array.from([0, 1, 3]));
  assert.deepEqual([...means], [1, 2, 4, 5]);
  assert.throws(
    () => core.groupRowMeans(values, 3, 2, Uint32Array.from([0, 4])),
    (error) => error instanceof Error && typeof error.kind === "string",
  );
});
