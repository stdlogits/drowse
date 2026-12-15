// The browser binding computes the capture identity tests/fixtures/capture_identity.json pins.
//
// The fixture's digests come from the Python binding
// (tests/support/capture_identity.py; tests/fit/test_capture_identity.py keeps
// them current and recomputes them from the documented bytes). This side
// computes every render, capture and prompt digest through the wasm surface,
// passing rows as the browser's prepared capture rows ({inputIds, position}),
// and asserts the same digests and refusals, so a fit either runtime records
// is current in the other.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import * as core from "../dist/drowse_core_wasm.js";

core.initSync({
  module: readFileSync(new URL("../dist/drowse_core_wasm_bg.wasm", import.meta.url)),
});

const FIXTURE = JSON.parse(
  readFileSync(new URL("../../../tests/fixtures/capture_identity.json", import.meta.url), "utf8"),
);
const RENDERS = Object.fromEntries(FIXTURE.renders.map((render) => [render.name, render]));

const prepared = (rows) => rows.map(([inputIds, position]) => ({ inputIds, position }));

function refused(call) {
  try {
    call();
  } catch (error) {
    return { error: error.name, message: error.message };
  }
  return null;
}

test("the capture version is Python's", () => {
  assert.equal(core.captureVersion(), FIXTURE.capture_version);
});

test("every render digests as Python's does", () => {
  for (const render of FIXTURE.renders) {
    assert.equal(
      core.captureRenderSha256(render.node_sizes, prepared(render.rows)),
      render.capture_render_sha256,
      render.name,
    );
    // Typed arrays carry the same values.
    assert.equal(
      core.captureRenderSha256(
        Uint32Array.from(render.node_sizes),
        render.rows.map(([ids, position]) => ({ inputIds: Uint32Array.from(ids), position })),
      ),
      render.capture_render_sha256,
      render.name,
    );
  }
});

test("every capture binds its render to the model fingerprint as Python's does", () => {
  for (const capture of FIXTURE.captures) {
    const render = RENDERS[capture.render].capture_render_sha256;
    assert.equal(core.captureSha256(render, capture.model_fingerprint), capture.capture_sha256);
  }
});

test("every prompt list digests as Python's json.dumps does", () => {
  for (const prompts of FIXTURE.prompts) {
    assert.equal(
      core.baselinePromptsSha256(prompts.prompts),
      prompts.baseline_prompts_sha256,
      prompts.name,
    );
  }
});

test("malformed inputs are refused as Python refuses them", () => {
  for (const { call, error, message, ...args } of FIXTURE.refusals) {
    const got = call === "render"
      ? refused(() => core.captureRenderSha256(args.node_sizes, prepared(args.rows)))
      : refused(() => core.captureSha256(args.render, args.model_fingerprint));
    assert.deepEqual(got, { error, message });
  }
});

test("a row is the browser's prepared row and nothing else", () => {
  const rows = [{ inputIds: [1, 2], position: 1 }];
  assert.match(core.captureRenderSha256([1], rows), /^[0-9a-f]{64}$/);
  for (const [bad, what] of [
    [[{ inputIds: [1, 2], position: 1, extra: true }], /unknown key "extra"/],
    [[{ inputIds: [1, 2] }], /missing field "position"/],
    [[{ inputIds: [1, -2], position: 1 }], /is not an index/],
    [[{ inputIds: [1, 2], position: 0.5 }], /position must be an index/],
  ]) {
    assert.throws(() => core.captureRenderSha256([1], bad), (error) =>
      error.name === "TypeError" && what.test(error.message));
  }
  assert.throws(() => core.baselinePromptsSha256([7]), TypeError);
});
