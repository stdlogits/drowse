// The committed wasm build computes the fit fixture set to the bit as the
// native build does: both hash it to crates/drowse-core/tests/fit_hash.txt
// (the native side is crates/drowse-core/tests/fit_hash.rs).
// Run: node --test crates/drowse-core-wasm/tests/

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import * as core from "../dist/drowse_core_wasm.js";

core.initSync({ module: readFileSync(new URL("../dist/drowse_core_wasm_bg.wasm", import.meta.url)) });

test("the fit fixture set hashes as it does natively", () => {
  const pinned = readFileSync(
    new URL("../../drowse-core/tests/fit_hash.txt", import.meta.url),
    "utf8",
  ).trim();
  assert.equal(core.fitFixtureHash(), pinned);
});
