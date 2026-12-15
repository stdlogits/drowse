// The browser binding renders what tests/fixtures/prompt_render.json pins.
//
// The fixture's outputs come from the Python binding
// (tests/support/prompt_render.py; tests/model/test_prompt_render.py keeps
// them current). This side renders every scene through the wasm surface,
// with each built-in grammar as builtinGrammar returns it and the fixture's
// own grammars as plain objects, and asserts the same segments, thinking
// flags, addSpecialTokens and refusals, plus the role rules and seat stop
// strings, so the two bindings render the same prompt.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import * as core from "../dist/drowse_core_wasm.js";

core.initSync({
  module: readFileSync(new URL("../dist/drowse_core_wasm_bg.wasm", import.meta.url)),
});

const FIXTURE = JSON.parse(
  readFileSync(new URL("../../../tests/fixtures/prompt_render.json", import.meta.url), "utf8"),
);
const SCENES = Object.fromEntries(FIXTURE.scenes.map((scene) => [scene.name, scene]));
const BUILTINS = core.builtinGrammarNames();

function refused(call) {
  try {
    return call();
  } catch (error) {
    return { error: error.name, message: error.message };
  }
}

// The fixture spells a scene with Python's names; JS takes camelCase.
const sceneIn = (scene) => ({
  turns: scene.turns,
  system: scene.system,
  genSeat: scene.gen_seat,
  genLabel: scene.gen_label,
  genThinking: scene.gen_thinking,
});

const grammarOf = (name) =>
  BUILTINS.includes(name) ? core.builtinGrammar(name) : FIXTURE.grammars[name];

const out = (result) =>
  result.error
    ? result
    : {
        segments: result.segments.map((s) => [s.text, s.special, s.thinking]),
        add_special_tokens: result.addSpecialTokens,
      };

test("the built-in grammars are the ones Python has", () => {
  const fixtureBuiltins = Object.keys(FIXTURE.grammars).filter((name) => BUILTINS.includes(name));
  assert.deepEqual(BUILTINS, fixtureBuiltins.sort());
  for (const name of BUILTINS) {
    assert.deepEqual(core.builtinGrammar(name), FIXTURE.grammars[name]);
  }
  assert.equal(core.builtinGrammar("mistral"), null);
});

test("every scene renders the pinned segments", () => {
  for (const c of FIXTURE.cases) {
    const scene = sceneIn(SCENES[c.scene]);
    const got = refused(() =>
      c.grammar === null ? core.renderMarkers(scene) : core.renderPrompt(grammarOf(c.grammar), scene),
    );
    const { grammar, scene: _, ...expected } = c;
    assert.deepEqual(out(got), expected, `${grammar} ${c.scene}`);
  }
});

test("segments carry the thinking boundary", () => {
  const scene = { turns: [{ seat: "user", text: "Hi." }], genSeat: "assistant" };
  const off = core.renderPrompt(core.builtinGrammar("qwen3"), scene);
  const at = off.segments.findIndex((s) => s.text === "<think>");
  assert.deepEqual(
    off.segments.slice(at).map((s) => [s.text, s.special, s.thinking]),
    [["<think>", true, true], ["\n\n", false, true], ["</think>", true, false], ["\n\n", false, false]],
  );
  const on = core.renderPrompt(core.builtinGrammar("qwen3_5"), { ...scene, genThinking: true });
  assert.deepEqual(on.segments.at(-1), { text: "\n", special: false, thinking: true });
});

test("role rules and seat stops match", () => {
  for (const { case_from, role, label } of FIXTURE.role_labels) {
    assert.equal(core.renderRoleLabel(case_from, role), label);
  }
  for (const { role, ...expected } of FIXTURE.roles) {
    const got = refused(() => (core.validateRole(role), { valid: true }));
    assert.deepEqual(got, expected, JSON.stringify(role));
  }
  for (const { grammar, stop, gen_seat, ...expected } of FIXTURE.stops) {
    const got = refused(() => ({
      stop_strings: core.seatStopStrings(grammarOf(grammar), stop, gen_seat),
    }));
    assert.deepEqual(got, expected, `${grammar} ${gen_seat}`);
  }
});

test("malformed input throws a TypeError", () => {
  const qwen3 = core.builtinGrammar("qwen3");
  assert.throws(() => core.renderPrompt({ ...qwen3, surprise: 1 }, { turns: [] }), TypeError);
  assert.throws(() => core.renderPrompt(qwen3, { turns: [], gen_seat: "user" }), TypeError);
  assert.throws(
    () => core.renderPrompt({ ...qwen3, system_fold_sep: "\n\n" }, { turns: [] }),
    { name: "ValueError" },
  );
});
