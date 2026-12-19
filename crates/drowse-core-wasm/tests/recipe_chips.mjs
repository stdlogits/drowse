// The committed wasm build answers tests/fixtures/recipe_chips.json as Python
// does (tests/web/test_recipe_chips.py): each case's expression is what
// formatExpr writes for it, and termParts is what POST .../steering/validate
// answers, signed zeros included. Run: node --test crates/drowse-core-wasm/tests/

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import * as core from "../dist/drowse_core_wasm.js";

core.initSync({ module: readFileSync(new URL("../dist/drowse_core_wasm_bg.wasm", import.meta.url)) });

const fixture = JSON.parse(
  readFileSync(new URL("../../../tests/fixtures/recipe_chips.json", import.meta.url), "utf8"),
);
const resolution = {
  manifolds: fixture.catalog.map((m) => ({
    namespace: m.namespace,
    name: m.name,
    fitMode: m.fit_mode,
    labels: m.node_labels,
  })),
};

for (const c of fixture.cases) {
  test(`chips write the canonical expression: ${c.name}`, () => {
    assert.equal(core.formatExpr(core.parseExpr(c.expression, resolution)), c.expression);
  });
}

for (const c of [...fixture.cases, ...fixture.readOnly]) {
  test(`parts are what validation answers: ${c.expression.slice(0, 48)}`, () => {
    const steering = core.parseExpr(c.expression, resolution);
    const parts = core.termParts(steering);
    assert.deepStrictEqual(parts, c.parts);
    const joined = parts.map((p) => p.text).join(" + ").replaceAll("+ -", "- ");
    assert.equal(joined, core.formatExpr(steering));
  });
}

test("a steering crosses back with its signed zeros", () => {
  const steering = core.parseExpr("- 0,-0.3 default/months_loop%6 + 0.5,-0 m%-0,1", null);
  const [first, second] = steering.terms.map((e) => e.term);
  assert.ok(Object.is(first.along, -0) && first.onto === 0.3);
  assert.ok(Object.is(second.onto, -0) && Object.is(second.position[0], -0));
  // An onto of -0 is the collapse turned off, so the text drops it; the IR read
  // back from JS keeps it.
  const text = core.formatExpr(steering);
  assert.equal(text, "-0,-0.3 default/months_loop%6 + 0.5 m%-0,1");
  assert.equal(core.formatExpr(core.parseExpr(text, null)), text);
  assert.deepStrictEqual(
    core.termParts(steering).map((p) => [p.coeff, p.onto]),
    [[-0, 0.3], [0.5, -0]],
  );
});

test("errors carry Python's class, text and column", () => {
  assert.throws(() => core.parseExpr("0.5 a +", null), (e) => {
    assert.equal(e.name, "SteeringExprError");
    assert.equal(e.kind, "steering_expr");
    assert.equal(e.col, 7);
    assert.equal(e.message, "expected IDENT, got EOF ('') (col 7)");
    return true;
  });
  assert.throws(() => core.parseLayerSelector("4-8,6", false), {
    name: "LayerSelectorError",
    message: "layer 6 is named twice in '4-8,6'",
    col: 4,
  });
  assert.throws(() => core.parseUnitRef("L8/q1"), { name: "UnitRefError" });
  assert.throws(() => core.parseUnitRef("neuron/L8n1"), { name: "UnitRefError" });
  assert.throws(() => core.parseExpr("!L8/Mlp1", null), { name: "SteeringExprError", col: 4 });
  assert.throws(() => core.mergeTerms("a"), { name: "MergeError" });
  assert.throws(
    () => core.resolveBareAtom("wonder", { manifolds: [...resolution.manifolds, { namespace: "x", name: "e", labels: ["wonder"] }] }),
    { name: "AmbiguousSelectorError" },
  );
});

test("bare atoms climb the ladder over the passed manifolds", () => {
  assert.deepStrictEqual(core.resolveBareAtom("wonder", resolution), {
    kind: "label", namespace: "default", manifold_name: "emotions", label: "wonder",
  });
  assert.deepStrictEqual(core.resolveBareAtom("calm.anxious", resolution), {
    kind: "name", namespace: "default", manifold_name: "calm.anxious", pole_label: "calm",
  });
  assert.deepStrictEqual(core.resolveBareAtom("Brand-New", resolution), {
    kind: "pole", canonical: "brand_new", variant: "raw",
  });
  assert.equal(core.formatExpr(core.parseExpr("0.4 wonder", resolution)), "0.4 default/emotions%wonder");
  assert.equal(
    core.formatExpr(core.parseExpr("0.4 wonder", { ...resolution, profileNames: ["wonder"] })),
    "0.4 wonder",
  );
});

test("the rest of the surface", () => {
  assert.deepStrictEqual(core.referencedSelectors("a~ns/b:sae + m%x"), [[null, "a", "raw"], ["ns", "b", "sae"]]);
  assert.deepStrictEqual(core.splitLayerClause("x{5,4}"), ["x", [4, 5]]);
  assert.equal(core.formatLayerClause("workspace"), "{workspace}");
  assert.deepStrictEqual(core.parseLayerSelector("4-6,11"), [4, 5, 6, 11]);
  assert.equal(core.formatLayerIndices([20, 4, 5, 6]), "4-6,20");
  assert.deepStrictEqual(core.resolveModelLayers("workspace", 11), [4, 5, 6, 7, 8, 9]);
  assert.deepStrictEqual(core.resolveLayerSelector("sample", [0, 1, 2], 3), [0, 1, 2]);
  assert.deepStrictEqual(core.parseUnitRef("L03/ov0165"), {
    kind: "ov", layer: 3, index: 165, deltanet: false, name: "L3/ov165",
  });
  assert.deepStrictEqual(core.parseUnitRef("L21/V19"), {
    kind: "head", layer: 21, index: 19, deltanet: true, name: "L21/V19",
  });
  assert.equal(core.canonicalConceptName("Happy Face", "Sad"), "happy_face.sad");
  assert.deepStrictEqual(core.mergeTerms("0.5 default/a - 0.3 alice/b:sae"), [
    { namespace: "default", name: "a", variant: "raw", coeff: 0.5 },
    { namespace: "alice", name: "b", variant: "sae", coeff: -0.3 },
  ]);
  assert.equal(core.constants().DEFAULT_COEFF, 0.5);
});
