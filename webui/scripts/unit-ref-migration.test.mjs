import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const root = fileURLToPath(new URL("..", import.meta.url));
const server = await createServer({
  root,
  configFile: false,
  optimizeDeps: { noDiscovery: true, include: [] },
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true, watch: null },
});

try {
  const { renameUnitRefs, renameUnitRefsIn, holdsOldUnitRefs } = await server.ssrLoadModule("/src/lib/unitRefMigration.ts");

  // Every kind, as scripts/migrate_unit_refs.py rewrites it: leading zeros dropped, the old
  // letter's case free, a head a Q head.
  assert.equal(
    renameUnitRefs("0.3 neuron/L8n344 + !head/L20h17 + 0.2 attn/l03A0165 + !query/L7q440 + !expert/L24e17"),
    "0.3 L8/mlp344 + !L20/Q17 + 0.2 L3/ov165 + !L7/qk440 + !L24/MLP17",
  );
  assert.equal(renameUnitRefs("alert@when:neuron/L1n5>0.5"), "alert@when:L1/mlp5>0.5");
  // A letter that isn't its kind's was never written by drowse, and bare names could be anyone's.
  assert.equal(renameUnitRefs("neuron/L8h344 and L8n344 and fineuron/L1n2"), "neuron/L8h344 and L8n344 and fineuron/L1n2");
  assert.equal(renameUnitRefs("L8/mlp344"), "L8/mlp344");

  // A saved snapshot: rack rows, a recipe, probe rows in a Map keyed by name, a unit probe's kind
  // beside its reference; numbers, typed arrays and unrelated kinds are kept.
  const embedding = new Float32Array([1, 2]);
  const snapshot = {
    steerRack: [{ name: "neuron/L8n344", mode: "unit", ablate: false, alpha: 0.3 }, { name: "calm", mode: "subspace", kind: "neuron" }],
    readOnlyRecipe: "!head/L2h1",
    probeRows: new Map([["neuron/L1n5", { kind: "neuron", unit: "neuron/L1n5", values: embedding }], ["attn/L3a2", { kind: "attn", unit: "attn/L3a2" }]]),
    turns: [{ text: "what does neuron/L8n344 do?", steeringExpression: "0.3 neuron/L8n344" }],
  };
  assert.ok(holdsOldUnitRefs(snapshot));
  const renamed = renameUnitRefsIn(snapshot);
  assert.deepEqual(renamed.steerRack, [
    { name: "L8/mlp344", mode: "unit", ablate: false, alpha: 0.3 },
    { name: "calm", mode: "subspace", kind: "neuron" },
  ]);
  assert.equal(renamed.readOnlyRecipe, "!L2/Q1");
  assert.deepEqual([...renamed.probeRows.keys()], ["L1/mlp5", "L3/ov2"]);
  assert.deepEqual(renamed.probeRows.get("L1/mlp5"), { kind: "mlp", unit: "L1/mlp5", values: embedding });
  assert.equal(renamed.probeRows.get("L1/mlp5").values, embedding, "a typed array is kept, not copied");
  assert.equal(renamed.probeRows.get("L3/ov2").kind, "ov");
  assert.deepEqual(renamed.turns, [{ text: "what does L8/mlp344 do?", steeringExpression: "0.3 L8/mlp344" }]);
  assert.equal(snapshot.steerRack[0].name, "neuron/L8n344", "the input is not changed");
  assert.ok(!holdsOldUnitRefs(renamed));
  console.log("unit ref migration tests passed");
} finally {
  await server.close();
}
