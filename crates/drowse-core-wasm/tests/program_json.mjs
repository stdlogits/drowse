// The browser binding writes and reads programs as tests/fixtures/program_json.json pins.
//
// The fixture's texts come from the Python binding (tests/support/program_json.py;
// tests/steering/test_program_json.py keeps them current), composed from
// tests/fixtures/melatonin_wire.json's inputs. This side composes the same
// programs through the wasm surface and asserts the same JSON bytes, reads
// each text back to a program that writes it again and emits the wire
// melatonin_wire.json pins, and refuses the broken texts as Python does, so a
// program recorded through one binding replays through the other.

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

import * as core from "../dist/drowse_core_wasm.js";

core.initSync({
  module: readFileSync(new URL("../dist/drowse_core_wasm_bg.wasm", import.meta.url)),
});

const fixture = (name) =>
  JSON.parse(readFileSync(new URL(`../../../tests/fixtures/${name}`, import.meta.url), "utf8"));
const FIXTURE = fixture("program_json.json");
const WIRE = fixture("melatonin_wire.json");
const INPUTS = WIRE.inputs;

const sha = (bytes) => createHash("sha256").update(bytes).digest("hex");

function whitenerOf(model) {
  const fit = new core.WhitenerFit();
  for (const [layer, rows] of Object.entries(model.activations)) {
    fit.addLayer(Number(layer), Float32Array.from(rows.flat()), Float32Array.from(model.means[layer]));
  }
  return fit.finish(model.ridge_scale);
}

const WHITENER = whitenerOf(INPUTS.model);
const MANIFOLDS = Object.fromEntries(
  Object.entries(INPUTS.manifolds).map(([name, parts]) => [name, core.Manifold.fromParts(parts)]),
);

// As tests/melatonin_wire.mjs composes a case.
function compose(spec) {
  const { model } = INPUTS;
  const composer = new core.Composer(model.n_layers, model.means, WHITENER);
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
        composer.addManifold(term.name, MANIFOLDS[term.manifold], term.position, term.along, {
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

function wireSha(program, spec) {
  const { sites } = spec;
  const wire = program.toMelatoninWire(
    {
      dModel: sites.d_model,
      layers: sites.layers.map(([headDim, attnProj, mlpProj]) => ({ headDim, attnProj, mlpProj })),
      residualProbes: sites.residual_probes,
    },
    spec.sparse_down,
  );
  return sha(wire.json);
}

test("the fixture is this version", () => {
  assert.equal(FIXTURE.program_json, core.constants().PROGRAM_JSON_VERSION);
  assert.deepEqual(Object.keys(FIXTURE.programs).sort(), INPUTS.cases.map((c) => c.name).sort());
});

for (const spec of INPUTS.cases) {
  test(`the ${spec.name} program writes the pinned text and reads it back`, () => {
    const text = FIXTURE.programs[spec.name];
    assert.equal(compose(spec).toJson(), text);
    const program = core.Program.fromJson(text);
    assert.equal(program.toJson(), text);
    assert.equal(wireSha(program, spec), WIRE.outputs.cases[spec.name].wire.json_sha256);
  });
}

for (const broken of FIXTURE.refusals) {
  test(`the ${broken.name} text is refused as the Python binding refuses it`, () => {
    let got = null;
    try {
      core.Program.fromJson(broken.text);
    } catch (error) {
      got = { error: error.name, message: error.message, kind: error.kind };
    }
    assert.deepEqual(got, { error: broken.error, message: broken.message, kind: "request" });
  });
}
