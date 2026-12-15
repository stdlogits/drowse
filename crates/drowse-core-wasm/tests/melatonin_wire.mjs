// The browser binding builds what tests/fixtures/melatonin_wire.json pins.
//
// The fixture's outputs come from the Python binding
// (tests/support/wire_identity.py; tests/steering/test_melatonin_wire_identity.py
// keeps them current). This side rebuilds every case through the wasm surface
// from the same inputs and asserts the same wire JSON bytes, buffers, curved
// kernels, frames and active masks over the trigger grid, geometry-probe and
// unit-gate scores, geometry-probe host readings, compose-function answers and
// refusals, so the two bindings
// are pinned to each other byte for byte.

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

import * as core from "../dist/drowse_core_wasm.js";

core.initSync({
  module: readFileSync(new URL("../dist/drowse_core_wasm_bg.wasm", import.meta.url)),
});

const FIXTURE = JSON.parse(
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
const f64Digest = (values) => {
  const typed = values instanceof Float64Array ? values : Float64Array.from(values);
  return { len: typed.length, sha256: sha(bytesOf(typed)) };
};
const num = (value) => (value === "nan" ? NaN : value);
const numberOut = (value) =>
  value === undefined || value === null ? null : Number.isNaN(value) ? "nan" : value;
const bits = (flags) => Array.from(flags, (flag) => (flag ? "1" : "0")).join("");
const plain = (value) => JSON.parse(JSON.stringify(value));

function refused(call) {
  try {
    return call();
  } catch (error) {
    return { error: error.name, message: error.message };
  }
}

// ------------------------------------------------------------- the inputs ---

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

function wireOf(program, spec) {
  const { sites } = spec;
  return program.toMelatoninWire(
    {
      dModel: sites.d_model,
      layers: sites.layers.map(([headDim, attnProj, mlpProj]) => ({ headDim, attnProj, mlpProj })),
      residualProbes: sites.residual_probes,
    },
    spec.sparse_down,
  );
}

// ------------------------------------------------------------ the outputs ---

function wireOut(wire) {
  const body = JSON.parse(wire.json);
  for (const action of body.actions) {
    if ("source" in action) action.source = `sha256:${sha(action.source)}`;
  }
  return {
    json_sha256: sha(wire.json),
    state_slots: body.state_slots ?? {},
    actions: body.actions,
    buffers: wire.buffers.map(f32Digest),
    num_actions: wire.numActions,
    action_controls: Array.from(wire.actionControls),
    action_last: Array.from(wire.actionLast, (last) => last === 1),
    control_actions: wire.controlActions,
    reads: wire.reads(),
    state: wire.state,
  };
}

function caseOut(spec) {
  const program = compose(spec);
  const wire = wireOf(program, spec);
  const keys = program.gateKeys;
  const curved = EXPECTED.cases[spec.name].curved.map(({ layer, index }) => {
    const kernel = program.packCurved(layer, index);
    return {
      layer,
      index,
      source_sha256: sha(kernel.source),
      entry_point: kernel.entry_point,
      params: f32Digest(kernel.params),
      state_len: kernel.state_len,
      uniforms: Array.from(kernel.uniforms),
    };
  });
  const frames = [];
  for (const [prefill, endsPrompt, rows, thinking, genStep] of INPUTS.states) {
    for (const scores of spec.scores) {
      // The aligned form (null where a score is missing) and the keyed form agree.
      const aligned = keys.map((key) => (key in scores ? num(scores[key]) : null));
      const keyed = Object.fromEntries(Object.entries(scores).map(([k, v]) => [k, num(v)]));
      const frame = program.frame(prefill, thinking, genStep, aligned, endsPrompt, rows);
      assert.deepEqual(program.frame(prefill, thinking, genStep, keyed, endsPrompt, rows), frame);
      assert.deepEqual(
        program.frame(prefill, thinking, genStep, new Map(Object.entries(keyed)), endsPrompt, rows),
        frame,
      );
      frames.push(`${Array.from(frame).join("")}|${bits(wire.mask(frame))}`);
    }
  }
  return {
    program: {
      format: program.format,
      n_layers: program.nLayers,
      d_model: program.dModel,
      is_empty: program.isEmpty,
      controls: program.controls,
      gate_keys: keys,
      state_lens: Array.from(program.stateLens),
      layers: Array.from(program.layers()),
      reads: program.reads(),
      gate_sources: program.gateSources(),
      down_needed: program.melatoninDownNeeded(),
    },
    wire: wireOut(wire),
    curved,
    frames,
  };
}

function probeOut(probe) {
  const attached = new core.GeometryProbe(probe.manifold, MANIFOLDS[probe.manifold], WHITENER, probe.top_n);
  return probe.hidden.map((hidden) => probe.keys.map((key) => numberOut(attached.gateValue(hidden, key))));
}

// A read in the fixture's encoding (`"nan"` for NaN; every container plain).
const readingOut = (value) =>
  value === null || value === undefined
    ? null
    : typeof value === "number"
      ? numberOut(value)
      : Array.isArray(value)
        ? value.map(readingOut)
        : typeof value === "object"
          ? Object.fromEntries(Object.entries(value).map(([key, item]) => [key, readingOut(item)]))
          : value;

function probeReadOut(probe) {
  const attached = new core.GeometryProbe(probe.manifold, MANIFOLDS[probe.manifold], WHITENER, probe.top_n);
  const nLayers = INPUTS.model.n_layers;
  let feet = null;
  return probe.hidden.map((hidden) => {
    const whole = attached.read(hidden, { nLayers, subspace: true });
    const warm = feet === null ? null : attached.read(hidden, { nLayers }, feet);
    const bare = attached.read(hidden, { foot: false, distances: false, traces: false });
    feet = whole.feet;
    return { whole: readingOut(whole), warm: readingOut(warm), bare: readingOut(bare) };
  });
}

function unitGateOut(gate) {
  const unit = new core.UnitGate(gate.kind, gate.scale.map(num), gate.gram ?? null, gate.norm ?? null);
  return numberOut(unit.value(gate.act, gate.proj ?? null));
}

function functionsOut(functions) {
  const { model } = INPUTS;
  const withHandle = (spec) =>
    spec.manifold === undefined ? spec : { ...spec, manifold: spec.manifold === null ? null : MANIFOLDS[spec.manifold] };
  return {
    select_term_layers: functions.select_term_layers.map((s) =>
      core.selectTermLayers(s.term, s.fitted, s.layers, model.n_layers),
    ),
    term_layers: functions.term_layers.map((s) =>
      core.termLayers(s.name, withHandle(s.source), s.layers, model.n_layers, model.means, WHITENER),
    ),
    resolve_scope_role: functions.resolve_scope_role.map((entries) =>
      refused(() => core.resolveScopeRole(entries.map(withHandle))),
    ),
    affine_manifold_push: functions.affine_manifold_push.map((s) => {
      const { basis, coords } = core.affineManifoldPush(MANIFOLDS[s.manifold], s.position);
      return {
        basis: Object.fromEntries(Object.entries(basis).map(([k, rows]) => [k, rows.map(f64Digest)])),
        coords: Object.fromEntries(Object.entries(coords).map(([k, v]) => [k, Array.from(v)])),
      };
    }),
  };
}

// ------------------------------------------------------------------ tests ---

for (const spec of INPUTS.cases) {
  test(`the ${spec.name} program emits the pinned wire, kernels, frames and masks`, () => {
    const got = plain(caseOut(spec));
    const want = EXPECTED.cases[spec.name];
    assert.deepEqual(got.program, want.program);
    assert.deepEqual(got.wire, want.wire);
    assert.deepEqual(got.curved, want.curved);
    assert.deepEqual(got.frames, want.frames);
  });
}

test("geometry probes and unit gates score as the Python binding does", () => {
  assert.deepEqual(INPUTS.probes.map(probeOut), EXPECTED.probes);
  assert.deepEqual(INPUTS.unit_gates.map(unitGateOut), EXPECTED.unit_gates);
});

test("geometry probes read whole, warm-started and bare as the Python binding does", () => {
  assert.deepEqual(INPUTS.probes.map(probeReadOut), EXPECTED.probe_reads);
});

test("a geometry read refuses options it does not know", () => {
  const attached = new core.GeometryProbe("fan", MANIFOLDS.fan, WHITENER, 3);
  assert.throws(() => attached.read(INPUTS.probes[2].hidden[0], { nlayers: 4 }), { name: "TypeError", message: /unknown key "nlayers"/ });
  assert.throws(() => attached.read(INPUTS.probes[2].hidden[0], { foot: 1 }), /options.foot must be a boolean/);
});

test("the compose functions answer as the Python binding does", () => {
  assert.deepEqual(plain(functionsOut(INPUTS.functions)), EXPECTED.functions);
});

for (const spec of INPUTS.errors) {
  test(`the ${spec.name} refusal matches the Python binding's`, () => {
    const got = refused(() => {
      wireOf(compose(spec), spec);
      return null;
    });
    assert.deepEqual(got, EXPECTED.errors[spec.name]);
  });
}
