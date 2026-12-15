//! Composition and the lowered program for the browser, as `drowse._core`
//! gives them to Python (`crates/drowse-core-py/src/compose.rs`).
//!
//! A [`JsComposer`] takes a resolved steering stack head term by term and
//! `finish()`es into a [`JsProgram`]. The program drives melatonin: it is
//! emitted once as hook-program wire (`toMelatoninWire`), and each forward
//! evaluates its controls (`frame`) into the wire's active mask. Required
//! arguments are positional, optional ones a trailing options object
//! (`{control, layers, onto, term}`, Python's `trigger`, `layers`, `onto`
//! and `term`). Also here: the compose functions the term editor and scope
//! policy use (`selectTermLayers`, `termLayers`, `resolveScopeRole`,
//! `affineManifoldPush`) and `triggerFires`.

use std::collections::BTreeMap;
use std::sync::Arc;

use drowse_core::compose::synth::{AblateFragment, PushFragment};
use drowse_core::compose::{
    self as core_compose, Composer, ScopeEntry, TermSource, UnitPoint, UnitSpec,
};
use drowse_core::fit::manifold::Manifold;
use drowse_core::fit::whitener::Whitener;
use drowse_core::ir::{Control, LayerScope, Position};
use drowse_core::program::{Program, ResidualWrite, SitePoint, TriggerState};
use drowse_core::reads::Channel;
use drowse_core::{CoreError, ErrorKind};
use js_sys::{Array, Float32Array, Object};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use crate::fit::{JsManifold, JsWhitener};
use crate::melatonin::{JsMelatoninWire, down_of, sites_of};
use crate::values::{
    f64_array, field, indices, is_absent, known_keys, layer_map, layer_object, layer_vectors,
    optional_field, put, row_arrays, rows_or_vector, string_map, vector,
};
use crate::{JsResult, core, core_error, from_js, share, to_js, type_error};

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &'static str = r#"
/** `addPush` / `addAblate` / `addUnit` options: the control the term fires under (default `@both`). */
export interface ControlOptions { control?: Control | null }
/** `addVector` / `addAblation` options: the control and the term's `{…}` layer scope. */
export interface TermOptions extends ControlOptions { layers?: LayerScope }
/** `addManifold` options: also `onto` (default 0) and `term`, the stack key a layer-clause error names (default the name). */
export interface ManifoldTermOptions extends TermOptions { onto?: number; term?: string }
/** One unit mean-ablation: coordinates `[start, stop)` of a `width`-wide site at `layer`; on
 *  `"mlp.experts"`, `start` is a neuron, or with `expert` an expert whose `mean` is its mean output. */
export interface UnitSpec {
  layer: number; point: "mlp.act" | "attn.z" | "mlp.experts"; start: number; stop: number;
  width: number; mean: ArrayLike<number>; expert?: boolean;
}
/** A gate scalar of a probe's reading. */
export type Channel =
  | { kind: "axis"; index: number } | { kind: "fraction" } | { kind: "membership" }
  | { kind: "distance"; label: string } | { kind: "assignment"; label: string };
/** One probe a program reads back each forward, with the channels its gates consume. */
export interface ReadOp { probe: string; channels: Channel[] }
/** Where a gate key's scalar comes from: `reads()[read]`, one channel of it. */
export interface GateSource { key: string; read: number; channel: Channel }
/** Each gate's last score: aligned with `gateKeys` (NaN or null missing), or by key. */
export type GateScores = ArrayLike<number | null> | Map<string, number> | Record<string, number>;
/** A curved write packed for `curved.wgsl`, with the action's uniform scalars (`u0..`). */
export interface CurvedKernel {
  source: string; entry_point: string; params: Float32Array; state_len: number; uniforms: Uint32Array;
}
/** A scope entry for `resolveScopeRole`. */
export type ScopeEntry =
  | { kind: "additive"; key: string }
  | { kind: "manifold"; manifold: Manifold | null; position: Position; coeff: number }
  | { kind: "other" };
/** What a term is, for `termLayers`. */
export type TermSource =
  | { kind: "unit"; layer: number }
  | { kind: "ablation"; fitted: ArrayLike<number> }
  | { kind: "manifold"; manifold: Manifold; position: Position }
  | { kind: "push"; directions: LayerVectors };
/** Where a term acts: the layers it can act on, its mean-1 weight at each, and the ones its clause selects. */
export interface TermLayers { fitted: number[]; share: number[]; layers: number[] }
"#;

// ----------------------------------------------------------- conversions ---

fn control_of(value: Option<Control>) -> Control {
    value.unwrap_or(Control::BOTH)
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct ControlOptions {
    control: Option<Control>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct TermOptions {
    control: Option<Control>,
    layers: Option<LayerScope>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct ManifoldOptions {
    control: Option<Control>,
    layers: Option<LayerScope>,
    onto: Option<f64>,
    term: Option<String>,
}

/// An options object, refusing keys it does not know (a misspelt `layers`
/// would otherwise widen a term to every fitted layer).
fn options<T: Default + for<'de> Deserialize<'de>>(
    value: Option<JsValue>,
    known: &[&str],
) -> JsResult<T> {
    let Some(value) = value.filter(|v| !is_absent(v)) else {
        return Ok(T::default());
    };
    known_keys(&value, known, "options")?;
    from_js(value, "options")
}

const CONTROL_OPTIONS: &[&str] = &["control"];
const TERM_OPTIONS: &[&str] = &["control", "layers"];
const MANIFOLD_OPTIONS: &[&str] = &["control", "layers", "onto", "term"];

fn scope_of(value: JsValue) -> JsResult<LayerScope> {
    if is_absent(&value) {
        Ok(LayerScope::Fitted)
    } else {
        from_js(value, "layer scope")
    }
}

fn position_of(value: JsValue) -> JsResult<Position> {
    from_js(value, "position")
}

fn point_of(text: &str) -> JsResult<UnitPoint> {
    if text == "mlp.experts" {
        return Ok(UnitPoint::Experts);
    }
    SitePoint::parse(text)
        .map(UnitPoint::Dense)
        .ok_or_else(|| type_error(format!("unknown unit site point {text:?}")))
}

fn whole(value: &JsValue, key: &str) -> JsResult<usize> {
    let number = field(value, key)?
        .as_f64()
        .filter(|x| x.fract() == 0.0 && *x >= 0.0 && *x <= f64::from(u32::MAX))
        .ok_or_else(|| type_error(format!("{key} must be a non-negative integer")))?;
    Ok(number as usize)
}

fn unit_spec(value: &JsValue) -> JsResult<UnitSpec> {
    let point = field(value, "point")?
        .as_string()
        .ok_or_else(|| type_error("point must be a string"))?;
    let expert = match optional_field(value, "expert")? {
        None => false,
        Some(flag) => flag
            .as_bool()
            .ok_or_else(|| type_error("expert must be a boolean"))?,
    };
    Ok(UnitSpec {
        layer: whole(value, "layer")?,
        point: point_of(&point)?,
        expert,
        start: whole(value, "start")?,
        stop: whole(value, "stop")?,
        width: whole(value, "width")?,
        mean: vector(&field(value, "mean")?, "mean")?,
    })
}

/// The neutral whitener a `Whitener | null` argument names.
fn optional_whitener(value: Option<JsValue>) -> JsResult<Option<Arc<Whitener>>> {
    match value {
        Some(value) if !is_absent(&value) => Ok(Some(share::<JsWhitener>(&value, "Whitener")?.0)),
        _ => Ok(None),
    }
}

/// The manifold a `Manifold | null` field names.
fn optional_manifold(value: Option<JsValue>) -> JsResult<Option<Arc<Manifold>>> {
    match value {
        Some(value) if !is_absent(&value) => {
            Ok(Some(share::<JsManifold>(&value, "Manifold")?.manifold))
        }
        _ => Ok(None),
    }
}

/// Gate scores aligned with `keys` (NaN where a probe has no score): an
/// array aligned with them, or a `Map` / object by key.
fn gates_of(keys: &[String], scores: Option<JsValue>) -> JsResult<Vec<f64>> {
    let Some(scores) = scores.filter(|s| !is_absent(s)) else {
        return Ok(vec![f64::NAN; keys.len()]);
    };
    let number = |v: &JsValue| -> JsResult<f64> {
        if is_absent(v) {
            Ok(f64::NAN)
        } else {
            v.as_f64()
                .ok_or_else(|| type_error("gate scores must be numbers"))
        }
    };
    if Array::is_array(&scores) {
        return Array::from(&scores).iter().map(|v| number(&v)).collect();
    }
    if js_sys::ArrayBuffer::is_view(&scores) {
        return vector(&scores, "gate scores");
    }
    let by_key = string_map(&scores, "gate scores", number)?;
    Ok(keys
        .iter()
        .map(|k| by_key.get(k).copied().unwrap_or(f64::NAN))
        .collect())
}

// --------------------------------------------------------------- composer ---

/// Builds one `Program` from a resolved steering stack head, term by term.
#[wasm_bindgen(js_name = Composer)]
pub struct JsComposer {
    inner: Option<Composer>,
}

impl JsComposer {
    fn composer(&mut self) -> JsResult<&mut Composer> {
        self.inner
            .as_mut()
            .ok_or_else(|| type_error("this Composer has already finished"))
    }
}

#[wasm_bindgen(js_class = Composer)]
impl JsComposer {
    /// A composer for an `nLayers` model against the neutral `means`
    /// (`{layer: D values}`) and the neutral whitener (needed by affine
    /// terms; a composer with only curved or unit terms needs neither).
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(js_name = nLayers)] n_layers: u32,
        #[wasm_bindgen(unchecked_param_type = "LayerVectors")] means: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Whitener | null")] whitener: Option<
            JsValue,
        >,
    ) -> JsResult<JsComposer> {
        Ok(JsComposer {
            inner: Some(Composer::new(
                n_layers as usize,
                layer_vectors(&means, "means")?,
                optional_whitener(whitener)?,
            )),
        })
    }

    /// A raw push fragment: per layer an `R × D` basis (a vector is one
    /// row) and its `R` target coordinates, pushed by `coeff`.
    #[wasm_bindgen(js_name = addPush)]
    pub fn add_push(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "LayerRows")] basis: JsValue,
        #[wasm_bindgen(unchecked_param_type = "LayerVectors")] coords: JsValue,
        coeff: f64,
        #[wasm_bindgen(js_name = options, unchecked_optional_param_type = "ControlOptions | null")]
        options_: Option<JsValue>,
    ) -> JsResult<()> {
        let opts: ControlOptions = options(options_, CONTROL_OPTIONS)?;
        let fragment = PushFragment {
            basis: layer_map(&basis, "basis", |v| rows_or_vector(v, "basis"))?,
            coords: layer_vectors(&coords, "coords")?,
            coeff,
        };
        self.composer()?
            .add_push(fragment, &control_of(opts.control));
        Ok(())
    }

    /// A raw ablation fragment: per layer the directions to remove (a
    /// vector, or `R` rows), by `coeff`.
    #[wasm_bindgen(js_name = addAblate)]
    pub fn add_ablate(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "LayerRows")] directions: JsValue,
        coeff: f64,
        #[wasm_bindgen(js_name = options, unchecked_optional_param_type = "ControlOptions | null")]
        options_: Option<JsValue>,
    ) -> JsResult<()> {
        let opts: ControlOptions = options(options_, CONTROL_OPTIONS)?;
        let fragment = AblateFragment {
            directions: layer_map(&directions, "directions", |v| {
                rows_or_vector(v, "directions")
            })?,
            coeff,
        };
        self.composer()?
            .add_ablate(fragment, &control_of(opts.control));
        Ok(())
    }

    /// A vector or projected profile `{layer: D values}` pushed by `alpha`.
    #[wasm_bindgen(js_name = addVector)]
    pub fn add_vector(
        &mut self,
        name: &str,
        #[wasm_bindgen(unchecked_param_type = "LayerVectors")] directions: JsValue,
        alpha: f64,
        #[wasm_bindgen(js_name = options, unchecked_optional_param_type = "TermOptions | null")]
        options_: Option<JsValue>,
    ) -> JsResult<()> {
        let opts: TermOptions = options(options_, TERM_OPTIONS)?;
        let directions = layer_vectors(&directions, "directions")?;
        let scope = opts.layers.unwrap_or(LayerScope::Fitted);
        core(self.composer()?.add_vector(
            name,
            &directions,
            alpha,
            &control_of(opts.control),
            &scope,
        ))
    }

    /// A `!` ablation of a profile `{layer: D values}` by `coeff`.
    #[wasm_bindgen(js_name = addAblation)]
    pub fn add_ablation(
        &mut self,
        name: &str,
        #[wasm_bindgen(unchecked_param_type = "LayerVectors")] directions: JsValue,
        coeff: f64,
        #[wasm_bindgen(js_name = options, unchecked_optional_param_type = "TermOptions | null")]
        options_: Option<JsValue>,
    ) -> JsResult<()> {
        let opts: TermOptions = options(options_, TERM_OPTIONS)?;
        let directions = layer_vectors(&directions, "directions")?;
        let scope = opts.layers.unwrap_or(LayerScope::Fitted);
        core(self.composer()?.add_ablation(
            name,
            &directions,
            coeff,
            &control_of(opts.control),
            &scope,
        ))
    }

    /// A `%` term at `position` (a node label or coordinates). `name` is
    /// the manifold's registry key.
    #[wasm_bindgen(js_name = addManifold)]
    pub fn add_manifold(
        &mut self,
        name: &str,
        manifold: &JsManifold,
        #[wasm_bindgen(unchecked_param_type = "Position")] position: JsValue,
        along: f64,
        #[wasm_bindgen(js_name = options, unchecked_optional_param_type = "ManifoldTermOptions | null")]
        options_: Option<JsValue>,
    ) -> JsResult<()> {
        let opts: ManifoldOptions = options(options_, MANIFOLD_OPTIONS)?;
        let position = position_of(position)?;
        let scope = opts.layers.unwrap_or(LayerScope::Fitted);
        let term = opts.term.unwrap_or_else(|| name.to_owned());
        core(self.composer()?.add_manifold(
            &term,
            name,
            manifold.manifold.clone(),
            &position,
            along,
            opts.onto.unwrap_or(0.0),
            &control_of(opts.control),
            &scope,
        ))
    }

    /// A unit mean-ablation blended by `coeff`.
    #[wasm_bindgen(js_name = addUnit)]
    pub fn add_unit(
        &mut self,
        name: &str,
        #[wasm_bindgen(unchecked_param_type = "UnitSpec")] unit: JsValue,
        coeff: f64,
        #[wasm_bindgen(js_name = options, unchecked_optional_param_type = "ControlOptions | null")]
        options_: Option<JsValue>,
    ) -> JsResult<()> {
        let opts: ControlOptions = options(options_, CONTROL_OPTIONS)?;
        let spec = unit_spec(&unit)?;
        core(
            self.composer()?
                .add_unit(name, spec, coeff, &control_of(opts.control)),
        )
    }

    /// Synthesize, lower and assemble; the composer is spent.
    pub fn finish(&mut self) -> JsResult<JsProgram> {
        let composer = self
            .inner
            .take()
            .ok_or_else(|| type_error("this Composer has already finished"))?;
        Ok(JsProgram {
            inner: core(composer.finish())?,
        })
    }
}

// ---------------------------------------------------------------- program ---

/// A lowered steering program.
#[wasm_bindgen(js_name = Program)]
pub struct JsProgram {
    inner: Program,
}

#[derive(Serialize)]
struct GateSourceOut<'a> {
    key: &'a str,
    read: u32,
    channel: &'a Channel,
}

#[wasm_bindgen(js_class = Program)]
impl JsProgram {
    /// No writes at all.
    #[wasm_bindgen(getter, js_name = isEmpty)]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[wasm_bindgen(getter)]
    pub fn format(&self) -> u32 {
        self.inner.format
    }

    #[wasm_bindgen(getter, js_name = nLayers)]
    pub fn n_layers(&self) -> u32 {
        self.inner.shape.n_layers
    }

    #[wasm_bindgen(getter, js_name = dModel)]
    pub fn d_model(&self) -> u32 {
        self.inner.shape.d_model
    }

    /// The controls, `controls[0]` always-on.
    #[wasm_bindgen(getter, unchecked_return_type = "Control[]")]
    pub fn controls(&self) -> JsResult<JsValue> {
        to_js(&self.inner.controls)
    }

    /// The probe keys the gated controls read, in first-use order.
    #[wasm_bindgen(getter, js_name = gateKeys)]
    pub fn gate_keys(&self) -> Vec<String> {
        self.inner.gate_keys.clone()
    }

    /// One foot length per curved write's state.
    #[wasm_bindgen(getter, js_name = stateLens)]
    pub fn state_lens(&self) -> Vec<u32> {
        self.inner.state.iter().map(|s| s.len).collect()
    }

    /// The steered layers, ascending.
    pub fn layers(&self) -> Vec<u32> {
        self.inner.layers.keys().copied().collect()
    }

    /// What the program reads back, one read per gated probe in first-use
    /// order.
    #[wasm_bindgen(unchecked_return_type = "ReadOp[]")]
    pub fn reads(&self) -> JsResult<JsValue> {
        to_js(&self.inner.reads)
    }

    /// Each gate key's source, in `gateKeys` order.
    #[wasm_bindgen(js_name = gateSources, unchecked_return_type = "GateSource[]")]
    pub fn gate_sources(&self) -> JsResult<JsValue> {
        let out: Vec<GateSourceOut<'_>> = self
            .inner
            .gate_keys
            .iter()
            .zip(&self.inner.gate_sources)
            .map(|(key, source)| GateSourceOut {
                key,
                read: source.read,
                channel: &source.channel,
            })
            .collect();
        to_js(&out)
    }

    /// Where each control fires in one forward, as fire codes (`0` off, `1`
    /// every row, `2` the last row alone), from the prefill flag, the
    /// thinking phase, `genStep` (the index of the generated token the
    /// forward produces: 0 for the prefill, whose last row samples the first
    /// token, 1 for the first decode step), the last forward's gate scores (a
    /// missing one leaves its gate shut), `endsPrompt` (a prefill whose last
    /// row is the prompt's last position, generated position 0) and `rows`
    /// (the forward's row count; 0 when unknown).
    pub fn frame(
        &self,
        prefill: bool,
        thinking: bool,
        #[wasm_bindgen(js_name = genStep)] gen_step: u32,
        #[wasm_bindgen(unchecked_optional_param_type = "GateScores | null")] scores: Option<
            JsValue,
        >,
        #[wasm_bindgen(js_name = endsPrompt, unchecked_optional_param_type = "boolean")]
        ends_prompt: Option<bool>,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] rows: Option<u32>,
    ) -> JsResult<Vec<u8>> {
        let gates = gates_of(&self.inner.gate_keys, scores)?;
        Ok(self
            .inner
            .frame(&TriggerState {
                prefill,
                ends_prompt: ends_prompt.unwrap_or(false),
                rows: rows.unwrap_or(0),
                thinking,
                gen_step,
                gates: &gates,
            })
            .into_iter()
            .map(|fire| fire.code())
            .collect())
    }

    /// The sparse neurons whose down columns `toMelatoninWire` needs, by
    /// layer: `{layer: [neuron, ...]}`.
    #[wasm_bindgen(js_name = melatoninDownNeeded, unchecked_return_type = "Record<number, number[]>")]
    pub fn melatonin_down_needed(&self) -> JsResult<JsValue> {
        // Layer keys as strings: a JSON-compatible object.
        let needed: BTreeMap<String, Vec<u32>> = self
            .inner
            .sparse_down_needed()
            .into_iter()
            .map(|(layer, neurons)| (layer.to_string(), neurons))
            .collect();
        to_js(&needed)
    }

    /// The program as versioned, byte-stable JSON
    /// (`constants().PROGRAM_JSON_VERSION`): the same text from every
    /// binding on every platform.
    #[wasm_bindgen(js_name = toJson)]
    pub fn to_json(&self) -> JsResult<String> {
        core(self.inner.to_json())
    }

    /// The program `toJson` wrote, checked so it executes as safely as a
    /// composed one (a `RequestError` otherwise).
    #[wasm_bindgen(js_name = fromJson)]
    pub fn from_json(text: &str) -> JsResult<JsProgram> {
        Ok(JsProgram {
            inner: core(Program::from_json(text))?,
        })
    }

    /// The program as melatonin hook-program wire v1 on the model `sites`
    /// describes; `sparseDown` holds the columns `melatoninDownNeeded`
    /// lists (`{layer: {neuron: D values}}`).
    #[wasm_bindgen(js_name = toMelatoninWire)]
    pub fn to_melatonin_wire(
        &self,
        #[wasm_bindgen(unchecked_param_type = "MelatoninSites")] sites: JsValue,
        #[wasm_bindgen(js_name = sparseDown, unchecked_optional_param_type = "SparseDown | null")]
        sparse_down: Option<JsValue>,
    ) -> JsResult<JsMelatoninWire> {
        let sites = sites_of(&sites)?;
        let down = down_of(sparse_down)?;
        Ok(JsMelatoninWire {
            inner: core(self.inner.to_melatonin_wire(&sites, &down))?,
        })
    }

    /// Emit a combined melatonin hook-program wire v1 running unit-activity
    /// replay reducers ahead of this steering program's writes.
    #[wasm_bindgen(js_name = toActivityWire)]
    pub fn to_activity_wire(
        &self,
        #[wasm_bindgen(unchecked_param_type = "ActivityPlan")] plan: JsValue,
        #[wasm_bindgen(unchecked_param_type = "MelatoninSites")] sites: JsValue,
        #[wasm_bindgen(js_name = sparseDown, unchecked_optional_param_type = "SparseDown | null")]
        sparse_down: Option<JsValue>,
    ) -> JsResult<crate::replay::JsActivityWire> {
        let plan = crate::replay::plan_of(&plan)?;
        let sites = sites_of(&sites)?;
        let down = down_of(sparse_down)?;
        crate::replay::JsActivityWire::from_program(&self.inner, &plan, &sites, &down)
    }

    /// Pack the `index`-th residual write at `layer` (default 0; it must be
    /// curved) for melatonin's WGSL kernel.
    #[wasm_bindgen(js_name = packCurved, unchecked_return_type = "CurvedKernel")]
    pub fn pack_curved(&self, layer: u32, index: Option<u32>) -> JsResult<JsValue> {
        let index = index.unwrap_or(0) as usize;
        let write = self
            .inner
            .layers
            .get(&layer)
            .and_then(|ops| ops.residual.get(index))
            .ok_or_else(|| {
                core_error(CoreError::new(
                    ErrorKind::Value,
                    format!("no residual write {index} at layer {layer}"),
                ))
            })?;
        let ResidualWrite::Curved(curved) = write else {
            return Err(core_error(CoreError::new(
                ErrorKind::Value,
                format!("residual write {index} at layer {layer} is not curved"),
            )));
        };
        let packed = core(drowse_core::curved_wgsl::pack_curved(curved))?;
        let out = Object::new();
        put(&out, "source", &JsValue::from_str(packed.source));
        put(&out, "entry_point", &JsValue::from_str(packed.entry_point));
        put(
            &out,
            "params",
            &Float32Array::from(packed.params.as_slice()).into(),
        );
        put(
            &out,
            "state_len",
            &JsValue::from_f64(packed.state_len as f64),
        );
        put(
            &out,
            "uniforms",
            &js_sys::Uint32Array::from(packed.uniforms.as_slice()).into(),
        );
        Ok(out.into())
    }
}

// -------------------------------------------------------------- functions ---

/// Whether `control` fires at one position (`scores` by probe key): a
/// prompt position (`prefill`) or generated position `genStep` (0 is the
/// prompt's last position, which samples the first generated token).
#[wasm_bindgen(js_name = triggerFires)]
pub fn trigger_fires(
    #[wasm_bindgen(unchecked_param_type = "Control")] control: JsValue,
    prefill: bool,
    thinking: bool,
    #[wasm_bindgen(js_name = genStep)] gen_step: u32,
    #[wasm_bindgen(
        unchecked_optional_param_type = "Map<string, number> | Record<string, number> | null"
    )]
    scores: Option<JsValue>,
) -> JsResult<bool> {
    let control: Control = from_js(control, "control")?;
    let score = match &control.gate {
        Some(gate) => gates_of(std::slice::from_ref(&gate.probe), scores)?[0],
        None => f64::NAN,
    };
    Ok(control.fires(prefill, thinking, gen_step, score))
}

/// The layers a term's `{…}` clause selects, or `null` for all it is
/// fitted at.
#[wasm_bindgen(js_name = selectTermLayers, unchecked_return_type = "number[] | null")]
pub fn select_term_layers(
    term: &str,
    #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] fitted: JsValue,
    #[wasm_bindgen(unchecked_param_type = "LayerScope")] layers: JsValue,
    #[wasm_bindgen(js_name = nLayers)] n_layers: u32,
) -> JsResult<JsValue> {
    let fitted = indices(&fitted, "fitted")?;
    let scope = scope_of(layers)?;
    to_js(&core(core_compose::select_term_layers(
        term,
        fitted,
        &scope,
        n_layers as usize,
    ))?)
}

/// An affine `%` term's push: `{basis: {layer: rows}, coords: {layer:
/// coordinates}}`, which `addPush` takes back.
#[wasm_bindgen(
    js_name = affineManifoldPush,
    unchecked_return_type = "{ basis: Record<number, Float64Array[]>; coords: Record<number, Float64Array> }"
)]
pub fn affine_manifold_push(
    manifold: &JsManifold,
    #[wasm_bindgen(unchecked_param_type = "Position")] position: JsValue,
) -> JsResult<JsValue> {
    let position = position_of(position)?;
    let (basis, coords) = core(core_compose::affine_manifold_push(
        &manifold.manifold,
        &position,
    ))?;
    let out = Object::new();
    put(&out, "basis", &layer_object(&basis, row_arrays));
    put(&out, "coords", &layer_object(&coords, |c| f64_array(c)));
    Ok(out.into())
}

enum OwnedEntry {
    Additive(String),
    Manifold(Option<Arc<Manifold>>, Position, f64),
    Other,
}

/// The assistant role a scope's entries imply, and the notes to warn with.
#[wasm_bindgen(
    js_name = resolveScopeRole,
    unchecked_return_type = "{ role: string | null; notes: string[] }"
)]
pub fn resolve_scope_role(
    #[wasm_bindgen(unchecked_param_type = "ScopeEntry[]")] entries: JsValue,
) -> JsResult<JsValue> {
    if !Array::is_array(&entries) {
        return Err(type_error("scope entries must be an array"));
    }
    let mut owned = Vec::new();
    for entry in Array::from(&entries).iter() {
        let kind = field(&entry, "kind")?.as_string().unwrap_or_default();
        owned.push(match kind.as_str() {
            "additive" => OwnedEntry::Additive(
                field(&entry, "key")?
                    .as_string()
                    .ok_or_else(|| type_error("key must be a string"))?,
            ),
            "manifold" => OwnedEntry::Manifold(
                optional_manifold(optional_field(&entry, "manifold")?)?,
                position_of(field(&entry, "position")?)?,
                field(&entry, "coeff")?
                    .as_f64()
                    .ok_or_else(|| type_error("coeff must be a number"))?,
            ),
            _ => OwnedEntry::Other,
        });
    }
    let scope: Vec<ScopeEntry<'_>> = owned
        .iter()
        .map(|entry| match entry {
            OwnedEntry::Additive(key) => ScopeEntry::Additive(key),
            OwnedEntry::Manifold(manifold, position, coeff) => ScopeEntry::Manifold {
                manifold: manifold.as_deref(),
                position,
                coeff: *coeff,
            },
            OwnedEntry::Other => ScopeEntry::Other,
        })
        .collect();
    let (role, notes) = core(core_compose::resolve_scope_role(&scope))?;
    let out = Object::new();
    put(&out, "role", &role.map_or(JsValue::NULL, |r| r.into()));
    put(
        &out,
        "notes",
        &notes.into_iter().map(JsValue::from).collect::<Array>(),
    );
    Ok(out.into())
}

#[derive(Serialize)]
struct TermLayersOut {
    fitted: Vec<usize>,
    share: Vec<f64>,
    layers: Vec<usize>,
}

/// Where a term acts, weighed alone (the term editor's depth strip).
#[wasm_bindgen(js_name = termLayers, unchecked_return_type = "TermLayers")]
pub fn term_layers(
    name: &str,
    #[wasm_bindgen(unchecked_param_type = "TermSource")] source: JsValue,
    #[wasm_bindgen(unchecked_param_type = "LayerScope")] layers: JsValue,
    #[wasm_bindgen(js_name = nLayers)] n_layers: u32,
    #[wasm_bindgen(unchecked_param_type = "LayerVectors")] means: JsValue,
    #[wasm_bindgen(unchecked_optional_param_type = "Whitener | null")] whitener: Option<JsValue>,
) -> JsResult<JsValue> {
    let scope = scope_of(layers)?;
    let means = layer_vectors(&means, "means")?;
    let whitener = optional_whitener(whitener)?;
    let n_layers = n_layers as usize;
    let kind = field(&source, "kind")?.as_string().unwrap_or_default();
    let run = |source: TermSource<'_>| {
        core(core_compose::term_layers(
            name,
            source,
            &scope,
            n_layers,
            &means,
            whitener.as_deref(),
        ))
    };
    let out = match kind.as_str() {
        "unit" => run(TermSource::Unit {
            layer: whole(&source, "layer")?,
        })?,
        "ablation" => {
            let fitted = indices(&field(&source, "fitted")?, "fitted")?;
            run(TermSource::Ablation { fitted: &fitted })?
        }
        "manifold" => {
            let manifold = optional_manifold(Some(field(&source, "manifold")?))?
                .ok_or_else(|| type_error("a manifold source needs its manifold"))?;
            let position = position_of(field(&source, "position")?)?;
            run(TermSource::Manifold {
                manifold: &manifold,
                position: &position,
            })?
        }
        "push" => {
            let directions = layer_vectors(&field(&source, "directions")?, "directions")?;
            run(TermSource::Push {
                directions: &directions,
            })?
        }
        other => return Err(type_error(format!("unknown term source {other:?}"))),
    };
    to_js(&TermLayersOut {
        fitted: out.fitted,
        share: out.share,
        layers: out.layers,
    })
}
