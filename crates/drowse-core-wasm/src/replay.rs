//! Replay reducers for the browser: `packHeadGram`, `buildActivityWire`,
//! `Program.toActivityWire`, `HeadGramKernel` and `ActivityWire`, mirroring
//! `drowse._core` (`crates/drowse-core-py/src/replay.rs`) in camelCase.

use drowse_core::melatonin::{MelatoninSites, SparseDownRows};
use drowse_core::program::Program;
use drowse_core::replay::{
    ActivityKind, ActivityLayer, ActivityPlan, ActivitySpan, ActivityTrace, ActivityWire,
    HeadGramKernel, build_activity_wire as core_build_activity_wire,
    build_activity_wire_with_steering, pack_head_gram as core_pack_head_gram,
};
use js_sys::{Array, ArrayBuffer, Float32Array, Object, Uint32Array};
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

use crate::values::{field, is_absent, known_keys, optional_field, put, vector};
use crate::{JsResult, core, to_js, type_error};

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &'static str = r#"
/** Options for `packHeadGram`. */
export interface HeadGramOptions {
  /** Post-attention sandwich norm gain `[dModel]`, or null without a sandwich norm. */
  gamma?: ArrayLike<number> | null;
  /** True on LayerNorm models (GPT-2, Pythia) to centre output columns over `dModel`. */
  centred?: boolean;
}
/** One contiguous span mapping node rows `[firstRow, firstRow + rows)` to absolute forward
 *  positions `[firstPosition, firstPosition + rows)`. Positions `< 1` are sink/unproduced. */
export interface ActivitySpan { firstRow: number; rows: number; firstPosition: number }
/** One requested per-token trace `(kind, layer, index)`. */
export interface ActivityTrace { kind: "mlp" | "head"; layer: number; index: number }
/** Per-layer scales, head write Grams and dimensions for unit-activity replay. */
export interface ActivityLayer {
  /** A Gated DeltaNet layer: its heads are V heads (`L21/V19`). */
  deltanet: boolean;
  dFf: number;
  nHeads: number;
  headDim: number;
  attnOutNormEps?: number | null;
  neuronScalePlus: ArrayLike<number>;
  neuronScaleMinus: ArrayLike<number>;
  headScale: ArrayLike<number>;
  headGrams: ArrayLike<number>;
}
/** Complete unit-activity replay plan. */
export interface ActivityPlan {
  layers: ActivityLayer[];
  rowCount: number;
  spans: ActivitySpan[];
  traces?: ActivityTrace[];
  populationRow?: number | null;
  populationLayers?: number[] | null;
}
/** One decoded unit peak (native `ActivityPeak`, plus `rank = |peak|`). */
export interface ActivityPeak {
  unit: string;
  kind: "mlp" | "head";
  layer: number;
  index: number;
  peak: number;
  raw_index: number;
  rank: number;
}
/** One layer's decoded population at `populationRow`. */
export interface ActivityPopulationLayer {
  layer: number;
  neurons: Float32Array;
  heads: Float32Array;
}
/** Decoded population across requested layers. */
export interface ActivityPopulation {
  raw_index: number;
  layers: ActivityPopulationLayer[];
}
/** Decoded output of `ActivityWire.decode(state, top)`. */
export interface ActivityResult {
  top: ActivityPeak[];
  traces: Float32Array[];
  population: ActivityPopulation | null;
}
"#;

fn f32_vec(value: &JsValue, what: &str) -> JsResult<Vec<f32>> {
    if let Some(array) = value.dyn_ref::<Float32Array>() {
        return Ok(array.to_vec());
    }
    if ArrayBuffer::is_view(value) && !value.is_instance_of::<js_sys::DataView>() {
        return Ok(Float32Array::new(value).to_vec());
    }
    Ok(vector(value, what)?.into_iter().map(|v| v as f32).collect())
}

fn u32_of(value: &JsValue, what: &str) -> JsResult<u32> {
    let n = value
        .as_f64()
        .ok_or_else(|| type_error(format!("{what}: expected an integer")))?;
    if !n.is_finite() || n.fract() != 0.0 || n < 0.0 || n > f64::from(u32::MAX) {
        return Err(type_error(format!("{what}: expected a u32, got {n}")));
    }
    Ok(n as u32)
}

fn i32_of(value: &JsValue, what: &str) -> JsResult<i32> {
    let n = value
        .as_f64()
        .ok_or_else(|| type_error(format!("{what}: expected an integer")))?;
    if !n.is_finite() || n.fract() != 0.0 || n < f64::from(i32::MIN) || n > f64::from(i32::MAX) {
        return Err(type_error(format!("{what}: expected an i32, got {n}")));
    }
    Ok(n as i32)
}

fn f32_of(value: &JsValue, what: &str) -> JsResult<f32> {
    let n = value
        .as_f64()
        .ok_or_else(|| type_error(format!("{what}: expected a number")))?;
    Ok(n as f32)
}

fn parse_kind(value: &JsValue) -> JsResult<ActivityKind> {
    let s = value
        .as_string()
        .ok_or_else(|| type_error("trace kind must be 'mlp' or 'head'"))?;
    match s.as_str() {
        "mlp" => Ok(ActivityKind::Mlp),
        "head" => Ok(ActivityKind::Head),
        other => Err(type_error(format!(
            "activity unit kind must be 'mlp' or 'head', got {other:?}"
        ))),
    }
}

pub(crate) fn plan_of(value: &JsValue) -> JsResult<ActivityPlan> {
    known_keys(
        value,
        &[
            "layers",
            "rowCount",
            "spans",
            "traces",
            "populationRow",
            "populationLayers",
        ],
        "activity plan",
    )?;
    let layers_val = field(value, "layers")?;
    if !Array::is_array(&layers_val) {
        return Err(type_error("activity plan layers must be an array"));
    }
    let mut layers = Vec::new();
    for item in Array::from(&layers_val).iter() {
        known_keys(
            &item,
            &[
                "deltanet",
                "dFf",
                "nHeads",
                "headDim",
                "attnOutNormEps",
                "neuronScalePlus",
                "neuronScaleMinus",
                "headScale",
                "headGrams",
            ],
            "activity layer",
        )?;
        let deltanet = field(&item, "deltanet")?
            .as_bool()
            .ok_or_else(|| type_error("activity layer deltanet must be a boolean"))?;
        let d_ff = u32_of(&field(&item, "dFf")?, "dFf")?;
        let n_heads = u32_of(&field(&item, "nHeads")?, "nHeads")?;
        let head_dim = u32_of(&field(&item, "headDim")?, "headDim")?;
        let attn_out_norm_eps = match optional_field(&item, "attnOutNormEps")? {
            Some(v) => Some(f32_of(&v, "attnOutNormEps")?),
            None => None,
        };
        let neuron_scale_plus = f32_vec(&field(&item, "neuronScalePlus")?, "neuronScalePlus")?;
        let neuron_scale_minus = f32_vec(&field(&item, "neuronScaleMinus")?, "neuronScaleMinus")?;
        let head_scale = f32_vec(&field(&item, "headScale")?, "headScale")?;
        let head_grams = f32_vec(&field(&item, "headGrams")?, "headGrams")?;
        layers.push(ActivityLayer {
            deltanet,
            d_ff,
            n_heads,
            head_dim,
            attn_out_norm_eps,
            neuron_scale_plus,
            neuron_scale_minus,
            head_scale,
            head_grams,
        });
    }

    let row_count = u32_of(&field(value, "rowCount")?, "rowCount")?;

    let spans_val = field(value, "spans")?;
    if !Array::is_array(&spans_val) {
        return Err(type_error("activity plan spans must be an array"));
    }
    let mut spans = Vec::new();
    for item in Array::from(&spans_val).iter() {
        known_keys(
            &item,
            &["firstRow", "rows", "firstPosition"],
            "activity span",
        )?;
        spans.push(ActivitySpan {
            first_row: u32_of(&field(&item, "firstRow")?, "firstRow")?,
            rows: u32_of(&field(&item, "rows")?, "rows")?,
            first_position: i32_of(&field(&item, "firstPosition")?, "firstPosition")?,
        });
    }

    let mut traces = Vec::new();
    if let Some(traces_val) = optional_field(value, "traces")? {
        if !Array::is_array(&traces_val) {
            return Err(type_error("activity plan traces must be an array"));
        }
        for item in Array::from(&traces_val).iter() {
            known_keys(&item, &["kind", "layer", "index"], "activity trace")?;
            traces.push(ActivityTrace {
                kind: parse_kind(&field(&item, "kind")?)?,
                layer: u32_of(&field(&item, "layer")?, "layer")?,
                index: u32_of(&field(&item, "index")?, "index")?,
            });
        }
    }

    let population_row = match optional_field(value, "populationRow")? {
        Some(v) => Some(u32_of(&v, "populationRow")?),
        None => None,
    };

    let mut population_layers = Vec::new();
    if let Some(pl_val) = optional_field(value, "populationLayers")? {
        if !Array::is_array(&pl_val) {
            return Err(type_error(
                "activity plan populationLayers must be an array",
            ));
        }
        for item in Array::from(&pl_val).iter() {
            population_layers.push(u32_of(&item, "populationLayers")?);
        }
    }

    Ok(ActivityPlan {
        layers,
        row_count,
        spans,
        traces,
        population_row,
        population_layers,
    })
}

/// Packed head write Gram kernel ready for melatonin's standalone `runCustomWgsl`.
#[wasm_bindgen(js_name = HeadGramKernel)]
pub struct JsHeadGramKernel {
    inner: HeadGramKernel,
}

#[wasm_bindgen(js_class = HeadGramKernel)]
impl JsHeadGramKernel {
    #[wasm_bindgen(getter)]
    pub fn source(&self) -> String {
        self.inner.source.to_owned()
    }

    #[wasm_bindgen(getter, js_name = entryPoint)]
    pub fn entry_point(&self) -> String {
        self.inner.entry_point.to_owned()
    }

    #[wasm_bindgen(getter)]
    pub fn params(&self) -> Float32Array {
        Float32Array::from(self.inner.params.as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn uniforms(&self) -> Uint32Array {
        Uint32Array::from(self.inner.uniforms.as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn workgroups(&self) -> Uint32Array {
        Uint32Array::from(self.inner.workgroups.as_slice())
    }

    #[wasm_bindgen(getter, js_name = stateLen)]
    pub fn state_len(&self) -> usize {
        self.inner.state_len
    }
}

/// Pack one layer's head write Gram kernel for melatonin's `runCustomWgsl`.
#[wasm_bindgen(js_name = packHeadGram)]
pub fn pack_head_gram(
    #[wasm_bindgen(js_name = nHeads)] n_heads: u32,
    #[wasm_bindgen(js_name = headDim)] head_dim: u32,
    #[wasm_bindgen(js_name = dModel)] d_model: u32,
    #[wasm_bindgen(unchecked_optional_param_type = "HeadGramOptions | null")] options: Option<
        JsValue,
    >,
) -> JsResult<JsHeadGramKernel> {
    let mut gamma: Option<Vec<f32>> = None;
    let mut centred = false;
    if let Some(opts) = options.filter(|v| !is_absent(v)) {
        known_keys(&opts, &["gamma", "centred"], "head gram options")?;
        if let Some(g) = optional_field(&opts, "gamma")? {
            gamma = Some(f32_vec(&g, "gamma")?);
        }
        if let Some(c) = optional_field(&opts, "centred")? {
            centred = c
                .as_bool()
                .ok_or_else(|| type_error("head gram options centred must be a boolean"))?;
        }
    }
    let inner = core(core_pack_head_gram(
        n_heads,
        head_dim,
        d_model,
        gamma.as_deref(),
        centred,
    ))?;
    Ok(JsHeadGramKernel { inner })
}

/// A compiled unit-activity replay wire (unsteered or composed with a steering
/// `Program`) and its state-buffer decoder.
#[wasm_bindgen(js_name = ActivityWire)]
pub struct JsActivityWire {
    inner: ActivityWire,
}

impl JsActivityWire {
    pub(crate) fn from_program(
        program: &Program,
        plan: &ActivityPlan,
        sites: &MelatoninSites,
        down: &SparseDownRows,
    ) -> JsResult<Self> {
        let inner = core(build_activity_wire_with_steering(
            plan,
            Some((program, sites, down)),
        ))?;
        Ok(Self { inner })
    }
}

#[wasm_bindgen(js_class = ActivityWire)]
impl JsActivityWire {
    #[wasm_bindgen(getter)]
    pub fn json(&self) -> String {
        self.inner.json.clone()
    }

    #[wasm_bindgen(getter, unchecked_return_type = "Float32Array[]")]
    pub fn buffers(&self) -> Array {
        self.inner
            .buffers
            .iter()
            .map(|b| JsValue::from(Float32Array::from(b.as_slice())))
            .collect()
    }

    #[wasm_bindgen(getter, js_name = stateSlot)]
    pub fn state_slot(&self) -> String {
        self.inner.state_slot.clone()
    }

    #[wasm_bindgen(getter, js_name = stateLen)]
    pub fn state_len(&self) -> usize {
        self.inner.state_len
    }

    #[wasm_bindgen(getter, js_name = replayActions)]
    pub fn replay_actions(&self) -> usize {
        self.inner.replay_actions
    }

    #[wasm_bindgen(getter, js_name = numActions)]
    pub fn num_actions(&self) -> usize {
        self.inner.num_actions
    }

    #[wasm_bindgen(getter, js_name = controlActions, unchecked_return_type = "number[][]")]
    pub fn control_actions(&self) -> JsResult<JsValue> {
        to_js(&self.inner.control_actions)
    }

    #[wasm_bindgen(unchecked_return_type = "WireRead[]")]
    pub fn reads(&self) -> JsResult<JsValue> {
        to_js(&self.inner.reads)
    }

    #[wasm_bindgen(getter, unchecked_return_type = "WireState[]")]
    pub fn state(&self) -> JsResult<JsValue> {
        to_js(&self.inner.state)
    }

    /// Melatonin active mask (`1` active) for one replay forward; replay
    /// reducers and gate reads remain `1` unconditionally. Omit or pass `[]`
    /// when unsteered.
    pub fn mask(
        &self,
        #[wasm_bindgen(unchecked_optional_param_type = "Uint8Array | boolean[] | null")]
        frame: Option<Vec<u8>>,
    ) -> JsResult<Vec<u8>> {
        let frame = crate::frame_in(&frame.unwrap_or_default())?;
        Ok(core(self.inner.mask(&frame))?
            .into_iter()
            .map(u8::from)
            .collect())
    }

    /// Decode the read-back `"drowse.activity"` state buffer into ranked top
    /// units, traces and optional population.
    #[wasm_bindgen(unchecked_return_type = "ActivityResult")]
    pub fn decode(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Float32Array | ArrayLike<number>")] state: JsValue,
        top: Option<u32>,
    ) -> JsResult<JsValue> {
        let state_vec = f32_vec(&state, "activity state")?;
        let res = core(self.inner.decode(&state_vec, top.unwrap_or(32) as usize))?;

        let top_arr = Array::new();
        for peak in &res.top {
            let entry = Object::new();
            put(&entry, "unit", &JsValue::from_str(&peak.unit().to_string()));
            put(&entry, "kind", &JsValue::from_str(peak.kind.as_str()));
            put(&entry, "layer", &JsValue::from_f64(f64::from(peak.layer)));
            put(&entry, "index", &JsValue::from_f64(f64::from(peak.index)));
            put(&entry, "peak", &JsValue::from_f64(f64::from(peak.peak)));
            put(
                &entry,
                "raw_index",
                &JsValue::from_f64(f64::from(peak.raw_index)),
            );
            put(&entry, "rank", &JsValue::from_f64(f64::from(peak.rank)));
            top_arr.push(&entry);
        }

        let traces_arr = Array::new();
        for trace in &res.traces {
            traces_arr.push(&Float32Array::from(trace.as_slice()));
        }

        let pop_val: JsValue = match (&self.inner.layout.population_row, &res.population) {
            (Some(raw_index), Some(layers)) => {
                let pop = Object::new();
                put(&pop, "raw_index", &JsValue::from_f64(f64::from(*raw_index)));
                let layers_arr = Array::new();
                for pl in layers {
                    let lo = Object::new();
                    put(&lo, "layer", &JsValue::from_f64(f64::from(pl.layer)));
                    put(
                        &lo,
                        "neurons",
                        &Float32Array::from(pl.neurons.as_slice()).into(),
                    );
                    put(
                        &lo,
                        "heads",
                        &Float32Array::from(pl.heads.as_slice()).into(),
                    );
                    layers_arr.push(&lo);
                }
                put(&pop, "layers", &layers_arr.into());
                pop.into()
            }
            _ => JsValue::NULL,
        };

        let out = Object::new();
        put(&out, "top", &top_arr.into());
        put(&out, "traces", &traces_arr.into());
        put(&out, "population", &pop_val);
        Ok(out.into())
    }
}

/// Build an unsteered unit-activity replay wire.
#[wasm_bindgen(js_name = buildActivityWire)]
pub fn build_activity_wire(
    #[wasm_bindgen(unchecked_param_type = "ActivityPlan")] plan: JsValue,
) -> JsResult<JsActivityWire> {
    let plan = plan_of(&plan)?;
    let inner = core(core_build_activity_wire(&plan))?;
    Ok(JsActivityWire { inner })
}
