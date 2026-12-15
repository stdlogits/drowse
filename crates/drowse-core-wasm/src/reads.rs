//! The read side for the browser, as `drowse._core` gives it to Python
//! (`crates/drowse-core-py/src/reads.rs`): what a host loop needs to turn a
//! forward's readbacks into the next forward's gate scores.
//!
//! A residual probe's gate reads a [`JsGeometryProbe`] on the host from the
//! `resid_post` rows melatonin reads back (`gateValue`); a unit tap's reads
//! its [`JsUnitGate`] from the unit's row (`value`). Also gate-key parsing
//! and family checks, the unit taps' reading scales, and the lens family's
//! depth weights and read raise. The manifold, whitener and a head's gram
//! stay in wasm memory.

use std::sync::Arc;

use drowse_core::fit::manifold::Manifold;
use drowse_core::fit::whitener::Whitener;
use drowse_core::naming::UnitKind;
use drowse_core::reads::geometry::{
    DEFAULT_NEAREST_TOP_N, GeometryProbe, LayerTerms, ReadRequest, Reading,
};
use drowse_core::reads::{Channel, GateRef, MixerNorm, ReadFamily, UnitGate, lens, scales};
use js_sys::{Array, Float32Array, Object};
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

use crate::fit::{JsManifold, JsWhitener};
use crate::values::{
    f64_array, indices, is_absent, known_keys, layer_object, layer_vectors, optional_field, put,
    rows_or_vector, vector,
};
use crate::{JsResult, core, to_js, type_error};

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &'static str = r#"
/** A verbatim gate key, parsed: the attached probe name and the channel it reads. */
export interface GateRef { probe: string; channel: Channel }
/** What `GeometryProbe.read` computes beyond the fraction: the curved foot solve (coordinates,
 *  membership), the per-candidate distances (nearest, assignment), the per-layer terms and, with
 *  `nLayers`, the depth statistics; `subspace` adds each layer's whitened query. Every flag but
 *  `subspace` defaults on. */
export interface GeometryReadOptions {
    foot?: boolean; distances?: boolean; traces?: boolean; subspace?: boolean; nLayers?: number | null;
}
/** A geometry probe's host reading of one state, with the Python binding's keys
 *  (`GeometryProbe.read`): layer-keyed maps are objects keyed by layer, distances are in label
 *  spacings in `nearest`, and `feet` carries a curved read's feet to warm-start the next one. */
export interface GeometryReading {
    empty: boolean; fraction: number; coords: number[] | null; residual: number; membership: number;
    distances: number[] | null; probabilities: number[] | null;
    nearest: [string, number][]; assignment: [string, number][];
    fraction_per_layer: Record<number, number>; coords_per_layer: Record<number, number[]>;
    residual_per_layer: Record<number, number>; subspace_coords_per_layer?: Record<number, number[]>;
    depth_com: number[]; depth_spread: number[]; feet: number[][];
}
"#;

// ------------------------------------------------------------- gate keys ---

/// A verbatim gate key as `{probe, channel}`.
#[wasm_bindgen(js_name = parseGateRef, unchecked_return_type = "GateRef")]
pub fn parse_gate_ref(key: &str) -> JsResult<JsValue> {
    to_js(&GateRef::parse(key))
}

/// Throw `UnsupportedProbeChannelError` when a `family` (`geometry`,
/// `lens`, `sae`, `units`) probe never produces the channel `key` reads.
#[wasm_bindgen(js_name = validateGateChannel)]
pub fn validate_gate_channel(key: &str, family: &str) -> JsResult<()> {
    let family = ReadFamily::parse(family).ok_or_else(|| {
        type_error(format!(
            "unknown read family {family:?} (expected geometry, lens, sae or units)"
        ))
    })?;
    core(family.validate(&GateRef::parse(key)))
}

// --------------------------------------------------------- geometry probe ---

/// `read`'s options as a [`ReadRequest`], with Python's keyword defaults
/// (every flag but `subspace`); an unknown key is refused.
fn read_request(options: Option<JsValue>) -> JsResult<ReadRequest> {
    let mut request = ReadRequest::full(None);
    let Some(options) = options.filter(|o| !is_absent(o)) else {
        return Ok(request);
    };
    known_keys(
        &options,
        &["foot", "distances", "traces", "subspace", "nLayers"],
        "options",
    )?;
    let flag = |key: &str, default: bool| -> JsResult<bool> {
        match optional_field(&options, key)? {
            None => Ok(default),
            Some(value) => value
                .as_bool()
                .ok_or_else(|| type_error(format!("options.{key} must be a boolean"))),
        }
    };
    request.foot = flag("foot", true)?;
    request.distances = flag("distances", true)?;
    request.traces = flag("traces", true)?;
    request.subspace = flag("subspace", false)?;
    if let Some(value) = optional_field(&options, "nLayers")? {
        request.n_layers = Some(
            value
                .as_f64()
                .filter(|x| x.fract() == 0.0 && *x >= 1.0 && *x <= f64::from(u32::MAX))
                .ok_or_else(|| type_error("options.nLayers must be a positive integer"))?
                as usize,
        );
    }
    Ok(request)
}

/// A reading as the Python binding's `read` returns it (`reading_out`), key
/// for key: vectors as arrays of numbers, per-layer maps as objects keyed by
/// layer, ranked candidates as `[label, value]` pairs.
fn reading_out(probe: &GeometryProbe, reading: &Reading, subspace: bool) -> JsValue {
    let numbers = |values: &[f64]| -> JsValue {
        values
            .iter()
            .map(|v| JsValue::from_f64(*v))
            .collect::<Array>()
            .into()
    };
    let optional =
        |values: &Option<Vec<f64>>| -> JsValue { values.as_deref().map_or(JsValue::NULL, numbers) };
    let ranked = |pairs: Vec<(usize, f64)>| -> JsValue {
        pairs
            .into_iter()
            .map(|(c, v)| -> JsValue {
                Array::of2(
                    &JsValue::from_str(&probe.candidate_labels[c]),
                    &JsValue::from_f64(v),
                )
                .into()
            })
            .collect::<Array>()
            .into()
    };
    let per_layer = |value: &dyn Fn(&LayerTerms) -> JsValue| -> JsValue {
        let object = Object::new();
        for terms in &reading.layers {
            put(&object, &terms.layer.to_string(), &value(terms));
        }
        object.into()
    };
    let out = Object::new();
    put(&out, "empty", &JsValue::from_bool(reading.is_empty()));
    put(&out, "fraction", &JsValue::from_f64(reading.fraction));
    put(&out, "coords", &optional(&reading.coords));
    put(&out, "residual", &JsValue::from_f64(reading.residual));
    put(&out, "membership", &JsValue::from_f64(reading.membership));
    put(&out, "distances", &optional(&reading.distances));
    put(&out, "probabilities", &optional(&reading.probabilities));
    put(&out, "nearest", &ranked(reading.nearest(probe)));
    put(&out, "assignment", &ranked(reading.assignment(probe)));
    put(
        &out,
        "fraction_per_layer",
        &per_layer(&|t| JsValue::from_f64(t.fraction)),
    );
    put(
        &out,
        "coords_per_layer",
        &per_layer(&|t| numbers(&t.coords)),
    );
    put(
        &out,
        "residual_per_layer",
        &per_layer(&|t| JsValue::from_f64(t.residual)),
    );
    if subspace {
        put(
            &out,
            "subspace_coords_per_layer",
            &per_layer(&|t| numbers(&t.query)),
        );
    }
    put(&out, "depth_com", &numbers(&reading.depth_com));
    put(&out, "depth_spread", &numbers(&reading.depth_spread));
    put(
        &out,
        "feet",
        &reading
            .feet
            .iter()
            .map(|f| numbers(f))
            .collect::<Array>()
            .into(),
    );
    out.into()
}

#[wasm_bindgen(js_name = GeometryProbe)]
pub struct JsGeometryProbe {
    inner: GeometryProbe,
    manifold: Arc<Manifold>,
    whitener: Arc<Whitener>,
}

#[wasm_bindgen(js_class = GeometryProbe)]
impl JsGeometryProbe {
    /// Attach `manifold` as the probe `name` under `whitener`, which must
    /// cover every fitted layer (`WhitenerError` otherwise). `topN` is the
    /// nearest count (default 3; negative counts back from the candidates).
    #[wasm_bindgen(constructor)]
    pub fn new(
        name: &str,
        manifold: &JsManifold,
        whitener: &JsWhitener,
        #[wasm_bindgen(js_name = topN)] top_n: Option<i32>,
    ) -> JsResult<JsGeometryProbe> {
        let top_n = top_n.map_or(DEFAULT_NEAREST_TOP_N, i64::from);
        let inner = core(GeometryProbe::attach(
            name,
            &manifold.manifold,
            Some(whitener.0.as_ref()),
            top_n,
        ))?;
        Ok(JsGeometryProbe {
            inner,
            manifold: manifold.manifold.clone(),
            whitener: whitener.0.clone(),
        })
    }

    #[wasm_bindgen(getter)]
    pub fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[wasm_bindgen(getter, js_name = isAffine)]
    pub fn is_affine(&self) -> bool {
        self.inner.is_affine
    }

    #[wasm_bindgen(getter, js_name = injectNeutral)]
    pub fn inject_neutral(&self) -> bool {
        self.inner.inject_neutral
    }

    /// The requested nearest count.
    #[wasm_bindgen(getter, js_name = topN)]
    pub fn top_n(&self) -> f64 {
        self.inner.top_n as f64
    }

    /// How many candidates a reading lists.
    #[wasm_bindgen(getter)]
    pub fn listed(&self) -> usize {
        self.inner.top_n()
    }

    #[wasm_bindgen(getter, js_name = candidateLabels)]
    pub fn candidate_labels(&self) -> Vec<String> {
        self.inner.candidate_labels.clone()
    }

    #[wasm_bindgen(getter, js_name = labelScale)]
    pub fn label_scale(&self) -> f64 {
        self.inner.label_scale
    }

    #[wasm_bindgen(getter, js_name = hasSigma)]
    pub fn has_sigma(&self) -> bool {
        self.inner.has_sigma
    }

    /// Each candidate's soft-assignment bandwidth `τ`, if any.
    #[wasm_bindgen(getter)]
    pub fn tau(&self) -> Option<Vec<f32>> {
        self.inner.tau.clone()
    }

    /// `−R·log τ` per candidate, if any.
    #[wasm_bindgen(getter, js_name = logvolBias)]
    pub fn logvol_bias(&self) -> Option<Vec<f32>> {
        self.inner.logvol_bias.clone()
    }

    /// The probed layers, ascending.
    #[wasm_bindgen(getter)]
    pub fn layers(&self) -> Vec<u32> {
        self.inner.layers.iter().map(|l| l.layer as u32).collect()
    }

    /// The candidate a label names (a duplicated label names its last node).
    pub fn candidate(&self, label: &str) -> Option<u32> {
        self.inner.candidate(label).map(|c| c as u32)
    }

    /// The gate scalar `key` reads from the probe's host reading of one
    /// state (`hidden`: `{layer: D values}`, the last `resid_post` row at
    /// each probe layer), or `undefined` when the reading does not carry it.
    #[wasm_bindgen(js_name = gateValue)]
    pub fn gate_value(
        &self,
        #[wasm_bindgen(unchecked_param_type = "LayerVectors")] hidden: JsValue,
        key: &str,
    ) -> JsResult<Option<f64>> {
        let hidden = layer_vectors(&hidden, "hidden")?;
        let gate = GateRef::parse(key);
        let request = ReadRequest {
            foot: matches!(gate.channel, Channel::Axis { .. } | Channel::Membership),
            distances: matches!(
                gate.channel,
                Channel::Distance { .. } | Channel::Assignment { .. }
            ),
            traces: false,
            subspace: false,
            n_layers: None,
        };
        let reading =
            core(
                self.inner
                    .read(&self.manifold, &self.whitener, &hidden, request, None),
            )?;
        Ok(reading.value(&self.inner, &gate.channel))
    }

    /// The probe's host reading of one state (`hidden`: `{layer: D values}`;
    /// the read sees the probe layers among them), as the Python binding's
    /// `read` returns it. `warm` carries a curved probe's feet from the
    /// previous sequential read (its `feet`, aligned with the layers this
    /// read sees); without it the foot solve starts cold.
    #[wasm_bindgen(unchecked_return_type = "GeometryReading")]
    pub fn read(
        &self,
        #[wasm_bindgen(unchecked_param_type = "LayerVectors")] hidden: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "GeometryReadOptions | null")]
        options: Option<JsValue>,
        #[wasm_bindgen(unchecked_optional_param_type = "ArrayLike<number>[] | null")] warm: Option<
            JsValue,
        >,
    ) -> JsResult<JsValue> {
        let hidden = layer_vectors(&hidden, "hidden")?;
        let request = read_request(options)?;
        let warm = match warm.filter(|w| !is_absent(w)) {
            None => None,
            Some(w) if Array::is_array(&w) => Some(
                Array::from(&w)
                    .iter()
                    .map(|foot| vector(&foot, "warm"))
                    .collect::<JsResult<Vec<_>>>()?,
            ),
            Some(_) => return Err(type_error("warm must be an array of feet")),
        };
        let reading = core(self.inner.read(
            &self.manifold,
            &self.whitener,
            &hidden,
            request,
            warm.as_deref(),
        ))?;
        Ok(reading_out(&self.inner, &reading, request.subspace))
    }
}

// ------------------------------------------------------------- unit gates ---

/// How a unit tap's last-row readback becomes its gate value, as drowse's
/// torch tap reads it (drowse-core's `reads::unit_gate`).
#[wasm_bindgen(js_name = UnitGate)]
pub struct JsUnitGate {
    inner: UnitGate,
}

#[wasm_bindgen(js_class = UnitGate)]
impl JsUnitGate {
    /// `kind` a unit namespace; `scale` `[plus, minus]` for a neuron or an
    /// attention neuron, `[scale]` for an expert or a head; a head's square
    /// `gram` (row-major, or its rows) and its normed mixer output's
    /// `[dim, eps]`.
    #[wasm_bindgen(constructor)]
    pub fn new(
        kind: &str,
        #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] scale: JsValue,
        #[wasm_bindgen(
            unchecked_optional_param_type = "ArrayLike<number> | ArrayLike<number>[] | null"
        )]
        gram: Option<JsValue>,
        #[wasm_bindgen(unchecked_optional_param_type = "[number, number] | null")] norm: Option<
            JsValue,
        >,
    ) -> JsResult<JsUnitGate> {
        let unit = UnitKind::from_namespace(kind)
            .ok_or_else(|| type_error(format!("no gate reading for a {kind} unit")))?;
        let gram = match gram.filter(|g| !is_absent(g)) {
            None => None,
            Some(g) => Some(rows_or_vector(&g, "gram")?.data),
        };
        let norm = match norm.filter(|n| !is_absent(n)) {
            None => None,
            Some(n) => match vector(&n, "norm")?.as_slice() {
                [dim, eps] => Some(MixerNorm {
                    dim: *dim,
                    eps: *eps,
                }),
                _ => return Err(type_error("norm must be [dim, eps]")),
            },
        };
        Ok(JsUnitGate {
            inner: core(UnitGate::new(unit, &vector(&scale, "scale")?, gram, norm))?,
        })
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        self.inner.kind().namespace().to_owned()
    }

    #[wasm_bindgen(getter)]
    pub fn scale(&self) -> Vec<f64> {
        self.inner.scale()
    }

    /// The gate value of the unit's readback `act` (a neuron's one value, a
    /// head's row); `proj` is the last row of `attn.proj` for a head behind a
    /// normed mixer output.
    pub fn value(
        &self,
        #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] act: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "ArrayLike<number> | null")] proj: Option<
            JsValue,
        >,
    ) -> JsResult<f64> {
        let proj = match proj.filter(|p| !is_absent(p)) {
            None => None,
            Some(p) => Some(vector(&p, "proj")?),
        };
        core(self.inner.score(&vector(&act, "act")?, proj.as_deref()))
    }
}

// ------------------------------------------------------------ unit scales ---

/// One unit kind's reading scales over a model's layers: each layer's
/// `act_top` table to its soft scales. `neutral` floors a layer's base at
/// the model's typical scale.
#[wasm_bindgen(js_name = unitReadingScales, unchecked_return_type = "Float32Array[]")]
pub fn unit_reading_scales(
    #[wasm_bindgen(unchecked_param_type = "Float32Array[]")] tables: Array,
    neutral: bool,
) -> JsResult<Array> {
    let values: Vec<Vec<f32>> = tables
        .iter()
        .map(|t| {
            t.dyn_into::<Float32Array>()
                .map(|t| t.to_vec())
                .map_err(|_| type_error("tables must be Float32Arrays"))
        })
        .collect::<JsResult<_>>()?;
    let refs: Vec<&[f32]> = values.iter().map(Vec::as_slice).collect();
    Ok(scales::reading_scales(&refs, neutral)
        .into_iter()
        .map(|s| JsValue::from(Float32Array::from(s.as_slice())))
        .collect())
}

/// A table's typical scale: the median of its positive entries (0 if none).
#[wasm_bindgen(js_name = typicalScale)]
pub fn typical_scale(table: &[f32]) -> f32 {
    scales::typical_scale(table)
}

/// `sqrt(s² + (0.25·base)²)` per entry.
#[wasm_bindgen(js_name = softScale)]
pub fn soft_scale(table: &[f32], base: f32) -> Vec<f32> {
    scales::soft_scale(table, base)
}

// ------------------------------------------------------------------- lens ---

fn band(lo: Option<f64>, hi: Option<f64>) -> JsResult<lens::LensBand> {
    core(lens::LensBand::new(
        lo.unwrap_or(lens::DEFAULT_BAND_LO),
        hi.unwrap_or(lens::DEFAULT_BAND_HI),
    ))
}

/// `[w_S, w_R]` for every layer of an `nLayers` model under the S→R band
/// (default `[0.15, 0.35]`).
#[wasm_bindgen(js_name = lensKindWeights, unchecked_return_type = "[number, number][]")]
pub fn lens_kind_weights(
    #[wasm_bindgen(js_name = nLayers)] n_layers: u32,
    lo: Option<f64>,
    hi: Option<f64>,
) -> JsResult<JsValue> {
    to_js(&core(lens::kind_weights(n_layers as usize, band(lo, hi)?))?)
}

/// `w_S` at each of `layers`, normalized over them (all zeros when none
/// has S weight).
#[wasm_bindgen(js_name = lensSWeights)]
pub fn lens_s_weights(
    #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] layers: JsValue,
    #[wasm_bindgen(js_name = nLayers)] n_layers: u32,
    lo: Option<f64>,
    hi: Option<f64>,
) -> JsResult<Vec<f64>> {
    let layers = indices(&layers, "layers")?;
    core(lens::s_weights(&layers, n_layers as usize, band(lo, hi)?))
}

/// `layer / (nLayers − 1)`, 0 for a one-layer model.
#[wasm_bindgen(js_name = layerDepth)]
pub fn layer_depth(layer: u32, #[wasm_bindgen(js_name = nLayers)] n_layers: u32) -> f64 {
    lens::layer_depth(layer as usize, n_layers as usize)
}

/// A lens atom's read covectors `{layer: D values}` raised to its steering
/// profile `{layer: Σu}` under `whitener` (`WhitenerError` unless it covers
/// every layer).
#[wasm_bindgen(js_name = raiseReads, unchecked_return_type = "Record<number, Float64Array>")]
pub fn raise_reads(
    name: &str,
    whitener: &JsWhitener,
    #[wasm_bindgen(unchecked_param_type = "LayerVectors")] reads: JsValue,
) -> JsResult<JsValue> {
    let reads = layer_vectors(&reads, "reads")?;
    let raised = core(lens::raise(name, Some(whitener.0.as_ref()), &reads))?;
    Ok(layer_object(&raised, |v| f64_array(v)))
}
