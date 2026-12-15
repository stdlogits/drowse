//! The fit surface `drowse._core` gives Python, for the browser: a
//! [`JsWhitener`] fitted from neutral activations or built from a hosted
//! pack's low-rank factors (`WhitenerFactors`), the geometry stage as
//! `fitGeometry`, and the fitted [`JsManifold`] as a handle.
//!
//! The σ-field takes rows either way the core does: `FitInputs.setRows`
//! hands them over whole, or, without rows, a curved manifold leaves its
//! σ-field pending (`sigmaLayers`) and the host streams each layer's rows
//! through `covarianceAccumulator` into `fitSigmaField`, the same accumulator
//! and stage the rows path runs.
//!
//! A stored manifold (a hosted pack's, a store's) comes in through
//! `Manifold.fromParts`, `drowse._core.Manifold(...)`'s constructor.
//!
//! Arrays cross as typed arrays, one copy in per artifact: activations,
//! centroids and σ rows go in as `Float32Array`, metric operations take and
//! return `Float64Array`, and a manifold's stored arrays come back as
//! `Float32Array` (compute f64, store f32, as in Python). The whitener and
//! manifold stay in wasm memory, shared (`Arc`) with the composers and
//! probes built from them. Request, parts and provenance objects use
//! Python's field names, as the request dict and provenance of
//! `drowse._core.fit_geometry` do.

use std::collections::BTreeMap;
use std::sync::Arc;

use drowse_core::fit::domain::{SpecValue, validate_domain_spec};
use drowse_core::fit::fixtures::fixture_hash;
use drowse_core::fit::kernel::{TopologyCandidate, TopologyDiagnostics};
use drowse_core::fit::manifold::Manifold;
use drowse_core::fit::pipeline::{
    self, FitMode, FitRequest, FitResult, MemoryRows, SigmaRows, SigmaStage,
};
use drowse_core::fit::subspace::{CurvedSurface, Matrix, Smoothing, Subspace};
use drowse_core::fit::topology::{DiscoverMethod, TopologyRequest};
use drowse_core::fit::tube::{SigmaInfo, covariances_of};
use drowse_core::fit::whitener::{LowRankLayer, Whitener};
use drowse_core::{CoreError, ErrorKind};
use js_sys::{Array, Float32Array, Float64Array, Function, Map, Object, Reflect};
use serde::{Deserialize, Serialize};
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

use crate::kernel::GroupedReducedCovarianceAccumulator;
use crate::values::{field, layer_map, optional_field, put, rows, string_list, vector};
use crate::{JsResult, core, from_js, to_js, type_error};

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &'static str = r#"
/** `fitGeometry`'s request: `drowse._core.fit_geometry`'s dict without the arrays. */
export interface GeometryRequest {
  name: string; mode: "authored" | "pca" | "spectral" | "auto";
  node_labels: string[]; node_roles?: (string | null)[]; node_kinds?: (string | null)[];
  feature_space?: string; dls?: boolean;
  domain?: object; node_coords?: number[][];
  max_dim?: number; var_threshold?: number; min_dim?: number | null; k_nn?: number | null;
  bandwidth?: number | null; max_subspace_dim?: number | null; smoothing?: "auto" | number | null;
  persistence_frac?: number; score_dim?: number | null;
}
/** One fitted layer's stored arrays (row-major `Float32Array`s, shapes beside). */
export interface ManifoldLayer {
  rank: number; dim: number; mean: Float32Array; basis: Float32Array; read: Float32Array;
  coord_offset: Float32Array; coord_scale: Float32Array; node_count: number | null;
  node_params: Float32Array | null; rbf_weights: Float32Array | null; poly_coeffs: Float32Array | null;
  sigma_rbf_weights: Float32Array | null; sigma_poly_coeffs: Float32Array | null;
  node_coords: Float32Array | null; affine_map: Float32Array | null;
}
/** One fitted layer as `Manifold.fromParts` takes it: vectors, and matrices as their rows. */
export interface SubspaceParts {
  mean: ArrayLike<number>; basis: Rows; read: Rows;
  coord_offset: ArrayLike<number>; coord_scale: ArrayLike<number>;
  node_params?: Rows | null; rbf_weights?: Rows | null; poly_coeffs?: Rows | null;
  sigma_rbf_weights?: Rows | null; sigma_poly_coeffs?: Rows | null;
  node_coords?: Rows | null; affine_map?: Rows | null;
}
/** A stored manifold, as `drowse._core.Manifold(...)` takes it. */
export interface ManifoldParts {
  name: string; domain: object; node_labels: string[]; node_coords: Rows;
  layers: LayerMap<SubspaceParts>; feature_space?: string;
  node_roles?: (string | null)[] | null; node_kinds?: (string | null)[] | null;
  shares?: LayerMap<number> | null; origins?: LayerVectors | null;
}
"#;

fn value_error(message: impl Into<String>) -> JsValue {
    crate::core_error(CoreError::new(ErrorKind::Value, message))
}

fn layer_index(layer: u32) -> usize {
    layer as usize
}

fn rows_of(data: &[f32], width: usize, what: &str) -> JsResult<usize> {
    if width == 0 || !data.len().is_multiple_of(width) {
        return Err(value_error(format!(
            "{what}: {} values do not split into rows of {width}",
            data.len()
        )));
    }
    Ok(data.len() / width)
}

// -------------------------------------------------------------- whitener ---

/// Neutral activations gathered layer by layer, then fitted into a [`JsWhitener`].
#[wasm_bindgen(js_name = WhitenerFit)]
#[derive(Default)]
pub struct JsWhitenerFit {
    rows: BTreeMap<usize, (Vec<f32>, usize)>,
    means: BTreeMap<usize, Vec<f32>>,
}

#[wasm_bindgen(js_class = WhitenerFit)]
impl JsWhitenerFit {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// One layer's neutral activations (`rows × mean.length`, row-major)
    /// and the mean that centers them.
    #[wasm_bindgen(js_name = addLayer)]
    pub fn add_layer(&mut self, layer: u32, activations: Vec<f32>, mean: Vec<f32>) -> JsResult<()> {
        let rows = rows_of(&activations, mean.len(), "neutral activations")?;
        self.rows.insert(layer_index(layer), (activations, rows));
        self.means.insert(layer_index(layer), mean);
        Ok(())
    }

    /// The whitener (`ridgeScale` defaults to 1); throws `WhitenerError`.
    pub fn finish(&self, ridge_scale: Option<f64>) -> JsResult<JsWhitener> {
        let activations = self
            .rows
            .iter()
            .map(|(layer, (data, rows))| (*layer, (data.as_slice(), *rows)))
            .collect();
        let means = self
            .means
            .iter()
            .map(|(layer, mean)| (*layer, mean.as_slice()))
            .collect();
        Ok(JsWhitener(Arc::new(core(Whitener::fit(
            &activations,
            &means,
            ridge_scale.unwrap_or(1.0),
        ))?)))
    }
}

/// Low-rank factors gathered layer by layer, then built into a
/// [`JsWhitener`]: the form a hosted core pack stores, `Σ = Σᵢ λᵢ·bᵢbᵢᵀ +
/// ridge·I` (drowse-core's `Whitener::from_low_rank`).
#[wasm_bindgen(js_name = WhitenerFactors)]
#[derive(Default)]
pub struct JsWhitenerFactors {
    layers: BTreeMap<usize, OwnedFactors>,
}

/// One layer's factors as `addLayer` took them.
struct OwnedFactors {
    mean: Vec<f32>,
    basis: Vec<f64>,
    eigenvalues: Vec<f64>,
    ridge: f64,
}

#[wasm_bindgen(js_class = WhitenerFactors)]
impl JsWhitenerFactors {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// One layer's neutral mean (`D`), basis (`R × D`, row-major), its `R`
    /// eigenvalues and the ridge.
    #[wasm_bindgen(js_name = addLayer)]
    pub fn add_layer(
        &mut self,
        layer: u32,
        mean: Vec<f32>,
        basis: Vec<f64>,
        eigenvalues: Vec<f64>,
        ridge: f64,
    ) {
        self.layers.insert(
            layer_index(layer),
            OwnedFactors {
                mean,
                basis,
                eigenvalues,
                ridge,
            },
        );
    }

    /// The whitener; throws `WhitenerError` on a malformed layer.
    pub fn finish(&self) -> JsResult<JsWhitener> {
        let layers = self
            .layers
            .iter()
            .map(|(layer, factors)| {
                (
                    *layer,
                    LowRankLayer {
                        mean: &factors.mean,
                        basis: &factors.basis,
                        eigenvalues: &factors.eigenvalues,
                        ridge: factors.ridge,
                    },
                )
            })
            .collect();
        Ok(JsWhitener(Arc::new(core(Whitener::from_low_rank(
            &layers,
        ))?)))
    }
}

/// The Mahalanobis whitener `Σ = XᵀX/N + λI` per layer.
#[wasm_bindgen(js_name = Whitener)]
#[derive(Clone)]
pub struct JsWhitener(pub(crate) Arc<Whitener>);

#[wasm_bindgen(js_class = Whitener)]
impl JsWhitener {
    /// A second handle on the same whitener ([`crate::share`]).
    #[wasm_bindgen(js_name = __share, skip_typescript)]
    pub fn share_handle(&self) -> JsWhitener {
        self.clone()
    }

    /// The covered layers, ascending.
    pub fn layers(&self) -> Vec<u32> {
        self.0.layers().map(|layer| layer as u32).collect()
    }

    pub fn dim(&self, layer: u32) -> JsResult<usize> {
        Ok(core(self.0.layer(layer_index(layer)))?.dim())
    }

    pub fn ridge(&self, layer: u32) -> JsResult<f64> {
        Ok(core(self.0.layer(layer_index(layer)))?.ridge())
    }

    /// The neutral mean the rows were centered by.
    pub fn mean(&self, layer: u32) -> JsResult<Vec<f32>> {
        Ok(core(self.0.layer(layer_index(layer)))?.mean().to_vec())
    }

    /// `Σ⁻¹ v` for each `dim`-wide row of `rows`.
    #[wasm_bindgen(js_name = applyInv)]
    pub fn apply_inv(&self, layer: u32, rows: Vec<f64>) -> JsResult<Vec<f64>> {
        let width = self.dim(layer)?;
        core(self.0.apply_inv(layer_index(layer), &rows, width))
    }

    /// `Σ v` for each row.
    pub fn apply(&self, layer: u32, rows: Vec<f64>) -> JsResult<Vec<f64>> {
        let width = self.dim(layer)?;
        core(self.0.apply(layer_index(layer), &rows, width))
    }

    /// `Σ^{-1/2} v` for each row.
    pub fn whiten(&self, layer: u32, rows: Vec<f64>) -> JsResult<Vec<f64>> {
        let width = self.dim(layer)?;
        core(self.0.whiten(layer_index(layer), &rows, width))
    }

    /// `⟨u, v⟩_M / (‖u‖_M ‖v‖_M)`, `0` when either norm is near zero.
    #[wasm_bindgen(js_name = mahalanobisCosine)]
    pub fn mahalanobis_cosine(&self, layer: u32, u: Vec<f64>, v: Vec<f64>) -> JsResult<f64> {
        core(self.0.mahalanobis_cosine(layer_index(layer), &u, &v))
    }
}

// ------------------------------------------------------------- geometry ---

/// The arrays a geometry fit reads, gathered before `fitGeometry` consumes them.
#[wasm_bindgen(js_name = FitInputs)]
#[derive(Default)]
pub struct JsFitInputs {
    stacks: BTreeMap<usize, Matrix>,
    layer_means: BTreeMap<usize, Vec<f64>>,
    rows: Option<MemoryRows>,
}

#[wasm_bindgen(js_class = FitInputs)]
impl JsFitInputs {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// One layer's node centroids (`nodes × D`, row-major, node order).
    #[wasm_bindgen(js_name = setStack)]
    pub fn set_stack(&mut self, layer: u32, centroids: Vec<f32>, nodes: usize) -> JsResult<()> {
        if nodes == 0 || !centroids.len().is_multiple_of(nodes) {
            return Err(value_error(format!(
                "{} centroid values do not split into {nodes} nodes",
                centroids.len()
            )));
        }
        let data = centroids.iter().map(|v| f64::from(*v)).collect();
        let matrix = core(Matrix::new(nodes, centroids.len() / nodes, data))?;
        self.stacks.insert(layer_index(layer), matrix);
        Ok(())
    }

    /// One layer's neutral mean (DLS reads it; curved fits anchor on it).
    #[wasm_bindgen(js_name = setLayerMean)]
    pub fn set_layer_mean(&mut self, layer: u32, mean: Vec<f32>) {
        let mean = mean.iter().map(|v| f64::from(*v)).collect();
        self.layer_means.insert(layer_index(layer), mean);
    }

    /// Rows per node for the σ-field, in node order.
    #[wasm_bindgen(js_name = setNodeSizes)]
    pub fn set_node_sizes(&mut self, sizes: Vec<u32>) {
        let rows = self.rows.get_or_insert_with(MemoryRows::default);
        rows.node_sizes = sizes.into_iter().map(|n| n as usize).collect();
    }

    /// One layer's σ-field rows: every node's rows stacked in node order
    /// (`Σ nodeSizes × D`). A curved fit without rows has no σ-field.
    #[wasm_bindgen(js_name = setRows)]
    pub fn set_rows(&mut self, layer: u32, rows: Vec<f32>) {
        let source = self.rows.get_or_insert_with(MemoryRows::default);
        source.rows.insert(layer_index(layer), rows);
    }
}

#[derive(Clone, Deserialize)]
#[serde(untagged)]
enum SmoothingArg {
    Name(String),
    Value(f64),
}

fn smoothing_of(arg: Option<SmoothingArg>) -> JsResult<Option<Smoothing>> {
    match arg {
        None => Ok(None),
        Some(SmoothingArg::Value(value)) => Ok(Some(Smoothing::Fixed(value))),
        Some(SmoothingArg::Name(name)) if name == "auto" => Ok(Some(Smoothing::Auto)),
        Some(SmoothingArg::Name(name)) => Err(crate::core_error(CoreError::new(
            ErrorKind::ManifoldSpec,
            format!("smoothing must be 'auto', a float, or 0/None; got {name:?}"),
        ))),
    }
}

fn default_max_dim() -> usize {
    8
}

fn default_var_threshold() -> f64 {
    0.70
}

fn default_persistence_frac() -> f64 {
    0.5
}

fn default_true() -> bool {
    true
}

fn default_feature_space() -> String {
    "raw".to_string()
}

#[derive(Deserialize)]
struct GeometrySpec {
    name: String,
    mode: String,
    node_labels: Vec<String>,
    #[serde(default)]
    node_roles: Option<Vec<Option<String>>>,
    #[serde(default)]
    node_kinds: Option<Vec<Option<String>>>,
    #[serde(default = "default_feature_space")]
    feature_space: String,
    #[serde(default = "default_true")]
    dls: bool,
    #[serde(default)]
    node_coords: Option<Vec<Vec<f64>>>,
    #[serde(default = "default_max_dim")]
    max_dim: usize,
    #[serde(default = "default_var_threshold")]
    var_threshold: f64,
    #[serde(default)]
    min_dim: Option<usize>,
    #[serde(default)]
    k_nn: Option<usize>,
    #[serde(default)]
    bandwidth: Option<f64>,
    #[serde(default)]
    max_subspace_dim: Option<usize>,
    #[serde(default)]
    smoothing: Option<SmoothingArg>,
    #[serde(default = "default_persistence_frac")]
    persistence_frac: f64,
    #[serde(default)]
    score_dim: Option<usize>,
}

/// A JSON-compatible value as a domain spec (integral numbers read as ints).
fn spec_of(value: &JsValue) -> JsResult<SpecValue> {
    if value.is_null() || value.is_undefined() {
        return Ok(SpecValue::Null);
    }
    if let Some(flag) = value.as_bool() {
        return Ok(SpecValue::Bool(flag));
    }
    if let Some(number) = value.as_f64() {
        let integral = number.is_finite() && number.trunc() == number && number.abs() < 9.0e15;
        return Ok(if integral {
            SpecValue::Int(number as i64)
        } else {
            SpecValue::Float(number)
        });
    }
    if let Some(text) = value.as_string() {
        return Ok(SpecValue::Str(text));
    }
    if Array::is_array(value) {
        let items: JsResult<Vec<SpecValue>> =
            Array::from(value).iter().map(|v| spec_of(&v)).collect();
        return Ok(SpecValue::List(items?));
    }
    if value.is_object() {
        let mut items = Vec::new();
        for entry in Object::entries(value.unchecked_ref()).iter() {
            let pair = Array::from(&entry);
            let key = pair.get(0).as_string().unwrap_or_default();
            items.push((key, spec_of(&pair.get(1))?));
        }
        return Ok(SpecValue::Dict(items));
    }
    Err(type_error("unsupported domain spec value"))
}

fn spec_out(spec: &SpecValue) -> JsValue {
    match spec {
        SpecValue::Null => JsValue::NULL,
        SpecValue::Bool(v) => JsValue::from_bool(*v),
        SpecValue::Int(v) => JsValue::from_f64(*v as f64),
        SpecValue::Float(v) => JsValue::from_f64(*v),
        SpecValue::Str(v) => JsValue::from_str(v),
        SpecValue::List(items) => items.iter().map(spec_out).collect::<Array>().into(),
        SpecValue::Dict(items) => {
            let object = Object::new();
            for (key, value) in items {
                put(&object, key, &spec_out(value));
            }
            object.into()
        }
    }
}

fn mode_of(spec: &GeometrySpec, request: &JsValue) -> JsResult<FitMode> {
    Ok(match spec.mode.as_str() {
        "authored" => {
            let domain = Reflect::get(request, &JsValue::from_str("domain"))?;
            let coords = spec
                .node_coords
                .as_ref()
                .ok_or_else(|| type_error("an authored fit request needs \"node_coords\""))?;
            let width = coords.first().map_or(0, Vec::len);
            if coords.iter().any(|row| row.len() != width) {
                return Err(value_error("node_coords rows differ in length"));
            }
            FitMode::Authored {
                domain: core(validate_domain_spec(&spec_of(&domain)?))?,
                node_coords: core(Matrix::new(coords.len(), width, coords.concat()))?,
                max_subspace_dim: spec.max_subspace_dim,
            }
        }
        "auto" => FitMode::Auto(TopologyRequest {
            max_dim: spec.max_dim,
            smoothing: smoothing_of(spec.smoothing.clone())?.unwrap_or(Smoothing::Auto),
            score_dim: spec.score_dim,
            k_nn: None,
            bandwidth: None,
            persistence_frac: spec.persistence_frac,
        }),
        "pca" => FitMode::Discover {
            method: DiscoverMethod::Pca {
                max_dim: spec.max_dim,
                var_threshold: spec.var_threshold,
            },
            max_subspace_dim: spec.max_subspace_dim,
            smoothing: smoothing_of(spec.smoothing.clone())?,
        },
        "spectral" => FitMode::Discover {
            method: DiscoverMethod::Spectral {
                max_dim: spec.max_dim,
                min_dim: spec.min_dim,
                k_nn: spec.k_nn,
                bandwidth: spec.bandwidth,
            },
            max_subspace_dim: spec.max_subspace_dim,
            smoothing: smoothing_of(spec.smoothing.clone())?,
        },
        other => return Err(type_error(format!("unknown fit mode {other:?}"))),
    })
}

/// Run the geometry stage. `inputs` is consumed; `progress` gets each
/// status line. Throws the typed fit errors (`ManifoldSpecError`,
/// `PoisednessError`, `WhitenerError`, ...).
#[wasm_bindgen(js_name = fitGeometry)]
pub fn fit_geometry(
    #[wasm_bindgen(unchecked_param_type = "GeometryRequest")] request: JsValue,
    inputs: JsFitInputs,
    whitener: &JsWhitener,
    progress: Option<Function>,
) -> JsResult<JsManifold> {
    let spec: GeometrySpec = from_js(request.clone(), "geometry request")?;
    let mode = mode_of(&spec, &request)?;
    let k = spec.node_labels.len();
    let JsFitInputs {
        stacks,
        layer_means,
        mut rows,
    } = inputs;
    let mut report = |message: &str| {
        if let Some(callback) = progress.as_ref() {
            // A throwing progress callback must not abort the fit.
            let _ = callback.call1(&JsValue::NULL, &JsValue::from_str(message));
        }
    };
    let (fit, sigma) = core(pipeline::fit_geometry_staged(FitRequest {
        name: spec.name,
        mode,
        stacks,
        whitener: &whitener.0,
        layer_means: &layer_means,
        dls: spec.dls,
        node_labels: spec.node_labels,
        node_roles: spec.node_roles.unwrap_or_else(|| vec![None; k]),
        node_kinds: spec.node_kinds.unwrap_or_else(|| vec![None; k]),
        feature_space: spec.feature_space,
        rows: rows.as_mut().map(|r| r as &mut dyn SigmaRows),
        progress: &mut report,
    }))?;
    let provenance = Provenance::of(&fit);
    Ok(JsManifold {
        manifold: Arc::new(fit.manifold),
        provenance: Some(provenance),
        sigma,
    })
}

#[derive(Serialize)]
struct RbfOut {
    lambda: f64,
    edf: f64,
    gcv: f64,
}

#[derive(Serialize)]
struct SigmaOut {
    sigma_mean: f64,
    sigma_min: f64,
    sigma_max: f64,
    lambda: f64,
}

#[derive(Serialize)]
struct CandidateOut {
    name: String,
    fit_mode: String,
    intrinsic_dimensions: usize,
    score: Option<f64>,
    viable: bool,
    reason: String,
}

impl CandidateOut {
    fn of(c: &TopologyCandidate) -> Self {
        Self {
            name: c.name.clone(),
            fit_mode: c.fit_mode.clone(),
            intrinsic_dimensions: c.intrinsic_dimensions,
            score: c.score.is_finite().then_some(c.score),
            viable: c.viable,
            reason: c.reason.clone(),
        }
    }
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum DiagnosticsOut {
    Pca {
        per_component_variance: Vec<f64>,
        cumulative_variance: Vec<f64>,
        picked_k: usize,
        threshold: f64,
    },
    Spectral {
        eigenvalues: Vec<f64>,
        picked_k: usize,
        gap_magnitude: f64,
        bandwidth: f64,
        k_nn: usize,
        heuristic_k: usize,
        min_dim: Option<usize>,
        pinned: bool,
    },
}

impl DiagnosticsOut {
    fn of(d: &TopologyDiagnostics) -> Self {
        match d {
            TopologyDiagnostics::Pca {
                per_component_variance,
                cumulative_variance,
                picked_dimensions,
                threshold,
            } => Self::Pca {
                per_component_variance: per_component_variance.clone(),
                cumulative_variance: cumulative_variance.clone(),
                picked_k: *picked_dimensions,
                threshold: *threshold,
            },
            TopologyDiagnostics::Spectral {
                eigenvalues,
                picked_dimensions,
                gap_magnitude,
                bandwidth,
                k_nn,
                heuristic_dimensions,
                min_dimensions,
                pinned,
            } => Self::Spectral {
                eigenvalues: eigenvalues.clone(),
                picked_k: *picked_dimensions,
                gap_magnitude: *gap_magnitude,
                bandwidth: *bandwidth,
                k_nn: *k_nn,
                heuristic_k: *heuristic_dimensions,
                min_dim: *min_dimensions,
                pinned: *pinned,
            },
        }
    }
}

fn sigma_out(field: &BTreeMap<usize, SigmaInfo>) -> BTreeMap<String, SigmaOut> {
    field
        .iter()
        .map(|(layer, i)| {
            let out = SigmaOut {
                sigma_mean: i.sigma_mean,
                sigma_min: i.sigma_min,
                sigma_max: i.sigma_max,
                lambda: i.lambda,
            };
            (layer.to_string(), out)
        })
        .collect()
}

/// What the host records beside the manifold (layer keys as strings).
#[derive(Serialize)]
struct Provenance {
    effective_fit_mode: String,
    node_spread: BTreeMap<String, f64>,
    rbf_smoothing: BTreeMap<String, RbfOut>,
    sigma_field: BTreeMap<String, SigmaOut>,
    topology_winner: Option<String>,
    topology_candidates: Option<Vec<CandidateOut>>,
    diagnostics: Option<DiagnosticsOut>,
    spectral_knobs: Option<(usize, f64)>,
}

impl Provenance {
    fn of(fit: &FitResult) -> Self {
        Self {
            effective_fit_mode: fit.effective_fit_mode.clone(),
            node_spread: fit
                .node_spread
                .iter()
                .map(|(layer, v)| (layer.to_string(), *v))
                .collect(),
            rbf_smoothing: fit
                .rbf_smoothing
                .iter()
                .map(|(layer, i)| {
                    let out = RbfOut {
                        lambda: i.lambda,
                        edf: i.edf,
                        gcv: i.gcv,
                    };
                    (layer.to_string(), out)
                })
                .collect(),
            sigma_field: sigma_out(&fit.sigma_field),
            topology_winner: fit.topology.as_ref().map(|t| t.winner_name.clone()),
            topology_candidates: fit
                .topology
                .as_ref()
                .map(|t| t.candidates.iter().map(CandidateOut::of).collect()),
            diagnostics: fit.diagnostics.as_ref().map(DiagnosticsOut::of),
            spectral_knobs: fit.spectral_knobs,
        }
    }
}

// ------------------------------------------------------------- manifold ---

fn f32_array(values: &[f64]) -> JsValue {
    let narrowed: Vec<f32> = values.iter().map(|v| *v as f32).collect();
    Float32Array::from(narrowed.as_slice()).into()
}

fn optional(matrix: Option<&Matrix>) -> JsValue {
    matrix.map_or(JsValue::NULL, |m| f32_array(&m.data))
}

/// A manifold held in wasm memory: fitted here (with its provenance, and
/// the σ-field stage a curved fit leaves pending when `fitGeometry` had no
/// rows) or built from a store's parts.
#[wasm_bindgen(js_name = Manifold)]
pub struct JsManifold {
    pub(crate) manifold: Arc<Manifold>,
    provenance: Option<Provenance>,
    sigma: Option<SigmaStage>,
}

impl JsManifold {
    fn manifold(&self) -> &Manifold {
        &self.manifold
    }
}

/// A matrix field of a parts object, or `None` when it is absent or null.
fn optional_rows(parts: &JsValue, key: &str) -> JsResult<Option<Matrix>> {
    optional_field(parts, key)?
        .map(|value| rows(&value, key))
        .transpose()
}

fn subspace_of(parts: &JsValue) -> JsResult<Subspace> {
    let surface = match (
        optional_rows(parts, "node_params")?,
        optional_rows(parts, "rbf_weights")?,
        optional_rows(parts, "poly_coeffs")?,
    ) {
        (Some(node_params), Some(rbf_weights), Some(poly_coeffs)) => Some(CurvedSurface {
            node_params,
            rbf_weights,
            poly_coeffs,
            sigma_rbf_weights: optional_rows(parts, "sigma_rbf_weights")?,
            sigma_poly_coeffs: optional_rows(parts, "sigma_poly_coeffs")?,
        }),
        (None, None, None) => None,
        _ => {
            return Err(type_error(
                "node_params, rbf_weights and poly_coeffs must be all set or all null",
            ));
        }
    };
    Ok(Subspace {
        mean: vector(&field(parts, "mean")?, "mean")?,
        basis: rows(&field(parts, "basis")?, "basis")?,
        read: rows(&field(parts, "read")?, "read")?,
        surface,
        coord_offset: vector(&field(parts, "coord_offset")?, "coord_offset")?,
        coord_scale: vector(&field(parts, "coord_scale")?, "coord_scale")?,
        node_coords: optional_rows(parts, "node_coords")?,
        affine_map: optional_rows(parts, "affine_map")?,
    })
}

#[wasm_bindgen(js_class = Manifold)]
impl JsManifold {
    /// A stored manifold from its parts (`drowse._core.Manifold(...)`'s
    /// arguments); its `provenance` is `null`.
    #[wasm_bindgen(js_name = fromParts)]
    pub fn from_parts(
        #[wasm_bindgen(unchecked_param_type = "ManifoldParts")] parts: JsValue,
    ) -> JsResult<JsManifold> {
        let node_labels = string_list(&field(&parts, "node_labels")?, "node_labels")?;
        let k = node_labels.len();
        let labels_of = |key: &str| -> JsResult<Vec<Option<String>>> {
            match optional_field(&parts, key)? {
                None => Ok(vec![None; k]),
                Some(value) => from_js(value, key),
            }
        };
        let feature_space = match optional_field(&parts, "feature_space")? {
            None => "raw".to_owned(),
            Some(value) => value
                .as_string()
                .ok_or_else(|| type_error("feature_space must be a string"))?,
        };
        let manifold = Manifold {
            name: field(&parts, "name")?
                .as_string()
                .ok_or_else(|| type_error("name must be a string"))?,
            domain: core(validate_domain_spec(&spec_of(&field(&parts, "domain")?)?))?,
            node_coords: rows(&field(&parts, "node_coords")?, "node_coords")?,
            layers: layer_map(&field(&parts, "layers")?, "layers", subspace_of)?,
            feature_space,
            node_roles: labels_of("node_roles")?,
            node_kinds: labels_of("node_kinds")?,
            node_labels,
            shares: match optional_field(&parts, "shares")? {
                None => BTreeMap::new(),
                Some(value) => layer_map(&value, "shares", |v| {
                    v.as_f64()
                        .ok_or_else(|| type_error("shares must be numbers"))
                })?,
            },
            origins: match optional_field(&parts, "origins")? {
                None => BTreeMap::new(),
                Some(value) => layer_map(&value, "origins", |v| vector(v, "origins"))?,
            },
        };
        Ok(JsManifold {
            manifold: Arc::new(manifold),
            provenance: None,
            sigma: None,
        })
    }

    /// A second handle on the same manifold ([`crate::share`]).
    #[wasm_bindgen(js_name = __share, skip_typescript)]
    pub fn share_handle(&self) -> JsManifold {
        JsManifold {
            manifold: self.manifold.clone(),
            provenance: None,
            sigma: None,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn name(&self) -> String {
        self.manifold().name.clone()
    }

    #[wasm_bindgen(getter, js_name = featureSpace)]
    pub fn feature_space(&self) -> String {
        self.manifold().feature_space.clone()
    }

    #[wasm_bindgen(getter, js_name = nodeLabels)]
    pub fn node_labels(&self) -> Vec<String> {
        self.manifold().node_labels.clone()
    }

    /// The domain spec, as `manifold.json` stores it.
    #[wasm_bindgen(getter, unchecked_return_type = "object")]
    pub fn domain(&self) -> JsValue {
        spec_out(&self.manifold().domain.to_spec())
    }

    /// Authoring coordinates, `nodeCount × coordDim`.
    #[wasm_bindgen(js_name = nodeCoords)]
    pub fn node_coords(&self) -> Float32Array {
        f32_array(&self.manifold().node_coords.data).into()
    }

    #[wasm_bindgen(getter, js_name = coordDim)]
    pub fn coord_dim(&self) -> usize {
        self.manifold().node_coords.cols
    }

    /// The fitted layers, ascending.
    pub fn layers(&self) -> Vec<u32> {
        self.manifold()
            .layers
            .keys()
            .map(|layer| *layer as u32)
            .collect()
    }

    /// The layer's Mahalanobis share of node variance.
    pub fn share(&self, layer: u32) -> Option<f64> {
        self.manifold().shares.get(&layer_index(layer)).copied()
    }

    /// A curved layer's neutral foot in authoring coordinates.
    pub fn origin(&self, layer: u32) -> Option<Vec<f32>> {
        let origin = self.manifold().origins.get(&layer_index(layer))?;
        Some(origin.iter().map(|v| *v as f32).collect())
    }

    /// One layer's stored arrays.
    #[wasm_bindgen(unchecked_return_type = "ManifoldLayer")]
    pub fn layer(&self, layer: u32) -> JsResult<JsValue> {
        let sub: &Subspace = self
            .manifold()
            .layers
            .get(&layer_index(layer))
            .ok_or_else(|| value_error(format!("layer {layer} is not fitted")))?;
        let out = Object::new();
        put(&out, "rank", &JsValue::from_f64(sub.basis.rows as f64));
        put(&out, "dim", &JsValue::from_f64(sub.basis.cols as f64));
        put(&out, "mean", &f32_array(&sub.mean));
        put(&out, "basis", &f32_array(&sub.basis.data));
        put(&out, "read", &f32_array(&sub.read.data));
        put(&out, "coord_offset", &f32_array(&sub.coord_offset));
        put(&out, "coord_scale", &f32_array(&sub.coord_scale));
        let surface = sub.surface.as_ref();
        let nodes = surface.map_or(JsValue::NULL, |s| {
            JsValue::from_f64(s.node_params.rows as f64)
        });
        put(&out, "node_count", &nodes);
        put(
            &out,
            "node_params",
            &optional(surface.map(|s| &s.node_params)),
        );
        put(
            &out,
            "rbf_weights",
            &optional(surface.map(|s| &s.rbf_weights)),
        );
        put(
            &out,
            "poly_coeffs",
            &optional(surface.map(|s| &s.poly_coeffs)),
        );
        put(
            &out,
            "sigma_rbf_weights",
            &optional(surface.and_then(|s| s.sigma_rbf_weights.as_ref())),
        );
        put(
            &out,
            "sigma_poly_coeffs",
            &optional(surface.and_then(|s| s.sigma_poly_coeffs.as_ref())),
        );
        put(&out, "node_coords", &optional(sub.node_coords.as_ref()));
        put(&out, "affine_map", &optional(sub.affine_map.as_ref()));
        Ok(out.into())
    }

    /// The fit's provenance: `effective_fit_mode`, `node_spread`,
    /// `rbf_smoothing`, `sigma_field`, `topology_winner`,
    /// `topology_candidates`, `diagnostics`, `spectral_knobs`; `null` for a
    /// manifold built from parts.
    #[wasm_bindgen(getter, unchecked_return_type = "object | null")]
    pub fn provenance(&self) -> JsResult<JsValue> {
        match &self.provenance {
            Some(provenance) => to_js(provenance),
            None => Ok(JsValue::NULL),
        }
    }

    /// The layers whose σ-field is pending, ascending: a curved fit run
    /// without rows. Empty once [`fitSigmaField`](Self::fit_sigma_field)
    /// has run, and for flat and monopolar fits.
    #[wasm_bindgen(js_name = sigmaLayers)]
    pub fn sigma_layers(&self) -> Vec<u32> {
        self.sigma.as_ref().map_or_else(Vec::new, |stage| {
            stage.layers().iter().map(|layer| *layer as u32).collect()
        })
    }

    /// The accumulator of one fitted layer's per-node reduced covariances,
    /// for its rows grouped node by node (`nodeSizes`, in node order): append
    /// the layer's rows in order (`append(rows, startRow, count)`), then pass
    /// its `finalize()` to `fitSigmaField`. The rows path in drowse-core
    /// builds the same one.
    #[wasm_bindgen(js_name = covarianceAccumulator)]
    pub fn covariance_accumulator(
        &self,
        layer: u32,
        node_sizes: Vec<u32>,
    ) -> JsResult<GroupedReducedCovarianceAccumulator> {
        let sizes: Vec<usize> = node_sizes.into_iter().map(|n| n as usize).collect();
        Ok(GroupedReducedCovarianceAccumulator(core(
            pipeline::covariance_accumulator(&self.manifold, layer_index(layer), &sizes),
        )?))
    }

    /// The σ-field stage from every pending layer's finalized covariances
    /// (`Map<layer, Float64Array>`, `nodes × R × R`). Runs once.
    #[wasm_bindgen(js_name = fitSigmaField)]
    pub fn fit_sigma_field(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Map<number, Float64Array>")] covariances: Map,
    ) -> JsResult<()> {
        let stage = self
            .sigma
            .take()
            .ok_or_else(|| value_error("this manifold has no pending σ-field"))?;
        let mut by_layer = BTreeMap::new();
        for entry in covariances.entries() {
            let pair: Array = entry?.unchecked_into();
            let layer = pair
                .get(0)
                .as_f64()
                .filter(|value| value.fract() == 0.0 && *value >= 0.0)
                .ok_or_else(|| type_error("covariance keys must be layer indices"))?;
            let flat: Float64Array = pair
                .get(1)
                .dyn_into()
                .map_err(|_| type_error("covariances must be Float64Arrays"))?;
            let layer = layer as usize;
            let rank = self
                .manifold
                .layers
                .get(&layer)
                .ok_or_else(|| value_error(format!("layer {layer} is not fitted")))?
                .rank();
            let flat = flat.to_vec();
            if rank == 0 || !flat.len().is_multiple_of(rank * rank) {
                return Err(value_error(format!(
                    "layer {layer}: {} covariance values do not split into {rank} × {rank} blocks",
                    flat.len()
                )));
            }
            by_layer.insert(layer, covariances_of(&flat, rank));
        }
        // Composers and probes built from this manifold keep the one they
        // were built from: a shared manifold is copied before the σ-field
        // lands in it.
        let manifold = Arc::make_mut(&mut self.manifold);
        match core(pipeline::fit_sigma(manifold, stage.clone(), &by_layer)) {
            Ok(field) => {
                if let Some(provenance) = &mut self.provenance {
                    provenance.sigma_field = sigma_out(&field);
                }
                Ok(())
            }
            Err(error) => {
                // A failed stage stays pending, so the host can report and retry.
                self.sigma = Some(stage);
                Err(error)
            }
        }
    }
}

/// The fixture set's hash (`crates/drowse-core/tests/fit_hash.txt`): CI
/// compares it with the native build's to prove the fit math is bit-identical.
#[wasm_bindgen(js_name = fitFixtureHash)]
pub fn fit_fixture_hash() -> JsResult<String> {
    core(fixture_hash())
}
