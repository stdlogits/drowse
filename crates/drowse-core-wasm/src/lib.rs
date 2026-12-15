//! drowse-core's browser binding. `scripts/build_core_wasm.sh` builds it with
//! wasm-bindgen into the committed `dist/` that drowse.ai imports as
//! `@stdlogits/drowse/core`.
//!
//! The surface is the one `drowse._core` gives Python, in camelCase, over
//! plain JSON-compatible values (objects and arrays, never `Map`) and typed
//! arrays. Field names inside those values are Python's, so a term part here
//! is exactly what `POST .../steering/validate` answers. A steering is
//! `{terms: [{key, term: {kind, …}}], control}`; `parseExpr` returns one and
//! `formatExpr` / `termParts` take one back, signed zeros included. Installed
//! manifolds arrive as a resolution, `{namespace?, profileNames?,
//! manifolds?: [{namespace, name, fitMode, labels}]}`.
//!
//! The fit surface is in `fit.rs`: `WhitenerFit` / `Whitener`, `FitInputs`,
//! `fitGeometry` and the `Manifold` handle (also built from a store's parts,
//! `Manifold.fromParts`), over typed arrays with the whitener and manifold
//! kept in wasm memory, plus `fitFixtureHash`, the bit-identity check CI
//! compares with the native build. `kernel.rs` keeps the two fitting-wasm
//! exports drowse.ai still calls under their old names, `groupRowMeans` and
//! `fitMahalanobisWhitener`.
//!
//! The runtime surface drives melatonin: `compose.rs` holds the `Composer`,
//! the `Program` it finishes into (`frame`, `toMelatoninWire`, `packCurved`)
//! and the compose functions; `melatonin.rs` the `MelatoninWire` (`json`,
//! `buffers`, `mask`, `reads`, `state`); `reads.rs` the `GeometryProbe` and
//! `UnitGate` that score gates from a readback, gate keys, reading scales
//! and the lens weights. `values.rs` says how vectors, matrices and
//! per-layer maps cross. `crates/drowse-core-wasm/tests/melatonin_wire.mjs`
//! pins the wire, frames and masks to the Python binding's.
//!
//! The prompt renderer is `prompt.rs`: `renderPrompt(grammar, scene)` and
//! `renderMarkers(scene)` return the segments a tokenizer encodes, over the
//! grammars `builtinGrammar(name)` returns (or any `TurnGrammar.to_json()`
//! Python's template autopsy writes), with `seatStopStrings`,
//! `validateRole` and `renderRoleLabel`.
//!
//! A fit's capture identity is `capture.rs`: `captureRenderSha256`,
//! `captureSha256`, `baselinePromptsSha256` and `captureVersion()`, the
//! digests a fitted sidecar records, computed as Python computes them.
//!
//! A failure throws an `Error` whose `name` is the Python class
//! (`SteeringExprError`, `LayerSelectorError`, `UnitRefError`,
//! `SelectorError`, `AmbiguousSelectorError`, `MergeError`, `RequestError`,
//! the fit errors `ManifoldSpecError`, `PoisednessError`, `WhitenerError`,
//! `AlignmentError`, and the runtime's `SteeringCompositionError`,
//! `UnexecutableProgramError`, the renderer's `SceneRenderError`,
//! `SceneThinkingUnsupportedError` and `InvalidRoleError`, ...), whose `message` is Python's
//! `str(error)` and which carries `kind` and, where Python has one, `col` (a
//! code-point column). A malformed argument throws a `TypeError`.

#![forbid(unsafe_code)]

mod capture;
mod compose;
mod fit;
mod kernel;
mod melatonin;
mod prompt;
mod reads;
mod replay;
mod values;

use std::collections::HashSet;

use drowse_core::bake::merge_terms;
use drowse_core::grammar;
use drowse_core::ir::{self, LayerScope, Steering};
use drowse_core::layers::{self, SelectorArg};
use drowse_core::naming;
use drowse_core::selectors::{self, ManifoldEntry, SelectorIndex, StaticAtoms};
use drowse_core::{CoreError, ErrorKind};
use js_sys::{Function, Reflect};
use serde::{Deserialize, Serialize};
use wasm_bindgen::JsCast;
use wasm_bindgen::convert::TryFromJsValue;
use wasm_bindgen::prelude::*;

pub use drowse_core as core;

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &'static str = r#"
/** A probe gate: fire while `probe <op> threshold` held after the last forward. */
export interface ProbeGate { probe: string; op: ">" | ">=" | "<" | "<="; threshold: number }
/** When a term fires (Python's `Trigger`); a missing field is `@both`'s. */
export interface Control {
  prompt: boolean; generated: boolean; thinking: boolean; response: boolean;
  first_n: number | null; after_n: number | null; gate: ProbeGate | null;
}
/** Every fitted layer (`null`), the workspace band, or exactly these indices. */
export type LayerScope = readonly number[] | "workspace" | null;
/** Authoring coordinates or a node label. */
export type Position = readonly number[] | string;
export type Term =
  | { kind: "vector"; coeff: number; control: Control | null }
  | { kind: "projected"; coeff: number; control: Control; operator: "~" | "|"; base: string; onto: string; layers: LayerScope }
  | { kind: "ablation"; coeff: number; control: Control; target: string; layers: LayerScope }
  | { kind: "unit_ablation"; unit: string; coeff: number; control: Control }
  | { kind: "manifold"; along: number; onto: number; control: Control; manifold: string; position: Position; layers: LayerScope };
/** A steering: its terms in order, keyed by registry key; `control` is what a
 *  vector term with `control: null` fires under. */
export interface Steering { terms: { key: string; term: Term }[]; control: Control }
/** One term as `POST .../steering/validate` answers it. */
export interface TermPart {
  text: string; op: "push" | "ablate" | "project" | "position"; target: string;
  coeff: number; onto: number; position: Position | null; layers: LayerScope;
  trigger: string | null; phase: "both" | "before" | "response" | "after" | "thinking" | null;
  first_n: number | null; after_n: number | null; gate: ProbeGate | null;
  projection: { base: string; operator: "~" | "|"; onto: string } | null;
}
/** One installed manifold, as bare-atom resolution reads it. */
export interface ManifoldEntry { namespace: string; name: string; fitMode?: string; labels?: string[] }
/** What bare atoms resolve against; `typedNamespace` and `variant` are for `resolveBareAtom`. */
export interface Resolution {
  namespace?: string | null; profileNames?: string[]; manifolds?: ManifoldEntry[];
  typedNamespace?: string | null; variant?: string | null;
}
export type BareAtom =
  | { kind: "label"; namespace: string; manifold_name: string; label: string }
  | { kind: "name"; namespace: string; manifold_name: string; pole_label: string }
  | { kind: "pole"; canonical: string; variant: string };
export interface MergeTerm { namespace: string; name: string; variant: string; coeff: number }
export interface UnitRef { namespace: string; layer: number; index: number; name: string; qualified: string }
export type LayerSelector = readonly number[] | string | null;
export interface Constants {
  DEFAULT_COEFF: number; DEFAULT_ABLATION_COEFF: number; MANIFOLD_COMPOSE_MSG: string;
  UNIT_NAMESPACES: string[]; RESERVED_NAMESPACES: string[]; SAMPLE_COUNT: number; MAX_LAYER: number;
  PROGRAM_FORMAT: number; PROGRAM_JSON_VERSION: number; HOOK_WIRE_FORMAT: number;
  SUBSPACE_GAIN: number; MANIFOLD_ALONG_GAIN: number;
  MANIFOLD_ONTO_GAIN: number; CURVED_ORTHO_TOL: number; NORM_CAP: number;
  DEFAULT_NEAREST_TOP_N: number; NEUTRAL_LABEL: string; SCALE_FLOOR_SHARE: number;
  UNIT_SCALE_FLOOR: number; DEFAULT_BAND_LO: number; DEFAULT_BAND_HI: number;
  ACTIVITY_STATE_SLOT: string; REPLAY_MAX_HEAD_DIM: number;
}
/** A per-layer map: a `Map` or an object keyed by layer. */
export type LayerMap<T> = Map<number, T> | Record<number, T>;
/** Per-layer vectors (`{layer: D values}`), any typed array or number array. */
export type LayerVectors = LayerMap<ArrayLike<number>>;
/** A matrix as its rows. */
export type Rows = ArrayLike<number>[];
/** Per-layer row stacks; a vector is one row. */
export type LayerRows = LayerMap<ArrayLike<number> | Rows>;
"#;

type JsResult<T> = Result<T, JsValue>;

fn class_name(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::SteeringExpr => "SteeringExprError",
        ErrorKind::LayerSelector => "LayerSelectorError",
        ErrorKind::Request => "RequestError",
        ErrorKind::UnitRef => "UnitRefError",
        ErrorKind::Selector => "SelectorError",
        ErrorKind::AmbiguousSelector => "AmbiguousSelectorError",
        ErrorKind::Merge => "MergeError",
        ErrorKind::Host => "Error",
        ErrorKind::Value => "ValueError",
        ErrorKind::ManifoldSpec => "ManifoldSpecError",
        ErrorKind::Poisedness => "PoisednessError",
        ErrorKind::Whitener => "WhitenerError",
        ErrorKind::Alignment => "AlignmentError",
        ErrorKind::Profile => "ProfileError",
        ErrorKind::SteeringComposition => "SteeringCompositionError",
        ErrorKind::ManifoldArity => "ManifoldArityError",
        ErrorKind::OverlappingManifold => "OverlappingManifoldError",
        ErrorKind::UnknownManifoldLabel => "UnknownManifoldLabelError",
        ErrorKind::Runtime => "RuntimeError",
        ErrorKind::UnsupportedProbeChannel => "UnsupportedProbeChannelError",
        ErrorKind::Unexecutable => "UnexecutableProgramError",
        ErrorKind::SceneRender => "SceneRenderError",
        ErrorKind::SceneThinkingUnsupported => "SceneThinkingUnsupportedError",
        ErrorKind::InvalidRole => "InvalidRoleError",
    }
}

fn kind_name(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::SteeringExpr => "steering_expr",
        ErrorKind::LayerSelector => "layer_selector",
        ErrorKind::Request => "request",
        ErrorKind::UnitRef => "unit_ref",
        ErrorKind::Selector => "selector",
        ErrorKind::AmbiguousSelector => "ambiguous_selector",
        ErrorKind::Merge => "merge",
        ErrorKind::Host => "host",
        ErrorKind::Value => "value",
        ErrorKind::ManifoldSpec => "manifold_spec",
        ErrorKind::Poisedness => "poisedness",
        ErrorKind::Whitener => "whitener",
        ErrorKind::Alignment => "alignment",
        ErrorKind::Profile => "profile",
        ErrorKind::SteeringComposition => "steering_composition",
        ErrorKind::ManifoldArity => "manifold_arity",
        ErrorKind::OverlappingManifold => "overlapping_manifold",
        ErrorKind::UnknownManifoldLabel => "unknown_manifold_label",
        ErrorKind::Runtime => "runtime",
        ErrorKind::UnsupportedProbeChannel => "unsupported_probe_channel",
        ErrorKind::Unexecutable => "unexecutable",
        ErrorKind::SceneRender => "scene_render",
        ErrorKind::SceneThinkingUnsupported => "scene_thinking_unsupported",
        ErrorKind::InvalidRole => "invalid_role",
    }
}

fn set(target: &JsValue, key: &str, value: &JsValue) {
    // Setting a property on a fresh Error object cannot fail.
    let _ = js_sys::Reflect::set(target, &JsValue::from_str(key), value);
}

pub(crate) fn core_error(error: CoreError) -> JsValue {
    let js = js_sys::Error::new(&error.to_string());
    js.set_name(class_name(error.kind));
    let value = JsValue::from(js);
    set(&value, "kind", &JsValue::from_str(kind_name(error.kind)));
    if let Some(col) = error.col {
        set(&value, "col", &JsValue::from_f64(col as f64));
    }
    value
}

pub(crate) fn type_error(message: impl std::fmt::Display) -> JsValue {
    JsValue::from(js_sys::TypeError::new(&message.to_string()))
}

/// An owned second handle on the `Whitener` or `Manifold` that `value` is,
/// leaving `value` usable: its hidden `__share()` returns a new handle on
/// the same shared data, which this takes. (wasm-bindgen cannot borrow an
/// exported struct inside an `Option` or a plain object, and taking one by
/// value would detach the caller's handle.)
pub(crate) fn share<T: TryFromJsValue>(value: &JsValue, what: &str) -> JsResult<T> {
    let wrong = || type_error(format!("expected a {what}"));
    let method = Reflect::get(value, &JsValue::from_str("__share"))
        .ok()
        .and_then(|m| m.dyn_into::<Function>().ok())
        .ok_or_else(wrong)?;
    let handle = method.call0(value)?;
    T::try_from_js_value(handle).map_err(|_| wrong())
}

fn core<T>(result: drowse_core::Result<T>) -> JsResult<T> {
    result.map_err(core_error)
}

/// A frame from JS: one fire code per control (`0` off, `1` every row, `2`
/// the last row; `Program.frame` gives them, and booleans read as off /
/// every row).
fn frame_in(frame: &[u8]) -> JsResult<Vec<drowse_core::program::Fire>> {
    frame
        .iter()
        .map(|&code| {
            drowse_core::program::Fire::from_code(code)
                .ok_or_else(|| type_error(format!("fire code {code} is not 0, 1 or 2")))
        })
        .collect()
}

fn to_js<T: Serialize + ?Sized>(value: &T) -> JsResult<JsValue> {
    value
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(type_error)
}

fn from_js<T: for<'de> Deserialize<'de>>(value: JsValue, what: &str) -> JsResult<T> {
    serde_wasm_bindgen::from_value(value).map_err(|e| type_error(format!("{what}: {e}")))
}

/// What a parse resolves bare atoms against: the default namespace, the
/// session's in-memory profiles and the installed manifolds.
#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct Resolution {
    namespace: Option<String>,
    profile_names: Vec<String>,
    manifolds: Vec<ManifoldEntry>,
    typed_namespace: Option<String>,
    variant: Option<String>,
}

fn read_resolution(value: Option<JsValue>) -> JsResult<Resolution> {
    match value {
        Some(value) if !value.is_null() && !value.is_undefined() => from_js(value, "resolution"),
        _ => Ok(Resolution::default()),
    }
}

fn atoms(resolution: &Resolution) -> StaticAtoms {
    StaticAtoms {
        index: SelectorIndex::new(resolution.manifolds.clone()),
        profile_names: resolution
            .profile_names
            .iter()
            .cloned()
            .collect::<HashSet<_>>(),
    }
}

// -------------------------------------------------------------- grammar ---

/// Parse an expression into its steering IR.
#[wasm_bindgen(js_name = parseExpr, unchecked_return_type = "Steering")]
pub fn parse_expr(
    text: &str,
    #[wasm_bindgen(unchecked_param_type = "Resolution | null")] resolution: Option<JsValue>,
) -> JsResult<JsValue> {
    let res = read_resolution(resolution)?;
    let steering = core(grammar::parse_expr(
        text,
        res.namespace.as_deref(),
        &mut atoms(&res),
    ))?;
    to_js(&steering)
}

/// The canonical text of a steering IR.
#[wasm_bindgen(js_name = formatExpr)]
pub fn format_expr(
    #[wasm_bindgen(unchecked_param_type = "Steering")] steering: JsValue,
) -> JsResult<String> {
    let steering: Steering = from_js(steering, "steering")?;
    core(grammar::format_expr(&steering))
}

/// Every term of a steering IR as its validate part, in order.
#[wasm_bindgen(js_name = termParts, unchecked_return_type = "TermPart[]")]
pub fn term_parts(
    #[wasm_bindgen(unchecked_param_type = "Steering")] steering: JsValue,
) -> JsResult<JsValue> {
    let steering: Steering = from_js(steering, "steering")?;
    to_js(&core(grammar::term_parts(&steering))?)
}

/// `[namespace | null, concept, variant]` of every concept atom, as typed.
#[wasm_bindgen(
    js_name = referencedSelectors,
    unchecked_return_type = "[string | null, string, string][]"
)]
pub fn referenced_selectors(text: &str) -> JsResult<JsValue> {
    to_js(&core(grammar::referenced_selectors(text))?)
}

/// The offline merge subset: `{namespace, name, variant, coeff}` per term.
#[wasm_bindgen(js_name = mergeTerms, unchecked_return_type = "MergeTerm[]")]
pub fn merge_terms_js(expression: &str) -> JsResult<JsValue> {
    to_js(&core(merge_terms(expression))?)
}

/// `[bareKey, scope]` of a registry key; a scope is `null`, `"workspace"`
/// or a sorted index list.
#[wasm_bindgen(js_name = splitLayerClause, unchecked_return_type = "[string, LayerScope]")]
pub fn split_layer_clause(key: &str) -> JsResult<JsValue> {
    let (bare, scope) = core(ir::split_layer_clause(key))?;
    to_js(&(bare, scope))
}

/// The canonical `{…}` clause of a scope (`""` for `null`).
#[wasm_bindgen(js_name = formatLayerClause)]
pub fn format_layer_clause(
    #[wasm_bindgen(unchecked_param_type = "LayerScope")] scope: Option<JsValue>,
) -> JsResult<String> {
    let scope: LayerScope = match scope {
        Some(scope) if !scope.is_undefined() => from_js(scope, "layer scope")?,
        _ => LayerScope::Fitted,
    };
    Ok(scope.clause())
}

// --------------------------------------------------------------- layers ---

/// A layer-selector text as an index list, `"all"`, `"workspace"`,
/// `"sample"` or `null` (blank).
#[wasm_bindgen(
    js_name = parseLayerSelector,
    unchecked_return_type = "number[] | \"all\" | \"workspace\" | \"sample\" | null"
)]
pub fn parse_layer_selector(text: Option<String>, allow_sample: Option<bool>) -> JsResult<JsValue> {
    let parsed = core(layers::parse_layer_selector(
        text.as_deref().unwrap_or(""),
        allow_sample.unwrap_or(true),
    ))?;
    to_js(&parsed.map(|selection| match selection {
        layers::LayerSelection::All => SelectionWire::Mode("all"),
        layers::LayerSelection::Workspace => SelectionWire::Mode("workspace"),
        layers::LayerSelection::Sample => SelectionWire::Mode("sample"),
        layers::LayerSelection::Indices(indices) => SelectionWire::Indices(indices),
    }))
}

#[derive(Serialize)]
#[serde(untagged)]
enum SelectionWire {
    Mode(&'static str),
    Indices(Vec<u32>),
}

#[wasm_bindgen(js_name = formatLayerIndices)]
pub fn format_layer_indices(indices: Vec<f64>) -> JsResult<String> {
    Ok(layers::format_layer_indices(integers(&indices)?))
}

#[wasm_bindgen(js_name = workspaceLayerIndices, unchecked_return_type = "number[]")]
pub fn workspace_layer_indices(candidates: Vec<f64>, n_layers: f64) -> JsResult<JsValue> {
    to_js(&layers::workspace_layer_indices(
        &integers(&candidates)?,
        integer(n_layers)?,
    ))
}

fn integer(x: f64) -> JsResult<i64> {
    if x.fract() == 0.0 && x.abs() <= 9_007_199_254_740_991.0 {
        Ok(x as i64)
    } else {
        Err(type_error(format!("{x} is not an integer")))
    }
}

fn integers(xs: &[f64]) -> JsResult<Vec<i64>> {
    xs.iter().map(|&x| integer(x)).collect()
}

/// `null`, a mode name or an index list, as Python's `LayerSelector`.
fn read_selector(value: &JsValue) -> JsResult<(Option<String>, Option<Vec<i64>>)> {
    if value.is_null() || value.is_undefined() {
        Ok((None, None))
    } else if let Some(text) = value.as_string() {
        Ok((Some(text), None))
    } else {
        let list: Vec<f64> = from_js(value.clone(), "layer selector")?;
        Ok((None, Some(integers(&list)?)))
    }
}

fn with_selector<T>(
    value: &JsValue,
    run: impl FnOnce(&SelectorArg) -> drowse_core::Result<T>,
) -> JsResult<T> {
    let (mode, list) = read_selector(value)?;
    let arg = match (&mode, list) {
        (Some(mode), _) => SelectorArg::Mode(mode),
        (None, Some(list)) => SelectorArg::List(list),
        (None, None) => SelectorArg::None,
    };
    core(run(&arg))
}

#[wasm_bindgen(js_name = resolveLayerSelector, unchecked_return_type = "number[]")]
pub fn resolve_layer_selector(
    #[wasm_bindgen(unchecked_param_type = "LayerSelector")] selector: JsValue,
    available: Vec<f64>,
    n_layers: f64,
    allow_sample: Option<bool>,
) -> JsResult<JsValue> {
    let available = integers(&available)?;
    let n_layers = integer(n_layers)?;
    to_js(&with_selector(&selector, |arg| {
        layers::resolve_layer_selector(arg, &available, n_layers, allow_sample.unwrap_or(true))
    })?)
}

#[wasm_bindgen(js_name = resolveModelLayers, unchecked_return_type = "number[]")]
pub fn resolve_model_layers(
    #[wasm_bindgen(unchecked_param_type = "LayerSelector")] selector: JsValue,
    n_layers: f64,
) -> JsResult<JsValue> {
    let n_layers = integer(n_layers)?;
    to_js(&with_selector(&selector, |arg| {
        layers::resolve_model_layers(arg, n_layers)
    })?)
}

// --------------------------------------------------------------- naming ---

#[wasm_bindgen]
pub fn slug(text: &str) -> String {
    naming::slug(text)
}

#[wasm_bindgen(js_name = canonicalConceptName)]
pub fn canonical_concept_name(concept: &str, baseline: Option<String>) -> String {
    naming::canonical_concept_name(concept, baseline.as_deref())
}

#[derive(Serialize)]
struct UnitWire {
    namespace: &'static str,
    layer: u32,
    index: u32,
    name: String,
    qualified: String,
}

/// `{namespace, layer, index, name, qualified}` of a unit name
/// (`neuron`, `l8N0344` is `neuron/L8n344`).
#[wasm_bindgen(js_name = parseUnitRef, unchecked_return_type = "UnitRef")]
pub fn parse_unit_ref(namespace: &str, text: &str) -> JsResult<JsValue> {
    let unit = core(naming::parse_unit_ref(namespace, text))?;
    to_js(&UnitWire {
        namespace: unit.kind.namespace(),
        layer: unit.layer,
        index: unit.index,
        name: unit.to_string(),
        qualified: unit.qualified(),
    })
}

// ------------------------------------------------------------ selectors ---

/// `[canonical, variant]` of a concept reference.
#[wasm_bindgen(js_name = canonicalizeAtom, unchecked_return_type = "[string, string]")]
pub fn canonicalize_atom(raw: &str) -> JsResult<JsValue> {
    to_js(&core(selectors::canonicalize_atom(raw))?)
}

/// The bare-atom ladder: `{kind: "label", namespace, manifold_name, label}`,
/// `{kind: "name", namespace, manifold_name, pole_label}` or
/// `{kind: "pole", canonical, variant}`. The resolution may also carry
/// `typedNamespace` and `variant` (default `"raw"`).
#[wasm_bindgen(js_name = resolveBareAtom, unchecked_return_type = "BareAtom")]
pub fn resolve_bare_atom(
    concept: &str,
    #[wasm_bindgen(unchecked_param_type = "Resolution | null")] resolution: Option<JsValue>,
) -> JsResult<JsValue> {
    let res = read_resolution(resolution)?;
    let hit = core(selectors::resolve_bare_atom(
        &mut atoms(&res),
        concept,
        res.namespace.as_deref(),
        res.typed_namespace.as_deref(),
        res.variant.as_deref().unwrap_or("raw"),
    ))?;
    to_js(&hit)
}

// ------------------------------------------------------------ constants ---

#[derive(Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
struct Constants {
    default_coeff: f64,
    default_ablation_coeff: f64,
    manifold_compose_msg: &'static str,
    unit_namespaces: &'static [&'static str],
    reserved_namespaces: &'static [&'static str],
    sample_count: usize,
    max_layer: u32,
    program_format: u32,
    program_json_version: u32,
    hook_wire_format: u32,
    subspace_gain: f64,
    manifold_along_gain: f64,
    manifold_onto_gain: f64,
    curved_ortho_tol: f64,
    norm_cap: f64,
    default_nearest_top_n: i64,
    neutral_label: &'static str,
    scale_floor_share: f64,
    unit_scale_floor: f64,
    default_band_lo: f64,
    default_band_hi: f64,
    activity_state_slot: &'static str,
    replay_max_head_dim: u32,
}

/// The grammar's, composition's and the read side's constants, by their
/// Python names.
#[wasm_bindgen(unchecked_return_type = "Constants")]
pub fn constants() -> JsResult<JsValue> {
    use drowse_core::compose::lower as gains;
    use drowse_core::reads::geometry;
    to_js(&Constants {
        default_coeff: grammar::DEFAULT_COEFF,
        default_ablation_coeff: grammar::DEFAULT_ABLATION_COEFF,
        manifold_compose_msg: grammar::MANIFOLD_COMPOSE_MSG,
        unit_namespaces: &naming::UNIT_NAMESPACES,
        reserved_namespaces: &naming::RESERVED_NAMESPACES,
        sample_count: layers::SAMPLE_COUNT,
        max_layer: layers::MAX_LAYER,
        program_format: drowse_core::program::PROGRAM_FORMAT,
        program_json_version: drowse_core::program_json::PROGRAM_JSON_VERSION,
        hook_wire_format: drowse_core::melatonin::HOOK_WIRE_FORMAT,
        subspace_gain: gains::SUBSPACE_GAIN,
        manifold_along_gain: gains::MANIFOLD_ALONG_GAIN,
        manifold_onto_gain: gains::MANIFOLD_ONTO_GAIN,
        curved_ortho_tol: gains::CURVED_ORTHO_TOL,
        norm_cap: gains::NORM_CAP,
        default_nearest_top_n: geometry::DEFAULT_NEAREST_TOP_N,
        neutral_label: geometry::NEUTRAL_LABEL,
        scale_floor_share: drowse_core::reads::scales::SCALE_FLOOR_SHARE,
        unit_scale_floor: drowse_core::reads::UNIT_SCALE_FLOOR,
        default_band_lo: drowse_core::reads::lens::DEFAULT_BAND_LO,
        default_band_hi: drowse_core::reads::lens::DEFAULT_BAND_HI,
        activity_state_slot: drowse_core::replay::ACTIVITY_STATE_SLOT,
        replay_max_head_dim: drowse_core::replay::MAX_HEAD_DIM,
    })
}
