//! A program's melatonin wire for the browser: what `Program.toMelatoninWire`
//! returns, as `drowse._core.MelatoninWire` gives it to Python
//! (`crates/drowse-core-py/src/melatonin.rs`).
//!
//! drowse.ai's host loop prepares the wire once
//! (`prepareHooksFromWire(json, buffers)`; melatonin allocates the slots its
//! `state_slots` declares and zeroes them on `Session.reset`), and per
//! forward sets melatonin's active mask to
//! `mask(program.frame(...))`, runs the forward and scores the next
//! forward's gates from the readbacks `reads()` locates. Python's reference
//! loop is `drowse/generation/melatonin.py`.

use std::collections::BTreeMap;

use drowse_core::melatonin::{LayerSites, MelatoninSites, MelatoninWire, SparseDownRows};
use js_sys::{Array, Float32Array, Reflect};
use serde::Deserialize;
use wasm_bindgen::prelude::*;

use crate::values::{is_absent, known_keys, layer_map, vector};
use crate::{JsResult, core, from_js, to_js};

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &'static str = r#"
/** One layer's sites, from melatonin's `sites()`: one head's width in `attn.z` (0 without heads to
 *  tap), and whether a norm follows the mixer's output projection (`attn.proj`) or the MLP (`mlp.proj`). */
export interface LayerSites { headDim: number; attnProj?: boolean; mlpProj?: boolean }
/** The model melatonin runs, one entry per layer, and each residual-reading probe (geometry, lens,
 *  SAE) the generation serves with the layers it reads; any other read is unbound. */
export interface MelatoninSites { dModel: number; layers: LayerSites[]; residualProbes?: Record<string, number[]> }
/** The sparse neurons' down columns `melatoninDownNeeded` lists: `{layer: {neuron: D values}}`. */
export type SparseDown = LayerMap<LayerMap<ArrayLike<number>>>;
/** Where one of the program's reads lands in a forward's readback, by read tag. */
export type WireRead =
  | { kind: "unit"; unit: { kind: "neuron" | "head" | "attn" | "query" | "expert"; layer: number; index: number };
      tag: string; proj_tag: string | null }
  | { kind: "residual"; layers: [number, string][] }
  | { kind: "unbound" };
/** A state slot the wire declares in `state_slots` (melatonin allocates it zeroed; `Session.reset` zeroes it). */
export interface WireState { slot: string; len: number }
"#;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SitesIn {
    d_model: u32,
    layers: Vec<LayerSitesIn>,
    #[serde(default)]
    residual_probes: Option<BTreeMap<String, Vec<u32>>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LayerSitesIn {
    head_dim: u32,
    #[serde(default)]
    attn_proj: bool,
    #[serde(default)]
    mlp_proj: bool,
}

/// The emitter's view of a model; `nLayers` is `layers.length`.
pub(crate) fn sites_of(value: &JsValue) -> JsResult<MelatoninSites> {
    known_keys(
        value,
        &["dModel", "layers", "residualProbes"],
        "melatonin sites",
    )?;
    if let Ok(layers) = Reflect::get(value, &JsValue::from_str("layers"))
        && Array::is_array(&layers)
    {
        for layer in Array::from(&layers).iter() {
            known_keys(
                &layer,
                &["headDim", "attnProj", "mlpProj"],
                "melatonin sites layer",
            )?;
        }
    }
    let sites: SitesIn = from_js(value.clone(), "melatonin sites")?;
    Ok(MelatoninSites {
        n_layers: sites.layers.len() as u32,
        d_model: sites.d_model,
        layers: sites
            .layers
            .into_iter()
            .map(|l| LayerSites {
                head_dim: l.head_dim,
                attn_proj: l.attn_proj,
                mlp_proj: l.mlp_proj,
            })
            .collect(),
        residual_probes: sites.residual_probes.unwrap_or_default(),
    })
}

pub(crate) fn down_of(value: Option<JsValue>) -> JsResult<SparseDownRows> {
    let Some(value) = value.filter(|v| !is_absent(v)) else {
        return Ok(SparseDownRows::new());
    };
    let rows = layer_map(&value, "sparseDown", |columns| {
        layer_map(columns, "sparseDown", |column| {
            Ok(vector(column, "sparseDown")?
                .into_iter()
                .map(|v| v as f32)
                .collect::<Vec<f32>>())
        })
    })?;
    Ok(rows
        .into_iter()
        .map(|(layer, columns)| {
            let columns = columns
                .into_iter()
                .map(|(neuron, column)| (neuron as u32, column))
                .collect();
            (layer as u32, columns)
        })
        .collect())
}

/// A program as melatonin hook-program wire v1: `json` and `buffers` for
/// `prepareHooksFromWire`, and how to drive the prepared program.
#[wasm_bindgen(js_name = MelatoninWire)]
pub struct JsMelatoninWire {
    pub(crate) inner: MelatoninWire,
}

#[wasm_bindgen(js_class = MelatoninWire)]
impl JsMelatoninWire {
    /// The wire JSON, `{"format": 1, "actions": [...]}`.
    #[wasm_bindgen(getter)]
    pub fn json(&self) -> String {
        self.inner.json.clone()
    }

    /// The `f32` payloads the JSON's `*_buf_idx` fields index.
    #[wasm_bindgen(getter, unchecked_return_type = "Float32Array[]")]
    pub fn buffers(&self) -> Array {
        self.inner
            .buffers
            .iter()
            .map(|b| JsValue::from(Float32Array::from(b.as_slice())))
            .collect()
    }

    /// The number of actions (melatonin action ids `0..numActions`).
    #[wasm_bindgen(getter, js_name = numActions)]
    pub fn num_actions(&self) -> usize {
        self.inner.action_controls.len()
    }

    /// Each action's control (reads are control 0, always on).
    #[wasm_bindgen(getter, js_name = actionControls)]
    pub fn action_controls(&self) -> Vec<u32> {
        self.inner.action_controls.clone()
    }

    /// Whether each action (`1`) is a write's last-row form, active when its
    /// control fires on the last row alone.
    #[wasm_bindgen(getter, js_name = actionLast)]
    pub fn action_last(&self) -> Vec<u8> {
        self.inner
            .action_last
            .iter()
            .map(|l| u8::from(*l))
            .collect()
    }

    /// The action ids each control gates, by control.
    #[wasm_bindgen(getter, js_name = controlActions, unchecked_return_type = "number[][]")]
    pub fn control_actions(&self) -> JsResult<JsValue> {
        to_js(&self.inner.control_actions)
    }

    /// Where each program read lands, parallel to `Program.reads()`.
    #[wasm_bindgen(unchecked_return_type = "WireRead[]")]
    pub fn reads(&self) -> JsResult<JsValue> {
        to_js(&self.inner.reads)
    }

    /// The state slots the wire declares in its JSON's `state_slots`.
    #[wasm_bindgen(getter, unchecked_return_type = "WireState[]")]
    pub fn state(&self) -> JsResult<JsValue> {
        to_js(&self.inner.state)
    }

    /// melatonin's active mask (`1` active) for a forward whose controls
    /// fire as `frame` (`Program.frame`'s fire codes).
    pub fn mask(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | boolean[]")] frame: &[u8],
    ) -> JsResult<Vec<u8>> {
        let frame = crate::frame_in(frame)?;
        Ok(core(self.inner.mask(&frame))?
            .into_iter()
            .map(u8::from)
            .collect())
    }
}
