//! A fit's capture identity for the browser: the digests a fitted sidecar
//! records (`capture_render_sha256`, `capture_sha256`,
//! `baseline_prompts_sha256`) and `captureVersion()`, its `capture_version`,
//! as `drowse._core` computes them for Python
//! (`crates/drowse-core-py/src/capture.rs`). A fit the browser makes with
//! these is current for native drowse on the same model, and the reverse.
//!
//! A row is the browser's prepared capture row, `{inputIds, position}`: its
//! token ids and the index its state pools at. `crates/drowse-core-wasm/
//! tests/capture_identity.mjs` pins the digests to the Python binding's.

use drowse_core::capture::{self, ElicitationPrompt};
use js_sys::Array;
use wasm_bindgen::prelude::*;

use crate::values::{field, indices, known_keys};
use crate::{JsResult, core, from_js, type_error};

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &'static str = r#"
/** One rendered capture row: its token ids and the index its state pools at. */
export interface PreparedCaptureRow { inputIds: ArrayLike<number>; position: number }
/** A prompt the node responses answer: a user turn's text, or a template context's turns. */
export type ElicitationPrompt = string | Record<string, string>[];
"#;

fn u32s(value: &JsValue, what: &str) -> JsResult<Vec<u32>> {
    // `indices` refuses anything that is not an integer in 0..=u32::MAX.
    Ok(indices(value, what)?
        .into_iter()
        .map(|i| i as u32)
        .collect())
}

/// The capture identity's version: what a fitted sidecar's
/// `capture_version` records beside the digests below.
#[wasm_bindgen(js_name = captureVersion)]
pub fn capture_version() -> u32 {
    capture::CAPTURE_VERSION
}

/// The digest of a fit's rendered rows (`capture_render_sha256`):
/// `nodeSizes[i]` rows belong to node `i`, in order. Throws `ValueError`
/// when the rows do not fill the partition, a row is empty or a position
/// falls outside its row.
#[wasm_bindgen(js_name = captureRenderSha256)]
pub fn capture_render_sha256(
    #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] node_sizes: JsValue,
    #[wasm_bindgen(unchecked_param_type = "PreparedCaptureRow[]")] rows: JsValue,
) -> JsResult<String> {
    let node_sizes = u32s(&node_sizes, "nodeSizes")?;
    if !Array::is_array(&rows) {
        return Err(type_error("rows must be an array"));
    }
    let rows = Array::from(&rows)
        .iter()
        .map(|row| {
            known_keys(&row, &["inputIds", "position"], "capture row")?;
            let ids = u32s(&field(&row, "inputIds")?, "inputIds")?;
            let position = field(&row, "position")?
                .as_f64()
                .filter(|x| x.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(x))
                .ok_or_else(|| type_error("capture row: position must be an index"))?;
            Ok((ids, position as u32))
        })
        .collect::<JsResult<Vec<(Vec<u32>, u32)>>>()?;
    core(capture::capture_render_sha256(
        &node_sizes,
        rows.iter().map(|(ids, pool)| (&ids[..], *pool)),
    ))
}

/// The whole capture identity (`capture_sha256`): the render digest bound
/// to `modelFingerprint`, exactly the string the fit's sidecar records as
/// `model_fingerprint`.
#[wasm_bindgen(js_name = captureSha256)]
pub fn capture_sha256(capture_render_sha256: &str, model_fingerprint: &str) -> JsResult<String> {
    core(capture::capture_sha256(
        capture_render_sha256,
        model_fingerprint,
    ))
}

/// The digest of the elicitation prompts, in order
/// (`baseline_prompts_sha256`).
#[wasm_bindgen(js_name = baselinePromptsSha256)]
pub fn baseline_prompts_sha256(
    #[wasm_bindgen(unchecked_param_type = "ElicitationPrompt[]")] prompts: JsValue,
) -> JsResult<String> {
    let prompts: Vec<ElicitationPrompt> = from_js(prompts, "prompts")?;
    Ok(capture::baseline_prompts_sha256(&prompts))
}
