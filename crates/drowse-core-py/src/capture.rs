//! A fit's capture identity for Python: `capture_render_sha256`,
//! `capture_sha256`, `baseline_prompts_sha256` and `CAPTURE_VERSION`, which
//! `drowse/fit/pipeline.py` writes into a fitted sidecar and checks a loaded
//! fit against. The browser computes the same digests through the wasm
//! binding (`crates/drowse-core-wasm/src/capture.rs`).

use std::collections::BTreeMap;

use drowse_core::capture::{self, ElicitationPrompt};
use pyo3::prelude::*;

use super::core;

/// The digest of a fit's rendered rows: `node_sizes[i]` rows belong to node
/// `i`, and each row is `(token ids, pool index)`.
#[pyfunction]
fn capture_render_sha256(
    py: Python<'_>,
    node_sizes: Vec<u32>,
    rows: Vec<(Vec<u32>, u32)>,
) -> PyResult<String> {
    core(
        py,
        capture::capture_render_sha256(
            &node_sizes,
            rows.iter().map(|(ids, pool)| (&ids[..], *pool)),
        ),
    )
}

/// The whole capture identity: the render digest bound to the loaded
/// model's fingerprint, as the sidecar records it.
#[pyfunction]
fn capture_sha256(
    py: Python<'_>,
    capture_render_sha256: &str,
    model_fingerprint: &str,
) -> PyResult<String> {
    core(
        py,
        capture::capture_sha256(capture_render_sha256, model_fingerprint),
    )
}

/// One elicitation prompt: a user turn's text, or a template context's
/// history turns.
#[derive(FromPyObject)]
enum PyPrompt {
    Text(String),
    Turns(Vec<BTreeMap<String, String>>),
}

/// The digest of the elicitation prompts, in order.
#[pyfunction]
fn baseline_prompts_sha256(prompts: Vec<PyPrompt>) -> String {
    let prompts: Vec<ElicitationPrompt> = prompts
        .into_iter()
        .map(|prompt| match prompt {
            PyPrompt::Text(text) => ElicitationPrompt::Text(text),
            PyPrompt::Turns(turns) => ElicitationPrompt::Turns(turns),
        })
        .collect();
    capture::baseline_prompts_sha256(&prompts)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CAPTURE_VERSION", capture::CAPTURE_VERSION)?;
    m.add_function(wrap_pyfunction!(capture_render_sha256, m)?)?;
    m.add_function(wrap_pyfunction!(capture_sha256, m)?)?;
    m.add_function(wrap_pyfunction!(baseline_prompts_sha256, m)?)?;
    Ok(())
}
