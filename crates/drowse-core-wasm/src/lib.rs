//! drowse-core's browser binding. `scripts/build_core_wasm.sh` builds it with
//! wasm-bindgen into the committed `dist/` that drowse.ai imports as
//! `@stdlogits/drowse/core`.

#![forbid(unsafe_code)]

pub use drowse_core as core;
