//! The two kernel-level exports drowse.ai still calls under fitting-wasm's
//! names: `groupRowMeans` (its fitting worker pools capture rows per node)
//! and `fitMahalanobisWhitener` (its pack builder fits the neutral whitener
//! a hosted core pack ships). Everything else it fits goes through
//! `fitGeometry`, `WhitenerFactors` and the `Manifold` handle (`fit.rs`).
//! A failure throws the typed `Error` every export throws.

use drowse_core::fit::kernel::{
    self, GroupedReducedCovarianceAccumulator as NativeGroupedReducedCovarianceAccumulator,
    MahalanobisWhitener as NativeMahalanobisWhitener,
};
use wasm_bindgen::prelude::*;

fn js_error(error: drowse_core::CoreError) -> JsValue {
    crate::core_error(error)
}

/// Row means per node: `offsets` (length nodes + 1) splits the `rows`
/// row-major rows of width `columns` into consecutive groups.
#[wasm_bindgen(js_name = groupRowMeans)]
pub fn group_row_means(
    values: &[f64],
    rows: usize,
    columns: usize,
    offsets: &[u32],
) -> Result<Vec<f64>, JsValue> {
    kernel::group_row_means(values, rows, columns, offsets).map_err(js_error)
}

/// A per-layer neutral whitener: the eigenbasis of the rows' covariance,
/// its eigenvalues and inverse scales, and the ridge drowse's rule picks.
#[wasm_bindgen]
pub struct MahalanobisWhitener(NativeMahalanobisWhitener);

#[wasm_bindgen]
impl MahalanobisWhitener {
    #[wasm_bindgen(getter)]
    pub fn rank(&self) -> usize {
        self.0.rank
    }

    #[wasm_bindgen(getter)]
    pub fn ridge(&self) -> f64 {
        self.0.ridge
    }

    pub fn mean(&self) -> Vec<f64> {
        self.0.mean.clone()
    }

    pub fn basis(&self) -> Vec<f64> {
        self.0.basis.clone()
    }

    pub fn eigenvalues(&self) -> Vec<f64> {
        self.0.eigenvalues.clone()
    }

    #[wasm_bindgen(js_name = inverseScales)]
    pub fn inverse_scales(&self) -> Vec<f64> {
        self.0.inverse_scales.clone()
    }
}

#[wasm_bindgen(js_name = fitMahalanobisWhitener)]
pub fn fit_mahalanobis_whitener(
    values: &[f64],
    rows: usize,
    columns: usize,
    ridge_scale: f64,
) -> Result<MahalanobisWhitener, JsValue> {
    kernel::fit_mahalanobis_whitener(values, rows, columns, ridge_scale)
        .map(MahalanobisWhitener)
        .map_err(js_error)
}

/// One fitted layer's per-node reduced covariances, streamed: what
/// `Manifold.covarianceAccumulator` returns. Append the layer's rows in node
/// order, then hand `finalize()` to `Manifold.fitSigmaField`.
#[wasm_bindgen]
pub struct GroupedReducedCovarianceAccumulator(
    pub(crate) NativeGroupedReducedCovarianceAccumulator,
);

#[wasm_bindgen]
impl GroupedReducedCovarianceAccumulator {
    pub fn append(&mut self, values: &[f32], start_row: usize, rows: usize) -> Result<(), JsValue> {
        self.0.append(values, start_row, rows).map_err(js_error)
    }

    pub fn finalize(&self) -> Result<Vec<f64>, JsValue> {
        self.0.finalize().map_err(js_error)
    }
}
