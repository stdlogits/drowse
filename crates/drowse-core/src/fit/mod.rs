//! The fit and metric math: everything that turns captured activations into
//! a manifold, and the CPU metric operations on a fitted one.
//!
//! Compute is f64 throughout and results are stored f32 by the hosts. The
//! code is scalar loops over the hand-rolled [`linalg`], with every
//! transcendental routed through [`math`] (`libm`), so a fit comes out the
//! same to the bit natively and under wasm32. Two fp32 policies stay
//! explicit because they decide outcomes rather than track rounding: the
//! `f32::EPSILON` rank tolerance of [`linalg::matrix_rank`] (RBF and affine
//! poisedness) and the fp32 rank tolerances it shares with the σ-field and
//! the flat-topology GCV.
//!
//! [`kernel`] is drowse.ai's fitting kernel, carried here from
//! `browser-runtime/fitting-wasm`: the whitener, PCA, kNN/Laplacian/spectral
//! coordinates, H1 persistence, `select_topology`, the RBF plan with its GCV
//! grid, the σ-field and template-score normalization.

pub mod dls;
pub mod domain;
pub mod fixtures;
pub mod fold;
pub mod invert;
pub mod kernel;
pub mod linalg;
pub mod manifold;
pub mod math;
pub mod pipeline;
pub mod procrustes;
pub mod subspace;
pub mod topology;
pub mod transfer;
pub mod tube;
pub mod whitener;

use crate::error::{CoreError, ErrorKind};

/// What the carried kernel returns.
pub type KernelResult<T> = crate::Result<T>;

/// A fit input the math cannot take (`ValueError` in Python).
pub(crate) fn invalid(message: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::Value, message)
}

/// A fit request the geometry cannot honour (`ManifoldSpecError`, a 400):
/// too few nodes for a layout, or a graph that does not connect.
pub(crate) fn spec_error(message: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::ManifoldSpec, message)
}
