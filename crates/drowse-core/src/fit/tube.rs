//! The fuzzy-manifold σ-field: each node's off-surface spread, interpolated
//! as `log σ` over the surface's layout.
//!
//! A node's corpus scatters off the mean surface. Its within-node reduced
//! covariance, projected onto the normal space of the surface at the node
//! (the complement of the tangent range), gives the variance per normal
//! direction; σ is its square root, floored at `floor_frac` of the median.

use std::collections::BTreeMap;

use super::domain::Domain;
use super::kernel::GroupedReducedCovarianceAccumulator;
use super::linalg::symmetric_eigen;
use super::math::{self, F32_EPSILON};
use super::subspace::{Matrix, RbfInfo, RbfPlan, Smoothing, Subspace, dot, eval_rbf_jet};
use crate::error::{CoreError, ErrorKind};

fn value_error(message: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::Value, message)
}

/// The reduced tangents `d(reduced)/d(authoring)` (`R × n`) at each node.
pub fn reduced_tangents(
    sub: &Subspace,
    domain: &Domain,
    coords: &Matrix,
) -> crate::Result<Vec<Matrix>> {
    let surface = sub
        .surface
        .as_ref()
        .ok_or_else(|| value_error("σ tangents need a curved subspace"))?;
    let mut out = Vec::with_capacity(coords.rows);
    for row in 0..coords.rows {
        let p = coords.row(row);
        let emb: Vec<f64> = domain
            .embed(p)
            .iter()
            .zip(&sub.coord_offset)
            .zip(&sub.coord_scale)
            .map(|((e, o), s)| (e - o) / s)
            .collect();
        let (_, mut jac) = eval_rbf_jet(
            &surface.node_params,
            &surface.rbf_weights,
            &surface.poly_coeffs,
            &emb,
        );
        for r in 0..jac.rows {
            for (c, scale) in sub.coord_scale.iter().enumerate() {
                jac.data[r * jac.cols + c] /= scale;
            }
        }
        out.push(jac.mul(&domain.tangent_jacobian(p)));
    }
    Ok(out)
}

/// Per-node normal-space variance: `tr(P_⊥ C) / (R − rank T)`, with the
/// tangent rank under the fp32 policy (`max(R, n)·ε₃₂` relative to the
/// largest singular value). A tangent that fills the subspace falls back to
/// the isotropic `tr C / R`.
pub fn off_surface_vars(
    covs: &[Matrix],
    tangents: &[Matrix],
    r: usize,
    n: usize,
) -> crate::Result<Vec<f64>> {
    if covs.iter().any(|c| c.rows != r || c.cols != r) {
        return Err(value_error(format!(
            "covariances must have shape (K, {r}, {r})"
        )));
    }
    if tangents.len() != covs.len() || tangents.iter().any(|t| t.rows != r || t.cols != n) {
        return Err(value_error(format!(
            "tangents must have shape ({}, {r}, {n})",
            covs.len()
        )));
    }
    let mut out = Vec::with_capacity(covs.len());
    for (cov, tangent) in covs.iter().zip(tangents) {
        // Singular pairs of T through TᵀT: s² and right vectors v; the left
        // vectors are T v / s.
        let gram = tangent.transpose().mul(tangent);
        let (values, vectors) = symmetric_eigen(&gram.data, n)?;
        let singular: Vec<f64> = values.iter().map(|v| v.max(0.0).sqrt()).collect();
        let tolerance = singular.first().copied().unwrap_or(0.0) * (r.max(n) as f64 * F32_EPSILON);
        let mut frame: Vec<Vec<f64>> = Vec::new();
        for (index, s) in singular.iter().enumerate() {
            if *s > tolerance {
                let v: Vec<f64> = (0..n).map(|row| vectors[row * n + index]).collect();
                let u: Vec<f64> = (0..r).map(|row| dot(tangent.row(row), &v) / s).collect();
                frame.push(u);
            }
        }
        let rank = frame.len();
        let trace: f64 = (0..r).map(|i| cov.at(i, i)).sum();
        let value = if r > rank {
            // tr(P_⊥ C) = tr C − Σ_u uᵀ C u.
            let mut tangential = 0.0;
            for u in &frame {
                for i in 0..r {
                    for j in 0..r {
                        tangential += u[i] * cov.at(i, j) * u[j];
                    }
                }
            }
            (trace - tangential) / (r - rank) as f64
        } else {
            trace / r.max(1) as f64
        };
        out.push(value.max(0.0));
    }
    Ok(out)
}

/// One layer's σ-field record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SigmaInfo {
    pub sigma_mean: f64,
    pub sigma_min: f64,
    pub sigma_max: f64,
    pub lambda: f64,
}

/// Fit the `log σ` surface onto each curved layer (in place) from per-node
/// reduced covariances `covs[layer][node]`.
pub fn fit_sigma_field(
    layers: &mut BTreeMap<usize, Subspace>,
    domain: &Domain,
    node_coords: &Matrix,
    covs: &BTreeMap<usize, Vec<Matrix>>,
    smoothing: Smoothing,
    floor_frac: f64,
    plan: &RbfPlan,
) -> crate::Result<BTreeMap<usize, SigmaInfo>> {
    let k = node_coords.rows;
    let n = domain.intrinsic_dim();
    let mut info = BTreeMap::new();
    for (layer, sub) in layers.iter_mut() {
        let r = sub.rank();
        let layer_covs = covs
            .get(layer)
            .ok_or_else(|| value_error(format!("no reduced covariances for layer {layer}")))?;
        if layer_covs.len() != k {
            return Err(value_error(format!(
                "layer {layer}: {} node covariances for {k} nodes",
                layer_covs.len()
            )));
        }
        let tangents = reduced_tangents(sub, domain, node_coords)?;
        let raw = off_surface_vars(layer_covs, &tangents, r, n)?;
        let mut sorted = raw.clone();
        sorted.sort_by(f64::total_cmp);
        // torch's median is the lower middle value.
        let median = sorted[(k - 1) / 2].max(1e-12);
        let floor = floor_frac * median;
        let sigma: Vec<f64> = raw.iter().map(|v| v.max(floor).sqrt()).collect();
        let log_sigma = Matrix {
            rows: k,
            cols: 1,
            data: sigma.iter().map(|s| math::ln(*s)).collect(),
        };
        let fit = plan.fit(&log_sigma, smoothing)?;
        if let Some(surface) = sub.surface.as_mut() {
            surface.sigma_rbf_weights = Some(fit.weights);
            surface.sigma_poly_coeffs = Some(fit.poly);
        }
        let RbfInfo { lambda, .. } = fit.info;
        info.insert(
            *layer,
            SigmaInfo {
                sigma_mean: sigma.iter().sum::<f64>() / k as f64,
                sigma_min: sigma.iter().copied().fold(f64::INFINITY, f64::min),
                sigma_max: sigma.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                lambda,
            },
        );
    }
    Ok(info)
}

/// Streams a layer's activation rows (node-contiguous, `D` columns) to the
/// covariance accumulator; the host owns the storage.
pub trait RowSource {
    /// Rows per node, in node order.
    fn node_sizes(&self) -> Vec<usize>;
    /// Call `sink(chunk, rows)` over every row of `layer`, in order.
    fn stream(
        &mut self,
        layer: usize,
        sink: &mut dyn FnMut(&[f32], usize) -> crate::Result<()>,
    ) -> crate::Result<()>;
}

/// The streaming accumulator of one layer's per-node covariances of its
/// rows' reduced coordinates `(x − mean)·readᵀ`, for rows grouped node by
/// node (`node_sizes`, in node order): append the layer's rows in order,
/// then [`covariances_of`] its `finalize()`.
pub fn covariance_accumulator(
    sub: &Subspace,
    node_sizes: &[usize],
) -> crate::Result<GroupedReducedCovarianceAccumulator> {
    let mut offsets = Vec::with_capacity(node_sizes.len() + 1);
    let mut total = 0u32;
    offsets.push(0);
    for size in node_sizes {
        total = u32::try_from(*size)
            .ok()
            .and_then(|size| total.checked_add(size))
            .ok_or_else(|| value_error("row store too large"))?;
        offsets.push(total);
    }
    GroupedReducedCovarianceAccumulator::new(
        sub.dim(),
        &sub.mean,
        &sub.read.data,
        sub.rank(),
        &offsets,
    )
}

/// A finalized accumulator's flat `nodes × R × R` covariances, one matrix
/// per node.
pub fn covariances_of(flat: &[f64], rank: usize) -> Vec<Matrix> {
    flat.chunks_exact(rank * rank)
        .map(|block| Matrix {
            rows: rank,
            cols: rank,
            data: block.to_vec(),
        })
        .collect()
}

/// Each node's within-node covariance of its rows' reduced coordinates
/// `(x − mean)·readᵀ` (`N − 1` denominator, zeros for a single row), per
/// layer: `out[layer][node]` is `R × R`.
pub fn reduced_covariances(
    layers: &BTreeMap<usize, Subspace>,
    rows: &mut dyn RowSource,
) -> crate::Result<BTreeMap<usize, Vec<Matrix>>> {
    let sizes = rows.node_sizes();
    let mut out = BTreeMap::new();
    for (layer, sub) in layers {
        let mut accumulator = covariance_accumulator(sub, &sizes)?;
        let mut next = 0;
        rows.stream(*layer, &mut |chunk, count| {
            accumulator.append(chunk, next, count)?;
            next += count;
            Ok(())
        })?;
        out.insert(*layer, covariances_of(&accumulator.finalize()?, sub.rank()));
    }
    Ok(out)
}
