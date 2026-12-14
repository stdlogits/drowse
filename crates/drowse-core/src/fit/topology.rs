//! Discover coordinates and automatic topology selection over a fit's
//! whitened consensus Gram, in the shape the fit pipeline asks for.
//!
//! The decisions themselves live in [`super::kernel`]: PCA and spectral
//! layouts, H1 persistence and the periodic chart, and the GCV contest. This
//! module solves the per-layer Fisher frames the contest scores against,
//! and turns the kernel's winner into a domain, coordinates and a plan.

use std::collections::BTreeMap;

use super::domain::Domain;
use super::kernel::{
    TopologyCandidate, TopologyDiagnostics, derive_pca_layout, derive_spectral_embedding,
    select_topology_from_targets,
};
use super::linalg::symmetric_eigen;
use super::math::F32_EPSILON;
use super::subspace::{Matrix, Metric, RbfPlan, Smoothing, Whitened, pca_basis, project};
use super::whitener::Whitener;
use crate::error::{CoreError, ErrorKind};

/// Discover-mode coordinates: `pca` (consensus eigendecomposition, the
/// variance threshold picks `k`) or `spectral` (Laplacian eigenmaps).
#[derive(Clone, Debug, PartialEq)]
pub enum DiscoverMethod {
    Pca {
        max_dim: usize,
        var_threshold: f64,
    },
    Spectral {
        max_dim: usize,
        min_dim: Option<usize>,
        k_nn: Option<usize>,
        bandwidth: Option<f64>,
    },
}

/// Node coordinates `K × k` and how they were picked.
pub fn discover_coords(
    gram: &Matrix,
    method: &DiscoverMethod,
) -> crate::Result<(Matrix, TopologyDiagnostics)> {
    let k = gram.rows;
    match method {
        DiscoverMethod::Pca {
            max_dim,
            var_threshold,
        } => {
            let layout = derive_pca_layout(&gram.data, k, *max_dim, *var_threshold)?;
            let diagnostics = TopologyDiagnostics::Pca {
                per_component_variance: layout.explained_variance.clone(),
                cumulative_variance: layout.cumulative_variance.clone(),
                picked_dimensions: layout.dimensions,
                threshold: *var_threshold,
            };
            Ok((
                Matrix::new(k, layout.dimensions, layout.coordinates)?,
                diagnostics,
            ))
        }
        DiscoverMethod::Spectral {
            max_dim,
            min_dim,
            k_nn,
            bandwidth,
        } => {
            let embedding =
                derive_spectral_embedding(&gram.data, k, *max_dim, *min_dim, *k_nn, *bandwidth)?;
            let diagnostics = TopologyDiagnostics::Spectral {
                eigenvalues: embedding.eigenvalues.clone(),
                picked_dimensions: embedding.dimensions,
                gap_magnitude: embedding.gap_magnitude,
                bandwidth: embedding.bandwidth,
                k_nn: embedding.k_nn,
                heuristic_dimensions: embedding.heuristic_dimensions,
                min_dimensions: embedding.min_dimensions,
                pinned: embedding.pinned,
            };
            Ok((
                Matrix::new(k, embedding.dimensions, embedding.coordinates)?,
                diagnostics,
            ))
        }
    }
}

/// Neutral's landmark coordinate in a consensus layout: `pinv(nc) · g`
/// for its cross-Gram column `g` (`K`), with the fp32 pseudo-inverse
/// tolerance.
pub fn neutral_layout_coord(node_coords: &Matrix, cross_gram: &[f64]) -> crate::Result<Vec<f64>> {
    if cross_gram.len() != node_coords.rows {
        return Err(CoreError::new(
            ErrorKind::Value,
            format!(
                "neutral cross-Gram has {} entries but the layout has {} nodes",
                cross_gram.len(),
                node_coords.rows
            ),
        ));
    }
    // pinv(A) g = V diag(1/s) Uᵀ g with A = U S Vᵀ, through AᵀA = V S² Vᵀ.
    let k = node_coords.cols;
    let gram = node_coords.transpose().mul(node_coords);
    let (values, vectors) = symmetric_eigen(&gram.data, k)?;
    let singular: Vec<f64> = values.iter().map(|v| v.max(0.0).sqrt()).collect();
    let tolerance =
        singular.first().copied().unwrap_or(0.0) * (node_coords.rows.max(k) as f64 * F32_EPSILON);
    let at_g: Vec<f64> = (0..k)
        .map(|col| {
            (0..node_coords.rows)
                .map(|row| node_coords.at(row, col) * cross_gram[row])
                .sum()
        })
        .collect();
    let mut out = vec![0.0; k];
    for (index, s) in singular.iter().enumerate() {
        if *s <= tolerance {
            continue;
        }
        let v: Vec<f64> = (0..k).map(|row| vectors[row * k + index]).collect();
        let coefficient = v.iter().zip(&at_g).map(|(a, b)| a * b).sum::<f64>() / (s * s);
        for (slot, value) in out.iter_mut().zip(&v) {
            *slot += coefficient * value;
        }
    }
    Ok(out)
}

/// The `auto` request's knobs.
#[derive(Clone, Debug)]
pub struct TopologyRequest {
    pub max_dim: usize,
    pub smoothing: Smoothing,
    /// The Fisher width the contest scores in (`max_subspace_dim`).
    pub score_dim: Option<usize>,
    pub k_nn: Option<usize>,
    pub bandwidth: Option<f64>,
    pub persistence_frac: f64,
}

/// What `auto` picked.
#[derive(Clone, Debug)]
pub struct TopologyChoice {
    pub winner_name: String,
    /// `pca` (flat) or `spectral` (curved, including periodic charts).
    pub fit_mode: String,
    pub coords: Matrix,
    pub domain: Domain,
    pub candidates: Vec<TopologyCandidate>,
    pub diagnostics: TopologyDiagnostics,
    pub rbf_plan: Option<RbfPlan>,
    /// The per-layer `(basis, read)` the contest solved, reused by the fit.
    pub fisher_bases: BTreeMap<usize, (Matrix, Matrix)>,
}

/// Flat vs curved vs periodic over the per-layer whitened targets.
pub fn select_topology(
    stacks: &BTreeMap<usize, Matrix>,
    layer_grams: &BTreeMap<usize, Matrix>,
    consensus_gram: &Matrix,
    whitener: &Whitener,
    whitened_rows: Option<&BTreeMap<usize, Matrix>>,
    request: &TopologyRequest,
) -> crate::Result<TopologyChoice> {
    let k = consensus_gram.rows;
    let r = request
        .score_dim
        .unwrap_or_else(|| request.max_dim.min(k.saturating_sub(1)))
        .max(1);
    let mut fisher_bases = BTreeMap::new();
    let mut targets = Vec::new();
    let mut offsets = vec![0u32];
    for (layer, gram) in layer_grams {
        let stack = stacks.get(layer).ok_or_else(|| {
            CoreError::new(
                ErrorKind::Value,
                format!("no centroid stack for layer {layer}"),
            )
        })?;
        let x = stack.sub_row(&stack.mean_rows());
        let frame = pca_basis(
            &x,
            r,
            Some(Metric {
                whitener,
                layer: *layer,
            }),
            Whitened {
                gram: Some(gram),
                rows: whitened_rows.and_then(|rows| rows.get(layer)),
            },
        )?;
        for row in 0..x.rows {
            targets.extend(project(x.row(row), &frame.read));
        }
        offsets.push(u32::try_from(targets.len()).map_err(|_| {
            CoreError::new(
                ErrorKind::Value,
                "topology targets exceed the u32 offset range",
            )
        })?);
        fisher_bases.insert(*layer, (frame.basis, frame.read));
    }
    let smoothing = match request.smoothing {
        Smoothing::Auto => None,
        Smoothing::Exact => Some(0.0),
        Smoothing::Fixed(value) => Some(value),
    };
    let selection = select_topology_from_targets(
        &consensus_gram.data,
        k,
        &targets,
        &offsets,
        request.max_dim,
        0.70,
        "auto",
        None,
        request.k_nn,
        request.bandwidth,
        request.persistence_frac,
        smoothing,
    )?;
    let n = selection.intrinsic_dimensions;
    let coords = Matrix::new(k, n, selection.coordinates)?;
    let domain = if selection.periodic_dimensions > 0 {
        Domain::torus(selection.periodic_dimensions)
    } else {
        Domain::custom(n)
    };
    let rbf_plan = match selection.winner_plan {
        Some(inner) => Some(RbfPlan::from_inner(inner)?),
        None => None,
    };
    Ok(TopologyChoice {
        winner_name: selection.winner_name,
        fit_mode: selection.fit_mode,
        coords,
        domain,
        candidates: selection.candidates,
        diagnostics: selection.diagnostics,
        rbf_plan,
        fisher_bases,
    })
}
