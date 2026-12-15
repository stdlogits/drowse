//! The fit pipeline's geometry stage: pooled node centroids in, a fitted
//! manifold out.
//!
//! The host captures and pools (model forwards, SAE reconstruction, the
//! activation-row store) and keeps naming and metadata; everything between
//! the centroid stacks and the manifold runs here, in the order the Python
//! pipeline ran it:
//!
//! 1. the whitened node geometry per layer (`Σ⁻¹X̃`, its Gram, the spread);
//! 2. the layout: authored, discovered (`pca` / `spectral` over the
//!    consensus Gram) or chosen by [`select_topology`] (`auto`);
//! 3. per layer, a flat neutral-anchored subspace pruned by DLS, or a
//!    curved RBF surface over the shared layout, with its budget share;
//! 4. every curved layer's neutral origin, and for a curved raw fit the
//!    σ-field from the retained rows.
//!
//! The σ-field is its own stage ([`fit_sigma`]) over per-node reduced
//! covariances, which [`fit_geometry`] computes from a [`SigmaRows`] source.
//! A host that streams its rows itself (the browser, from its activation
//! spool) runs the geometry without rows, accumulates each layer's
//! covariances with [`covariance_accumulator`], and calls [`fit_sigma`]: the
//! same accumulator and the same stage as the rows path.
//!
//! A one-node `pca` fit is the monopolar fold: the concept's displacement
//! from neutral, folded into a one-node ray.

use std::collections::BTreeMap;

use super::dls::compute_dls_axes;
use super::domain::Domain;
use super::fold::fold_directions_to_subspace;
use super::invert::neutral_origin;
use super::kernel::GroupedReducedCovarianceAccumulator;
use super::kernel::{TopologyCandidate, TopologyDiagnostics};
use super::manifold::Manifold;
use super::subspace::Subspace;
use super::subspace::{
    DEFAULT_N_COMPONENTS, FrameRequest, Matrix, Metric, RbfInfo, RbfPlan, Smoothing, Whitened,
    fit_affine_subspace, fit_curved_subspace, spec_error, subspace_share,
};
use super::topology::{
    DiscoverMethod, TopologyRequest, discover_coords, neutral_layout_coord, select_topology,
};
use super::tube::{
    RowSource, SigmaInfo, covariance_accumulator as tube_accumulator, fit_sigma_field,
    reduced_covariances,
};
use super::whitener::Whitener;
use crate::error::{CoreError, ErrorKind};
use crate::pyfmt::str_repr;

/// How the layout is resolved.
#[derive(Clone, Debug)]
pub enum FitMode {
    /// The spec's own domain and coordinates; exact interpolation.
    Authored {
        domain: Domain,
        node_coords: Matrix,
        /// The PCA width cap (`max_subspace_dim`; `None` is 64): a host
        /// whose runtime steers at a bounded rank fits within it.
        max_subspace_dim: Option<usize>,
    },
    /// Coordinates derived from the consensus Gram.
    Discover {
        method: DiscoverMethod,
        /// Curved only: the PCA width cap (`max_subspace_dim`).
        max_subspace_dim: Option<usize>,
        /// Curved only: the surface smoothing (`None`: exact, no record).
        smoothing: Option<Smoothing>,
    },
    /// Flat vs curved vs periodic, chosen per model.
    Auto(TopologyRequest),
}

/// Rows for the σ-field, streamed from the host's activation store.
pub trait SigmaRows: RowSource {
    /// Make rows for `layers` available (recapturing any gap).
    fn prepare(&mut self, layers: &[usize]) -> crate::Result<()>;
    /// Release the store once the covariances are in.
    fn finish(&mut self);
}

/// Everything the geometry stage reads.
pub struct FitRequest<'a> {
    pub name: String,
    pub mode: FitMode,
    /// `{layer: K × D}` node centroids (already SAE-reconstructed if the
    /// fit runs in a feature space).
    pub stacks: BTreeMap<usize, Matrix>,
    pub whitener: &'a Whitener,
    pub layer_means: &'a BTreeMap<usize, Vec<f64>>,
    pub dls: bool,
    pub node_labels: Vec<String>,
    pub node_roles: Vec<Option<String>>,
    pub node_kinds: Vec<Option<String>>,
    pub feature_space: String,
    /// `None` skips the σ-field (feature-space fits model no raw tube).
    pub rows: Option<&'a mut dyn SigmaRows>,
    pub progress: &'a mut dyn FnMut(&str),
}

/// What `auto` decided, for the sidecar.
#[derive(Clone, Debug)]
pub struct TopologyOutcome {
    pub winner_name: String,
    pub candidates: Vec<TopologyCandidate>,
}

/// The fitted manifold and the provenance the host records.
#[derive(Clone, Debug)]
pub struct FitResult {
    pub manifold: Manifold,
    /// `pca` (flat), `spectral` (curved) or `authored`; `monopolar` for a
    /// one-node fold.
    pub effective_fit_mode: String,
    /// The whitened node spread `tr(X̃Σ⁻¹X̃ᵀ)` of every evaluated layer
    /// (the pre-DLS roster).
    pub node_spread: BTreeMap<usize, f64>,
    pub rbf_smoothing: BTreeMap<usize, RbfInfo>,
    pub sigma_field: BTreeMap<usize, SigmaInfo>,
    pub topology: Option<TopologyOutcome>,
    /// Discover and auto fits: how the layout's dimension was picked.
    pub diagnostics: Option<TopologyDiagnostics>,
    /// Discover fits: the knobs actually used (`k_nn`, `bandwidth`).
    pub spectral_knobs: Option<(usize, f64)>,
}

/// The σ-field stage a curved fit leaves pending when the geometry runs
/// without rows ([`fit_geometry_staged`]): the fitted layers, the layout's
/// RBF plan and the surface smoothing, which the `log σ` surface reuses.
#[derive(Clone, Debug)]
pub struct SigmaStage {
    layers: Vec<usize>,
    plan: RbfPlan,
    smoothing: Smoothing,
}

impl SigmaStage {
    /// The layers whose σ-field is pending, ascending.
    pub fn layers(&self) -> &[usize] {
        &self.layers
    }
}

/// The floor on per-node off-surface variance, as a fraction of its median.
const SIGMA_FLOOR_FRACTION: f64 = 1e-3;

/// The streaming accumulator of one fitted layer's per-node reduced
/// covariances `(x − mean)·readᵀ`, for rows grouped node by node
/// (`node_sizes`, in node order). [`fit_geometry`]'s rows path builds the
/// same one per layer.
pub fn covariance_accumulator(
    manifold: &Manifold,
    layer: usize,
    node_sizes: &[usize],
) -> crate::Result<GroupedReducedCovarianceAccumulator> {
    let sub: &Subspace = manifold
        .layers
        .get(&layer)
        .ok_or_else(|| CoreError::new(ErrorKind::Value, format!("layer {layer} is not fitted")))?;
    tube_accumulator(sub, node_sizes)
}

/// The σ-field stage: fits each curved layer's `log σ` surface from its
/// per-node reduced covariances (`covariances[layer][node]`, `R × R`) into
/// `manifold` and returns the summary [`FitResult::sigma_field`] records.
/// Every layer of [`SigmaStage::layers`] needs its covariances.
pub fn fit_sigma(
    manifold: &mut Manifold,
    stage: SigmaStage,
    covariances: &BTreeMap<usize, Vec<Matrix>>,
) -> crate::Result<BTreeMap<usize, SigmaInfo>> {
    fit_sigma_field(
        &mut manifold.layers,
        &manifold.domain,
        &manifold.node_coords,
        covariances,
        stage.smoothing,
        SIGMA_FLOOR_FRACTION,
        &stage.plan,
    )
}

struct WhitenedGeometry {
    rows: BTreeMap<usize, Matrix>,
    grams: BTreeMap<usize, Matrix>,
    centroid_means: BTreeMap<usize, Vec<f64>>,
    node_spread: BTreeMap<usize, f64>,
}

fn whitened_geometry(
    stacks: &BTreeMap<usize, Matrix>,
    whitener: &Whitener,
) -> crate::Result<WhitenedGeometry> {
    let mut out = WhitenedGeometry {
        rows: BTreeMap::new(),
        grams: BTreeMap::new(),
        centroid_means: BTreeMap::new(),
        node_spread: BTreeMap::new(),
    };
    for (layer, raw) in stacks {
        let mean = raw.mean_rows();
        let xc = raw.sub_row(&mean);
        let sinv = Matrix::new(
            xc.rows,
            xc.cols,
            whitener.apply_inv(*layer, &xc.data, xc.cols)?,
        )?;
        let product = xc.mul_t(&sinv);
        let k = xc.rows;
        let mut gram = Matrix::zeros(k, k);
        for i in 0..k {
            for j in 0..k {
                gram.data[i * k + j] = 0.5 * (product.at(i, j) + product.at(j, i));
            }
        }
        out.node_spread
            .insert(*layer, (0..k).map(|i| gram.at(i, i)).sum());
        out.rows.insert(*layer, sinv);
        out.grams.insert(*layer, gram);
        out.centroid_means.insert(*layer, mean);
    }
    Ok(out)
}

fn consensus(grams: &BTreeMap<usize, Matrix>) -> Matrix {
    let mut iter = grams.values();
    let first = iter.next().expect("at least one fit layer");
    let mut sum = first.clone();
    for gram in iter {
        for (slot, value) in sum.data.iter_mut().zip(&gram.data) {
            *slot += value;
        }
    }
    let count = grams.len() as f64;
    for value in &mut sum.data {
        *value /= count;
    }
    sum
}

struct Resolved {
    domain: Domain,
    node_coords: Matrix,
    node_params: Matrix,
    effective_fit_mode: String,
    curved_smoothing: Option<Smoothing>,
    max_subspace_dim: Option<usize>,
    rbf_plan: Option<RbfPlan>,
    fisher_bases: BTreeMap<usize, (Matrix, Matrix)>,
    topology: Option<TopologyOutcome>,
    diagnostics: Option<TopologyDiagnostics>,
    spectral_knobs: Option<(usize, f64)>,
}

fn resolve(request: &mut FitRequest<'_>, geometry: &WhitenedGeometry) -> crate::Result<Resolved> {
    let k = request.node_labels.len();
    let layers = geometry.grams.len();
    match &request.mode {
        FitMode::Authored {
            domain,
            node_coords,
            max_subspace_dim,
        } => {
            let mut params = Matrix::zeros(node_coords.rows, domain.embed_dim());
            for row in 0..node_coords.rows {
                params
                    .row_mut(row)
                    .copy_from_slice(&domain.embed(node_coords.row(row)));
            }
            Ok(Resolved {
                domain: domain.clone(),
                node_coords: node_coords.clone(),
                node_params: params,
                effective_fit_mode: "authored".into(),
                curved_smoothing: None,
                max_subspace_dim: *max_subspace_dim,
                rbf_plan: None,
                fisher_bases: BTreeMap::new(),
                topology: None,
                diagnostics: None,
                spectral_knobs: None,
            })
        }
        FitMode::Auto(topology) => {
            (request.progress)(&format!(
                "Selecting topology across {layers} layers ({k} centroids)..."
            ));
            let choice = select_topology(
                &request.stacks,
                &geometry.grams,
                &consensus(&geometry.grams),
                request.whitener,
                Some(&geometry.rows),
                topology,
            )?;
            let n = choice.coords.cols;
            let floor = if choice.fit_mode == "pca" {
                n + 1
            } else {
                2 * n + 1
            };
            if floor > k {
                return Err(spec_error(format!(
                    "auto manifold {}: resolved topology {} (k={n}) needs >= {floor} nodes, got K={k}",
                    str_repr(&request.name),
                    str_repr(&choice.winner_name)
                )));
            }
            let mut params = Matrix::zeros(k, choice.domain.embed_dim());
            for row in 0..k {
                params
                    .row_mut(row)
                    .copy_from_slice(&choice.domain.embed(choice.coords.row(row)));
            }
            let curved_smoothing = (choice.fit_mode == "spectral").then_some(topology.smoothing);
            Ok(Resolved {
                domain: choice.domain,
                node_coords: choice.coords,
                node_params: params,
                effective_fit_mode: choice.fit_mode,
                curved_smoothing,
                max_subspace_dim: None,
                rbf_plan: choice.rbf_plan,
                fisher_bases: choice.fisher_bases,
                topology: Some(TopologyOutcome {
                    winner_name: choice.winner_name,
                    candidates: choice.candidates,
                }),
                diagnostics: Some(choice.diagnostics),
                spectral_knobs: None,
            })
        }
        FitMode::Discover {
            method,
            max_subspace_dim,
            smoothing,
        } => {
            let (label, is_pca) = match method {
                DiscoverMethod::Pca { .. } => ("pca", true),
                DiscoverMethod::Spectral { .. } => ("spectral", false),
            };
            (request.progress)(&format!(
                "Deriving {label} coords across {layers} layers ({k} centroids)..."
            ));
            let (coords, diagnostics) = discover_coords(&consensus(&geometry.grams), method)?;
            let n = coords.cols;
            let (floor, reason) = if is_pca {
                (n + 1, "to span the affine subspace")
            } else {
                (2 * n + 1, "for the RBF fit")
            };
            if floor > k {
                return Err(spec_error(format!(
                    "discover manifold {}: picked k={n} needs >= {floor} nodes {reason}, got K={k}",
                    str_repr(&request.name)
                )));
            }
            let spectral_knobs = match &diagnostics {
                TopologyDiagnostics::Spectral {
                    k_nn, bandwidth, ..
                } => Some((*k_nn, *bandwidth)),
                TopologyDiagnostics::Pca { .. } => None,
            };
            Ok(Resolved {
                domain: Domain::custom(n),
                node_params: coords.clone(),
                node_coords: coords,
                effective_fit_mode: label.into(),
                curved_smoothing: if is_pca { None } else { *smoothing },
                max_subspace_dim: *max_subspace_dim,
                rbf_plan: None,
                fisher_bases: BTreeMap::new(),
                topology: None,
                diagnostics: Some(diagnostics),
                spectral_knobs,
            })
        }
    }
}

fn frame_request<'a>(
    whitener: &'a Whitener,
    layer: usize,
    geometry: &'a WhitenedGeometry,
    mean: &'a [f64],
    fisher: Option<&'a (Matrix, Matrix)>,
    n_components: usize,
) -> FrameRequest<'a> {
    FrameRequest {
        n_components,
        metric: Some(Metric { whitener, layer }),
        whitened: Whitened {
            gram: geometry.grams.get(&layer),
            rows: geometry.rows.get(&layer),
        },
        neutral_mean: Some(mean),
        basis_override: fisher.map(|(b, r)| (b, r)),
    }
}

fn layer_mean(means: &BTreeMap<usize, Vec<f64>>, layer: usize) -> crate::Result<&[f64]> {
    means.get(&layer).map(Vec::as_slice).ok_or_else(|| {
        CoreError::new(
            ErrorKind::Whitener,
            format!("no neutral mean for layer {layer}"),
        )
    })
}

/// Run the geometry stage.
pub fn fit_geometry(request: FitRequest<'_>) -> crate::Result<FitResult> {
    fit_geometry_staged(request).map(|(result, _)| result)
}

/// [`fit_geometry`], also returning the σ-field stage a curved fit leaves
/// pending when `request.rows` is `None` (with rows, the stage has run and
/// this is `None`).
pub fn fit_geometry_staged(
    mut request: FitRequest<'_>,
) -> crate::Result<(FitResult, Option<SigmaStage>)> {
    if request.stacks.is_empty() {
        return Err(CoreError::new(ErrorKind::Value, "the fit has no layers"));
    }
    let k = request.node_labels.len();
    if request.stacks.values().any(|s| s.rows != k) {
        return Err(CoreError::new(
            ErrorKind::Value,
            format!("every centroid stack must have one row per node ({k})"),
        ));
    }
    if k == 1
        && matches!(
            request.mode,
            FitMode::Discover {
                method: DiscoverMethod::Pca { .. },
                ..
            }
        )
    {
        return monopolar(request).map(|result| (result, None));
    }
    let whitener = request.whitener;
    let means = request.layer_means;
    let geometry = whitened_geometry(&request.stacks, whitener)?;
    // The whitened between-node spread `tr(G_L)` per layer: a diagnostic
    // profile over every fit layer, DLS-dropped ones included.
    let node_spread: BTreeMap<usize, f64> = geometry
        .grams
        .iter()
        .map(|(layer, gram)| {
            (
                *layer,
                (0..gram.rows).map(|i| gram.data[i * gram.cols + i]).sum(),
            )
        })
        .collect();
    let resolved = resolve(&mut request, &geometry)?;
    let fit_layers: Vec<usize> = request.stacks.keys().copied().collect();
    (request.progress)(&format!(
        "Fitting RBF interpolant across {} layers...",
        fit_layers.len()
    ));
    let mut layers = BTreeMap::new();
    let mut shares = BTreeMap::new();
    let mut rbf_smoothing = BTreeMap::new();
    let mut node_coords = resolved.node_coords.clone();
    let mut plan_used = None;
    if resolved.effective_fit_mode == "pca" {
        let width = resolved.node_coords.cols;
        let mut raw = BTreeMap::new();
        for layer in &fit_layers {
            let request_frame = frame_request(
                whitener,
                *layer,
                &geometry,
                layer_mean(means, *layer)?,
                resolved.fisher_bases.get(layer),
                width,
            );
            let fit = fit_affine_subspace(&request.stacks[layer], &request_frame, Some(0))?;
            raw.insert(*layer, fit);
        }
        let reads: BTreeMap<usize, Matrix> = raw
            .iter()
            .map(|(l, f)| (*l, f.subspace.read.clone()))
            .collect();
        let kept = compute_dls_axes(&request.stacks, &reads, request.dls.then_some(means));
        for (layer, fit) in raw {
            let axes: Vec<usize> = kept
                .get(&layer)
                .map(|s| s.iter().copied().collect())
                .unwrap_or_default();
            if axes.is_empty() {
                continue;
            }
            let (sub, mu_coords) = if axes.len() < fit.subspace.rank() {
                (
                    fit.subspace.select_axes(&axes)?,
                    fit.mu_coords.select_cols(&axes),
                )
            } else {
                (fit.subspace, fit.mu_coords)
            };
            shares.insert(
                layer,
                subspace_share(&mu_coords, &sub.basis, whitener, layer)?,
            );
            layers.insert(layer, sub);
        }
        // Re-anchor the display layout on neutral: a pure translation.
        let mut cross = vec![0.0; k];
        for layer in &fit_layers {
            let mean = layer_mean(means, *layer)?;
            let shift: Vec<f64> = mean
                .iter()
                .zip(&geometry.centroid_means[layer])
                .map(|(m, c)| m - c)
                .collect();
            let rows = &geometry.rows[layer];
            for (node, slot) in cross.iter_mut().enumerate() {
                *slot += super::subspace::dot(rows.row(node), &shift);
            }
        }
        for value in &mut cross {
            *value /= fit_layers.len() as f64;
        }
        let landmark = neutral_layout_coord(&node_coords, &cross)?;
        node_coords = node_coords.sub_row(&landmark);
    } else {
        let plan = match resolved.rbf_plan.clone() {
            Some(plan) => plan,
            None => RbfPlan::build(&resolved.node_params)?,
        };
        let n_components = resolved.max_subspace_dim.unwrap_or(DEFAULT_N_COMPONENTS);
        for layer in &fit_layers {
            let request_frame = frame_request(
                whitener,
                *layer,
                &geometry,
                layer_mean(means, *layer)?,
                resolved.fisher_bases.get(layer),
                n_components,
            );
            let fit = fit_curved_subspace(
                &request.stacks[layer],
                &plan,
                resolved.curved_smoothing,
                &request_frame,
            )?;
            shares.insert(
                *layer,
                subspace_share(&fit.mu_coords, &fit.subspace.basis, whitener, *layer)?,
            );
            if let Some(info) = fit.rbf {
                rbf_smoothing.insert(*layer, info);
            }
            layers.insert(*layer, fit.subspace);
        }
        plan_used = Some(plan);
    }
    // The centroid rosters and their whitened siblings have no consumer past
    // this point; release them before the row pass.
    drop(geometry);
    request.stacks = BTreeMap::new();
    // Every curved layer's neutral origin (the foot solve reads the mean
    // surface only, so it does not wait for the σ-field).
    let mut origins = BTreeMap::new();
    let sigma_stage = match plan_used {
        Some(plan) => {
            for (layer, sub) in &layers {
                origins.insert(
                    *layer,
                    neutral_origin(
                        sub,
                        &resolved.domain,
                        layer_mean(means, *layer)?,
                        &node_coords,
                    )?,
                );
            }
            (!layers.is_empty()).then(|| SigmaStage {
                layers: layers.keys().copied().collect(),
                plan,
                smoothing: resolved.curved_smoothing.unwrap_or(Smoothing::Auto),
            })
        }
        None => None,
    };
    let manifold = Manifold {
        name: request.name,
        domain: resolved.domain,
        node_labels: request.node_labels,
        node_coords,
        layers,
        feature_space: request.feature_space,
        node_roles: request.node_roles,
        node_kinds: request.node_kinds,
        shares,
        origins,
    };
    let mut result = FitResult {
        manifold,
        effective_fit_mode: resolved.effective_fit_mode,
        node_spread,
        rbf_smoothing,
        sigma_field: BTreeMap::new(),
        topology: resolved.topology,
        diagnostics: resolved.diagnostics,
        spectral_knobs: resolved.spectral_knobs,
    };
    let Some(stage) = sigma_stage else {
        return Ok((result, None));
    };
    let Some(rows) = request.rows.take() else {
        return Ok((result, Some(stage)));
    };
    rows.prepare(stage.layers())?;
    (request.progress)(&format!(
        "Fitting within-node σ-field across {} layers ({k} nodes, retained activation rows)...",
        stage.layers().len()
    ));
    let covariances = reduced_covariances(&result.manifold.layers, rows)?;
    rows.finish();
    result.sigma_field = fit_sigma(&mut result.manifold, stage, &covariances)?;
    Ok((result, None))
}

fn monopolar(request: FitRequest<'_>) -> crate::Result<FitResult> {
    let label = request.node_labels[0].clone();
    let mut directions = BTreeMap::new();
    for (layer, stack) in &request.stacks {
        let mean = layer_mean(request.layer_means, *layer)?;
        directions.insert(
            *layer,
            stack.row(0).iter().zip(mean).map(|(c, m)| c - m).collect(),
        );
    }
    (request.progress)(&format!(
        "Folding monopolar '{label}' − neutral across {} layers...",
        directions.len()
    ));
    let mut manifold = fold_directions_to_subspace(
        &request.name,
        &directions,
        request.layer_means,
        Some(request.whitener),
        &label,
        &request.feature_space,
    )?;
    manifold.node_roles = request.node_roles;
    manifold.node_kinds = request.node_kinds;
    Ok(FitResult {
        manifold,
        effective_fit_mode: "monopolar".into(),
        node_spread: BTreeMap::new(),
        rbf_smoothing: BTreeMap::new(),
        sigma_field: BTreeMap::new(),
        topology: None,
        diagnostics: None,
        spectral_knobs: None,
    })
}

/// σ-field rows already in memory: `rows[layer]` is every node's rows
/// stacked in node order (`Σ node_sizes × D`, row-major). The browser
/// binding and the fixture set use it; Python streams from its store.
#[derive(Clone, Debug, Default)]
pub struct MemoryRows {
    pub node_sizes: Vec<usize>,
    pub rows: BTreeMap<usize, Vec<f32>>,
}

impl RowSource for MemoryRows {
    fn node_sizes(&self) -> Vec<usize> {
        self.node_sizes.clone()
    }

    fn stream(
        &mut self,
        layer: usize,
        sink: &mut dyn FnMut(&[f32], usize) -> crate::Result<()>,
    ) -> crate::Result<()> {
        let data = self.rows.get(&layer).ok_or_else(|| {
            CoreError::new(ErrorKind::Value, format!("no σ rows for layer {layer}"))
        })?;
        sink(data, self.node_sizes.iter().sum())
    }
}

impl SigmaRows for MemoryRows {
    fn prepare(&mut self, layers: &[usize]) -> crate::Result<()> {
        let total: usize = self.node_sizes.iter().sum();
        for layer in layers {
            let data = self.rows.get(layer).ok_or_else(|| {
                CoreError::new(ErrorKind::Value, format!("no σ rows for layer {layer}"))
            })?;
            if total == 0 || !data.len().is_multiple_of(total) {
                return Err(CoreError::new(
                    ErrorKind::Value,
                    format!(
                        "layer {layer}: {} σ values do not split into {total} rows",
                        data.len()
                    ),
                ));
            }
        }
        Ok(())
    }

    fn finish(&mut self) {}
}
