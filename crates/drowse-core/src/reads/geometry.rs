//! The geometry read family: a fitted manifold read as a whitened probe.
//!
//! [`GeometryProbe::attach`] is the attach-time algebra, run once per probe
//! off the hot path: per layer the subspace-restricted inverse covariance
//! `M_R = B Σ⁻¹ Bᵀ`, its Cholesky factor and inverse, the node values in
//! reduced and whitened coordinates, the neutral anchor in the same metric,
//! `Σ⁻¹ mean` and (flat layers) the affine reduced→domain map; then the
//! share weights, each candidate's soft-assignment bandwidth `τ` with its
//! log-volume bias `−R·log τ`, and the `@label` distance scale. A host
//! executor (torch on the device, the browser later) uploads these as they
//! are; nothing here reads a model weight.
//!
//! [`GeometryProbe::read`] is the same read on the host in f64: the
//! reference the torch engines are checked against, and the browser's
//! geometry read from a residual readback (DESIGN.md §2.5). A read's
//! nearest-node ranking and soft assignment ([`rank_nearest`],
//! [`assignment_probabilities`], [`rank_largest`]) and its gate scalars
//! ([`Reading::value`]) are this module's too.
//!
//! Every reading is share-weighted across the layers a read saw: each
//! layer's term is mapped to the domain first, then averaged with the fit's
//! Mahalanobis shares renormalized over those layers. Arrays are stored f32
//! and computed in f64.

use std::collections::BTreeMap;

use crate::error::{CoreError, ErrorKind};
use crate::fit::domain::Domain;
use crate::fit::invert::{InvertOptions, SurfaceView, invert};
use crate::fit::linalg;
use crate::fit::manifold::Manifold;
use crate::fit::math;
use crate::fit::subspace::{Matrix, Subspace, dot, eval_rbf};
use crate::fit::whitener::Whitener;
use crate::program::Rows;
use crate::pyfmt::str_repr;
use crate::reads::gate::Channel;

/// The default number of nearest candidates a reading lists.
pub const DEFAULT_NEAREST_TOP_N: i64 = 3;
/// The virtual candidate at the frame's neutral anchor. It competes in the
/// nearest ranking and the soft assignment unless the manifold has a real
/// node of that name, which then owns it.
pub const NEUTRAL_LABEL: &str = "neutral";
/// Floor for a layer's share weight, so a degenerate share cannot zero the
/// cross-layer weighting.
pub const MIN_SHARE_WEIGHT: f64 = 1e-6;
/// Guard for the fraction's and the distances' denominators.
pub const FRACTION_EPSILON: f64 = 1e-8;
/// Samples per axis of a curved surface's inspector overlay.
pub const OVERLAY_RESOLUTION: usize = 24;

fn value_error(message: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::Value, message)
}

fn rows_of(m: &Matrix) -> Rows {
    Rows::from_f64(m.rows, m.cols, &m.data)
}

fn matrix_of(rows: &Rows) -> Matrix {
    Matrix {
        rows: rows.rows,
        cols: rows.cols,
        data: rows.data.iter().map(|v| f64::from(*v)).collect(),
    }
}

fn f32s(values: &[f64]) -> Vec<f32> {
    values.iter().map(|v| *v as f32).collect()
}

fn f64s(values: &[f32]) -> Vec<f64> {
    values.iter().map(|v| f64::from(*v)).collect()
}

/// The lower median (`torch.median`): the smaller middle value of an even
/// count. `None` for no values.
pub fn lower_median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    Some(sorted[(sorted.len() - 1) / 2])
}

/// One probed layer's attach-time factors.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeLayer {
    pub layer: usize,
    pub rank: usize,
    /// The layer's Mahalanobis share, normalized over the probe's layers.
    pub share: f64,
    /// The fit's raw share (the inspector shows it).
    pub raw_share: f64,
    /// `Σ⁻¹ mean` (`D`): a read centers the shared `Σ⁻¹h` with one subtract.
    pub s_mean: Vec<f32>,
    /// `M_R⁻¹` (`R × R`), `M_R = B Σ⁻¹ Bᵀ`.
    pub m_r_inv: Rows,
    /// The lower Cholesky factor of `M_R` (`R × R`): a reduced coordinate
    /// `c` is `cᵀ chol` in the whitened frame.
    pub chol: Rows,
    /// The nodes' reduced coordinates (`K × R`).
    pub node_reduced: Rows,
    /// The nodes in the whitened frame (`K × R`).
    pub node_white: Rows,
    /// The neutral anchor in the whitened frame (`R`): zero for a flat
    /// layer, the baked origin's surface point for a curved one.
    pub neutral_white: Vec<f32>,
    /// A flat layer's reduced→domain map: `domain = S c + b`, `S` `n × R`.
    pub coord_map: Option<(Rows, Vec<f32>)>,
}

impl ProbeLayer {
    /// The nodes then (when injected) the neutral anchor, whitened
    /// (`Kc × R`): the candidates a read measures distances to.
    pub fn candidates_white(&self, inject_neutral: bool) -> Rows {
        let mut out = self.node_white.clone();
        if inject_neutral {
            out.data.extend_from_slice(&self.neutral_white);
            out.rows += 1;
        }
        out
    }
}

/// A manifold attached as a geometry probe.
#[derive(Clone, Debug, PartialEq)]
pub struct GeometryProbe {
    pub name: String,
    pub manifold: String,
    pub domain: Domain,
    pub is_affine: bool,
    pub node_labels: Vec<String>,
    /// Authoring node coordinates (`K × n`), the foot solve's seeds.
    pub node_coords: Rows,
    /// The nodes then, when injected, [`NEUTRAL_LABEL`].
    pub candidate_labels: Vec<String>,
    pub inject_neutral: bool,
    /// The requested nearest count (negative counts back from `Kc`).
    pub top_n: i64,
    /// In the manifold's layer order (ascending).
    pub layers: Vec<ProbeLayer>,
    /// Each candidate's soft-assignment bandwidth `τ` in the whitened metric.
    pub tau: Option<Vec<f32>>,
    /// `−R·log τ` per candidate.
    pub logvol_bias: Option<Vec<f32>>,
    /// The median node bandwidth: `@label` distances are reported in it.
    pub label_scale: f64,
    /// Every curved layer carries a σ-field (raw-space curved fits do,
    /// SAE-space ones and flat fits do not).
    pub has_sigma: bool,
}

/// Each embedded point's unit-box normalization (`SurfaceView::normalized`
/// for coordinates already embedded).
fn normalize_embedded(sub: &Subspace, embedded: &[f64]) -> Vec<f64> {
    embedded
        .iter()
        .zip(&sub.coord_offset)
        .zip(&sub.coord_scale)
        .map(|((e, o), s)| (e - o) / s)
        .collect()
}

/// A subspace's reduced coordinates (in its write rows) at embedded points
/// (`N × m`): the surface for a curved layer, the authoring→reduced map for
/// a flat one.
fn reduced_at(sub: &Subspace, embedded: &Matrix) -> Matrix {
    let r = sub.rank();
    let mut out = Matrix::zeros(embedded.rows, r);
    for row in 0..embedded.rows {
        let e = embedded.row(row);
        let value = match &sub.surface {
            Some(s) => eval_rbf(
                &s.node_params,
                &s.rbf_weights,
                &s.poly_coeffs,
                &normalize_embedded(sub, e),
            ),
            None => match &sub.affine_map {
                None => e.to_vec(),
                Some(map) => (0..r)
                    .map(|j| (0..map.rows).map(|i| e[i] * map.at(i, j)).sum())
                    .collect(),
            },
        };
        out.row_mut(row).copy_from_slice(&value);
    }
    out
}

/// `(eval_at(e) − mean)·readᵀ` at embedded points: a surface point's reduced
/// coordinates read back through the layer's read rows (`B·readᵀ ≈ I`).
fn read_back(sub: &Subspace, embedded: &Matrix) -> Matrix {
    let reduced = reduced_at(sub, embedded);
    let cross = sub.basis.mul_t(&sub.read); // R × R: B readᵀ
    reduced.mul(&cross)
}

/// `rows · chol` (row vectors through the lower Cholesky factor).
fn whiten_rows(rows: &Matrix, chol: &Matrix) -> Matrix {
    rows.mul(chol)
}

fn embedded_nodes(manifold: &Manifold) -> Matrix {
    let domain = &manifold.domain;
    let k = manifold.node_coords.rows;
    let m = domain.embed_dim();
    let mut out = Matrix::zeros(k, m);
    for node in 0..k {
        let e = domain.embed(&domain.clamp(manifold.node_coords.row(node)));
        out.row_mut(node).copy_from_slice(&e);
    }
    out
}

/// Minimum-norm least squares `A x = B` (`A` `rows × cols`, `B` `rows × k`)
/// through the pseudo-inverse of `AᵀA`; singular values below the fp32
/// rank tolerance (`max(rows, cols)·ε_f32·σ_max`, `torch.linalg.lstsq`'s)
/// count as zero.
fn lstsq(a: &Matrix, b: &Matrix) -> crate::Result<Matrix> {
    let n = a.cols;
    let ata = a.transpose().mul(a);
    let (values, vectors) = linalg::symmetric_eigen(&ata.data, n)?;
    let sigma_max = values.first().copied().unwrap_or(0.0).max(0.0).sqrt();
    let cutoff = (a.rows.max(a.cols) as f64) * f64::from(f32::EPSILON) * sigma_max;
    let atb = a.transpose().mul(b); // n × k
    let mut x = Matrix::zeros(n, b.cols);
    for (j, lambda) in values.iter().enumerate() {
        if lambda.max(0.0).sqrt() <= cutoff || *lambda <= 0.0 {
            continue;
        }
        let v: Vec<f64> = (0..n).map(|i| vectors[i * n + j]).collect();
        for col in 0..b.cols {
            let proj: f64 = (0..n).map(|i| v[i] * atb.at(i, col)).sum::<f64>() / lambda;
            for (i, vi) in v.iter().enumerate() {
                x.data[i * b.cols + col] += vi * proj;
            }
        }
    }
    Ok(x)
}

impl GeometryProbe {
    /// Attach `manifold` as the probe `name`: every factor a read needs,
    /// under `whitener`, which must cover every fitted layer (reads are
    /// Mahalanobis-only; there is no Euclidean readout).
    pub fn attach(
        name: &str,
        manifold: &Manifold,
        whitener: Option<&Whitener>,
        top_n: i64,
    ) -> crate::Result<GeometryProbe> {
        let k = manifold.node_labels.len();
        if manifold.node_coords.data.is_empty() || k == 0 {
            return Err(value_error(format!(
                "manifold {} carries no node coords / labels",
                str_repr(&manifold.name)
            )));
        }
        if manifold.layers.is_empty() {
            return Err(value_error(format!(
                "manifold {} has no fitted layers",
                str_repr(&manifold.name)
            )));
        }
        let mut raw_shares = Vec::with_capacity(manifold.layers.len());
        for layer in manifold.layers.keys() {
            let share = manifold.shares.get(layer).copied().unwrap_or(f64::NAN);
            if !share.is_finite() || share <= 0.0 {
                return Err(value_error(
                    "manifold probe shares must be finite and positive",
                ));
            }
            raw_shares.push(share);
        }
        let covering = whitener.filter(|w| manifold.layers.keys().all(|layer| w.contains(*layer)));
        let Some(whitener) = covering else {
            let listed: Vec<String> = manifold.layers.keys().map(usize::to_string).collect();
            return Err(CoreError::new(
                ErrorKind::Whitener,
                format!(
                    "subspace probe reads require a Mahalanobis whitener covering every fit \
                     layer [{}]; regenerate the neutral activation cache for this model (the \
                     Euclidean path is gone)",
                    listed.join(", ")
                ),
            ));
        };
        let total: f64 = raw_shares.iter().map(|w| w.max(MIN_SHARE_WEIGHT)).sum();
        let inject_neutral = !manifold.node_labels.iter().any(|l| l == NEUTRAL_LABEL);
        let mut candidate_labels = manifold.node_labels.clone();
        if inject_neutral {
            candidate_labels.push(NEUTRAL_LABEL.to_owned());
        }
        let embedded = embedded_nodes(manifold);
        let mut layers = Vec::with_capacity(manifold.layers.len());
        for ((layer, sub), raw_share) in manifold.layers.iter().zip(&raw_shares) {
            layers.push(attach_layer(
                manifold,
                whitener,
                *layer,
                sub,
                &embedded,
                raw_share.max(MIN_SHARE_WEIGHT) / total,
                *raw_share,
            )?);
        }
        let is_affine = manifold.layers.values().all(Subspace::is_affine);
        let has_sigma = !is_affine
            && manifold.layers.values().all(|sub| {
                sub.surface
                    .as_ref()
                    .is_some_and(|s| s.sigma_rbf_weights.is_some() && s.sigma_poly_coeffs.is_some())
            });
        let mut probe = GeometryProbe {
            name: name.to_owned(),
            manifold: manifold.name.clone(),
            domain: manifold.domain.clone(),
            is_affine,
            node_labels: manifold.node_labels.clone(),
            node_coords: rows_of(&manifold.node_coords),
            candidate_labels,
            inject_neutral,
            top_n,
            layers,
            tau: None,
            logvol_bias: None,
            label_scale: 1.0,
            has_sigma,
        };
        probe.fit_bandwidths(manifold, &embedded);
        Ok(probe)
    }

    /// Each candidate's bandwidth `τ`, its log-volume bias and the label
    /// scale.
    ///
    /// `τ` is in the whitened metric the distances use, share-weighted
    /// across layers: a curved layer with a σ-field maps each node's tube
    /// thickness into it by the isotropic scale `√(tr M_R / R)` (neutral
    /// takes the median node's); otherwise each node's nearest-neighbour
    /// whitened distance, so a dense cluster assigns sharply and an isolated
    /// node softly (neutral takes its own nearest node's). `−R·log τ` is the
    /// isotropic Gaussian's normalization: without it a diffuse candidate
    /// swallows probability from far away. The label scale is the median
    /// node `τ`, a single per-probe constant, so `@label` distances read in
    /// typical label spacings without reordering `nearest`.
    fn fit_bandwidths(&mut self, manifold: &Manifold, embedded: &Matrix) {
        let k = self.node_labels.len();
        let kc = self.candidate_labels.len();
        let mut acc = vec![0.0; kc];
        let mut wsum = 0.0;
        for (layer, sub) in self.layers.iter().zip(manifold.layers.values()) {
            let node_white = matrix_of(&layer.node_white);
            let r = layer.rank;
            let mut band: Vec<f64>;
            let neutral: f64;
            let sigma = sub.surface.as_ref().and_then(|s| {
                Some((
                    &s.node_params,
                    s.sigma_rbf_weights.as_ref()?,
                    s.sigma_poly_coeffs.as_ref()?,
                ))
            });
            if let Some((params, weights, poly)) = sigma {
                let chol = matrix_of(&layer.chol);
                let m_r = chol.mul_t(&chol);
                let trace: f64 = (0..r).map(|i| m_r.at(i, i)).sum();
                let scale = (trace / r.max(1) as f64).max(1e-12).sqrt();
                band = (0..k)
                    .map(|node| {
                        let norm = normalize_embedded(sub, embedded.row(node));
                        math::exp(eval_rbf(params, weights, poly, &norm)[0]) * scale
                    })
                    .collect();
                neutral = lower_median(&band).unwrap_or(1.0);
            } else {
                band = vec![1.0; k];
                if k >= 2 {
                    for (a, slot) in band.iter_mut().enumerate() {
                        *slot = (0..k)
                            .filter(|b| *b != a)
                            .map(|b| distance(node_white.row(a), node_white.row(b)))
                            .fold(f64::INFINITY, f64::min);
                    }
                }
                neutral = if self.inject_neutral {
                    let anchor = f64s(&layer.neutral_white);
                    (0..k)
                        .map(|node| distance(node_white.row(node), &anchor))
                        .fold(f64::INFINITY, f64::min)
                } else {
                    lower_median(&band).unwrap_or(1.0)
                };
            }
            if self.inject_neutral {
                band.push(neutral);
            }
            for (slot, value) in acc.iter_mut().zip(&band) {
                *slot += value * layer.share;
            }
            wsum += layer.share;
        }
        if wsum > MIN_SHARE_WEIGHT {
            for slot in &mut acc {
                *slot /= wsum;
            }
        }
        let median = lower_median(&acc).unwrap_or(0.0).max(1e-6);
        let tau: Vec<f64> = acc.iter().map(|v| v.max(1e-3 * median)).collect();
        // fp32, as the executors read it.
        let tau32 = f32s(&tau);
        let rank = self.layers[0].rank as f64;
        let logvol: Vec<f32> = tau32
            .iter()
            .map(|t| (-rank * math::ln(f64::from(*t))) as f32)
            .collect();
        let node_tau: Vec<f64> = tau32.iter().take(k).map(|t| f64::from(*t)).collect();
        self.label_scale = lower_median(&node_tau)
            .map(|m| m.max(FRACTION_EPSILON))
            .unwrap_or(1.0);
        self.tau = Some(tau32);
        self.logvol_bias = Some(logvol);
    }

    /// The candidate a label names (a duplicated node label names its last
    /// node), or `None`.
    pub fn candidate(&self, label: &str) -> Option<usize> {
        self.candidate_labels.iter().rposition(|l| l == label)
    }

    /// How many candidates a reading lists: the request, counted back from
    /// `Kc` when negative, within `[0, Kc]`.
    pub fn top_n(&self) -> usize {
        let kc = self.candidate_labels.len() as i64;
        let n = if self.top_n >= 0 {
            self.top_n
        } else {
            kc + self.top_n
        };
        n.clamp(0, kc) as usize
    }

    /// The probe's intrinsic dimension (its coordinate count).
    pub fn intrinsic_dim(&self) -> usize {
        self.domain.intrinsic_dim()
    }

    /// Whether the soft assignment has its bandwidths (one per candidate).
    pub fn has_assignment(&self) -> bool {
        let kc = self.candidate_labels.len();
        matches!((&self.tau, &self.logvol_bias), (Some(t), Some(l)) if t.len() == kc && l.len() == kc)
    }

    pub fn layer(&self, layer: usize) -> Option<&ProbeLayer> {
        self.layers.iter().find(|l| l.layer == layer)
    }
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

fn attach_layer(
    manifold: &Manifold,
    whitener: &Whitener,
    layer: usize,
    sub: &Subspace,
    embedded: &Matrix,
    share: f64,
    raw_share: f64,
) -> crate::Result<ProbeLayer> {
    let r = sub.rank();
    let d = sub.dim();
    let node_reduced = match (&sub.node_coords, sub.is_affine()) {
        (Some(coords), true) => coords.clone(),
        _ => read_back(sub, embedded),
    };
    let m_r = whitener.subspace_gram(layer, &sub.basis.data, r)?;
    let chol = match linalg::cholesky(&m_r, r)? {
        Some(chol) => chol,
        None => {
            let mean_diag = (0..r).map(|i| m_r[i * r + i]).sum::<f64>() / r as f64;
            let jitter = 1e-8 * mean_diag.max(1e-12);
            let mut regular = m_r.clone();
            for i in 0..r {
                regular[i * r + i] += jitter;
            }
            linalg::cholesky(&regular, r)?.ok_or_else(|| {
                CoreError::new(
                    ErrorKind::Whitener,
                    format!("layer {layer}: the subspace Gram is not positive definite"),
                )
            })?
        }
    };
    let m_r_inv = Matrix {
        rows: r,
        cols: r,
        data: linalg::cholesky_inverse(&chol, r),
    };
    let chol = Matrix {
        rows: r,
        cols: r,
        data: chol,
    };
    let coord_map = if sub.is_affine() {
        Some(affine_coord_map(manifold, whitener, layer, sub, &m_r_inv)?)
    } else {
        None
    };
    let neutral_white = if sub.is_affine() {
        vec![0.0; r]
    } else {
        let origin = manifold.origins.get(&layer).ok_or_else(|| {
            value_error(format!(
                "manifold {} has no origin for curved layer {layer}",
                str_repr(&manifold.name)
            ))
        })?;
        let domain = &manifold.domain;
        let e = domain.embed(&domain.clamp(origin));
        let point = Matrix {
            rows: 1,
            cols: e.len(),
            data: e,
        };
        whiten_rows(&read_back(sub, &point), &chol).data
    };
    let s_mean = whitener.apply_inv(layer, &sub.mean, d)?;
    let node_white = whiten_rows(&node_reduced, &chol);
    Ok(ProbeLayer {
        layer,
        rank: r,
        share,
        raw_share,
        s_mean: f32s(&s_mean),
        m_r_inv: rows_of(&m_r_inv),
        chol: rows_of(&chol),
        node_reduced: rows_of(&node_reduced),
        node_white: rows_of(&node_white),
        neutral_white: f32s(&neutral_white),
        coord_map: coord_map.map(|(s, b)| (rows_of(&s), f32s(&b))),
    })
}

/// A flat layer's least-squares affine map from whitened M-orthogonal
/// reduced coordinates `c_k = M_R⁻¹ B Σ⁻¹ (v_k − mean)` to each node's
/// domain coordinates: `domain = S c + b`. One node (a monopolar ray) maps
/// through the origin, neutral to 0.
fn affine_coord_map(
    manifold: &Manifold,
    whitener: &Whitener,
    layer: usize,
    sub: &Subspace,
    m_r_inv: &Matrix,
) -> crate::Result<(Matrix, Vec<f64>)> {
    let coords = sub.node_coords.as_ref().ok_or_else(|| {
        value_error(format!(
            "manifold {} layer {layer} is flat but carries no node coords",
            str_repr(&manifold.name)
        ))
    })?;
    let r = sub.rank();
    let d = sub.dim();
    let k = coords.rows;
    let n = manifold.domain.intrinsic_dim();
    let centered = coords.mul(&sub.basis); // K × D
    let s_centered = whitener.apply_inv(layer, &centered.data, d)?;
    let s_centered = Matrix {
        rows: k,
        cols: d,
        data: s_centered,
    };
    let g = s_centered.mul_t(&sub.basis); // K × R
    let c = g.mul_t(m_r_inv); // K × R (M_R⁻¹ symmetric)
    let mut target = Matrix::zeros(k, n);
    for node in 0..k {
        let row = manifold.node_coords.row(node);
        target.row_mut(node).copy_from_slice(&row[..n]);
    }
    if k == 1 {
        let c0 = c.row(0);
        let denom = dot(c0, c0).max(FRACTION_EPSILON);
        let mut s = Matrix::zeros(n, r);
        for i in 0..n {
            for j in 0..r {
                s.data[i * r + j] = target.at(0, i) * c0[j] / denom;
            }
        }
        return Ok((s, vec![0.0; n]));
    }
    let mut design = Matrix::zeros(k, r + 1);
    for node in 0..k {
        design.row_mut(node)[..r].copy_from_slice(c.row(node));
        design.data[node * (r + 1) + r] = 1.0;
    }
    let solution = lstsq(&design, &target)?; // (R + 1) × n
    let mut s = Matrix::zeros(n, r);
    for i in 0..n {
        for j in 0..r {
            s.data[i * r + j] = solution.at(j, i);
        }
    }
    let b = (0..n).map(|i| solution.at(r, i)).collect();
    Ok((s, b))
}

// ---------------------------------------------------------------------------
// The inspector's geometry payload
// ---------------------------------------------------------------------------

/// A curved surface sampled into the whitened frame.
#[derive(Clone, Debug, PartialEq)]
pub enum Overlay {
    /// One-dimensional: `S × R` points along the curve.
    Curve(Rows),
    /// Two-dimensional: `nu·nv × R` points on an `nu × nv` grid.
    Surface { points: Rows, grid: (usize, usize) },
}

/// One layer of the inspector plot, in the whitened frame the reads use.
#[derive(Clone, Debug, PartialEq)]
pub struct PayloadLayer {
    pub layer: usize,
    pub rank: usize,
    pub is_affine: bool,
    pub node_white: Rows,
    pub neutral_white: Vec<f32>,
    /// The node cloud's top principal axes (`R × min(K, R, 3)`, columns
    /// sign-oriented), when `R ≥ 3` and `K ≥ 2`.
    pub pca_rotation: Option<Rows>,
    pub explained_variance: Option<Vec<f64>>,
    pub share: f64,
    pub overlay: Option<Overlay>,
}

impl GeometryProbe {
    /// The inspector's static plot: per layer the nodes and the neutral
    /// anchor whitened, the node cloud's principal axes for `R ≥ 3`, and a
    /// one- or two-dimensional curved box surface sampled into the same
    /// frame when it lives in a higher rank.
    pub fn geometry(&self, manifold: &Manifold) -> crate::Result<Vec<PayloadLayer>> {
        let n = self.intrinsic_dim();
        let mut out = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let sub = manifold
                .layers
                .get(&layer.layer)
                .ok_or_else(|| value_error(format!("manifold has no layer {}", layer.layer)))?;
            let r = layer.rank;
            let k = layer.node_white.rows;
            let (pca_rotation, explained_variance) = if r >= 3 && k >= 2 {
                principal_axes(&matrix_of(&layer.node_white))?
            } else {
                (None, None)
            };
            let overlay = match &self.domain {
                Domain::Box(axes) if !sub.is_affine() && (n == 1 || n == 2) && n < r => Some(
                    sample_overlay(sub, &self.domain, axes, &matrix_of(&layer.chol)),
                ),
                _ => None,
            };
            out.push(PayloadLayer {
                layer: layer.layer,
                rank: r,
                is_affine: sub.is_affine(),
                node_white: layer.node_white.clone(),
                neutral_white: layer.neutral_white.clone(),
                pca_rotation,
                explained_variance,
                share: layer.raw_share,
                overlay,
            });
        }
        Ok(out)
    }
}

/// The top `min(K, R, 3)` principal axes of a node cloud (`K × R`) as
/// columns, each oriented so its largest-magnitude entry is positive, and
/// their shares of the total variance.
fn principal_axes(nodes: &Matrix) -> crate::Result<(Option<Rows>, Option<Vec<f64>>)> {
    let (k, r) = (nodes.rows, nodes.cols);
    let centered = nodes.sub_row(&nodes.mean_rows());
    let gram = centered.transpose().mul(&centered);
    let (values, vectors) = linalg::symmetric_eigen(&gram.data, r)?;
    let total = values.iter().map(|v| v.max(0.0)).sum::<f64>().max(1e-12);
    let count = k.min(r).min(3);
    let mut rotation = Matrix::zeros(r, count);
    for col in 0..count {
        let mut v: Vec<f64> = (0..r).map(|i| vectors[i * r + col]).collect();
        if linalg::normalize_and_orient(&mut v).is_err() {
            return Ok((None, None));
        }
        for (i, value) in v.iter().enumerate() {
            rotation.data[i * count + col] = *value;
        }
    }
    let shares = values[..count].iter().map(|v| v.max(0.0) / total).collect();
    Ok((Some(rows_of(&rotation)), Some(shares)))
}

fn axis_grid(axis: &crate::fit::domain::BoxAxis) -> Vec<f64> {
    let res = OVERLAY_RESOLUTION;
    if axis.periodic {
        (0..res)
            .map(|i| axis.period * i as f64 / res as f64)
            .collect()
    } else {
        (0..res)
            .map(|i| axis.lo + (axis.hi - axis.lo) * i as f64 / (res - 1) as f64)
            .collect()
    }
}

fn sample_overlay(
    sub: &Subspace,
    domain: &Domain,
    axes: &[crate::fit::domain::BoxAxis],
    chol: &Matrix,
) -> Overlay {
    let whiten = |points: &[Vec<f64>]| -> Rows {
        let m = domain.embed_dim();
        let mut embedded = Matrix::zeros(points.len(), m);
        for (row, p) in points.iter().enumerate() {
            embedded
                .row_mut(row)
                .copy_from_slice(&domain.embed(&domain.clamp(p)));
        }
        rows_of(&whiten_rows(&read_back(sub, &embedded), chol))
    };
    if axes.len() == 1 {
        let points: Vec<Vec<f64>> = axis_grid(&axes[0]).into_iter().map(|u| vec![u]).collect();
        return Overlay::Curve(whiten(&points));
    }
    let (gu, gv) = (axis_grid(&axes[0]), axis_grid(&axes[1]));
    let points: Vec<Vec<f64>> = gu
        .iter()
        .flat_map(|u| gv.iter().map(move |v| vec![*u, *v]))
        .collect();
    Overlay::Surface {
        points: whiten(&points),
        grid: (gu.len(), gv.len()),
    }
}

// ---------------------------------------------------------------------------
// Ranking: nearest and soft assignment
// ---------------------------------------------------------------------------

/// The `top_n` nearest candidates by raw whitened distance, each reported
/// in label spacings (`dist / label_scale`). Ties keep candidate order.
pub fn rank_nearest(distances: &[f64], top_n: usize, label_scale: f64) -> Vec<(usize, f64)> {
    let scale = label_scale.max(FRACTION_EPSILON);
    let mut order: Vec<usize> = (0..distances.len()).collect();
    order.sort_by(|a, b| distances[*a].total_cmp(&distances[*b]).then(a.cmp(b)));
    order
        .into_iter()
        .take(top_n)
        .map(|c| (c, distances[c] / scale))
        .collect()
}

/// The soft assignment `softmax(−d²/(2τ²) − R·log τ)` over candidates: the
/// isotropic Gaussian-mixture posterior with a uniform node prior.
pub fn assignment_probabilities(distances: &[f64], tau: &[f32], logvol_bias: &[f32]) -> Vec<f64> {
    let logits: Vec<f64> = distances
        .iter()
        .zip(tau)
        .zip(logvol_bias)
        .map(|((d, t), b)| {
            let t = f64::from(*t);
            -(d * d) / (2.0 * (t * t).max(FRACTION_EPSILON)) + f64::from(*b)
        })
        .collect();
    let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|l| math::exp(l - top)).collect();
    let total: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / total).collect()
}

/// The `top_n` largest values with their indices. Ties keep index order.
pub fn rank_largest(values: &[f64], top_n: usize) -> Vec<(usize, f64)> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|a, b| values[*b].total_cmp(&values[*a]).then(a.cmp(b)));
    order
        .into_iter()
        .take(top_n)
        .map(|c| (c, values[c]))
        .collect()
}

/// Per-axis depth center of mass and spread of a per-layer coordinate
/// trace: mass `w_L·|coord_L[axis]|` at depth `L / denom`. Empty when the
/// trace is empty or `denom ≤ 0`; a massless axis reads `(0, 0)`.
pub fn depth_stats(layers: &[(usize, f64, &[f64])], denom: f64) -> (Vec<f64>, Vec<f64>) {
    if layers.is_empty() || denom <= 0.0 {
        return (Vec::new(), Vec::new());
    }
    let n_dim = layers.iter().map(|(_, _, c)| c.len()).max().unwrap_or(0);
    let mut coms = Vec::with_capacity(n_dim);
    let mut spreads = Vec::with_capacity(n_dim);
    for axis in 0..n_dim {
        let masses: Vec<(f64, f64)> = layers
            .iter()
            .filter(|(_, _, c)| axis < c.len())
            .map(|(layer, w, c)| (w * c[axis].abs(), *layer as f64 / denom))
            .collect();
        let total: f64 = masses.iter().map(|(m, _)| m).sum();
        if total <= 1e-12 {
            coms.push(0.0);
            spreads.push(0.0);
            continue;
        }
        let com = masses.iter().map(|(m, d)| m * d).sum::<f64>() / total;
        let var = masses
            .iter()
            .map(|(m, d)| m * (d - com) * (d - com))
            .sum::<f64>();
        coms.push(com);
        spreads.push((var / total).max(0.0).sqrt());
    }
    (coms, spreads)
}

// ---------------------------------------------------------------------------
// The host read
// ---------------------------------------------------------------------------

/// What a read computes beyond the fraction (and a flat probe's coords).
#[derive(Clone, Copy, Debug, Default)]
pub struct ReadRequest {
    /// Run a curved probe's foot solve (its coordinates; required for
    /// membership and traces).
    pub foot: bool,
    /// The per-candidate distances (nearest, assignment, `@`/`~` gates).
    pub distances: bool,
    /// The per-layer terms and, with `n_layers`, the depth statistics.
    pub traces: bool,
    /// The per-layer whitened queries (the inspector's trail).
    pub subspace: bool,
    /// The model's block count: the depth axis is `L / (n_layers − 1)`.
    pub n_layers: Option<usize>,
}

impl ReadRequest {
    /// Every channel: a full reading.
    pub fn full(n_layers: Option<usize>) -> Self {
        Self {
            foot: true,
            distances: true,
            traces: true,
            subspace: false,
            n_layers,
        }
    }
}

/// One layer's terms of a reading.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerTerms {
    pub layer: usize,
    pub fraction: f64,
    /// Domain coordinates (flat) or the foot's authoring coordinates
    /// (curved, when solved).
    pub coords: Vec<f64>,
    /// The normalized off-surface distance (0 for a flat layer).
    pub residual: f64,
    /// The whitened query `cᵀ chol` (`R`).
    pub query: Vec<f64>,
}

/// A probe read at one state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reading {
    /// The probe layers the read saw, in layer order (empty: no reading).
    pub layers: Vec<LayerTerms>,
    pub fraction: f64,
    /// `None` when not computed (a curved read without its foot).
    pub coords: Option<Vec<f64>>,
    pub residual: f64,
    pub membership: f64,
    /// Share-weighted raw whitened distance per candidate.
    pub distances: Option<Vec<f64>>,
    /// The soft assignment per candidate (with distances and bandwidths).
    pub probabilities: Option<Vec<f64>>,
    pub depth_com: Vec<f64>,
    pub depth_spread: Vec<f64>,
    /// A curved read's feet per layer read (carry them to warm-start the
    /// next sequential read).
    pub feet: Vec<Vec<f64>>,
}

impl Reading {
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// The nearest candidates, distances in label spacings.
    pub fn nearest(&self, probe: &GeometryProbe) -> Vec<(usize, f64)> {
        self.distances
            .as_ref()
            .map(|d| rank_nearest(d, probe.top_n(), probe.label_scale))
            .unwrap_or_default()
    }

    /// The most probable candidates.
    pub fn assignment(&self, probe: &GeometryProbe) -> Vec<(usize, f64)> {
        self.probabilities
            .as_ref()
            .map(|p| rank_largest(p, probe.top_n()))
            .unwrap_or_default()
    }

    /// The gate scalar `channel` reads, or `None` when this reading does not
    /// carry it (an empty read, an axis past the domain, an unknown label,
    /// an assignment without bandwidths): the gate stays inactive.
    pub fn value(&self, probe: &GeometryProbe, channel: &Channel) -> Option<f64> {
        if self.is_empty() {
            return None;
        }
        match channel {
            Channel::Axis { index } => self.coords.as_ref()?.get(*index).copied(),
            Channel::Fraction => Some(self.fraction),
            Channel::Membership => Some(self.membership),
            Channel::Distance { label } => {
                let candidate = probe.candidate(label)?;
                let d = self.distances.as_ref()?.get(candidate)?;
                Some(-(d / probe.label_scale.max(FRACTION_EPSILON)))
            }
            Channel::Assignment { label } => {
                let candidate = probe.candidate(label)?;
                self.probabilities.as_ref()?.get(candidate).copied()
            }
        }
    }
}

impl GeometryProbe {
    /// Read the probe at one state: `hidden` holds the residual row at each
    /// captured layer, and the read sees the probe layers among them.
    /// `manifold` is the one attached (its means, bases and surfaces) and
    /// `whitener` the one attached under. `warm` carries a curved probe's
    /// feet from the previous sequential read, aligned with the layers this
    /// read sees; `None` solves cold.
    pub fn read(
        &self,
        manifold: &Manifold,
        whitener: &Whitener,
        hidden: &BTreeMap<usize, Vec<f64>>,
        request: ReadRequest,
        warm: Option<&[Vec<f64>]>,
    ) -> crate::Result<Reading> {
        let seen: Vec<&ProbeLayer> = self
            .layers
            .iter()
            .filter(|l| hidden.contains_key(&l.layer))
            .collect();
        if seen.is_empty() {
            return Ok(Reading::default());
        }
        let weight_total: f64 = seen.iter().map(|l| l.share).sum();
        let weights: Vec<f64> = seen.iter().map(|l| l.share / weight_total).collect();
        let domain = &self.domain;
        let kc = self.candidate_labels.len();
        let foot = !self.is_affine && (request.foot || request.traces);
        let mut terms = Vec::with_capacity(seen.len());
        let mut distances = request.distances.then(|| vec![0.0; kc]);
        let mut fraction = 0.0;
        let mut coord_sum: Option<Vec<f64>> = None;
        let mut membership = 0.0;
        let mut residual = 0.0;
        let mut feet = Vec::new();
        let mut reference = 0;
        for (i, (layer, w)) in seen.iter().zip(&weights).enumerate() {
            if *w > weights[reference] {
                reference = i;
            }
            let sub = manifold
                .layers
                .get(&layer.layer)
                .ok_or_else(|| value_error(format!("manifold has no layer {}", layer.layer)))?;
            let h = &hidden[&layer.layer];
            let d = sub.dim();
            if h.len() != d {
                return Err(value_error(format!(
                    "layer {}: a hidden state of width {} against a probe of width {d}",
                    layer.layer,
                    h.len()
                )));
            }
            let sih = whitener.apply_inv(layer.layer, h, d)?;
            let x: Vec<f64> = h.iter().zip(&sub.mean).map(|(a, m)| a - m).collect();
            let sx: Vec<f64> = sih
                .iter()
                .zip(&layer.s_mean)
                .map(|(a, s)| a - f64::from(*s))
                .collect();
            let xsx = dot(&x, &sx);
            let r = layer.rank;
            let g: Vec<f64> = (0..r).map(|j| dot(sub.basis.row(j), &sx)).collect();
            let m_r_inv = matrix_of(&layer.m_r_inv);
            let c: Vec<f64> = (0..r).map(|j| dot(m_r_inv.row(j), &g)).collect();
            let par2 = dot(&g, &c);
            let layer_fraction = if self.is_affine {
                (par2.max(0.0).sqrt() / xsx.max(FRACTION_EPSILON).sqrt()).clamp(0.0, 1.0)
            } else {
                let norm = xsx.max(0.0).sqrt().max(FRACTION_EPSILON);
                (par2.max(0.0).sqrt() / norm).clamp(0.0, 1.0)
            };
            fraction += w * layer_fraction;
            let chol = matrix_of(&layer.chol);
            let query: Vec<f64> = (0..r)
                .map(|j| (0..r).map(|i| c[i] * chol.at(i, j)).sum())
                .collect();
            if let Some(acc) = distances.as_mut() {
                let candidates = matrix_of(&layer.candidates_white(self.inject_neutral));
                for (slot, row) in acc.iter_mut().zip(0..candidates.rows) {
                    *slot += w * distance(candidates.row(row), &query);
                }
            }
            let mut layer_coords = Vec::new();
            let mut layer_residual = 0.0;
            if let Some((s, b)) = &layer.coord_map {
                let s = matrix_of(s);
                layer_coords = (0..s.rows)
                    .map(|i| dot(s.row(i), &c) + f64::from(b[i]))
                    .collect();
                accumulate(&mut coord_sum, &layer_coords, *w);
            } else if foot {
                let view = SurfaceView::of(sub)?;
                let queries = Matrix {
                    rows: 1,
                    cols: r,
                    data: c.clone(),
                };
                let carried = warm.and_then(|feet| feet.get(i)).map(|p| Matrix {
                    rows: 1,
                    cols: p.len(),
                    data: p.clone(),
                });
                let (pos, res) = invert(
                    &view,
                    domain,
                    &queries,
                    &matrix_of(&self.node_coords),
                    carried.as_ref(),
                    InvertOptions::default(),
                )?;
                let p = pos.row(0).to_vec();
                let res = res[0];
                accumulate(&mut coord_sum, &domain.mean_space(&p), *w);
                let mem = match sub.surface.as_ref().and_then(|s| {
                    Some((
                        &s.node_params,
                        s.sigma_rbf_weights.as_ref()?,
                        s.sigma_poly_coeffs.as_ref()?,
                    ))
                }) {
                    Some((params, weights, poly)) => {
                        let sigma = math::exp(
                            eval_rbf(params, weights, poly, &view.normalized(domain, &p))[0],
                        );
                        math::exp(-(res * res) / (2.0 * (sigma * sigma).max(FRACTION_EPSILON)))
                    }
                    None => 1.0,
                };
                membership += w * mem;
                let par_norm = dot(&c, &c).sqrt();
                layer_residual = if par_norm < FRACTION_EPSILON {
                    0.0
                } else {
                    res / par_norm.max(FRACTION_EPSILON)
                };
                residual += w * layer_residual;
                layer_coords = p.clone();
                feet.push(p);
            }
            terms.push(LayerTerms {
                layer: layer.layer,
                fraction: layer_fraction,
                coords: layer_coords,
                residual: layer_residual,
                query,
            });
        }
        let coords = if self.is_affine {
            // Σ w·coords, the weights already normalized over the layers seen.
            coord_sum
        } else if foot {
            let mean = coord_sum.unwrap_or_default();
            Some(domain.average(&mean, &terms[reference].coords))
        } else {
            None
        };
        let membership = if self.is_affine || !foot {
            1.0
        } else {
            membership
        };
        let probabilities = match (&distances, &self.tau, &self.logvol_bias) {
            (Some(d), Some(tau), Some(bias)) if self.has_assignment() => {
                Some(assignment_probabilities(d, tau, bias))
            }
            _ => None,
        };
        let (depth_com, depth_spread) = match (request.traces, request.n_layers) {
            (true, Some(n)) if n > 1 && (self.is_affine || foot) => {
                // A flat probe weighs depth by the fit's shares, a curved one
                // by its shares renormalized over the layers read.
                let traced: Vec<(usize, f64, &[f64])> = terms
                    .iter()
                    .zip(seen.iter().zip(&weights))
                    .map(|(t, (l, w))| {
                        let weight = if self.is_affine { l.share } else { *w };
                        (t.layer, weight, t.coords.as_slice())
                    })
                    .collect();
                depth_stats(&traced, (n - 1) as f64)
            }
            _ => (Vec::new(), Vec::new()),
        };
        Ok(Reading {
            layers: terms,
            fraction,
            coords,
            residual: if self.is_affine { 0.0 } else { residual },
            membership,
            distances,
            probabilities,
            depth_com,
            depth_spread,
            feet,
        })
    }
}

fn accumulate(sum: &mut Option<Vec<f64>>, values: &[f64], w: f64) {
    match sum {
        None => *sum = Some(values.iter().map(|v| w * v).collect()),
        Some(acc) => {
            for (slot, v) in acc.iter_mut().zip(values) {
                *slot += w * v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn medians_rank_and_assignment_follow_torch() {
        assert_eq!(lower_median(&[3.0, 1.0, 2.0, 4.0]), Some(2.0));
        assert_eq!(lower_median(&[5.0]), Some(5.0));
        assert_eq!(lower_median(&[]), None);
        let d = [2.0, 0.5, 1.0, 0.5];
        assert_eq!(rank_nearest(&d, 3, 0.5), vec![(1, 1.0), (3, 1.0), (2, 2.0)]);
        let p = assignment_probabilities(&[0.0, 1.0], &[1.0, 1.0], &[0.0, 0.0]);
        assert!((p[0] - 1.0 / (1.0 + math::exp(-0.5))).abs() < 1e-15);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert_eq!(rank_largest(&[0.1, 0.7, 0.2], 2), vec![(1, 0.7), (2, 0.2)]);
    }

    #[test]
    fn depth_stats_weigh_coordinate_mass() {
        let a = [1.0];
        let b = [3.0];
        let (com, spread) = depth_stats(&[(0, 0.5, &a), (2, 0.5, &b)], 2.0);
        assert!((com[0] - 0.75).abs() < 1e-15);
        assert!((spread[0] - (0.1875_f64).sqrt()).abs() < 1e-15);
        let zero = [0.0];
        assert_eq!(depth_stats(&[(1, 1.0, &zero)], 2.0), (vec![0.0], vec![0.0]));
        assert_eq!(depth_stats(&[(1, 1.0, &a)], 0.0), (vec![], vec![]));
    }

    #[test]
    fn least_squares_is_minimum_norm() {
        // Exact overdetermined fit: y = 2x + 1.
        let a = Matrix::new(3, 2, vec![0.0, 1.0, 1.0, 1.0, 2.0, 1.0]).unwrap();
        let b = Matrix::new(3, 1, vec![1.0, 3.0, 5.0]).unwrap();
        let x = lstsq(&a, &b).unwrap();
        assert!((x.at(0, 0) - 2.0).abs() < 1e-12 && (x.at(1, 0) - 1.0).abs() < 1e-12);
        // Rank-deficient: two identical columns split the weight.
        let a = Matrix::new(2, 2, vec![1.0, 1.0, 2.0, 2.0]).unwrap();
        let b = Matrix::new(2, 1, vec![2.0, 4.0]).unwrap();
        let x = lstsq(&a, &b).unwrap();
        assert!((x.at(0, 0) - 1.0).abs() < 1e-12 && (x.at(1, 0) - 1.0).abs() < 1e-12);
    }
}
