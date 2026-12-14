//! Per-layer frames and the flat and curved subspace fits.
//!
//! A frame's `basis` rows are write vectors, Mahalanobis-orthonormal; its
//! `read` rows are their dual covectors (`read · basisᵀ = I`). A fit
//! anchors the frame at the neutral mean: `mean` is the anchor's projection
//! into the span, and reduced coordinates are anchor-relative, so neutral
//! sits at coordinate 0.

use super::kernel::{RbfFitPlan, prepare_rbf_fit_plan};
use super::linalg::{dual_read as solve_dual, symmetric_eigen};
use super::whitener::Whitener;
use crate::error::{CoreError, ErrorKind};

/// The PCA width a fit asks for unless the spec narrows it.
pub const DEFAULT_N_COMPONENTS: usize = 64;

pub(crate) fn spec_error(message: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::ManifoldSpec, message)
}

fn value_error(message: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::Value, message)
}

/// A row-major matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> crate::Result<Self> {
        if data.len() != rows * cols {
            return Err(value_error(format!(
                "matrix data has {} values, expected {rows} x {cols}",
                data.len()
            )));
        }
        Ok(Self { rows, cols, data })
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn identity(size: usize) -> Self {
        let mut out = Self::zeros(size, size);
        for index in 0..size {
            out.data[index * size + index] = 1.0;
        }
        out
    }

    pub fn row(&self, index: usize) -> &[f64] {
        &self.data[index * self.cols..(index + 1) * self.cols]
    }

    pub fn row_mut(&mut self, index: usize) -> &mut [f64] {
        &mut self.data[index * self.cols..(index + 1) * self.cols]
    }

    pub fn at(&self, row: usize, col: usize) -> f64 {
        self.data[row * self.cols + col]
    }

    /// `self · otherᵀ` (`rows × other.rows`).
    pub fn mul_t(&self, other: &Matrix) -> Matrix {
        let mut out = Matrix::zeros(self.rows, other.rows);
        for i in 0..self.rows {
            let a = self.row(i);
            for j in 0..other.rows {
                out.data[i * other.rows + j] = dot(a, other.row(j));
            }
        }
        out
    }

    /// `self · other` (`rows × other.cols`).
    pub fn mul(&self, other: &Matrix) -> Matrix {
        let mut out = Matrix::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.data[i * self.cols + k];
                if a == 0.0 {
                    continue;
                }
                let b = other.row(k);
                let o = &mut out.data[i * other.cols..(i + 1) * other.cols];
                for (slot, value) in o.iter_mut().zip(b) {
                    *slot += a * value;
                }
            }
        }
        out
    }

    pub fn transpose(&self) -> Matrix {
        let mut out = Matrix::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.data[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        out
    }

    /// The rows at `indices`, in that order.
    pub fn select_rows(&self, indices: &[usize]) -> Matrix {
        let mut data = Vec::with_capacity(indices.len() * self.cols);
        for index in indices {
            data.extend_from_slice(self.row(*index));
        }
        Matrix {
            rows: indices.len(),
            cols: self.cols,
            data,
        }
    }

    /// The columns at `indices`, in that order.
    pub fn select_cols(&self, indices: &[usize]) -> Matrix {
        let mut data = Vec::with_capacity(self.rows * indices.len());
        for row in 0..self.rows {
            for index in indices {
                data.push(self.at(row, *index));
            }
        }
        Matrix {
            rows: self.rows,
            cols: indices.len(),
            data,
        }
    }

    /// Column means.
    pub fn mean_rows(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.cols];
        for row in 0..self.rows {
            for (slot, value) in out.iter_mut().zip(self.row(row)) {
                *slot += value;
            }
        }
        for value in &mut out {
            *value /= self.rows.max(1) as f64;
        }
        out
    }

    /// Each row minus `vector`.
    pub fn sub_row(&self, vector: &[f64]) -> Matrix {
        let mut out = self.clone();
        for row in 0..self.rows {
            for (slot, value) in out.row_mut(row).iter_mut().zip(vector) {
                *slot -= value;
            }
        }
        out
    }
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `v · Mᵀ` for a vector against a matrix's rows (`M.rows` values).
pub fn project(v: &[f64], m: &Matrix) -> Vec<f64> {
    (0..m.rows).map(|row| dot(v, m.row(row))).collect()
}

/// `c · M` (`M.cols` values): a reduced vector lifted through rows `M`.
pub fn lift(c: &[f64], m: &Matrix) -> Vec<f64> {
    let mut out = vec![0.0; m.cols];
    for (row, coefficient) in c.iter().enumerate() {
        for (slot, value) in out.iter_mut().zip(m.row(row)) {
            *slot += coefficient * value;
        }
    }
    out
}

/// `read` corrected to be exactly dual to `basis`: `(read · basisᵀ)⁻¹ read`.
pub fn dual_read(basis: &Matrix, read: &Matrix) -> crate::Result<Matrix> {
    let data = solve_dual(&basis.data, &read.data, basis.rows, basis.cols)?;
    Matrix::new(read.rows, read.cols, data)
}

/// One layer's frame: write rows, read rows and the retained
/// between-variance fraction.
#[derive(Clone, Debug)]
pub struct Frame {
    pub basis: Matrix,
    pub read: Matrix,
    pub explained_variance: f64,
}

/// A layer's metric, for the whitened frame.
#[derive(Clone, Copy)]
pub struct Metric<'a> {
    pub whitener: &'a Whitener,
    pub layer: usize,
}

/// A precomputed `X Σ⁻¹ Xᵀ` and `Σ⁻¹ X` a fit shares across Gram, frame and
/// layout anchoring.
#[derive(Clone, Copy)]
pub struct Whitened<'a> {
    pub gram: Option<&'a Matrix>,
    pub rows: Option<&'a Matrix>,
}

/// The μ-centered PCA frame of a `K × D` scatter `x`: whitened (the Fisher
/// discriminant of the between-node scatter against `Σ`) with a metric,
/// plain SVD without one. `R = max(1, min(n_components, K − 1, rank))`.
pub fn pca_basis(
    x: &Matrix,
    n_components: usize,
    metric: Option<Metric<'_>>,
    whitened: Whitened<'_>,
) -> crate::Result<Frame> {
    let k = x.rows;
    match metric {
        Some(Metric { whitener, layer }) => {
            let gram = match whitened.gram {
                Some(gram) => {
                    if gram.rows != k || gram.cols != k {
                        return Err(value_error(format!(
                            "whitened_gram shape ({}, {}) does not match centered scatter shape ({k}, {k})",
                            gram.rows, gram.cols
                        )));
                    }
                    gram.clone()
                }
                None => Matrix::new(k, k, whitener.subspace_gram(layer, &x.data, k)?)?,
            };
            let (values, vectors) = symmetric_eigen(&gram.data, k)?; // descending
            let mu: Vec<f64> = values.iter().map(|v| v.max(0.0)).collect();
            let top_value = mu.first().copied().unwrap_or(0.0).max(1e-12);
            let rank = mu.iter().filter(|v| **v > 1e-6 * top_value).count();
            let r = n_components.min(k.saturating_sub(1)).min(rank).max(1);
            let sinv_x = match whitened.rows {
                Some(rows) => {
                    if rows.rows != x.rows || rows.cols != x.cols {
                        return Err(value_error(format!(
                            "whitened_rows shape ({}, {}) does not match centered scatter shape ({}, {})",
                            rows.rows, rows.cols, x.rows, x.cols
                        )));
                    }
                    rows.clone()
                }
                None => Matrix::new(k, x.cols, whitener.apply_inv(layer, &x.data, x.cols)?)?,
            };
            let mut coeff = Matrix::zeros(r, k);
            for slot in 0..r {
                let scale = mu[slot].max(1e-30).sqrt();
                for row in 0..k {
                    coeff.data[slot * k + row] = vectors[row * k + slot] / scale;
                }
            }
            let basis = coeff.mul(x);
            let read = dual_read(&basis, &coeff.mul(&sinv_x))?;
            let total: f64 = mu.iter().sum();
            let retained: f64 = mu[..r].iter().sum();
            Ok(Frame {
                basis,
                read,
                explained_variance: if total > 1e-12 { retained / total } else { 1.0 },
            })
        }
        None => {
            // SVD through the K × K row Gram: X = U S Vᵀ, Vᵀ = Uᵀ X / S.
            let gram = x.mul_t(x);
            let (values, vectors) = symmetric_eigen(&gram.data, k)?;
            let singular: Vec<f64> = values.iter().map(|v| v.max(0.0).sqrt()).collect();
            let leading = singular.first().copied().unwrap_or(0.0).max(1e-12);
            let rank = singular.iter().filter(|s| 1e-6 * leading < **s).count();
            let r = n_components.min(k.saturating_sub(1)).min(rank).max(1);
            let mut basis = Matrix::zeros(r, x.cols);
            for slot in 0..r {
                let s = singular[slot];
                if s <= 0.0 {
                    continue;
                }
                let u: Vec<f64> = (0..k).map(|row| vectors[row * k + slot] / s).collect();
                basis.row_mut(slot).copy_from_slice(&lift(&u, x));
            }
            let total: f64 = singular.iter().map(|s| s * s).sum();
            let retained: f64 = singular[..r].iter().map(|s| s * s).sum();
            Ok(Frame {
                read: basis.clone(),
                basis,
                explained_variance: if total > 1e-12 { retained / total } else { 1.0 },
            })
        }
    }
}

/// How a curved fit smooths its surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Smoothing {
    /// Exact interpolation (`λ = 0`): each node is an exact target.
    Exact,
    /// `λ` chosen by GCV over the 40-point grid.
    Auto,
    /// A fixed `λ` on the mean-kernel-magnitude scale.
    Fixed(f64),
}

/// The penalized-surface record of a smoothed fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RbfInfo {
    pub lambda: f64,
    pub edf: f64,
    pub gcv: f64,
}

/// One fitted RBF surface: weights `K × R`, polynomial `(m+1) × R`.
#[derive(Clone, Debug)]
pub struct RbfSurface {
    pub weights: Matrix,
    pub poly: Matrix,
    pub info: RbfInfo,
}

/// The layout-only RBF factorization every layer of a curved fit shares.
#[derive(Clone, Debug)]
pub struct RbfPlan {
    pub inner: RbfFitPlan,
    /// The normalized layout (`K × m`).
    pub node_params: Matrix,
    pub coord_offset: Vec<f64>,
    pub coord_scale: Vec<f64>,
}

impl RbfPlan {
    /// Factorize raw embedded coordinates (`K × m`); raises
    /// `PoisednessError` when no interpolant exists.
    pub fn build(raw: &Matrix) -> crate::Result<Self> {
        Self::from_inner(prepare_rbf_fit_plan(&raw.data, raw.rows, raw.cols)?)
    }

    /// Wrap a kernel plan (the topology contest's winner).
    pub fn from_inner(inner: RbfFitPlan) -> crate::Result<Self> {
        let node_params = Matrix::new(
            inner.node_count(),
            inner.input_dimensions(),
            inner.nodes().to_vec(),
        )?;
        let coord_offset = inner.coordinate_offset().to_vec();
        let coord_scale = inner.coordinate_scale().to_vec();
        Ok(Self {
            inner,
            node_params,
            coord_offset,
            coord_scale,
        })
    }

    pub fn node_count(&self) -> usize {
        self.node_params.rows
    }

    /// Raw embedded coordinates into the plan's unit box.
    pub fn normalize(&self, raw: &[f64]) -> Vec<f64> {
        raw.iter()
            .enumerate()
            .map(|(i, v)| {
                let d = i % self.coord_offset.len();
                (v - self.coord_offset[d]) / self.coord_scale[d]
            })
            .collect()
    }

    /// Fit node values `K × R`.
    pub fn fit(&self, values: &Matrix, smoothing: Smoothing) -> crate::Result<RbfSurface> {
        let model = match smoothing {
            Smoothing::Exact => self.inner.fit_smoothed(&values.data, values.cols, 0.0)?,
            Smoothing::Fixed(s) => self.inner.fit_smoothed(&values.data, values.cols, s)?,
            Smoothing::Auto => self.inner.fit_auto_smoothed(&values.data, values.cols)?,
        };
        let m = self.node_params.cols;
        Ok(RbfSurface {
            weights: Matrix::new(self.node_count(), values.cols, model.weights)?,
            poly: Matrix::new(m + 1, values.cols, model.polynomial)?,
            info: RbfInfo {
                lambda: model.lambda,
                edf: model.effective_degrees_of_freedom,
                gcv: model.gcv,
            },
        })
    }
}

/// Evaluate an `r³` RBF at a normalized query (`m` values) → `R` values.
pub fn eval_rbf(node_params: &Matrix, weights: &Matrix, poly: &Matrix, query: &[f64]) -> Vec<f64> {
    let r = weights.cols;
    let mut out = poly.row(0).to_vec();
    for (axis, q) in query.iter().enumerate() {
        for (slot, c) in out.iter_mut().zip(poly.row(axis + 1)) {
            *slot += q * c;
        }
    }
    for node in 0..node_params.rows {
        let d2: f64 = node_params
            .row(node)
            .iter()
            .zip(query)
            .map(|(p, q)| (q - p) * (q - p))
            .sum();
        let phi = super::math::cube(d2.sqrt());
        for (slot, w) in out.iter_mut().zip(weights.row(node)).take(r) {
            *slot += phi * w;
        }
    }
    out
}

/// `(value, jacobian)` of the RBF at a normalized query: `R` values and an
/// `R × m` Jacobian.
pub fn eval_rbf_jet(
    node_params: &Matrix,
    weights: &Matrix,
    poly: &Matrix,
    query: &[f64],
) -> (Vec<f64>, Matrix) {
    let r = weights.cols;
    let m = query.len();
    let value = eval_rbf(node_params, weights, poly, query);
    let mut jac = Matrix::zeros(r, m);
    for out in 0..r {
        for axis in 0..m {
            jac.data[out * m + axis] = poly.at(axis + 1, out);
        }
    }
    for node in 0..node_params.rows {
        let diff: Vec<f64> = query
            .iter()
            .zip(node_params.row(node))
            .map(|(q, p)| q - p)
            .collect();
        let dist = dot(&diff, &diff).sqrt();
        for out in 0..r {
            let w = weights.at(node, out) * 3.0 * dist;
            for axis in 0..m {
                jac.data[out * m + axis] += w * diff[axis];
            }
        }
    }
    (value, jac)
}

/// The cardinal `r³` weights `w(z) ∈ ℝ^K` of a layout at `query`: for any
/// node values `Y`, the exact interpolant at `query` is `w · Y`.
pub fn rbf_cardinal_weights(node_coords: &Matrix, query: &[f64]) -> crate::Result<Vec<f64>> {
    let plan = RbfPlan::build(node_coords)?;
    let identity = Matrix::identity(plan.node_count());
    let surface = plan.fit(&identity, Smoothing::Exact)?;
    let normalized = plan.normalize(query);
    Ok(eval_rbf(
        &plan.node_params,
        &surface.weights,
        &surface.poly,
        &normalized,
    ))
}

/// One layer's subspace: the frame, its anchor and, when curved, the RBF
/// surface (and σ-field) from the normalized layout to reduced coordinates.
#[derive(Clone, Debug)]
pub struct Subspace {
    pub mean: Vec<f64>,
    pub basis: Matrix,
    pub read: Matrix,
    /// `None` for a flat (affine) subspace.
    pub surface: Option<CurvedSurface>,
    /// Unit-box normalization of the embedded coordinates (`m` each).
    pub coord_offset: Vec<f64>,
    pub coord_scale: Vec<f64>,
    /// Per-layer neutral-anchored node coordinates (`K × R`), flat only.
    pub node_coords: Option<Matrix>,
    /// Authoring-to-reduced map (`m × R`) of a flat subspace; `None` is
    /// the identity.
    pub affine_map: Option<Matrix>,
}

/// A curved subspace's surface and optional σ-field over one layout.
#[derive(Clone, Debug)]
pub struct CurvedSurface {
    pub node_params: Matrix,
    pub rbf_weights: Matrix,
    pub poly_coeffs: Matrix,
    pub sigma_rbf_weights: Option<Matrix>,
    pub sigma_poly_coeffs: Option<Matrix>,
}

impl Subspace {
    /// A flat subspace with identity normalization over `m` authoring axes.
    pub fn affine(
        mean: Vec<f64>,
        basis: Matrix,
        read: Matrix,
        node_coords: Option<Matrix>,
        affine_map: Option<Matrix>,
    ) -> crate::Result<Self> {
        let r = basis.rows;
        let m = match &affine_map {
            Some(map) => {
                if map.cols != r {
                    return Err(value_error(format!(
                        "affine_map must have shape (m, {r}), got ({}, {})",
                        map.rows, map.cols
                    )));
                }
                map.rows
            }
            None => r,
        };
        Ok(Self {
            mean,
            basis,
            read,
            surface: None,
            coord_offset: vec![0.0; m],
            coord_scale: vec![1.0; m],
            node_coords,
            affine_map,
        })
    }

    pub fn rank(&self) -> usize {
        self.basis.rows
    }

    pub fn dim(&self) -> usize {
        self.basis.cols
    }

    pub fn is_affine(&self) -> bool {
        self.surface.is_none()
    }

    /// Restrict a flat subspace to the `kept` axes (the DLS prune). `mean`
    /// becomes the same anchor's projection into the reduced span.
    pub fn select_axes(&self, kept: &[usize]) -> crate::Result<Self> {
        if !self.is_affine() {
            return Err(value_error(
                "select_axes is affine-only (curved has no per-axis DLS)",
            ));
        }
        if kept.is_empty() {
            return Err(value_error(
                "select_axes: empty kept set — drop the layer instead",
            ));
        }
        let rank = self.rank();
        let mut seen = vec![false; rank];
        for axis in kept {
            if *axis >= rank || seen[*axis] {
                return Err(value_error(format!(
                    "select_axes: kept axes must be unique indices in [0, {rank})"
                )));
            }
            seen[*axis] = true;
        }
        let basis = self.basis.select_rows(kept);
        let read = self.read.select_rows(kept);
        let anchor = project(&self.mean, &self.read);
        let kept_anchor: Vec<f64> = kept.iter().map(|axis| anchor[*axis]).collect();
        let mean = lift(&kept_anchor, &basis);
        let node_coords = self.node_coords.as_ref().map(|nc| nc.select_cols(kept));
        let full: Vec<usize> = (0..rank).collect();
        let affine_map = match &self.affine_map {
            Some(map) => Some(map.select_cols(kept)),
            None if kept != full.as_slice() => Some(Matrix::identity(rank).select_cols(kept)),
            None => None,
        };
        Subspace::affine(mean, basis, read, node_coords, affine_map)
    }
}

/// A layer fit: the subspace, the μ-centered reduced node coordinates the
/// share is baked from, the retained variance and, for a smoothed curved
/// fit, the surface record.
#[derive(Clone, Debug)]
pub struct LayerFit {
    pub subspace: Subspace,
    pub mu_coords: Matrix,
    pub explained_variance: f64,
    pub rbf: Option<RbfInfo>,
}

/// What both fits share: the frame source and the anchor.
#[derive(Clone, Copy)]
pub struct FrameRequest<'a> {
    pub n_components: usize,
    pub metric: Option<Metric<'a>>,
    pub whitened: Whitened<'a>,
    pub neutral_mean: Option<&'a [f64]>,
    /// A precomputed `(basis, read)` (the frames `select_topology` solved).
    pub basis_override: Option<(&'a Matrix, &'a Matrix)>,
}

struct Framed {
    mu: Vec<f64>,
    x: Matrix,
    frame: Frame,
    anchor: Vec<f64>,
}

fn frame(centroids: &Matrix, request: &FrameRequest<'_>) -> crate::Result<Framed> {
    let mu = centroids.mean_rows();
    let x = centroids.sub_row(&mu);
    let frame = match request.basis_override {
        None => pca_basis(&x, request.n_components, request.metric, request.whitened)?,
        Some((basis, read)) => {
            let width = request.n_components.min(basis.rows);
            let take: Vec<usize> = (0..width).collect();
            Frame {
                basis: basis.select_rows(&take),
                read: read.select_rows(&take),
                explained_variance: 1.0,
            }
        }
    };
    let anchor = request
        .neutral_mean
        .map_or_else(|| mu.clone(), <[f64]>::to_vec);
    Ok(Framed {
        mu,
        x,
        frame,
        anchor,
    })
}

/// A flat subspace from per-node centroids (`K × D`), neutral-anchored.
/// `orient_to` flips each axis so that node's μ-centered coordinate is
/// non-negative.
pub fn fit_affine_subspace(
    centroids: &Matrix,
    request: &FrameRequest<'_>,
    orient_to: Option<usize>,
) -> crate::Result<LayerFit> {
    let k = centroids.rows;
    if k < 2 {
        return Err(spec_error(format!(
            "an affine subspace needs >= 2 nodes, got {k}"
        )));
    }
    let Framed {
        mu,
        x,
        frame,
        anchor,
    } = frame(centroids, request)?;
    let (mut basis, mut read) = (frame.basis, frame.read);
    if let Some(node) = orient_to {
        let offset: Vec<f64> = centroids
            .row(node)
            .iter()
            .zip(&mu)
            .map(|(c, m)| c - m)
            .collect();
        let proj = project(&offset, &read);
        for (axis, value) in proj.iter().enumerate() {
            if *value < 0.0 {
                for v in basis.row_mut(axis) {
                    *v = -*v;
                }
                for v in read.row_mut(axis) {
                    *v = -*v;
                }
            }
        }
    }
    let mean = lift(&project(&anchor, &read), &basis);
    let node_coords = centroids.sub_row(&anchor).mul_t(&read);
    let mu_coords = x.mul_t(&read);
    Ok(LayerFit {
        subspace: Subspace::affine(mean, basis, read, Some(node_coords), None)?,
        mu_coords,
        explained_variance: frame.explained_variance,
        rbf: None,
    })
}

/// A curved subspace: the PCA frame plus an `r³` RBF from the plan's
/// normalized layout to anchor-relative reduced coordinates. `smoothing`
/// `None` interpolates exactly and records no penalized-surface info (the
/// authored contract); `Some` records it, even for `Exact`.
pub fn fit_curved_subspace(
    centroids: &Matrix,
    plan: &RbfPlan,
    smoothing: Option<Smoothing>,
    request: &FrameRequest<'_>,
) -> crate::Result<LayerFit> {
    let k = centroids.rows;
    if k < 3 {
        return Err(spec_error(format!(
            "a manifold needs >= 3 nodes to fit, got {k}"
        )));
    }
    let Framed {
        mu,
        x,
        frame,
        anchor,
    } = frame(centroids, request)?;
    let mean = lift(&project(&anchor, &frame.read), &frame.basis);
    let mu_coords = x.mul_t(&frame.read);
    let shift: Vec<f64> = mu.iter().zip(&anchor).map(|(m, a)| m - a).collect();
    let offset = project(&shift, &frame.read);
    let mut coords = mu_coords.clone();
    for row in 0..coords.rows {
        for (slot, value) in coords.row_mut(row).iter_mut().zip(&offset) {
            *slot += value;
        }
    }
    let surface = plan.fit(&coords, smoothing.unwrap_or(Smoothing::Exact))?;
    Ok(LayerFit {
        subspace: Subspace {
            mean,
            basis: frame.basis,
            read: frame.read,
            surface: Some(CurvedSurface {
                node_params: plan.node_params.clone(),
                rbf_weights: surface.weights,
                poly_coeffs: surface.poly,
                sigma_rbf_weights: None,
                sigma_poly_coeffs: None,
            }),
            coord_offset: plan.coord_offset.clone(),
            coord_scale: plan.coord_scale.clone(),
            node_coords: None,
            affine_map: None,
        },
        mu_coords,
        explained_variance: frame.explained_variance,
        rbf: smoothing.map(|_| surface.info),
    })
}

/// The per-layer budget share: `sqrt(Σ_k c_kᵀ (B Σ⁻¹ Bᵀ) c_k)` over the
/// μ-centered reduced node coordinates.
pub fn subspace_share(
    mu_coords: &Matrix,
    basis: &Matrix,
    whitener: &Whitener,
    layer: usize,
) -> crate::Result<f64> {
    let r = basis.rows;
    let gram = whitener.subspace_gram(layer, &basis.data, r)?;
    let mut quad = 0.0;
    for row in 0..mu_coords.rows {
        let c = mu_coords.row(row);
        for i in 0..r {
            for j in 0..r {
                quad += c[i] * gram[i * r + j] * c[j];
            }
        }
    }
    Ok(quad.max(0.0).sqrt())
}
