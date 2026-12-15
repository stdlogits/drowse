//! The neutral Mahalanobis metric every activation-space quantity in drowse
//! is measured in.
//!
//! Per layer, `X ∈ ℝ^(N×D)` holds the neutral activations centered on their
//! mean, and `Σ_reg = λI + XᵀX/N` with the ridge
//! `λ = ‖X‖²_F / (N·D) · ridge_scale` (the mean diagonal of the sample
//! covariance; `1` for an all-zero layer, where the metric is Euclidean).
//! `D × D` is never formed: `Σ⁻¹v` goes through the Woodbury identity
//!
//! ```text
//! Σ_reg⁻¹ v = (1/λ) [v − Xᵀ K (X v)],   K = (NλI + X Xᵀ)⁻¹
//! ```
//!
//! at `O(ND)` per vector, and the whitening root `Σ^{-1/2}` uses the
//! eigenpairs `(U, s²)` of `X Xᵀ`, built on first use:
//! `Σ^{-1/2} v = (v − Xᵀ U diag(g/s²) Uᵀ X v) / √λ` with
//! `g = 1 − √(Nλ/(Nλ+s²))`. `X` is stored as the f32 the capture produced
//! (the subtraction `x − μ` of two f32 values, rounded once); every
//! product is accumulated in f64.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use super::linalg::{cholesky, cholesky_inverse, symmetric_eigen};
use crate::error::{CoreError, ErrorKind};

/// The `1e-12` floor shared by Mahalanobis denominators (`project_profile`,
/// `Profile.projected_away`, LEACE, cosine).
pub const NEAR_ZERO_DENOM: f64 = 1e-12;
/// The default ridge multiplier: λ is the sample covariance's mean diagonal.
pub const DEFAULT_RIDGE_SCALE: f64 = 1.0;

fn whitener_error(message: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::Whitener, message)
}

/// `~` keeps the Mahalanobis-aligned component, `|` erases it (LEACE).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    Onto,
    Away,
}

impl Projection {
    pub fn parse(operator: &str) -> crate::Result<Self> {
        match operator {
            "~" => Ok(Self::Onto),
            "|" => Ok(Self::Away),
            other => Err(CoreError::new(
                ErrorKind::Value,
                format!(
                    "unknown projection operator: {}",
                    crate::pyfmt::str_repr(other)
                ),
            )),
        }
    }
}

/// The whitening root as a low-rank correction on the identity: the
/// right singular vectors `V` of `X` (`D × k`, row-major) and per-vector
/// coefficients for the root and its dual.
#[derive(Debug)]
struct Root {
    vectors: Vec<f64>,
    kept: usize,
    whiten: Vec<f64>,
    dual: Vec<f64>,
}

/// How `Σ⁻¹` is applied: through the small `N × N` Woodbury inverse when
/// the corpus is narrower than the layer (`N ≤ D`, every real model), or
/// through the `D × D` inverse of `Σ_reg` itself when it is wider (small
/// synthetic layers with many rows).
#[derive(Debug)]
enum Factor {
    /// `K = (NλI + X Xᵀ)⁻¹`.
    Woodbury(Vec<f64>),
    /// `(λI + XᵀX/N)⁻¹`.
    Direct(Vec<f64>),
}

/// One layer's metric.
#[derive(Debug)]
pub struct WhitenerLayer {
    dim: usize,
    rows: usize,
    mean: Vec<f32>,
    centered: Vec<f32>,
    ridge: f64,
    factor: Factor,
    small_inv: OnceLock<Vec<f64>>,
    root: OnceLock<Root>,
}

/// Cholesky with Python's jitter retry: the SPD system can lose
/// definiteness only to rounding, so on failure retry with `1e-8` of the
/// mean diagonal added. `None` if that fails too.
fn spd_inverse(mut matrix: Vec<f64>, size: usize) -> crate::Result<Option<Vec<f64>>> {
    let lower = match cholesky(&matrix, size)? {
        Some(lower) => lower,
        None => {
            let mean_diagonal =
                (0..size).map(|i| matrix[i * size + i]).sum::<f64>() / size.max(1) as f64;
            let jitter = 1e-8 * mean_diagonal.max(1e-12);
            for index in 0..size {
                matrix[index * size + index] += jitter;
            }
            match cholesky(&matrix, size)? {
                Some(lower) => lower,
                None => return Ok(None),
            }
        }
    };
    let inverse = cholesky_inverse(&lower, size);
    Ok(inverse
        .iter()
        .all(|value| value.is_finite())
        .then_some(inverse))
}

impl WhitenerLayer {
    /// A layer from centered rows and a ridge; the factor is computed here.
    /// `None` when it comes out non-finite (the layer is left uncovered).
    fn build(
        centered: Vec<f32>,
        rows: usize,
        dim: usize,
        ridge: f64,
        mean: Vec<f32>,
    ) -> crate::Result<Option<Self>> {
        let n = rows as f64;
        let factor = if rows <= dim {
            let mut gram = row_gram(&centered, rows, dim);
            for index in 0..rows {
                gram[index * rows + index] += n * ridge;
            }
            match spd_inverse(gram, rows)? {
                Some(inverse) => Factor::Woodbury(inverse),
                None => return Ok(None),
            }
        } else {
            let mut covariance = column_gram(&centered, rows, dim);
            for value in &mut covariance {
                *value /= n;
            }
            for index in 0..dim {
                covariance[index * dim + index] += ridge;
            }
            match spd_inverse(covariance, dim)? {
                Some(inverse) => Factor::Direct(inverse),
                None => return Ok(None),
            }
        };
        Ok(Some(Self {
            dim,
            rows,
            mean,
            centered,
            ridge,
            factor,
            small_inv: OnceLock::new(),
            root: OnceLock::new(),
        }))
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// `N`, the neutral rows behind the metric.
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn ridge(&self) -> f64 {
        self.ridge
    }

    pub fn mean(&self) -> &[f32] {
        &self.mean
    }

    /// The centered neutral rows `X` (`N × D`).
    pub fn centered(&self) -> &[f32] {
        &self.centered
    }

    /// `K = (NλI + X Xᵀ)⁻¹` (`N × N`), for hosts that apply the Woodbury
    /// form themselves (built on first use for a direct-factored layer, as
    /// `(I − X C⁻¹ Xᵀ/N)/(Nλ)`).
    pub fn small_inv(&self) -> &[f64] {
        match &self.factor {
            Factor::Woodbury(k) => k,
            Factor::Direct(inverse) => self.small_inv.get_or_init(|| {
                let (n, d) = (self.rows, self.dim);
                let scale = 1.0 / (n as f64 * self.ridge);
                let mut k = vec![0.0; n * n];
                for left in 0..n {
                    let x = &self.centered[left * d..(left + 1) * d];
                    let mut cx = vec![0.0; d];
                    for (row, slot) in cx.iter_mut().enumerate() {
                        let c = &inverse[row * d..(row + 1) * d];
                        *slot = c.iter().zip(x).map(|(a, b)| a * f64::from(*b)).sum();
                    }
                    for right in 0..n {
                        let y = &self.centered[right * d..(right + 1) * d];
                        let dot: f64 = cx.iter().zip(y).map(|(a, b)| a * f64::from(*b)).sum();
                        let identity = if left == right { 1.0 } else { 0.0 };
                        k[left * n + right] = scale * (identity - dot / n as f64);
                    }
                }
                k
            }),
        }
    }

    /// `X v` for one row.
    fn project(&self, v: &[f64]) -> Vec<f64> {
        (0..self.rows)
            .map(|row| {
                let x = &self.centered[row * self.dim..(row + 1) * self.dim];
                let mut dot = 0.0;
                for (a, b) in x.iter().zip(v) {
                    dot += f64::from(*a) * b;
                }
                dot
            })
            .collect()
    }

    /// `out += scale · Xᵀ c`.
    fn lift_into(&self, coefficients: &[f64], scale: f64, out: &mut [f64]) {
        for (row, coefficient) in coefficients.iter().enumerate() {
            let c = coefficient * scale;
            if c == 0.0 {
                continue;
            }
            let x = &self.centered[row * self.dim..(row + 1) * self.dim];
            for (o, a) in out.iter_mut().zip(x) {
                *o += c * f64::from(*a);
            }
        }
    }

    /// `Σ⁻¹ v` for one row.
    pub fn apply_inv_row(&self, v: &[f64]) -> Vec<f64> {
        match &self.factor {
            Factor::Woodbury(k) => {
                let xv = self.project(v);
                let kxv: Vec<f64> = (0..self.rows)
                    .map(|row| {
                        let k = &k[row * self.rows..(row + 1) * self.rows];
                        k.iter().zip(&xv).map(|(a, b)| a * b).sum::<f64>()
                    })
                    .collect();
                let mut out = v.to_vec();
                self.lift_into(&kxv, -1.0, &mut out);
                for value in &mut out {
                    *value /= self.ridge;
                }
                out
            }
            Factor::Direct(inverse) => (0..self.dim)
                .map(|row| {
                    let c = &inverse[row * self.dim..(row + 1) * self.dim];
                    c.iter().zip(v).map(|(a, b)| a * b).sum::<f64>()
                })
                .collect(),
        }
    }

    /// `Σ v = λv + Xᵀ(Xv)/N` for one row.
    pub fn apply_row(&self, v: &[f64]) -> Vec<f64> {
        let xv = self.project(v);
        let mut out: Vec<f64> = v.iter().map(|value| self.ridge * value).collect();
        self.lift_into(&xv, 1.0 / self.rows as f64, &mut out);
        out
    }

    /// `V` and the root coefficients from the thin SVD `X = U S Vᵀ`, through
    /// whichever of `X Xᵀ` and `XᵀX` is smaller. `Σ_reg` has eigenvalue
    /// `λ + s²/N` on `V` and `λ` off it, so `Σ^{-1/2}` scales `V` by
    /// `1 − g` with `g = 1 − √(Nλ/(Nλ+s²))`; singular directions below
    /// `1e-12` of the largest are dropped.
    fn root(&self) -> crate::Result<&Root> {
        if let Some(root) = self.root.get() {
            return Ok(root);
        }
        let (n, d) = (self.rows, self.dim);
        let row_side = n <= d;
        let size = if row_side { n } else { d };
        let gram = if row_side {
            row_gram(&self.centered, n, d)
        } else {
            column_gram(&self.centered, n, d)
        };
        let (values, vectors) = symmetric_eigen(&gram, size)?;
        let largest = values.first().copied().unwrap_or(0.0).max(0.0);
        let kept: Vec<usize> = (0..size).filter(|i| values[*i] > largest * 1e-12).collect();
        let k = kept.len();
        let nl = n as f64 * self.ridge;
        let mut columns = vec![0.0; d * k];
        let mut whiten = Vec::with_capacity(k);
        let mut dual = Vec::with_capacity(k);
        for (slot, index) in kept.iter().enumerate() {
            let s2 = values[*index];
            if row_side {
                // V = Xᵀ U / s.
                let s = s2.sqrt();
                for row in 0..n {
                    let u = vectors[row * n + index] / s;
                    let x = &self.centered[row * d..(row + 1) * d];
                    for (col, value) in x.iter().enumerate() {
                        columns[col * k + slot] += u * f64::from(*value);
                    }
                }
            } else {
                for col in 0..d {
                    columns[col * k + slot] = vectors[col * d + index];
                }
            }
            let g = 1.0 - (nl / (nl + s2)).sqrt();
            whiten.push(g);
            dual.push(g / (1.0 - g));
        }
        let root = Root {
            vectors: columns,
            kept: k,
            whiten,
            dual,
        };
        Ok(self.root.get_or_init(|| root))
    }

    /// `v + sign · V diag(c) Vᵀ v`, the low-rank correction both roots share.
    fn root_apply(&self, v: &[f64], coefficients: &[f64], sign: f64, root: &Root) -> Vec<f64> {
        let k = root.kept;
        let mut reduced = vec![0.0; k];
        for (col, value) in v.iter().enumerate() {
            let row = &root.vectors[col * k..(col + 1) * k];
            for (slot, r) in reduced.iter_mut().zip(row) {
                *slot += r * value;
            }
        }
        for (slot, c) in reduced.iter_mut().zip(coefficients) {
            *slot *= c * sign;
        }
        let mut out = v.to_vec();
        for (col, o) in out.iter_mut().enumerate() {
            let row = &root.vectors[col * k..(col + 1) * k];
            *o += row.iter().zip(&reduced).map(|(a, b)| a * b).sum::<f64>();
        }
        out
    }

    /// `Σ^{-1/2} v`: whitened coordinates, whose dot products are Mahalanobis.
    pub fn whiten_row(&self, v: &[f64]) -> crate::Result<Vec<f64>> {
        let root = self.root()?;
        let scale = self.ridge.sqrt();
        Ok(self
            .root_apply(v, &root.whiten, -1.0, root)
            .into_iter()
            .map(|value| value / scale)
            .collect())
    }

    /// `Σ^{1/2} u`: a covector's whitened coordinates, the dual of
    /// [`Self::whiten_row`].
    pub fn whiten_dual_row(&self, u: &[f64]) -> crate::Result<Vec<f64>> {
        let root = self.root()?;
        let scale = self.ridge.sqrt();
        Ok(self
            .root_apply(u, &root.dual, 1.0, root)
            .into_iter()
            .map(|value| value * scale)
            .collect())
    }
}

/// `X Xᵀ` (`N × N`) of row-major fp32 rows, in f64.
fn row_gram(x: &[f32], rows: usize, dim: usize) -> Vec<f64> {
    let mut gram = vec![0.0; rows * rows];
    for left in 0..rows {
        let a = &x[left * dim..(left + 1) * dim];
        for right in left..rows {
            let b = &x[right * dim..(right + 1) * dim];
            let mut dot = 0.0;
            for (p, q) in a.iter().zip(b) {
                dot += f64::from(*p) * f64::from(*q);
            }
            gram[left * rows + right] = dot;
            gram[right * rows + left] = dot;
        }
    }
    gram
}

/// `XᵀX` (`D × D`) of row-major fp32 rows, in f64.
fn column_gram(x: &[f32], rows: usize, dim: usize) -> Vec<f64> {
    let mut gram = vec![0.0; dim * dim];
    for row in 0..rows {
        let r = &x[row * dim..(row + 1) * dim];
        for left in 0..dim {
            let a = f64::from(r[left]);
            if a == 0.0 {
                continue;
            }
            for right in left..dim {
                gram[left * dim + right] += a * f64::from(r[right]);
            }
        }
    }
    for left in 0..dim {
        for right in 0..left {
            gram[left * dim + right] = gram[right * dim + left];
        }
    }
    gram
}

/// One layer's low-rank factors (see [`Whitener::from_low_rank`]): the
/// neutral mean, an `R × D` row-major basis, its `R` eigenvalues and the ridge.
#[derive(Clone, Copy, Debug)]
pub struct LowRankLayer<'a> {
    pub mean: &'a [f32],
    pub basis: &'a [f64],
    pub eigenvalues: &'a [f64],
    pub ridge: f64,
}

/// Per-layer metrics over the layers whose neutral activations were usable.
#[derive(Debug, Default)]
pub struct Whitener {
    layers: BTreeMap<usize, WhitenerLayer>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Whitener {
    /// Fit from raw neutral activations `{layer: (rows [N×D], N)}` and the
    /// means that center them. Layers without a mean are skipped, as are
    /// layers whose centered rows are non-finite (left uncovered, so
    /// consumers raise).
    pub fn fit(
        activations: &BTreeMap<usize, (&[f32], usize)>,
        means: &BTreeMap<usize, &[f32]>,
        ridge_scale: f64,
    ) -> crate::Result<Self> {
        if ridge_scale.is_nan() || ridge_scale <= 0.0 {
            return Err(whitener_error(format!(
                "ridge_scale must be positive, got {}",
                crate::pyfmt::float_repr(ridge_scale)
            )));
        }
        let mut layers = BTreeMap::new();
        for (layer, (raw, rows)) in activations {
            let Some(mean) = means.get(layer) else {
                continue;
            };
            let dim = mean.len();
            if *rows == 0 || raw.len() != rows * dim {
                let width = if *rows == 0 { 0 } else { raw.len() / rows };
                return Err(whitener_error(format!(
                    "layer {layer}: neutral activations shape ({rows}, {width}) \
                     does not match mean dim {dim}"
                )));
            }
            let centered: Vec<f32> = raw
                .chunks_exact(dim)
                .flat_map(|row| row.iter().zip(mean.iter()).map(|(x, m)| x - m))
                .collect();
            if !centered.iter().all(|value| value.is_finite()) {
                continue;
            }
            let frob: f64 = centered.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
            let ridge = if frob <= NEAR_ZERO_DENOM {
                1.0
            } else {
                frob / (*rows * dim) as f64 * ridge_scale
            };
            if let Some(built) = WhitenerLayer::build(centered, *rows, dim, ridge, mean.to_vec())? {
                layers.insert(*layer, built);
            }
        }
        if layers.is_empty() {
            return Err(whitener_error(
                "no layers shared between neutral_activations and layer_means",
            ));
        }
        Ok(Self { layers })
    }

    /// A whitener from already-centered rows and ridges (tests and
    /// fixtures); `K` is recomputed from them.
    pub fn from_factors(
        centered: &BTreeMap<usize, (&[f32], usize)>,
        ridge: &BTreeMap<usize, f64>,
        means: &BTreeMap<usize, &[f32]>,
    ) -> crate::Result<Self> {
        if centered.is_empty() {
            return Err(whitener_error("LayerWhitener requires at least one layer"));
        }
        if !centered.keys().eq(ridge.keys()) || !centered.keys().eq(means.keys()) {
            return Err(whitener_error(
                "centered / small_inv / ridge must cover the same layer set",
            ));
        }
        let mut layers = BTreeMap::new();
        for (layer, (rows_data, rows)) in centered {
            let dim = means[layer].len();
            if *rows == 0 || rows_data.len() != rows * dim {
                return Err(whitener_error(format!(
                    "layer {layer}: centered rows do not match mean dim {dim}"
                )));
            }
            let built = WhitenerLayer::build(
                rows_data.to_vec(),
                *rows,
                dim,
                ridge[layer],
                means[layer].to_vec(),
            )?
            .ok_or_else(|| {
                whitener_error(format!("layer {layer}: Woodbury factor is not finite"))
            })?;
            layers.insert(*layer, built);
        }
        Ok(Self { layers })
    }

    /// A whitener from low-rank factors per layer, `Σ = Σᵢ λᵢ·bᵢbᵢᵀ + ridge·I`:
    /// the form a hosted core pack stores (the kernel's
    /// `fit_mahalanobis_whitener`, a truncated eigenbasis of the centered
    /// neutral rows with drowse's ridge). Each factor becomes one pseudo-row
    /// `√(R·λᵢ)·bᵢ`, so `XᵀX/R = Σᵢ λᵢ·bᵢbᵢᵀ` and the layer goes through the
    /// same Woodbury construction as [`Whitener::fit`]. A rank-0 layer is one
    /// zero row (`Σ = ridge·I`). Its `centered` rows are these pseudo-rows,
    /// not data.
    pub fn from_low_rank(layers: &BTreeMap<usize, LowRankLayer<'_>>) -> crate::Result<Self> {
        if layers.is_empty() {
            return Err(whitener_error("LayerWhitener requires at least one layer"));
        }
        let mut built = BTreeMap::new();
        for (layer, factors) in layers {
            let dim = factors.mean.len();
            let rank = factors.eigenvalues.len();
            if dim == 0 || factors.basis.len() != rank * dim {
                return Err(whitener_error(format!(
                    "layer {layer}: basis of {} values is not {rank} × {dim}",
                    factors.basis.len()
                )));
            }
            if !factors.ridge.is_finite() || factors.ridge <= 0.0 {
                return Err(whitener_error(format!(
                    "layer {layer}: ridge must be finite and positive"
                )));
            }
            if factors
                .eigenvalues
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
            {
                return Err(whitener_error(format!(
                    "layer {layer}: eigenvalues must be finite and non-negative"
                )));
            }
            let rows = rank.max(1);
            let mut pseudo = vec![0.0f32; rows * dim];
            for (index, eigenvalue) in factors.eigenvalues.iter().enumerate() {
                let scale = (rank as f64 * eigenvalue).sqrt();
                for (slot, value) in pseudo[index * dim..(index + 1) * dim]
                    .iter_mut()
                    .zip(&factors.basis[index * dim..(index + 1) * dim])
                {
                    *slot = (scale * value) as f32;
                }
            }
            let layer_whitener =
                WhitenerLayer::build(pseudo, rows, dim, factors.ridge, factors.mean.to_vec())?
                    .ok_or_else(|| {
                        whitener_error(format!("layer {layer}: Woodbury factor is not finite"))
                    })?;
            built.insert(*layer, layer_whitener);
        }
        Ok(Self { layers: built })
    }

    pub fn layers(&self) -> impl Iterator<Item = usize> + '_ {
        self.layers.keys().copied()
    }

    pub fn contains(&self, layer: usize) -> bool {
        self.layers.contains_key(&layer)
    }

    /// The layer's metric, or `WhitenerError` when it is not covered.
    pub fn layer(&self, layer: usize) -> crate::Result<&WhitenerLayer> {
        self.layers
            .get(&layer)
            .ok_or_else(|| whitener_error(format!("whitener does not cover layer {layer}")))
    }

    /// The layer's metric after checking that every input width matches it.
    pub fn require(&self, layer: usize, widths: &[usize]) -> crate::Result<&WhitenerLayer> {
        let metric = self.layer(layer)?;
        if widths.iter().any(|width| *width != metric.dim) {
            let listed: Vec<String> = widths.iter().map(usize::to_string).collect();
            return Err(whitener_error(format!(
                "layer {layer}: input dims [{}] do not match whitener dim {}",
                listed.join(", "),
                metric.dim
            )));
        }
        Ok(metric)
    }

    fn rowwise<T: Copy + Into<f64>>(
        &self,
        layer: usize,
        rows: &[T],
        width: usize,
        op: impl Fn(&WhitenerLayer, &[f64]) -> crate::Result<Vec<f64>>,
    ) -> crate::Result<Vec<f64>> {
        let metric = self.require(layer, &[width])?;
        let mut out = Vec::with_capacity(rows.len());
        let mut buffer = vec![0.0; width];
        for row in rows.chunks_exact(width.max(1)) {
            for (slot, value) in buffer.iter_mut().zip(row) {
                *slot = (*value).into();
            }
            out.extend(op(metric, &buffer)?);
        }
        Ok(out)
    }

    /// `Σ⁻¹ v` for each row of `rows` (`width` columns each).
    pub fn apply_inv<T: Copy + Into<f64>>(
        &self,
        layer: usize,
        rows: &[T],
        width: usize,
    ) -> crate::Result<Vec<f64>> {
        self.rowwise(layer, rows, width, |m, v| Ok(m.apply_inv_row(v)))
    }

    /// `Σ v` for each row.
    pub fn apply<T: Copy + Into<f64>>(
        &self,
        layer: usize,
        rows: &[T],
        width: usize,
    ) -> crate::Result<Vec<f64>> {
        self.rowwise(layer, rows, width, |m, v| Ok(m.apply_row(v)))
    }

    /// `Σ^{-1/2} v` for each row.
    pub fn whiten<T: Copy + Into<f64>>(
        &self,
        layer: usize,
        rows: &[T],
        width: usize,
    ) -> crate::Result<Vec<f64>> {
        self.rowwise(layer, rows, width, WhitenerLayer::whiten_row)
    }

    /// `Σ^{1/2} u` for each covector row.
    pub fn whiten_dual<T: Copy + Into<f64>>(
        &self,
        layer: usize,
        rows: &[T],
        width: usize,
    ) -> crate::Result<Vec<f64>> {
        self.rowwise(layer, rows, width, WhitenerLayer::whiten_dual_row)
    }

    /// `B Σ⁻¹ Bᵀ` (`R × R`, symmetrized) for a basis `B` (`R × D`).
    pub fn subspace_gram<T: Copy + Into<f64>>(
        &self,
        layer: usize,
        basis: &[T],
        rank: usize,
    ) -> crate::Result<Vec<f64>> {
        let metric = self.layer(layer)?;
        if rank == 0 || basis.len() != rank * metric.dim {
            let width = basis.len().checked_div(rank).unwrap_or(0);
            return Err(whitener_error(format!(
                "layer {layer}: basis shape ({rank}, {width}) does not match whitener dim {}",
                metric.dim
            )));
        }
        let rows: Vec<f64> = basis.iter().map(|v| (*v).into()).collect();
        let inv = self.apply_inv(layer, &rows, metric.dim)?;
        let d = metric.dim;
        let mut gram = vec![0.0; rank * rank];
        for i in 0..rank {
            for j in 0..rank {
                gram[i * rank + j] = dot(&rows[i * d..(i + 1) * d], &inv[j * d..(j + 1) * d]);
            }
        }
        let mut sym = vec![0.0; rank * rank];
        for i in 0..rank {
            for j in 0..rank {
                sym[i * rank + j] = 0.5 * (gram[i * rank + j] + gram[j * rank + i]);
            }
        }
        Ok(sym)
    }

    /// `sqrt(vᵀ Σ⁻¹ v)` per row, clamped at zero.
    pub fn mahalanobis_norms<T: Copy + Into<f64>>(
        &self,
        layer: usize,
        rows: &[T],
        width: usize,
    ) -> crate::Result<Vec<f64>> {
        let metric = self.require(layer, &[width])?;
        let mut out = Vec::with_capacity(rows.len() / width.max(1));
        let mut buffer = vec![0.0; width];
        for row in rows.chunks_exact(width.max(1)) {
            for (slot, value) in buffer.iter_mut().zip(row) {
                *slot = (*value).into();
            }
            let inv = metric.apply_inv_row(&buffer);
            out.push(dot(&buffer, &inv).max(0.0).sqrt());
        }
        Ok(out)
    }

    /// `⟨u, v⟩_M / (‖u‖_M ‖v‖_M)`, `0` when either norm is near zero.
    pub fn mahalanobis_cosine(&self, layer: usize, u: &[f64], v: &[f64]) -> crate::Result<f64> {
        let metric = self.require(layer, &[u.len(), v.len()])?;
        let si_u = metric.apply_inv_row(u);
        let si_v = metric.apply_inv_row(v);
        let uu = dot(u, &si_u);
        let vv = dot(v, &si_v);
        if uu < NEAR_ZERO_DENOM || vv < NEAR_ZERO_DENOM {
            return Ok(0.0);
        }
        Ok(dot(u, &si_v) / (uu * vv).sqrt())
    }

    /// LEACE against one direction: `~` keeps `⟨b,o⟩_M/⟨o,o⟩_M · o`, `|`
    /// returns the remainder. A near-zero `onto` passes `base` through for
    /// `|` and gives zero for `~`.
    pub fn leace_project(
        &self,
        layer: usize,
        base: &[f64],
        onto: &[f64],
        projection: Projection,
    ) -> crate::Result<Vec<f64>> {
        let metric = self.require(layer, &[base.len(), onto.len()])?;
        let onto_inv = metric.apply_inv_row(onto);
        let m_oo = dot(onto, &onto_inv);
        if m_oo < NEAR_ZERO_DENOM {
            return Ok(match projection {
                Projection::Away => base.to_vec(),
                Projection::Onto => vec![0.0; base.len()],
            });
        }
        let coefficient = dot(base, &onto_inv) / m_oo;
        Ok(match projection {
            Projection::Onto => onto.iter().map(|o| coefficient * o).collect(),
            Projection::Away => base
                .iter()
                .zip(onto)
                .map(|(b, o)| b - coefficient * o)
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Whitener {
        let rows: Vec<f32> = (0..24).map(|i| ((i * 7 % 11) as f32) - 5.0).collect();
        let mean = vec![0.5_f32, -0.25, 0.0, 1.0];
        let mut acts = BTreeMap::new();
        acts.insert(3, (rows.as_slice(), 6));
        let mut means = BTreeMap::new();
        means.insert(3, mean.as_slice());
        Whitener::fit(&acts, &means, 1.0).unwrap()
    }

    /// `N < D`: the Woodbury factor.
    fn narrow() -> Whitener {
        let rows: Vec<f32> = (0..24).map(|i| ((i * 5 % 13) as f32) - 6.0).collect();
        let mean = vec![0.0_f32; 8];
        let mut acts = BTreeMap::new();
        acts.insert(1, (rows.as_slice(), 3));
        let mut means = BTreeMap::new();
        means.insert(1, mean.as_slice());
        Whitener::fit(&acts, &means, 1.0).unwrap()
    }

    #[test]
    fn both_factors_invert_the_covariance() {
        for (w, layer, d) in [(fixture(), 3, 4), (narrow(), 1, 8)] {
            let v: Vec<f64> = (0..d).map(|i| (i as f64) - 1.5).collect();
            let back = w
                .apply(layer, &w.apply_inv(layer, &v, d).unwrap(), d)
                .unwrap();
            for (a, b) in back.iter().zip(&v) {
                assert!((a - b).abs() < 1e-10);
            }
            let metric = w.layer(layer).unwrap();
            let n = metric.rows();
            let k = metric.small_inv();
            let x = metric.centered();
            for i in 0..n {
                for j in 0..n {
                    let mut entry = 0.0;
                    for m in 0..n {
                        let mut a = (0..d)
                            .map(|c| f64::from(x[i * d + c]) * f64::from(x[m * d + c]))
                            .sum::<f64>();
                        if i == m {
                            a += n as f64 * metric.ridge();
                        }
                        entry += a * k[m * n + j];
                    }
                    let identity = if i == j { 1.0 } else { 0.0 };
                    assert!((entry - identity).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn apply_inverts_apply_inv() {
        let w = fixture();
        let v = [1.0, -2.0, 0.5, 3.0];
        let back = w.apply(3, &w.apply_inv(3, &v, 4).unwrap(), 4).unwrap();
        for (a, b) in back.iter().zip(v) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn whitened_dots_are_mahalanobis() {
        for (w, layer, d) in [(fixture(), 3, 4), (narrow(), 1, 8)] {
            let u: Vec<f64> = (0..d).map(|i| 0.3 * i as f64 - 1.0).collect();
            let v: Vec<f64> = (0..d).map(|i| ((i * 3 % 5) as f64) - 2.0).collect();
            let wu = w.whiten(layer, &u, d).unwrap();
            let wv = w.whiten(layer, &v, d).unwrap();
            let si_v = w.apply_inv(layer, &v, d).unwrap();
            assert!((dot(&wu, &wv) - dot(&u, &si_v)).abs() < 1e-10);
            let back = w.whiten_dual(layer, &wu, d).unwrap();
            for (a, b) in back.iter().zip(&u) {
                assert!((a - b).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn leace_erases_the_mahalanobis_component() {
        let w = fixture();
        let base = [1.0, 2.0, 3.0, 4.0];
        let onto = [0.0, 1.0, 0.0, 1.0];
        let away = w.leace_project(3, &base, &onto, Projection::Away).unwrap();
        let si = w.apply_inv(3, &onto, 4).unwrap();
        assert!(dot(&away, &si).abs() < 1e-10);
    }
}
