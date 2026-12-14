//! Cross-model alignment: a per-layer affine map from a source model's
//! activations to a target's, fitted on matched prompts.
//!
//! Equal widths fit the orthogonal Procrustes rotation between the two
//! centered clouds' spans; different widths fit the minimum-norm least
//! squares map. Either way the map is low rank, stored as
//! `left (D_tgt × r) · right (r × D_src)` plus an offset, and its rank
//! counts singular values above the fp32 tolerance
//! `ε₃₂ · max(shape) · s_max`.

use std::collections::{BTreeMap, BTreeSet};

use super::linalg::{householder_qr, symmetric_eigen};
use super::math::F32_EPSILON;
use super::subspace::{Matrix, dot};
use crate::error::{CoreError, ErrorKind};

fn alignment_error(message: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::Alignment, message)
}

/// One layer's map `x ↦ left · right · x + offset`.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerAlignment {
    pub left: Matrix,
    pub right: Matrix,
    pub offset: Vec<f64>,
}

impl LayerAlignment {
    pub fn new(left: Matrix, right: Matrix, offset: Vec<f64>) -> crate::Result<Self> {
        let value_error = |m: &str| CoreError::new(ErrorKind::Value, m);
        if left.cols != right.rows {
            return Err(value_error("alignment factor ranks do not match"));
        }
        if left.rows != offset.len() {
            return Err(value_error(
                "alignment offset does not match target dimension",
            ));
        }
        if left.cols == 0 {
            return Err(value_error("alignment rank must be positive"));
        }
        Ok(Self {
            left,
            right,
            offset,
        })
    }

    /// `rows · rightᵀ · leftᵀ` (vectors: no offset).
    pub fn apply_vectors(&self, rows: &Matrix) -> Matrix {
        rows.mul_t(&self.right).mul_t(&self.left)
    }

    /// `apply_vectors` plus the offset.
    pub fn apply_points(&self, rows: &Matrix) -> Matrix {
        let mut out = self.apply_vectors(rows);
        for row in 0..out.rows {
            for (slot, value) in out.row_mut(row).iter_mut().zip(&self.offset) {
                *slot += value;
            }
        }
        out
    }
}

/// The thin SVD of an `rows × cols` matrix through its column Gram:
/// singular values (descending) and right vectors `V` (`cols × cols`,
/// columns); left vectors follow as `A v / s`.
fn gram_svd(a: &Matrix) -> crate::Result<(Vec<f64>, Vec<f64>)> {
    let gram = a.transpose().mul(a);
    let (values, vectors) = symmetric_eigen(&gram.data, a.cols)?;
    Ok((values.iter().map(|v| v.max(0.0).sqrt()).collect(), vectors))
}

/// Fit one alignment per shared layer from matched rows
/// (`{layer: N × D}` each side).
pub fn fit_alignment(
    src: &BTreeMap<usize, Matrix>,
    tgt: &BTreeMap<usize, Matrix>,
    min_shared_layers: usize,
    requested_layers: Option<&[usize]>,
    available_shared_layers: Option<&[usize]>,
) -> crate::Result<BTreeMap<usize, LayerAlignment>> {
    let materialized: BTreeSet<usize> = src
        .keys()
        .filter(|l| tgt.contains_key(l))
        .copied()
        .collect();
    let available: BTreeSet<usize> = match available_shared_layers {
        None => materialized.clone(),
        Some(layers) => layers.iter().copied().collect(),
    };
    if available.len() < min_shared_layers {
        let fmt = |m: &BTreeMap<usize, Matrix>| {
            format!(
                "[{}]",
                m.keys()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        return Err(alignment_error(format!(
            "alignment requires >= {min_shared_layers} shared layers; src={}, tgt={}",
            fmt(src),
            fmt(tgt)
        )));
    }
    let shared: Vec<usize> = match requested_layers {
        None => materialized.iter().copied().collect(),
        Some(requested) => {
            let requested: BTreeSet<usize> = requested.iter().copied().collect();
            materialized.intersection(&requested).copied().collect()
        }
    };
    if shared.is_empty() {
        return Err(alignment_error(
            "alignment has no requested layers shared by both models",
        ));
    }
    let mut out = BTreeMap::new();
    for layer in shared {
        let (xs, xt) = (&src[&layer], &tgt[&layer]);
        if xs.rows != xt.rows {
            return Err(alignment_error(format!(
                "layer {layer}: src has N={} prompts, tgt has N={} prompts; expected matched.",
                xs.rows, xt.rows
            )));
        }
        let n = xs.rows;
        let src_mean = xs.mean_rows();
        let tgt_mean = xt.mean_rows();
        let xs_c = xs.sub_row(&src_mean);
        let xt_c = xt.sub_row(&tgt_mean);
        let (d_src, d_tgt) = (xs.cols, xt.cols);
        let (left, right) = if d_src == d_tgt {
            let p = n.min(d_src);
            let (qs, rs) = householder_qr(&xs_c.transpose().data, d_src, n)?;
            let (qt, rt) = householder_qr(&xt_c.transpose().data, d_tgt, n)?;
            let (qs, rs) = (Matrix::new(d_src, p, qs)?, Matrix::new(p, n, rs)?);
            let (qt, rt) = (Matrix::new(d_tgt, p, qt)?, Matrix::new(p, n, rt)?);
            let m = rt.mul_t(&rs); // Rt · Rsᵀ (p × p)
            let n = p;
            let (singular, v) = gram_svd(&m)?;
            let s_max = singular.first().copied().unwrap_or(0.0);
            let tolerance = F32_EPSILON * d_src.max(xs.rows) as f64 * s_max;
            let rank = singular.iter().filter(|s| **s > tolerance).count();
            if rank == 0 {
                return Err(alignment_error(format!(
                    "layer {layer}: centered alignment has rank 0"
                )));
            }
            // U[:, j] = M v_j / s_j; left = Qt U, right = Vᵀ Qsᵀ.
            let mut u = Matrix::zeros(n, rank);
            let mut vt = Matrix::zeros(rank, n);
            for j in 0..rank {
                let vj: Vec<f64> = (0..n).map(|row| v[row * n + j]).collect();
                for row in 0..n {
                    u.data[row * rank + j] = dot(m.row(row), &vj) / singular[j];
                }
                vt.row_mut(j).copy_from_slice(&vj);
            }
            (qt.mul(&u), vt.mul_t(&qs))
        } else {
            // X_src = U S Vh through the N × N row Gram.
            let gram = xs_c.mul_t(&xs_c);
            let (values, vectors) = symmetric_eigen(&gram.data, n)?;
            let singular: Vec<f64> = values.iter().map(|v| v.max(0.0).sqrt()).collect();
            let s_max = singular.first().copied().unwrap_or(0.0);
            let tolerance = F32_EPSILON * n.max(d_src) as f64 * s_max;
            let rank = singular.iter().filter(|s| **s > tolerance).count();
            if rank == 0 {
                return Err(alignment_error(format!(
                    "layer {layer}: centered alignment has rank 0"
                )));
            }
            let mut right = Matrix::zeros(rank, d_src);
            let mut left = Matrix::zeros(d_tgt, rank);
            for j in 0..rank {
                let uj: Vec<f64> = (0..n).map(|row| vectors[row * n + j]).collect();
                let s = singular[j];
                for (row, coefficient) in uj.iter().enumerate() {
                    for (slot, value) in right.row_mut(j).iter_mut().zip(xs_c.row(row)) {
                        *slot += coefficient * value / s;
                    }
                    for (col, value) in xt_c.row(row).iter().enumerate() {
                        left.data[col * rank + j] += value * coefficient / s;
                    }
                }
            }
            (left, right)
        };
        let mapped_mean = Matrix::new(1, d_src, src_mean)?.mul_t(&right).mul_t(&left);
        let offset: Vec<f64> = tgt_mean
            .iter()
            .zip(&mapped_mean.data)
            .map(|(t, m)| t - m)
            .collect();
        out.insert(layer, LayerAlignment::new(left, right, offset)?);
    }
    Ok(out)
}

/// Per-layer `R²` of the map on centered rows (`0` for a flat target).
pub fn alignment_quality(
    alignment: &BTreeMap<usize, LayerAlignment>,
    src: &BTreeMap<usize, Matrix>,
    tgt: &BTreeMap<usize, Matrix>,
) -> crate::Result<BTreeMap<usize, f64>> {
    let mut out = BTreeMap::new();
    for (layer, map) in alignment {
        let (xs, xt) = match (src.get(layer), tgt.get(layer)) {
            (Some(xs), Some(xt)) => (xs, xt),
            _ => {
                return Err(CoreError::new(
                    ErrorKind::Value,
                    format!("layer {layer} has no activations to score"),
                ));
            }
        };
        let xs_c = xs.sub_row(&xs.mean_rows());
        let xt_c = xt.sub_row(&xt.mean_rows());
        let predicted = map.apply_vectors(&xs_c);
        let residual: f64 = xt_c
            .data
            .iter()
            .zip(&predicted.data)
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        let total: f64 = xt_c.data.iter().map(|v| v * v).sum();
        out.insert(
            *layer,
            if total <= 1e-12 {
                0.0
            } else {
                1.0 - residual / total
            },
        );
    }
    Ok(out)
}
