//! The f64 reference executor: a [`Program`] run on the host, row by row,
//! to check the device executors against.
//!
//! It is the kernel the torch hooks (and later the WGSL) implement, written
//! for clarity rather than speed: the affine write, the curved two-operation
//! kernel (foot solve, translate, principal-angle transport of the
//! off-surface residual, σ-tube collapse, soft norm cap) and dense unit
//! writes. Sparse unit writes need the model's expert weights and are left
//! to the executors. One forward is one sequence (`T × D` rows): more than
//! one row is a cold forward (every row seeds its foot from the origin);
//! one row with a carried foot is warm. The last row's foot carries. A
//! write whose control fires [`Fire::Last`] acts on the last row alone.

use crate::error::{CoreError, ErrorKind, Result};
use crate::fit::domain::Domain;
use crate::fit::invert::SurfaceView;
use crate::fit::linalg::symmetric_eigen;
use crate::fit::math;
use crate::fit::subspace::{CurvedSurface, Matrix, dot, eval_rbf, eval_rbf_jet};
use crate::program::{
    Curved, DenseUnits, Fire, Program, ResidualWrite, Rows, SitePoint, UnitWrite,
};

/// The principal-angle guard: a plane whose `sin θ` (or a column whose
/// norm) falls below it does not rotate.
const ROTATE_EPSILON: f64 = 1e-6;

fn matrix(rows: &Rows) -> Matrix {
    Matrix {
        rows: rows.rows,
        cols: rows.cols,
        data: rows.data.iter().map(|v| f64::from(*v)).collect(),
    }
}

fn vector(values: &[f32]) -> Vec<f64> {
    values.iter().map(|v| f64::from(*v)).collect()
}

fn check_frame(program: &Program, frame: &[Fire]) -> Result<()> {
    if frame.len() != program.controls.len() {
        return Err(CoreError::new(
            ErrorKind::Value,
            format!(
                "frame has {} entries for {} controls",
                frame.len(),
                program.controls.len()
            ),
        ));
    }
    Ok(())
}

/// Apply `layer`'s residual writes, in order, to the rows `h` (`T × D`)
/// of one forward. `feet` holds one carried foot per state (`None` is
/// cold) and is updated.
pub fn apply_residual(
    program: &Program,
    layer: u32,
    h: &mut Matrix,
    frame: &[Fire],
    feet: &mut [Option<Vec<f64>>],
) -> Result<()> {
    check_frame(program, frame)?;
    if feet.len() != program.state.len() {
        return Err(CoreError::new(
            ErrorKind::Value,
            format!("{} feet for {} states", feet.len(), program.state.len()),
        ));
    }
    let Some(ops) = program.layers.get(&layer) else {
        return Ok(());
    };
    for write in &ops.residual {
        let rows = match frame[write.control() as usize] {
            Fire::Off => continue,
            Fire::All => 0..h.rows,
            Fire::Last => h.rows.saturating_sub(1)..h.rows,
        };
        match write {
            ResidualWrite::Affine(affine) => {
                let push = affine.push.as_deref().map(vector);
                let ablate = affine.ablate.as_ref().map(|a| {
                    (
                        matrix(&a.read.0),
                        matrix(&a.write.0),
                        vector(&a.scale),
                        vector(&a.mean_proj),
                    )
                });
                for t in rows {
                    let row = h.row_mut(t);
                    let q: Option<Vec<f64>> = ablate.as_ref().map(|(read, _, scale, mean_proj)| {
                        (0..read.rows)
                            .map(|i| (dot(row, read.row(i)) - mean_proj[i]) * scale[i])
                            .collect()
                    });
                    if let Some(push) = &push {
                        for (slot, p) in row.iter_mut().zip(push) {
                            *slot += p;
                        }
                    }
                    if let (Some(q), Some((_, write, _, _))) = (&q, &ablate) {
                        for (i, qi) in q.iter().enumerate() {
                            for (slot, w) in row.iter_mut().zip(write.row(i)) {
                                *slot -= qi * w;
                            }
                        }
                    }
                }
            }
            ResidualWrite::Curved(curved) => {
                let state = curved.foot as usize;
                let kernel = CurvedKernel::new(curved);
                let warm = if h.rows == 1 {
                    feet[state].clone()
                } else {
                    None
                };
                let (seed, steps) = match warm {
                    Some(foot) => (foot, curved.warm_steps),
                    None => (kernel.origin.clone(), curved.cold_steps),
                };
                let mut last = seed.clone();
                for t in rows {
                    let (h_new, foot) = kernel.apply(h.row(t), &seed, steps)?;
                    h.row_mut(t).copy_from_slice(&h_new);
                    last = foot;
                }
                feet[state] = Some(last);
            }
        }
    }
    Ok(())
}

/// Apply `layer`'s dense unit writes at `point`, in order, to the rows `x`
/// (`T × width`) of one forward; the row `sink_column` keeps its own
/// activation.
pub fn apply_units(
    program: &Program,
    layer: u32,
    point: SitePoint,
    x: &mut Matrix,
    frame: &[Fire],
    sink_column: Option<usize>,
) -> Result<()> {
    check_frame(program, frame)?;
    let Some(ops) = program.layers.get(&layer) else {
        return Ok(());
    };
    for write in &ops.units {
        let UnitWrite::Dense(dense) = write else {
            continue;
        };
        if dense.point != point {
            continue;
        }
        let rows = match frame[dense.control as usize] {
            Fire::Off => continue,
            Fire::All => 0..x.rows,
            Fire::Last => x.rows.saturating_sub(1)..x.rows,
        };
        apply_dense(dense, x, rows, sink_column)?;
    }
    Ok(())
}

fn apply_dense(
    dense: &DenseUnits,
    x: &mut Matrix,
    rows: std::ops::Range<usize>,
    sink_column: Option<usize>,
) -> Result<()> {
    if x.cols != dense.width as usize {
        return Err(CoreError::new(
            ErrorKind::Value,
            format!("unit input has width {}, the write {}", x.cols, dense.width),
        ));
    }
    for t in rows {
        if sink_column == Some(t) {
            continue;
        }
        let row = x.row_mut(t);
        for ((coord, keep), shift) in dense.coords.iter().zip(&dense.keep).zip(&dense.shift) {
            let slot = &mut row[*coord as usize];
            *slot = *slot * f64::from(*keep) + f64::from(*shift);
        }
    }
    Ok(())
}

/// One curved write in f64.
struct CurvedKernel<'a> {
    write: &'a Curved,
    mean: Vec<f64>,
    basis: Matrix,
    read: Matrix,
    surface: CurvedSurface,
    coord_offset: Vec<f64>,
    coord_scale: Vec<f64>,
    target: Vec<f64>,
    origin: Vec<f64>,
}

impl<'a> CurvedKernel<'a> {
    fn new(write: &'a Curved) -> Self {
        let s = &write.surface;
        Self {
            write,
            mean: vector(&write.frame.mean),
            basis: matrix(&write.frame.basis.0),
            read: matrix(&write.frame.read.0),
            surface: CurvedSurface {
                node_params: matrix(&s.node_params),
                rbf_weights: matrix(&s.rbf_weights),
                poly_coeffs: matrix(&s.poly_coeffs),
                sigma_rbf_weights: s.sigma.as_ref().map(|(w, _)| matrix(w)),
                sigma_poly_coeffs: s.sigma.as_ref().map(|(_, p)| matrix(p)),
            },
            coord_offset: vector(&s.coord_offset),
            coord_scale: vector(&s.coord_scale),
            target: vector(&write.target),
            origin: vector(&write.origin),
        }
    }

    fn view(&self) -> SurfaceView<'_> {
        SurfaceView {
            surface: &self.surface,
            coord_offset: &self.coord_offset,
            coord_scale: &self.coord_scale,
        }
    }

    /// `(h_new, foot)` for one row: the refined pre-slide foot carries.
    fn apply(&self, h: &[f64], seed: &[f64], steps: u8) -> Result<(Vec<f64>, Vec<f64>)> {
        let domain: &Domain = &self.write.domain;
        let s = &self.surface;
        let view = self.view();
        let along = f64::from(self.write.along);
        let onto = f64::from(self.write.onto);
        let rank = self.basis.rows;

        let mean_proj: Vec<f64> = (0..rank)
            .map(|i| dot(&self.mean, self.read.row(i)))
            .collect();
        let q: Vec<f64> = (0..rank)
            .map(|i| dot(h, self.read.row(i)) - mean_proj[i])
            .collect();

        let mut p = seed.to_vec();
        for _ in 0..steps {
            p = view.step(domain, &p, &q, f64::from(self.write.damping))?;
        }
        let emb_old = view.normalized(domain, &p);

        let (foot_new, residual, emb_new) = if along == 0.0 {
            let foot = eval_rbf(&s.node_params, &s.rbf_weights, &s.poly_coeffs, &emb_old);
            let residual: Vec<f64> = q.iter().zip(&foot).map(|(a, b)| a - b).collect();
            (foot, residual, emb_old)
        } else {
            let (foot_old, jac_old) =
                eval_rbf_jet(&s.node_params, &s.rbf_weights, &s.poly_coeffs, &emb_old);
            let p_new = domain.translate_foot(&p, &self.origin, &self.target, along);
            let emb_new = view.normalized(domain, &p_new);
            let (foot_new, jac_new) =
                eval_rbf_jet(&s.node_params, &s.rbf_weights, &s.poly_coeffs, &emb_new);
            let j_old = self.tangent(&jac_old).mul(&domain.tangent_jacobian(&p));
            let j_new = self.tangent(&jac_new).mul(&domain.tangent_jacobian(&p_new));
            let residual: Vec<f64> = q.iter().zip(&foot_old).map(|(a, b)| a - b).collect();
            (foot_new, transport(&residual, &j_old, &j_new)?, emb_new)
        };

        let residual = if onto == 0.0 {
            residual
        } else {
            let sigma = match (&s.sigma_rbf_weights, &s.sigma_poly_coeffs) {
                (Some(w), Some(poly)) => math::exp(eval_rbf(&s.node_params, w, poly, &emb_new)[0]),
                _ => 0.0,
            };
            let norm = dot(&residual, &residual).sqrt();
            let shrink = (1.0 - sigma / norm.max(1e-6)).max(0.0);
            let factor = 1.0 - onto * shrink;
            residual.iter().map(|v| factor * v).collect()
        };

        let delta: Vec<f64> = (0..rank)
            .map(|i| foot_new[i] + residual[i] - q[i])
            .collect();
        let mut h_new = h.to_vec();
        for (i, d) in delta.iter().enumerate() {
            for (slot, b) in h_new.iter_mut().zip(self.basis.row(i)) {
                *slot += d * b;
            }
        }
        let norm_pre = dot(h, h).sqrt();
        let norm_post = dot(&h_new, &h_new).sqrt();
        let cap = (f64::from(self.write.norm_cap) * norm_pre / norm_post.max(1e-6)).min(1.0);
        for slot in &mut h_new {
            *slot *= cap;
        }
        Ok((h_new, p))
    }

    /// `jac / coord_scale` column-wise (`R × m`).
    fn tangent(&self, jac: &Matrix) -> Matrix {
        let mut out = jac.clone();
        for row in 0..out.rows {
            for (col, scale) in self.coord_scale.iter().enumerate() {
                out.data[row * out.cols + col] /= scale;
            }
        }
        out
    }
}

/// Modified Gram-Schmidt on the columns of `m` (`R × n`); a column that
/// collapses below the guard is zeroed.
fn orthonormalize_columns(m: &Matrix) -> Matrix {
    let mut out = Matrix::zeros(m.rows, m.cols);
    let column =
        |mat: &Matrix, j: usize| -> Vec<f64> { (0..mat.rows).map(|i| mat.at(i, j)).collect() };
    for j in 0..m.cols {
        let mut v = column(m, j);
        for k in 0..j {
            let u = column(&out, k);
            let c = dot(&u, &v);
            for (slot, value) in v.iter_mut().zip(&u) {
                *slot -= c * value;
            }
        }
        let norm = dot(&v, &v).sqrt();
        for i in 0..m.rows {
            out.data[i * m.cols + j] = if norm > ROTATE_EPSILON {
                v[i] / norm
            } else {
                0.0
            };
        }
    }
    out
}

/// Rotate `residual` from the tangent frame `j_old` to `j_new` by the
/// minimal (principal-angle) rotation between their spans: each principal
/// pair `aᵢ → bᵢ` turns in its own plane, the complement stays. The
/// identity when the frames coincide; norm-preserving always.
fn transport(residual: &[f64], j_old: &Matrix, j_new: &Matrix) -> Result<Vec<f64>> {
    let qa = orthonormalize_columns(j_old);
    let qb = orthonormalize_columns(j_new);
    let n = qa.cols;
    let r = qa.rows;
    // Principal pairs from the SVD of the overlap M = qaᵀ qb, through the
    // eigenvectors of MᵀM: v the right singular vectors, u = M v / σ.
    let overlap = qa.transpose().mul(&qb);
    let gram = overlap.transpose().mul(&overlap);
    let (values, vectors) = symmetric_eigen(&gram.data, n)?;
    let mut u_cols: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut v_cols: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut sigma = Vec::with_capacity(n);
    for i in 0..n {
        let v: Vec<f64> = (0..n).map(|row| vectors[row * n + i]).collect();
        let s = values[i].max(0.0).sqrt();
        let mv: Vec<f64> = (0..n).map(|row| dot(overlap.row(row), &v)).collect();
        let u = if s > ROTATE_EPSILON {
            mv.iter().map(|x| x / s).collect()
        } else {
            complete(&u_cols, n)
        };
        u_cols.push(u);
        v_cols.push(v);
        sigma.push(s.clamp(0.0, 1.0));
    }
    let lift_cols = |q: &Matrix, cols: &[Vec<f64>]| -> Vec<Vec<f64>> {
        cols.iter()
            .map(|c| (0..r).map(|row| dot(q.row(row), c)).collect())
            .collect()
    };
    let a = lift_cols(&qa, &u_cols);
    let b = lift_cols(&qb, &v_cols);

    let mut out = residual.to_vec();
    for i in 0..n {
        let c = sigma[i];
        let s = (1.0 - c * c).max(0.0).sqrt();
        if s <= ROTATE_EPSILON {
            continue;
        }
        let perp: Vec<f64> = b[i].iter().zip(&a[i]).map(|(bv, av)| bv - c * av).collect();
        let perp_norm = dot(&perp, &perp).sqrt().max(ROTATE_EPSILON);
        let normal: Vec<f64> = perp.iter().map(|v| v / perp_norm).collect();
        let alpha = dot(&a[i], residual);
        let beta = dot(&normal, residual);
        let d_a = (c - 1.0) * alpha - s * beta;
        let d_n = s * alpha + (c - 1.0) * beta;
        for (k, slot) in out.iter_mut().enumerate() {
            *slot += d_a * a[i][k] + d_n * normal[k];
        }
    }
    Ok(out)
}

/// A unit vector orthogonal to `chosen` (`n`-dimensional).
fn complete(chosen: &[Vec<f64>], n: usize) -> Vec<f64> {
    for k in 0..n {
        let mut e = vec![0.0; n];
        e[k] = 1.0;
        for u in chosen {
            let c = dot(u, &e);
            for (slot, value) in e.iter_mut().zip(u) {
                *slot -= c * value;
            }
        }
        let norm = dot(&e, &e).sqrt();
        if norm > 1e-3 {
            return e.iter().map(|v| v / norm).collect();
        }
    }
    vec![0.0; n]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(rows: usize, cols: usize, data: Vec<f64>) -> Matrix {
        Matrix { rows, cols, data }
    }

    /// A deterministic pseudo-random sequence in `[-1, 1)`.
    fn values(seed: u64, count: usize) -> Vec<f64> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn transport_is_the_identity_between_equal_frames() {
        for n in 1..=3 {
            let j = frame(6, n, values(n as u64, 6 * n));
            let residual = values(10 + n as u64, 6);
            let out = transport(&residual, &j, &j).unwrap();
            for (a, b) in out.iter().zip(&residual) {
                assert!((a - b).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn transport_preserves_the_norm_and_turns_the_frame() {
        for n in 1..=3 {
            let j_old = frame(6, n, values(20 + n as u64, 6 * n));
            let j_new = frame(6, n, values(30 + n as u64, 6 * n));
            let residual = values(40 + n as u64, 6);
            let out = transport(&residual, &j_old, &j_new).unwrap();
            let norm = |v: &[f64]| dot(v, v).sqrt();
            assert!((norm(&out) - norm(&residual)).abs() < 1e-10);
            // A tangent direction at the old foot lands in the new tangent
            // span: its component off that span vanishes.
            let qa = orthonormalize_columns(&j_old);
            let qb = orthonormalize_columns(&j_new);
            let first: Vec<f64> = (0..6).map(|i| qa.at(i, 0)).collect();
            let moved = transport(&first, &j_old, &j_new).unwrap();
            let inside: Vec<f64> = (0..n)
                .map(|c| (0..6).map(|i| qb.at(i, c) * moved[i]).sum())
                .collect();
            assert!((dot(&inside, &inside) - 1.0).abs() < 1e-10);
        }
    }
}
