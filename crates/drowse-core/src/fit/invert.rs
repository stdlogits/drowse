//! The foot solve: the domain coordinates whose surface point is nearest a
//! reduced-space query, by damped Gauss-Newton from the nearest nodes.
//!
//! Cold, a query starts from its `n_restarts` nearest node values (by
//! distance in reduced space) and runs `max_iter` steps from each; warm, it
//! runs `warm_iter` steps from the carried foot and from its nearest node.
//! The restart whose final residual is smallest wins (the first on ties).

use super::domain::Domain;
use super::linalg::solve;
use super::subspace::{CurvedSurface, Matrix, Subspace, dot, eval_rbf, eval_rbf_jet, project};
use crate::error::{CoreError, ErrorKind};

pub const DEFAULT_INVERSION_MAX_ITER: usize = 12;
pub const DEFAULT_INVERSION_RESTARTS: usize = 3;
pub const DEFAULT_INVERSION_WARM_ITER: usize = 4;
pub const DEFAULT_INVERSION_DAMPING: f64 = 1e-3;
const INVERSION_DIAG_FLOOR: f64 = 1e-9;

/// The solver's knobs.
#[derive(Clone, Copy, Debug)]
pub struct InvertOptions {
    pub max_iter: usize,
    pub n_restarts: usize,
    pub warm_iter: usize,
    pub damping: f64,
}

impl Default for InvertOptions {
    fn default() -> Self {
        Self {
            max_iter: DEFAULT_INVERSION_MAX_ITER,
            n_restarts: DEFAULT_INVERSION_RESTARTS,
            warm_iter: DEFAULT_INVERSION_WARM_ITER,
            damping: DEFAULT_INVERSION_DAMPING,
        }
    }
}

/// One curved surface in the shape the solver reads.
pub struct SurfaceView<'a> {
    pub surface: &'a CurvedSurface,
    pub coord_offset: &'a [f64],
    pub coord_scale: &'a [f64],
}

impl<'a> SurfaceView<'a> {
    pub fn of(sub: &'a Subspace) -> crate::Result<Self> {
        let surface = sub.surface.as_ref().ok_or_else(|| {
            CoreError::new(
                ErrorKind::Value,
                "the foot solve needs a curved subspace (this one is affine)",
            )
        })?;
        Ok(Self {
            surface,
            coord_offset: &sub.coord_offset,
            coord_scale: &sub.coord_scale,
        })
    }

    /// `p`'s embedding in the surface's unit-box normalization.
    pub fn normalized(&self, domain: &Domain, p: &[f64]) -> Vec<f64> {
        domain
            .embed(p)
            .iter()
            .zip(self.coord_offset)
            .zip(self.coord_scale)
            .map(|((e, o), s)| (e - o) / s)
            .collect()
    }

    fn value(&self, domain: &Domain, p: &[f64]) -> Vec<f64> {
        let s = self.surface;
        eval_rbf(
            &s.node_params,
            &s.rbf_weights,
            &s.poly_coeffs,
            &self.normalized(domain, p),
        )
    }

    /// The surface's node values, the seeds' reduced positions.
    fn node_values(&self) -> Matrix {
        let s = self.surface;
        let k = s.node_params.rows;
        let r = s.rbf_weights.cols;
        let mut out = Matrix::zeros(k, r);
        for node in 0..k {
            let value = eval_rbf(
                &s.node_params,
                &s.rbf_weights,
                &s.poly_coeffs,
                s.node_params.row(node),
            );
            out.row_mut(node).copy_from_slice(&value);
        }
        out
    }

    /// One damped Gauss-Newton step from `p` toward `q` (the steering
    /// kernel's warm foot update is one of these).
    pub fn step(
        &self,
        domain: &Domain,
        p: &[f64],
        q: &[f64],
        damping: f64,
    ) -> crate::Result<Vec<f64>> {
        let s = self.surface;
        let emb = self.normalized(domain, p);
        let (value, jac) = eval_rbf_jet(&s.node_params, &s.rbf_weights, &s.poly_coeffs, &emb);
        let resid: Vec<f64> = value.iter().zip(q).map(|(v, t)| v - t).collect();
        let mut scaled = jac;
        for row in 0..scaled.rows {
            for (col, scale) in self.coord_scale.iter().enumerate() {
                scaled.data[row * scaled.cols + col] /= scale;
            }
        }
        let j_auth = scaled.mul(&domain.tangent_jacobian(p)); // R × n
        let n = j_auth.cols;
        let jt = j_auth.transpose();
        let jtj = jt.mul(&j_auth);
        let jtr: Vec<f64> = (0..n).map(|i| dot(jt.row(i), &resid)).collect();
        let reg: Vec<f64> = (0..n)
            .map(|i| damping * jtj.at(i, i).max(INVERSION_DIAG_FLOOR) + INVERSION_DIAG_FLOOR)
            .collect();
        let step = match n {
            1 => vec![jtr[0] / (jtj.at(0, 0) + reg[0])],
            2 => {
                let a00 = jtj.at(0, 0) + reg[0];
                let a11 = jtj.at(1, 1) + reg[1];
                let a01 = jtj.at(0, 1);
                let a10 = jtj.at(1, 0);
                let det = a00 * a11 - a01 * a10;
                vec![
                    (a11 * jtr[0] - a01 * jtr[1]) / det,
                    (a00 * jtr[1] - a10 * jtr[0]) / det,
                ]
            }
            _ => {
                let mut a = jtj.data.clone();
                for i in 0..n {
                    a[i * n + i] += reg[i];
                }
                solve(a, n, jtr, 1)?
            }
        };
        let negated: Vec<f64> = step.iter().map(|v| -v).collect();
        Ok(domain.retract(p, &negated))
    }
}

/// Feet for `queries` (`N × R` reduced coordinates): `(positions N × n,
/// residual distances N)`. `warm` carries one prior foot per query.
pub fn invert(
    view: &SurfaceView<'_>,
    domain: &Domain,
    queries: &Matrix,
    node_coords: &Matrix,
    warm: Option<&Matrix>,
    options: InvertOptions,
) -> crate::Result<(Matrix, Vec<f64>)> {
    let n = domain.intrinsic_dim();
    let k = node_coords.rows;
    if node_coords.cols != n {
        return Err(CoreError::new(
            ErrorKind::Value,
            format!(
                "node_coords have {} columns, the domain {n}",
                node_coords.cols
            ),
        ));
    }
    let node_values = view.node_values();
    let mut positions = Matrix::zeros(queries.rows, n);
    let mut distances = Vec::with_capacity(queries.rows);
    for row in 0..queries.rows {
        let q = queries.row(row);
        let seed_dist: Vec<f64> = (0..k)
            .map(|node| {
                let v = node_values.row(node);
                v.iter()
                    .zip(q)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|a, b| seed_dist[*a].total_cmp(&seed_dist[*b]).then(a.cmp(b)));
        let (starts, iters): (Vec<Vec<f64>>, usize) = match warm {
            Some(carried) => (
                vec![
                    domain.clamp(carried.row(row)),
                    domain.clamp(node_coords.row(order[0])),
                ],
                options.warm_iter,
            ),
            None => {
                let restarts = options.n_restarts.min(k).max(1);
                (
                    order[..restarts]
                        .iter()
                        .map(|node| domain.clamp(node_coords.row(*node)))
                        .collect(),
                    options.max_iter,
                )
            }
        };
        let mut best: Option<(Vec<f64>, f64)> = None;
        for start in starts {
            let mut p = start;
            for _ in 0..iters {
                p = view.step(domain, &p, q, options.damping)?;
            }
            let value = view.value(domain, &p);
            let residual = value
                .iter()
                .zip(q)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            // NaN never wins; the first restart keeps ties.
            let better = match &best {
                None => true,
                Some((_, current)) => {
                    residual < *current || (current.is_nan() && !residual.is_nan())
                }
            };
            if better {
                best = Some((p, residual));
            }
        }
        let (p, residual) = best.expect("at least one restart");
        positions.row_mut(row).copy_from_slice(&p);
        distances.push(residual);
    }
    Ok((positions, distances))
}

/// The domain coordinates of the neutral mean's foot on a curved layer:
/// the cold solve of `(ν − mean)·readᵀ`.
pub fn neutral_origin(
    sub: &Subspace,
    domain: &Domain,
    neutral_mean: &[f64],
    node_coords: &Matrix,
) -> crate::Result<Vec<f64>> {
    if neutral_mean.len() != sub.mean.len() {
        return Err(CoreError::new(
            ErrorKind::Value,
            format!(
                "neutral mean has shape ({},), expected ({},)",
                neutral_mean.len(),
                sub.mean.len()
            ),
        ));
    }
    let shifted: Vec<f64> = neutral_mean
        .iter()
        .zip(&sub.mean)
        .map(|(a, b)| a - b)
        .collect();
    let query = Matrix {
        rows: 1,
        cols: sub.rank(),
        data: project(&shifted, &sub.read),
    };
    let view = SurfaceView::of(sub)?;
    let (positions, _) = invert(
        &view,
        domain,
        &query,
        node_coords,
        None,
        InvertOptions::default(),
    )?;
    Ok(positions.data)
}
