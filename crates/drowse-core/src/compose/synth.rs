//! Synthesis: one trigger group's affine terms composed into one
//! Mahalanobis-orthonormal frame per layer.
//!
//! Every affine term of a group (vectors, poles, `~`/`|` projections, `!`
//! ablations, affine `%`) arrives as a push fragment or an ablation
//! fragment. Per layer, [`synthesize_subspace`] builds the merged frame:
//! push axes first, then the ablation operator diagonalized on the
//! remaining span, with the push target and the per-axis ablation
//! coefficient κ. Lowering ([`super::lower`]) normalizes the shares, applies
//! the gain and folds κ into the program.

use std::collections::BTreeMap;

use crate::error::{CoreError, ErrorKind, Result};
use crate::fit::linalg::symmetric_eigen;
use crate::fit::subspace::{Matrix, dot, dual_read, lift, project};
use crate::fit::whitener::Whitener;

/// The synthesis tolerance: coefficients, norms and eigenvalues below it
/// drop.
pub const SYNTH_EPS: f64 = 1e-9;

/// The tolerance [`ortho_frame`] drops a collinear row at, in unit space.
pub const ORTHO_EPS: f64 = 1e-6;

/// An affine push: per layer its write rows (`R_i × D`) and the target in
/// that basis (`R_i`; missing means no displacement, the rows still join
/// the span), scaled by `coeff`.
#[derive(Clone, Debug)]
pub struct PushFragment {
    pub basis: BTreeMap<usize, Matrix>,
    pub coords: BTreeMap<usize, Vec<f64>>,
    pub coeff: f64,
}

/// An ablation: per layer the directions to remove (each row its own
/// direction), by the signed fraction `coeff`.
#[derive(Clone, Debug)]
pub struct AblateFragment {
    pub directions: BTreeMap<usize, Matrix>,
    pub coeff: f64,
}

/// One synthesized layer: the anchor (the neutral mean), the
/// Mahalanobis-orthonormal frame (`R × D` write and dual read rows), the
/// push target in it (`R`), the requested per-axis ablation coefficient
/// (`R`: 0 on push axes) and the un-normalized share.
#[derive(Clone, Debug)]
pub struct SynthLayer {
    pub mean: Vec<f64>,
    pub basis: Matrix,
    pub read: Matrix,
    pub target: Vec<f64>,
    pub kappa: Vec<f64>,
    pub share: f64,
}

/// Ordered Gram-Schmidt of write `rows` in the metric their `reads` define
/// (`⟨u, v⟩_M = u · read(v)`), carrying every operation onto the reads so
/// they stay dual. Each row is unit-normalized first; a row whose residual
/// against the accepted rows falls below `eps` drops. Returns the
/// orthonormal write rows, their dual read rows (`P Bᵀ = I`) and the
/// indices of the rows that became axes. Order matters: push rows before
/// ablation rows keep the push inside the earlier axes.
pub fn ortho_frame(
    rows: &Matrix,
    reads: &Matrix,
    eps: f64,
) -> Result<(Matrix, Matrix, Vec<usize>)> {
    let width = rows.cols;
    let mut accepted: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut kept = Vec::new();
    for i in 0..rows.rows {
        let mut b = rows.row(i).to_vec();
        let mut r = reads.row(i).to_vec();
        let n2 = dot(&b, &r);
        if n2 < 1e-24 {
            continue;
        }
        let n = n2.sqrt();
        scale(&mut b, 1.0 / n);
        scale(&mut r, 1.0 / n);
        for (ab, ar) in &accepted {
            let c = dot(ar, &b);
            axpy(&mut b, -c, ab);
            axpy(&mut r, -c, ar);
        }
        let n2 = dot(&b, &r);
        if n2 < eps * eps {
            continue;
        }
        let n = n2.sqrt();
        scale(&mut b, 1.0 / n);
        scale(&mut r, 1.0 / n);
        accepted.push((b, r));
        kept.push(i);
    }
    if accepted.is_empty() {
        return Ok((Matrix::zeros(0, width), Matrix::zeros(0, width), kept));
    }
    let count = accepted.len();
    let basis = Matrix::new(
        count,
        width,
        accepted
            .iter()
            .flat_map(|(b, _)| b.iter().copied())
            .collect(),
    )?;
    let read = Matrix::new(
        count,
        width,
        accepted
            .iter()
            .flat_map(|(_, r)| r.iter().copied())
            .collect(),
    )?;
    let read = dual_read(&basis, &read)?;
    Ok((basis, read, kept))
}

/// Compose one trigger group into one affine frame per layer.
///
/// Per layer, over every layer any fragment touches, in the Mahalanobis
/// metric: orthonormalize the push span; project each ablation direction
/// out of it (push wins a shared direction) and diagonalize the reduced
/// ablation operator `Σ coeffᵢ uᵢuᵢᵀ` on the remaining span, one exact
/// coefficient per axis; the target is the merged frame's reading of the
/// whitened-unit push `Σ (coeffᵢ/‖Δᵢ‖_M) Δᵢ`, and the share the raw push's
/// Mahalanobis norm `‖Σ coeffᵢ Δᵢ‖_M` (a pure-ablation layer takes a
/// positive proxy: gain compensation cancels its share). Layers that end
/// with no axis, or no share, drop.
///
/// The metric is all-or-nothing: a missing neutral mean or a whitener that
/// does not cover every layer raises `WhitenerError` before any work.
pub fn synthesize_subspace(
    push: &[PushFragment],
    ablate: &[AblateFragment],
    means: &BTreeMap<usize, Vec<f64>>,
    whitener: Option<&Whitener>,
    eps: f64,
) -> Result<BTreeMap<usize, SynthLayer>> {
    let mut present: Vec<usize> = push
        .iter()
        .flat_map(|p| p.basis.keys().copied())
        .chain(ablate.iter().flat_map(|a| a.directions.keys().copied()))
        .collect();
    present.sort_unstable();
    present.dedup();
    let missing: Vec<usize> = present
        .iter()
        .copied()
        .filter(|l| !means.contains_key(l))
        .collect();
    if !missing.is_empty() {
        return Err(CoreError::new(
            ErrorKind::Whitener,
            format!(
                "steering synthesis requires neutral means for every layer; missing {}",
                list(&missing)
            ),
        ));
    }
    let whitener = match whitener {
        Some(w) if present.iter().all(|l| w.contains(*l)) => w,
        _ => {
            return Err(CoreError::new(
                ErrorKind::Whitener,
                format!(
                    "steering synthesis requires a Mahalanobis whitener covering every layer {}",
                    list(&present)
                ),
            ));
        }
    };

    let mut out = BTreeMap::new();
    for layer in present {
        let neutral = &means[&layer];
        let width = neutral.len();

        // Push fragments at this layer: their rows join the span, and each
        // contributes `coeff · (coords @ basis)`.
        let mut push_rows: Vec<&[f64]> = Vec::new();
        let mut frags: Vec<(f64, Vec<f64>)> = Vec::new();
        for fragment in push {
            if fragment.coeff.abs() < eps {
                continue;
            }
            let Some(basis) = fragment.basis.get(&layer) else {
                continue;
            };
            check_width(basis.cols, width, layer)?;
            if dot(&basis.data, &basis.data).sqrt() < eps {
                continue;
            }
            let world = match fragment.coords.get(&layer) {
                Some(coords) => {
                    if coords.len() != basis.rows {
                        return Err(CoreError::new(
                            ErrorKind::Value,
                            format!(
                                "push coordinates at layer {layer} have {} values for {} rows",
                                coords.len(),
                                basis.rows
                            ),
                        ));
                    }
                    lift(coords, basis)
                }
                None => vec![0.0; width],
            };
            push_rows.extend((0..basis.rows).map(|r| basis.row(r)));
            frags.push((fragment.coeff, world));
        }

        let mut ablate_rows: Vec<(f64, &[f64])> = Vec::new();
        for fragment in ablate {
            if fragment.coeff.abs() < eps {
                continue;
            }
            let Some(directions) = fragment.directions.get(&layer) else {
                continue;
            };
            check_width(directions.cols, width, layer)?;
            for r in 0..directions.rows {
                let row = directions.row(r);
                if dot(row, row).sqrt() >= eps {
                    ablate_rows.push((fragment.coeff, row));
                }
            }
        }

        let mut raw_delta = vec![0.0; width];
        for (coeff, world) in &frags {
            axpy(&mut raw_delta, *coeff, world);
        }

        // One Σ⁻¹ pass over every row the layer needs: push rows, ablation
        // rows, each fragment's world direction and the raw push (last).
        let n_push = push_rows.len();
        let n_ab = ablate_rows.len();
        let mut stacked: Vec<f64> = Vec::with_capacity((n_push + n_ab + frags.len() + 1) * width);
        for row in &push_rows {
            stacked.extend_from_slice(row);
        }
        for (_, row) in &ablate_rows {
            stacked.extend_from_slice(row);
        }
        for (_, world) in &frags {
            stacked.extend_from_slice(world);
        }
        stacked.extend_from_slice(&raw_delta);
        let sinv = whitener.apply_inv(layer, &stacked, width)?;
        let total = stacked.len() / width.max(1);
        let norms: Vec<f64> = (0..total)
            .map(|i| {
                dot(
                    &stacked[i * width..(i + 1) * width],
                    &sinv[i * width..(i + 1) * width],
                )
                .max(0.0)
                .sqrt()
            })
            .collect();
        let row_at = |buf: &[f64], i: usize| buf[i * width..(i + 1) * width].to_vec();
        let ab_norms = &norms[n_push..n_push + n_ab];
        let frag_norms = &norms[n_push + n_ab..n_push + n_ab + frags.len()];

        let ablate_share: f64 = ablate_rows
            .iter()
            .zip(ab_norms)
            .map(|((coeff, _), norm)| coeff.abs() * norm.max(eps))
            .sum();

        // The whitened-unit push target in world coordinates; if every
        // push cancels it must not suppress an ablation on the same axis.
        let mut world_target = vec![0.0; width];
        for ((coeff, world), norm) in frags.iter().zip(frag_norms) {
            if *norm > eps {
                axpy(&mut world_target, coeff / norm, world);
            }
        }
        let has_push = dot(&world_target, &world_target).sqrt() >= eps;

        let (b_push, p_push) = if has_push {
            let rows = Matrix::new(n_push, width, stacked[..n_push * width].to_vec())?;
            let reads = Matrix::new(n_push, width, sinv[..n_push * width].to_vec())?;
            let (b, p, _) = ortho_frame(&rows, &reads, ORTHO_EPS)?;
            (b, p)
        } else {
            (Matrix::zeros(0, width), Matrix::zeros(0, width))
        };

        // Each ablation row, Mahalanobis-unit, with its push-span component
        // removed Mahalanobis-orthogonally (coefficients `P_push · u`).
        let mut projected: Vec<(f64, Vec<f64>, Vec<f64>)> = Vec::new();
        for (i, (coeff, _)) in ablate_rows.iter().enumerate() {
            let norm = ab_norms[i];
            if norm < eps {
                continue;
            }
            let mut residual = row_at(&stacked, n_push + i);
            let mut residual_read = row_at(&sinv, n_push + i);
            scale(&mut residual, 1.0 / norm);
            scale(&mut residual_read, 1.0 / norm);
            if b_push.rows > 0 {
                let coef = project(&residual, &p_push);
                for (a, c) in coef.iter().enumerate() {
                    axpy(&mut residual, -c, b_push.row(a));
                    axpy(&mut residual_read, -c, p_push.row(a));
                }
            }
            let rn = dot(&residual, &residual_read).max(0.0).sqrt();
            if rn >= eps {
                scale(&mut residual, 1.0 / rn);
                scale(&mut residual_read, 1.0 / rn);
                projected.push((*coeff, residual, residual_read));
            }
        }

        // The reduced ablation operator, diagonalized in its own span so
        // unequal, repeated and signed terms each keep their exact
        // coefficient. Eigenvalues ascend, as `torch.linalg.eigh` orders
        // them.
        let mut b_ab = Matrix::zeros(0, width);
        let mut p_ab = Matrix::zeros(0, width);
        let mut eigenvalues: Vec<f64> = Vec::new();
        if !projected.is_empty() {
            let count = projected.len();
            let rows = Matrix::new(
                count,
                width,
                projected
                    .iter()
                    .flat_map(|(_, r, _)| r.iter().copied())
                    .collect(),
            )?;
            let reads = Matrix::new(
                count,
                width,
                projected
                    .iter()
                    .flat_map(|(_, _, r)| r.iter().copied())
                    .collect(),
            )?;
            let (b_span, p_span, _) = ortho_frame(&rows, &reads, ORTHO_EPS)?;
            let k = b_span.rows;
            let mut reduced = vec![0.0; k * k];
            for (coeff, row, _) in &projected {
                let coord = project(row, &p_span);
                for i in 0..k {
                    for j in 0..k {
                        reduced[i * k + j] += coeff * coord[i] * coord[j];
                    }
                }
            }
            let (values, vectors) = symmetric_eigen(&reduced, k)?;
            let mut keep_rows_b = Vec::new();
            let mut keep_rows_p = Vec::new();
            for column in (0..k).rev() {
                if values[column].abs() < eps {
                    continue;
                }
                let v: Vec<f64> = (0..k).map(|row| vectors[row * k + column]).collect();
                keep_rows_b.extend(lift(&v, &b_span));
                keep_rows_p.extend(lift(&v, &p_span));
                eigenvalues.push(values[column]);
            }
            b_ab = Matrix::new(eigenvalues.len(), width, keep_rows_b)?;
            p_ab = Matrix::new(eigenvalues.len(), width, keep_rows_p)?;
        }

        if b_push.rows == 0 && b_ab.rows == 0 {
            continue;
        }
        let rank = b_push.rows + b_ab.rows;
        let mut basis_data = b_push.data.clone();
        basis_data.extend_from_slice(&b_ab.data);
        let mut read_data = p_push.data.clone();
        read_data.extend_from_slice(&p_ab.data);
        let basis = Matrix::new(rank, width, basis_data)?;
        let read = Matrix::new(rank, width, read_data)?;

        let (share, target) = if has_push {
            // The whitened raw displacement is the layer's profile weight;
            // its absolute scale cancels under mean-1 normalization.
            let mut share = norms[total - 1];
            if share < eps {
                share = frags
                    .iter()
                    .zip(frag_norms)
                    .map(|((coeff, _), norm)| coeff.abs() * norm)
                    .sum();
            }
            (share, project(&world_target, &read))
        } else {
            (ablate_share, vec![0.0; rank])
        };
        if share < eps {
            continue;
        }
        let mut kappa = vec![0.0; b_push.rows];
        kappa.extend(eigenvalues);
        out.insert(
            layer,
            SynthLayer {
                mean: neutral.clone(),
                basis,
                read,
                target,
                kappa,
                share,
            },
        );
    }
    Ok(out)
}

fn check_width(cols: usize, width: usize, layer: usize) -> Result<()> {
    if cols != width {
        return Err(CoreError::new(
            ErrorKind::Value,
            format!(
                "steering directions at layer {layer} have width {cols}, but the neutral mean has {width}"
            ),
        ));
    }
    Ok(())
}

pub(crate) fn scale(v: &mut [f64], factor: f64) {
    for value in v {
        *value *= factor;
    }
}

/// `y += a·x`.
pub(crate) fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    for (slot, value) in y.iter_mut().zip(x) {
        *slot += a * value;
    }
}

/// Python's `repr` of a list of layer indices.
pub(crate) fn list(layers: &[usize]) -> String {
    format!(
        "[{}]",
        layers
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}
