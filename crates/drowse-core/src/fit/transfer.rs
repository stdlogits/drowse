//! Carrying a fitted manifold into another model through a per-layer
//! alignment, re-orthonormalized and re-baked in the target's metric.

use std::collections::BTreeMap;

use super::invert::neutral_origin;
use super::linalg::{cholesky, symmetric_eigen};
use super::manifold::Manifold;
use super::math::{self, F32_EPSILON};
use super::procrustes::LayerAlignment;
use super::subspace::{Matrix, Subspace, dual_read, eval_rbf, subspace_share};
use super::whitener::Whitener;
use crate::error::{CoreError, ErrorKind};
use crate::pyfmt::str_repr;

fn value_error(message: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::Value, message)
}

fn list(layers: &[usize]) -> String {
    format!(
        "[{}]",
        layers
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// `L⁻¹ B` for lower-triangular `L` (`r × r`) and `B` (`r × D`).
fn solve_lower(lower: &Matrix, b: &Matrix) -> Matrix {
    let r = lower.rows;
    let mut out = b.clone();
    for row in 0..r {
        for inner in 0..row {
            let factor = lower.at(row, inner);
            if factor == 0.0 {
                continue;
            }
            let (head, tail) = out.data.split_at_mut(row * out.cols);
            let source = &head[inner * out.cols..(inner + 1) * out.cols];
            for (slot, value) in tail[..out.cols].iter_mut().zip(source) {
                *slot -= factor * value;
            }
        }
        let diagonal = lower.at(row, row);
        for value in out.row_mut(row) {
            *value /= diagonal;
        }
    }
    out
}

/// Map `src` through `alignment` into the target metric. Layers the
/// alignment does not cover drop; shares and curved origins are re-baked
/// against the target whitener and neutral means.
pub fn transfer_manifold_subspaces(
    src: &Manifold,
    alignment: &BTreeMap<usize, LayerAlignment>,
    whitener: Option<&Whitener>,
    target_layer_means: &BTreeMap<usize, Vec<f64>>,
    from_model: &str,
    to_model: &str,
) -> crate::Result<Manifold> {
    let covered: Vec<usize> = src
        .layers
        .keys()
        .copied()
        .filter(|l| alignment.contains_key(l))
        .collect();
    if covered.is_empty() {
        let fitted: Vec<usize> = src.layers.keys().copied().collect();
        return Err(value_error(format!(
            "alignment for {} → {} covered none of the source manifold's fitted layers ({})",
            str_repr(from_model),
            str_repr(to_model),
            list(&fitted)
        )));
    }
    let whitener = match whitener {
        Some(w) if covered.iter().all(|l| w.contains(*l)) => w,
        _ => {
            return Err(CoreError::new(
                ErrorKind::Whitener,
                format!(
                    "manifold transfer requires a Mahalanobis whitener covering every \
                     transferred layer {}; generate neutral activations for the TARGET \
                     model first (the Euclidean path is gone)",
                    list(&covered)
                ),
            ));
        }
    };
    let mut layers = BTreeMap::new();
    for layer in &covered {
        let sub = &src.layers[layer];
        let map = &alignment[layer];
        let raw_basis = map.apply_vectors(&sub.basis);
        let mean = map
            .apply_points(&Matrix::new(1, sub.mean.len(), sub.mean.clone())?)
            .data;
        let rank = raw_basis.rows;
        if raw_basis.cols < rank {
            return Err(value_error(format!(
                "alignment for layer {layer} cannot carry rank-{rank} source subspace into \
                 target shape ({rank}, {})",
                raw_basis.cols
            )));
        }
        let raw_read = Matrix::new(
            rank,
            raw_basis.cols,
            whitener.apply_inv(*layer, &raw_basis.data, raw_basis.cols)?,
        )?;
        let product = raw_basis.mul_t(&raw_read);
        let mut gram = Matrix::zeros(rank, rank);
        for i in 0..rank {
            for j in 0..rank {
                gram.data[i * rank + j] = 0.5 * (product.at(i, j) + product.at(j, i));
            }
        }
        let identity = Matrix::identity(rank);
        let near_identity = gram
            .data
            .iter()
            .zip(&identity.data)
            .all(|(g, e)| (g - e).abs() <= 1e-5 + 1e-5 * e.abs());
        let (basis, read, reduced_map) = if near_identity {
            (raw_basis, raw_read, identity)
        } else {
            let (values, _) = symmetric_eigen(&gram.data, rank)?;
            let largest = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let tolerance = F32_EPSILON * rank.max(raw_basis.cols) as f64 * largest;
            if values.iter().any(|v| *v <= tolerance) {
                return Err(value_error(format!(
                    "alignment for layer {layer} collapses the rank-{rank} manifold subspace; \
                     refusing a rank-deficient transfer"
                )));
            }
            let lower = Matrix::new(
                rank,
                rank,
                cholesky(&gram.data, rank)?.ok_or_else(|| {
                    value_error(format!(
                        "layer {layer}: transferred frame Gram is not positive definite"
                    ))
                })?,
            )?;
            let basis = solve_lower(&lower, &raw_basis);
            let read = dual_read(&basis, &solve_lower(&lower, &raw_read))?;
            (basis, read, lower)
        };
        let mut moved = Subspace {
            mean,
            basis,
            read,
            surface: sub.surface.clone(),
            coord_offset: sub.coord_offset.clone(),
            coord_scale: sub.coord_scale.clone(),
            node_coords: sub.node_coords.clone(),
            affine_map: sub.affine_map.clone(),
        };
        match moved.surface.as_mut() {
            None => {
                let source_map = sub
                    .affine_map
                    .clone()
                    .unwrap_or_else(|| Matrix::identity(sub.rank()));
                moved.affine_map = Some(source_map.mul(&reduced_map));
                moved.node_coords = sub.node_coords.as_ref().map(|nc| nc.mul(&reduced_map));
            }
            Some(surface) => {
                surface.rbf_weights = surface.rbf_weights.mul(&reduced_map);
                surface.poly_coeffs = surface.poly_coeffs.mul(&reduced_map);
                if let Some(poly) = surface.sigma_poly_coeffs.as_mut() {
                    // log of the reduced map's mean singular-value scale.
                    let ltl = reduced_map.transpose().mul(&reduced_map);
                    let (values, _) = symmetric_eigen(&ltl.data, rank)?;
                    let log_scale = values
                        .iter()
                        .map(|v| math::ln(v.max(0.0).sqrt().max(1e-30)))
                        .sum::<f64>()
                        / rank as f64;
                    poly.data[0] += log_scale;
                }
            }
        }
        layers.insert(*layer, moved);
    }
    let missing: Vec<usize> = layers
        .iter()
        .filter(|(l, s)| !s.is_affine() && !target_layer_means.contains_key(l))
        .map(|(l, _)| *l)
        .collect();
    if !missing.is_empty() {
        return Err(CoreError::new(
            ErrorKind::Whitener,
            format!(
                "manifold transfer requires target neutral means covering every transferred \
                 layer; missing {}",
                list(&missing)
            ),
        ));
    }
    let mut shares = BTreeMap::new();
    for (layer, sub) in &layers {
        let coords = match &sub.surface {
            None => {
                let coords = sub.node_coords.clone().ok_or_else(|| {
                    CoreError::new(
                        ErrorKind::Value,
                        "transfer_manifold_subspaces: affine LayerSubspace has node_coords=None \
                         — the saved manifold sidecar may be corrupt",
                    )
                })?;
                if coords.rows == 1 {
                    let world = super::subspace::lift(coords.row(0), &sub.basis);
                    shares.insert(
                        *layer,
                        whitener.mahalanobis_norms(*layer, &world, world.len())?[0],
                    );
                    continue;
                }
                coords
            }
            Some(surface) => {
                let k = surface.node_params.rows;
                let mut values = Matrix::zeros(k, sub.rank());
                for node in 0..k {
                    let v = eval_rbf(
                        &surface.node_params,
                        &surface.rbf_weights,
                        &surface.poly_coeffs,
                        surface.node_params.row(node),
                    );
                    values.row_mut(node).copy_from_slice(&v);
                }
                values
            }
        };
        let centered = coords.sub_row(&coords.mean_rows());
        shares.insert(
            *layer,
            subspace_share(&centered, &sub.basis, whitener, *layer)?,
        );
    }
    let mut origins = BTreeMap::new();
    for (layer, sub) in &layers {
        if !sub.is_affine() {
            origins.insert(
                *layer,
                neutral_origin(
                    sub,
                    &src.domain,
                    &target_layer_means[layer],
                    &src.node_coords,
                )?,
            );
        }
    }
    Ok(Manifold {
        layers,
        shares,
        origins,
        ..src.clone()
    })
}
