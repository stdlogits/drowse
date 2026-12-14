//! Folding a per-layer direction profile into a one-node flat manifold, and
//! projecting one profile against another (LEACE) in the neutral metric.

use std::collections::BTreeMap;

use super::domain::Domain;
use super::manifold::Manifold;
use super::subspace::{Matrix, Subspace, dot, lift, project};
use super::whitener::{Projection, Whitener};
use crate::error::{CoreError, ErrorKind};
use crate::pyfmt::str_repr;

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

/// Fold `directions` (`{layer: δ}`) into a one-node neutral-anchored ray:
/// per layer `basis = δ/‖δ‖_M`, `read = Σ⁻¹δ/‖δ‖_M`, the node at
/// `‖δ‖_M`, and the share `‖δ‖_M`. Zero layers drop.
pub fn fold_directions_to_subspace(
    name: &str,
    directions: &BTreeMap<usize, Vec<f64>>,
    neutral_means: &BTreeMap<usize, Vec<f64>>,
    whitener: Option<&Whitener>,
    label: &str,
    feature_space: &str,
) -> crate::Result<Manifold> {
    let present: Vec<usize> = directions.keys().copied().collect();
    if present.is_empty() {
        return Err(CoreError::new(
            ErrorKind::Value,
            "cannot fold an empty direction profile",
        ));
    }
    let missing: Vec<usize> = present
        .iter()
        .copied()
        .filter(|l| !neutral_means.contains_key(l))
        .collect();
    if !missing.is_empty() {
        return Err(CoreError::new(
            ErrorKind::Whitener,
            format!(
                "folding {} requires neutral means for every layer; missing {}",
                str_repr(name),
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
                    "folding {} requires a Mahalanobis whitener covering every layer {}",
                    str_repr(name),
                    list(&present)
                ),
            ));
        }
    };
    let mut layers = BTreeMap::new();
    let mut shares = BTreeMap::new();
    for (layer, d) in directions {
        if dot(d, d).sqrt() <= 1e-12 {
            continue;
        }
        let sinv = whitener.apply_inv(*layer, d, d.len())?;
        let norm = dot(d, &sinv).max(0.0).sqrt();
        if norm <= 1e-12 {
            continue;
        }
        let basis = Matrix::new(1, d.len(), d.iter().map(|v| v / norm).collect())?;
        let read = Matrix::new(1, d.len(), sinv.iter().map(|v| v / norm).collect())?;
        let mean = lift(&project(&neutral_means[layer], &read), &basis);
        let node = Matrix::new(1, 1, vec![norm])?;
        layers.insert(
            *layer,
            Subspace::affine(mean, basis, read, Some(node), None)?,
        );
        shares.insert(*layer, norm);
    }
    if layers.is_empty() {
        return Err(CoreError::new(
            ErrorKind::Value,
            "cannot fold a direction profile containing only zero vectors",
        ));
    }
    Ok(Manifold {
        name: name.to_string(),
        domain: Domain::custom(1),
        node_labels: vec![label.to_string()],
        node_coords: Matrix::new(1, 1, vec![1.0])?,
        layers,
        feature_space: feature_space.to_string(),
        node_roles: vec![None],
        node_kinds: vec![None],
        shares,
        origins: BTreeMap::new(),
    })
}

/// LEACE `base` against `onto` per layer, in `base`'s layer order: `~`
/// keeps the Mahalanobis-aligned component (a layer `onto` lacks, or whose
/// projection is all zero, drops); `|` erases it (a layer `onto` lacks
/// passes through).
pub fn project_profile(
    base: &[(usize, Vec<f64>)],
    onto: &BTreeMap<usize, Vec<f64>>,
    operator: &str,
    whitener: Option<&Whitener>,
) -> crate::Result<Vec<(usize, Vec<f64>)>> {
    let projection = Projection::parse(operator)?;
    let mut projected_layers: Vec<usize> = base
        .iter()
        .map(|(l, _)| *l)
        .filter(|l| onto.contains_key(l))
        .collect();
    projected_layers.sort_unstable();
    projected_layers.dedup();
    let whitener = match whitener {
        Some(w) if projected_layers.iter().all(|l| w.contains(*l)) => w,
        _ => {
            return Err(CoreError::new(
                ErrorKind::Whitener,
                format!(
                    "project_profile requires a Mahalanobis whitener covering every \
                     projected layer {}; regenerate the neutral activation cache for this \
                     model (the Euclidean path is gone)",
                    list(&projected_layers)
                ),
            ));
        }
    };
    let mut out = Vec::new();
    for (layer, b) in base {
        let Some(o) = onto.get(layer) else {
            if projection == Projection::Away {
                out.push((*layer, b.clone()));
            }
            continue;
        };
        let projected = whitener.leace_project(*layer, b, o, projection)?;
        if projection == Projection::Onto && projected.iter().all(|v| *v == 0.0) {
            continue;
        }
        out.push((*layer, projected));
    }
    if out.is_empty() {
        let mut base_layers: Vec<usize> = base.iter().map(|(l, _)| *l).collect();
        base_layers.sort_unstable();
        let onto_layers: Vec<usize> = onto.keys().copied().collect();
        return Err(CoreError::new(
            ErrorKind::SteeringComposition,
            format!(
                "project_profile: no layers produced for operator {} (base layers: {}, onto layers: {})",
                str_repr(operator),
                list(&base_layers),
                list(&onto_layers)
            ),
        ));
    }
    Ok(out)
}
