//! Discriminative Layer Selection over node centroids.
//!
//! An axis is kept when the nodes' readings relative to the neutral
//! baseline straddle zero (a negative and a positive both present): it then
//! separates node positions across neutral instead of carrying an offset
//! every node shares. At two nodes this is the bipolar opposite-sign test,
//! so a 2-node subspace keeps exactly a steering vector's DLS layer set.

use std::collections::{BTreeMap, BTreeSet};

use super::subspace::{Matrix, dot};

/// Kept axes per layer. `layer_means` `None` (or empty) disables DLS: every
/// axis of every layer is kept. A layer without a baseline keeps every
/// non-degenerate axis. Zero-norm read rows never count. When no axis
/// anywhere passes, every checkable axis is kept.
pub fn compute_dls_axes(
    node_centroids: &BTreeMap<usize, Matrix>,
    reads: &BTreeMap<usize, Matrix>,
    layer_means: Option<&BTreeMap<usize, Vec<f64>>>,
) -> BTreeMap<usize, BTreeSet<usize>> {
    let Some(means) = layer_means.filter(|m| !m.is_empty()) else {
        return node_centroids
            .keys()
            .map(|layer| {
                let rank = reads.get(layer).map_or(1, |r| r.rows);
                (*layer, (0..rank).collect())
            })
            .collect();
    };
    let mut keep = BTreeMap::new();
    let mut checkable = BTreeMap::new();
    let mut any_pass = false;
    for (layer, centroids) in node_centroids {
        let Some(read) = reads.get(layer) else {
            continue;
        };
        let norms: Vec<f64> = (0..read.rows)
            .map(|r| dot(read.row(r), read.row(r)).sqrt())
            .collect();
        let layer_checkable: BTreeSet<usize> =
            (0..read.rows).filter(|r| norms[*r] >= 1e-12).collect();
        let layer_keep: BTreeSet<usize> = match means.get(layer) {
            None => layer_checkable.clone(),
            Some(mean) => layer_checkable
                .iter()
                .copied()
                .filter(|axis| {
                    let row = read.row(*axis);
                    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                    for node in 0..centroids.rows {
                        let projection = centroids
                            .row(node)
                            .iter()
                            .zip(mean)
                            .zip(row)
                            .map(|((c, m), p)| (c - m) * p)
                            .sum::<f64>()
                            / norms[*axis];
                        lo = lo.min(projection);
                        hi = hi.max(projection);
                    }
                    lo < 0.0 && hi > 0.0
                })
                .collect(),
        };
        if !layer_checkable.is_empty() {
            checkable.insert(*layer, layer_checkable);
        }
        if !layer_keep.is_empty() {
            keep.insert(*layer, layer_keep);
            any_pass = true;
        }
    }
    if any_pass { keep } else { checkable }
}
