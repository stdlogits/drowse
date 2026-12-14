//! A fitted manifold's geometry, as the fit, fold and transfer produce it:
//! the domain, the node layout and labels, and per layer the subspace, its
//! budget share and (curved) its neutral origin.
//!
//! Hosts keep their own device form; this is the canonical CPU form the
//! core math reads and writes.

use std::collections::BTreeMap;

use super::domain::Domain;
use super::subspace::{Matrix, Subspace};

#[derive(Clone, Debug)]
pub struct Manifold {
    pub name: String,
    pub domain: Domain,
    pub node_labels: Vec<String>,
    /// `K × n` authoring coordinates.
    pub node_coords: Matrix,
    pub layers: BTreeMap<usize, Subspace>,
    pub feature_space: String,
    pub node_roles: Vec<Option<String>>,
    pub node_kinds: Vec<Option<String>>,
    pub shares: BTreeMap<usize, f64>,
    /// Curved layers only: the neutral foot in authoring coordinates.
    pub origins: BTreeMap<usize, Vec<f64>>,
}

impl Manifold {
    /// Every layer is a flat rank-1 ray (a folded steering vector).
    pub fn is_foldable_vector(&self) -> bool {
        !self.layers.is_empty() && self.layers.values().all(|s| s.is_affine() && s.rank() == 1)
    }
}
