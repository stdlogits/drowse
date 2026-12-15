//! The lens family's host algebra: which lens kind reads a layer, and the
//! raise from a lens read to the write that steers it.
//!
//! The S lens (input Jacobians) is the faithful read of what a vector at a
//! shallow layer has read; the R lens (output Jacobians) of what a deep one
//! will make the model say. Between them a crossover band weighs both
//! ([`LensBand`], 15–35% of depth by default, a per-model prior until
//! measured). Depth is `layer / (n_layers − 1)`.
//!
//! A lens atom (`jlens/`, `slens/`) is a read: a covector `u` that scores
//! the residual by a dot product. The write that moves that reading furthest
//! per unit of Mahalanobis displacement is `Σu` ([`raise`]); folded, it
//! reads `Σ⁻¹Σu = u` again, so a push raises the token's reading and `!`
//! zeroes exactly that reading.

use std::collections::BTreeMap;

use crate::error::{CoreError, ErrorKind};
use crate::fit::whitener::Whitener;
use crate::pyfmt::float_repr;

pub const DEFAULT_BAND_LO: f64 = 0.15;
pub const DEFAULT_BAND_HI: f64 = 0.35;

/// The S→R crossover band as fractions of depth, `0 ≤ lo ≤ hi ≤ 1`;
/// `lo == hi` is a hard switch (S at or below it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensBand {
    pub lo: f64,
    pub hi: f64,
}

impl Default for LensBand {
    fn default() -> Self {
        Self {
            lo: DEFAULT_BAND_LO,
            hi: DEFAULT_BAND_HI,
        }
    }
}

impl LensBand {
    pub fn new(lo: f64, hi: f64) -> crate::Result<Self> {
        // NaN fails every comparison, as in the Python chain.
        if !(0.0 <= lo && lo <= hi && hi <= 1.0) {
            return Err(CoreError::new(
                ErrorKind::Value,
                format!(
                    "a lens band needs 0 <= lo <= hi <= 1, got ({}, {})",
                    float_repr(lo),
                    float_repr(hi)
                ),
            ));
        }
        Ok(Self { lo, hi })
    }

    /// `w_S` at normalized `depth`; `w_R = 1 − w_S`.
    pub fn s_weight(&self, depth: f64) -> f64 {
        if depth <= self.lo {
            1.0
        } else if depth >= self.hi {
            0.0
        } else {
            (self.hi - depth) / (self.hi - self.lo)
        }
    }
}

/// `layer / (n_layers − 1)`, 0 for a one-layer model.
pub fn layer_depth(layer: usize, n_layers: usize) -> f64 {
    if n_layers <= 1 {
        0.0
    } else {
        layer as f64 / (n_layers - 1) as f64
    }
}

/// `(w_S, w_R)` for every layer `0..n_layers`, each pair summing to 1.
pub fn kind_weights(n_layers: usize, band: LensBand) -> crate::Result<Vec<(f64, f64)>> {
    if n_layers < 1 {
        return Err(CoreError::new(
            ErrorKind::Value,
            format!("n_layers must be at least 1, got {n_layers}"),
        ));
    }
    Ok((0..n_layers)
        .map(|layer| {
            let w_s = band.s_weight(layer_depth(layer, n_layers));
            (w_s, 1.0 - w_s)
        })
        .collect())
}

/// `w_S` at each of `layers`, normalized to sum 1 over them (all zeros when
/// none has S weight): an `slens/` probe's layer weights.
pub fn s_weights(layers: &[usize], n_layers: usize, band: LensBand) -> crate::Result<Vec<f64>> {
    let table = kind_weights(n_layers, band)?;
    let raw = layers
        .iter()
        .map(|layer| {
            table.get(*layer).map(|(w_s, _)| *w_s).ok_or_else(|| {
                CoreError::new(
                    ErrorKind::Value,
                    format!("layer {layer} is outside a {n_layers}-layer model"),
                )
            })
        })
        .collect::<crate::Result<Vec<f64>>>()?;
    let total: f64 = raw.iter().sum();
    Ok(if total > 0.0 {
        raw.iter().map(|w| w / total).collect()
    } else {
        vec![0.0; raw.len()]
    })
}

/// Raise a lens atom's read covectors (`{layer: [D]}`) to its steering
/// profile, `Σu` per layer under `whitener`, which must cover every layer.
pub fn raise(
    name: &str,
    whitener: Option<&Whitener>,
    reads: &BTreeMap<usize, Vec<f64>>,
) -> crate::Result<BTreeMap<usize, Vec<f64>>> {
    let covering = whitener.filter(|w| reads.keys().all(|layer| w.contains(*layer)));
    let Some(whitener) = covering else {
        let layers: Vec<String> = reads.keys().map(usize::to_string).collect();
        return Err(CoreError::new(
            ErrorKind::Whitener,
            format!(
                "{name} needs a Mahalanobis whitener covering its layers [{}]: a lens atom \
                 is a read, and steering writes along its whitener-raised vector",
                layers.join(", ")
            ),
        ));
    };
    reads
        .iter()
        .map(|(layer, u)| Ok((*layer, whitener.apply(*layer, u, u.len())?)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_band_splits_depth_between_the_lenses() {
        let band = LensBand::default();
        let weights = kind_weights(21, band).unwrap();
        assert_eq!(weights[0], (1.0, 0.0));
        assert_eq!(weights[3], (1.0, 0.0)); // depth 0.15
        assert!((weights[5].0 - 0.5).abs() < 1e-12); // depth 0.25
        assert_eq!(weights[7], (0.0, 1.0)); // depth 0.35
        assert_eq!(kind_weights(1, band).unwrap(), vec![(1.0, 0.0)]);
        assert!(kind_weights(0, band).is_err());
        let s = s_weights(&[0, 5, 20], 21, band).unwrap();
        assert!((s[0] - 2.0 / 3.0).abs() < 1e-12 && s[2] == 0.0);
        assert_eq!(s_weights(&[20], 21, band).unwrap(), vec![0.0]);
        let err = LensBand::new(0.5, 0.2).unwrap_err();
        assert_eq!(
            err.message,
            "a lens band needs 0 <= lo <= hi <= 1, got (0.5, 0.2)"
        );
        let hard = LensBand::new(0.3, 0.3).unwrap();
        assert_eq!((hard.s_weight(0.3), hard.s_weight(0.31)), (1.0, 0.0));
    }

    #[test]
    fn raising_needs_a_covering_whitener() {
        let reads = BTreeMap::from([(2, vec![1.0, 0.0]), (4, vec![0.0, 1.0])]);
        let err = raise("jlens/cat", None, &reads).unwrap_err();
        assert_eq!(err.kind, ErrorKind::Whitener);
        assert_eq!(
            err.message,
            "jlens/cat needs a Mahalanobis whitener covering its layers [2, 4]: a lens atom \
             is a read, and steering writes along its whitener-raised vector"
        );
    }
}
