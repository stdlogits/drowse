//! Lowering: gains, shares, κ compensation and the curved/affine
//! orthogonalization, from composed terms to program writes.
//!
//! Every steering gain rides the mean-1 per-layer share weighting
//! ([`normalize_shares_mean1`]):
//!
//! - affine `along`: `eff_along_L = share_L · SUBSPACE_GAIN`;
//! - curved `along`: `eff_along_L = along · share_L · MANIFOLD_ALONG_GAIN`
//!   (a periodic box domain drops the weighting and clamps to `[0, 1]`);
//! - `onto`: `eff_onto_L = min(1, onto · share_L · MANIFOLD_ONTO_GAIN)`.

use std::collections::BTreeMap;

use super::synth::{ORTHO_EPS, SYNTH_EPS, SynthLayer, list, ortho_frame};
use crate::error::{CoreError, ErrorKind, Result};
use crate::fit::manifold::Manifold;
use crate::fit::subspace::{Matrix, dot, lift, project};
use crate::pyfmt::str_repr;

/// Affine `along` gain. Synthesis emits a whitened-unit target per push, so
/// a typical layer's whitened push is `GAIN·α`. Calibrated by matching the
/// neutral-text NLL cost of the covector-write code at α ∈ {0.25, 0.5, 1}
/// across SmolLM2-360M, gemma-3-4b, Llama-3.1-8B and gemma-4-12b (half its
/// earlier 16): α ≈ 0.5 is expressive, α ≈ 1 strong.
pub const SUBSPACE_GAIN: f64 = 8.0;

/// Curved `along` gain: `eff_along` is a fraction of the way to the node
/// (1 lands on it). Re-calibrated from 4 to 2 when frames began writing
/// through the true centroids (equal-cost `along` ≈ 0.55× the old).
pub const MANIFOLD_ALONG_GAIN: f64 = 2.0;

/// Curved `onto` gain: at 0.5, `onto ≈ 0.5` is the sweet spot and `onto = 1`
/// a strong-but-coherent ceiling (gemma-4-12b `emotions%dominant`).
pub const MANIFOLD_ONTO_GAIN: f64 = 0.5;

/// Max |cosine| between two curved frames sharing a layer before they
/// overlap (each would overwrite the other's in-subspace component).
pub const CURVED_ORTHO_TOL: f64 = 1e-3;

/// Gauss-Newton steps on a cold foot (seeded at the origin): a multi-row
/// forward, or the first fire of a generation.
pub const COLD_GN_STEPS: u8 = 4;

/// Gauss-Newton steps from the carried foot.
pub const WARM_GN_STEPS: u8 = 1;

/// The curved kernel's soft cap, `‖h_new‖ ≤ NORM_CAP·‖h‖`, against
/// off-domain RBF extrapolation.
pub const NORM_CAP: f64 = 3.0;

/// The foot solve's Levenberg-Marquardt damping.
pub const DAMPING: f64 = crate::fit::invert::DEFAULT_INVERSION_DAMPING;

/// Normalize per-layer shares to mean 1 (`Σ_L share_L = n_layers`), the one
/// place the share contract lives: a raw share (a synthesized push's
/// `‖Δ_L‖_M`, a curved fit's baked share) says how much signal a layer
/// carries, and mean 1 makes `share_L · gain` a slide of about `gain` on a
/// typical layer, whatever the layer count or rank. Inputs must be finite
/// and positive.
pub fn normalize_shares_mean1(raw: &BTreeMap<usize, f64>) -> Result<BTreeMap<usize, f64>> {
    if raw.is_empty() || raw.values().any(|s| !s.is_finite() || *s <= 0.0) {
        return Err(CoreError::new(
            ErrorKind::Value,
            "layer shares must be a nonempty finite positive mapping",
        ));
    }
    let n = raw.len() as f64;
    let total: f64 = raw.values().sum();
    Ok(raw.iter().map(|(l, s)| (*l, s / total * n)).collect())
}

/// A curved manifold's mean-1 share over `layers` (every fitted layer when
/// `None`), from its baked Mahalanobis share, which must cover exactly its
/// fitted layers.
pub fn manifold_layer_shares(
    manifold: &Manifold,
    layers: Option<&[usize]>,
) -> Result<BTreeMap<usize, f64>> {
    let missing: Vec<usize> = manifold
        .layers
        .keys()
        .copied()
        .filter(|l| !manifold.shares.contains_key(l))
        .collect();
    let extra: Vec<usize> = manifold
        .shares
        .keys()
        .copied()
        .filter(|l| !manifold.layers.contains_key(l))
        .collect();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(CoreError::new(
            ErrorKind::Value,
            format!(
                "manifold {} has non-canonical Mahalanobis shares (missing={}, extra={})",
                str_repr(&manifold.name),
                list(&missing),
                list(&extra)
            ),
        ));
    }
    let selected: Vec<usize> = match layers {
        Some(layers) => layers.to_vec(),
        None => manifold.layers.keys().copied().collect(),
    };
    normalize_shares_mean1(&selected.iter().map(|l| (*l, manifold.shares[l])).collect())
}

/// One layer's affine term after lowering: the frame, its push target, the
/// slide budget and the gain-compensated κ (`requested / eff_along`, so
/// `eff_along · κ` is exactly the user's ablation coefficient).
#[derive(Clone, Debug)]
pub struct LoweredAffine {
    pub mean: Vec<f64>,
    pub basis: Matrix,
    pub read: Matrix,
    pub target: Vec<f64>,
    pub eff_along: f64,
    pub kappa: Vec<f64>,
}

impl LoweredAffine {
    /// The constant push `(eff_along · target) · B` (`D`).
    pub fn offset(&self) -> Vec<f64> {
        let scaled: Vec<f64> = self.target.iter().map(|t| self.eff_along * t).collect();
        lift(&scaled, &self.basis)
    }
}

/// An affine frame after orthogonalization: write and read rows, the push
/// target and the requested κ, per new axis.
#[derive(Clone, Debug)]
pub struct Orthogonalized {
    pub basis: Matrix,
    pub read: Matrix,
    pub target: Vec<f64>,
    pub kappa: Vec<f64>,
}

/// Project a merged affine frame out of the curved frames' span: the curved
/// manifold wins the shared directions and the affine slide handles the
/// complement. Strips the curved component from the write rows and the push
/// displacement Mahalanobis-orthogonally (the curved read rows give the
/// coefficients), and carries κ through the re-orthonormalization (each new
/// axis inherits its squared projection onto the old axes; a carried κ
/// below synthesis resolution, `SYNTH_EPS`, is rounding off a push axis and
/// snaps to 0 so the axis stays a pure push). `curved` is
/// every curved frame at the layer, stacked. `None` when the affine span lies
/// inside the curved one.
pub fn orthogonalize_affine_against(
    layer: &SynthLayer,
    target: &[f64],
    kappa: &[f64],
    curved: &(Matrix, Matrix),
) -> Result<Option<Orthogonalized>> {
    let (cb, cr, _) = ortho_frame(&curved.0, &curved.1, ORTHO_EPS)?;
    let basis = &layer.basis;
    let read = &layer.read;
    let delta = lift(target, basis);
    let coef = basis.mul_t(&cr); // R × Rc: ⟨bᵢ, cⱼ⟩_M
    let mut rows = basis.clone();
    let mut reads = read.clone();
    for i in 0..basis.rows {
        for j in 0..cb.rows {
            let c = coef.at(i, j);
            for (slot, value) in rows.row_mut(i).iter_mut().zip(cb.row(j)) {
                *slot -= c * value;
            }
            for (slot, value) in reads.row_mut(i).iter_mut().zip(cr.row(j)) {
                *slot -= c * value;
            }
        }
    }
    let (new_basis, new_read, _) = ortho_frame(&rows, &reads, ORTHO_EPS)?;
    if new_basis.rows == 0 {
        return Ok(None);
    }
    let along_curved = project(&delta, &cr);
    let curved_part = lift(&along_curved, &cb);
    let delta_perp: Vec<f64> = delta.iter().zip(&curved_part).map(|(d, c)| d - c).collect();
    let new_target = project(&delta_perp, &new_read);
    let overlap = new_read.mul_t(basis); // R' × R: ⟨newᵢ, oldⱼ⟩_M
    let new_kappa = (0..overlap.rows)
        .map(|i| {
            (0..overlap.cols)
                .map(|j| {
                    let m = overlap.at(i, j);
                    m * m * kappa[j]
                })
                .sum::<f64>()
        })
        .map(|k| if k.abs() < SYNTH_EPS { 0.0 } else { k })
        .collect();
    Ok(Some(Orthogonalized {
        basis: new_basis,
        read: new_read,
        target: new_target,
        kappa: new_kappa,
    }))
}

/// The affine lowering: mean-1 shares, orthogonalization against the
/// curved frames sharing a layer, `eff_along = share · SUBSPACE_GAIN` and the
/// κ compensation. Orthogonalization runs on the requested κ; the single
/// division after preserves the resulting operator exactly.
pub fn lower_affine(
    synth: &BTreeMap<usize, SynthLayer>,
    curved: &BTreeMap<usize, (Matrix, Matrix)>,
) -> Result<BTreeMap<usize, LoweredAffine>> {
    if synth.is_empty() {
        return Ok(BTreeMap::new());
    }
    let shares = normalize_shares_mean1(&synth.iter().map(|(l, s)| (*l, s.share)).collect())?;
    let mut out = BTreeMap::new();
    for (layer, synth_layer) in synth {
        let mut basis = synth_layer.basis.clone();
        let mut read = synth_layer.read.clone();
        let mut target = synth_layer.target.clone();
        let mut kappa = synth_layer.kappa.clone();
        if let Some(frame) = curved.get(layer) {
            match orthogonalize_affine_against(synth_layer, &target, &kappa, frame)? {
                None => continue,
                Some(ortho) => {
                    basis = ortho.basis;
                    read = ortho.read;
                    target = ortho.target;
                    kappa = ortho.kappa;
                }
            }
        }
        let eff_along = shares[layer] * SUBSPACE_GAIN;
        out.insert(
            *layer,
            LoweredAffine {
                mean: synth_layer.mean.clone(),
                basis,
                read,
                target,
                eff_along,
                kappa: kappa.iter().map(|k| k / eff_along).collect(),
            },
        );
    }
    Ok(out)
}

/// The largest |cosine| between a curved frame's write rows and another's
/// read rows (Mahalanobis cosines between orthonormal frames).
pub fn frame_overlap(basis: &Matrix, other_read: &Matrix) -> f64 {
    let mut worst = 0.0_f64;
    for i in 0..basis.rows {
        for j in 0..other_read.rows {
            worst = worst.max(dot(basis.row(i), other_read.row(j)).abs());
        }
    }
    worst
}

/// Stack two frames' rows (`(B₁; B₂)`, `(P₁; P₂)`).
pub fn stack_frames(a: &(Matrix, Matrix), b: (&Matrix, &Matrix)) -> (Matrix, Matrix) {
    let stack = |x: &Matrix, y: &Matrix| {
        let mut data = x.data.clone();
        data.extend_from_slice(&y.data);
        Matrix {
            rows: x.rows + y.rows,
            cols: x.cols,
            data,
        }
    };
    (stack(&a.0, b.0), stack(&a.1, b.1))
}
