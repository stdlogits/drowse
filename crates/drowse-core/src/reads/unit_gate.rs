//! A unit tap's gate value from a host readback.
//!
//! On melatonin a program reads each gated unit back at the last position
//! (`read_units`, see [`crate::melatonin`]) and the host turns the row into
//! the scalar the gate compares, as drowse's torch tap
//! (`drowse/units/capture.py`, `UnitTap`) reads it on the device:
//!
//! | Unit | Value |
//! |---|---|
//! | neuron, attention neuron | its activation over its pole's scale (`+` for `x ≥ 0`, else `−`) |
//! | expert | its output norm over its scale |
//! | head | its write norm `sqrt(zᵀGz)` over its scale, where `G = MᵀM` is the gram of the head's slice `M` of the mixer's output projection; when a norm follows that projection, the norm also divides by `sqrt(‖o‖²/dim + eps)` of the projection's output row `o` |
//!
//! Every scale is floored at [`UNIT_SCALE_FLOOR`]. A query neuron has no
//! gate reading here (the emitter refuses its tap). Both bindings score
//! through [`UnitGate::score`], so Python's reference host loop
//! (`drowse/generation/melatonin.py`) and the browser's agree to the bit.

use crate::error::{CoreError, ErrorKind, Result};
use crate::naming::UnitKind;

/// The floor a unit reading's scale is clamped to (`drowse.units.capture.SCALE_FLOOR`).
pub const UNIT_SCALE_FLOOR: f64 = 1e-6;

fn value(message: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::Value, message)
}

/// `max(scale, UNIT_SCALE_FLOOR)` as Python's `max` takes it (a NaN scale stays NaN).
fn floored(scale: f64) -> f64 {
    if UNIT_SCALE_FLOOR > scale {
        UNIT_SCALE_FLOOR
    } else {
        scale
    }
}

/// The norm a mixer's output passes through before the residual: `dim` and
/// `eps` of `x / sqrt(‖x‖²/dim + eps)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixerNorm {
    pub dim: f64,
    pub eps: f64,
}

/// How one unit tap's readback becomes its gate value.
#[derive(Clone, Debug, PartialEq)]
pub enum UnitGate {
    /// A neuron or attention neuron: `x / max(pole, floor)`, the `plus`
    /// pole for `x ≥ 0`.
    Pole {
        kind: UnitKind,
        plus: f64,
        minus: f64,
    },
    /// An expert: its output norm over its scale.
    Expert { scale: f64 },
    /// A head: `sqrt(zᵀGz)` (over the mixer-output norm's
    /// `sqrt(‖o‖²/dim + eps)` when there is one) over its scale. `gram` is
    /// `G`, `head_dim × head_dim` row-major.
    Head {
        scale: f64,
        head_dim: usize,
        gram: Vec<f64>,
        norm: Option<MixerNorm>,
    },
}

impl UnitGate {
    /// A unit kind's gate. `scale` is `(plus, minus)` for a neuron or an
    /// attention neuron and `(scale,)` for an expert or a head; a head also
    /// needs its square `gram` (row-major) and, behind a normed mixer
    /// output, the norm's `(dim, eps)`.
    pub fn new(
        kind: UnitKind,
        scale: &[f64],
        gram: Option<Vec<f64>>,
        norm: Option<MixerNorm>,
    ) -> Result<UnitGate> {
        let arity = |n: usize| {
            if scale.len() == n {
                Ok(())
            } else {
                Err(value(format!(
                    "a {} gate takes {n} scale value(s), got {}",
                    kind.namespace(),
                    scale.len()
                )))
            }
        };
        if kind != UnitKind::Head && (gram.is_some() || norm.is_some()) {
            return Err(value(format!(
                "only a head gate takes a gram and a norm, not a {}",
                kind.namespace()
            )));
        }
        match kind {
            UnitKind::Neuron | UnitKind::Attn => {
                arity(2)?;
                Ok(UnitGate::Pole {
                    kind,
                    plus: scale[0],
                    minus: scale[1],
                })
            }
            UnitKind::Expert => {
                arity(1)?;
                Ok(UnitGate::Expert { scale: scale[0] })
            }
            UnitKind::Head => {
                arity(1)?;
                let gram = gram.ok_or_else(|| value("a head gate needs its write gram"))?;
                let head_dim = (gram.len() as f64).sqrt() as usize;
                if head_dim == 0 || head_dim * head_dim != gram.len() {
                    return Err(value(format!(
                        "a head gate's gram must be square, got {} values",
                        gram.len()
                    )));
                }
                Ok(UnitGate::Head {
                    scale: scale[0],
                    head_dim,
                    gram,
                    norm,
                })
            }
            UnitKind::Query => Err(value("no gate reading for a query unit")),
        }
    }

    pub fn kind(&self) -> UnitKind {
        match self {
            UnitGate::Pole { kind, .. } => *kind,
            UnitGate::Expert { .. } => UnitKind::Expert,
            UnitGate::Head { .. } => UnitKind::Head,
        }
    }

    /// The scale values as [`UnitGate::new`] took them.
    pub fn scale(&self) -> Vec<f64> {
        match self {
            UnitGate::Pole { plus, minus, .. } => vec![*plus, *minus],
            UnitGate::Expert { scale } | UnitGate::Head { scale, .. } => vec![*scale],
        }
    }

    /// The gate value of one last-row readback: `act` is the unit's row
    /// (one value, or a head's `head_dim`), `proj` the last row of
    /// `attn.proj` for a head behind a normed mixer output (without it, the
    /// norm is not divided out).
    pub fn score(&self, act: &[f64], proj: Option<&[f64]>) -> Result<f64> {
        match self {
            UnitGate::Pole { plus, minus, .. } => {
                let x = first(act)?;
                let pole = if x >= 0.0 { *plus } else { *minus };
                Ok(x / floored(pole))
            }
            UnitGate::Expert { scale } => Ok(first(act)? / floored(*scale)),
            UnitGate::Head {
                scale,
                head_dim,
                gram,
                norm,
            } => {
                if act.len() != *head_dim {
                    return Err(value(format!(
                        "a head readback has {} values for a {head_dim}-wide head",
                        act.len()
                    )));
                }
                // (aᵀG)·a, numpy's `a @ gram @ a` order.
                let mut quad = 0.0;
                for (j, aj) in act.iter().enumerate() {
                    let mut column = 0.0;
                    for (i, ai) in act.iter().enumerate() {
                        column += ai * gram[i * head_dim + j];
                    }
                    quad += column * aj;
                }
                // `sqrt(max(q, 0))` as Python's `max` takes it: a NaN stays NaN.
                let mut n = if 0.0 > quad { 0.0 } else { quad.sqrt() };
                if let (Some(norm), Some(o)) = (norm, proj) {
                    let energy: f64 = o.iter().map(|v| v * v).sum();
                    n /= (energy / norm.dim + norm.eps).sqrt();
                }
                Ok(n / floored(*scale))
            }
        }
    }
}

fn first(act: &[f64]) -> Result<f64> {
    act.first()
        .copied()
        .ok_or_else(|| value("a unit readback is empty"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate(kind: UnitKind, scale: &[f64]) -> UnitGate {
        UnitGate::new(kind, scale, None, None).unwrap()
    }

    #[test]
    fn poles_pick_by_sign_and_floor() {
        let neuron = gate(UnitKind::Neuron, &[2.0, 4.0]);
        assert_eq!(neuron.score(&[1.0], None).unwrap(), 0.5);
        assert_eq!(neuron.score(&[-2.0], None).unwrap(), -0.5);
        assert_eq!(neuron.score(&[0.0], None).unwrap(), 0.0);
        let attn = gate(UnitKind::Attn, &[0.0, 1.0]);
        assert_eq!(attn.score(&[3e-6], None).unwrap(), 3e-6 / UNIT_SCALE_FLOOR);
        // A NaN activation takes the minus pole, as `x >= 0` is false.
        assert!(neuron.score(&[f64::NAN], None).unwrap().is_nan());
        let expert = gate(UnitKind::Expert, &[0.0]);
        assert!((expert.score(&[3e-6], None).unwrap() - 3.0).abs() < 1e-12);
    }

    #[test]
    fn heads_read_their_write_norm() {
        let gram = vec![4.0, 0.0, 0.0, 1.0];
        let head = UnitGate::new(UnitKind::Head, &[2.0], Some(gram.clone()), None).unwrap();
        assert_eq!(head.score(&[1.0, 0.0], None).unwrap(), 1.0);
        assert_eq!(head.score(&[0.0, 3.0], None).unwrap(), 1.5);
        let normed = UnitGate::new(
            UnitKind::Head,
            &[1.0],
            Some(gram),
            Some(MixerNorm { dim: 4.0, eps: 0.0 }),
        )
        .unwrap();
        // ‖o‖²/dim = 4, so the norm halves the write norm 2.
        assert_eq!(normed.score(&[1.0, 0.0], Some(&[2.0; 4])).unwrap(), 1.0);
        assert_eq!(normed.score(&[1.0, 0.0], None).unwrap(), 2.0);
        assert!(head_err(&normed, &[1.0]).contains("2-wide head"));
    }

    fn head_err(gate: &UnitGate, act: &[f64]) -> String {
        gate.score(act, None).unwrap_err().message
    }

    #[test]
    fn construction_checks_the_shape() {
        let err = |kind, scale: &[f64], gram: Option<Vec<f64>>| {
            UnitGate::new(kind, scale, gram, None).unwrap_err().message
        };
        assert!(err(UnitKind::Neuron, &[1.0], None).contains("takes 2 scale"));
        assert!(err(UnitKind::Head, &[1.0], None).contains("write gram"));
        assert!(err(UnitKind::Head, &[1.0], Some(vec![1.0; 3])).contains("square"));
        assert!(err(UnitKind::Expert, &[1.0], Some(vec![1.0])).contains("only a head"));
        assert!(err(UnitKind::Query, &[1.0, 1.0], None).contains("query"));
        let g = gate(UnitKind::Neuron, &[2.0, 4.0]);
        assert_eq!((g.kind(), g.scale()), (UnitKind::Neuron, vec![2.0, 4.0]));
        assert!(g.score(&[], None).is_err());
    }
}
