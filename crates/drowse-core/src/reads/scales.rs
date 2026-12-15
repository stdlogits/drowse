//! Unit taps' reading scales: what a neuron, head, attention neuron or
//! expert reading divides by.
//!
//! A unit's `act_top` (its typical high firing, per pole) comes from the
//! bound neuron-lens catalog or from drowse's neutral pass. A reading
//! divides by a soft blend of it with a floor, `sqrt(s² + (c·m)²)`
//! ([`soft_scale`]), so no unit is cut and a pole with no scale reads over
//! `c·m`. The floor's base `m` is the layer's typical scale for the unit's
//! kind ([`typical_scale`]); over the neutral statistics, which are too few
//! to be robust, it is the larger of the layer's and the model's, so a layer
//! whose neutral statistics collapsed still reads against a floor.
//! `drowse/units/stats.py` explains the measurements behind the constants.

/// The soft floor's share of its base.
pub const SCALE_FLOOR_SHARE: f64 = 0.25;

/// The median (lower, `torch.median`'s) of the positive entries; 0 when
/// none is positive.
pub fn typical_scale(values: &[f32]) -> f32 {
    let mut positive: Vec<f32> = values.iter().copied().filter(|v| *v > 0.0).collect();
    if positive.is_empty() {
        return 0.0;
    }
    positive.sort_by(f32::total_cmp);
    positive[(positive.len() - 1) / 2]
}

/// `sqrt(s² + (c·base)²)` per entry, `c` = [`SCALE_FLOOR_SHARE`].
pub fn soft_scale(scale: &[f32], base: f32) -> Vec<f32> {
    let floor = SCALE_FLOOR_SHARE * f64::from(base);
    scale
        .iter()
        .map(|s| {
            let s = f64::from(*s);
            (s * s + floor * floor).sqrt() as f32
        })
        .collect()
}

/// One unit kind's reading scales across a model's layers: each layer's
/// `act_top` table (any shape, flattened) to its soft scales, same order.
/// `neutral` floors each layer's base at the model's typical scale.
pub fn reading_scales(layers: &[&[f32]], neutral: bool) -> Vec<Vec<f32>> {
    let model_base = if neutral {
        let all: Vec<f32> = layers.iter().flat_map(|t| t.iter().copied()).collect();
        typical_scale(&all)
    } else {
        0.0
    };
    layers
        .iter()
        .map(|table| soft_scale(table, typical_scale(table).max(model_base)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typical_scale_is_the_lower_positive_median() {
        assert_eq!(typical_scale(&[0.0, 4.0, -1.0, 2.0, 3.0, 1.0]), 2.0);
        assert_eq!(typical_scale(&[0.0, -2.0]), 0.0);
        assert_eq!(typical_scale(&[]), 0.0);
    }

    #[test]
    fn neutral_floors_a_collapsed_layer_at_the_model_scale() {
        let quiet = [0.0_f32, 0.01, 0.02];
        let loud = [8.0_f32, 10.0, 12.0];
        let catalog = reading_scales(&[&quiet, &loud], false);
        let neutral = reading_scales(&[&quiet, &loud], true);
        // Over the catalog the quiet layer's floor is its own median (0.01).
        assert!((catalog[0][0] - 0.0025).abs() < 1e-7);
        // Over the neutral statistics it is the model's (8.0): 0.25 · 8 = 2.
        assert!((neutral[0][0] - 2.0).abs() < 1e-6);
        assert!((neutral[1][1] - (100.0_f32 + 6.25).sqrt()).abs() < 1e-5);
        assert_eq!(catalog[1], neutral[1]);
    }
}
