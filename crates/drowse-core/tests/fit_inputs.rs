//! The two inputs a browser fit gives the core: a whitener from a hosted
//! pack's low-rank factors, and a σ-field from covariances it streams itself.
//! Fixtures use std math; only the native build runs them.
#![allow(clippy::disallowed_methods)]

use std::collections::BTreeMap;

use drowse_core::fit::domain::Domain;
use drowse_core::fit::kernel::fit_mahalanobis_whitener;
use drowse_core::fit::pipeline::{
    FitMode, FitRequest, FitResult, MemoryRows, SigmaRows, covariance_accumulator, fit_geometry,
    fit_geometry_staged, fit_sigma,
};
use drowse_core::fit::subspace::{Matrix, Smoothing};
use drowse_core::fit::topology::TopologyRequest;
use drowse_core::fit::tube::covariances_of;
use drowse_core::fit::whitener::{LowRankLayer, Whitener};

const D: usize = 16;
const K: usize = 12;
const PER_NODE: usize = 4;
const NEUTRAL: usize = 40;
const LAYERS: [usize; 2] = [3, 7];

/// A seeded uniform source in [-0.5, 0.5).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }

    fn vector(&mut self, scale: f64) -> Vec<f64> {
        (0..D).map(|_| scale * self.next()).collect()
    }
}

struct Fixture {
    neutral: BTreeMap<usize, Vec<f32>>,
    /// The generating mean (the circle's center).
    mean: Vec<f32>,
    /// Each layer's neutral sample mean, as a session takes it (`X.mean(0)`).
    sample_means: BTreeMap<usize, Vec<f32>>,
    stacks: BTreeMap<usize, Matrix>,
    rows: BTreeMap<usize, Vec<f32>>,
}

/// Anisotropic neutral rows, and a noisy circle of node centroids with
/// `PER_NODE` rows each, on every layer.
fn fixture() -> Fixture {
    let mut rng = Rng(0x0dd5_eed5);
    let mean: Vec<f64> = rng.vector(2.0);
    let mut neutral = BTreeMap::new();
    let mut stacks = BTreeMap::new();
    let mut rows = BTreeMap::new();
    for layer in LAYERS {
        let mut data = Vec::with_capacity(NEUTRAL * D);
        for _ in 0..NEUTRAL {
            for (index, m) in mean.iter().enumerate() {
                data.push((m + rng.next() * (1.0 + 4.0 * (-(index as f64) / 4.0).exp())) as f32);
            }
        }
        neutral.insert(layer, data);
        let mut centroids = Vec::with_capacity(K * D);
        let mut node_rows = Vec::with_capacity(K * PER_NODE * D);
        for k in 0..K {
            let theta = 2.0 * std::f64::consts::PI * k as f64 / K as f64;
            let mut c = mean.clone();
            c[0] += 3.0 * theta.cos();
            c[1] += 3.0 * theta.sin();
            for (slot, noise) in c.iter_mut().zip(rng.vector(0.05)) {
                *slot += noise;
            }
            for _ in 0..PER_NODE {
                for (value, noise) in c.iter().zip(rng.vector(0.3)) {
                    node_rows.push((value + noise) as f32);
                }
            }
            centroids.extend(c);
        }
        stacks.insert(layer, Matrix::new(K, D, centroids).unwrap());
        rows.insert(layer, node_rows);
    }
    let mean32 = mean.iter().map(|v| *v as f32).collect();
    let sample_means = neutral
        .iter()
        .map(|(layer, data): (&usize, &Vec<f32>)| {
            let mut sums = [0.0f64; D];
            for row in data.as_chunks::<D>().0 {
                for (sum, value) in sums.iter_mut().zip(row) {
                    *sum += f64::from(*value);
                }
            }
            (
                *layer,
                sums.iter().map(|s| (s / NEUTRAL as f64) as f32).collect(),
            )
        })
        .collect();
    Fixture {
        neutral,
        mean: mean32,
        sample_means,
        stacks,
        rows,
    }
}

fn fitted_whitener(fixture: &Fixture) -> Whitener {
    let activations = LAYERS
        .iter()
        .map(|layer| (*layer, (fixture.neutral[layer].as_slice(), NEUTRAL)))
        .collect();
    let means = LAYERS
        .iter()
        .map(|layer| (*layer, fixture.sample_means[layer].as_slice()))
        .collect();
    Whitener::fit(&activations, &means, 1.0).unwrap()
}

#[test]
fn low_rank_factors_give_the_whitener_their_rows_give() {
    let fixture = fixture();
    let fitted = fitted_whitener(&fixture);
    // The hosted pack's form: the kernel's truncated eigenbasis of the same
    // rows, with drowse's ridge, centered on the rows' own mean.
    let factors: BTreeMap<usize, _> = LAYERS
        .iter()
        .map(|layer| {
            let values: Vec<f64> = fixture.neutral[layer]
                .iter()
                .map(|v| f64::from(*v))
                .collect();
            (
                *layer,
                fit_mahalanobis_whitener(&values, NEUTRAL, D, 1.0).unwrap(),
            )
        })
        .collect();
    let layers = factors
        .iter()
        .map(|(layer, w)| {
            (
                *layer,
                LowRankLayer {
                    mean: &fixture.sample_means[layer],
                    basis: &w.basis,
                    eigenvalues: &w.eigenvalues,
                    ridge: w.ridge,
                },
            )
        })
        .collect();
    let low_rank = Whitener::from_low_rank(&layers).unwrap();
    let mut rng = Rng(7);
    let probes: Vec<f64> = (0..5).flat_map(|_| rng.vector(1.0)).collect();
    for layer in LAYERS {
        // The kernel centers in f64, the core's fit in f32.
        let (ra, rb) = (
            fitted.layer(layer).unwrap().ridge(),
            low_rank.layer(layer).unwrap().ridge(),
        );
        assert!(
            (ra - rb).abs() <= 1e-6 * ra,
            "layer {layer}: ridge {ra} vs {rb}"
        );
        let a = fitted.apply_inv(layer, &probes, D).unwrap();
        let b = low_rank.apply_inv(layer, &probes, D).unwrap();
        let scale = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let worst = a
            .iter()
            .zip(&b)
            .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
        // Only the eigenbasis's f32 pseudo-rows and its rank floor differ.
        assert!(
            worst <= 1e-5 * scale,
            "layer {layer}: Σ⁻¹ differs by {worst} at scale {scale}"
        );
    }
}

#[test]
fn a_rank_zero_layer_is_the_ridge() {
    let mean = vec![0.5f32; 4];
    let layers = BTreeMap::from([(
        0,
        LowRankLayer {
            mean: &mean,
            basis: &[],
            eigenvalues: &[],
            ridge: 2.0,
        },
    )]);
    let whitener = Whitener::from_low_rank(&layers).unwrap();
    let out = whitener.apply_inv(0, &[2.0, -4.0, 0.0, 1.0], 4).unwrap();
    assert_eq!(out, vec![1.0, -2.0, 0.0, 0.5]);
}

#[test]
fn low_rank_factors_are_checked() {
    let mean = vec![0.0f32; 4];
    let bad_shape = BTreeMap::from([(
        0,
        LowRankLayer {
            mean: &mean,
            basis: &[1.0, 0.0, 0.0],
            eigenvalues: &[1.0],
            ridge: 1.0,
        },
    )]);
    assert!(Whitener::from_low_rank(&bad_shape).is_err());
    let bad_ridge = BTreeMap::from([(
        0,
        LowRankLayer {
            mean: &mean,
            basis: &[],
            eigenvalues: &[],
            ridge: 0.0,
        },
    )]);
    assert!(Whitener::from_low_rank(&bad_ridge).is_err());
    assert!(Whitener::from_low_rank(&BTreeMap::new()).is_err());
}

fn request<'a>(
    fixture: &Fixture,
    whitener: &'a Whitener,
    means: &'a BTreeMap<usize, Vec<f64>>,
    rows: Option<&'a mut MemoryRows>,
    progress: &'a mut dyn FnMut(&str),
) -> FitRequest<'a> {
    FitRequest {
        name: "circle".into(),
        mode: FitMode::Auto(TopologyRequest {
            max_dim: 3,
            smoothing: Smoothing::Auto,
            score_dim: None,
            k_nn: None,
            bandwidth: None,
            persistence_frac: 0.5,
        }),
        stacks: fixture.stacks.clone(),
        whitener,
        layer_means: means,
        dls: true,
        node_labels: (0..K).map(|k| format!("n{k}")).collect(),
        node_roles: vec![None; K],
        node_kinds: vec![None; K],
        feature_space: "raw".into(),
        rows: rows.map(|r| r as &mut dyn SigmaRows),
        progress,
    }
}

#[test]
fn streamed_covariances_give_the_sigma_field_the_rows_path_gives() {
    let fixture = fixture();
    let whitener = fitted_whitener(&fixture);
    let means: BTreeMap<usize, Vec<f64>> = LAYERS
        .iter()
        .map(|layer| (*layer, fixture.mean.iter().map(|v| f64::from(*v)).collect()))
        .collect();
    let mut memory = MemoryRows {
        node_sizes: vec![PER_NODE; K],
        rows: fixture.rows.clone(),
    };
    let with_rows = fit_geometry(request(
        &fixture,
        &whitener,
        &means,
        Some(&mut memory),
        &mut |_| {},
    ))
    .unwrap();
    assert_eq!(with_rows.effective_fit_mode, "spectral");
    assert!(!with_rows.sigma_field.is_empty());

    let (mut staged, stage) =
        fit_geometry_staged(request(&fixture, &whitener, &means, None, &mut |_| {})).unwrap();
    let stage = stage.expect("a curved fit without rows leaves its σ-field pending");
    assert!(staged.sigma_field.is_empty());
    assert_eq!(
        stage.layers(),
        with_rows
            .manifold
            .layers
            .keys()
            .copied()
            .collect::<Vec<_>>()
    );
    // The host streams each layer's rows in uneven chunks, as a spool reads them.
    let mut covariances = BTreeMap::new();
    for layer in stage.layers() {
        let mut accumulator =
            covariance_accumulator(&staged.manifold, *layer, &[PER_NODE; K]).unwrap();
        let rows = &fixture.rows[layer];
        let mut start = 0;
        for chunk in [5, 1, 17, K * PER_NODE] {
            let end = (start + chunk).min(K * PER_NODE);
            if end > start {
                accumulator
                    .append(&rows[start * D..end * D], start, end - start)
                    .unwrap();
            }
            start = end;
        }
        let rank = staged.manifold.layers[layer].rank();
        covariances.insert(
            *layer,
            covariances_of(&accumulator.finalize().unwrap(), rank),
        );
    }
    staged.sigma_field = fit_sigma(&mut staged.manifold, stage, &covariances).unwrap();
    assert_same(&with_rows, &staged);
}

fn assert_same(left: &FitResult, right: &FitResult) {
    assert_eq!(format!("{left:?}"), format!("{right:?}"));
}

/// A host whose runtime steers at a bounded rank caps an authored fit's
/// subspace, as it caps a curved discover fit's; without a cap the frame
/// keeps every between-node direction.
#[test]
fn an_authored_fit_takes_the_subspace_rank_cap() {
    let fixture = fixture();
    let whitener = fitted_whitener(&fixture);
    let means: BTreeMap<usize, Vec<f64>> = LAYERS
        .iter()
        .map(|layer| (*layer, fixture.mean.iter().map(|v| f64::from(*v)).collect()))
        .collect();
    let angles: Vec<f64> = (0..K)
        .map(|k| 2.0 * std::f64::consts::PI * k as f64 / K as f64)
        .collect();
    let ranks = |max_subspace_dim: Option<usize>| -> Vec<usize> {
        let mut progress = |_: &str| {};
        let mut fit = request(&fixture, &whitener, &means, None, &mut progress);
        fit.mode = FitMode::Authored {
            domain: Domain::torus(1),
            node_coords: Matrix::new(K, 1, angles.clone()).unwrap(),
            max_subspace_dim,
        };
        let result = fit_geometry(fit).unwrap();
        assert_eq!(result.effective_fit_mode, "authored");
        result
            .manifold
            .layers
            .values()
            .map(|sub| sub.rank())
            .collect()
    };
    assert_eq!(ranks(Some(3)), vec![3; LAYERS.len()]);
    assert!(ranks(None).iter().all(|rank| *rank > 3));
}
