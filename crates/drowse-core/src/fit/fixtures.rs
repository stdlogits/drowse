//! A fixed fit workload whose result hashes the same in every build.
//!
//! [`fixture_hash`] runs the whitener on both of its factor paths, an `auto`
//! fit of a noisy circle (the topology contest, the RBF GCV, the σ-field and
//! the neutral origin), a flat two-pole fit with DLS, and a batch of
//! inversions, and hashes everything they return. The native test
//! `tests/fit_hash.rs` and the wasm node test
//! `crates/drowse-core-wasm/tests/fit_hash.mjs` both compare it with
//! `tests/fit_hash.txt`, so equal hashes mean the wheel and the browser build
//! agree to the bit.
//!
//! Values are hashed through their `Debug` text: Rust prints an `f64` as the
//! shortest decimal that round-trips, so the text pins every bit (NaN payloads
//! aside) without depending on the platform's formatting.

use std::collections::BTreeMap;
use std::fmt::Debug;

use super::invert::{InvertOptions, SurfaceView, invert};
use super::math;
use super::pipeline::{FitMode, FitRequest, FitResult, MemoryRows, fit_geometry};
use super::subspace::{Matrix, Smoothing};
use super::topology::{DiscoverMethod, TopologyRequest};
use super::whitener::Whitener;

/// Hidden width; layer 0 has more neutral rows than this (the direct
/// factor), layer 1 fewer (Woodbury).
const D: usize = 12;
/// Circle nodes.
const K: usize = 12;
/// σ rows per node.
const ROWS_PER_NODE: usize = 4;
const NEUTRAL_ROWS: [(usize, usize); 2] = [(0, 40), (1, 8)];

/// splitmix64; normals by Irwin–Hall so no transcendental decides the data.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }

    fn vector(&mut self, scale: f64) -> Vec<f64> {
        (0..D).map(|_| scale * self.normal()).collect()
    }
}

/// FNV-1a, 64-bit.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn text(&mut self, text: &str) {
        for byte in text.bytes().chain(std::iter::once(0)) {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn value<T: Debug + ?Sized>(&mut self, value: &T) {
        self.text(&format!("{value:?}"));
    }
}

fn normalized(v: Vec<f64>) -> Vec<f64> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.into_iter().map(|x| x / norm).collect()
}

fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

fn to_f32(values: &[f64]) -> Vec<f32> {
    values.iter().map(|v| *v as f32).collect()
}

/// The hash of the fixture set, as 16 hex digits.
pub fn fixture_hash() -> crate::Result<String> {
    let mut rng = Rng(0x5eed_d20e_5e00_0002);
    let mut hash = Fnv::new();

    // A plane through a neutral mean, Gram–Schmidt'd.
    let mean = rng.vector(1.0);
    let u = normalized(rng.vector(1.0));
    let mut v = rng.vector(1.0);
    let uv: f64 = u.iter().zip(&v).map(|(a, b)| a * b).sum();
    axpy(&mut v, -uv, &u);
    let v = normalized(v);

    // Whitener: both factor paths.
    let mut neutral: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    for (layer, rows) in NEUTRAL_ROWS {
        let mut data = Vec::with_capacity(rows * D);
        for _ in 0..rows {
            let mut row = mean.clone();
            axpy(&mut row, 1.0, &rng.vector(0.5));
            data.extend(to_f32(&row));
        }
        neutral.insert(layer, data);
    }
    let mean32 = to_f32(&mean);
    let activations: BTreeMap<usize, (&[f32], usize)> = NEUTRAL_ROWS
        .iter()
        .map(|(layer, rows)| (*layer, (neutral[layer].as_slice(), *rows)))
        .collect();
    let means: BTreeMap<usize, &[f32]> = NEUTRAL_ROWS
        .iter()
        .map(|(layer, _)| (*layer, mean32.as_slice()))
        .collect();
    let whitener = Whitener::fit(&activations, &means, 1.0)?;
    let probes: Vec<f64> = (0..3).flat_map(|_| rng.vector(1.0)).collect();
    for (layer, _) in NEUTRAL_ROWS {
        hash.value(&whitener.apply_inv(layer, &probes, D)?);
        hash.value(&whitener.whiten(layer, &probes, D)?);
    }
    let layer_means: BTreeMap<usize, Vec<f64>> = NEUTRAL_ROWS
        .iter()
        .map(|(layer, _)| (*layer, mean32.iter().map(|x| f64::from(*x)).collect()))
        .collect();

    // A noisy circle with σ rows: the `auto` contest and the curved fit.
    let mut stacks = BTreeMap::new();
    let mut sigma = MemoryRows {
        node_sizes: vec![ROWS_PER_NODE; K],
        rows: BTreeMap::new(),
    };
    for (layer, _) in NEUTRAL_ROWS {
        let mut centroids = Vec::with_capacity(K * D);
        let mut rows = Vec::with_capacity(K * ROWS_PER_NODE * D);
        for k in 0..K {
            let theta = 2.0 * std::f64::consts::PI * k as f64 / K as f64;
            let mut c = mean.clone();
            axpy(&mut c, 3.0 * math::cos(theta), &u);
            axpy(&mut c, 3.0 * math::sin(theta), &v);
            axpy(&mut c, 1.0, &rng.vector(0.05));
            for _ in 0..ROWS_PER_NODE {
                let mut row = c.clone();
                axpy(&mut row, 1.0, &rng.vector(0.3));
                rows.extend(to_f32(&row));
            }
            centroids.extend(c);
        }
        stacks.insert(layer, Matrix::new(K, D, centroids)?);
        sigma.rows.insert(layer, rows);
    }
    let labels: Vec<String> = (0..K).map(|k| format!("n{k}")).collect();
    let circle = run(
        FitMode::Auto(TopologyRequest {
            max_dim: 3,
            smoothing: Smoothing::Auto,
            score_dim: None,
            k_nn: None,
            bandwidth: None,
            persistence_frac: 0.5,
        }),
        stacks,
        &whitener,
        &layer_means,
        &labels,
        Some(&mut sigma),
    )?;
    hash.value(&circle);

    // Inversions on every curved layer, from the σ rows' reduced coords.
    for (layer, sub) in &circle.manifold.layers {
        if sub.surface.is_none() {
            continue;
        }
        let rows = &sigma.rows[layer];
        let mut queries = Vec::new();
        for row in rows.as_chunks::<D>().0.iter().step_by(5) {
            for r in 0..sub.read.rows {
                let read = &sub.read.data[r * D..(r + 1) * D];
                queries.push(
                    row.iter()
                        .zip(&sub.mean)
                        .zip(read)
                        .map(|((x, m), w)| (f64::from(*x) - m) * w)
                        .sum::<f64>(),
                );
            }
        }
        let queries = Matrix::new(queries.len() / sub.read.rows, sub.read.rows, queries)?;
        let feet = invert(
            &SurfaceView::of(sub)?,
            &circle.manifold.domain,
            &queries,
            &circle.manifold.node_coords,
            None,
            InvertOptions::default(),
        )?;
        hash.value(&feet);
    }

    // Two poles: the flat fit with DLS.
    let mut poles = BTreeMap::new();
    for (layer, _) in NEUTRAL_ROWS {
        let mut data = Vec::with_capacity(2 * D);
        for sign in [1.0, -1.0] {
            let mut c = mean.clone();
            axpy(&mut c, 2.0 * sign, &u);
            axpy(&mut c, 1.0, &rng.vector(0.1));
            data.extend(c);
        }
        poles.insert(layer, Matrix::new(2, D, data)?);
    }
    let flat = run(
        FitMode::Discover {
            method: DiscoverMethod::Pca {
                max_dim: 1,
                var_threshold: 0.7,
            },
            max_subspace_dim: None,
            smoothing: None,
        },
        poles,
        &whitener,
        &layer_means,
        &["plus".to_string(), "minus".to_string()],
        None,
    )?;
    hash.value(&flat);

    Ok(format!("{:016x}", hash.0))
}

fn run(
    mode: FitMode,
    stacks: BTreeMap<usize, Matrix>,
    whitener: &Whitener,
    layer_means: &BTreeMap<usize, Vec<f64>>,
    labels: &[String],
    rows: Option<&mut MemoryRows>,
) -> crate::Result<FitResult> {
    fit_geometry(FitRequest {
        name: "fixture".to_string(),
        mode,
        stacks,
        whitener,
        layer_means,
        dls: true,
        node_labels: labels.to_vec(),
        node_roles: vec![None; labels.len()],
        node_kinds: vec![None; labels.len()],
        feature_space: "raw".to_string(),
        rows: rows.map(|r| r as &mut dyn super::pipeline::SigmaRows),
        progress: &mut |_| {},
    })
}
