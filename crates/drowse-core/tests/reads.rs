//! A geometry probe attached and read in the core: on a fitted curved loop
//! and a hand-built flat frame, a state on node `k` reads node `k` back
//! (nearest at zero distance, its coordinates, full membership), the gate
//! channels are the reading's own fields, and a read sees only the probe
//! layers it is handed. The Python suite checks the torch engines against
//! this read (`tests/readout/test_core_conformance.py`).
//! Fixtures use std math; only the native build runs them.
#![allow(clippy::disallowed_methods)]

use std::collections::BTreeMap;
use std::f64::consts::PI;

use drowse_core::ErrorKind;
use drowse_core::fit::domain::Domain;
use drowse_core::fit::manifold::Manifold;
use drowse_core::fit::pipeline::{FitMode, FitRequest, MemoryRows, SigmaRows, fit_geometry};
use drowse_core::fit::subspace::{Matrix, Subspace};
use drowse_core::fit::whitener::Whitener;
use drowse_core::reads::Channel;
use drowse_core::reads::geometry::{GeometryProbe, ReadRequest};

const D: usize = 16;
const K: usize = 10;
const PER_NODE: usize = 4;
const NEUTRAL: usize = 48;
const LAYERS: [usize; 2] = [2, 5];
const N_LAYERS: usize = 8;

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
    whitener: Whitener,
    means: BTreeMap<usize, Vec<f64>>,
    stacks: BTreeMap<usize, Matrix>,
    rows: BTreeMap<usize, Vec<f32>>,
}

/// Anisotropic neutral rows and a noisy loop of node centroids per layer.
fn fixture() -> Fixture {
    let mut rng = Rng(0x5eed_4ead);
    let mean = rng.vector(2.0);
    let mut neutral = BTreeMap::new();
    let mut sample_means = BTreeMap::new();
    let mut stacks = BTreeMap::new();
    let mut rows = BTreeMap::new();
    for (i, layer) in LAYERS.into_iter().enumerate() {
        let mut data = Vec::with_capacity(NEUTRAL * D);
        for _ in 0..NEUTRAL {
            for (index, m) in mean.iter().enumerate() {
                let spread = 1.0 + 3.0 * (-(index as f64) / 5.0).exp();
                data.push((m + rng.next() * spread) as f32);
            }
        }
        let mut sums = [0.0f64; D];
        for row in data.as_chunks::<D>().0 {
            for (sum, value) in sums.iter_mut().zip(row) {
                *sum += f64::from(*value);
            }
        }
        sample_means.insert(
            layer,
            sums.iter()
                .map(|s| (s / NEUTRAL as f64) as f32)
                .collect::<Vec<_>>(),
        );
        neutral.insert(layer, data);
        let radius = 2.5 + i as f64;
        let mut centroids = Vec::with_capacity(K * D);
        let mut node_rows = Vec::with_capacity(K * PER_NODE * D);
        for k in 0..K {
            let theta = 2.0 * PI * k as f64 / K as f64;
            let mut c = mean.clone();
            c[0] += radius * theta.cos();
            c[1] += radius * theta.sin();
            c[2 + i] += 0.6 * (2.0 * theta).cos();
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
    let activations = LAYERS
        .iter()
        .map(|layer| (*layer, (neutral[layer].as_slice(), NEUTRAL)))
        .collect();
    let mean_refs = LAYERS
        .iter()
        .map(|layer| (*layer, sample_means[layer].as_slice()))
        .collect();
    let whitener = Whitener::fit(&activations, &mean_refs, 1.0).unwrap();
    let means = LAYERS.iter().map(|layer| (*layer, mean.clone())).collect();
    Fixture {
        whitener,
        means,
        stacks,
        rows,
    }
}

fn labels() -> Vec<String> {
    (0..K).map(|k| format!("n{k}")).collect()
}

/// The loop fitted as an authored circle, with its σ-field.
fn curved(fixture: &Fixture) -> Manifold {
    let angles: Vec<f64> = (0..K).map(|k| 2.0 * PI * k as f64 / K as f64).collect();
    let mut memory = MemoryRows {
        node_sizes: vec![PER_NODE; K],
        rows: fixture.rows.clone(),
    };
    let mut progress = |_: &str| {};
    let result = fit_geometry(FitRequest {
        name: "loop".into(),
        mode: FitMode::Authored {
            domain: Domain::torus(1),
            node_coords: Matrix::new(K, 1, angles).unwrap(),
            max_subspace_dim: Some(4),
        },
        stacks: fixture.stacks.clone(),
        whitener: &fixture.whitener,
        layer_means: &fixture.means,
        dls: false,
        node_labels: labels(),
        node_roles: vec![None; K],
        node_kinds: vec![None; K],
        feature_space: "raw".into(),
        rows: Some(&mut memory as &mut dyn SigmaRows),
        progress: &mut progress,
    })
    .unwrap();
    assert!(result.manifold.layers.values().all(|s| !s.is_affine()));
    result.manifold
}

/// A flat rank-2 frame through `K` scattered nodes, built by hand.
fn flat(fixture: &Fixture) -> (Manifold, BTreeMap<usize, Matrix>) {
    let mut rng = Rng(0xf1a7);
    let node_coords: Vec<f64> = (0..K * 2).map(|_| 4.0 * rng.next()).collect();
    let rc = Matrix::new(K, 2, node_coords).unwrap();
    let mut layers = BTreeMap::new();
    let mut stacks = BTreeMap::new();
    let mut shares = BTreeMap::new();
    for (i, layer) in LAYERS.into_iter().enumerate() {
        // Two orthonormal rows by Gram–Schmidt.
        let a = rng.vector(1.0);
        let na = a.iter().map(|v| v * v).sum::<f64>().sqrt();
        let a: Vec<f64> = a.iter().map(|v| v / na).collect();
        let b = rng.vector(1.0);
        let proj: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let b: Vec<f64> = b.iter().zip(&a).map(|(y, x)| y - proj * x).collect();
        let nb = b.iter().map(|v| v * v).sum::<f64>().sqrt();
        let b: Vec<f64> = b.iter().map(|v| v / nb).collect();
        let basis = Matrix::new(2, D, [a.clone(), b.clone()].concat()).unwrap();
        let mean = fixture.means[&layer]
            .iter()
            .zip(rng.vector(0.4))
            .map(|(m, n)| m + n)
            .collect::<Vec<f64>>();
        let mut centroids = Vec::with_capacity(K * D);
        for k in 0..K {
            let c = rc.row(k);
            centroids.extend((0..D).map(|d| mean[d] + c[0] * a[d] + c[1] * b[d]));
        }
        stacks.insert(layer, Matrix::new(K, D, centroids).unwrap());
        layers.insert(
            layer,
            Subspace::affine(mean, basis.clone(), basis, Some(rc.clone()), None).unwrap(),
        );
        shares.insert(layer, 0.7 + 0.4 * i as f64);
    }
    let manifold = Manifold {
        name: "plane".into(),
        domain: Domain::custom(2),
        node_labels: labels(),
        node_coords: rc,
        layers,
        feature_space: "raw".into(),
        node_roles: vec![None; K],
        node_kinds: vec![None; K],
        shares,
        origins: BTreeMap::new(),
    };
    (manifold, stacks)
}

fn on_node(stacks: &BTreeMap<usize, Matrix>, k: usize) -> BTreeMap<usize, Vec<f64>> {
    stacks
        .iter()
        .map(|(layer, stack)| (*layer, stack.row(k).to_vec()))
        .collect()
}

fn circular_gap(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(2.0 * PI);
    d.min(2.0 * PI - d)
}

#[test]
fn a_curved_probe_reads_each_node_back() {
    let fixture = fixture();
    let manifold = curved(&fixture);
    let probe = GeometryProbe::attach("loop", &manifold, Some(&fixture.whitener), 3).unwrap();
    assert!(!probe.is_affine && probe.has_sigma && probe.inject_neutral);
    assert_eq!(probe.candidate_labels.len(), K + 1);
    assert!(probe.label_scale > 0.0);
    let tau = probe.tau.as_ref().expect("a σ-field gives bandwidths");
    assert!(tau.iter().all(|t| t.is_finite() && *t > 0.0));
    for k in 0..K {
        let reading = probe
            .read(
                &manifold,
                &fixture.whitener,
                &on_node(&fixture.stacks, k),
                ReadRequest::full(Some(N_LAYERS)),
                None,
            )
            .unwrap();
        assert_eq!(reading.layers.len(), LAYERS.len());
        let nearest = reading.nearest(&probe);
        assert_eq!(nearest[0].0, k, "node {k} reads {nearest:?}");
        assert!(nearest[0].1 < 1e-3, "node {k}: distance {}", nearest[0].1);
        let coords = reading.coords.as_ref().unwrap();
        let theta = 2.0 * PI * k as f64 / K as f64;
        assert!(
            circular_gap(coords[0], theta) < 1e-3,
            "node {k}: {coords:?}"
        );
        assert!(reading.membership > 0.99 && reading.residual < 1e-2);
        assert!((0.0..=1.0).contains(&reading.fraction));
        let probabilities = reading.probabilities.as_ref().unwrap();
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert_eq!(reading.assignment(&probe)[0].0, k);
        // The depth axis: one center of mass per coordinate, inside [0, 1].
        assert_eq!(reading.depth_com.len(), 1);
        assert!((0.0..=1.0).contains(&reading.depth_com[0]));
        // Every gate channel is the reading's own field.
        let label = format!("n{k}");
        assert_eq!(
            reading.value(&probe, &Channel::Axis { index: 0 }),
            Some(coords[0])
        );
        assert_eq!(reading.value(&probe, &Channel::Axis { index: 1 }), None);
        assert_eq!(
            reading.value(&probe, &Channel::Fraction),
            Some(reading.fraction)
        );
        assert_eq!(
            reading.value(&probe, &Channel::Membership),
            Some(reading.membership)
        );
        let d = reading
            .value(
                &probe,
                &Channel::Distance {
                    label: label.clone(),
                },
            )
            .unwrap();
        assert!((d + nearest[0].1).abs() < 1e-12);
        assert_eq!(
            reading.value(&probe, &Channel::Assignment { label }),
            Some(probabilities[k])
        );
        assert_eq!(
            reading.value(
                &probe,
                &Channel::Distance {
                    label: "nope".into()
                }
            ),
            None
        );
    }
}

#[test]
fn a_warm_read_follows_the_cold_one() {
    let fixture = fixture();
    let manifold = curved(&fixture);
    let probe = GeometryProbe::attach("loop", &manifold, Some(&fixture.whitener), 3).unwrap();
    let hidden = on_node(&fixture.stacks, 3);
    let cold = probe
        .read(
            &manifold,
            &fixture.whitener,
            &hidden,
            ReadRequest::full(None),
            None,
        )
        .unwrap();
    let warm = probe
        .read(
            &manifold,
            &fixture.whitener,
            &hidden,
            ReadRequest::full(None),
            Some(&cold.feet),
        )
        .unwrap();
    let (a, b) = (cold.coords.unwrap(), warm.coords.unwrap());
    assert!(circular_gap(a[0], b[0]) < 1e-6);
}

#[test]
fn a_flat_probe_reads_each_node_back() {
    let fixture = fixture();
    let (manifold, stacks) = flat(&fixture);
    let probe = GeometryProbe::attach("plane", &manifold, Some(&fixture.whitener), 2).unwrap();
    assert!(probe.is_affine && !probe.has_sigma);
    for k in 0..K {
        let reading = probe
            .read(
                &manifold,
                &fixture.whitener,
                &on_node(&stacks, k),
                ReadRequest::full(Some(N_LAYERS)),
                None,
            )
            .unwrap();
        let nearest = reading.nearest(&probe);
        assert_eq!(nearest.len(), 2);
        assert_eq!(nearest[0].0, k);
        assert!(nearest[0].1 < 1e-6);
        let coords = reading.coords.as_ref().unwrap();
        for (got, want) in coords.iter().zip(manifold.node_coords.row(k)) {
            assert!((got - want).abs() < 1e-6, "node {k}: {coords:?}");
        }
        assert_eq!(reading.membership, 1.0);
        assert_eq!(reading.residual, 0.0);
        assert!((0.0..=1.0 + 1e-12).contains(&reading.fraction));
        assert_eq!(reading.depth_com.len(), 2);
    }
}

#[test]
fn a_read_sees_only_the_probe_layers_it_is_handed() {
    let fixture = fixture();
    let (manifold, stacks) = flat(&fixture);
    let probe = GeometryProbe::attach("plane", &manifold, Some(&fixture.whitener), 3).unwrap();
    let mut hidden = on_node(&stacks, 4);
    hidden.remove(&LAYERS[0]);
    hidden.insert(0, vec![1.0; D]);
    let reading = probe
        .read(
            &manifold,
            &fixture.whitener,
            &hidden,
            ReadRequest::full(None),
            None,
        )
        .unwrap();
    let seen: Vec<usize> = reading.layers.iter().map(|l| l.layer).collect();
    assert_eq!(seen, vec![LAYERS[1]]);
    assert_eq!(reading.nearest(&probe)[0].0, 4);
    let none = BTreeMap::from([(0, vec![1.0; D])]);
    let empty = probe
        .read(
            &manifold,
            &fixture.whitener,
            &none,
            ReadRequest::full(None),
            None,
        )
        .unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.value(&probe, &Channel::Fraction), None);
}

#[test]
fn a_probe_needs_a_covering_whitener() {
    let fixture = fixture();
    let (manifold, _) = flat(&fixture);
    let err = GeometryProbe::attach("plane", &manifold, None, 3).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Whitener);
    let (neutral, mean) = (vec![0.5f32; 8 * D], vec![0.0f32; D]);
    let partial = Whitener::fit(
        &BTreeMap::from([(LAYERS[0], (neutral.as_slice(), 8))]),
        &BTreeMap::from([(LAYERS[0], mean.as_slice())]),
        1.0,
    )
    .unwrap();
    let err = GeometryProbe::attach("plane", &manifold, Some(&partial), 3).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Whitener);
}
