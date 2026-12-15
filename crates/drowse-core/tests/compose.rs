//! Composition, lowering and the reference executor: the program a steering
//! stack head lowers to, and what it does to a residual.
//!
//! Fixtures use std math (native only, outside the bit-identity lint).
#![allow(clippy::disallowed_methods)]

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::Arc;

use drowse_core::compose::lower::{NORM_CAP, SUBSPACE_GAIN};
use drowse_core::compose::synth::{AblateFragment, PushFragment, SYNTH_EPS, synthesize_subspace};
use drowse_core::compose::{Composer, UnitPoint, UnitSpec, select_term_layers};
use drowse_core::fit::domain::{BoxAxis, Domain};
use drowse_core::fit::manifold::Manifold;
use drowse_core::fit::subspace::{
    FrameRequest, Matrix, Metric, RbfPlan, Whitened, dot, fit_curved_subspace,
};
use drowse_core::fit::whitener::Whitener;
use drowse_core::ir::{Control, LayerScope, Position};
use drowse_core::program::{Fire, Program, ResidualWrite, SitePoint, TriggerState, UnitWrite};
use drowse_core::reference::{apply_residual, apply_units};
use drowse_core::{ErrorKind, Result};

const D: usize = 8;

/// xorshift64*: deterministic fixtures without a dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        bits as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let u = self.next().max(1e-12);
        let v = self.next();
        (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
    }

    fn vector(&mut self, n: usize, scale: f64) -> Vec<f64> {
        (0..n).map(|_| scale * self.normal()).collect()
    }
}

fn whitener(seed: u64, layers: &[usize]) -> (Whitener, BTreeMap<usize, Vec<f64>>) {
    let mut rng = Rng(seed);
    let rows = 40;
    let mut raw: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    let mut means: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    for layer in layers {
        let mean: Vec<f32> = (0..D).map(|i| 1.0 + 0.1 * i as f32).collect();
        // Anisotropic scatter, so the metric is not Euclidean.
        let data: Vec<f32> = (0..rows * D)
            .map(|k| mean[k % D] + ((1.0 + (k % D) as f64) * rng.normal()) as f32)
            .collect();
        raw.insert(*layer, data);
        means.insert(*layer, mean);
    }
    let activations = raw
        .iter()
        .map(|(l, v)| (*l, (v.as_slice(), rows)))
        .collect();
    let mean_refs = means.iter().map(|(l, v)| (*l, v.as_slice())).collect();
    let w = Whitener::fit(&activations, &mean_refs, 0.1).unwrap();
    let means64 = means
        .into_iter()
        .map(|(l, v)| (l, v.into_iter().map(f64::from).collect()))
        .collect();
    (w, means64)
}

fn matrix(rows: usize, data: Vec<f64>) -> Matrix {
    let cols = data.len() / rows;
    Matrix::new(rows, cols, data).unwrap()
}

fn layers_of(values: &[(usize, Vec<f64>)]) -> BTreeMap<usize, Vec<f64>> {
    values.iter().cloned().collect()
}

/// A curved manifold on `domain` at `layers`, its centroids `offset` from
/// the origin, framed in `whitener`'s metric when given.
fn curved_manifold(
    domain: Domain,
    node_coords: Vec<Vec<f64>>,
    layers: &[usize],
    offset: f64,
    whitener: Option<&Whitener>,
    seed: u64,
) -> Manifold {
    let mut rng = Rng(seed);
    let k = node_coords.len();
    let n = domain.intrinsic_dim();
    let params: Vec<f64> = node_coords.iter().flat_map(|p| domain.embed(p)).collect();
    let plan = RbfPlan::build(&matrix(k, params)).unwrap();
    let mut subspaces = BTreeMap::new();
    let mut shares = BTreeMap::new();
    let mut origins = BTreeMap::new();
    for (i, layer) in layers.iter().enumerate() {
        let embedded: Vec<Vec<f64>> = node_coords.iter().map(|p| domain.embed(p)).collect();
        let centroids: Vec<f64> = embedded
            .iter()
            .flat_map(|e| {
                let mut row = vec![offset; D];
                for (j, value) in e.iter().enumerate() {
                    row[j] += 2.0 * value;
                }
                for slot in &mut row {
                    *slot += 0.05 * rng.normal();
                }
                row
            })
            .collect();
        let request = FrameRequest {
            n_components: (k - 1).min(D).min(4),
            metric: whitener.map(|w| Metric {
                whitener: w,
                layer: *layer,
            }),
            whitened: Whitened {
                gram: None,
                rows: None,
            },
            neutral_mean: None,
            basis_override: None,
        };
        let fit = fit_curved_subspace(&matrix(k, centroids), &plan, None, &request).unwrap();
        subspaces.insert(*layer, fit.subspace);
        shares.insert(*layer, 1.0 + 0.25 * i as f64);
        origins.insert(*layer, node_coords[0].clone());
    }
    Manifold {
        name: "curve".into(),
        domain,
        node_labels: (0..k).map(|i| format!("n{i}")).collect(),
        node_coords: matrix(k, node_coords.concat()),
        layers: subspaces,
        feature_space: "raw".into(),
        node_roles: vec![None; k],
        node_kinds: vec![None; k],
        shares,
        origins,
    }
    .tap(|m| assert_eq!(m.node_coords.cols, n))
}

trait Tap: Sized {
    fn tap(self, f: impl FnOnce(&Self)) -> Self {
        f(&self);
        self
    }
}
impl<T> Tap for T {}

fn loop_domain() -> (Domain, Vec<Vec<f64>>) {
    let domain = Domain::Box(vec![BoxAxis {
        name: "t".into(),
        periodic: true,
        period: 1.0,
        lo: 0.0,
        hi: 1.0,
    }]);
    (domain, (0..6).map(|i| vec![i as f64 / 6.0]).collect())
}

/// Every domain with a node layout on it.
fn domains() -> Vec<(&'static str, Domain, Vec<Vec<f64>>)> {
    let grid = |lo: f64, hi: f64| -> Vec<Vec<f64>> {
        let mut out = Vec::new();
        for i in 0..3 {
            for j in 0..3 {
                out.push(vec![
                    lo + (hi - lo) * (i as f64 + 0.5) / 3.0,
                    lo + (hi - lo) * (j as f64 + 0.3) / 3.0,
                ]);
            }
        }
        out
    };
    let (loop_d, loop_nodes) = loop_domain();
    vec![
        ("loop", loop_d, loop_nodes),
        (
            "box",
            Domain::Box(vec![
                BoxAxis {
                    name: "u".into(),
                    periodic: false,
                    period: 1.0,
                    lo: 0.0,
                    hi: 1.0,
                },
                BoxAxis {
                    name: "v".into(),
                    periodic: false,
                    period: 1.0,
                    lo: 0.0,
                    hi: 1.0,
                },
            ]),
            grid(0.0, 1.0),
        ),
        (
            "sphere",
            Domain::Sphere(2),
            (0..9)
                .map(|i| {
                    vec![
                        0.4 + 0.25 * (i / 3) as f64,
                        2.0 * PI * (i % 3) as f64 / 3.0 + 0.2 * (i / 3) as f64,
                    ]
                })
                .collect(),
        ),
        ("klein", Domain::Klein, grid(0.0, 2.0 * PI)),
        (
            "projective",
            Domain::Projective,
            (0..9)
                .map(|i| {
                    vec![
                        0.3 + 0.3 * (i / 3) as f64,
                        2.0 * PI * (i % 3) as f64 / 3.0 + 0.1,
                    ]
                })
                .collect(),
        ),
        ("custom", Domain::custom(2), grid(-1.0, 1.0)),
    ]
}

fn rest_frame(program: &Program) -> Vec<Fire> {
    program.frame(&TriggerState::REST)
}

fn affine_write(program: &Program, layer: u32) -> &drowse_core::program::Affine {
    program.layers[&layer]
        .residual
        .iter()
        .find_map(|w| match w {
            ResidualWrite::Affine(a) => Some(a),
            ResidualWrite::Curved(_) => None,
        })
        .expect("an affine write")
}

#[test]
fn a_vector_lowers_to_the_gain_times_its_whitened_unit_direction() -> Result<()> {
    let (w, means) = whitener(1, &[0, 1]);
    let w = Arc::new(w);
    let mut rng = Rng(7);
    let d0 = rng.vector(D, 1.0);
    let d1 = rng.vector(D, 3.0);
    let mut composer = Composer::new(4, means, Some(w.clone()));
    let alpha = 0.5;
    composer.add_vector(
        "v",
        &layers_of(&[(0, d0.clone()), (1, d1.clone())]),
        alpha,
        &Control::BOTH,
        &LayerScope::Fitted,
    )?;
    let program = composer.finish()?;
    let norm = |layer: usize, d: &[f64]| w.mahalanobis_norms(layer, d, D).unwrap()[0];
    let raw = [alpha * norm(0, &d0), alpha * norm(1, &d1)];
    let total = raw[0] + raw[1];
    for (layer, d) in [(0usize, &d0), (1, &d1)] {
        let affine = affine_write(&program, layer as u32);
        assert!(affine.ablate.is_none());
        let eff_along = raw[layer] / total * 2.0 * SUBSPACE_GAIN;
        assert!((f64::from(affine.eff_along) - eff_along).abs() < 1e-5);
        let push = affine.push.as_ref().unwrap();
        let n = norm(layer, d);
        for (p, v) in push.iter().zip(d.iter()) {
            assert!(
                (f64::from(*p) - eff_along * alpha * v / n).abs() < 1e-4,
                "{p} vs {}",
                eff_along * alpha * v / n
            );
        }
    }
    let offsets = program
        .static_offsets()
        .expect("a pure always-on push is static");
    assert_eq!(offsets.len(), 2);
    Ok(())
}

#[test]
fn an_ablation_takes_exactly_its_coefficient_off_the_axis() -> Result<()> {
    let (w, means) = whitener(2, &[0]);
    let w = Arc::new(w);
    let mut rng = Rng(3);
    let d = rng.vector(D, 1.0);
    for coeff in [1.0, 0.25, -0.5] {
        let mut composer = Composer::new(2, means.clone(), Some(w.clone()));
        composer.add_ablation(
            "!x",
            &layers_of(&[(0, d.clone())]),
            coeff,
            &Control::BOTH,
            &LayerScope::Fitted,
        )?;
        let program = composer.finish()?;
        assert!(program.static_offsets().is_none());
        let affine = affine_write(&program, 0);
        let ablate = affine.ablate.as_ref().unwrap();
        assert!((f64::from(ablate.scale[0]) - coeff).abs() < 1e-5);
        let read: Vec<f64> = ablate.read.0.row(0).iter().map(|v| f64::from(*v)).collect();
        let mean_proj = f64::from(ablate.mean_proj[0]);
        let mut h = matrix(3, rng.vector(3 * D, 2.0));
        let before: Vec<f64> = (0..3).map(|t| dot(h.row(t), &read) - mean_proj).collect();
        apply_residual(&program, 0, &mut h, &rest_frame(&program), &mut [])?;
        for (t, q) in before.iter().enumerate() {
            let after = dot(h.row(t), &read) - mean_proj;
            assert!(
                (after - (1.0 - coeff) * q).abs() < 1e-4 * q.abs().max(1.0),
                "{after} vs {}",
                (1.0 - coeff) * q
            );
        }
    }
    Ok(())
}

#[test]
fn a_push_wins_a_direction_it_shares_with_an_ablation() -> Result<()> {
    let (w, means) = whitener(4, &[0]);
    let d = Rng(5).vector(D, 1.0);
    let mut composer = Composer::new(2, means, Some(Arc::new(w)));
    composer.add_vector(
        "v",
        &layers_of(&[(0, d.clone())]),
        0.5,
        &Control::BOTH,
        &LayerScope::Fitted,
    )?;
    composer.add_ablation(
        "!v",
        &layers_of(&[(0, d)]),
        1.0,
        &Control::BOTH,
        &LayerScope::Fitted,
    )?;
    let program = composer.finish()?;
    let affine = affine_write(&program, 0);
    assert!(affine.ablate.is_none());
    assert!(affine.push.is_some());
    Ok(())
}

#[test]
fn synthesis_diagonalizes_unequal_overlapping_ablations() -> Result<()> {
    let (w, means) = whitener(6, &[0]);
    let mut rng = Rng(9);
    let a = rng.vector(D, 1.0);
    let b = rng.vector(D, 1.0);
    let frag = |d: &[f64], coeff: f64| AblateFragment {
        directions: [(0usize, matrix(1, d.to_vec()))].into_iter().collect(),
        coeff,
    };
    let synth = synthesize_subspace(
        &[],
        &[frag(&a, 1.0), frag(&b, 0.5)],
        &means,
        Some(&w),
        SYNTH_EPS,
    )?;
    let layer = &synth[&0];
    assert_eq!(layer.basis.rows, 2);
    // Ascending eigenvalues, as torch.linalg.eigh orders them.
    assert!(layer.kappa[0] <= layer.kappa[1]);
    // The reduced operator's trace is the coefficient sum (unit directions).
    assert!((layer.kappa.iter().sum::<f64>() - 1.5).abs() < 1e-9);
    // Duality.
    for i in 0..2 {
        for j in 0..2 {
            let g = dot(layer.read.row(i), layer.basis.row(j));
            assert!((g - if i == j { 1.0 } else { 0.0 }).abs() < 1e-9);
        }
    }
    Ok(())
}

#[test]
fn synthesis_requires_the_metric_everywhere() {
    let (w, means) = whitener(6, &[0]);
    let push = PushFragment {
        basis: [(3usize, matrix(1, vec![1.0; D]))].into_iter().collect(),
        coords: [(3usize, vec![1.0])].into_iter().collect(),
        coeff: 1.0,
    };
    let err = synthesize_subspace(
        std::slice::from_ref(&push),
        &[],
        &means,
        Some(&w),
        SYNTH_EPS,
    )
    .unwrap_err();
    assert_eq!(err.kind, ErrorKind::Whitener);
    assert_eq!(
        err.message,
        "steering synthesis requires neutral means for every layer; missing [3]"
    );
    let mut more = means.clone();
    more.insert(3, vec![0.0; D]);
    let err = synthesize_subspace(&[push], &[], &more, Some(&w), SYNTH_EPS).unwrap_err();
    assert_eq!(
        err.message,
        "steering synthesis requires a Mahalanobis whitener covering every layer [3]"
    );
}

#[test]
fn term_layers_select_by_clause() {
    assert_eq!(
        select_term_layers("v", [1, 2, 3], &LayerScope::Fitted, 4).unwrap(),
        None
    );
    assert_eq!(
        select_term_layers("v", [1, 2, 3], &LayerScope::Indices(vec![3, 1]), 4).unwrap(),
        Some(vec![3, 1])
    );
    let err = select_term_layers("v{5}", [1, 2, 3], &LayerScope::Indices(vec![5]), 8).unwrap_err();
    assert_eq!(err.kind, ErrorKind::SteeringComposition);
    assert_eq!(
        err.message,
        "steering term 'v{5}' selects layer(s) 5 it is not fitted at; fitted layers: 1-3"
    );
    let err = select_term_layers("v", [0, 1], &LayerScope::Workspace, 10).unwrap_err();
    assert_eq!(
        err.message,
        "steering term 'v' selects the workspace band (layers 4-8) but is fitted at layers 0-1"
    );
    assert_eq!(
        select_term_layers("v", 0..10, &LayerScope::Workspace, 10).unwrap(),
        Some(vec![4, 5, 6, 7, 8])
    );
}

#[test]
fn controls_compact_to_the_ones_writes_use() -> Result<()> {
    let (w, means) = whitener(8, &[0]);
    let d = Rng(11).vector(D, 1.0);
    let gated = Control::when("angry.calm", drowse_core::Cmp::Gt, 0.4);
    let mut composer = Composer::new(2, means, Some(Arc::new(w)));
    // A zero-strength term under its own control writes nothing.
    composer.add_vector(
        "z",
        &layers_of(&[(0, d.clone())]),
        0.0,
        &Control::PROMPT_ONLY,
        &LayerScope::Fitted,
    )?;
    composer.add_vector("v", &layers_of(&[(0, d)]), 0.5, &gated, &LayerScope::Fitted)?;
    let program = composer.finish()?;
    assert_eq!(program.controls, vec![Control::BOTH, gated]);
    assert_eq!(program.gate_keys, vec!["angry.calm".to_owned()]);
    assert_eq!(affine_write(&program, 0).control, 1);
    let fire = |score: f64| {
        program.frame(&TriggerState {
            prefill: false,
            ends_prompt: false,
            rows: 1,
            thinking: false,
            gen_step: 1,
            gates: &[score],
        })
    };
    assert_eq!(fire(0.9), vec![Fire::All, Fire::All]);
    assert_eq!(fire(0.1), vec![Fire::All, Fire::Off]);
    Ok(())
}

#[test]
fn dense_units_compose_per_coordinate_in_order() -> Result<()> {
    let mut composer = Composer::new(2, BTreeMap::new(), None);
    let head = UnitSpec {
        layer: 1,
        point: UnitPoint::Dense(SitePoint::AttnZ),
        expert: false,
        start: 2,
        stop: 4,
        width: 6,
        mean: vec![1.0, 2.0],
    };
    let neuron = UnitSpec {
        start: 3,
        stop: 4,
        mean: vec![10.0],
        ..head.clone()
    };
    composer.add_unit("!head/1.1", head, 1.0, &Control::BOTH)?;
    composer.add_unit("!attn/1.3", neuron, 0.5, &Control::BOTH)?;
    let program = composer.finish()?;
    let UnitWrite::Dense(dense) = &program.layers[&1].units[0] else {
        panic!("dense");
    };
    assert_eq!(dense.coords, vec![2, 3]);
    assert_eq!(dense.keep, vec![0.0, 0.0]);
    // Coordinate 3: mean 2 (c = 1), then 0.5·2 + 0.5·10.
    assert_eq!(dense.shift, vec![1.0, 6.0]);
    let mut x = matrix(2, (0..12).map(f64::from).collect());
    apply_units(
        &program,
        1,
        SitePoint::AttnZ,
        &mut x,
        &rest_frame(&program),
        Some(0),
    )?;
    assert_eq!(x.row(0), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(x.row(1), &[6.0, 7.0, 1.0, 6.0, 10.0, 11.0]);
    assert!(program.static_offsets().is_none());

    let mut bad = Composer::new(2, BTreeMap::new(), None);
    let err = bad
        .add_unit(
            "!n",
            UnitSpec {
                layer: 0,
                point: UnitPoint::Dense(SitePoint::MlpAct),
                expert: false,
                start: 4,
                stop: 9,
                width: 6,
                mean: vec![0.0; 5],
            },
            1.0,
            &Control::BOTH,
        )
        .unwrap_err();
    assert_eq!(err.message, "unit span [4, 9) is outside width 6");
    Ok(())
}

/// The program for a curved term (and optional affine terms) at layer 0.
fn curved_program(
    manifold: Manifold,
    along: f64,
    onto: f64,
    affine: impl FnOnce(&mut Composer) -> Result<()>,
    means: BTreeMap<usize, Vec<f64>>,
    whitener: Option<Arc<Whitener>>,
) -> Result<Program> {
    let mut composer = Composer::new(2, means, whitener);
    let target = Position::Label(manifold.node_labels[3].clone());
    composer.add_manifold(
        "curve",
        "curve",
        Arc::new(manifold),
        &target,
        along,
        onto,
        &Control::BOTH,
        &LayerScope::Fitted,
    )?;
    affine(&mut composer)?;
    composer.finish()
}

fn curved_write(program: &Program) -> &drowse_core::program::Curved {
    match &program.layers[&0].residual[0] {
        ResidualWrite::Curved(c) => c,
        ResidualWrite::Affine(_) => panic!("curved writes come first"),
    }
}

#[test]
fn the_curved_kernel_is_the_identity_at_rest_on_every_domain() -> Result<()> {
    for (label, domain, nodes) in domains() {
        let manifold = curved_manifold(domain, nodes, &[0], 5.0, None, 21);
        let mut program = curved_program(manifold, 0.5, 0.5, |_| Ok(()), BTreeMap::new(), None)?;
        let mut rng = Rng(31);
        let h0 = matrix(4, (0..4 * D).map(|_| 5.0 + rng.normal()).collect());
        // Steered: the write moves the residual.
        let mut h = h0.clone();
        let mut feet = vec![None; program.state.len()];
        apply_residual(&program, 0, &mut h, &rest_frame(&program), &mut feet)?;
        let moved: f64 = h
            .data
            .iter()
            .zip(&h0.data)
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(moved > 1e-3, "{label}: the write did nothing");
        assert!(feet[0].is_some());
        // At rest (along = onto = 0) it is exactly the identity, whatever
        // the foot solve's accuracy.
        if let ResidualWrite::Curved(c) = &mut program.layers.get_mut(&0).unwrap().residual[0] {
            c.along = 0.0;
            c.onto = 0.0;
        }
        let mut h = h0.clone();
        apply_residual(
            &program,
            0,
            &mut h,
            &rest_frame(&program),
            &mut vec![None; program.state.len()],
        )?;
        for (a, b) in h.data.iter().zip(&h0.data) {
            assert!((a - b).abs() < 1e-12, "{label}: {a} vs {b}");
        }
    }
    Ok(())
}

/// The `!` axis's offset from the neutral mean, `h·Pₐᵀ − μPₐᵀ`, per row.
fn ablated_offset(program: &Program, h: &Matrix) -> Vec<f64> {
    let ablate = affine_write(program, 0)
        .ablate
        .as_ref()
        .expect("an ablation");
    assert_eq!(ablate.read.0.rows, 1, "one ablated axis");
    assert!((f64::from(ablate.scale[0]) - 1.0).abs() < 1e-6);
    let read: Vec<f64> = ablate.read.0.row(0).iter().map(|v| f64::from(*v)).collect();
    let mean_proj = f64::from(ablate.mean_proj[0]);
    (0..h.rows)
        .map(|t| dot(h.row(t), &read) - mean_proj)
        .collect()
}

/// `v` with its Euclidean projection onto the span of `rows` removed: an
/// affine direction the curved orthogonalization leaves alone (its
/// `B·P_cᵀ` is zero), so its axes and κ pass through unchanged.
fn off_span(v: Vec<f64>, rows: &Matrix) -> Vec<f64> {
    let mut accepted: Vec<Vec<f64>> = Vec::new();
    for i in 0..rows.rows {
        let mut u = rows.row(i).to_vec();
        for a in &accepted {
            let c = dot(a, &u);
            u.iter_mut().zip(a).for_each(|(x, y)| *x -= c * y);
        }
        let n = dot(&u, &u).sqrt();
        accepted.push(u.iter().map(|x| x / n).collect());
    }
    let mut v = v;
    for a in &accepted {
        let c = dot(a, &v);
        v.iter_mut().zip(a).for_each(|(x, y)| *x -= c * y);
    }
    v
}

/// Run the affine writes, then the curved ones: the order §2.3 rejects.
fn affine_first(program: &Program, h: &mut Matrix) -> Result<()> {
    let mut swapped = program.clone();
    swapped.layers.get_mut(&0).unwrap().residual.reverse();
    apply_residual(
        &swapped,
        0,
        h,
        &rest_frame(program),
        &mut vec![None; program.state.len()],
    )
}

#[test]
fn order_an_ablation_lands_on_the_mean_under_a_binding_cap() -> Result<()> {
    let (w, means) = whitener(12, &[0]);
    let (domain, nodes) = loop_domain();
    // Centroids far from a small residual: the curved write would grow it
    // far past NORM_CAP·‖h‖, so the soft cap binds.
    let manifold = curved_manifold(domain, nodes, &[0], 30.0, Some(&w), 41);
    let curved_read = manifold.layers[&0].read.clone();
    let mut rng = Rng(51);
    let ablated = off_span(rng.vector(D, 1.0), &curved_read);
    let pushed = off_span(rng.vector(D, 1.0), &curved_read);
    let program = curved_program(
        manifold,
        1.0,
        0.5,
        |c| {
            c.add_vector(
                "p",
                &layers_of(&[(0, pushed)]),
                0.01,
                &Control::BOTH,
                &LayerScope::Fitted,
            )?;
            c.add_ablation(
                "!a",
                &layers_of(&[(0, ablated)]),
                1.0,
                &Control::BOTH,
                &LayerScope::Fitted,
            )
        },
        means,
        Some(Arc::new(w)),
    )?;
    let h0 = matrix(3, rng.vector(3 * D, 0.5));
    // The cap binds on the curved write alone.
    let curved = curved_write(&program);
    let mut alone = program.clone();
    alone.layers.get_mut(&0).unwrap().residual.truncate(1);
    let mut h = h0.clone();
    apply_residual(
        &alone,
        0,
        &mut h,
        &rest_frame(&program),
        &mut vec![None; program.state.len()],
    )?;
    let grown = (0..3).map(|t| dot(h.row(t), h.row(t)).sqrt() / dot(h0.row(t), h0.row(t)).sqrt());
    for ratio in grown {
        assert!(
            (ratio - f64::from(curved.norm_cap)).abs() < 1e-6,
            "cap not binding: {ratio}"
        );
    }
    assert_eq!(f64::from(curved.norm_cap), NORM_CAP);

    let mut h = h0.clone();
    apply_residual(
        &program,
        0,
        &mut h,
        &rest_frame(&program),
        &mut vec![None; program.state.len()],
    )?;
    for offset in ablated_offset(&program, &h) {
        assert!(
            offset.abs() < 1e-6,
            "the ablated axis is {offset} off the mean"
        );
    }
    // Affine-first leaves the cap's shrink of the mean on the axis.
    let mut h = h0.clone();
    affine_first(&program, &mut h)?;
    let worst = ablated_offset(&program, &h)
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(
        worst > 1e-3,
        "affine-first should miss the mean here, off by {worst}"
    );
    Ok(())
}

#[test]
fn order_an_ablation_lands_on_the_mean_under_mismatched_whiteners() -> Result<()> {
    let (curved_metric, _) = whitener(13, &[0]);
    let (w, means) = whitener(14, &[0]);
    let (domain, nodes) = loop_domain();
    let manifold = curved_manifold(domain, nodes, &[0], 2.0, Some(&curved_metric), 43);
    let curved_read = manifold.layers[&0].read.clone();
    let mut rng = Rng(53);
    let ablated = off_span(rng.vector(D, 1.0), &curved_read);
    let program = curved_program(
        manifold,
        0.6,
        0.3,
        |c| {
            c.add_ablation(
                "!a",
                &layers_of(&[(0, ablated)]),
                1.0,
                &Control::BOTH,
                &LayerScope::Fitted,
            )
        },
        means,
        Some(Arc::new(w)),
    )?;
    // The curved read never sees the affine write …
    let curved = curved_write(&program);
    let ablate = affine_write(&program, 0).ablate.as_ref().unwrap();
    for i in 0..curved.frame.read.0.rows {
        let cross: f64 = curved
            .frame
            .read
            .0
            .row(i)
            .iter()
            .zip(ablate.write.0.row(0))
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum();
        assert!(
            cross.abs() < 1e-4,
            "curved read sees the affine write: {cross}"
        );
    }
    // … but the affine read sees the curved write, so only curved-first
    // lands the axis on the mean.
    let h0 = matrix(3, (0..3 * D).map(|_| 2.0 + rng.normal()).collect());
    let mut h = h0.clone();
    apply_residual(
        &program,
        0,
        &mut h,
        &rest_frame(&program),
        &mut vec![None; program.state.len()],
    )?;
    for offset in ablated_offset(&program, &h) {
        assert!(
            offset.abs() < 1e-6,
            "the ablated axis is {offset} off the mean"
        );
    }
    let mut h = h0.clone();
    affine_first(&program, &mut h)?;
    let worst = ablated_offset(&program, &h)
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(
        worst > 1e-4,
        "affine-first should leak the curved write, off by {worst}"
    );
    Ok(())
}

#[test]
fn overlapping_curved_manifolds_refuse_to_compose() -> Result<()> {
    let (domain, nodes) = loop_domain();
    let a = curved_manifold(domain.clone(), nodes.clone(), &[0], 3.0, None, 61);
    let b = curved_manifold(domain, nodes, &[0], 3.0, None, 62);
    let mut composer = Composer::new(2, BTreeMap::new(), None);
    let at = Position::Label("n1".into());
    composer.add_manifold(
        "a",
        "a",
        Arc::new(a),
        &at,
        0.5,
        0.0,
        &Control::BOTH,
        &LayerScope::Fitted,
    )?;
    composer.add_manifold(
        "b",
        "b",
        Arc::new(b),
        &at,
        0.5,
        0.0,
        &Control::BOTH,
        &LayerScope::Fitted,
    )?;
    let err = composer.finish().unwrap_err();
    assert_eq!(err.kind, ErrorKind::OverlappingManifold);
    assert!(err.message.starts_with(
        "manifolds 'a' and 'b' both cover layer 0 with non-orthogonal subspaces (max |cosine| = "
    ));
    assert!(
        err.message
            .ends_with(" > 0.001); curved manifolds sharing a layer must be orthogonal")
    );
    Ok(())
}

#[test]
fn a_curved_position_is_checked_as_it_registers() {
    let (domain, nodes) = loop_domain();
    let manifold = Arc::new(curved_manifold(domain, nodes, &[0], 3.0, None, 71));
    let mut composer = Composer::new(2, BTreeMap::new(), None);
    let add = |c: &mut Composer, position: Position, along: f64| {
        c.add_manifold(
            "mood",
            "mood",
            manifold.clone(),
            &position,
            along,
            0.0,
            &Control::BOTH,
            &LayerScope::Fitted,
        )
        .unwrap_err()
    };
    let err = add(&mut composer, Position::Coords(vec![0.1, 0.2]), 0.5);
    assert_eq!(err.kind, ErrorKind::ManifoldArity);
    assert_eq!(
        err.message,
        "manifold 'mood' has a 1-dimensional domain but the steering position has 2 coordinate(s)"
    );
    let err = add(&mut composer, Position::Label("nope".into()), 0.5);
    assert_eq!(err.kind, ErrorKind::UnknownManifoldLabel);
    assert_eq!(
        err.message,
        "manifold 'curve' has no node labeled 'nope'; known labels: ['n0', 'n1', 'n2', 'n3', 'n4', 'n5']"
    );
    let err = add(&mut composer, Position::Label("n1".into()), -0.5);
    assert_eq!(err.kind, ErrorKind::SteeringComposition);
    assert!(
        err.message.contains("got along=-0.5, onto=0. A curved"),
        "{}",
        err.message
    );
}

#[test]
fn a_curved_write_lowers_to_the_curved_kernel_on_melatonin() -> Result<()> {
    use drowse_core::curved_wgsl::{CURVED_ENTRY_POINT, CURVED_WGSL, pack_curved};
    use drowse_core::melatonin::{LayerSites, MelatoninSites, WireState};
    let (w, means) = whitener(12, &[0]);
    let (domain, nodes) = loop_domain();
    let manifold = curved_manifold(domain, nodes, &[0], 5.0, Some(&w), 41);
    let curved_read = manifold.layers[&0].read.clone();
    let mut rng = Rng(51);
    let pushed = off_span(rng.vector(D, 1.0), &curved_read);
    let mut response = Control::BOTH;
    response.prompt = false;
    let program = curved_program(
        manifold,
        0.5,
        0.5,
        |c| {
            c.add_vector(
                "v",
                &layers_of(&[(0, pushed)]),
                0.01,
                &response,
                &LayerScope::Fitted,
            )
        },
        means,
        Some(Arc::new(w)),
    )?;
    let sites = MelatoninSites {
        n_layers: 2,
        d_model: D as u32,
        layers: vec![LayerSites::default(); 2],
        residual_probes: BTreeMap::new(),
    };
    let wire = program.to_melatonin_wire(&sites, &BTreeMap::new())?;
    let json: serde_json::Value = serde_json::from_str(&wire.json).unwrap();
    let actions = json["actions"].as_array().unwrap();
    let kernel = pack_curved(curved_write(&program))?;
    assert_eq!(
        json["state_slots"],
        serde_json::json!({"drowse.foot.0": kernel.state_len})
    );
    // Curved before affine at the layer.
    assert_eq!(actions[0]["op"], "custom_wgsl");
    assert_eq!(actions[0]["site"], "blocks.0.resid_post");
    assert_eq!(actions[0]["source"], CURVED_WGSL);
    assert_eq!(actions[0]["entry_point"], CURVED_ENTRY_POINT);
    assert_eq!(
        actions[0]["workgroups"],
        serde_json::json!({"kind": "per_row"})
    );
    assert_eq!(actions[0]["positions"], serde_json::json!({"kind": "all"}));
    assert_eq!(actions[0]["state_slot"], "drowse.foot.0");
    assert_eq!(actions[0]["uniforms"], serde_json::json!(kernel.uniforms));
    assert_eq!(actions.last().unwrap()["op"], "add");
    let params = actions[0]["params_buf_idx"].as_u64().unwrap() as usize;
    assert_eq!(wire.buffers[params], kernel.params);
    assert_eq!(
        wire.state,
        vec![WireState {
            slot: "drowse.foot.0".into(),
            len: kernel.state_len as u32,
        }]
    );
    assert_eq!(wire.action_controls[0], 0);
    assert_ne!(*wire.action_controls.last().unwrap(), 0);
    Ok(())
}
