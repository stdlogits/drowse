//! A probe reading's cross-layer coordinate mean on curved domains: each
//! layer's foot is mapped into the averaging space (`Domain::mean_space`),
//! averaged, and brought back (`Domain::average`). The average must respect
//! the domain's identifications and keep a real layer's foot when the mean
//! names no direction.
#![allow(clippy::disallowed_methods)]

use std::f64::consts::PI;

use drowse_core::fit::domain::{BoxAxis, Domain};

fn mean_of(domain: &Domain, points: &[&[f64]]) -> Vec<f64> {
    let spaces: Vec<Vec<f64>> = points.iter().map(|p| domain.mean_space(p)).collect();
    let n = spaces.len() as f64;
    (0..spaces[0].len())
        .map(|i| spaces.iter().map(|s| s[i]).sum::<f64>() / n)
        .collect()
}

fn embedded_gap(domain: &Domain, a: &[f64], b: &[f64]) -> f64 {
    domain
        .embed(a)
        .iter()
        .zip(domain.embed(b))
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// The same point of a quotient domain under another representative.
fn equivalent(domain: &Domain, p: &[f64]) -> Vec<f64> {
    match domain {
        Domain::Klein => vec![p[0] + 2.0 * PI, -p[1]],
        Domain::Projective => {
            // The antipode on S², back in (θ, φ) angles.
            let (theta, phi) = (p[0], p[1]);
            let e = [
                -theta.cos(),
                -theta.sin() * phi.cos(),
                -theta.sin() * phi.sin(),
            ];
            vec![e[0].acos(), e[2].atan2(e[1])]
        }
        _ => unreachable!(),
    }
}

#[test]
fn a_spherical_mean_averages_points_not_independent_angles() {
    let domain = Domain::Sphere(2);
    let (a, b) = ([0.1, 0.0], [0.1, PI]);
    let mean = domain.average(&mean_of(&domain, &[&a, &b]), &a);
    let e = domain.embed(&mean);
    for (got, want) in e.iter().zip([1.0, 0.0, 0.0]) {
        assert!((got - want).abs() < 1e-9, "{e:?}");
    }
}

#[test]
fn opposing_periodic_readings_keep_a_real_layer_not_an_invented_midpoint() {
    let domain = Domain::Box(vec![BoxAxis {
        name: "phase".into(),
        periodic: true,
        period: 1.0,
        lo: 0.0,
        hi: 1.0,
    }]);
    let mean = domain.average(&mean_of(&domain, &[&[0.0], &[0.5]]), &[0.0]);
    assert_eq!(mean, vec![0.0]);
}

#[test]
fn a_quotient_mean_respects_identified_coordinates() {
    for domain in [Domain::Klein, Domain::Projective] {
        let reference = [0.2, 0.7];
        let twin = equivalent(&domain, &reference);
        assert!(embedded_gap(&domain, &reference, &twin) < 1e-12);
        let mean = domain.average(&mean_of(&domain, &[&reference, &twin]), &reference);
        assert!(
            embedded_gap(&domain, &mean, &reference) < 1e-9,
            "{domain:?}: {mean:?}"
        );
    }
}

#[test]
fn a_klein_mean_across_the_seam_is_not_half_a_turn_away() {
    let domain = Domain::Klein;
    let (a, b) = ([2.0 * PI - 0.01, 0.8], [0.01, -0.8]);
    let mean = domain.average(&mean_of(&domain, &[&a, &b]), &a);
    assert!(embedded_gap(&domain, &mean, &a) < 0.04, "{mean:?}");
}

#[test]
fn an_ambiguous_projective_mean_keeps_the_reference() {
    let domain = Domain::Projective;
    let reference = [1.1, 0.4];
    assert_eq!(domain.average(&[0.0; 5], &reference), reference.to_vec());
}
