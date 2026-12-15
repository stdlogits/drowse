//! Packed parameter layout and WGSL source for running [`program::Curved`] on
//! melatonin (`CustomWgsl`, `PerRow` workgroups, `StateBank` foot).
//!
//! # State layout (`@binding(3)`)
//!
//! Each curved op owns one state slot of `state_len = n + 1` `f32` values:
//!
//! - `state[0..n]`: the carried pre-slide foot in authoring coordinates;
//! - `state[n]`: warm flag (`0.0` = cold, `1.0` = warm).
//!
//! On a forward that starts a sequence (melatonin sets `HOOK_FLAG_COLD`, bit 0
//! of `HookContext.flags`), a multi-row forward (`seq_len > 1` or `n_rows > 1`)
//! or when `state[n] == 0.0`, every selected row seeds from `origin` for
//! `cold_steps` Gauss-Newton steps; on a single-row warm forward that continues
//! a sequence, it seeds from `state[0..n]` for `warm_steps`. Only the last
//! selected row (`row == n_rows - 1`) stores its pre-slide foot and sets
//! `state[n] = 1.0`.
//!
//! # Uniforms (`HookContext.u0..u7`)
//!
//! `u0` is the reduction's tile count, `ceil(rank / 4)` ([`CurvedKernel::uniforms`]);
//! the rest are unused.
//!
//! # Parameter buffer layout (`@binding(2)`, flat `f32`)
//!
//! All integer metadata and table offsets are stored as exact normal `f32`
//! values (verified `<= 2^24`), avoiding bitcast subnormals on FTZ GPUs.
//!
//! ## Fixed header (`0..64`)
//!
//! | Index | Field |
//! |---|---|
//! | `0` | `domain_kind`: `0` Custom, `1` Box, `2` Sphere, `3` Klein, `4` Projective |
//! | `1` | `n`: intrinsic dimension (`1..=4`) |
//! | `2` | `m`: embedding dimension (`1..=8`) |
//! | `3` | `rank`: reduced subspace rank `R` (`1..=128`) |
//! | `4` | `k_nodes`: RBF node count `K` (`>= 1`) |
//! | `5` | `d_model`: residual width `D` (`>= 1`) |
//! | `6` | `cold_steps`: GN steps on a cold forward |
//! | `7` | `warm_steps`: GN steps on a warm forward |
//! | `8` | `has_sigma`: `1.0` if σ-field present, else `0.0` |
//! | `9` | `along`: per-layer slide |
//! | `10` | `onto`: per-layer collapse in `[0, 1]` |
//! | `11` | `norm_cap`: soft residual norm cap multiplier |
//! | `12` | `damping`: Levenberg-Marquardt damping |
//! | `13` | `off_mean_proj`: offset to `mean_proj` (`[R]`) |
//! | `14` | `off_basis_gram`: offset to `basis_gram = B Bᵀ` (`[R * R]`) |
//! | `15` | `off_node_params`: offset to `node_params` (`[K * m]`) |
//! | `16` | `off_rbf_weights`: offset to `rbf_weights` (`[K * R]`) |
//! | `17` | `off_poly_coeffs`: offset to `poly_coeffs` (`[(m + 1) * R]`) |
//! | `18` | `off_sigma_rbf`: offset to `sigma_rbf_weights` (`[K]`, or `0` if absent) |
//! | `19` | `off_sigma_poly`: offset to `sigma_poly_coeffs` (`[m + 1]`, or `0` if absent) |
//! | `20` | `off_read`: offset to `read` rows `P` (`[R * D]`, row-major) |
//! | `21` | `off_basis`: offset to `basis` rows `B` (`[R * D]`, row-major) |
//! | `22..24` | reserved (`0.0`) |
//! | `24..28` | `target[0..4]` (padded with `0.0`) |
//! | `28..32` | `origin[0..4]` (padded with `0.0`) |
//! | `32..40` | `coord_offset[0..8]` (padded with `0.0`) |
//! | `40..48` | `coord_scale[0..8]` (padded with `1.0`) |
//! | `48..64` | `box_axes[0..16]`: 4 axes × `[periodic (0/1), period, lo, hi]` |
//!
//! ## Variable-length payload (`64..`)
//!
//! Packed contiguously in header-offset order: `mean_proj`, `basis_gram`,
//! `node_params`, `rbf_weights`, `poly_coeffs`, optional `sigma_rbf_weights`
//! and `sigma_poly_coeffs`, `read`, `basis`.

use crate::error::{CoreError, ErrorKind, Result};
use crate::fit::domain::Domain;
use crate::program;

/// WGSL source for the per-row curved manifold kernel.
pub const CURVED_WGSL: &str = include_str!("../wgsl/curved.wgsl");

/// Compute entry point in [`CURVED_WGSL`].
pub const CURVED_ENTRY_POINT: &str = "main";

/// Fixed header length in `f32` elements.
pub const HEADER_LEN: usize = 64;

/// Maximum reduced subspace rank `R` supported by [`CURVED_WGSL`].
pub const MAX_RANK: usize = 128;

/// Maximum intrinsic dimension `n` supported by [`CURVED_WGSL`].
pub const MAX_INTRINSIC_DIM: usize = 4;

/// Maximum embedding dimension `m` supported by [`CURVED_WGSL`].
pub const MAX_EMBED_DIM: usize = 8;

/// Largest integer exactly representable in IEEE 754 `f32`.
const MAX_EXACT_F32_INT: usize = 1 << 24;

pub const DOMAIN_CUSTOM: u32 = 0;
pub const DOMAIN_BOX: u32 = 1;
pub const DOMAIN_SPHERE: u32 = 2;
pub const DOMAIN_KLEIN: u32 = 3;
pub const DOMAIN_PROJECTIVE: u32 = 4;

pub const H_DOMAIN_KIND: usize = 0;
pub const H_N: usize = 1;
pub const H_M: usize = 2;
pub const H_RANK: usize = 3;
pub const H_K_NODES: usize = 4;
pub const H_D_MODEL: usize = 5;
pub const H_COLD_STEPS: usize = 6;
pub const H_WARM_STEPS: usize = 7;
pub const H_HAS_SIGMA: usize = 8;
pub const H_ALONG: usize = 9;
pub const H_ONTO: usize = 10;
pub const H_NORM_CAP: usize = 11;
pub const H_DAMPING: usize = 12;
pub const H_OFF_MEAN_PROJ: usize = 13;
pub const H_OFF_BASIS_GRAM: usize = 14;
pub const H_OFF_NODE_PARAMS: usize = 15;
pub const H_OFF_RBF_WEIGHTS: usize = 16;
pub const H_OFF_POLY_COEFFS: usize = 17;
pub const H_OFF_SIGMA_RBF: usize = 18;
pub const H_OFF_SIGMA_POLY: usize = 19;
pub const H_OFF_READ: usize = 20;
pub const H_OFF_BASIS: usize = 21;
pub const H_TARGET: usize = 24;
pub const H_ORIGIN: usize = 28;
pub const H_COORD_OFFSET: usize = 32;
pub const H_COORD_SCALE: usize = 40;
pub const H_BOX_AXES: usize = 48;

/// A packed curved steering kernel ready to be wrapped into a melatonin
/// `CustomWgsl` action (`PerRow` dispatch + `state_len`-float `StateBank` slot).
#[derive(Clone, Debug, PartialEq)]
pub struct CurvedKernel {
    pub source: &'static str,
    pub entry_point: &'static str,
    pub params: Vec<f32>,
    pub state_len: usize,
    /// The action's uniform scalars (`HookContext.u0..`): `u0` is the
    /// number of 4-row tiles the reduction loop runs, `ceil(rank / 4)`,
    /// uniform so the loop's barriers stay in uniform control flow.
    pub uniforms: Vec<u32>,
}

fn value_err(msg: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::Value, msg)
}

fn dot_f64(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum::<f64>() as f32
}

/// Pack a lowered [`program::Curved`] write into [`CurvedKernel`].
pub fn pack_curved(op: &program::Curved) -> Result<CurvedKernel> {
    let n = op.domain.intrinsic_dim();
    let m = op.domain.embed_dim();
    if n == 0 || n > MAX_INTRINSIC_DIM {
        return Err(value_err(format!(
            "curved WGSL supports intrinsic dim 1..={MAX_INTRINSIC_DIM}, got {n}"
        )));
    }
    if m == 0 || m > MAX_EMBED_DIM {
        return Err(value_err(format!(
            "curved WGSL supports embed dim 1..={MAX_EMBED_DIM}, got {m}"
        )));
    }

    let basis = &op.frame.basis.0;
    let read = &op.frame.read.0;
    let rank = basis.rows;
    let d_model = basis.cols;
    if rank == 0 || rank > MAX_RANK {
        return Err(value_err(format!(
            "curved WGSL supports rank 1..={MAX_RANK}, got {rank}"
        )));
    }
    if d_model == 0 {
        return Err(value_err("curved frame d_model must be >= 1"));
    }
    if op.frame.mean.len() != d_model {
        return Err(value_err(format!(
            "curved frame mean len {} != d_model {d_model}",
            op.frame.mean.len()
        )));
    }
    if basis.data.len() != rank * d_model {
        return Err(value_err(format!(
            "curved basis data len {} != {rank} * {d_model}",
            basis.data.len()
        )));
    }
    if read.rows != rank || read.cols != d_model || read.data.len() != rank * d_model {
        return Err(value_err(format!(
            "curved read shape ({}, {}) / len {} != ({rank}, {d_model})",
            read.rows,
            read.cols,
            read.data.len()
        )));
    }

    let s = &op.surface;
    let k_nodes = s.node_params.rows;
    if k_nodes == 0 {
        return Err(value_err("curved surface must have at least one node"));
    }
    if s.node_params.cols != m || s.node_params.data.len() != k_nodes * m {
        return Err(value_err(format!(
            "curved node_params shape ({}, {}) != ({k_nodes}, {m})",
            s.node_params.rows, s.node_params.cols
        )));
    }
    if s.rbf_weights.rows != k_nodes
        || s.rbf_weights.cols != rank
        || s.rbf_weights.data.len() != k_nodes * rank
    {
        return Err(value_err(format!(
            "curved rbf_weights shape ({}, {}) != ({k_nodes}, {rank})",
            s.rbf_weights.rows, s.rbf_weights.cols
        )));
    }
    if s.poly_coeffs.rows != m + 1
        || s.poly_coeffs.cols != rank
        || s.poly_coeffs.data.len() != (m + 1) * rank
    {
        return Err(value_err(format!(
            "curved poly_coeffs shape ({}, {}) != ({}, {rank})",
            s.poly_coeffs.rows,
            s.poly_coeffs.cols,
            m + 1
        )));
    }
    if s.coord_offset.len() != m || s.coord_scale.len() != m {
        return Err(value_err(format!(
            "curved coord_offset/coord_scale len ({}, {}) != m ({m})",
            s.coord_offset.len(),
            s.coord_scale.len()
        )));
    }
    if op.target.len() != n || op.origin.len() != n {
        return Err(value_err(format!(
            "curved target/origin len ({}, {}) != n ({n})",
            op.target.len(),
            op.origin.len()
        )));
    }
    if let Some((sr, sp)) = &s.sigma {
        if sr.rows != k_nodes || sr.cols != 1 || sr.data.len() != k_nodes {
            return Err(value_err(format!(
                "curved sigma_rbf_weights shape ({}, {}) != ({k_nodes}, 1)",
                sr.rows, sr.cols
            )));
        }
        if sp.rows != m + 1 || sp.cols != 1 || sp.data.len() != m + 1 {
            return Err(value_err(format!(
                "curved sigma_poly_coeffs shape ({}, {}) != ({}, 1)",
                sp.rows,
                sp.cols,
                m + 1
            )));
        }
    }

    let domain_kind = match &op.domain {
        Domain::Custom { .. } => DOMAIN_CUSTOM,
        Domain::Box(_) => DOMAIN_BOX,
        Domain::Sphere(_) => DOMAIN_SPHERE,
        Domain::Klein => DOMAIN_KLEIN,
        Domain::Projective => DOMAIN_PROJECTIVE,
    };

    let sigma_len = if s.sigma.is_some() {
        k_nodes + (m + 1)
    } else {
        0
    };
    let total_len = HEADER_LEN
        + rank
        + rank * rank
        + k_nodes * m
        + k_nodes * rank
        + (m + 1) * rank
        + sigma_len
        + 2 * rank * d_model;
    if total_len > MAX_EXACT_F32_INT {
        return Err(value_err(format!(
            "curved params length {total_len} exceeds exact f32 integer range ({MAX_EXACT_F32_INT})"
        )));
    }

    let mut params = Vec::with_capacity(total_len);
    params.resize(HEADER_LEN, 0.0);

    // Precompute reduced-space constants in f64, stored as f32.
    let off_mean_proj = params.len();
    for r in 0..rank {
        params.push(dot_f64(&op.frame.mean, read.row(r)));
    }

    let off_basis_gram = params.len();
    for i in 0..rank {
        let bi = basis.row(i);
        for j in 0..rank {
            params.push(dot_f64(bi, basis.row(j)));
        }
    }

    let off_node_params = params.len();
    params.extend_from_slice(&s.node_params.data);

    let off_rbf_weights = params.len();
    params.extend_from_slice(&s.rbf_weights.data);

    let off_poly_coeffs = params.len();
    params.extend_from_slice(&s.poly_coeffs.data);

    let (has_sigma, off_sigma_rbf, off_sigma_poly) = match &s.sigma {
        Some((sr, sp)) => {
            let off_sr = params.len();
            params.extend_from_slice(&sr.data);
            let off_sp = params.len();
            params.extend_from_slice(&sp.data);
            (1.0_f32, off_sr, off_sp)
        }
        None => (0.0_f32, 0, 0),
    };

    let off_read = params.len();
    params.extend_from_slice(&read.data);

    let off_basis = params.len();
    params.extend_from_slice(&basis.data);

    debug_assert_eq!(params.len(), total_len);

    // Fill fixed header.
    params[H_DOMAIN_KIND] = domain_kind as f32;
    params[H_N] = n as f32;
    params[H_M] = m as f32;
    params[H_RANK] = rank as f32;
    params[H_K_NODES] = k_nodes as f32;
    params[H_D_MODEL] = d_model as f32;
    params[H_COLD_STEPS] = f32::from(op.cold_steps);
    params[H_WARM_STEPS] = f32::from(op.warm_steps);
    params[H_HAS_SIGMA] = has_sigma;
    params[H_ALONG] = op.along;
    params[H_ONTO] = op.onto;
    params[H_NORM_CAP] = op.norm_cap;
    params[H_DAMPING] = op.damping;
    params[H_OFF_MEAN_PROJ] = off_mean_proj as f32;
    params[H_OFF_BASIS_GRAM] = off_basis_gram as f32;
    params[H_OFF_NODE_PARAMS] = off_node_params as f32;
    params[H_OFF_RBF_WEIGHTS] = off_rbf_weights as f32;
    params[H_OFF_POLY_COEFFS] = off_poly_coeffs as f32;
    params[H_OFF_SIGMA_RBF] = off_sigma_rbf as f32;
    params[H_OFF_SIGMA_POLY] = off_sigma_poly as f32;
    params[H_OFF_READ] = off_read as f32;
    params[H_OFF_BASIS] = off_basis as f32;

    for (i, &val) in op.target.iter().enumerate() {
        params[H_TARGET + i] = val;
    }
    for (i, &val) in op.origin.iter().enumerate() {
        params[H_ORIGIN + i] = val;
    }
    for (j, &val) in s.coord_offset.iter().enumerate() {
        params[H_COORD_OFFSET + j] = val;
    }
    // Pad unused coord_scale slots with 1.0 so no division by zero occurs.
    for j in 0..MAX_EMBED_DIM {
        params[H_COORD_SCALE + j] = s.coord_scale.get(j).copied().unwrap_or(1.0);
    }
    if let Domain::Box(axes) = &op.domain {
        for (i, axis) in axes.iter().enumerate() {
            let base = H_BOX_AXES + i * 4;
            params[base] = if axis.periodic { 1.0 } else { 0.0 };
            params[base + 1] = axis.period as f32;
            params[base + 2] = axis.lo as f32;
            params[base + 3] = axis.hi as f32;
        }
    }

    Ok(CurvedKernel {
        source: CURVED_WGSL,
        entry_point: CURVED_ENTRY_POINT,
        params,
        state_len: n + 1,
        uniforms: vec![rank.div_ceil(4) as u32],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::domain::BoxAxis;
    use crate::program::{Curved, Frame, ReadRows, Rows, Surface, WriteRows};

    fn sample_curved(
        domain: Domain,
        rank: usize,
        k_nodes: usize,
        d_model: usize,
        with_sigma: bool,
    ) -> Curved {
        let n = domain.intrinsic_dim();
        let m = domain.embed_dim();
        let mean: Vec<f32> = (0..d_model).map(|i| 0.1 * (i as f32 + 1.0)).collect();
        let basis_data: Vec<f32> = (0..rank * d_model)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
            .collect();
        let read_data: Vec<f32> = (0..rank * d_model)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.07)
            .collect();
        let node_params = Rows {
            rows: k_nodes,
            cols: m,
            data: (0..k_nodes * m).map(|i| (i as f32) * 0.13 - 0.5).collect(),
        };
        let rbf_weights = Rows {
            rows: k_nodes,
            cols: rank,
            data: (0..k_nodes * rank)
                .map(|i| (i as f32) * 0.03 - 0.2)
                .collect(),
        };
        let poly_coeffs = Rows {
            rows: m + 1,
            cols: rank,
            data: (0..(m + 1) * rank)
                .map(|i| (i as f32) * 0.02 + 0.1)
                .collect(),
        };
        let sigma = if with_sigma {
            Some((
                Rows {
                    rows: k_nodes,
                    cols: 1,
                    data: (0..k_nodes).map(|i| 0.01 * i as f32).collect(),
                },
                Rows {
                    rows: m + 1,
                    cols: 1,
                    data: (0..m + 1).map(|i| -0.5 + 0.05 * i as f32).collect(),
                },
            ))
        } else {
            None
        };
        Curved {
            control: 0,
            name: "test".into(),
            frame: Frame {
                mean,
                basis: WriteRows(Rows {
                    rows: rank,
                    cols: d_model,
                    data: basis_data,
                }),
                read: ReadRows(Rows {
                    rows: rank,
                    cols: d_model,
                    data: read_data,
                }),
            },
            surface: Surface {
                node_params,
                rbf_weights,
                poly_coeffs,
                coord_offset: (0..m).map(|j| 0.25 * j as f32).collect(),
                coord_scale: (0..m).map(|j| 1.5 + 0.1 * j as f32).collect(),
                sigma,
            },
            domain,
            target: (0..n).map(|i| 0.4 + 0.2 * i as f32).collect(),
            origin: (0..n).map(|i| 0.1 + 0.15 * i as f32).collect(),
            along: 0.65,
            onto: 0.35,
            norm_cap: 3.0,
            damping: 1e-3,
            foot: 0,
            cold_steps: 4,
            warm_steps: 1,
        }
    }

    #[test]
    fn wgsl_validates_with_naga() {
        let module = naga::front::wgsl::parse_str(CURVED_WGSL)
            .expect("curved.wgsl must parse cleanly with naga");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        let _info = validator
            .validate(&module)
            .expect("curved.wgsl must pass full naga validation (incl. uniformity)");

        let ep = module
            .entry_points
            .iter()
            .find(|e| e.name == CURVED_ENTRY_POINT)
            .expect("main entry point must exist");
        assert_eq!(ep.stage, naga::ShaderStage::Compute);
        assert_eq!(ep.workgroup_size, [128, 1, 1]);

        let mut bindings: Vec<u32> = module
            .global_variables
            .iter()
            .filter_map(|(_, gv)| gv.binding.as_ref())
            .map(|rb| {
                assert_eq!(rb.group, 0);
                rb.binding
            })
            .collect();
        bindings.sort_unstable();
        assert_eq!(bindings, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn pack_layout_offsets_and_round_trip_all_domains() {
        let domains = [
            (Domain::custom(1), DOMAIN_CUSTOM, false),
            (Domain::custom(4), DOMAIN_CUSTOM, true),
            (
                Domain::Box(vec![
                    BoxAxis {
                        name: "u".into(),
                        periodic: true,
                        period: 12.0,
                        lo: 0.0,
                        hi: 12.0,
                    },
                    BoxAxis {
                        name: "v".into(),
                        periodic: false,
                        period: 1.0,
                        lo: -2.0,
                        hi: 3.0,
                    },
                ]),
                DOMAIN_BOX,
                true,
            ),
            (Domain::Sphere(1), DOMAIN_SPHERE, false),
            (Domain::Sphere(3), DOMAIN_SPHERE, true),
            (Domain::Sphere(4), DOMAIN_SPHERE, false),
            (Domain::Klein, DOMAIN_KLEIN, true),
            (Domain::Projective, DOMAIN_PROJECTIVE, true),
        ];

        for (domain, expected_tag, with_sigma) in domains {
            let rank = 5;
            let k_nodes = 7;
            let d_model = 16;
            let n = domain.intrinsic_dim();
            let m = domain.embed_dim();
            let op = sample_curved(domain.clone(), rank, k_nodes, d_model, with_sigma);
            let packed = pack_curved(&op).expect("pack_curved must succeed");

            assert_eq!(packed.source, CURVED_WGSL);
            assert_eq!(packed.entry_point, CURVED_ENTRY_POINT);
            assert_eq!(packed.state_len, n + 1);
            assert_eq!(packed.uniforms, vec![rank.div_ceil(4) as u32]);

            let p = &packed.params;
            assert_eq!(p[H_DOMAIN_KIND] as u32, expected_tag);
            assert_eq!(p[H_N] as usize, n);
            assert_eq!(p[H_M] as usize, m);
            assert_eq!(p[H_RANK] as usize, rank);
            assert_eq!(p[H_K_NODES] as usize, k_nodes);
            assert_eq!(p[H_D_MODEL] as usize, d_model);
            assert_eq!(p[H_COLD_STEPS] as u8, 4);
            assert_eq!(p[H_WARM_STEPS] as u8, 1);
            assert_eq!(p[H_HAS_SIGMA], if with_sigma { 1.0 } else { 0.0 });
            assert_eq!(p[H_ALONG], op.along);
            assert_eq!(p[H_ONTO], op.onto);
            assert_eq!(p[H_NORM_CAP], op.norm_cap);
            assert_eq!(p[H_DAMPING], op.damping);

            let expected_mp = HEADER_LEN;
            let expected_gram = expected_mp + rank;
            let expected_np = expected_gram + rank * rank;
            let expected_rw = expected_np + k_nodes * m;
            let expected_pc = expected_rw + k_nodes * rank;
            let expected_sr = if with_sigma {
                expected_pc + (m + 1) * rank
            } else {
                0
            };
            let expected_sp = if with_sigma { expected_sr + k_nodes } else { 0 };
            let expected_read = if with_sigma {
                expected_sp + (m + 1)
            } else {
                expected_pc + (m + 1) * rank
            };
            let expected_basis = expected_read + rank * d_model;
            let expected_total = expected_basis + rank * d_model;

            assert_eq!(p[H_OFF_MEAN_PROJ] as usize, expected_mp);
            assert_eq!(p[H_OFF_BASIS_GRAM] as usize, expected_gram);
            assert_eq!(p[H_OFF_NODE_PARAMS] as usize, expected_np);
            assert_eq!(p[H_OFF_RBF_WEIGHTS] as usize, expected_rw);
            assert_eq!(p[H_OFF_POLY_COEFFS] as usize, expected_pc);
            assert_eq!(p[H_OFF_SIGMA_RBF] as usize, expected_sr);
            assert_eq!(p[H_OFF_SIGMA_POLY] as usize, expected_sp);
            assert_eq!(p[H_OFF_READ] as usize, expected_read);
            assert_eq!(p[H_OFF_BASIS] as usize, expected_basis);
            assert_eq!(p.len(), expected_total);

            // Round-trip key header vectors and payload values.
            assert_eq!(&p[H_TARGET..H_TARGET + n], op.target.as_slice());
            assert_eq!(&p[H_ORIGIN..H_ORIGIN + n], op.origin.as_slice());
            assert_eq!(
                &p[H_COORD_OFFSET..H_COORD_OFFSET + m],
                op.surface.coord_offset.as_slice()
            );
            assert_eq!(
                &p[H_COORD_SCALE..H_COORD_SCALE + m],
                op.surface.coord_scale.as_slice()
            );
            for j in m..MAX_EMBED_DIM {
                assert_eq!(p[H_COORD_SCALE + j], 1.0);
            }

            if let Domain::Box(axes) = &domain {
                for (i, ax) in axes.iter().enumerate() {
                    let base = H_BOX_AXES + i * 4;
                    assert_eq!(p[base], if ax.periodic { 1.0 } else { 0.0 });
                    assert_eq!(p[base + 1], ax.period as f32);
                    assert_eq!(p[base + 2], ax.lo as f32);
                    assert_eq!(p[base + 3], ax.hi as f32);
                }
            }

            // Verify precomputed mean_proj and basis_gram entries.
            let expected_mp0 = dot_f64(&op.frame.mean, op.frame.read.0.row(0));
            assert_eq!(p[expected_mp], expected_mp0);
            let expected_g12 = dot_f64(op.frame.basis.0.row(1), op.frame.basis.0.row(2));
            assert_eq!(p[expected_gram + rank + 2], expected_g12);

            // Verify surface and frame slices round-trip verbatim.
            assert_eq!(
                &p[expected_np..expected_np + k_nodes * m],
                op.surface.node_params.data.as_slice()
            );
            assert_eq!(
                &p[expected_rw..expected_rw + k_nodes * rank],
                op.surface.rbf_weights.data.as_slice()
            );
            assert_eq!(
                &p[expected_pc..expected_pc + (m + 1) * rank],
                op.surface.poly_coeffs.data.as_slice()
            );
            if let Some((sr, sp)) = &op.surface.sigma {
                assert_eq!(&p[expected_sr..expected_sr + k_nodes], sr.data.as_slice());
                assert_eq!(&p[expected_sp..expected_sp + m + 1], sp.data.as_slice());
            }
            assert_eq!(
                &p[expected_read..expected_read + rank * d_model],
                op.frame.read.0.data.as_slice()
            );
            assert_eq!(
                &p[expected_basis..expected_basis + rank * d_model],
                op.frame.basis.0.data.as_slice()
            );
        }
    }

    #[test]
    fn pack_curved_rejects_unsupported_dimensions() {
        let too_high_n = sample_curved(Domain::custom(5), 3, 6, 8, false);
        assert!(pack_curved(&too_high_n).is_err());

        let too_high_rank = sample_curved(Domain::custom(2), MAX_RANK + 1, 6, 8, false);
        assert!(pack_curved(&too_high_rank).is_err());

        let mut bad_mean = sample_curved(Domain::custom(2), 3, 6, 8, false);
        bad_mean.frame.mean.pop();
        assert!(pack_curved(&bad_mean).is_err());
    }
}
