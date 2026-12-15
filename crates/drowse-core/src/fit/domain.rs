//! Manifold domains: the `manifold.json` tagged union and the f64 domain
//! math the fit runs (embedding, its Jacobian in the foot solver's frame,
//! retraction, clamping).
//!
//! The torch runtime keeps its own copies of `embed`, `tangent_jacobian`
//! and `retract_position` for the per-token hot path; these serve the fit
//! (neutral origins, σ tangents, naturalness feet) and the browser.

use super::math;
use super::subspace::{Matrix, dot};
use crate::error::{CoreError, ErrorKind};
use crate::pyfmt::{float_repr, str_repr};

use std::f64::consts::PI;

fn domain_error(message: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::Value, message)
}

/// A JSON-shaped value as the hosts hand specs over: Python's `bool` and
/// `int` stay distinct, as the wire schema requires.
#[derive(Clone, Debug, PartialEq)]
pub enum SpecValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<SpecValue>),
    Dict(Vec<(String, SpecValue)>),
}

impl SpecValue {
    fn get(&self, key: &str) -> Option<&SpecValue> {
        match self {
            SpecValue::Dict(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn keys(&self) -> Vec<&str> {
        match self {
            SpecValue::Dict(items) => items.iter().map(|(k, _)| k.as_str()).collect(),
            _ => Vec::new(),
        }
    }

    fn has_keys(&self, expected: &[&str]) -> bool {
        let mut keys = self.keys();
        keys.sort_unstable();
        let mut want = expected.to_vec();
        want.sort_unstable();
        keys == want
    }

    fn keys_within(&self, allowed: &[&str]) -> bool {
        self.keys().iter().all(|k| allowed.contains(k))
    }

    /// A finite number (not a bool).
    fn number(&self) -> Option<f64> {
        match self {
            SpecValue::Int(v) => Some(*v as f64),
            SpecValue::Float(v) if v.is_finite() => Some(*v),
            _ => None,
        }
    }

    /// Python's `repr` of the value.
    pub fn repr(&self) -> String {
        match self {
            SpecValue::Null => "None".into(),
            SpecValue::Bool(b) => if *b { "True" } else { "False" }.into(),
            SpecValue::Int(v) => v.to_string(),
            SpecValue::Float(v) => float_repr(*v),
            SpecValue::Str(s) => str_repr(s),
            SpecValue::List(items) => format!(
                "[{}]",
                items
                    .iter()
                    .map(SpecValue::repr)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            SpecValue::Dict(items) => format!(
                "{{{}}}",
                items
                    .iter()
                    .map(|(k, v)| format!("{}: {}", str_repr(k), v.repr()))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

/// One axis of a box domain: open on `[lo, hi]`, or a circle of `period`.
#[derive(Clone, Debug, PartialEq)]
pub struct BoxAxis {
    pub name: String,
    pub periodic: bool,
    pub period: f64,
    pub lo: f64,
    pub hi: f64,
}

/// A validated domain.
#[derive(Clone, Debug, PartialEq)]
pub enum Domain {
    /// Open and periodic axes: a box, a torus or a cylinder.
    Box(Vec<BoxAxis>),
    /// `S^n` in hyperspherical angles, embedded as unit vectors in `R^(n+1)`.
    Sphere(usize),
    /// The flat Klein quotient, embedded in `R⁴`.
    Klein,
    /// `RP²` through the Veronese embedding in `R⁵`.
    Projective,
    /// Authoring coordinates are the embedding (`m` of them), with
    /// optional recorded bounds.
    Custom {
        embed_dim: usize,
        bounds: Option<Vec<(f64, f64)>>,
    },
}

/// Validate the exact persisted tagged-union shape (`validate_domain_spec`).
pub fn validate_domain_spec(spec: &SpecValue) -> crate::Result<Domain> {
    if !matches!(spec, SpecValue::Dict(_)) {
        return Err(domain_error("manifold domain must be an object"));
    }
    let kind = spec.get("type");
    match kind {
        Some(SpecValue::Str(k)) if k == "box" => {
            let axes = match spec.get("axes") {
                Some(SpecValue::List(axes))
                    if spec.has_keys(&["type", "axes"]) && !axes.is_empty() =>
                {
                    axes
                }
                _ => {
                    return Err(domain_error(
                        "box domain requires exactly type + non-empty axes",
                    ));
                }
            };
            let mut out = Vec::with_capacity(axes.len());
            for (index, axis) in axes.iter().enumerate() {
                if !matches!(axis, SpecValue::Dict(_))
                    || !axis.has_keys(&["name", "periodic", "period", "lo", "hi"])
                {
                    return Err(domain_error(format!(
                        "box axis {index} has a non-current schema"
                    )));
                }
                let name = match axis.get("name") {
                    Some(SpecValue::Str(name)) if !name.is_empty() => name.clone(),
                    _ => {
                        return Err(domain_error(format!(
                            "box axis {index} name must be non-empty"
                        )));
                    }
                };
                let periodic = match axis.get("periodic") {
                    Some(SpecValue::Bool(b)) => *b,
                    _ => {
                        return Err(domain_error(format!(
                            "box axis {index} periodic must be bool"
                        )));
                    }
                };
                let mut values = [0.0; 3];
                for (slot, key) in ["period", "lo", "hi"].iter().enumerate() {
                    values[slot] = axis.get(key).and_then(SpecValue::number).ok_or_else(|| {
                        domain_error(format!("box axis {index} {key} must be finite"))
                    })?;
                }
                let [period, lo, hi] = values;
                if period <= 0.0 || hi <= lo {
                    return Err(domain_error(format!(
                        "box axis {index} has invalid bounds/period"
                    )));
                }
                out.push(BoxAxis {
                    name,
                    periodic,
                    period,
                    lo,
                    hi,
                });
            }
            Ok(Domain::Box(out))
        }
        Some(SpecValue::Str(k)) if k == "sphere" => match spec.get("dim") {
            Some(SpecValue::Int(dim)) if spec.has_keys(&["type", "dim"]) && *dim >= 1 => {
                Ok(Domain::Sphere(*dim as usize))
            }
            _ => Err(domain_error(
                "sphere domain requires exactly type + positive integer dim",
            )),
        },
        Some(SpecValue::Str(k)) if k == "klein" => {
            if spec.has_keys(&["type"]) {
                Ok(Domain::Klein)
            } else {
                Err(domain_error("Klein bottle domain requires exactly type"))
            }
        }
        Some(SpecValue::Str(k)) if k == "projective" => match spec.get("dim") {
            Some(SpecValue::Int(2)) if spec.has_keys(&["type", "dim"]) => Ok(Domain::Projective),
            _ => Err(domain_error(
                "projective plane domain requires exactly type + dim=2",
            )),
        },
        Some(SpecValue::Str(k)) if k == "custom" => {
            if !spec.has_keys(&["type", "embed_dim", "bounds"]) {
                return Err(domain_error(
                    "custom domain requires exactly type, embed_dim, bounds",
                ));
            }
            let dim = match spec.get("embed_dim") {
                Some(SpecValue::Int(dim)) if *dim >= 1 => *dim as usize,
                _ => {
                    return Err(domain_error(
                        "custom domain embed_dim must be a positive integer",
                    ));
                }
            };
            let bounds_error = || {
                domain_error(
                    "custom domain bounds must be null or one finite [lo, hi] pair per dimension",
                )
            };
            let bounds = match spec.get("bounds") {
                Some(SpecValue::Null) => None,
                Some(SpecValue::List(rows)) if rows.len() == dim => {
                    let mut out = Vec::with_capacity(dim);
                    for row in rows {
                        let SpecValue::List(pair) = row else {
                            return Err(bounds_error());
                        };
                        if pair.len() != 2 {
                            return Err(bounds_error());
                        }
                        let lo = pair[0].number().ok_or_else(bounds_error)?;
                        let hi = pair[1].number().ok_or_else(bounds_error)?;
                        if hi <= lo {
                            return Err(bounds_error());
                        }
                        out.push((lo, hi));
                    }
                    Some(out)
                }
                _ => return Err(bounds_error()),
            };
            Ok(Domain::Custom {
                embed_dim: dim,
                bounds,
            })
        }
        other => Err(domain_error(format!(
            "unknown manifold domain type {}",
            other.map_or_else(|| "None".to_string(), SpecValue::repr)
        ))),
    }
}

/// Fill ergonomic authoring input into the exact persisted union, then
/// validate it (`normalize_domain_spec`).
pub fn normalize_domain_spec(spec: &SpecValue) -> crate::Result<SpecValue> {
    if !matches!(spec, SpecValue::Dict(_)) {
        return Err(domain_error("manifold domain must be an object"));
    }
    let kind = spec.get("type");
    let normalized = match (kind, spec.get("axes")) {
        (Some(SpecValue::Str(k)), Some(SpecValue::List(axes)))
            if k == "box" && spec.has_keys(&["type", "axes"]) =>
        {
            let filled = axes
                .iter()
                .enumerate()
                .filter(|(_, axis)| matches!(axis, SpecValue::Dict(_)))
                .map(|(index, axis)| {
                    let pick =
                        |key: &str, default: SpecValue| axis.get(key).cloned().unwrap_or(default);
                    SpecValue::Dict(vec![
                        (
                            "name".into(),
                            pick("name", SpecValue::Str(format!("axis{index}"))),
                        ),
                        ("periodic".into(), pick("periodic", SpecValue::Bool(false))),
                        ("period".into(), pick("period", SpecValue::Float(1.0))),
                        ("lo".into(), pick("lo", SpecValue::Float(0.0))),
                        ("hi".into(), pick("hi", SpecValue::Float(1.0))),
                    ])
                })
                .collect();
            SpecValue::Dict(vec![
                ("type".into(), SpecValue::Str("box".into())),
                ("axes".into(), SpecValue::List(filled)),
            ])
        }
        (Some(SpecValue::Str(k)), _)
            if k == "custom" && spec.keys_within(&["type", "embed_dim", "bounds"]) =>
        {
            let SpecValue::Dict(items) = spec else {
                unreachable!()
            };
            let mut items = items.clone();
            if !items.iter().any(|(key, _)| key == "bounds") {
                items.push(("bounds".into(), SpecValue::Null));
            }
            SpecValue::Dict(items)
        }
        _ => spec.clone(),
    };
    validate_domain_spec(&normalized)?;
    Ok(normalized)
}

impl Domain {
    /// The persisted spec (`to_spec`).
    pub fn to_spec(&self) -> SpecValue {
        let s = |v: &str| SpecValue::Str(v.into());
        match self {
            Domain::Box(axes) => SpecValue::Dict(vec![
                ("type".into(), s("box")),
                (
                    "axes".into(),
                    SpecValue::List(
                        axes.iter()
                            .map(|a| {
                                SpecValue::Dict(vec![
                                    ("name".into(), s(&a.name)),
                                    ("periodic".into(), SpecValue::Bool(a.periodic)),
                                    ("period".into(), SpecValue::Float(a.period)),
                                    ("lo".into(), SpecValue::Float(a.lo)),
                                    ("hi".into(), SpecValue::Float(a.hi)),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ]),
            Domain::Sphere(dim) => SpecValue::Dict(vec![
                ("type".into(), s("sphere")),
                ("dim".into(), SpecValue::Int(*dim as i64)),
            ]),
            Domain::Klein => SpecValue::Dict(vec![("type".into(), s("klein"))]),
            Domain::Projective => SpecValue::Dict(vec![
                ("type".into(), s("projective")),
                ("dim".into(), SpecValue::Int(2)),
            ]),
            Domain::Custom { embed_dim, bounds } => SpecValue::Dict(vec![
                ("type".into(), s("custom")),
                ("embed_dim".into(), SpecValue::Int(*embed_dim as i64)),
                (
                    "bounds".into(),
                    match bounds {
                        None => SpecValue::Null,
                        Some(rows) => SpecValue::List(
                            rows.iter()
                                .map(|(lo, hi)| {
                                    SpecValue::List(vec![
                                        SpecValue::Float(*lo),
                                        SpecValue::Float(*hi),
                                    ])
                                })
                                .collect(),
                        ),
                    },
                ),
            ]),
        }
    }

    /// A torus of `dims` periodic angle axes `theta{i}` of period 2π (the
    /// periodic topology candidate's chart).
    pub fn torus(dims: usize) -> Self {
        Domain::Box(
            (0..dims)
                .map(|i| BoxAxis {
                    name: format!("theta{i}"),
                    periodic: true,
                    period: 2.0 * PI,
                    lo: 0.0,
                    hi: 1.0,
                })
                .collect(),
        )
    }

    pub fn custom(dims: usize) -> Self {
        Domain::Custom {
            embed_dim: dims,
            bounds: None,
        }
    }

    /// `n`, the authoring axes.
    pub fn intrinsic_dim(&self) -> usize {
        match self {
            Domain::Box(axes) => axes.len(),
            Domain::Sphere(n) => *n,
            Domain::Klein | Domain::Projective => 2,
            Domain::Custom { embed_dim, .. } => *embed_dim,
        }
    }

    /// `m`, the embedding's dimension.
    pub fn embed_dim(&self) -> usize {
        match self {
            Domain::Box(axes) => axes.iter().map(|a| if a.periodic { 2 } else { 1 }).sum(),
            Domain::Sphere(n) => n + 1,
            Domain::Klein => 4,
            Domain::Projective => 5,
            Domain::Custom { embed_dim, .. } => *embed_dim,
        }
    }

    /// Authoring coordinates (`n`) to embedded coordinates (`m`).
    pub fn embed(&self, p: &[f64]) -> Vec<f64> {
        match self {
            Domain::Box(axes) => {
                let mut out = Vec::with_capacity(self.embed_dim());
                for (axis, c) in axes.iter().zip(p) {
                    if axis.periodic {
                        let w = 2.0 * PI / axis.period;
                        out.push(math::cos(w * c));
                        out.push(math::sin(w * c));
                    } else {
                        out.push(*c);
                    }
                }
                out
            }
            Domain::Sphere(n) => sphere_embed(p, *n),
            Domain::Klein => {
                let (u, v) = (p[0], p[1]);
                let radius = 2.0 + math::cos(v);
                vec![
                    radius * math::cos(u),
                    radius * math::sin(u),
                    math::sin(v) * math::cos(u / 2.0),
                    math::sin(v) * math::sin(u / 2.0),
                ]
            }
            Domain::Projective => veronese(&sphere_embed(p, 2)),
            Domain::Custom { .. } => p.to_vec(),
        }
    }

    /// `d embed / d p` (`m × n`).
    pub fn embed_jacobian(&self, p: &[f64]) -> Matrix {
        let n = self.intrinsic_dim();
        let m = self.embed_dim();
        let mut jac = Matrix::zeros(m, n);
        match self {
            Domain::Box(axes) => {
                let mut out = 0;
                for (i, axis) in axes.iter().enumerate() {
                    if axis.periodic {
                        let w = 2.0 * PI / axis.period;
                        jac.data[out * n + i] = -w * math::sin(w * p[i]);
                        jac.data[(out + 1) * n + i] = w * math::cos(w * p[i]);
                        out += 2;
                    } else {
                        jac.data[out * n + i] = 1.0;
                        out += 1;
                    }
                }
            }
            Domain::Sphere(dim) => return sphere_jacobian(p, *dim),
            Domain::Klein => {
                let (u, v) = (p[0], p[1]);
                let radius = 2.0 + math::cos(v);
                let du = [
                    -radius * math::sin(u),
                    radius * math::cos(u),
                    -0.5 * math::sin(v) * math::sin(u / 2.0),
                    0.5 * math::sin(v) * math::cos(u / 2.0),
                ];
                let dv = [
                    -math::sin(v) * math::cos(u),
                    -math::sin(v) * math::sin(u),
                    math::cos(v) * math::cos(u / 2.0),
                    math::cos(v) * math::sin(u / 2.0),
                ];
                for row in 0..4 {
                    jac.data[row * 2] = du[row];
                    jac.data[row * 2 + 1] = dv[row];
                }
            }
            Domain::Projective => {
                return veronese_jacobian(&sphere_embed(p, 2)).mul(&sphere_jacobian(p, 2));
            }
            Domain::Custom { embed_dim, .. } => return Matrix::identity(*embed_dim),
        }
        jac
    }

    /// The embedding's derivative in the foot solver's local frame.
    pub fn tangent_jacobian(&self, p: &[f64]) -> Matrix {
        match self {
            Domain::Sphere(n) => sphere_tangent_frame(&sphere_embed(p, *n), *n),
            Domain::Projective => {
                let (vector, frame) = cover_frame(p);
                veronese_jacobian(&vector).mul(&frame)
            }
            _ => self.embed_jacobian(p),
        }
    }

    /// Apply a local-frame step and return authoring coordinates.
    pub fn retract(&self, p: &[f64], step: &[f64]) -> Vec<f64> {
        match self {
            Domain::Sphere(n) => {
                let vector = sphere_embed(p, *n);
                let frame = sphere_tangent_frame(&vector, *n);
                sphere_clamp(&sphere_retract_frame(&vector, &frame, step, *n), *n)
            }
            Domain::Projective => {
                let (vector, frame) = cover_frame(p);
                self.clamp(&sphere_retract_frame(&vector, &frame, step, 2))
            }
            _ => {
                let moved: Vec<f64> = p.iter().zip(step).map(|(a, b)| a + b).collect();
                self.clamp(&moved)
            }
        }
    }

    /// Clamp open axes, wrap periodic ones, canonicalize quotient charts.
    pub fn clamp(&self, p: &[f64]) -> Vec<f64> {
        match self {
            Domain::Box(axes) => axes
                .iter()
                .zip(p)
                .map(|(axis, c)| {
                    if axis.periodic {
                        remainder(*c, axis.period)
                    } else {
                        c.clamp(axis.lo, axis.hi)
                    }
                })
                .collect(),
            Domain::Sphere(n) => sphere_clamp(p, *n),
            Domain::Klein => {
                let (u, v) = (p[0], p[1]);
                let turns = (u / (2.0 * PI)).floor();
                let sign = 1.0 - 2.0 * remainder(turns, 2.0);
                vec![remainder(u, 2.0 * PI), remainder(sign * v, 2.0 * PI)]
            }
            Domain::Projective => {
                let vector = canonical(&sphere_embed(p, 2));
                sphere_clamp(&sphere_unembed(&vector, 2), 2)
            }
            Domain::Custom { .. } => p.to_vec(),
        }
    }
}

impl Domain {
    /// The `along` step: translate the foot `p` by the neutral→target offset,
    /// parallel-transported to `p` and scaled by `frac`, rather than sliding
    /// it onto `target` (the fixed offset keeps the per-token spread). Flat
    /// domains add `frac·(target − origin)`, periodic axes along the shorter
    /// arc; the sphere and `RP²` transport the log map; the Klein quotient
    /// flips the offset's `v` with the lift's orientation.
    pub fn translate_foot(&self, p: &[f64], origin: &[f64], target: &[f64], frac: f64) -> Vec<f64> {
        match self {
            Domain::Box(axes) => {
                let moved: Vec<f64> = axes
                    .iter()
                    .zip(p.iter().zip(origin.iter().zip(target)))
                    .map(|(axis, (p, (o, t)))| {
                        let mut delta = t - o;
                        if axis.periodic {
                            let half = axis.period / 2.0;
                            delta = remainder(delta + half, axis.period) - half;
                        }
                        p + frac * delta
                    })
                    .collect();
                self.clamp(&moved)
            }
            Domain::Custom { .. } => p
                .iter()
                .zip(origin.iter().zip(target))
                .map(|(p, (o, t))| p + frac * (t - o))
                .collect(),
            Domain::Sphere(n) => {
                let ep = sphere_embed(p, *n);
                let eo = sphere_embed(origin, *n);
                let et = sphere_embed(target, *n);
                let offset = sphere_transport(&sphere_log(&eo, &et), &eo, &ep);
                let scaled: Vec<f64> = offset.iter().map(|v| frac * v).collect();
                sphere_clamp(&sphere_unembed(&sphere_exp(&ep, &scaled), *n), *n)
            }
            Domain::Klein => {
                let (offset, _) = klein_lift(&self.clamp(origin), &self.clamp(target));
                let (_, sign) = klein_lift(&self.clamp(origin), &self.clamp(p));
                let base = self.clamp(p);
                self.clamp(&[
                    base[0] + frac * offset[0],
                    base[1] + frac * offset[1] * sign,
                ])
            }
            Domain::Projective => {
                let eo = canonical(&sphere_embed(origin, 2));
                let ep = nearest_antipode(&eo, &canonical(&sphere_embed(p, 2)));
                let et = nearest_antipode(&eo, &canonical(&sphere_embed(target, 2)));
                let offset = sphere_transport(&sphere_log(&eo, &et), &eo, &ep);
                let scaled: Vec<f64> = offset.iter().map(|v| frac * v).collect();
                self.clamp(&sphere_unembed(&sphere_exp(&ep, &scaled), 2))
            }
        }
    }

    /// Chordal distance between the embeddings of two clamped positions,
    /// the metric nearest-node lookups use.
    pub fn chordal_distance(&self, a: &[f64], b: &[f64]) -> f64 {
        let ea = self.embed(&self.clamp(a));
        let eb = self.embed(&self.clamp(b));
        ea.iter()
            .zip(&eb)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    }

    /// Whether points average in the embedding (a circle axis, a sphere,
    /// Klein or `RP²`) rather than in authoring coordinates.
    pub fn averages_embedded(&self) -> bool {
        match self {
            Domain::Box(axes) => axes.iter().any(|axis| axis.periodic),
            Domain::Sphere(_) | Domain::Klein | Domain::Projective => true,
            Domain::Custom { .. } => false,
        }
    }

    /// A point in the space [`Domain::averages_embedded`] names.
    pub fn mean_space(&self, p: &[f64]) -> Vec<f64> {
        if self.averages_embedded() {
            self.embed(p)
        } else {
            p.to_vec()
        }
    }

    /// A weighted mean of [`Domain::mean_space`] points back to authoring
    /// coordinates: the circular mean per periodic axis, the normalized
    /// direction on a sphere, the nearest point of Klein's embedding, `RP²`'s
    /// top eigenvector of the mean Veronese matrix. A mean too near the
    /// center to name a direction (or, on `RP²`, a degenerate top
    /// eigenvalue) falls back to `reference`.
    pub fn average(&self, mean: &[f64], reference: &[f64]) -> Vec<f64> {
        match self {
            Domain::Box(axes) if self.averages_embedded() => {
                let mut out = Vec::with_capacity(axes.len());
                let mut offset = 0;
                for (index, axis) in axes.iter().enumerate() {
                    if axis.periodic {
                        let (cosine, sine) = (mean[offset], mean[offset + 1]);
                        out.push(if math::hypot(sine, cosine) < 1e-6 {
                            reference[index]
                        } else {
                            remainder(
                                math::atan2(sine, cosine) * axis.period / (2.0 * PI),
                                axis.period,
                            )
                        });
                        offset += 2;
                    } else {
                        out.push(mean[offset]);
                        offset += 1;
                    }
                }
                out
            }
            Domain::Sphere(n) => {
                if dot(mean, mean).sqrt() < 1e-6 {
                    reference.to_vec()
                } else {
                    sphere_clamp(&sphere_unembed(mean, *n), *n)
                }
            }
            Domain::Klein => {
                let radius = math::hypot(mean[0], mean[1]);
                let u = remainder(math::atan2(mean[1], mean[0]), 2.0 * PI);
                let sine = mean[2] * math::cos(u / 2.0) + mean[3] * math::sin(u / 2.0);
                if radius < 1e-6 || math::hypot(sine, radius - 2.0) < 1e-6 {
                    return reference.to_vec();
                }
                self.clamp(&[u, math::atan2(sine, radius - 2.0)])
            }
            Domain::Projective => {
                let (a, b, c, d, e) = (mean[0], mean[1], mean[2], mean[3], mean[4]);
                let (r2, r6) = (2.0_f64.sqrt(), 6.0_f64.sqrt());
                let matrix = [
                    a / r2 + b / r6,
                    c / r2,
                    d / r2,
                    c / r2,
                    -a / r2 + b / r6,
                    e / r2,
                    d / r2,
                    e / r2,
                    -2.0 * b / r6,
                ];
                match super::linalg::symmetric_eigen(&matrix, 3) {
                    Ok((values, vectors)) if values[0] - values[1] >= 1e-6 => {
                        let top = [vectors[0], vectors[3], vectors[6]];
                        self.clamp(&sphere_unembed(&top, 2))
                    }
                    _ => reference.to_vec(),
                }
            }
            _ => mean.to_vec(),
        }
    }
}

/// The log map at unit vector `ea` toward `eb`, a tangent in `R^(n+1)`.
fn sphere_log(ea: &[f64], eb: &[f64]) -> Vec<f64> {
    let cosine = dot(ea, eb).clamp(-1.0, 1.0);
    let omega = math::acos(cosine);
    let u: Vec<f64> = eb.iter().zip(ea).map(|(b, a)| b - cosine * a).collect();
    let norm = dot(&u, &u).sqrt();
    if norm < 1e-9 {
        return vec![0.0; u.len()];
    }
    u.iter().map(|v| omega * v / norm).collect()
}

/// Parallel-transport tangent `v` at `ea` along the geodesic to `eb`.
fn sphere_transport(v: &[f64], ea: &[f64], eb: &[f64]) -> Vec<f64> {
    let c = dot(ea, eb);
    let coeff = dot(v, eb) / (1.0 + c).max(1e-9);
    v.iter()
        .zip(ea.iter().zip(eb))
        .map(|(v, (a, b))| v - coeff * (a + b))
        .collect()
}

/// `vector` or its antipode, whichever lies on `reference`'s side.
fn nearest_antipode(reference: &[f64], vector: &[f64]) -> Vec<f64> {
    let sign = if dot(reference, vector) < 0.0 {
        -1.0
    } else {
        1.0
    };
    vector.iter().map(|v| sign * v).collect()
}

/// The shortest lift from `a` to `b` on the flat Klein quotient (both
/// clamped): the `(du, dv)` delta and the orientation sign of the chosen
/// sheet. Candidates are tried at 0, −1 and +1 turns; the first minimum
/// wins.
fn klein_lift(a: &[f64], b: &[f64]) -> ([f64; 2], f64) {
    let tau = 2.0 * PI;
    let mut best = ([0.0, 0.0], 1.0);
    let mut best_d2 = f64::INFINITY;
    for turns in [0.0, -1.0, 1.0] {
        let sign = 1.0 - 2.0 * remainder(turns, 2.0);
        let du = b[0] + tau * turns - a[0];
        let dv = remainder(sign * b[1] - a[1] + PI, tau) - PI;
        let d2 = du * du + dv * dv;
        if d2 < best_d2 {
            best_d2 = d2;
            best = ([du, dv], sign);
        }
    }
    best
}

/// `a − b·floor(a/b)`, torch's `remainder` (the sign of the divisor).
pub fn remainder(a: f64, b: f64) -> f64 {
    a - b * (a / b).floor()
}

fn sphere_embed(p: &[f64], n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n + 1);
    let mut running = 1.0;
    for angle in p.iter().take(n) {
        out.push(running * math::cos(*angle));
        running *= math::sin(*angle);
    }
    out.push(running);
    out
}

fn sphere_jacobian(p: &[f64], n: usize) -> Matrix {
    let sins: Vec<f64> = p.iter().take(n).map(|a| math::sin(*a)).collect();
    let coss: Vec<f64> = p.iter().take(n).map(|a| math::cos(*a)).collect();
    let mut jac = Matrix::zeros(n + 1, n);
    for k in 0..=n {
        for l in 0..n {
            let value = if k < n {
                if l > k {
                    continue;
                }
                if l == k {
                    let prefix: f64 = sins[..k].iter().product();
                    -prefix * sins[k]
                } else {
                    let term: f64 = (0..k)
                        .map(|i| if i == l { coss[l] } else { sins[i] })
                        .product();
                    term * coss[k]
                }
            } else {
                (0..n)
                    .map(|i| if i == l { coss[l] } else { sins[i] })
                    .product()
            };
            jac.data[k * n + l] = value;
        }
    }
    jac
}

fn sphere_clamp(p: &[f64], n: usize) -> Vec<f64> {
    let mut out = p.to_vec();
    for value in out.iter_mut().take(n.saturating_sub(1)) {
        *value = value.clamp(0.0, PI);
    }
    out[n - 1] = remainder(p[n - 1], 2.0 * PI);
    out
}

fn sphere_unembed(e: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| {
            if k < n - 1 {
                let tail = dot(&e[k + 1..], &e[k + 1..]).sqrt();
                math::atan2(tail, e[k])
            } else {
                math::atan2(e[n], e[n - 1])
            }
        })
        .collect()
}

fn sphere_exp(ea: &[f64], v: &[f64]) -> Vec<f64> {
    let theta = dot(v, v).sqrt();
    if theta < 1e-9 {
        return ea.to_vec();
    }
    let (c, s) = (math::cos(theta), math::sin(theta));
    ea.iter()
        .zip(v)
        .map(|(a, t)| c * a + s * t / theta)
        .collect()
}

/// Orthonormal basis (`(n + 1) × n`, columns) of `T_e Sⁿ = e^⊥`, built via the
/// Householder reflector `H = I − β u uᵀ` with `k = argmax |eᵢ|` and
/// `u = e + sign(eₖ) bₖ` (dropping column `k`). Singularity-free everywhere on
/// `Sⁿ`, including the polar chart's north and south poles.
fn sphere_tangent_frame(e: &[f64], n: usize) -> Matrix {
    let m = n + 1;
    let mut k = 0;
    let mut best = e[0].abs();
    for (i, &val) in e.iter().enumerate().take(m).skip(1) {
        let a = val.abs();
        if a > best {
            best = a;
            k = i;
        }
    }
    let sign = if e[k] < 0.0 { -1.0 } else { 1.0 };
    let mut u = e[..m].to_vec();
    u[k] += sign;
    let beta = 2.0 / dot(&u, &u);
    let mut frame = Matrix::zeros(m, n);
    for col in 0..n {
        let j = if col >= k { col + 1 } else { col };
        let uj = u[j];
        for i in 0..m {
            let delta = if i == j { 1.0 } else { 0.0 };
            frame.data[i * n + col] = delta - beta * u[i] * uj;
        }
    }
    frame
}

/// Move along a tangent step in `frame` (`(n + 1) × n`) via `sphere_exp` and
/// return unclamped hyperspherical coordinates.
fn sphere_retract_frame(vector: &[f64], frame: &Matrix, step: &[f64], n: usize) -> Vec<f64> {
    let m = n + 1;
    let mut tangent = vec![0.0; m];
    for (i, slot) in tangent.iter_mut().enumerate() {
        *slot = dot(frame.row(i), step);
    }
    let moved = sphere_exp(vector, &tangent);
    sphere_unembed(&moved, n)
}

fn canonical(v: &[f64]) -> Vec<f64> {
    let mut pivot = 0;
    for (i, value) in v.iter().enumerate() {
        if value.abs() > v[pivot].abs() {
            pivot = i;
        }
    }
    let sign = if v[pivot] < 0.0 { -1.0 } else { 1.0 };
    v.iter().map(|value| sign * value).collect()
}

fn cross(a: &[f64], b: &[f64]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The canonical representative of `RP²` coordinates and an orthonormal
/// tangent frame (`3 × 2`, columns) at it.
fn cover_frame(p: &[f64]) -> (Vec<f64>, Matrix) {
    let vector = canonical(&sphere_embed(p, 2));
    let mut smallest = 0;
    for (i, value) in vector.iter().enumerate() {
        if value.abs() < vector[smallest].abs() {
            smallest = i;
        }
    }
    let mut axis = [0.0; 3];
    axis[smallest] = 1.0;
    let mut first = cross(&vector, &axis);
    let norm = dot(&first, &first).sqrt();
    for value in &mut first {
        *value /= norm;
    }
    let second = cross(&vector, &first);
    let mut frame = Matrix::zeros(3, 2);
    for row in 0..3 {
        frame.data[row * 2] = first[row];
        frame.data[row * 2 + 1] = second[row];
    }
    (vector, frame)
}

fn veronese(v: &[f64]) -> Vec<f64> {
    let (x, y, z) = (v[0], v[1], v[2]);
    let (r2, r6) = (2.0_f64.sqrt(), 6.0_f64.sqrt());
    vec![
        (x * x - y * y) / r2,
        (x * x + y * y - 2.0 * z * z) / r6,
        r2 * x * y,
        r2 * x * z,
        r2 * y * z,
    ]
}

fn veronese_jacobian(v: &[f64]) -> Matrix {
    let (x, y, z) = (v[0], v[1], v[2]);
    let (r2, r6) = (2.0_f64.sqrt(), 6.0_f64.sqrt());
    Matrix {
        rows: 5,
        cols: 3,
        data: vec![
            r2 * x,
            -r2 * y,
            0.0,
            2.0 * x / r6,
            2.0 * y / r6,
            -4.0 * z / r6,
            r2 * y,
            r2 * x,
            0.0,
            r2 * z,
            0.0,
            r2 * x,
            0.0,
            r2 * z,
            r2 * y,
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numeric_jacobian(domain: &Domain, p: &[f64]) -> Matrix {
        let n = p.len();
        let m = domain.embed_dim();
        let mut jac = Matrix::zeros(m, n);
        for i in 0..n {
            let mut hi = p.to_vec();
            let mut lo = p.to_vec();
            hi[i] += 1e-6;
            lo[i] -= 1e-6;
            let (a, b) = (domain.embed(&hi), domain.embed(&lo));
            for row in 0..m {
                jac.data[row * n + i] = (a[row] - b[row]) / 2e-6;
            }
        }
        jac
    }

    #[test]
    fn analytic_jacobians_match_finite_differences() {
        let domains = [
            (Domain::Sphere(3), vec![0.7, 1.1, 2.0]),
            (Domain::Klein, vec![0.9, 2.2]),
            (Domain::Projective, vec![0.8, 0.4]),
            (Domain::torus(2), vec![0.3, 5.0]),
        ];
        for (domain, p) in domains {
            let analytic = domain.embed_jacobian(&p);
            let numeric = numeric_jacobian(&domain, &p);
            for (a, b) in analytic.data.iter().zip(&numeric.data) {
                assert!((a - b).abs() < 1e-6, "{domain:?}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn sphere_tangent_frame_is_orthonormal_and_matches_retract_at_poles() {
        let points: [(usize, Vec<f64>); 7] = [
            (1, vec![0.0]),
            (1, vec![2.3]),
            (2, vec![0.0, 0.7]),
            (2, vec![PI, 0.7]),
            (2, vec![1.1, 2.4]),
            (3, vec![PI, 0.0, 1.3]),
            (4, vec![PI, 0.8, 0.0, 2.1]),
        ];
        for (n, p) in points {
            let domain = Domain::Sphere(n);
            let e = domain.embed(&p);
            let frame = domain.tangent_jacobian(&p);
            assert_eq!(frame.rows, n + 1);
            assert_eq!(frame.cols, n);
            // Fᵀ F = Iₙ and eᵀ F = 0.
            let ft_f = frame.transpose().mul(&frame);
            for i in 0..n {
                let col: Vec<f64> = (0..n + 1).map(|r| frame.at(r, i)).collect();
                assert!(
                    dot(&e, &col).abs() < 1e-12,
                    "S^{n} col {i} not orthogonal to e"
                );
                for j in 0..n {
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (ft_f.at(i, j) - want).abs() < 1e-12,
                        "S^{n} FᵀF[{i},{j}] = {}",
                        ft_f.at(i, j)
                    );
                }
            }
            // Directional derivative of embed(retract(p, step)) matches frame columns.
            for axis in 0..n {
                let mut pos_step = vec![0.0; n];
                let mut neg_step = vec![0.0; n];
                pos_step[axis] = 1e-6;
                neg_step[axis] = -1e-6;
                let hi = domain.embed(&domain.retract(&p, &pos_step));
                let lo = domain.embed(&domain.retract(&p, &neg_step));
                for row in 0..n + 1 {
                    let num = (hi[row] - lo[row]) / 2e-6;
                    assert!(
                        (frame.at(row, axis) - num).abs() < 1e-7,
                        "S^{n} pole/retract mismatch at ({row},{axis}): {} vs {num}",
                        frame.at(row, axis)
                    );
                }
            }
        }
    }

    #[test]
    fn spec_round_trips_and_rejects_bools() {
        let spec = SpecValue::Dict(vec![
            ("type".into(), SpecValue::Str("sphere".into())),
            ("dim".into(), SpecValue::Int(2)),
        ]);
        let domain = validate_domain_spec(&spec).unwrap();
        assert_eq!(domain.to_spec(), spec);
        let bad = SpecValue::Dict(vec![
            ("type".into(), SpecValue::Str("sphere".into())),
            ("dim".into(), SpecValue::Bool(true)),
        ]);
        assert!(validate_domain_spec(&bad).is_err());
    }
}
