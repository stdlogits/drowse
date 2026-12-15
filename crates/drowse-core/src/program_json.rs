//! A [`Program`] as bytes: a versioned JSON serialization that every
//! binding emits identically on every platform.
//!
//! [`Program::to_json`] writes one compact JSON object; [`Program::from_json`]
//! reads it back to an equal program, refusing any other version, an unknown
//! or missing key, and a program whose parts do not fit together (a write
//! naming a control or state slot the program lacks, rows whose widths
//! disagree with the model or the domain), so a decoded program is as safe to
//! execute as a composed one. drowse.ai's parity harness records programs
//! this way instead of replaying the composer.
//!
//! The bytes are stable: object keys come in a fixed order, layers ascend,
//! and nothing depends on a hash map or the host's float printing. Floats
//! are exact in both directions:
//!
//! - an `f32` array (rows, means, keeps, biases) is a base64 string (the
//!   standard alphabet, padded) of its little-endian bytes;
//! - an `f32` scalar (`along`, a sparse unit's `keep`) is written as the
//!   `f64` it widens to, so the shortest decimal that round-trips the `f64`
//!   is exactly the `f32` (`0.30000001192092896`, not `0.3`);
//! - an `f64` scalar (a gate threshold, a domain bound) is the shortest
//!   decimal that round-trips it, and the parser rounds correctly
//!   (serde_json's `float_roundtrip`).
//!
//! A scalar must be finite (JSON has no NaN). Every key is always present,
//! `null` where an optional part is absent. The domain is the
//! `manifold.json` tagged union. The version is [`PROGRAM_JSON_VERSION`],
//! beside the program's own `format` ([`PROGRAM_FORMAT`]).
//!
//! Writing goes through `Serialize` derives on a mirror of the layout;
//! reading walks a parsed [`Value`] by hand, since a derived reader for the
//! `kind`-tagged unions buffers through serde's `Content` and cost the wasm
//! build 130 KB more (DESIGN.md §3, the wasm size note).

use serde::Serialize;
use serde::ser::{self, Serializer};
use serde_json::{Map, Value};

use crate::error::{CoreError, ErrorKind, Result};
use crate::fit::domain::{Domain, SpecValue, validate_domain_spec};
use crate::ir::{Cmp, Control, ProbeGate};
use crate::program::{
    Ablate, Affine, Curved, DenseUnits, Frame, LayerOps, ModelShape, PROGRAM_FORMAT, Program,
    ReadRows, ResidualWrite, Rows, SitePoint, SparseExpert, SparseNeuron, SparseUnits, StateDecl,
    Surface, UnitWrite, WriteRows,
};
use crate::reads::{Channel, GateSource, ReadOp};

/// The serialization's version: `from_json` refuses any other. A change to
/// the JSON layout bumps it; a change to what a program is bumps
/// [`PROGRAM_FORMAT`] (and usually this too).
pub const PROGRAM_JSON_VERSION: u32 = 1;

fn invalid(message: impl Into<String>) -> CoreError {
    CoreError::new(
        ErrorKind::Request,
        format!("program JSON: {}", message.into()),
    )
}

// ------------------------------------------------------------------ base64 ---

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn encode_base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for (i, shift) in [18, 12, 6, 0].into_iter().enumerate() {
            if i <= chunk.len() {
                out.push(ALPHABET[((n >> shift) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Strict padded base64: the canonical encoding only (no whitespace, no
/// stray bits in the last symbol), so one byte string has one text.
fn decode_base64(text: &str) -> std::result::Result<Vec<u8>, &'static str> {
    let bytes = text.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err("base64 length is not a multiple of 4");
    }
    let value = |c: u8| -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some(u32::from(c - b'A')),
            b'a'..=b'z' => Some(u32::from(c - b'a') + 26),
            b'0'..=b'9' => Some(u32::from(c - b'0') + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let quads = bytes.len() / 4;
    for (index, quad) in bytes.chunks(4).enumerate() {
        let pad = quad.iter().rev().take_while(|c| **c == b'=').count();
        if pad > 2 || (pad > 0 && index + 1 != quads) {
            return Err("misplaced base64 padding");
        }
        let mut n = 0u32;
        for c in &quad[..4 - pad] {
            n = (n << 6) | value(*c).ok_or("a character outside base64")?;
        }
        n <<= 6 * pad as u32;
        let decoded = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
        let keep = 3 - pad;
        if decoded[keep..].iter().any(|b| *b != 0) {
            return Err("non-canonical base64 (stray bits before the padding)");
        }
        out.extend_from_slice(&decoded[..keep]);
    }
    Ok(out)
}

// ---------------------------------------------------------------- writing ---

/// An `f32` array as base64 of its little-endian bytes.
struct F32s<'a>(&'a [f32]);

impl Serialize for F32s<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let bytes: Vec<u8> = self.0.iter().flat_map(|v| v.to_le_bytes()).collect();
        serializer.serialize_str(&encode_base64(&bytes))
    }
}

/// A finite scalar, written as an `f64` (an `f32` widens exactly).
struct Num(f64);

impl Num {
    fn of32(value: f32) -> Self {
        Num(f64::from(value))
    }
}

impl Serialize for Num {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        if !self.0.is_finite() {
            return Err(ser::Error::custom(format!(
                "a scalar is {} (JSON holds only finite numbers)",
                self.0
            )));
        }
        serializer.serialize_f64(self.0)
    }
}

#[derive(Serialize)]
struct ProgramOut<'a> {
    program_json: u32,
    format: u32,
    shape: ShapeOut,
    controls: Vec<ControlOut<'a>>,
    gate_keys: &'a [String],
    layers: Vec<LayerOut<'a>>,
    state: Vec<StateOut>,
    reads: Vec<ReadOut<'a>>,
    gate_sources: Vec<GateSourceOut<'a>>,
}

#[derive(Serialize)]
struct ShapeOut {
    n_layers: u32,
    d_model: u32,
}

/// A control, as [`Control`]'s own JSON spells it, every key present.
#[derive(Serialize)]
struct ControlOut<'a> {
    prompt: bool,
    generated: bool,
    thinking: bool,
    response: bool,
    first_n: Option<u32>,
    after_n: Option<u32>,
    gate: Option<GateOut<'a>>,
}

#[derive(Serialize)]
struct GateOut<'a> {
    probe: &'a str,
    op: Cmp,
    threshold: Num,
}

#[derive(Serialize)]
struct LayerOut<'a> {
    layer: u32,
    residual: Vec<ResidualOut<'a>>,
    units: Vec<UnitOut<'a>>,
}

#[derive(Serialize)]
struct RowsOut<'a> {
    rows: usize,
    cols: usize,
    data: F32s<'a>,
}

#[derive(Serialize)]
struct FrameOut<'a> {
    mean: F32s<'a>,
    basis: RowsOut<'a>,
    read: RowsOut<'a>,
}

#[derive(Serialize)]
struct SigmaOut<'a> {
    rbf_weights: RowsOut<'a>,
    poly_coeffs: RowsOut<'a>,
}

#[derive(Serialize)]
struct SurfaceOut<'a> {
    node_params: RowsOut<'a>,
    rbf_weights: RowsOut<'a>,
    poly_coeffs: RowsOut<'a>,
    coord_offset: F32s<'a>,
    coord_scale: F32s<'a>,
    sigma: Option<SigmaOut<'a>>,
}

#[derive(Serialize)]
struct AxisOut<'a> {
    name: &'a str,
    periodic: bool,
    period: Num,
    lo: Num,
    hi: Num,
}

/// The `manifold.json` domain union.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum DomainOut<'a> {
    Box {
        axes: Vec<AxisOut<'a>>,
    },
    Sphere {
        dim: usize,
    },
    Klein,
    Projective {
        dim: u32,
    },
    Custom {
        embed_dim: usize,
        bounds: Option<Vec<(Num, Num)>>,
    },
}

#[derive(Serialize)]
struct CurvedOut<'a> {
    control: u32,
    name: &'a str,
    frame: FrameOut<'a>,
    surface: SurfaceOut<'a>,
    domain: DomainOut<'a>,
    target: F32s<'a>,
    origin: F32s<'a>,
    along: Num,
    onto: Num,
    norm_cap: Num,
    damping: Num,
    foot: u32,
    cold_steps: u8,
    warm_steps: u8,
}

#[derive(Serialize)]
struct AblateOut<'a> {
    read: RowsOut<'a>,
    write: RowsOut<'a>,
    scale: F32s<'a>,
    mean_proj: F32s<'a>,
}

#[derive(Serialize)]
struct AffineOut<'a> {
    control: u32,
    eff_along: Num,
    push: Option<F32s<'a>>,
    ablate: Option<AblateOut<'a>>,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ResidualOut<'a> {
    Curved(Box<CurvedOut<'a>>),
    Affine(AffineOut<'a>),
}

#[derive(Serialize)]
struct DenseOut<'a> {
    control: u32,
    point: &'static str,
    width: u32,
    coords: &'a [u32],
    keep: F32s<'a>,
    shift: F32s<'a>,
    from_position: u32,
}

#[derive(Serialize)]
struct NeuronOut {
    index: u32,
    keep: Num,
    bias: Num,
}

#[derive(Serialize)]
struct ExpertOut<'a> {
    index: u32,
    keep: Num,
    bias: F32s<'a>,
}

#[derive(Serialize)]
struct SparseOut<'a> {
    control: u32,
    neurons: Vec<NeuronOut>,
    experts: Vec<ExpertOut<'a>>,
    from_position: u32,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum UnitOut<'a> {
    Dense(DenseOut<'a>),
    Sparse(SparseOut<'a>),
}

#[derive(Serialize)]
struct StateOut {
    len: u32,
}

#[derive(Serialize)]
struct ReadOut<'a> {
    probe: &'a str,
    channels: &'a [Channel],
}

#[derive(Serialize)]
struct GateSourceOut<'a> {
    read: u32,
    channel: &'a Channel,
}

fn rows_out(rows: &Rows) -> RowsOut<'_> {
    RowsOut {
        rows: rows.rows,
        cols: rows.cols,
        data: F32s(&rows.data),
    }
}

fn control_out(control: &Control) -> ControlOut<'_> {
    ControlOut {
        prompt: control.prompt,
        generated: control.generated,
        thinking: control.thinking,
        response: control.response,
        first_n: control.first_n,
        after_n: control.after_n,
        gate: control.gate.as_ref().map(|g| GateOut {
            probe: &g.probe,
            op: g.op,
            threshold: Num(g.threshold),
        }),
    }
}

fn domain_out(domain: &Domain) -> DomainOut<'_> {
    match domain {
        Domain::Box(axes) => DomainOut::Box {
            axes: axes
                .iter()
                .map(|a| AxisOut {
                    name: &a.name,
                    periodic: a.periodic,
                    period: Num(a.period),
                    lo: Num(a.lo),
                    hi: Num(a.hi),
                })
                .collect(),
        },
        Domain::Sphere(dim) => DomainOut::Sphere { dim: *dim },
        Domain::Klein => DomainOut::Klein,
        Domain::Projective => DomainOut::Projective { dim: 2 },
        Domain::Custom { embed_dim, bounds } => DomainOut::Custom {
            embed_dim: *embed_dim,
            bounds: bounds
                .as_ref()
                .map(|b| b.iter().map(|(lo, hi)| (Num(*lo), Num(*hi))).collect()),
        },
    }
}

fn residual_out(write: &ResidualWrite) -> ResidualOut<'_> {
    match write {
        ResidualWrite::Curved(c) => ResidualOut::Curved(Box::new(CurvedOut {
            control: c.control,
            name: &c.name,
            frame: FrameOut {
                mean: F32s(&c.frame.mean),
                basis: rows_out(&c.frame.basis.0),
                read: rows_out(&c.frame.read.0),
            },
            surface: SurfaceOut {
                node_params: rows_out(&c.surface.node_params),
                rbf_weights: rows_out(&c.surface.rbf_weights),
                poly_coeffs: rows_out(&c.surface.poly_coeffs),
                coord_offset: F32s(&c.surface.coord_offset),
                coord_scale: F32s(&c.surface.coord_scale),
                sigma: c.surface.sigma.as_ref().map(|(w, p)| SigmaOut {
                    rbf_weights: rows_out(w),
                    poly_coeffs: rows_out(p),
                }),
            },
            domain: domain_out(&c.domain),
            target: F32s(&c.target),
            origin: F32s(&c.origin),
            along: Num::of32(c.along),
            onto: Num::of32(c.onto),
            norm_cap: Num::of32(c.norm_cap),
            damping: Num::of32(c.damping),
            foot: c.foot,
            cold_steps: c.cold_steps,
            warm_steps: c.warm_steps,
        })),
        ResidualWrite::Affine(a) => ResidualOut::Affine(AffineOut {
            control: a.control,
            eff_along: Num::of32(a.eff_along),
            push: a.push.as_deref().map(F32s),
            ablate: a.ablate.as_ref().map(|ab| AblateOut {
                read: rows_out(&ab.read.0),
                write: rows_out(&ab.write.0),
                scale: F32s(&ab.scale),
                mean_proj: F32s(&ab.mean_proj),
            }),
        }),
    }
}

fn unit_out(write: &UnitWrite) -> UnitOut<'_> {
    match write {
        UnitWrite::Dense(d) => UnitOut::Dense(DenseOut {
            control: d.control,
            point: d.point.as_str(),
            width: d.width,
            coords: &d.coords,
            keep: F32s(&d.keep),
            shift: F32s(&d.shift),
            from_position: d.from_position,
        }),
        UnitWrite::Sparse(s) => UnitOut::Sparse(SparseOut {
            control: s.control,
            neurons: s
                .neurons
                .iter()
                .map(|n| NeuronOut {
                    index: n.index,
                    keep: Num::of32(n.keep),
                    bias: Num::of32(n.bias),
                })
                .collect(),
            experts: s
                .experts
                .iter()
                .map(|e| ExpertOut {
                    index: e.index,
                    keep: Num::of32(e.keep),
                    bias: F32s(&e.bias),
                })
                .collect(),
            from_position: s.from_position,
        }),
    }
}

// ---------------------------------------------------------------- reading ---

fn named(path: &str) -> &str {
    if path.is_empty() { "the program" } else { path }
}

fn wrong(path: &str, what: &str) -> CoreError {
    invalid(format!("{} must be {what}", named(path)))
}

fn join(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_owned()
    } else {
        format!("{path}.{key}")
    }
}

fn u32_of(value: &Value, path: &str) -> Result<u32> {
    value
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| wrong(path, "an integer from 0 to 2^32 - 1"))
}

fn f64_of(value: &Value, path: &str) -> Result<f64> {
    value.as_f64().ok_or_else(|| wrong(path, "a number"))
}

fn f32_of(value: &Value, path: &str) -> Result<f32> {
    let narrowed = f64_of(value, path)? as f32;
    if narrowed.is_finite() {
        Ok(narrowed)
    } else {
        Err(wrong(path, "within the f32 range"))
    }
}

fn str_of<'a>(value: &'a Value, path: &str) -> Result<&'a str> {
    value.as_str().ok_or_else(|| wrong(path, "a string"))
}

fn f32s_of(value: &Value, path: &str) -> Result<Vec<f32>> {
    let text = value
        .as_str()
        .ok_or_else(|| wrong(path, "a base64 string"))?;
    let bytes = decode_base64(text).map_err(|e| invalid(format!("{path}: {e}")))?;
    if !bytes.len().is_multiple_of(4) {
        return Err(invalid(format!(
            "{path}: an f32 array's bytes are not a multiple of 4"
        )));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

/// `manifold.json`'s spec value for a parsed JSON value.
fn spec_of(value: &Value) -> SpecValue {
    match value {
        Value::Null => SpecValue::Null,
        Value::Bool(b) => SpecValue::Bool(*b),
        Value::Number(n) => match n.as_i64() {
            Some(i) => SpecValue::Int(i),
            None => SpecValue::Float(n.as_f64().unwrap_or(f64::NAN)),
        },
        Value::String(s) => SpecValue::Str(s.clone()),
        Value::Array(items) => SpecValue::List(items.iter().map(spec_of).collect()),
        Value::Object(map) => SpecValue::Dict(
            map.iter()
                .map(|(key, value)| (key.clone(), spec_of(value)))
                .collect(),
        ),
    }
}

/// An object holding exactly `keys`, each read with its path for errors.
struct Obj<'a> {
    map: &'a Map<String, Value>,
    path: String,
}

impl<'a> Obj<'a> {
    fn of(value: &'a Value, path: &str, keys: &[&str]) -> Result<Self> {
        let map = value.as_object().ok_or_else(|| wrong(path, "an object"))?;
        if let Some(extra) = map.keys().find(|k| !keys.contains(&k.as_str())) {
            return Err(invalid(format!("{}: unknown key {extra:?}", named(path))));
        }
        if let Some(missing) = keys.iter().find(|k| !map.contains_key(**k)) {
            return Err(invalid(format!("{}: missing key {missing:?}", named(path))));
        }
        Ok(Self {
            map,
            path: path.to_owned(),
        })
    }

    /// A `kind`-tagged object: its tag, then the keys that kind holds.
    fn tagged(
        value: &'a Value,
        path: &str,
        tag: &str,
        keys_of: impl Fn(&str) -> Option<&'static [&'static str]>,
    ) -> Result<(String, Self)> {
        let kind = value
            .as_object()
            .ok_or_else(|| wrong(path, "an object"))?
            .get(tag)
            .and_then(Value::as_str)
            .ok_or_else(|| invalid(format!("{}: missing {tag:?} tag", named(path))))?;
        let keys = keys_of(kind)
            .ok_or_else(|| invalid(format!("{}: unknown {tag} {kind:?}", named(path))))?;
        Ok((kind.to_owned(), Self::of(value, path, keys)?))
    }

    fn get(&self, key: &str) -> (&'a Value, String) {
        (&self.map[key], join(&self.path, key))
    }

    fn u32(&self, key: &str) -> Result<u32> {
        let (value, path) = self.get(key);
        u32_of(value, &path)
    }

    fn u8(&self, key: &str) -> Result<u8> {
        let (value, path) = self.get(key);
        u8::try_from(u32_of(value, &path)?).map_err(|_| wrong(&path, "an integer from 0 to 255"))
    }

    fn bool(&self, key: &str) -> Result<bool> {
        let (value, path) = self.get(key);
        value.as_bool().ok_or_else(|| wrong(&path, "true or false"))
    }

    fn string(&self, key: &str) -> Result<String> {
        let (value, path) = self.get(key);
        str_of(value, &path).map(str::to_owned)
    }

    fn f32(&self, key: &str) -> Result<f32> {
        let (value, path) = self.get(key);
        f32_of(value, &path)
    }

    fn f32s(&self, key: &str) -> Result<Vec<f32>> {
        let (value, path) = self.get(key);
        f32s_of(value, &path)
    }

    fn rows(&self, key: &str) -> Result<Rows> {
        let (value, path) = self.get(key);
        rows_of(value, &path)
    }

    fn obj(&self, key: &str, keys: &[&str]) -> Result<Obj<'a>> {
        let (value, path) = self.get(key);
        Obj::of(value, &path, keys)
    }

    /// `f` on the value, or `None` for `null`.
    fn nullable<T>(
        &self,
        key: &str,
        f: impl FnOnce(&'a Value, &str) -> Result<T>,
    ) -> Result<Option<T>> {
        let (value, path) = self.get(key);
        if value.is_null() {
            Ok(None)
        } else {
            f(value, &path).map(Some)
        }
    }

    /// `f` on each item of an array.
    fn each<T>(
        &self,
        key: &str,
        mut f: impl FnMut(&'a Value, &str) -> Result<T>,
    ) -> Result<Vec<T>> {
        let (value, path) = self.get(key);
        value
            .as_array()
            .ok_or_else(|| wrong(&path, "an array"))?
            .iter()
            .enumerate()
            .map(|(i, item)| f(item, &format!("{path}[{i}]")))
            .collect()
    }
}

fn rows_of(value: &Value, path: &str) -> Result<Rows> {
    let o = Obj::of(value, path, &["rows", "cols", "data"])?;
    let (rows, cols) = (o.u32("rows")? as usize, o.u32("cols")? as usize);
    let data = o.f32s("data")?;
    if rows.checked_mul(cols) != Some(data.len()) {
        return Err(invalid(format!(
            "{path} holds {} values, not {rows} x {cols}",
            data.len()
        )));
    }
    Ok(Rows { rows, cols, data })
}

const CONTROL_KEYS: &[&str] = &[
    "prompt",
    "generated",
    "thinking",
    "response",
    "first_n",
    "after_n",
    "gate",
];

fn control_of(value: &Value, path: &str) -> Result<Control> {
    let o = Obj::of(value, path, CONTROL_KEYS)?;
    Ok(Control {
        prompt: o.bool("prompt")?,
        generated: o.bool("generated")?,
        thinking: o.bool("thinking")?,
        response: o.bool("response")?,
        first_n: o.nullable("first_n", u32_of)?,
        after_n: o.nullable("after_n", u32_of)?,
        gate: o.nullable("gate", |value, path| {
            let g = Obj::of(value, path, &["probe", "op", "threshold"])?;
            let (op, op_path) = g.get("op");
            let op = match str_of(op, &op_path)? {
                ">" => Cmp::Gt,
                ">=" => Cmp::Ge,
                "<" => Cmp::Lt,
                "<=" => Cmp::Le,
                other => {
                    return Err(invalid(format!(
                        "{op_path}: unknown comparison {other:?} (>, >=, <, <=)"
                    )));
                }
            };
            let (threshold, threshold_path) = g.get("threshold");
            Ok(ProbeGate {
                probe: g.string("probe")?,
                op,
                threshold: f64_of(threshold, &threshold_path)?,
            })
        })?,
    })
}

fn channel_of(value: &Value, path: &str) -> Result<Channel> {
    let (kind, o) = Obj::tagged(value, path, "kind", |kind| match kind {
        "axis" => Some(&["kind", "index"]),
        "fraction" | "membership" => Some(&["kind"]),
        "distance" | "assignment" => Some(&["kind", "label"]),
        _ => None,
    })?;
    Ok(match kind.as_str() {
        "axis" => Channel::Axis {
            index: o.u32("index")? as usize,
        },
        "fraction" => Channel::Fraction,
        "membership" => Channel::Membership,
        "distance" => Channel::Distance {
            label: o.string("label")?,
        },
        _ => Channel::Assignment {
            label: o.string("label")?,
        },
    })
}

const CURVED_KEYS: &[&str] = &[
    "kind",
    "control",
    "name",
    "frame",
    "surface",
    "domain",
    "target",
    "origin",
    "along",
    "onto",
    "norm_cap",
    "damping",
    "foot",
    "cold_steps",
    "warm_steps",
];

fn curved_of(o: &Obj<'_>) -> Result<Curved> {
    let frame = o.obj("frame", &["mean", "basis", "read"])?;
    let surface = o.obj(
        "surface",
        &[
            "node_params",
            "rbf_weights",
            "poly_coeffs",
            "coord_offset",
            "coord_scale",
            "sigma",
        ],
    )?;
    let (domain, domain_path) = o.get("domain");
    // Through the `manifold.json` validation, so a decoded domain is one a
    // manifold could hold.
    let domain = validate_domain_spec(&spec_of(domain))
        .map_err(|e| invalid(format!("{domain_path}: {}", e.message)))?;
    Ok(Curved {
        control: o.u32("control")?,
        name: o.string("name")?,
        frame: Frame {
            mean: frame.f32s("mean")?,
            basis: WriteRows(frame.rows("basis")?),
            read: ReadRows(frame.rows("read")?),
        },
        surface: Surface {
            node_params: surface.rows("node_params")?,
            rbf_weights: surface.rows("rbf_weights")?,
            poly_coeffs: surface.rows("poly_coeffs")?,
            coord_offset: surface.f32s("coord_offset")?,
            coord_scale: surface.f32s("coord_scale")?,
            sigma: surface.nullable("sigma", |value, path| {
                let s = Obj::of(value, path, &["rbf_weights", "poly_coeffs"])?;
                Ok((s.rows("rbf_weights")?, s.rows("poly_coeffs")?))
            })?,
        },
        domain,
        target: o.f32s("target")?,
        origin: o.f32s("origin")?,
        along: o.f32("along")?,
        onto: o.f32("onto")?,
        norm_cap: o.f32("norm_cap")?,
        damping: o.f32("damping")?,
        foot: o.u32("foot")?,
        cold_steps: o.u8("cold_steps")?,
        warm_steps: o.u8("warm_steps")?,
    })
}

fn residual_of(value: &Value, path: &str) -> Result<ResidualWrite> {
    let (kind, o) = Obj::tagged(value, path, "kind", |kind| match kind {
        "curved" => Some(CURVED_KEYS),
        "affine" => Some(&["kind", "control", "eff_along", "push", "ablate"]),
        _ => None,
    })?;
    if kind == "curved" {
        return Ok(ResidualWrite::Curved(Box::new(curved_of(&o)?)));
    }
    Ok(ResidualWrite::Affine(Affine {
        control: o.u32("control")?,
        eff_along: o.f32("eff_along")?,
        push: o.nullable("push", f32s_of)?,
        ablate: o.nullable("ablate", |value, path| {
            let a = Obj::of(value, path, &["read", "write", "scale", "mean_proj"])?;
            Ok(Ablate {
                read: ReadRows(a.rows("read")?),
                write: WriteRows(a.rows("write")?),
                scale: a.f32s("scale")?,
                mean_proj: a.f32s("mean_proj")?,
            })
        })?,
    }))
}

fn unit_of(value: &Value, path: &str) -> Result<UnitWrite> {
    let (kind, o) = Obj::tagged(value, path, "kind", |kind| match kind {
        "dense" => Some(&[
            "kind",
            "control",
            "point",
            "width",
            "coords",
            "keep",
            "shift",
            "from_position",
        ]),
        "sparse" => Some(&["kind", "control", "neurons", "experts", "from_position"]),
        _ => None,
    })?;
    if kind == "dense" {
        let (point, point_path) = o.get("point");
        let point = str_of(point, &point_path)?;
        return Ok(UnitWrite::Dense(DenseUnits {
            control: o.u32("control")?,
            point: SitePoint::parse(point).ok_or_else(|| {
                invalid(format!(
                    "{point_path}: unknown unit site {point:?} (mlp.act or attn.z)"
                ))
            })?,
            width: o.u32("width")?,
            coords: o.each("coords", u32_of)?,
            keep: o.f32s("keep")?,
            shift: o.f32s("shift")?,
            from_position: o.u32("from_position")?,
        }));
    }
    Ok(UnitWrite::Sparse(SparseUnits {
        control: o.u32("control")?,
        neurons: o.each("neurons", |value, path| {
            let n = Obj::of(value, path, &["index", "keep", "bias"])?;
            Ok(SparseNeuron {
                index: n.u32("index")?,
                keep: n.f32("keep")?,
                bias: n.f32("bias")?,
            })
        })?,
        experts: o.each("experts", |value, path| {
            let e = Obj::of(value, path, &["index", "keep", "bias"])?;
            Ok(SparseExpert {
                index: e.u32("index")?,
                keep: e.f32("keep")?,
                bias: e.f32s("bias")?,
            })
        })?,
        from_position: o.u32("from_position")?,
    }))
}

const PROGRAM_KEYS: &[&str] = &[
    "program_json",
    "format",
    "shape",
    "controls",
    "gate_keys",
    "layers",
    "state",
    "reads",
    "gate_sources",
];

fn program_of(value: &Value) -> Result<Program> {
    let map = value
        .as_object()
        .ok_or_else(|| wrong("", "a JSON object"))?;
    // The version and format first: another version may hold other keys.
    for (key, want) in [
        ("program_json", PROGRAM_JSON_VERSION),
        ("format", PROGRAM_FORMAT),
    ] {
        let got = map.get(key);
        if got.and_then(Value::as_u64) != Some(u64::from(want)) {
            let shown = got.map_or_else(|| "missing".to_owned(), Value::to_string);
            let what = if key == "format" {
                "program format"
            } else {
                "version"
            };
            return Err(invalid(format!("{what} {shown} is not {want}")));
        }
    }
    let o = Obj::of(value, "", PROGRAM_KEYS)?;
    let shape = o.obj("shape", &["n_layers", "d_model"])?;
    let mut layers = std::collections::BTreeMap::new();
    let mut last: Option<u32> = None;
    let entries = o.each("layers", |value, path| {
        let l = Obj::of(value, path, &["layer", "residual", "units"])?;
        let ops = LayerOps {
            residual: l.each("residual", residual_of)?,
            units: l.each("units", unit_of)?,
        };
        Ok((l.u32("layer")?, ops))
    })?;
    for (layer, ops) in entries {
        need(last.is_none_or(|prev| layer > prev), || {
            format!("layer {layer} is out of order or repeated")
        })?;
        last = Some(layer);
        layers.insert(layer, ops);
    }
    Ok(Program {
        format: PROGRAM_FORMAT,
        shape: ModelShape {
            n_layers: shape.u32("n_layers")?,
            d_model: shape.u32("d_model")?,
        },
        controls: o.each("controls", control_of)?,
        gate_keys: o.each("gate_keys", |value, path| {
            str_of(value, path).map(str::to_owned)
        })?,
        layers,
        state: o.each("state", |value, path| {
            Ok(StateDecl {
                len: Obj::of(value, path, &["len"])?.u32("len")?,
            })
        })?,
        reads: o.each("reads", |value, path| {
            let r = Obj::of(value, path, &["probe", "channels"])?;
            Ok(ReadOp {
                probe: r.string("probe")?,
                channels: r.each("channels", channel_of)?,
            })
        })?,
        gate_sources: o.each("gate_sources", |value, path| {
            let s = Obj::of(value, path, &["read", "channel"])?;
            let (channel, channel_path) = s.get("channel");
            Ok(GateSource {
                read: s.u32("read")?,
                channel: channel_of(channel, &channel_path)?,
            })
        })?,
    })
}

// ------------------------------------------------------------- structure ---

fn need(ok: bool, message: impl FnOnce() -> String) -> Result<()> {
    if ok { Ok(()) } else { Err(invalid(message())) }
}

/// What composition guarantees and the executors rely on: every index in
/// range, every array the width its model, frame and domain give it.
fn check(program: &Program) -> Result<()> {
    let d = program.shape.d_model as usize;
    let n_controls = program.controls.len();
    need(program.controls.first() == Some(&Control::BOTH), || {
        "controls[0] must be the always-on control".into()
    })?;
    need(
        program.gate_sources.len() == program.gate_keys.len(),
        || {
            format!(
                "{} gate sources for {} gate keys",
                program.gate_sources.len(),
                program.gate_keys.len()
            )
        },
    )?;
    for (key, source) in program.gate_keys.iter().zip(&program.gate_sources) {
        need((source.read as usize) < program.reads.len(), || {
            format!(
                "gate key {key:?} names read {} of {}",
                source.read,
                program.reads.len()
            )
        })?;
    }
    for control in &program.controls {
        if let Some(gate) = &control.gate {
            need(program.gate_keys.contains(&gate.probe), || {
                format!(
                    "a control gates on {:?}, which is not a gate key",
                    gate.probe
                )
            })?;
        }
    }
    let control_ok = |control: u32, layer: u32| {
        need((control as usize) < n_controls, || {
            format!("a write at layer {layer} names control {control} of {n_controls}")
        })
    };
    let width = |len: usize, want: usize, what: &str, layer: u32| {
        need(len == want, || {
            format!("{what} at layer {layer} has {len} values, not {want}")
        })
    };
    for (&layer, ops) in &program.layers {
        need(layer < program.shape.n_layers, || {
            format!(
                "layer {layer} is outside the model's {}",
                program.shape.n_layers
            )
        })?;
        for write in &ops.residual {
            match write {
                ResidualWrite::Affine(a) => {
                    control_ok(a.control, layer)?;
                    if let Some(push) = &a.push {
                        width(push.len(), d, "a push", layer)?;
                    }
                    if let Some(ab) = &a.ablate {
                        let r = ab.read.0.rows;
                        width(ab.read.0.cols, d, "an ablation's read rows", layer)?;
                        width(ab.write.0.cols, d, "an ablation's write rows", layer)?;
                        width(ab.write.0.rows, r, "an ablation's write", layer)?;
                        width(ab.scale.len(), r, "an ablation's scale", layer)?;
                        width(ab.mean_proj.len(), r, "an ablation's mean_proj", layer)?;
                    }
                }
                ResidualWrite::Curved(c) => {
                    control_ok(c.control, layer)?;
                    let (n, m) = (c.domain.intrinsic_dim(), c.domain.embed_dim());
                    let r = c.frame.basis.0.rows;
                    let s = &c.surface;
                    let k = s.node_params.rows;
                    width(c.frame.mean.len(), d, "a curved frame's mean", layer)?;
                    width(
                        c.frame.basis.0.cols,
                        d,
                        "a curved frame's basis rows",
                        layer,
                    )?;
                    width(c.frame.read.0.cols, d, "a curved frame's read rows", layer)?;
                    width(c.frame.read.0.rows, r, "a curved frame's read", layer)?;
                    width(s.node_params.cols, m, "a surface's node_params rows", layer)?;
                    width(s.rbf_weights.rows, k, "a surface's rbf_weights", layer)?;
                    width(s.rbf_weights.cols, r, "a surface's rbf_weights rows", layer)?;
                    width(s.poly_coeffs.rows, m + 1, "a surface's poly_coeffs", layer)?;
                    width(s.poly_coeffs.cols, r, "a surface's poly_coeffs rows", layer)?;
                    width(s.coord_offset.len(), m, "a surface's coord_offset", layer)?;
                    width(s.coord_scale.len(), m, "a surface's coord_scale", layer)?;
                    if let Some((w, p)) = &s.sigma {
                        width(w.rows, k, "the σ rbf_weights", layer)?;
                        width(w.cols, 1, "the σ rbf_weights rows", layer)?;
                        width(p.rows, m + 1, "the σ poly_coeffs", layer)?;
                        width(p.cols, 1, "the σ poly_coeffs rows", layer)?;
                    }
                    width(c.target.len(), n, "a curved target", layer)?;
                    width(c.origin.len(), n, "a curved origin", layer)?;
                    let slot = program.state.get(c.foot as usize).ok_or_else(|| {
                        invalid(format!(
                            "a curved write at layer {layer} keeps its foot in state {} of {}",
                            c.foot,
                            program.state.len()
                        ))
                    })?;
                    width(slot.len as usize, n, "a curved write's foot state", layer)?;
                }
            }
        }
        for write in &ops.units {
            match write {
                UnitWrite::Dense(u) => {
                    control_ok(u.control, layer)?;
                    let count = u.coords.len();
                    width(u.keep.len(), count, "a dense unit write's keep", layer)?;
                    width(u.shift.len(), count, "a dense unit write's shift", layer)?;
                    need(u.coords.iter().all(|c| *c < u.width), || {
                        format!(
                            "a dense unit write at layer {layer} names a coordinate past its width {}",
                            u.width
                        )
                    })?;
                }
                UnitWrite::Sparse(u) => {
                    control_ok(u.control, layer)?;
                    for expert in &u.experts {
                        width(expert.bias.len(), d, "an expert's bias", layer)?;
                    }
                }
            }
        }
    }
    Ok(())
}

// --------------------------------------------------------------- the API ---

impl Program {
    /// The program as compact JSON, the same bytes on every platform and
    /// binding (module docs). Refuses a non-finite scalar (`ValueError`).
    pub fn to_json(&self) -> Result<String> {
        let doc = ProgramOut {
            program_json: PROGRAM_JSON_VERSION,
            format: self.format,
            shape: ShapeOut {
                n_layers: self.shape.n_layers,
                d_model: self.shape.d_model,
            },
            controls: self.controls.iter().map(control_out).collect(),
            gate_keys: &self.gate_keys,
            layers: self
                .layers
                .iter()
                .map(|(layer, ops)| LayerOut {
                    layer: *layer,
                    residual: ops.residual.iter().map(residual_out).collect(),
                    units: ops.units.iter().map(unit_out).collect(),
                })
                .collect(),
            state: self.state.iter().map(|s| StateOut { len: s.len }).collect(),
            reads: self
                .reads
                .iter()
                .map(|r| ReadOut {
                    probe: &r.probe,
                    channels: &r.channels,
                })
                .collect(),
            gate_sources: self
                .gate_sources
                .iter()
                .map(|s| GateSourceOut {
                    read: s.read,
                    channel: &s.channel,
                })
                .collect(),
        };
        serde_json::to_string(&doc)
            .map_err(|e| CoreError::new(ErrorKind::Value, format!("program JSON: {e}")))
    }

    /// A program from [`Program::to_json`]'s bytes, refusing another
    /// version or format, unknown or missing keys, and parts that do not fit
    /// together (`RequestError`).
    pub fn from_json(text: &str) -> Result<Program> {
        let value: Value =
            serde_json::from_str(text).map_err(|e| invalid(format!("not JSON: {e}")))?;
        let program = program_of(&value)?;
        check(&program)?;
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trips_every_tail_length() {
        for len in 0..10 {
            let bytes: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            let text = encode_base64(&bytes);
            assert_eq!(decode_base64(&text).unwrap(), bytes, "{len}");
        }
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"f"), "Zg==");
    }

    #[test]
    fn base64_refuses_non_canonical_text() {
        for bad in ["Zm8", "Zm9=Zm8=", "Zh==", "Zm8 ", "Z===", "Zm-v"] {
            assert!(decode_base64(bad).is_err(), "{bad}");
        }
    }
}
