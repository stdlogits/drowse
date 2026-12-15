//! The steering IR: what an expression means once parsed and folded.
//!
//! A [`Steering`] is an ordered map from registry key to [`Term`], plus the
//! default [`Control`] its bare vector terms inherit. Python mirrors it as the
//! frozen `Steering` dataclass and its term classes; the wasm build hands it
//! to drowse.ai as JSON and takes it back. Field names are Python's.

use std::fmt;

use serde::de::{self, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::layers::{LayerSelection, format_layer_indices, parse_layer_selector};
use crate::pyfmt::{bool_repr, float_repr, str_repr};

/// A probe gate's comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Cmp {
    #[serde(rename = ">")]
    Gt,
    #[serde(rename = ">=")]
    Ge,
    #[serde(rename = "<")]
    Lt,
    #[serde(rename = "<=")]
    Le,
}

impl Cmp {
    pub fn as_str(self) -> &'static str {
        match self {
            Cmp::Gt => ">",
            Cmp::Ge => ">=",
            Cmp::Lt => "<",
            Cmp::Le => "<=",
        }
    }

    pub fn parse(op: &str) -> Option<Cmp> {
        match op {
            ">" => Some(Cmp::Gt),
            ">=" => Some(Cmp::Ge),
            "<" => Some(Cmp::Lt),
            "<=" => Some(Cmp::Le),
            _ => None,
        }
    }

    /// `score <op> threshold`; false whenever either side is NaN.
    pub fn holds(self, score: f64, threshold: f64) -> bool {
        match self {
            Cmp::Gt => score > threshold,
            Cmp::Ge => score >= threshold,
            Cmp::Lt => score < threshold,
            Cmp::Le => score <= threshold,
        }
    }
}

/// A threshold on a live probe reading. `probe` is the verbatim scalar key
/// the read side emits (`angry.calm`, `default/emotions@happy`, `jlens/#12`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProbeGate {
    pub probe: String,
    pub op: Cmp,
    pub threshold: f64,
}

/// Where a control fires in one forward: on none of its rows, on every row,
/// or on the last row alone (the prompt's last position in the forward that
/// ends it, which produces the first generated token). The binding codes are
/// `0`, `1` and `2`, so a frame of booleans reads as off and every row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Fire {
    Off = 0,
    All = 1,
    Last = 2,
}

impl Fire {
    /// The binding code (`0` off, `1` every row, `2` the last row).
    pub fn code(self) -> u8 {
        self as u8
    }

    /// The fire a binding code names; any other code is `None`.
    pub fn from_code(code: u8) -> Option<Fire> {
        match code {
            0 => Some(Fire::Off),
            1 => Some(Fire::All),
            2 => Some(Fire::Last),
            _ => None,
        }
    }

    /// Whether the control fires on any row.
    pub fn any(self) -> bool {
        self != Fire::Off
    }
}

/// When a term fires: Python's `Trigger`, as data.
///
/// `prompt` covers the prompt's positions; `generated` every generated
/// position, narrowed by `thinking` / `response` to the phase it is in;
/// `first_n` / `after_n` window generated positions by `gen_step`; `gate`
/// requires a probe reading. Generated position `n` is the one whose output
/// samples generated token `n`: position 0 is the prompt's last position,
/// which the prefill runs, and position `n ≥ 1` the decode step feeding
/// token `n − 1` back. So `@first:N` steers exactly `N` generated tokens and
/// `@after:N` those after the first `N`, and a generated-scope term steers
/// the prompt's last position too (2026-12-15, a9: "the response" includes
/// its first token). A gate never fires in the prefill, its last position
/// included: its score comes after a forward. [`Control::fires`] evaluates
/// one position; [`Control::fire`] one forward (`Program::frame` does every
/// control of a program at once). A field missing from JSON takes its value
/// from [`Control::BOTH`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Control {
    pub prompt: bool,
    pub generated: bool,
    pub thinking: bool,
    pub response: bool,
    pub first_n: Option<u32>,
    pub after_n: Option<u32>,
    pub gate: Option<ProbeGate>,
}

impl Control {
    /// Every prefill, thinking and response token (the default, `@both`).
    pub const BOTH: Control = Control::window(true, true, true, true);
    /// Decode only (`@response` / `@generated`).
    pub const GENERATED_ONLY: Control = Control::window(false, true, true, true);
    /// Prefill only (`@before` / `@prompt`).
    pub const PROMPT_ONLY: Control = Control::window(true, false, true, true);
    /// Response tokens after thinking (`@after`).
    pub const AFTER_THINKING: Control = Control::window(false, true, false, true);
    /// Thinking tokens (`@thinking`).
    pub const THINKING_ONLY: Control = Control::window(false, true, true, false);

    const fn window(prompt: bool, generated: bool, thinking: bool, response: bool) -> Control {
        Control {
            prompt,
            generated,
            thinking,
            response,
            first_n: None,
            after_n: None,
            gate: None,
        }
    }

    /// The first `n` generated tokens (`@first:N`), the first one included.
    pub fn first(n: u32) -> Control {
        Control {
            first_n: Some(n),
            ..Control::GENERATED_ONLY
        }
    }

    /// Generated tokens from `n` on (`@after:N`).
    pub fn after(n: u32) -> Control {
        Control {
            after_n: Some(n),
            ..Control::GENERATED_ONLY
        }
    }

    /// Decode steps where `probe <op> threshold` held after the previous
    /// forward (`@when:…`).
    pub fn when(probe: impl Into<String>, op: Cmp, threshold: f64) -> Control {
        Control {
            gate: Some(ProbeGate {
                probe: probe.into(),
                op,
                threshold,
            }),
            ..Control::GENERATED_ONLY
        }
    }

    /// The same window without its gate.
    pub fn window_only(&self) -> Control {
        Control {
            gate: None,
            ..self.clone()
        }
    }

    pub fn is_both(&self) -> bool {
        *self == Control::BOTH
    }

    /// Whether this control fires at one position: a prompt position
    /// (`prefill`), or generated position `gen_step`, inside a thinking
    /// section or not, with `score` the gate's reading after the previous
    /// forward (NaN when there is none, which shuts the gate). A gate never
    /// fires on a prompt position: its score comes after a forward. The
    /// prompt's last position is both: [`Control::fire`] says how a forward
    /// that ends the prompt steers it.
    pub fn fires(&self, prefill: bool, thinking: bool, gen_step: u32, score: f64) -> bool {
        if prefill {
            return self.gate.is_none() && self.prompt;
        }
        if !self.generated || (thinking && !self.thinking) || (!thinking && !self.response) {
            return false;
        }
        if self.first_n.is_some_and(|n| gen_step >= n) || self.after_n.is_some_and(|n| gen_step < n)
        {
            return false;
        }
        match &self.gate {
            None => true,
            Some(gate) => gate.op.holds(score, gate.threshold),
        }
    }

    /// Where this control fires on one forward: a prefill (`prefill`) whose
    /// last row is the prompt's last position or not (`ends_prompt`), of
    /// `rows` rows, or the decode step producing token `gen_step`. In a
    /// prefill a prompt-scope control fires on every row; one that fires
    /// only at generated position 0 (the thinking phase the prompt ends in,
    /// no score) fires on the last row of the forward that ends the prompt,
    /// which in a forward of one row is the whole forward ([`Fire::All`], so
    /// an executor runs its ordinary actions there, which leave the
    /// attention sink alone as every unit write does). A decode step, or a
    /// replayed span of generated positions, fires on every row or none.
    pub fn fire(
        &self,
        prefill: bool,
        ends_prompt: bool,
        rows: u32,
        thinking: bool,
        gen_step: u32,
        score: f64,
    ) -> Fire {
        if self.fires(prefill, thinking, gen_step, score) {
            Fire::All
        } else if prefill && ends_prompt && self.fires(false, thinking, 0, f64::NAN) {
            if rows == 1 { Fire::All } else { Fire::Last }
        } else {
            Fire::Off
        }
    }

    /// Whether the control steers the prompt's positions (its phase
    /// includes the prompt and it carries no gate). The prompt's last
    /// position is also generated position 0, which [`Control::fire`] may
    /// steer when this is false; a prefix cache that never holds the
    /// prompt's last position (drowse's and drowse.ai's) stays valid under
    /// such a control.
    pub fn fires_in_prefill(&self) -> bool {
        self.fires(true, false, 0, f64::NAN)
    }

    /// Whether a forward that ends the prompt can fire this control on its
    /// last row alone ([`Fire::Last`]), in either thinking phase: an
    /// executor that cannot select rows per forward (melatonin) emits a
    /// last-row form of its writes.
    pub fn may_fire_last(&self) -> bool {
        !self.fires_in_prefill()
            && (self.fires(false, false, 0, f64::NAN) || self.fires(false, true, 0, f64::NAN))
    }

    /// Python's `repr` of the equivalent `Trigger`, for error text.
    pub fn py_repr(&self) -> String {
        let count = |n: Option<u32>| n.map_or_else(|| "None".to_owned(), |n| n.to_string());
        let gate = match &self.gate {
            None => "None".to_owned(),
            Some(g) => format!(
                "ProbeGate(probe={}, op={}, threshold={})",
                str_repr(&g.probe),
                str_repr(g.op.as_str()),
                float_repr(g.threshold)
            ),
        };
        format!(
            "Trigger(prompt={}, generated={}, thinking={}, response={}, first_n={}, after_n={}, gate={gate})",
            bool_repr(self.prompt),
            bool_repr(self.generated),
            bool_repr(self.thinking),
            bool_repr(self.response),
            count(self.first_n),
            count(self.after_n),
        )
    }
}

impl Default for Control {
    fn default() -> Self {
        Control::BOTH
    }
}

/// The layers a term acts on: every layer it is fitted at, the workspace band
/// within them, or exactly these indices (kept as given; the canonical
/// clause sorts them). On the wire: `null`, `"workspace"` or the index list,
/// as Python's `LayerScope` spells it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum LayerScope {
    #[default]
    Fitted,
    Workspace,
    Indices(Vec<u32>),
}

impl Serialize for LayerScope {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        match self {
            LayerScope::Fitted => serializer.serialize_none(),
            LayerScope::Workspace => serializer.serialize_str("workspace"),
            LayerScope::Indices(indices) => indices.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for LayerScope {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct ScopeVisitor;

        impl<'de> Visitor<'de> for ScopeVisitor {
            type Value = LayerScope;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("null, \"workspace\" or a list of layer indices")
            }

            fn visit_unit<E: de::Error>(self) -> std::result::Result<LayerScope, E> {
                Ok(LayerScope::Fitted)
            }

            fn visit_none<E: de::Error>(self) -> std::result::Result<LayerScope, E> {
                Ok(LayerScope::Fitted)
            }

            fn visit_some<D: Deserializer<'de>>(
                self,
                deserializer: D,
            ) -> std::result::Result<LayerScope, D::Error> {
                deserializer.deserialize_any(self)
            }

            fn visit_str<E: de::Error>(self, value: &str) -> std::result::Result<LayerScope, E> {
                match value {
                    "workspace" => Ok(LayerScope::Workspace),
                    _ => Err(E::invalid_value(de::Unexpected::Str(value), &self)),
                }
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<LayerScope, A::Error> {
                let mut indices = Vec::new();
                while let Some(index) = seq.next_element::<u32>()? {
                    indices.push(index);
                }
                Ok(LayerScope::Indices(indices))
            }
        }

        deserializer.deserialize_any(ScopeVisitor)
    }
}

impl LayerScope {
    /// The canonical `{…}` clause, empty for [`LayerScope::Fitted`].
    pub fn clause(&self) -> String {
        match self {
            LayerScope::Fitted => String::new(),
            LayerScope::Workspace => "{workspace}".to_owned(),
            LayerScope::Indices(indices) => format!(
                "{{{}}}",
                format_layer_indices(indices.iter().map(|&i| i64::from(i)))
            ),
        }
    }
}

/// Split a registry key into its bare key and the scope of its trailing
/// `{…}` clause (`deceptive{12-20}` is `deceptive` on 12..=20; `{all}` is
/// [`LayerScope::Fitted`]). A plain vector carries its clause only in its key.
pub fn split_layer_clause(key: &str) -> Result<(&str, LayerScope)> {
    if !key.ends_with('}') {
        return Ok((key, LayerScope::Fitted));
    }
    let Some(start) = key.rfind('{') else {
        return Err(CoreError::expr(format!(
            "steering key {} has an unopened layer clause",
            str_repr(key)
        )));
    };
    let body = &key[start + 1..key.len() - 1];
    let parsed = parse_layer_selector(body, false).map_err(|e| {
        CoreError::expr(format!(
            "steering key {}: layer clause: {}",
            str_repr(key),
            e.message
        ))
    })?;
    let scope = match parsed {
        None => {
            return Err(CoreError::expr(format!(
                "steering key {} has an empty layer clause",
                str_repr(key)
            )));
        }
        Some(LayerSelection::All) => LayerScope::Fitted,
        Some(LayerSelection::Indices(mut indices)) => {
            indices.sort_unstable();
            LayerScope::Indices(indices)
        }
        Some(_) => LayerScope::Workspace,
    };
    Ok((&key[..start], scope))
}

/// A projection's operator: `~` keeps the component of the base along the
/// onto direction, `|` removes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProjOp {
    #[serde(rename = "~")]
    Keep,
    #[serde(rename = "|")]
    Remove,
}

impl ProjOp {
    pub fn as_str(self) -> &'static str {
        match self {
            ProjOp::Keep => "~",
            ProjOp::Remove => "|",
        }
    }
}

/// A manifold position: authoring coordinates, or a node label.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Position {
    Coords(Vec<f64>),
    Label(String),
}

impl<'de> Deserialize<'de> for Position {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct PositionVisitor;

        impl<'de> Visitor<'de> for PositionVisitor {
            type Value = Position;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a node label or a list of coordinates")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> std::result::Result<Position, E> {
                Ok(Position::Label(value.to_owned()))
            }

            // Coordinates are read as `f64` one by one, never through a
            // self-describing number, so a JS `-0` keeps its sign.
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Position, A::Error> {
                let mut coords = Vec::new();
                while let Some(c) = seq.next_element::<f64>()? {
                    coords.push(c);
                }
                Ok(Position::Coords(coords))
            }
        }

        deserializer.deserialize_any(PositionVisitor)
    }
}

impl Position {
    /// The grammar form: comma-joined `%g` coordinates, or the label.
    pub fn text(&self) -> String {
        match self {
            Position::Label(label) => label.clone(),
            Position::Coords(coords) => coords
                .iter()
                .map(|&c| crate::pyfmt::fmt_g(c))
                .collect::<Vec<_>>()
                .join(","),
        }
    }

    /// Full precision (`repr`), for error text.
    pub fn exact_text(&self) -> String {
        match self {
            Position::Label(label) => label.clone(),
            Position::Coords(coords) => coords
                .iter()
                .map(|&c| float_repr(c))
                .collect::<Vec<_>>()
                .join(","),
        }
    }
}

/// One term of a [`Steering`]. On the wire an object tagged by `kind`
/// (`vector`, `projected`, `ablation`, `unit_ablation`, `manifold`) with the
/// variant's fields; a unit is its qualified name (`neuron/L8n344`).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Term {
    /// A push along a vector (a concept, an instrument atom, a neuron).
    /// `control` is `None` when the term inherits [`Steering::control`];
    /// its layer clause lives only in its key.
    Vector {
        coeff: f64,
        control: Option<Control>,
    },
    /// `a~b` / `a|b`: the base projected against the onto direction, pushed.
    Projected {
        coeff: f64,
        control: Control,
        operator: ProjOp,
        base: String,
        onto: String,
        layers: LayerScope,
    },
    /// `!x`: the target's component replaced by its neutral mean, blended by
    /// `coeff`.
    Ablation {
        coeff: f64,
        control: Control,
        target: String,
        layers: LayerScope,
    },
    /// `!neuron/…` and the other unit kinds: the unit's activation replaced
    /// by its neutral mean.
    UnitAblation {
        #[serde(serialize_with = "qualified_unit")]
        unit: crate::naming::UnitRef,
        coeff: f64,
        control: Control,
    },
    /// `m%pos`: a manifold position, `along` toward it and `onto` the surface.
    Manifold {
        along: f64,
        onto: f64,
        control: Control,
        manifold: String,
        position: Position,
        layers: LayerScope,
    },
}

fn qualified_unit<S: serde::Serializer>(
    unit: &crate::naming::UnitRef,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.serialize_str(&unit.qualified())
}

/// `onto` is a projection's onto key or a manifold term's collapse fraction;
/// read before `kind` it is taken as whichever it holds.
enum Onto {
    Key(String),
    Fraction(f64),
}

impl<'de> Deserialize<'de> for Onto {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct OntoVisitor;

        impl Visitor<'_> for OntoVisitor {
            type Value = Onto;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an onto key or a collapse fraction")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> std::result::Result<Onto, E> {
                Ok(Onto::Key(value.to_owned()))
            }

            fn visit_f64<E: de::Error>(self, value: f64) -> std::result::Result<Onto, E> {
                Ok(Onto::Fraction(value))
            }

            fn visit_i64<E: de::Error>(self, value: i64) -> std::result::Result<Onto, E> {
                Ok(Onto::Fraction(value as f64))
            }

            fn visit_u64<E: de::Error>(self, value: u64) -> std::result::Result<Onto, E> {
                Ok(Onto::Fraction(value as f64))
            }
        }

        deserializer.deserialize_any(OntoVisitor)
    }
}

struct OntoFraction(f64);

impl<'de> Deserialize<'de> for OntoFraction {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        f64::deserialize(deserializer).map(OntoFraction)
    }
}

const TERM_FIELDS: &[&str] = &[
    "kind", "coeff", "control", "operator", "base", "onto", "target", "layers", "unit", "along",
    "manifold", "position",
];

/// Reads a term without buffering it, so every number arrives through its
/// own typed slot: a self-describing read (serde's buffered internally
/// tagged enums) would turn a JS `-0` into `0`. `onto` changes type with
/// `kind`, so it is read typed when `kind` came first, as the core writes it.
impl<'de> Deserialize<'de> for Term {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct TermVisitor;

        impl<'de> Visitor<'de> for TermVisitor {
            type Value = Term;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a steering term tagged by kind")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Term, A::Error> {
                let mut kind: Option<String> = None;
                let (mut coeff, mut along) = (None::<f64>, None::<f64>);
                let mut control: Option<Option<Control>> = None;
                let mut operator: Option<ProjOp> = None;
                let (mut base, mut target, mut manifold) =
                    (None::<String>, None::<String>, None::<String>);
                let mut onto: Option<Onto> = None;
                let mut layers: Option<LayerScope> = None;
                let mut unit: Option<String> = None;
                let mut position: Option<Position> = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "kind" => kind = Some(map.next_value()?),
                        "coeff" => coeff = Some(map.next_value()?),
                        "along" => along = Some(map.next_value()?),
                        "control" => control = Some(map.next_value()?),
                        "operator" => operator = Some(map.next_value()?),
                        "base" => base = Some(map.next_value()?),
                        "target" => target = Some(map.next_value()?),
                        "manifold" => manifold = Some(map.next_value()?),
                        "onto" => {
                            onto = Some(match kind.as_deref() {
                                Some("projected") => Onto::Key(map.next_value()?),
                                Some("manifold") => {
                                    Onto::Fraction(map.next_value::<OntoFraction>()?.0)
                                }
                                _ => map.next_value()?,
                            })
                        }
                        "layers" => layers = Some(map.next_value()?),
                        "unit" => unit = Some(map.next_value()?),
                        "position" => position = Some(map.next_value()?),
                        _ => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                let kind = kind.ok_or_else(|| de::Error::missing_field("kind"))?;
                let need = |field: &'static str| de::Error::missing_field(field);
                let control_or_both = |c: Option<Option<Control>>| c.flatten().unwrap_or_default();
                let layers = layers.unwrap_or_default();
                Ok(match kind.as_str() {
                    "vector" => Term::Vector {
                        coeff: coeff.ok_or_else(|| need("coeff"))?,
                        control: control.flatten(),
                    },
                    "projected" => Term::Projected {
                        coeff: coeff.ok_or_else(|| need("coeff"))?,
                        control: control_or_both(control),
                        operator: operator.ok_or_else(|| need("operator"))?,
                        base: base.ok_or_else(|| need("base"))?,
                        onto: match onto {
                            Some(Onto::Key(key)) => key,
                            Some(Onto::Fraction(_)) => {
                                return Err(de::Error::custom("a projection's onto is a key"));
                            }
                            None => return Err(need("onto")),
                        },
                        layers,
                    },
                    "ablation" => Term::Ablation {
                        coeff: coeff.ok_or_else(|| need("coeff"))?,
                        control: control_or_both(control),
                        target: target.ok_or_else(|| need("target"))?,
                        layers,
                    },
                    "unit_ablation" => {
                        let unit = unit.ok_or_else(|| need("unit"))?;
                        let (namespace, name) = unit.split_once('/').unwrap_or(("", &unit));
                        Term::UnitAblation {
                            unit: crate::naming::parse_unit_ref(namespace, name)
                                .map_err(|e| de::Error::custom(e.message))?,
                            coeff: coeff.ok_or_else(|| need("coeff"))?,
                            control: control_or_both(control),
                        }
                    }
                    "manifold" => Term::Manifold {
                        along: along.ok_or_else(|| need("along"))?,
                        onto: match onto {
                            Some(Onto::Fraction(fraction)) => fraction,
                            Some(Onto::Key(_)) => {
                                return Err(de::Error::custom(
                                    "a manifold term's onto is a number",
                                ));
                            }
                            None => 0.0,
                        },
                        control: control_or_both(control),
                        manifold: manifold.ok_or_else(|| need("manifold"))?,
                        position: position.ok_or_else(|| need("position"))?,
                        layers,
                    },
                    other => {
                        return Err(de::Error::unknown_variant(
                            other,
                            &[
                                "vector",
                                "projected",
                                "ablation",
                                "unit_ablation",
                                "manifold",
                            ],
                        ));
                    }
                })
            }
        }

        deserializer.deserialize_struct("Term", TERM_FIELDS, TermVisitor)
    }
}

impl Term {
    /// The term's representative strength (a manifold term's `along`).
    pub fn coeff(&self) -> f64 {
        match self {
            Term::Vector { coeff, .. }
            | Term::Projected { coeff, .. }
            | Term::Ablation { coeff, .. }
            | Term::UnitAblation { coeff, .. } => *coeff,
            Term::Manifold { along, .. } => *along,
        }
    }

    /// The control the term fires under, given the steering's default.
    pub fn control<'a>(&'a self, default: &'a Control) -> &'a Control {
        match self {
            Term::Vector { control, .. } => control.as_ref().unwrap_or(default),
            Term::Projected { control, .. }
            | Term::Ablation { control, .. }
            | Term::UnitAblation { control, .. }
            | Term::Manifold { control, .. } => control,
        }
    }
}

/// One keyed term.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub key: String,
    pub term: Term,
}

/// A steering: its terms in written order, keyed by registry key, and the
/// control a bare vector term inherits ([`Control::BOTH`] when JSON omits it).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Steering {
    pub terms: Vec<Entry>,
    #[serde(default)]
    pub control: Control,
}

impl Steering {
    pub fn new(terms: Vec<Entry>) -> Steering {
        Steering {
            terms,
            control: Control::BOTH,
        }
    }

    pub fn get(&self, key: &str) -> Option<&Term> {
        self.terms.iter().find(|e| e.key == key).map(|e| &e.term)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clauses_split_and_render() {
        assert_eq!(
            split_layer_clause("x{5,4}").unwrap(),
            ("x", LayerScope::Indices(vec![4, 5]))
        );
        assert_eq!(
            split_layer_clause("x{all}").unwrap(),
            ("x", LayerScope::Fitted)
        );
        assert_eq!(split_layer_clause("x").unwrap(), ("x", LayerScope::Fitted));
        assert_eq!(
            split_layer_clause("x}").unwrap_err().message,
            "steering key 'x}' has an unopened layer clause"
        );
        assert_eq!(LayerScope::Indices(vec![9, 4, 5]).clause(), "{4-5,9}");
    }

    #[test]
    fn repr_names_every_field() {
        assert_eq!(
            Control::when("a.b", Cmp::Gt, 0.4).py_repr(),
            "Trigger(prompt=False, generated=True, thinking=True, response=True, first_n=None, \
             after_n=None, gate=ProbeGate(probe='a.b', op='>', threshold=0.4))"
        );
    }
}
