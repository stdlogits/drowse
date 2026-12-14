//! The steering IR: what an expression means once parsed and folded.
//!
//! A [`Steering`] is an ordered map from registry key to [`Term`], plus the
//! default [`Control`] its bare vector terms inherit. Python mirrors it as the
//! frozen `Steering` dataclass and its term classes; the wasm build hands it
//! to drowse.ai as JSON.

use serde::Serialize;

use crate::error::{CoreError, Result};
use crate::layers::{LayerSelection, format_layer_indices, parse_layer_selector};
use crate::pyfmt::{bool_repr, float_repr, str_repr};

/// A probe gate's comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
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
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ProbeGate {
    pub probe: String,
    pub op: Cmp,
    pub threshold: f64,
}

/// When a term fires: Python's `Trigger`, as data.
///
/// `prompt` covers the prefill; `generated` every decode step, narrowed by
/// `thinking` / `response` to the phase the step is in; `first_n` / `after_n`
/// window decode steps by `gen_step`; `gate` requires a probe reading. A
/// gate never fires in the prefill. Evaluating a control per forward is
/// stage 3 (`Program::frame`); Python's `Trigger.active` does it until then.
#[derive(Clone, Debug, PartialEq, Serialize)]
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

    /// The first `n` generated tokens (`@first:N`).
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayerScope {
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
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

/// One term of a [`Steering`].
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
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Entry {
    pub key: String,
    pub term: Term,
}

/// A steering: its terms in written order, keyed by registry key, and the
/// control a bare vector term inherits.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Steering {
    pub terms: Vec<Entry>,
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
