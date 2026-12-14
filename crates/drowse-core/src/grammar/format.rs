//! The formatter: the IR back to canonical text, whole or term by term.

use serde::Serialize;

use crate::error::{CoreError, Result};
use crate::ir::{
    Control, LayerScope, Position, ProbeGate, ProjOp, Steering, Term, split_layer_clause,
};
use crate::pyfmt::fmt_g;

/// What a term does, for a client showing it as a chip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TermOp {
    Push,
    Ablate,
    Project,
    Position,
}

impl TermOp {
    pub fn as_str(self) -> &'static str {
        match self {
            TermOp::Push => "push",
            TermOp::Ablate => "ablate",
            TermOp::Project => "project",
            TermOp::Position => "position",
        }
    }
}

/// A trigger window's preset name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Both,
    Before,
    Response,
    After,
    Thinking,
}

impl Phase {
    pub fn as_str(self) -> &'static str {
        match self {
            Phase::Both => "both",
            Phase::Before => "before",
            Phase::Response => "response",
            Phase::After => "after",
            Phase::Thinking => "thinking",
        }
    }

    /// The preset a gate-free window equals, if any.
    pub fn of(window: &Control) -> Option<Phase> {
        [
            (Control::BOTH, Phase::Both),
            (Control::AFTER_THINKING, Phase::After),
            (Control::PROMPT_ONLY, Phase::Before),
            (Control::THINKING_ONLY, Phase::Thinking),
            (Control::GENERATED_ONLY, Phase::Response),
        ]
        .into_iter()
        .find_map(|(preset, phase)| (*window == preset).then_some(phase))
    }
}

/// A projection's operands.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Projection {
    pub base: String,
    pub operator: ProjOp,
    pub onto: String,
}

/// One term of a steering, in order: its text as [`format_expr`] writes it
/// (its leading sign included) and its fields, enough for a client to show
/// it as a chip without a parser.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TermPart {
    pub text: String,
    pub op: TermOp,
    /// The selector alone: `default/deceptive:sae`, `jlens/#12`,
    /// `neuron/L8n344`, a projection's `a~b`, a position's manifold.
    pub target: String,
    /// A position's `along`.
    pub coeff: f64,
    /// A position's collapse; 0 otherwise.
    pub onto: f64,
    pub position: Option<Position>,
    pub layers: LayerScope,
    /// The `@` clause without the `@`; `None` for both phases.
    pub trigger: Option<String>,
    /// The window's preset; `None` for a counted window.
    pub phase: Option<Phase>,
    pub first_n: Option<u32>,
    pub after_n: Option<u32>,
    pub gate: Option<ProbeGate>,
    pub projection: Option<Projection>,
}

/// A gate-free window's grammar form: a preset or a counted window; `None`
/// for a hand-built combination no factory makes.
fn phase_name(window: &Control) -> Option<String> {
    if let Some(phase) = Phase::of(window) {
        return Some(phase.as_str().to_owned());
    }
    if let Some(n) = window.first_n
        && *window == Control::first(n)
    {
        return Some(format!("first:{n}"));
    }
    if let Some(n) = window.after_n
        && *window == Control::after(n)
    {
        return Some(format!("after:{n}"));
    }
    None
}

fn no_form(control: &Control) -> CoreError {
    CoreError::expr(format!(
        "trigger {} has no steering-expression form; it is programmatic-only and cannot be \
         rendered to a string",
        control.py_repr()
    ))
}

/// A threshold: `%g`, a negative one with its minus in-line.
fn fmt_number(x: f64) -> String {
    if x < 0.0 {
        format!("-{}", fmt_g(x.abs()))
    } else {
        fmt_g(x)
    }
}

/// A control's `@` clause without the `@`. A bare gate is the
/// `GENERATED_ONLY` window with a gate, so it renders without a phase.
pub fn trigger_name(control: &Control) -> Result<String> {
    let Some(gate) = &control.gate else {
        return phase_name(control).ok_or_else(|| no_form(control));
    };
    let gate_text = format!(
        "when:{}{}{}",
        gate.probe,
        gate.op.as_str(),
        fmt_number(gate.threshold)
    );
    let window = control.window_only();
    if window == Control::GENERATED_ONLY {
        return Ok(gate_text);
    }
    let phase = phase_name(&window).ok_or_else(|| no_form(control))?;
    Ok(format!("{phase}&{gate_text}"))
}

fn with_trigger(mut body: String, control: &Control) -> Result<String> {
    if !control.is_both() {
        body.push('@');
        body.push_str(&trigger_name(control)?);
    }
    Ok(body)
}

/// `!t`, `-!t` or `c !t` (full strength spelled bare), then the trigger.
fn fmt_bang(target: &str, coeff: f64, control: &Control) -> Result<String> {
    let body = if coeff == 1.0 {
        format!("!{target}")
    } else if coeff == -1.0 {
        format!("-!{target}")
    } else {
        format!("{} !{target}", fmt_g(coeff))
    };
    with_trigger(body, control)
}

/// A position's coefficients in the shortest form they collapse to: one
/// value when `onto` is zero, else two with `onto` written relative to
/// `along`'s sign (the parser applies the leading sign to the whole run; the
/// sign bit, so `-0` counts as negative).
fn fmt_manifold_coeffs(along: f64, onto: f64) -> String {
    if onto == 0.0 {
        fmt_g(along)
    } else {
        let literal = if along.is_sign_negative() {
            -onto
        } else {
            onto
        };
        format!("{},{}", fmt_g(along), fmt_g(literal))
    }
}

#[allow(clippy::too_many_arguments)]
fn part(
    text: String,
    op: TermOp,
    target: String,
    (coeff, onto): (f64, f64),
    position: Option<Position>,
    layers: LayerScope,
    control: &Control,
    projection: Option<Projection>,
) -> Result<TermPart> {
    let window = control.window_only();
    let trigger = if control.is_both() {
        None
    } else {
        Some(trigger_name(control)?)
    };
    Ok(TermPart {
        text,
        op,
        target,
        coeff,
        onto,
        position,
        layers,
        trigger,
        phase: Phase::of(&window),
        first_n: window.first_n,
        after_n: window.after_n,
        gate: control.gate.clone(),
        projection,
    })
}

/// Every term of `steering` in order, each as a [`TermPart`].
pub fn term_parts(steering: &Steering) -> Result<Vec<TermPart>> {
    steering
        .terms
        .iter()
        .map(|entry| match &entry.term {
            Term::Ablation {
                coeff,
                control,
                target,
                layers,
            } => part(
                fmt_bang(&format!("{target}{}", layers.clause()), *coeff, control)?,
                TermOp::Ablate,
                target.clone(),
                (*coeff, 0.0),
                None,
                layers.clone(),
                control,
                None,
            ),
            Term::UnitAblation {
                unit,
                coeff,
                control,
            } => part(
                fmt_bang(&unit.qualified(), *coeff, control)?,
                TermOp::Ablate,
                unit.qualified(),
                (*coeff, 0.0),
                None,
                LayerScope::Fitted,
                control,
                None,
            ),
            Term::Projected {
                coeff,
                control,
                operator,
                base,
                onto,
                layers,
            } => {
                let target = format!("{base}{}{onto}", operator.as_str());
                let text = with_trigger(
                    format!("{} {target}{}", fmt_g(*coeff), layers.clause()),
                    control,
                )?;
                part(
                    text,
                    TermOp::Project,
                    target,
                    (*coeff, 0.0),
                    None,
                    layers.clone(),
                    control,
                    Some(Projection {
                        base: base.clone(),
                        operator: *operator,
                        onto: onto.clone(),
                    }),
                )
            }
            Term::Manifold {
                along,
                onto,
                control,
                manifold,
                position,
                layers,
            } => {
                let text = with_trigger(
                    format!(
                        "{} {manifold}%{}{}",
                        fmt_manifold_coeffs(*along, *onto),
                        position.text(),
                        layers.clause()
                    ),
                    control,
                )?;
                part(
                    text,
                    TermOp::Position,
                    manifold.clone(),
                    (*along, *onto),
                    Some(position.clone()),
                    layers.clone(),
                    control,
                    None,
                )
            }
            Term::Vector { coeff, control } => {
                let control = control.as_ref().unwrap_or(&steering.control);
                let (target, layers) = split_layer_clause(&entry.key)?;
                let text = with_trigger(format!("{} {}", fmt_g(*coeff), entry.key), control)?;
                part(
                    text,
                    TermOp::Push,
                    target.to_owned(),
                    (*coeff, 0.0),
                    None,
                    layers,
                    control,
                    None,
                )
            }
        })
        .collect()
}

/// Join term texts as [`format_expr`] does: ` + ` between terms, ` - ` before
/// a negative one.
pub fn join_terms<'a>(texts: impl IntoIterator<Item = &'a str>) -> String {
    let mut out = String::new();
    for (i, text) in texts.into_iter().enumerate() {
        if i == 0 {
            out.push_str(text);
        } else if let Some(rest) = text.strip_prefix('-') {
            out.push_str(" - ");
            out.push_str(crate::pyfmt::lstrip(rest));
        } else {
            out.push_str(" + ");
            out.push_str(text);
        }
    }
    out
}

/// The canonical text of `steering`. `parse_expr(format_expr(s)) == s` for
/// every IR the parser produces and every control built from presets,
/// counted windows and gates; any other hand-built control has no form and
/// is an error.
pub fn format_expr(steering: &Steering) -> Result<String> {
    let parts = term_parts(steering)?;
    Ok(join_terms(parts.iter().map(|p| p.text.as_str())))
}
