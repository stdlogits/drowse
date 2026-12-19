//! Naming rules: the concept slug, the bipolar join, reserved namespaces and
//! unit references. Pure string rules, shared by the grammar, the selector
//! ladder and every host.

use std::fmt;

use serde::Serialize;

use crate::error::{CoreError, ErrorKind, Result};

/// Joins the two poles of a bipolar concept (`formal.casual`).
pub const BIPOLAR_SEP: char = '.';

/// The unit namespaces, one per kind neuron-lens catalogs, sorted.
pub const UNIT_NAMESPACES: [&str; 5] = ["attn", "expert", "head", "neuron", "query"];

/// Namespaces whose atoms name instrument units (J-/S-lens tokens, SAE
/// features, the model's units), not fitted concepts: their names skip slug
/// canonicalization and take no variant, and no manifold may live under one.
pub const RESERVED_NAMESPACES: [&str; 8] = [
    "attn", "expert", "head", "jlens", "neuron", "query", "sae", "slens",
];

pub fn is_unit_namespace(namespace: &str) -> bool {
    UNIT_NAMESPACES.contains(&namespace)
}

pub fn is_reserved_namespace(namespace: &str) -> bool {
    RESERVED_NAMESPACES.contains(&namespace)
}

/// Collapse every run outside `[a-z0-9]` of the lower-cased, stripped text to
/// `_`, then trim `_` from both ends. Never yields the bipolar separator.
pub fn slug(s: &str) -> String {
    let lowered = crate::pyfmt::strip(s).to_lowercase();
    let mut out = String::with_capacity(lowered.len());
    let mut in_run = false;
    for c in lowered.chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            out.push(c);
            in_run = false;
        } else if !in_run {
            out.push('_');
            in_run = true;
        }
    }
    out.trim_matches('_').to_owned()
}

/// The canonical on-disk name of a concept: its slug, or two slugs joined by
/// `.` when it has a `baseline` or is already a pre-joined `a.b` (each side
/// slugged on its own, split at the first `.`).
pub fn canonical_concept_name(concept: &str, baseline: Option<&str>) -> String {
    match baseline {
        Some(baseline) => format!("{}{BIPOLAR_SEP}{}", slug(concept), slug(baseline)),
        None => match concept.split_once(BIPOLAR_SEP) {
            Some((pos, neg)) => format!("{}{BIPOLAR_SEP}{}", slug(pos), slug(neg)),
            None => slug(concept),
        },
    }
}

/// The unit kinds neuron-lens catalogs, each with its letter in a reference
/// (`attn/L3a165`): the letters neuron-lens.com addressed units by before it
/// renamed its kinds (drowse maps a unit to the site's address itself).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UnitKind {
    /// An MLP neuron (`neuron/L8n344`).
    Neuron,
    /// A head of the token mixer (`head/L20h17`).
    Head,
    /// An OV neuron, a coordinate of a gated mixer's output (`attn/L3a165`).
    Attn,
    /// A QK neuron of a Gated DeltaNet layer (`query/L7q440`).
    Query,
    /// A routed expert (`expert/L5e12`).
    Expert,
}

impl UnitKind {
    pub const ALL: [UnitKind; 5] = [
        UnitKind::Neuron,
        UnitKind::Head,
        UnitKind::Attn,
        UnitKind::Query,
        UnitKind::Expert,
    ];

    pub fn namespace(self) -> &'static str {
        match self {
            UnitKind::Neuron => "neuron",
            UnitKind::Head => "head",
            UnitKind::Attn => "attn",
            UnitKind::Query => "query",
            UnitKind::Expert => "expert",
        }
    }

    pub fn letter(self) -> char {
        match self {
            UnitKind::Neuron => 'n',
            UnitKind::Head => 'h',
            UnitKind::Attn => 'a',
            UnitKind::Query => 'q',
            UnitKind::Expert => 'e',
        }
    }

    pub fn example(self) -> &'static str {
        match self {
            UnitKind::Neuron => "L8n344",
            UnitKind::Head => "L20h17",
            UnitKind::Attn => "L3a165",
            UnitKind::Query => "L7q440",
            UnitKind::Expert => "L5e12",
        }
    }

    pub fn from_namespace(namespace: &str) -> Option<UnitKind> {
        UnitKind::ALL
            .into_iter()
            .find(|kind| kind.namespace() == namespace)
    }

    /// A `+` term pushes along the unit's write; a head and an expert have no
    /// single write direction, and a QK neuron writes its layer's recurrent
    /// state, so those only ablate. `None` when the kind pushes.
    pub fn unpushable_reason(self) -> Option<&'static str> {
        match self {
            UnitKind::Head => Some("a head has no single write direction"),
            UnitKind::Expert => Some("an expert has no single write direction"),
            UnitKind::Query => {
                Some("a QK neuron writes its layer's recurrent state, not the residual")
            }
            UnitKind::Neuron | UnitKind::Attn => None,
        }
    }
}

/// One unit: its kind, its layer and its index within the layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct UnitRef {
    pub kind: UnitKind,
    pub layer: u32,
    pub index: u32,
}

impl UnitRef {
    /// The namespaced atom, `<namespace>/L<layer><letter><index>`.
    pub fn qualified(&self) -> String {
        format!("{}/{self}", self.kind.namespace())
    }
}

impl fmt::Display for UnitRef {
    /// The canonical name, `L<layer><letter><index>`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "L{}{}{}", self.layer, self.kind.letter(), self.index)
    }
}

/// `L<digits><letter><digits>`, any letter case for the `L` and the letter,
/// ASCII digits; `None` unless the whole text matches. A layer or index past
/// `u32` counts as malformed.
fn split_unit(text: &str) -> Option<(u32, char, u32)> {
    let rest = text.strip_prefix(['L', 'l'])?;
    let letter_at = rest.find(|c: char| !c.is_ascii_digit())?;
    let (layer, rest) = rest.split_at(letter_at);
    let mut chars = rest.chars();
    let letter = chars.next()?;
    let index = chars.as_str();
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !letter.is_ascii_alphabetic() || !digits(layer) || !digits(index) {
        return None;
    }
    Some((layer.parse().ok()?, letter, index.parse().ok()?))
}

/// Parse the name after a unit namespace (`L8n344`, any letter case, leading
/// zeros dropped). The letter must be the namespace's. Whether the unit
/// exists is checked against the model, not here.
pub fn parse_unit_ref(namespace: &str, text: &str) -> Result<UnitRef> {
    let Some(kind) = UnitKind::from_namespace(namespace) else {
        return Err(CoreError::new(
            ErrorKind::UnitRef,
            format!(
                "'{namespace}/' is not a unit namespace (units: {})",
                UNIT_NAMESPACES.join(", ")
            ),
        ));
    };
    match split_unit(text) {
        Some((layer, letter, index)) if letter.to_ascii_lowercase() == kind.letter() => {
            Ok(UnitRef { kind, layer, index })
        }
        _ => Err(CoreError::new(
            ErrorKind::UnitRef,
            format!(
                "'{namespace}/{text}' is not a well-formed {namespace}/ name; write \
                 L<layer>{}<index> (e.g. '{namespace}/{}')",
                kind.letter(),
                kind.example()
            ),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slugs() {
        assert_eq!(slug("  High-Context "), "high_context");
        assert_eq!(slug("__a  b__"), "a_b");
        assert_eq!(slug("Ünïcode"), "n_code");
        assert_eq!(
            canonical_concept_name("Happy.Very Sad", None),
            "happy.very_sad"
        );
        assert_eq!(canonical_concept_name("a", Some("B c")), "a.b_c");
    }

    #[test]
    fn unit_refs() {
        let unit = parse_unit_ref("neuron", "l08N0344").unwrap();
        assert_eq!(unit.to_string(), "L8n344");
        assert_eq!(unit.qualified(), "neuron/L8n344");
        assert!(parse_unit_ref("neuron", "L8h344").is_err());
        assert!(parse_unit_ref("neuron", "8").is_err());
        assert!(parse_unit_ref("neuron", "L8n").is_err());
        assert!(parse_unit_ref("neuron", "L99999999999n1").is_err());
        let err = parse_unit_ref("bogus", "L1n1").unwrap_err();
        assert_eq!(
            err.message,
            "'bogus/' is not a unit namespace (units: attn, expert, head, neuron, query)"
        );
    }
}
