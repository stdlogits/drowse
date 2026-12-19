//! Naming rules: the concept slug, the bipolar join, reserved namespaces and
//! unit references. Pure string rules, shared by the grammar, the selector
//! ladder and every host.

use std::fmt;

use serde::Serialize;

use crate::error::{CoreError, ErrorKind, Result};

/// Joins the two poles of a bipolar concept (`formal.casual`).
pub const BIPOLAR_SEP: char = '.';

/// Namespaces whose atoms name instrument units (J-/S-lens tokens, SAE
/// features), not fitted concepts: their names skip slug canonicalization and
/// take no variant, and no manifold may live under one. A unit namespace, a
/// layer (`L8/`), is reserved too: [`is_reserved_namespace`].
pub const RESERVED_NAMESPACES: [&str; 3] = ["jlens", "sae", "slens"];

/// A unit atom's namespace is its layer, `L<digits>` (`L8/mlp344`), as
/// neuron-lens.com addresses units.
pub fn is_unit_namespace(namespace: &str) -> bool {
    namespace.strip_prefix('L').is_some_and(is_digits)
}

pub fn is_reserved_namespace(namespace: &str) -> bool {
    RESERVED_NAMESPACES.contains(&namespace) || is_unit_namespace(namespace)
}

fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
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

/// The unit kinds neuron-lens catalogs. A unit is written as neuron-lens.com
/// addresses it, `L<layer>/<id>`: a neuron's id in lower case, its kind and
/// index (`L8/mlp344`), a block's in capitals, named by the weights it owns
/// (a head `L20/Q17`, an expert `L24/MLP17`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UnitKind {
    /// An MLP neuron, a coordinate of the MLP's down projection's input
    /// (`L8/mlp344`).
    Mlp,
    /// A head of the token mixer: an attention layer's Q head (`L20/Q17`), a
    /// Gated DeltaNet's V head (`L21/V19`).
    Head,
    /// An OV neuron, a coordinate of a gated mixer's output (`L3/ov165`).
    Ov,
    /// A QK neuron, a key channel of a Gated DeltaNet layer (`L7/qk440`).
    Qk,
    /// A routed expert, an MLP of its own (`L24/MLP17`).
    Expert,
}

impl UnitKind {
    pub const ALL: [UnitKind; 5] = [
        UnitKind::Mlp,
        UnitKind::Head,
        UnitKind::Ov,
        UnitKind::Qk,
        UnitKind::Expert,
    ];

    /// The kind's name on the wire (`mlp`, `head`, `ov`, `qk`, `expert`).
    pub fn name(self) -> &'static str {
        match self {
            UnitKind::Mlp => "mlp",
            UnitKind::Head => "head",
            UnitKind::Ov => "ov",
            UnitKind::Qk => "qk",
            UnitKind::Expert => "expert",
        }
    }

    /// The kind in a message's words.
    pub fn noun(self) -> &'static str {
        match self {
            UnitKind::Mlp => "MLP neuron",
            UnitKind::Head => "head",
            UnitKind::Ov => "OV neuron",
            UnitKind::Qk => "QK neuron",
            UnitKind::Expert => "expert",
        }
    }

    pub fn example(self) -> &'static str {
        match self {
            UnitKind::Mlp => "L8/mlp344",
            UnitKind::Head => "L20/Q17",
            UnitKind::Ov => "L3/ov165",
            UnitKind::Qk => "L7/qk440",
            UnitKind::Expert => "L24/MLP17",
        }
    }

    pub fn from_name(name: &str) -> Option<UnitKind> {
        UnitKind::ALL.into_iter().find(|kind| kind.name() == name)
    }

    /// A `+` term pushes along the unit's write; a head and an expert have no
    /// single write direction, and a QK neuron writes its layer's recurrent
    /// state, so those only ablate. `None` when the kind pushes.
    pub fn unpushable_reason(self) -> Option<&'static str> {
        match self {
            UnitKind::Head => Some("a head has no single write direction"),
            UnitKind::Expert => Some("an expert has no single write direction"),
            UnitKind::Qk => {
                Some("a QK neuron writes its layer's recurrent state, not the residual")
            }
            UnitKind::Mlp | UnitKind::Ov => None,
        }
    }
}

/// An id's kind token, the kind it names and whether it is a Gated
/// DeltaNet's head. Case is part of the token: `mlp344` is an MLP neuron,
/// `MLP17` an expert.
const TOKENS: [(&str, UnitKind, bool); 6] = [
    ("mlp", UnitKind::Mlp, false),
    ("ov", UnitKind::Ov, false),
    ("qk", UnitKind::Qk, false),
    ("Q", UnitKind::Head, false),
    ("V", UnitKind::Head, true),
    ("MLP", UnitKind::Expert, false),
];

/// One unit: its kind, its layer and its index within the layer. It
/// serializes as its name (`L8/mlp344`), which carries all four fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UnitRef {
    pub kind: UnitKind,
    pub layer: u32,
    pub index: u32,
    /// A head's: a Gated DeltaNet layer's V head rather than an attention
    /// layer's Q head. False for every other kind.
    pub deltanet: bool,
}

impl UnitRef {
    /// The id's kind token: `mlp`, `ov`, `qk`, `Q` or `V` (a head), `MLP`
    /// (an expert).
    pub fn token(&self) -> &'static str {
        TOKENS
            .iter()
            .find(|(_, kind, deltanet)| *kind == self.kind && *deltanet == self.deltanet)
            .map_or("?", |(token, ..)| token)
    }
}

impl fmt::Display for UnitRef {
    /// The canonical name, `L<layer>/<token><index>` (`L8/mlp344`).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "L{}/{}{}", self.layer, self.token(), self.index)
    }
}

impl Serialize for UnitRef {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

/// The help every malformed unit's error ends with.
pub const UNIT_FORM: &str = "write L<layer>/ then mlp, ov or qk and a neuron's index \
     (L8/mlp344), Q or V and a head's (L20/Q17; V on a Gated DeltaNet layer), or MLP and \
     an expert's (L24/MLP17)";

/// Parse a unit atom's namespace and name (`L8`, `mlp344`; leading zeros
/// dropped). The kind token's case is exact. Whether the unit exists, and a
/// head's letter matches its layer, is checked against the model, not here.
/// A layer or index past `u32` counts as malformed.
pub fn parse_unit_ref(namespace: &str, name: &str) -> Result<UnitRef> {
    let malformed = || {
        CoreError::new(
            ErrorKind::UnitRef,
            format!("'{namespace}/{name}' names no unit; {UNIT_FORM}"),
        )
    };
    if !is_unit_namespace(namespace) {
        return Err(malformed());
    }
    let layer = namespace[1..].parse().map_err(|_| malformed())?;
    let at = name
        .find(|c: char| c.is_ascii_digit())
        .unwrap_or(name.len());
    let (token, index) = name.split_at(at);
    let Some(&(_, kind, deltanet)) = TOKENS.iter().find(|(t, ..)| *t == token) else {
        return Err(malformed());
    };
    if !is_digits(index) {
        return Err(malformed());
    }
    let index = index.parse().map_err(|_| malformed())?;
    Ok(UnitRef {
        kind,
        layer,
        index,
        deltanet,
    })
}

/// Parse a whole unit name, `L<layer>/<id>` (`L8/mlp344`).
pub fn parse_unit(text: &str) -> Result<UnitRef> {
    match text.split_once('/') {
        Some((namespace, name)) => parse_unit_ref(namespace, name),
        None => Err(CoreError::new(
            ErrorKind::UnitRef,
            format!("'{text}' names no unit; {UNIT_FORM}"),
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
        let unit = parse_unit_ref("L08", "mlp0344").unwrap();
        assert_eq!(unit.to_string(), "L8/mlp344");
        assert_eq!(unit.kind, UnitKind::Mlp);
        let cases = [
            ("L20", "Q17", UnitKind::Head, false),
            ("L21", "V19", UnitKind::Head, true),
            ("L3", "ov165", UnitKind::Ov, false),
            ("L7", "qk440", UnitKind::Qk, false),
            ("L24", "MLP17", UnitKind::Expert, false),
        ];
        for (ns, name, kind, deltanet) in cases {
            let unit = parse_unit_ref(ns, name).unwrap();
            assert_eq!((unit.kind, unit.deltanet), (kind, deltanet));
            assert_eq!(unit.to_string(), format!("{ns}/{name}"));
        }
        for kind in UnitKind::ALL {
            let (ns, name) = kind.example().split_once('/').unwrap();
            assert_eq!(parse_unit_ref(ns, name).unwrap().kind, kind);
        }
        for (ns, name) in [
            ("L8", "Mlp344"),
            ("L8", "n344"),
            ("L21", "QK9"),
            ("L8", "mlp"),
            ("L8", "344"),
            ("l8", "mlp344"),
            ("L", "mlp344"),
            ("L99999999999", "mlp1"),
        ] {
            assert!(parse_unit_ref(ns, name).is_err(), "{ns}/{name}");
        }
        let err = parse_unit_ref("neuron", "L1n1").unwrap_err();
        assert!(
            err.message
                .starts_with("'neuron/L1n1' names no unit; write L<layer>/")
        );
        assert!(is_unit_namespace("L0") && !is_unit_namespace("L") && !is_unit_namespace("l3"));
        assert!(is_reserved_namespace("L12") && is_reserved_namespace("sae"));
        assert!(!is_reserved_namespace("neuron"));
        assert_eq!(parse_unit("L21/V19").unwrap().to_string(), "L21/V19");
        assert!(
            parse_unit("mlp344")
                .unwrap_err()
                .message
                .starts_with("'mlp344' names no unit")
        );
    }
}
