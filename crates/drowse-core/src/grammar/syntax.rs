//! The syntax tree: an expression's terms as written, before resolution.
//!
//! [`fold`](super::fold) turns it into the IR; the offline merge
//! ([`crate::bake`]) and [`referenced_selectors`](super::referenced_selectors)
//! walk it directly, since they need the atoms as typed.

use serde::Serialize;

use crate::ir::{Control, LayerScope, Position, ProjOp};

/// `[namespace "/"] name ["." name] [":" variant]`, as typed. A unit's name
/// is already canonical (`mlp344` after `L8/`); every other name is verbatim.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Atom {
    pub namespace: Option<String>,
    pub concept: String,
    /// `raw` unless a `:variant` was written.
    pub variant: String,
    pub col: usize,
}

/// What follows a selector's base atom.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Shape {
    Plain,
    Projection { operator: ProjOp, onto: Atom },
    Position { position: Position },
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Selector {
    pub base: Atom,
    pub shape: Shape,
}

impl Selector {
    pub fn onto(&self) -> Option<&Atom> {
        match &self.shape {
            Shape::Projection { onto, .. } => Some(onto),
            _ => None,
        }
    }
}

/// A `{…}` clause as written: `all`, `workspace` or the sorted indices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WrittenLayers {
    All,
    Workspace,
    Indices(Vec<u32>),
}

impl WrittenLayers {
    /// The term's scope: `{all}` is no clause at all.
    pub fn scope(&self) -> LayerScope {
        match self {
            WrittenLayers::All => LayerScope::Fitted,
            WrittenLayers::Workspace => LayerScope::Workspace,
            WrittenLayers::Indices(indices) => LayerScope::Indices(indices.clone()),
        }
    }
}

impl Serialize for WrittenLayers {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            WrittenLayers::All => serializer.serialize_str("all"),
            WrittenLayers::Workspace => serializer.serialize_str("workspace"),
            WrittenLayers::Indices(indices) => indices.serialize(serializer),
        }
    }
}

/// One term as written.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SyntaxTerm {
    /// The comma run, each value carrying the term's sign (`-0.6,0.3` is
    /// `[-0.6, -0.3]`); one value, the default, when none was written.
    pub coeffs: Vec<f64>,
    pub selector: Selector,
    /// The `@` clause; `None` without one.
    pub control: Option<Control>,
    pub ablation: bool,
    /// The `{…}` clause; `None` without one.
    pub layers: Option<WrittenLayers>,
}

impl SyntaxTerm {
    /// The representative coefficient, the run's first value.
    pub fn coeff(&self) -> f64 {
        self.coeffs[0]
    }

    pub fn scope(&self) -> LayerScope {
        self.layers
            .as_ref()
            .map_or(LayerScope::Fitted, WrittenLayers::scope)
    }
}
