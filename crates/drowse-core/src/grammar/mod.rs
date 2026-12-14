//! The steering expression grammar, shared by every surface (Python, YAML,
//! HTTP, CLI, loom recipes and drowse.ai).
//!
//! ```text
//! expr       := [sign] term (sign term)*
//! sign       := "+" | "-"
//! term       := [coeffs ["*"]] ["!"] selector ["{" layers "}"] ["@" trigger]
//! coeffs     := NUM ["," signed_num]           # 2 values only on a % term: along,onto
//! layers     := <layers::parse_layer_selector>  # INT | INT "-" INT, comma-joined; all | workspace
//! selector   := atom [("~" | "|") atom | "%" position]
//! position   := signed_num ("," signed_num)* | IDENT
//! atom       := ("jlens" | "slens") "/" "#" INT
//!             | "sae" "/" INT
//!             | ("neuron" | "head" | "attn" | "query" | "expert") "/" UNIT
//!             | [IDENT "/"] IDENT ["." IDENT] [":" IDENT]
//! trigger    := phase ["&" gate] | gate
//! phase      := preset | ("first" | "after") ":" INT
//! preset     := both | before | prompt | after | thinking | response | generated
//! gate       := "when" ":" probe op signed_num
//! probe      := [IDENT "/"] pname ( ":" ("fraction" | "membership")
//!                                  | ("@" | "~") IDENT
//!                                  | ["." IDENT] ["[" INT "]"] )
//! op         := ">" | ">=" | "<" | "<="
//! ```
//!
//! `drowse/steering/AGENTS.md` documents the semantics; this module is the
//! implementation every host runs.

mod fold;
mod format;
mod lex;
mod parse;
mod syntax;

pub use format::{
    Phase, Projection, TermOp, TermPart, format_expr, join_terms, term_parts, trigger_name,
};
pub use syntax::{Atom, Selector, Shape, SyntaxTerm, WrittenLayers};

use crate::error::{CoreError, Result};
use crate::ir::Steering;
use crate::pyfmt::strip;
use crate::selectors::Atoms;

/// The coefficient of a term written without one.
pub const DEFAULT_COEFF: f64 = 0.5;

/// The coefficient of an ablation written without one: full replacement.
pub const DEFAULT_ABLATION_COEFF: f64 = 1.0;

/// The `%`-with-projection guard and the `!`-with-`%` guard share one text.
pub const MANIFOLD_COMPOSE_MSG: &str =
    "a manifold term does not compose with projection ('~'/'|') or ablation ('!')";

pub const UNIT_COMPOSE_MSG: &str = "a unit atom ('neuron/…', 'head/…', 'attn/…', 'query/…', \
     'expert/…') does not compose with projection ('~'/'|') or a manifold position ('%')";

/// Lex and parse `text` into its terms as written.
pub fn parse_terms(text: &str) -> Result<Vec<SyntaxTerm>> {
    parse::Parser::new(lex::lex(text)?).parse()
}

/// Parse a steering expression into the IR. `namespace` scopes bare-atom
/// resolution; `atoms` supplies the installed manifolds and the session's
/// in-memory profiles, whose exact keys win over the manifold tiers.
pub fn parse_expr(text: &str, namespace: Option<&str>, atoms: &mut dyn Atoms) -> Result<Steering> {
    if strip(text).is_empty() {
        return Err(CoreError::expr("empty steering expression"));
    }
    fold::fold(parse_terms(text)?, namespace, atoms)
}

/// One concept atom as typed: `(namespace, concept, variant)`.
pub type AtomRef = (Option<String>, String, String);

/// Every concept atom in `text` before resolution, so typed namespaces
/// survive (a pack install needs them): a projection contributes base and
/// onto; a `%` term names an artifact, not a concept, and is skipped; a layer
/// clause is never part of an atom.
pub fn referenced_selectors(text: &str) -> Result<Vec<AtomRef>> {
    if strip(text).is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for term in parse_terms(text)? {
        if matches!(term.selector.shape, Shape::Position { .. }) {
            continue;
        }
        for atom in std::iter::once(&term.selector.base).chain(term.selector.onto()) {
            out.push((
                atom.namespace.clone(),
                atom.concept.clone(),
                atom.variant.clone(),
            ));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
