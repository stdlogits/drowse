//! The offline merge subset of the grammar (`drowse manifold bake`).
//!
//! A merge expression is namespace-qualified additive scalar terms joined by
//! `+` / `-`. Dynamic terms and projections are refused: a live `~` / `|`
//! is Mahalanobis-only and needs an identity-matched model whitener, so an
//! offline Euclidean substitute would change what it means.

use serde::Serialize;

use crate::error::{CoreError, ErrorKind, Result};
use crate::grammar::{Shape, parse_terms, trigger_name};
use crate::pyfmt::strip;

/// One merge component: `<namespace>/<name>[:<variant>]` and its coefficient.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MergeTerm {
    pub namespace: String,
    pub name: String,
    pub variant: String,
    pub coeff: f64,
}

fn merge_error(message: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::Merge, message)
}

/// Parse an additive merge expression into its components.
pub fn merge_terms(expression: &str) -> Result<Vec<MergeTerm>> {
    if strip(expression).is_empty() {
        return Err(merge_error("merge requires at least one component"));
    }
    let terms =
        parse_terms(expression).map_err(|e| merge_error(format!("merge expression: {e}")))?;
    terms
        .into_iter()
        .map(|term| {
            if term.ablation {
                return Err(merge_error(
                    "merge expressions cannot bake dynamic mean-ablation terms ('!')",
                ));
            }
            if term.coeffs.len() != 1 {
                return Err(merge_error(
                    "merge expressions require one scalar coefficient per term",
                ));
            }
            if let Some(control) = &term.control {
                let clause = trigger_name(control).unwrap_or_else(|_| control.py_repr());
                return Err(merge_error(format!(
                    "merge expressions do not accept triggers (got @{clause})"
                )));
            }
            if term.layers.is_some() {
                return Err(merge_error(
                    "merge expressions are layer-agnostic and take no layer clause ('{…}'); \
                     scope the baked manifold when steering it",
                ));
            }
            match term.selector.shape {
                Shape::Position { .. } => {
                    return Err(merge_error(
                        "merge expressions cannot bake manifold-position ('%') terms",
                    ));
                }
                Shape::Projection { .. } => {
                    return Err(merge_error(
                        "offline merge cannot bake projection operators; live '~' and '|' \
                         require an identity-matched Mahalanobis whitener",
                    ));
                }
                Shape::Plain => {}
            }
            let base = term.selector.base;
            let Some(namespace) = base.namespace else {
                return Err(merge_error(format!(
                    "merge component '{0}' must be namespace-qualified (e.g. 'default/{0}')",
                    base.concept
                )));
            };
            Ok(MergeTerm {
                namespace,
                name: base.concept,
                variant: base.variant,
                coeff: term.coeffs[0],
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_the_additive_subset() {
        let terms = merge_terms("0.5 default/happy - 0.3 alice/sad:sae").unwrap();
        assert_eq!(terms.len(), 2);
        assert_eq!(terms[1].coeff, -0.3);
        assert_eq!(terms[1].variant, "sae");
    }

    #[test]
    fn refuses_the_rest() {
        let message = |text: &str| merge_terms(text).unwrap_err().message;
        assert!(message("!default/a").contains("mean-ablation"));
        assert!(message("0.1,0.2 default/a").contains("one scalar"));
        assert_eq!(
            message("default/a@response"),
            "merge expressions do not accept triggers (got @response)"
        );
        assert!(message("default/a{4}").contains("layer clause"));
        assert!(message("default/m%x").contains("manifold-position"));
        assert!(message("default/a~default/b").contains("projection"));
        assert!(message("a").contains("namespace-qualified"));
        assert_eq!(
            message("default/a{4"),
            "merge expression: unterminated layer clause; close it with '}' (col 9)"
        );
        assert_eq!(message("  "), "merge requires at least one component");
    }
}
