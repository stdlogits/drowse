//! The fold: syntax terms to the IR, resolving atoms and merging repeated
//! keys.

use super::MANIFOLD_COMPOSE_MSG;
use super::syntax::{Atom, Shape, SyntaxTerm};
use crate::error::{CoreError, Result};
use crate::ir::{Control, Entry, LayerScope, Position, ProjOp, Steering, Term};
use crate::naming::{UnitRef, is_reserved_namespace, is_unit_namespace, parse_unit_ref};
use crate::selectors::{Atoms, BareAtom, canonicalize_atom, resolve_bare_atom};

const COMMA_RUN_MSG: &str =
    "comma-separated coefficients are only valid for `manifold % position` terms";
const SPLIT_HINT: &str = "merge triggers explicitly or split into separate Steering entries";

fn with_variant(canonical: String, variant: &str) -> String {
    if variant == "raw" {
        canonical
    } else {
        format!("{canonical}:{variant}")
    }
}

/// The registry key of a vector atom: a reserved namespace keeps its name
/// verbatim; anything else is slugged, prefixed with a typed namespace and
/// suffixed with a non-`raw` variant. The manifold tiers never run here.
pub(crate) fn resolve_atom(atom: &Atom) -> Result<String> {
    if let Some(ns) = atom
        .namespace
        .as_deref()
        .filter(|ns| is_reserved_namespace(ns))
    {
        return Ok(format!("{ns}/{}", atom.concept));
    }
    let raw = if atom.variant == "raw" {
        atom.concept.clone()
    } else {
        format!("{}:{}", atom.concept, atom.variant)
    };
    let (mut canonical, variant) = canonicalize_atom(&raw)?;
    if let Some(ns) = &atom.namespace {
        canonical = format!("{ns}/{canonical}");
    }
    Ok(with_variant(canonical, &variant))
}

/// A manifold atom's key: its name verbatim (a manifold is not a concept),
/// namespace-prefixed when typed, variant-suffixed when not `raw`.
fn resolve_manifold_atom(atom: &Atom) -> String {
    let key = match &atom.namespace {
        Some(ns) => format!("{ns}/{}", atom.concept),
        None => atom.concept.clone(),
    };
    with_variant(key, &atom.variant)
}

/// `(along, onto)` from a one- or two-value run; `onto` defaults off.
fn along_onto(coeffs: &[f64]) -> Result<(f64, f64)> {
    match coeffs {
        [along] => Ok((*along, 0.0)),
        [along, onto] => Ok((*along, *onto)),
        _ => Err(CoreError::expr(format!(
            "a manifold coefficient slot takes 1 or 2 comma-separated values (along, onto); got {}",
            coeffs.len()
        ))),
    }
}

/// The keyed terms being folded, in first-written order.
struct Alphas {
    entries: Vec<Entry>,
}

impl Alphas {
    fn get_mut(&mut self, key: &str) -> Option<&mut Term> {
        self.entries
            .iter_mut()
            .find(|e| e.key == key)
            .map(|e| &mut e.term)
    }

    fn insert(&mut self, key: String, term: Term) {
        self.entries.push(Entry { key, term });
    }

    fn merge_plain(&mut self, key: String, coeff: f64, control: Option<Control>) -> Result<()> {
        // `@both` on a plain term is the default spelled out, so `x@both`
        // and `x` are one IR.
        let control = control.filter(|c| !c.is_both());
        let Some(existing) = self.get_mut(&key) else {
            self.insert(key, Term::Vector { coeff, control });
            return Ok(());
        };
        match existing {
            Term::Vector {
                coeff: prev,
                control: prev_control,
            } if *prev_control == control => {
                *prev += coeff;
                Ok(())
            }
            Term::Projected { .. } => Err(CoreError::expr(format!(
                "concept '{key}' appears both as a plain term and as a projection target; use \
                 distinct references"
            ))),
            _ => Err(CoreError::expr(format!(
                "concept '{key}' appears with conflicting triggers; {SPLIT_HINT}"
            ))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn merge_projected(
        &mut self,
        key: String,
        operator: ProjOp,
        base: String,
        onto: String,
        coeff: f64,
        control: Control,
        layers: LayerScope,
    ) -> Result<()> {
        let Some(existing) = self.get_mut(&key) else {
            self.insert(
                key,
                Term::Projected {
                    coeff,
                    control,
                    operator,
                    base,
                    onto,
                    layers,
                },
            );
            return Ok(());
        };
        let Term::Projected {
            coeff: prev,
            control: prev_control,
            ..
        } = existing
        else {
            return Err(CoreError::expr(format!(
                "projection '{key}' conflicts with a plain entry of the same name"
            )));
        };
        if *prev_control != control {
            return Err(CoreError::expr(format!(
                "projection '{key}' appears with conflicting triggers"
            )));
        }
        *prev += coeff;
        Ok(())
    }

    fn merge_ablation(
        &mut self,
        target: String,
        coeff: f64,
        control: Control,
        layers: LayerScope,
    ) -> Result<()> {
        let key = format!("!{target}{}", layers.clause());
        let Some(existing) = self.get_mut(&key) else {
            self.insert(
                key,
                Term::Ablation {
                    coeff,
                    control,
                    target,
                    layers,
                },
            );
            return Ok(());
        };
        let Term::Ablation {
            coeff: prev,
            control: prev_control,
            ..
        } = existing
        else {
            return Err(CoreError::expr(format!(
                "ablation '{key}' conflicts with a non-ablation entry of the same name"
            )));
        };
        if *prev_control != control {
            return Err(CoreError::expr(format!(
                "ablation '{key}' appears with conflicting triggers; {SPLIT_HINT}"
            )));
        }
        *prev += coeff;
        Ok(())
    }

    fn merge_unit_ablation(&mut self, unit: UnitRef, coeff: f64, control: Control) -> Result<()> {
        let key = format!("!{}", unit.qualified());
        let Some(existing) = self.get_mut(&key) else {
            self.insert(
                key,
                Term::UnitAblation {
                    unit,
                    coeff,
                    control,
                },
            );
            return Ok(());
        };
        let Term::UnitAblation {
            coeff: prev,
            control: prev_control,
            ..
        } = existing
        else {
            return Err(CoreError::expr(format!(
                "unit ablation '{key}' conflicts with another entry of the same name"
            )));
        };
        if *prev_control != control {
            return Err(CoreError::expr(format!(
                "unit ablation '{key}' appears with conflicting triggers; {SPLIT_HINT}"
            )));
        }
        *prev += coeff;
        Ok(())
    }

    fn merge_manifold(
        &mut self,
        manifold: String,
        (along, onto): (f64, f64),
        position: Position,
        control: Control,
        layers: LayerScope,
    ) -> Result<()> {
        let key = format!("{manifold}%{}{}", position.text(), layers.clause());
        let Some(existing) = self.get_mut(&key) else {
            self.insert(
                key,
                Term::Manifold {
                    along,
                    onto,
                    control,
                    manifold,
                    position,
                    layers,
                },
            );
            return Ok(());
        };
        let Term::Manifold {
            along: prev_along,
            onto: prev_onto,
            control: prev_control,
            position: prev_position,
            ..
        } = existing
        else {
            return Err(CoreError::expr(format!(
                "manifold '{key}' conflicts with a non-manifold entry"
            )));
        };
        if *prev_control != control {
            return Err(CoreError::expr(format!(
                "manifold '{key}' appears with conflicting triggers; {SPLIT_HINT}"
            )));
        }
        if *prev_position != position {
            // The key renders coordinates with `%g`, so two distinct points
            // can share it; summing would move one onto the other silently.
            return Err(CoreError::expr(format!(
                "manifold '{key}' names two positions that agree to six significant digits ({} \
                 and {}); round them to one point or move them further apart",
                prev_position.exact_text(),
                position.exact_text()
            )));
        }
        *prev_along += along;
        *prev_onto += onto;
        Ok(())
    }
}

/// Fold syntax terms into a [`Steering`], resolving bare atoms through the
/// ladder against `atoms` and merging repeated keys.
pub(crate) fn fold(
    terms: Vec<SyntaxTerm>,
    namespace: Option<&str>,
    atoms: &mut dyn Atoms,
) -> Result<Steering> {
    let mut alphas = Alphas {
        entries: Vec::new(),
    };
    for term in terms {
        let scope = term.scope();
        let clause = scope.clause();
        let control = term.control.clone();
        let base = &term.selector.base;
        // A `%` term's left operand is a manifold name, never a concept.
        if let Shape::Position { position } = &term.selector.shape {
            if term.ablation {
                return Err(CoreError::expr(MANIFOLD_COMPOSE_MSG));
            }
            alphas.merge_manifold(
                resolve_manifold_atom(base),
                along_onto(&term.coeffs)?,
                position.clone(),
                control.unwrap_or(Control::BOTH),
                scope,
            )?;
            continue;
        }
        let reserved = base.namespace.as_deref().is_some_and(is_reserved_namespace);
        if matches!(term.selector.shape, Shape::Plain) && !term.ablation && !reserved {
            let profile_key = resolve_atom(base)?;
            if atoms.is_profile(&profile_key) {
                if term.coeffs.len() > 1 {
                    return Err(CoreError::expr(COMMA_RUN_MSG));
                }
                alphas.merge_plain(profile_key + &clause, term.coeff(), control)?;
                continue;
            }
            match resolve_bare_atom(
                atoms,
                &base.concept,
                namespace,
                base.namespace.as_deref(),
                &base.variant,
            )? {
                BareAtom::Label(hit) => {
                    alphas.merge_manifold(
                        hit.manifold_key(),
                        along_onto(&term.coeffs)?,
                        Position::Label(hit.label),
                        control.unwrap_or(Control::BOTH),
                        scope,
                    )?;
                    continue;
                }
                BareAtom::Name(hit) => {
                    alphas.merge_manifold(
                        hit.manifold_key(),
                        along_onto(&term.coeffs)?,
                        Position::Label(hit.pole_label),
                        control.unwrap_or(Control::BOTH),
                        scope,
                    )?;
                    continue;
                }
                BareAtom::Pole { .. } => {}
            }
        }
        // Past here the term is a vector (plain, projection or ablation), so
        // a comma run has nowhere to go.
        if term.coeffs.len() > 1 {
            return Err(CoreError::expr(COMMA_RUN_MSG));
        }
        let base_key = resolve_atom(base)?;
        let coeff = term.coeff();
        if term.ablation {
            if !matches!(term.selector.shape, Shape::Plain) {
                return Err(CoreError::expr(
                    "ablation does not compose with projection operators; ablate the base \
                     concept and project separately",
                ));
            }
            let control = control.unwrap_or(Control::BOTH);
            if let Some(ns) = base.namespace.as_deref().filter(|ns| is_unit_namespace(ns)) {
                let unit = parse_unit_ref(ns, &base.concept)?;
                alphas.merge_unit_ablation(unit, coeff, control)?;
                continue;
            }
            alphas.merge_ablation(base_key, coeff, control, scope)?;
            continue;
        }
        match &term.selector.shape {
            Shape::Projection { operator, onto } => {
                // Projection is insensitive to the sign of the onto
                // direction; the base's sign is in the coefficient.
                let onto_key = resolve_atom(onto)?;
                let key = format!("{base_key}{}{onto_key}{clause}", operator.as_str());
                alphas.merge_projected(
                    key,
                    *operator,
                    base_key,
                    onto_key,
                    coeff,
                    control.unwrap_or(Control::BOTH),
                    scope,
                )?;
            }
            _ => alphas.merge_plain(base_key + &clause, coeff, control)?,
        }
    }
    Ok(Steering::new(alphas.entries))
}
