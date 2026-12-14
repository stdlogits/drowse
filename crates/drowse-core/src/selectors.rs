//! The bare-atom ladder: how a bare name in a steering expression resolves
//! against the installed manifolds.
//!
//! A concept is a manifold, so a bare reference resolves, in order: a node
//! label of exactly one installed manifold (a `%` push to that node), the
//! name of a 2-node `pca` manifold (a `%` push to node 0, its `+` pole), or
//! else a plain vector concept (slug and variant). The host walks its
//! manifold folders and passes the result in as a [`SelectorIndex`].

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, ErrorKind, Result};
use crate::naming::canonical_concept_name;

/// One installed manifold, as the ladder sees it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifoldEntry {
    pub namespace: String,
    pub name: String,
    /// The fit mode (`pca`, `spectral`, `authored`, …); empty when unknown.
    #[serde(default)]
    pub fit_mode: String,
    /// Node labels in node order.
    #[serde(default)]
    pub labels: Vec<String>,
}

/// The installed manifolds, in the host's walk order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SelectorIndex {
    entries: Vec<ManifoldEntry>,
}

/// A node-label hit: `<namespace>/<manifold>%<label>`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LabelHit {
    pub namespace: String,
    pub manifold_name: String,
    pub label: String,
}

impl LabelHit {
    /// `<ns>/<name>`, the form the grammar references the manifold by.
    pub fn manifold_key(&self) -> String {
        format!("{}/{}", self.namespace, self.manifold_name)
    }
}

/// A 2-node `pca` manifold-name hit; `pole_label` is node 0, the `+` pole.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct NameHit {
    pub namespace: String,
    pub manifold_name: String,
    pub pole_label: String,
}

impl NameHit {
    pub fn manifold_key(&self) -> String {
        format!("{}/{}", self.namespace, self.manifold_name)
    }
}

/// Where a bare atom resolved.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BareAtom {
    Label(LabelHit),
    Name(NameHit),
    /// Neither manifold tier matched: a plain vector concept, its canonical
    /// slug and variant.
    Pole {
        canonical: String,
        variant: String,
    },
}

impl SelectorIndex {
    pub fn new(entries: Vec<ManifoldEntry>) -> Self {
        Self { entries }
    }

    pub fn entries(&self) -> &[ManifoldEntry] {
        &self.entries
    }

    /// The manifold whose node is labeled `label` (within `namespace` when
    /// given); `None` on a miss, an error when more than one node matches.
    pub fn resolve_label(&self, label: &str, namespace: Option<&str>) -> Result<Option<LabelHit>> {
        let matches: Vec<LabelHit> = self
            .entries
            .iter()
            .filter(|e| namespace.is_none_or(|ns| e.namespace == ns))
            .flat_map(|e| {
                e.labels
                    .iter()
                    .filter(|l| *l == label)
                    .map(move |l| LabelHit {
                        namespace: e.namespace.clone(),
                        manifold_name: e.name.clone(),
                        label: l.clone(),
                    })
            })
            .collect();
        match matches.len() {
            0 => Ok(None),
            1 => Ok(matches.into_iter().next()),
            _ => {
                let qualified: Vec<String> = matches
                    .iter()
                    .map(|m| format!("{} (label '{}')", m.manifold_key(), m.label))
                    .collect();
                Err(CoreError::new(
                    ErrorKind::AmbiguousSelector,
                    format!(
                        "ambiguous manifold label '{label}': matches {}. Specify the manifold \
                         explicitly as <ns>/<name>%{label}.",
                        qualified.join(", ")
                    ),
                ))
            }
        }
    }

    /// The 2-node `pca` manifold named `name` (within `namespace` when given);
    /// only such a fit reads as a vector, its name addressing node 0.
    pub fn resolve_name(&self, name: &str, namespace: Option<&str>) -> Result<Option<NameHit>> {
        let matches: Vec<NameHit> = self
            .entries
            .iter()
            .filter(|e| e.fit_mode == "pca" && e.labels.len() == 2)
            .filter(|e| e.name == name && namespace.is_none_or(|ns| e.namespace == ns))
            .map(|e| NameHit {
                namespace: e.namespace.clone(),
                manifold_name: e.name.clone(),
                pole_label: e.labels[0].clone(),
            })
            .collect();
        match matches.len() {
            0 => Ok(None),
            1 => Ok(matches.into_iter().next()),
            _ => {
                let qualified: Vec<String> = matches.iter().map(NameHit::manifold_key).collect();
                Err(CoreError::new(
                    ErrorKind::AmbiguousSelector,
                    format!(
                        "ambiguous manifold name '{name}': matches {}. Specify the namespace as \
                         <ns>/{name}.",
                        qualified.join(", ")
                    ),
                ))
            }
        }
    }
}

/// What a parse resolves bare atoms against. The index is asked for only
/// when a term needs a manifold tier, so a host can walk its folders lazily.
pub trait Atoms {
    /// The installed manifolds.
    fn index(&mut self) -> Result<&SelectorIndex>;

    /// Whether `key` names an in-memory profile, which wins over the
    /// manifold tiers.
    fn is_profile(&self, key: &str) -> bool;
}

/// A fixed index and profile set.
#[derive(Clone, Debug, Default)]
pub struct StaticAtoms {
    pub index: SelectorIndex,
    pub profile_names: HashSet<String>,
}

impl Atoms for StaticAtoms {
    fn index(&mut self) -> Result<&SelectorIndex> {
        Ok(&self.index)
    }

    fn is_profile(&self, key: &str) -> bool {
        self.profile_names.contains(key)
    }
}

/// `raw`, `sae[-<release>]`, `role[-<id>]` or `from[-<src>]`, the suffix
/// characters `[a-z0-9._-]`. Like Python's `re.match(...$)`, a single
/// trailing newline is tolerated.
pub fn is_variant_suffix(variant: &str) -> bool {
    let v = variant.strip_suffix('\n').unwrap_or(variant);
    let tail_ok = |tail: &str| {
        !tail.is_empty()
            && tail
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"._-".contains(&b))
    };
    v == "raw"
        || ["sae", "role", "from"].iter().any(|head| {
            v == *head
                || v.strip_prefix(head)
                    .and_then(|rest| rest.strip_prefix('-'))
                    .is_some_and(tail_ok)
        })
}

/// Peel a `:variant` suffix and canonicalize the name: `(slug, variant)`.
pub fn canonicalize_atom(raw: &str) -> Result<(String, String)> {
    let mut name = raw;
    let mut variant = "raw";
    if let Some((name_part, maybe)) = raw.rsplit_once(':') {
        if !is_variant_suffix(maybe) {
            return Err(CoreError::new(
                ErrorKind::Selector,
                format!("unknown variant '{maybe}' in '{raw}'"),
            ));
        }
        name = name_part;
        variant = maybe;
    }
    Ok((canonical_concept_name(name, None), variant.to_owned()))
}

/// Resolve a bare atom through the ladder. `namespace` is the expression's
/// scope, `typed_namespace` the one written on the atom. The label tier runs
/// only for a plain bare slug (no typed namespace, `raw`, no `.`); the name
/// tier for any `raw` atom, scoped by the typed namespace, else `namespace`.
pub fn resolve_bare_atom(
    atoms: &mut dyn Atoms,
    concept: &str,
    namespace: Option<&str>,
    typed_namespace: Option<&str>,
    variant: &str,
) -> Result<BareAtom> {
    if variant == "raw"
        && typed_namespace.is_none()
        && !concept.contains('.')
        && let Some(hit) = atoms.index()?.resolve_label(concept, namespace)?
    {
        return Ok(BareAtom::Label(hit));
    }
    if variant == "raw" {
        let scope = typed_namespace.filter(|ns| !ns.is_empty()).or(namespace);
        if let Some(hit) = atoms.index()?.resolve_name(concept, scope)? {
            return Ok(BareAtom::Name(hit));
        }
    }
    let raw = if variant == "raw" {
        concept.to_owned()
    } else {
        format!("{concept}:{variant}")
    };
    let (canonical, variant) = canonicalize_atom(&raw)?;
    Ok(BareAtom::Pole { canonical, variant })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(ns: &str, name: &str, fit: &str, labels: &[&str]) -> ManifoldEntry {
        ManifoldEntry {
            namespace: ns.into(),
            name: name.into(),
            fit_mode: fit.into(),
            labels: labels.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn atoms() -> StaticAtoms {
        StaticAtoms {
            index: SelectorIndex::new(vec![
                entry("default", "deer.wolf", "pca", &["deer", "wolf"]),
                entry("default", "personas", "pca", &["pirate", "wizard", "sage"]),
                entry("alice", "moods", "spectral", &["wolf"]),
            ]),
            profile_names: HashSet::new(),
        }
    }

    #[test]
    fn variants() {
        for ok in [
            "raw",
            "sae",
            "sae-gemma-scope-2b-pt-res-canonical",
            "role-mad.scientist",
            "from",
            "from-x",
            "raw\n",
        ] {
            assert!(is_variant_suffix(ok), "{ok}");
        }
        for bad in ["", "raw-x", "sae-", "SAE", "weird", "sae-A"] {
            assert!(!is_variant_suffix(bad), "{bad}");
        }
        assert_eq!(
            canonicalize_atom("happy.sad:role-mad-scientist").unwrap(),
            ("happy.sad".into(), "role-mad-scientist".into())
        );
        assert_eq!(
            canonicalize_atom("honest:weird").unwrap_err().message,
            "unknown variant 'weird' in 'honest:weird'"
        );
    }

    #[test]
    fn ladder() {
        let mut a = atoms();
        assert_eq!(
            resolve_bare_atom(&mut a, "pirate", None, None, "raw").unwrap(),
            BareAtom::Label(LabelHit {
                namespace: "default".into(),
                manifold_name: "personas".into(),
                label: "pirate".into()
            })
        );
        let err = resolve_bare_atom(&mut a, "wolf", None, None, "raw").unwrap_err();
        assert_eq!(err.kind, ErrorKind::AmbiguousSelector);
        assert!(matches!(
            resolve_bare_atom(&mut a, "wolf", Some("alice"), None, "raw").unwrap(),
            BareAtom::Label(_)
        ));
        assert!(matches!(
            resolve_bare_atom(&mut a, "deer.wolf", None, None, "raw").unwrap(),
            BareAtom::Name(NameHit { ref pole_label, .. }) if pole_label == "deer"
        ));
        assert_eq!(
            resolve_bare_atom(&mut a, "Xyzzy-Thing", None, None, "sae").unwrap(),
            BareAtom::Pole {
                canonical: "xyzzy_thing".into(),
                variant: "sae".into()
            }
        );
        assert!(matches!(
            resolve_bare_atom(&mut a, "pirate", None, Some("alice"), "raw").unwrap(),
            BareAtom::Pole { .. }
        ));
    }
}
