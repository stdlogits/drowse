//! `drowse._core`: drowse-core's Python binding. maturin builds it into the
//! wheel next to the pure-Python package.
//!
//! The surface is thin on purpose: values cross as plain tuples, lists and
//! strings, and `drowse/steering/grammar.py` (with `naming.py`,
//! `model/layers.py` and `store/selectors.py`) turns them into the frozen
//! dataclasses Python code already uses. A [`CoreError`] becomes the
//! `drowse.errors` class its kind names, keeping `col`, the HTTP status and
//! the wire `code`. `drowse/_core.pyi` types this module for pyright.

mod capture;
mod compose;
mod fit;
mod melatonin;
mod prompt;
mod reads;
mod replay;

use std::collections::HashSet;
use std::sync::Arc;

use drowse_core::bake::merge_terms as core_merge_terms;
use drowse_core::grammar::{self, Phase, TermPart};
use drowse_core::ir::{self, Cmp, Control, Entry, LayerScope, Position, ProbeGate, ProjOp, Term};
use drowse_core::layers::{self, LayerSelection, SelectorArg};
use drowse_core::naming::{self, UnitKind, UnitRef};
use drowse_core::selectors::{self, Atoms, BareAtom, ManifoldEntry};
use drowse_core::{CoreError, ErrorKind};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple};

// ---------------------------------------------------------------- errors ---

/// The Python exception for a core error: the class its kind names, built as
/// Python code builds it (`SteeringExprError(msg, col=…)` appends the column).
fn to_py_err(py: Python<'_>, error: CoreError) -> PyErr {
    let (module, class) = match error.kind {
        ErrorKind::SteeringExpr => ("drowse.errors", "SteeringExprError"),
        ErrorKind::LayerSelector => ("drowse.model.layers", "LayerSelectorError"),
        ErrorKind::Request => ("drowse.errors", "RequestError"),
        ErrorKind::UnitRef => ("drowse.errors", "UnitRefError"),
        ErrorKind::Selector => ("drowse.store.selectors", "SelectorError"),
        ErrorKind::AmbiguousSelector => ("drowse.store.selectors", "AmbiguousSelectorError"),
        ErrorKind::Merge => ("drowse.errors", "MergeError"),
        ErrorKind::ManifoldSpec => ("drowse.errors", "ManifoldSpecError"),
        ErrorKind::Poisedness => ("drowse.errors", "PoisednessError"),
        ErrorKind::Whitener => ("drowse.errors", "WhitenerError"),
        ErrorKind::Profile => ("drowse.errors", "ProfileError"),
        ErrorKind::SteeringComposition => ("drowse.errors", "SteeringCompositionError"),
        ErrorKind::ManifoldArity => ("drowse.errors", "ManifoldArityError"),
        ErrorKind::OverlappingManifold => ("drowse.errors", "OverlappingManifoldError"),
        ErrorKind::UnknownManifoldLabel => ("drowse.errors", "UnknownManifoldLabelError"),
        ErrorKind::Alignment => ("drowse.geometry.procrustes", "AlignmentError"),
        ErrorKind::UnsupportedProbeChannel => ("drowse.errors", "UnsupportedProbeChannelError"),
        ErrorKind::Unexecutable => ("drowse.errors", "UnexecutableProgramError"),
        ErrorKind::SceneRender => ("drowse.model.scene", "SceneRenderError"),
        ErrorKind::SceneThinkingUnsupported => {
            ("drowse.model.scene", "SceneThinkingUnsupportedError")
        }
        ErrorKind::InvalidRole => ("drowse.model.role_templates", "InvalidRoleError"),
        ErrorKind::Host | ErrorKind::Value => return PyValueError::new_err(error.message),
        ErrorKind::Runtime => return PyRuntimeError::new_err(error.message),
    };
    let build = || -> PyResult<PyErr> {
        let cls = py.import(module)?.getattr(class)?;
        let kwargs = PyDict::new(py);
        match error.kind {
            ErrorKind::SteeringExpr => kwargs.set_item("col", error.col)?,
            ErrorKind::LayerSelector => kwargs.set_item("offset", error.col)?,
            _ => {}
        }
        Ok(PyErr::from_value(
            cls.call((error.message.as_str(),), Some(&kwargs))?,
        ))
    };
    build().unwrap_or_else(|failure| failure)
}

/// What a core call that may run host callbacks returns to Python: the
/// callback's own exception when one failed, else the mapped core error.
fn finish<T>(
    py: Python<'_>,
    result: drowse_core::Result<T>,
    atoms: &mut PyAtoms<'_>,
) -> PyResult<T> {
    result.map_err(|error| match (error.kind, atoms.failure.take()) {
        (ErrorKind::Host, Some(failure)) => failure,
        _ => to_py_err(py, error),
    })
}

pub(crate) fn core<T>(py: Python<'_>, result: drowse_core::Result<T>) -> PyResult<T> {
    result.map_err(|error| to_py_err(py, error))
}

/// A frame from Python: one fire code per control (`0` off, `1` every row,
/// `2` the last row; `Program.frame` gives them, and `False` / `True` read
/// as off / every row).
pub(crate) fn frame_in(frame: Vec<u32>) -> PyResult<Vec<drowse_core::program::Fire>> {
    frame
        .into_iter()
        .map(|code| {
            u8::try_from(code)
                .ok()
                .and_then(drowse_core::program::Fire::from_code)
                .ok_or_else(|| PyValueError::new_err(format!("fire code {code} is not 0, 1 or 2")))
        })
        .collect()
}

// ------------------------------------------------------- selector index ---

/// The installed manifolds, built once per tree state by
/// `drowse.store.selectors` from its folder walk.
#[pyclass(frozen, name = "SelectorIndex", module = "drowse._core")]
struct PySelectorIndex {
    inner: Arc<selectors::SelectorIndex>,
}

#[pymethods]
impl PySelectorIndex {
    /// `entries`: `(namespace, name, fit_mode, node_labels)` per manifold, in
    /// walk order.
    #[new]
    fn new(entries: Vec<(String, String, String, Vec<String>)>) -> Self {
        let entries = entries
            .into_iter()
            .map(|(namespace, name, fit_mode, labels)| ManifoldEntry {
                namespace,
                name,
                fit_mode,
                labels,
            })
            .collect();
        Self {
            inner: Arc::new(selectors::SelectorIndex::new(entries)),
        }
    }

    fn __len__(&self) -> usize {
        self.inner.entries().len()
    }
}

/// The ladder's view of Python: a zero-argument callable that returns the
/// current `SelectorIndex`, called at most once per parse and only when a
/// bare atom needs a manifold tier, and the session's profile names.
struct PyAtoms<'py> {
    provider: Option<Bound<'py, PyAny>>,
    index: Option<Arc<selectors::SelectorIndex>>,
    profiles: HashSet<String>,
    failure: Option<PyErr>,
}

impl<'py> PyAtoms<'py> {
    fn new(
        provider: Option<Bound<'py, PyAny>>,
        profiles: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Self> {
        let mut names = HashSet::new();
        if let Some(profiles) = profiles {
            for name in profiles.try_iter()? {
                names.insert(name?.extract::<String>()?);
            }
        }
        Ok(Self {
            provider,
            index: None,
            profiles: names,
            failure: None,
        })
    }

    fn load(&self) -> PyResult<Arc<selectors::SelectorIndex>> {
        match &self.provider {
            None => Ok(Arc::default()),
            Some(provider) => {
                let index = provider.call0()?;
                Ok(index.cast::<PySelectorIndex>()?.get().inner.clone())
            }
        }
    }
}

impl Atoms for PyAtoms<'_> {
    fn index(&mut self) -> drowse_core::Result<&selectors::SelectorIndex> {
        if self.index.is_none() {
            match self.load() {
                Ok(index) => self.index = Some(index),
                Err(failure) => {
                    self.failure = Some(failure);
                    return Err(CoreError::new(
                        ErrorKind::Host,
                        "the installed-manifold index could not be read",
                    ));
                }
            }
        }
        Ok(self.index.as_deref().expect("loaded above"))
    }

    fn is_profile(&self, key: &str) -> bool {
        self.profiles.contains(key)
    }
}

// ------------------------------------------------------------- the wire ---

/// `(prompt, generated, thinking, response, first_n, after_n, gate)`, the
/// gate `(probe, op, threshold)` or `None`.
pub(crate) type TriggerWire = (
    bool,
    bool,
    bool,
    bool,
    Option<u32>,
    Option<u32>,
    Option<(String, String, f64)>,
);

pub(crate) fn trigger_out(control: &Control) -> TriggerWire {
    (
        control.prompt,
        control.generated,
        control.thinking,
        control.response,
        control.first_n,
        control.after_n,
        control
            .gate
            .as_ref()
            .map(|g| (g.probe.clone(), g.op.as_str().to_owned(), g.threshold)),
    )
}

pub(crate) fn trigger_in(wire: TriggerWire) -> PyResult<Control> {
    let (prompt, generated, thinking, response, first_n, after_n, gate) = wire;
    let gate = match gate {
        None => None,
        Some((probe, op, threshold)) => Some(ProbeGate {
            probe,
            op: Cmp::parse(&op)
                .ok_or_else(|| PyValueError::new_err(format!("unknown gate comparison {op:?}")))?,
            threshold,
        }),
    };
    Ok(Control {
        prompt,
        generated,
        thinking,
        response,
        first_n,
        after_n,
        gate,
    })
}

pub(crate) fn layers_out<'py>(py: Python<'py>, layers: &LayerScope) -> PyResult<Bound<'py, PyAny>> {
    match layers {
        LayerScope::Fitted => Ok(py.None().into_bound(py)),
        LayerScope::Workspace => "workspace".into_bound_py_any(py),
        LayerScope::Indices(indices) => PyTuple::new(py, indices)?.into_bound_py_any(py),
    }
}

pub(crate) fn layers_in(layers: Option<&Bound<'_, PyAny>>) -> PyResult<LayerScope> {
    match layers {
        None => Ok(LayerScope::Fitted),
        Some(obj) if obj.is_none() => Ok(LayerScope::Fitted),
        Some(obj) if obj.is_instance_of::<PyString>() => {
            if obj.extract::<String>()? == "workspace" {
                Ok(LayerScope::Workspace)
            } else {
                Err(PyValueError::new_err(format!(
                    "unknown layer scope {}",
                    obj.repr()?
                )))
            }
        }
        Some(obj) => Ok(LayerScope::Indices(obj.extract()?)),
    }
}

fn position_out<'py>(py: Python<'py>, position: &Position) -> PyResult<Bound<'py, PyAny>> {
    match position {
        Position::Label(label) => label.into_bound_py_any(py),
        Position::Coords(coords) => PyTuple::new(py, coords)?.into_bound_py_any(py),
    }
}

pub(crate) fn position_in(obj: &Bound<'_, PyAny>) -> PyResult<Position> {
    if obj.is_instance_of::<PyString>() {
        Ok(Position::Label(obj.extract()?))
    } else {
        Ok(Position::Coords(obj.extract()?))
    }
}

fn proj_op(op: &str) -> PyResult<ProjOp> {
    match op {
        "~" => Ok(ProjOp::Keep),
        "|" => Ok(ProjOp::Remove),
        _ => Err(PyValueError::new_err(format!(
            "unknown projection operator {op:?}"
        ))),
    }
}

/// One IR entry as a tuple, tagged by kind:
/// `("vector", key, coeff, trigger | None)`,
/// `("projected", key, coeff, trigger, op, base, onto, layers)`,
/// `("ablation", key, coeff, trigger, target, layers)`,
/// `("unit", key, namespace, layer, index, coeff, trigger)`,
/// `("manifold", key, along, onto, trigger, manifold, position, layers)`.
fn entry_out<'py>(py: Python<'py>, entry: &Entry) -> PyResult<Bound<'py, PyAny>> {
    let key = entry.key.as_str();
    match &entry.term {
        Term::Vector { coeff, control } => {
            ("vector", key, *coeff, control.as_ref().map(trigger_out)).into_bound_py_any(py)
        }
        Term::Projected {
            coeff,
            control,
            operator,
            base,
            onto,
            layers,
        } => (
            "projected",
            key,
            *coeff,
            trigger_out(control),
            operator.as_str(),
            base,
            onto,
            layers_out(py, layers)?,
        )
            .into_bound_py_any(py),
        Term::Ablation {
            coeff,
            control,
            target,
            layers,
        } => (
            "ablation",
            key,
            *coeff,
            trigger_out(control),
            target,
            layers_out(py, layers)?,
        )
            .into_bound_py_any(py),
        Term::UnitAblation {
            unit,
            coeff,
            control,
        } => (
            "unit",
            key,
            unit.kind.namespace(),
            unit.layer,
            unit.index,
            *coeff,
            trigger_out(control),
        )
            .into_bound_py_any(py),
        Term::Manifold {
            along,
            onto,
            control,
            manifold,
            position,
            layers,
        } => (
            "manifold",
            key,
            *along,
            *onto,
            trigger_out(control),
            manifold,
            position_out(py, position)?,
            layers_out(py, layers)?,
        )
            .into_bound_py_any(py),
    }
}

fn item<'py>(tuple: &Bound<'py, PyTuple>, i: usize) -> PyResult<Bound<'py, PyAny>> {
    tuple.get_item(i)
}

fn entry_in(obj: &Bound<'_, PyAny>) -> PyResult<Entry> {
    let t = obj.cast::<PyTuple>()?;
    let kind: String = item(t, 0)?.extract()?;
    let key: String = item(t, 1)?.extract()?;
    let term = match kind.as_str() {
        "vector" => Term::Vector {
            coeff: item(t, 2)?.extract()?,
            control: item(t, 3)?
                .extract::<Option<TriggerWire>>()?
                .map(trigger_in)
                .transpose()?,
        },
        "projected" => Term::Projected {
            coeff: item(t, 2)?.extract()?,
            control: trigger_in(item(t, 3)?.extract()?)?,
            operator: proj_op(&item(t, 4)?.extract::<String>()?)?,
            base: item(t, 5)?.extract()?,
            onto: item(t, 6)?.extract()?,
            layers: layers_in(Some(&item(t, 7)?))?,
        },
        "ablation" => Term::Ablation {
            coeff: item(t, 2)?.extract()?,
            control: trigger_in(item(t, 3)?.extract()?)?,
            target: item(t, 4)?.extract()?,
            layers: layers_in(Some(&item(t, 5)?))?,
        },
        "unit" => {
            let namespace: String = item(t, 2)?.extract()?;
            let kind = UnitKind::from_namespace(&namespace).ok_or_else(|| {
                PyValueError::new_err(format!("unknown unit namespace {namespace:?}"))
            })?;
            Term::UnitAblation {
                unit: UnitRef {
                    kind,
                    layer: item(t, 3)?.extract()?,
                    index: item(t, 4)?.extract()?,
                },
                coeff: item(t, 5)?.extract()?,
                control: trigger_in(item(t, 6)?.extract()?)?,
            }
        }
        "manifold" => Term::Manifold {
            along: item(t, 2)?.extract()?,
            onto: item(t, 3)?.extract()?,
            control: trigger_in(item(t, 4)?.extract()?)?,
            manifold: item(t, 5)?.extract()?,
            position: position_in(&item(t, 6)?)?,
            layers: layers_in(Some(&item(t, 7)?))?,
        },
        other => {
            return Err(PyTypeError::new_err(format!(
                "unknown steering entry kind {other:?}"
            )));
        }
    };
    Ok(Entry { key, term })
}

fn steering_in(entries: Vec<Bound<'_, PyAny>>, default: TriggerWire) -> PyResult<ir::Steering> {
    Ok(ir::Steering {
        terms: entries.iter().map(entry_in).collect::<PyResult<_>>()?,
        control: trigger_in(default)?,
    })
}

/// `(text, op, target, coeff, onto, position, layers, trigger, phase,
/// first_n, after_n, gate, projection)`.
fn part_out<'py>(py: Python<'py>, part: &TermPart) -> PyResult<Bound<'py, PyAny>> {
    let items: Vec<Bound<'py, PyAny>> = vec![
        part.text.as_str().into_bound_py_any(py)?,
        part.op.as_str().into_bound_py_any(py)?,
        part.target.as_str().into_bound_py_any(py)?,
        part.coeff.into_bound_py_any(py)?,
        part.onto.into_bound_py_any(py)?,
        match &part.position {
            None => py.None().into_bound(py),
            Some(position) => position_out(py, position)?,
        },
        layers_out(py, &part.layers)?,
        part.trigger.as_deref().into_bound_py_any(py)?,
        part.phase.map(Phase::as_str).into_bound_py_any(py)?,
        part.first_n.into_bound_py_any(py)?,
        part.after_n.into_bound_py_any(py)?,
        part.gate
            .as_ref()
            .map(|g| (g.probe.as_str(), g.op.as_str(), g.threshold))
            .into_bound_py_any(py)?,
        part.projection
            .as_ref()
            .map(|p| (p.base.as_str(), p.operator.as_str(), p.onto.as_str()))
            .into_bound_py_any(py)?,
    ];
    PyTuple::new(py, items)?.into_bound_py_any(py)
}

// -------------------------------------------------------------- grammar ---

/// Parse an expression into its IR entries, in order. `index` is a
/// zero-argument callable returning the current `SelectorIndex`.
#[pyfunction]
#[pyo3(signature = (text, namespace=None, profile_names=None, index=None))]
fn parse_expr<'py>(
    py: Python<'py>,
    text: &str,
    namespace: Option<&str>,
    profile_names: Option<Bound<'py, PyAny>>,
    index: Option<Bound<'py, PyAny>>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let mut atoms = PyAtoms::new(index, profile_names.as_ref())?;
    let result = grammar::parse_expr(text, namespace, &mut atoms);
    let steering = finish(py, result, &mut atoms)?;
    steering.terms.iter().map(|e| entry_out(py, e)).collect()
}

/// The canonical text of IR entries; `default` is the trigger a bare vector
/// entry inherits.
#[pyfunction]
fn format_expr(
    py: Python<'_>,
    entries: Vec<Bound<'_, PyAny>>,
    default: TriggerWire,
) -> PyResult<String> {
    let steering = steering_in(entries, default)?;
    core(py, grammar::format_expr(&steering))
}

/// Every entry as a part tuple, in order.
#[pyfunction]
fn term_parts<'py>(
    py: Python<'py>,
    entries: Vec<Bound<'py, PyAny>>,
    default: TriggerWire,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let steering = steering_in(entries, default)?;
    let parts = core(py, grammar::term_parts(&steering))?;
    parts.iter().map(|p| part_out(py, p)).collect()
}

/// `(namespace, concept, variant)` of every concept atom, as typed.
#[pyfunction]
fn referenced_selectors(py: Python<'_>, text: &str) -> PyResult<Vec<grammar::AtomRef>> {
    core(py, grammar::referenced_selectors(text))
}

/// The offline merge subset: `(namespace, name, variant, coeff)` per term.
#[pyfunction]
fn merge_terms(py: Python<'_>, expression: &str) -> PyResult<Vec<(String, String, String, f64)>> {
    let terms = core(py, core_merge_terms(expression))?;
    Ok(terms
        .into_iter()
        .map(|t| (t.namespace, t.name, t.variant, t.coeff))
        .collect())
}

/// `(bare key, scope)` of a registry key.
#[pyfunction]
fn split_layer_clause<'py>(py: Python<'py>, key: &str) -> PyResult<(String, Bound<'py, PyAny>)> {
    let (bare, scope) = core(py, ir::split_layer_clause(key))?;
    Ok((bare.to_owned(), layers_out(py, &scope)?))
}

/// The canonical `{…}` clause of a scope (`""` for `None`).
#[pyfunction]
#[pyo3(signature = (layers=None))]
fn format_layer_clause(layers: Option<Bound<'_, PyAny>>) -> PyResult<String> {
    Ok(layers_in(layers.as_ref())?.clause())
}

// --------------------------------------------------------------- layers ---

/// `list[int]`, a mode name (`all`, `workspace`, `sample`) or `None`.
#[pyfunction]
#[pyo3(signature = (text, allow_sample=true))]
fn parse_layer_selector<'py>(
    py: Python<'py>,
    text: Option<&str>,
    allow_sample: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let parsed = core(
        py,
        layers::parse_layer_selector(text.unwrap_or(""), allow_sample),
    )?;
    match parsed {
        None => Ok(py.None().into_bound(py)),
        Some(LayerSelection::All) => "all".into_bound_py_any(py),
        Some(LayerSelection::Workspace) => "workspace".into_bound_py_any(py),
        Some(LayerSelection::Sample) => "sample".into_bound_py_any(py),
        Some(LayerSelection::Indices(indices)) => indices.into_bound_py_any(py),
    }
}

#[pyfunction]
fn format_layer_indices(indices: Vec<i64>) -> String {
    layers::format_layer_indices(indices)
}

#[pyfunction]
fn workspace_layer_indices(candidates: Vec<i64>, n_layers: i64) -> Vec<i64> {
    layers::workspace_layer_indices(&candidates, n_layers)
}

fn selector_arg<'a>(
    selector: &'a Option<Bound<'_, PyAny>>,
    text: &'a mut String,
) -> PyResult<SelectorArg<'a>> {
    match selector {
        None => Ok(SelectorArg::None),
        Some(obj) if obj.is_none() => Ok(SelectorArg::None),
        Some(obj) if obj.is_instance_of::<PyString>() => {
            *text = obj.extract()?;
            Ok(SelectorArg::Mode(text.as_str()))
        }
        Some(obj) => Ok(SelectorArg::List(obj.extract()?)),
    }
}

#[pyfunction]
#[pyo3(signature = (selector, available, n_layers, allow_sample=true))]
fn resolve_layer_selector(
    py: Python<'_>,
    selector: Option<Bound<'_, PyAny>>,
    available: Vec<i64>,
    n_layers: i64,
    allow_sample: bool,
) -> PyResult<Vec<i64>> {
    let mut text = String::new();
    let arg = selector_arg(&selector, &mut text)?;
    core(
        py,
        layers::resolve_layer_selector(&arg, &available, n_layers, allow_sample),
    )
}

#[pyfunction]
fn resolve_model_layers(
    py: Python<'_>,
    selector: Option<Bound<'_, PyAny>>,
    n_layers: i64,
) -> PyResult<Vec<i64>> {
    let mut text = String::new();
    let arg = selector_arg(&selector, &mut text)?;
    core(py, layers::resolve_model_layers(&arg, n_layers))
}

// --------------------------------------------------------------- naming ---

#[pyfunction]
fn slug(s: &str) -> String {
    naming::slug(s)
}

#[pyfunction]
#[pyo3(signature = (concept, baseline=None))]
fn canonical_concept_name(concept: &str, baseline: Option<&str>) -> String {
    naming::canonical_concept_name(concept, baseline)
}

/// `(namespace, layer, index)` of a unit name.
#[pyfunction]
fn parse_unit_ref(
    py: Python<'_>,
    namespace: &str,
    text: &str,
) -> PyResult<(&'static str, u32, u32)> {
    let unit = core(py, naming::parse_unit_ref(namespace, text))?;
    Ok((unit.kind.namespace(), unit.layer, unit.index))
}

// ------------------------------------------------------------ selectors ---

#[pyfunction]
fn canonicalize_atom(py: Python<'_>, raw: &str) -> PyResult<(String, String)> {
    core(py, selectors::canonicalize_atom(raw))
}

/// `(namespace, manifold_name, label)` or `None`.
#[pyfunction]
#[pyo3(signature = (index, label, namespace=None))]
fn resolve_manifold_label(
    py: Python<'_>,
    index: &Bound<'_, PySelectorIndex>,
    label: &str,
    namespace: Option<&str>,
) -> PyResult<Option<(String, String, String)>> {
    let hit = core(py, index.get().inner.resolve_label(label, namespace))?;
    Ok(hit.map(|h| (h.namespace, h.manifold_name, h.label)))
}

/// `(namespace, manifold_name, pole_label)` or `None`.
#[pyfunction]
#[pyo3(signature = (index, name, namespace=None))]
fn resolve_manifold_name(
    py: Python<'_>,
    index: &Bound<'_, PySelectorIndex>,
    name: &str,
    namespace: Option<&str>,
) -> PyResult<Option<(String, String, String)>> {
    let hit = core(py, index.get().inner.resolve_name(name, namespace))?;
    Ok(hit.map(|h| (h.namespace, h.manifold_name, h.pole_label)))
}

/// `("label", ns, manifold, label)`, `("name", ns, manifold, pole_label)` or
/// `("pole", canonical, variant)`. `index` is called only if a manifold tier
/// runs.
#[pyfunction]
#[pyo3(signature = (concept, namespace=None, typed_namespace=None, variant="raw", index=None))]
fn resolve_bare_atom<'py>(
    py: Python<'py>,
    concept: &str,
    namespace: Option<&str>,
    typed_namespace: Option<&str>,
    variant: &str,
    index: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut atoms = PyAtoms::new(index, None)?;
    let result =
        selectors::resolve_bare_atom(&mut atoms, concept, namespace, typed_namespace, variant);
    match finish(py, result, &mut atoms)? {
        BareAtom::Label(h) => {
            ("label", h.namespace, h.manifold_name, h.label).into_bound_py_any(py)
        }
        BareAtom::Name(h) => {
            ("name", h.namespace, h.manifold_name, h.pole_label).into_bound_py_any(py)
        }
        BareAtom::Pole { canonical, variant } => ("pole", canonical, variant).into_bound_py_any(py),
    }
}

// --------------------------------------------------------------- module ---

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("DEFAULT_COEFF", grammar::DEFAULT_COEFF)?;
    m.add("DEFAULT_ABLATION_COEFF", grammar::DEFAULT_ABLATION_COEFF)?;
    m.add("MANIFOLD_COMPOSE_MSG", grammar::MANIFOLD_COMPOSE_MSG)?;
    m.add("UNIT_NAMESPACES", naming::UNIT_NAMESPACES.to_vec())?;
    m.add("RESERVED_NAMESPACES", naming::RESERVED_NAMESPACES.to_vec())?;
    m.add("SAMPLE_COUNT", layers::SAMPLE_COUNT)?;
    m.add("MAX_LAYER", layers::MAX_LAYER)?;
    m.add_class::<PySelectorIndex>()?;
    compose::register(m)?;
    m.add_function(wrap_pyfunction!(parse_expr, m)?)?;
    m.add_function(wrap_pyfunction!(format_expr, m)?)?;
    m.add_function(wrap_pyfunction!(term_parts, m)?)?;
    m.add_function(wrap_pyfunction!(referenced_selectors, m)?)?;
    m.add_function(wrap_pyfunction!(merge_terms, m)?)?;
    m.add_function(wrap_pyfunction!(split_layer_clause, m)?)?;
    m.add_function(wrap_pyfunction!(format_layer_clause, m)?)?;
    m.add_function(wrap_pyfunction!(parse_layer_selector, m)?)?;
    m.add_function(wrap_pyfunction!(format_layer_indices, m)?)?;
    m.add_function(wrap_pyfunction!(workspace_layer_indices, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_layer_selector, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_model_layers, m)?)?;
    m.add_function(wrap_pyfunction!(slug, m)?)?;
    m.add_function(wrap_pyfunction!(canonical_concept_name, m)?)?;
    m.add_function(wrap_pyfunction!(parse_unit_ref, m)?)?;
    m.add_function(wrap_pyfunction!(canonicalize_atom, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_manifold_label, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_manifold_name, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_bare_atom, m)?)?;
    fit::register(m)?;
    reads::register(m)?;
    melatonin::register(m)?;
    prompt::register(m)?;
    capture::register(m)?;
    replay::register(m)?;
    Ok(())
}
