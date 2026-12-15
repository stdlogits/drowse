//! The prompt renderer for Python: `TurnGrammar` (with its `SeatWrapper`
//! and `SystemShape`), `SceneTurn`, the `Prompt` a render returns, and the
//! marker render and role-label rules. `drowse/model/scene.py` builds a
//! grammar by template autopsy and re-exports these;
//! `drowse/generation/decode.py` tokenizes what they render.

use drowse_core::prompt::{self, Prompt, Scene, SeatWrapper, SystemShape, Turn, TurnGrammar};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::core;
use drowse_core::pyfmt::{bool_repr, str_repr};

fn opt_repr(value: Option<&str>) -> String {
    value.map_or_else(|| "None".to_owned(), str_repr)
}

/// The literal text a family wraps around one seat's turn.
#[pyclass(
    frozen,
    eq,
    hash,
    from_py_object,
    name = "SeatWrapper",
    module = "drowse._core"
)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PySeatWrapper {
    inner: SeatWrapper,
}

#[pymethods]
impl PySeatWrapper {
    #[new]
    fn new(open_before: String, open_after: String, close: String, label: String) -> Self {
        Self {
            inner: SeatWrapper {
                open_before,
                open_after,
                close,
                label,
            },
        }
    }

    #[getter]
    fn open_before(&self) -> &str {
        &self.inner.open_before
    }

    #[getter]
    fn open_after(&self) -> &str {
        &self.inner.open_after
    }

    #[getter]
    fn close(&self) -> &str {
        &self.inner.close
    }

    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    fn __repr__(&self) -> String {
        let w = &self.inner;
        format!(
            "SeatWrapper({}, {}, {}, {})",
            str_repr(&w.open_before),
            str_repr(&w.open_after),
            str_repr(&w.close),
            str_repr(&w.label)
        )
    }
}

/// A system turn: `before + content + after`, leading or mid-conversation.
#[pyclass(
    frozen,
    eq,
    hash,
    from_py_object,
    name = "SystemShape",
    module = "drowse._core"
)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PySystemShape {
    inner: SystemShape,
}

#[pymethods]
impl PySystemShape {
    #[new]
    fn new(before: String, after: String) -> Self {
        Self {
            inner: SystemShape { before, after },
        }
    }

    #[getter]
    fn before(&self) -> &str {
        &self.inner.before
    }

    #[getter]
    fn after(&self) -> &str {
        &self.inner.after
    }

    fn __repr__(&self) -> String {
        format!(
            "SystemShape({}, {})",
            str_repr(&self.inner.before),
            str_repr(&self.inner.after)
        )
    }
}

/// One turn of a scene.
#[pyclass(frozen, eq, hash, name = "SceneTurn", module = "drowse._core")]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PySceneTurn {
    inner: Turn,
}

#[pymethods]
impl PySceneTurn {
    #[new]
    #[pyo3(signature = (seat, text, label = None, thinking = None))]
    fn new(seat: String, text: String, label: Option<String>, thinking: Option<String>) -> Self {
        Self {
            inner: Turn {
                seat,
                text,
                label,
                thinking,
            },
        }
    }

    #[getter]
    fn seat(&self) -> &str {
        &self.inner.seat
    }

    #[getter]
    fn text(&self) -> &str {
        &self.inner.text
    }

    #[getter]
    fn label(&self) -> Option<&str> {
        self.inner.label.as_deref()
    }

    #[getter]
    fn thinking(&self) -> Option<&str> {
        self.inner.thinking.as_deref()
    }

    fn __repr__(&self) -> String {
        let t = &self.inner;
        format!(
            "SceneTurn(seat={}, text={}, label={}, thinking={})",
            str_repr(&t.seat),
            str_repr(&t.text),
            opt_repr(t.label.as_deref()),
            opt_repr(t.thinking.as_deref())
        )
    }
}

/// A rendered prompt: `segments` as `(text, special, thinking)`.
#[pyclass(frozen, name = "Prompt", module = "drowse._core")]
pub struct PyPrompt {
    inner: Prompt,
}

#[pymethods]
impl PyPrompt {
    /// The whole prompt text.
    #[getter]
    fn text(&self) -> String {
        self.inner.text()
    }

    /// `(text, special, thinking)` per segment; `thinking` is the
    /// thinking-section state after the segment.
    #[getter]
    fn segments(&self) -> Vec<(String, bool, bool)> {
        self.inner
            .segments
            .iter()
            .map(|s| (s.text.clone(), s.special, s.thinking))
            .collect()
    }

    /// Whether the tokenizer adds its own special tokens in front.
    #[getter]
    fn add_special_tokens(&self) -> bool {
        self.inner.add_special_tokens
    }

    /// Whether the prompt ends inside a thinking section.
    #[getter]
    fn ends_in_thinking(&self) -> bool {
        self.inner.ends_in_thinking()
    }

    fn __repr__(&self) -> String {
        format!(
            "Prompt(text={}, add_special_tokens={})",
            str_repr(&self.inner.text()),
            bool_repr(self.inner.add_special_tokens)
        )
    }
}

/// One chat family's turn segments, as template autopsy derives them or as
/// drowse-core builds them in.
#[pyclass(frozen, eq, hash, name = "TurnGrammar", module = "drowse._core")]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PyTurnGrammar {
    inner: TurnGrammar,
}

fn check(py: Python<'_>, grammar: TurnGrammar) -> PyResult<PyTurnGrammar> {
    core(py, grammar.check())?;
    Ok(PyTurnGrammar { inner: grammar })
}

fn scene(
    turns: Vec<PyRef<'_, PySceneTurn>>,
    system: Option<String>,
    gen_seat: Option<String>,
    gen_label: Option<String>,
    gen_thinking: bool,
) -> Scene {
    Scene {
        turns: turns.iter().map(|t| t.inner.clone()).collect(),
        system,
        gen_seat,
        gen_label,
        gen_thinking,
    }
}

#[pymethods]
impl PyTurnGrammar {
    #[new]
    #[pyo3(signature = (
        *, model_type, prelude, user, assistant, system, system_fold_sep, gen_extra,
        gen_extra_thinking = None, think_open = None, think_close = None,
        strips_history_thinking = false, content_trim = false, system_trim = false,
        last_assistant_special = false, assistant_rewrite = None,
        assistant_rewrite_every_turn = false, mid_system = None, specials = Vec::new(),
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        model_type: String,
        prelude: String,
        user: PySeatWrapper,
        assistant: PySeatWrapper,
        system: Option<PySystemShape>,
        system_fold_sep: Option<String>,
        gen_extra: String,
        gen_extra_thinking: Option<String>,
        think_open: Option<String>,
        think_close: Option<String>,
        strips_history_thinking: bool,
        content_trim: bool,
        system_trim: bool,
        last_assistant_special: bool,
        assistant_rewrite: Option<String>,
        assistant_rewrite_every_turn: bool,
        mid_system: Option<PySystemShape>,
        specials: Vec<String>,
    ) -> PyResult<Self> {
        check(
            py,
            TurnGrammar {
                model_type,
                prelude,
                user: user.inner,
                assistant: assistant.inner,
                system: system.map(|s| s.inner),
                system_fold_sep,
                gen_extra,
                gen_extra_thinking,
                think_open,
                think_close,
                strips_history_thinking,
                content_trim,
                system_trim,
                last_assistant_special,
                assistant_rewrite,
                assistant_rewrite_every_turn,
                mid_system: mid_system.map(|s| s.inner),
                specials,
            },
        )
    }

    /// The built-in grammar called `name`, or `None`.
    #[staticmethod]
    fn builtin(name: &str) -> Option<Self> {
        prompt::builtin(name).map(|inner| Self { inner })
    }

    /// The built-in grammars' names, sorted.
    #[staticmethod]
    fn builtin_names() -> Vec<&'static str> {
        prompt::builtin_names()
    }

    /// Parse a grammar from its JSON (`ValueError` on a bad one).
    #[staticmethod]
    fn from_json(py: Python<'_>, text: &str) -> PyResult<Self> {
        let inner = core(py, TurnGrammar::from_json(text))?;
        Ok(Self { inner })
    }

    /// The grammar as JSON, the form drowse.ai and the builtins take.
    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    #[getter]
    fn model_type(&self) -> &str {
        &self.inner.model_type
    }

    #[getter]
    fn prelude(&self) -> &str {
        &self.inner.prelude
    }

    #[getter]
    fn user(&self) -> PySeatWrapper {
        PySeatWrapper {
            inner: self.inner.user.clone(),
        }
    }

    #[getter]
    fn assistant(&self) -> PySeatWrapper {
        PySeatWrapper {
            inner: self.inner.assistant.clone(),
        }
    }

    #[getter]
    fn system(&self) -> Option<PySystemShape> {
        self.inner
            .system
            .clone()
            .map(|inner| PySystemShape { inner })
    }

    #[getter]
    fn system_fold_sep(&self) -> Option<&str> {
        self.inner.system_fold_sep.as_deref()
    }

    #[getter]
    fn gen_extra(&self) -> &str {
        &self.inner.gen_extra
    }

    #[getter]
    fn gen_extra_thinking(&self) -> Option<&str> {
        self.inner.gen_extra_thinking.as_deref()
    }

    #[getter]
    fn think_open(&self) -> Option<&str> {
        self.inner.think_open.as_deref()
    }

    #[getter]
    fn think_close(&self) -> Option<&str> {
        self.inner.think_close.as_deref()
    }

    #[getter]
    fn strips_history_thinking(&self) -> bool {
        self.inner.strips_history_thinking
    }

    #[getter]
    fn content_trim(&self) -> bool {
        self.inner.content_trim
    }

    #[getter]
    fn system_trim(&self) -> bool {
        self.inner.system_trim
    }

    #[getter]
    fn last_assistant_special(&self) -> bool {
        self.inner.last_assistant_special
    }

    #[getter]
    fn assistant_rewrite(&self) -> Option<&str> {
        self.inner.assistant_rewrite.as_deref()
    }

    #[getter]
    fn assistant_rewrite_every_turn(&self) -> bool {
        self.inner.assistant_rewrite_every_turn
    }

    #[getter]
    fn mid_system(&self) -> Option<PySystemShape> {
        self.inner
            .mid_system
            .clone()
            .map(|inner| PySystemShape { inner })
    }

    #[getter]
    fn specials(&self) -> Vec<String> {
        self.inner.specials.clone()
    }

    #[getter]
    fn system_supported(&self) -> bool {
        self.inner.system_supported()
    }

    /// The wrapper of seat `name` (`SceneRenderError` for any other seat).
    fn seat(&self, py: Python<'_>, name: &str) -> PyResult<PySeatWrapper> {
        let wrapper = core(py, self.inner.seat(name))?;
        Ok(PySeatWrapper {
            inner: wrapper.clone(),
        })
    }

    /// Stitch a scene: `turns` in any seat order, an optional system
    /// prompt, and the header of `gen_seat` (`None` renders a closed
    /// transcript).
    #[pyo3(signature = (turns, *, system = None, gen_seat = None, gen_label = None, gen_thinking = false))]
    fn render(
        &self,
        py: Python<'_>,
        turns: Vec<PyRef<'_, PySceneTurn>>,
        system: Option<String>,
        gen_seat: Option<String>,
        gen_label: Option<String>,
        gen_thinking: bool,
    ) -> PyResult<PyPrompt> {
        let scene = scene(turns, system, gen_seat, gen_label, gen_thinking);
        let inner = core(py, prompt::render(&self.inner, &scene))?;
        Ok(PyPrompt { inner })
    }

    /// `stop` plus the generated seat's close when it differs from the
    /// assistant's.
    #[pyo3(signature = (stop, gen_seat))]
    fn seat_stop_strings(
        &self,
        py: Python<'_>,
        stop: Option<Vec<String>>,
        gen_seat: &str,
    ) -> PyResult<Option<Vec<String>>> {
        core(py, self.inner.seat_stop_strings(stop, gen_seat))
    }

    /// A copy with the named fields replaced, as `dataclasses.replace`
    /// makes one (`copy.replace` on Python 3.13 calls it too).
    #[pyo3(signature = (**changes))]
    fn __replace__(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        self.replace(py, changes)
    }

    #[pyo3(signature = (**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut g = self.inner.clone();
        let Some(changes) = changes else {
            return Ok(self.clone());
        };
        for (key, value) in changes.iter() {
            let key: String = key.extract()?;
            match key.as_str() {
                "model_type" => g.model_type = value.extract()?,
                "prelude" => g.prelude = value.extract()?,
                "user" => g.user = value.extract::<PySeatWrapper>()?.inner,
                "assistant" => g.assistant = value.extract::<PySeatWrapper>()?.inner,
                "system" => g.system = value.extract::<Option<PySystemShape>>()?.map(|s| s.inner),
                "system_fold_sep" => g.system_fold_sep = value.extract()?,
                "gen_extra" => g.gen_extra = value.extract()?,
                "gen_extra_thinking" => g.gen_extra_thinking = value.extract()?,
                "think_open" => g.think_open = value.extract()?,
                "think_close" => g.think_close = value.extract()?,
                "strips_history_thinking" => g.strips_history_thinking = value.extract()?,
                "content_trim" => g.content_trim = value.extract()?,
                "system_trim" => g.system_trim = value.extract()?,
                "last_assistant_special" => g.last_assistant_special = value.extract()?,
                "assistant_rewrite" => g.assistant_rewrite = value.extract()?,
                "assistant_rewrite_every_turn" => {
                    g.assistant_rewrite_every_turn = value.extract()?
                }
                "mid_system" => {
                    g.mid_system = value.extract::<Option<PySystemShape>>()?.map(|s| s.inner);
                }
                "specials" => g.specials = value.extract()?,
                other => {
                    return Err(PyTypeError::new_err(format!(
                        "TurnGrammar has no field {}",
                        str_repr(other)
                    )));
                }
            }
        }
        check(py, g)
    }

    fn __repr__(&self) -> String {
        let g = &self.inner;
        let shape = |shape: &Option<SystemShape>| {
            shape.as_ref().map_or_else(
                || "None".to_owned(),
                |s| {
                    format!(
                        "SystemShape({}, {})",
                        str_repr(&s.before),
                        str_repr(&s.after)
                    )
                },
            )
        };
        let specials: Vec<String> = g.specials.iter().map(|s| str_repr(s)).collect();
        format!(
            "TurnGrammar(model_type={}, prelude={}, user={}, assistant={}, system={}, \
             system_fold_sep={}, gen_extra={}, gen_extra_thinking={}, think_open={}, \
             think_close={}, strips_history_thinking={}, content_trim={}, system_trim={}, \
             last_assistant_special={}, assistant_rewrite={}, \
             assistant_rewrite_every_turn={}, mid_system={}, specials=[{}])",
            str_repr(&g.model_type),
            str_repr(&g.prelude),
            PySeatWrapper {
                inner: g.user.clone()
            }
            .__repr__(),
            PySeatWrapper {
                inner: g.assistant.clone()
            }
            .__repr__(),
            shape(&g.system),
            opt_repr(g.system_fold_sep.as_deref()),
            str_repr(&g.gen_extra),
            opt_repr(g.gen_extra_thinking.as_deref()),
            opt_repr(g.think_open.as_deref()),
            opt_repr(g.think_close.as_deref()),
            bool_repr(g.strips_history_thinking),
            bool_repr(g.content_trim),
            bool_repr(g.system_trim),
            bool_repr(g.last_assistant_special),
            opt_repr(g.assistant_rewrite.as_deref()),
            bool_repr(g.assistant_rewrite_every_turn),
            shape(&g.mid_system),
            specials.join(", ")
        )
    }
}

/// A template-less base model's `Label: text` render.
#[pyfunction]
#[pyo3(signature = (turns, *, system = None, gen_seat = None, gen_label = None))]
fn render_markers(
    py: Python<'_>,
    turns: Vec<PyRef<'_, PySceneTurn>>,
    system: Option<String>,
    gen_seat: Option<String>,
    gen_label: Option<String>,
) -> PyResult<PyPrompt> {
    let scene = scene(turns, system, gen_seat, gen_label, false);
    let inner = core(py, prompt::render_markers(&scene))?;
    Ok(PyPrompt { inner })
}

/// Refuse a cast label that is not a role slug (`InvalidRoleError`).
#[pyfunction]
fn validate_role(py: Python<'_>, role: &str) -> PyResult<()> {
    core(py, prompt::validate_role(role))
}

/// The header text for a role slug: `_` as a space, cased like `case_from`.
#[pyfunction]
fn render_role_label(case_from: &str, role: &str) -> String {
    prompt::render_role_label(case_from, role)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySeatWrapper>()?;
    m.add_class::<PySystemShape>()?;
    m.add_class::<PySceneTurn>()?;
    m.add_class::<PyPrompt>()?;
    m.add_class::<PyTurnGrammar>()?;
    m.add_function(wrap_pyfunction!(render_markers, m)?)?;
    m.add_function(wrap_pyfunction!(validate_role, m)?)?;
    m.add_function(wrap_pyfunction!(render_role_label, m)?)?;
    Ok(())
}
