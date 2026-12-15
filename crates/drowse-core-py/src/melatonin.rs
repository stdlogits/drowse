//! A program's melatonin wire for Python: `Program.to_melatonin_wire` and
//! the `MelatoninWire` it returns. `drowse/generation/melatonin.py` is the
//! host loop that drives it.

use std::collections::BTreeMap;

use drowse_core::melatonin::{LayerSites, MelatoninSites, MelatoninWire, SparseDownRows, WireRead};
use drowse_core::program::Program;
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use super::core;
use super::fit::vec_of;

/// The emitter's view of a model: `layers` holds one
/// `(head_dim, attn_proj, mlp_proj)` per layer.
pub(crate) fn sites_in(
    n_layers: u32,
    d_model: u32,
    layers: Vec<(u32, bool, bool)>,
    residual_probes: BTreeMap<String, Vec<u32>>,
) -> MelatoninSites {
    MelatoninSites {
        n_layers,
        d_model,
        layers: layers
            .into_iter()
            .map(|(head_dim, attn_proj, mlp_proj)| LayerSites {
                head_dim,
                attn_proj,
                mlp_proj,
            })
            .collect(),
        residual_probes,
    }
}

pub(crate) fn down_in(
    down: BTreeMap<u32, BTreeMap<u32, Bound<'_, PyAny>>>,
) -> PyResult<SparseDownRows> {
    down.into_iter()
        .map(|(layer, columns)| {
            let columns = columns
                .into_iter()
                .map(|(neuron, column)| {
                    let column = vec_of(&column)?.into_iter().map(|v| v as f32).collect();
                    Ok((neuron, column))
                })
                .collect::<PyResult<_>>()?;
            Ok((layer, columns))
        })
        .collect()
}

pub(crate) fn emit(
    py: Python<'_>,
    program: &Program,
    sites: &MelatoninSites,
    down: &SparseDownRows,
) -> PyResult<PyMelatoninWire> {
    let inner = core(py, program.to_melatonin_wire(sites, down))?;
    Ok(PyMelatoninWire { inner })
}

/// A program as melatonin hook-program wire v1: `json` and `buffers` for
/// `Model.prepare_hooks_from_wire`, and how to drive the prepared program.
#[pyclass(frozen, name = "MelatoninWire", module = "drowse._core")]
pub struct PyMelatoninWire {
    inner: MelatoninWire,
}

pub(crate) fn read_out<'py>(py: Python<'py>, read: &WireRead) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    match read {
        WireRead::Unit {
            unit,
            tag,
            proj_tag,
        } => {
            out.set_item("kind", "unit")?;
            out.set_item("unit", (unit.kind.namespace(), unit.layer, unit.index))?;
            out.set_item("tag", tag)?;
            out.set_item("proj_tag", proj_tag)?;
        }
        WireRead::Residual { layers } => {
            out.set_item("kind", "residual")?;
            out.set_item("layers", layers.clone())?;
        }
        WireRead::Unbound => out.set_item("kind", "unbound")?,
    }
    Ok(out)
}

#[pymethods]
impl PyMelatoninWire {
    /// The wire JSON, `{"format": 1, "actions": [...]}`.
    #[getter]
    fn json(&self) -> &str {
        &self.inner.json
    }

    /// The `f32` payloads the JSON's `*_buf_idx` fields index.
    #[getter]
    fn buffers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(
            py,
            self.inner
                .buffers
                .iter()
                .map(|b| PyArray1::from_slice(py, b)),
        )
    }

    /// The number of actions (melatonin action ids `0..num_actions`).
    #[getter]
    fn num_actions(&self) -> usize {
        self.inner.action_controls.len()
    }

    /// Each action's control (reads are control 0, always on).
    #[getter]
    fn action_controls(&self) -> Vec<u32> {
        self.inner.action_controls.clone()
    }

    /// Whether each action is a write's last-row form (active when its
    /// control fires on the last row alone).
    #[getter]
    fn action_last(&self) -> Vec<bool> {
        self.inner.action_last.clone()
    }

    /// The action ids each control gates, by control.
    #[getter]
    fn control_actions(&self) -> Vec<Vec<u32>> {
        self.inner.control_actions.clone()
    }

    /// Where each program read lands, parallel to `Program.reads()`: a dict
    /// with `kind` `"unit"` (`unit` as `(namespace, layer, index)`, `tag`,
    /// `proj_tag`), `"residual"` (`layers`: `[(layer, tag)]`) or
    /// `"unbound"`.
    fn reads<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for read in &self.inner.reads {
            out.append(read_out(py, read)?)?;
        }
        Ok(out)
    }

    /// The state slots `(name, len)` the wire declares in `state_slots`
    /// (melatonin allocates them zeroed and `Session.reset()` zeroes them).
    #[getter]
    fn state(&self) -> Vec<(String, u32)> {
        self.inner
            .state
            .iter()
            .map(|s| (s.slot.clone(), s.len))
            .collect()
    }

    /// melatonin's active mask for a forward whose controls fire as `frame`
    /// (`Program.frame`).
    fn mask(&self, py: Python<'_>, frame: Vec<u32>) -> PyResult<Vec<bool>> {
        let frame = super::frame_in(frame)?;
        core(py, self.inner.mask(&frame))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMelatoninWire>()?;
    Ok(())
}
