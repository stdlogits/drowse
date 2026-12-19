//! Replay reducers for Python: `pack_head_gram`, `build_activity_wire`,
//! `Program.to_activity_wire`, `HeadGramKernel` and `ActivityWire`.

use std::collections::BTreeMap;

use drowse_core::melatonin::{MelatoninSites, SparseDownRows};
use drowse_core::program::Program;
use drowse_core::replay::{
    ACTIVITY_STATE_SLOT, ActivityKind, ActivityLayer, ActivityPlan, ActivitySpan, ActivityTrace,
    ActivityWire, HeadGramKernel, MAX_HEAD_DIM, build_activity_wire as core_build_activity_wire,
    build_activity_wire_with_steering, pack_head_gram as core_pack_head_gram,
};
use numpy::{PyArray1, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use super::core;
use super::fit::vec_of;
use super::melatonin::read_out;

fn f32_vec_of(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    Ok(vec_of(obj)?.into_iter().map(|v| v as f32).collect())
}

fn parse_kind(kind: &str) -> PyResult<ActivityKind> {
    match kind {
        "mlp" => Ok(ActivityKind::Mlp),
        "head" => Ok(ActivityKind::Head),
        other => Err(PyValueError::new_err(format!(
            "activity unit kind must be 'mlp' or 'head', got {other:?}"
        ))),
    }
}

pub(crate) fn parse_plan(
    layers: &Bound<'_, PyAny>,
    row_count: u32,
    spans: Vec<(u32, u32, i32)>,
    traces: Vec<(String, u32, u32)>,
    population_row: Option<u32>,
    population_layers: Vec<u32>,
) -> PyResult<ActivityPlan> {
    let mut parsed_layers = Vec::new();
    for item in layers.try_iter()? {
        let item = item?;
        let d = item.cast::<PyDict>()?;
        let get = |key: &str| -> PyResult<Bound<'_, PyAny>> {
            d.get_item(key)?
                .ok_or_else(|| PyValueError::new_err(format!("activity layer missing {key:?}")))
        };
        let deltanet: bool = get("deltanet")?.extract()?;
        let d_ff: u32 = get("d_ff")?.extract()?;
        let n_heads: u32 = get("n_heads")?.extract()?;
        let head_dim: u32 = get("head_dim")?.extract()?;
        let attn_out_norm_eps: Option<f32> = match d.get_item("attn_out_norm_eps")? {
            Some(v) if !v.is_none() => Some(v.extract::<f64>()? as f32),
            _ => None,
        };
        let neuron_scale_plus = f32_vec_of(&get("neuron_scale_plus")?)?;
        let neuron_scale_minus = f32_vec_of(&get("neuron_scale_minus")?)?;
        let head_scale = f32_vec_of(&get("head_scale")?)?;
        let head_grams = f32_vec_of(&get("head_grams")?)?;
        parsed_layers.push(ActivityLayer {
            deltanet,
            d_ff,
            n_heads,
            head_dim,
            attn_out_norm_eps,
            neuron_scale_plus,
            neuron_scale_minus,
            head_scale,
            head_grams,
        });
    }
    let parsed_spans = spans
        .into_iter()
        .map(|(first_row, rows, first_position)| ActivitySpan {
            first_row,
            rows,
            first_position,
        })
        .collect();
    let parsed_traces = traces
        .into_iter()
        .map(|(kind, layer, index)| {
            Ok(ActivityTrace {
                kind: parse_kind(&kind)?,
                layer,
                index,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(ActivityPlan {
        layers: parsed_layers,
        row_count,
        spans: parsed_spans,
        traces: parsed_traces,
        population_row,
        population_layers,
    })
}

/// Packed head write Gram kernel for standalone `melatonin.run_custom_wgsl`.
#[pyclass(frozen, name = "HeadGramKernel", module = "drowse._core")]
pub struct PyHeadGramKernel {
    inner: HeadGramKernel,
}

#[pymethods]
impl PyHeadGramKernel {
    #[getter]
    fn source(&self) -> &'static str {
        self.inner.source
    }

    #[getter]
    fn entry_point(&self) -> &'static str {
        self.inner.entry_point
    }

    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_slice(py, &self.inner.params)
    }

    #[getter]
    fn uniforms(&self) -> Vec<u32> {
        self.inner.uniforms.to_vec()
    }

    #[getter]
    fn workgroups(&self) -> (u32, u32, u32) {
        let [x, y, z] = self.inner.workgroups;
        (x, y, z)
    }

    #[getter]
    fn state_len(&self) -> usize {
        self.inner.state_len
    }
}

/// Pack one layer's head write Gram kernel for `melatonin.run_custom_wgsl`.
#[pyfunction]
#[pyo3(signature = (n_heads, head_dim, d_model, gamma=None, centred=false))]
fn pack_head_gram(
    py: Python<'_>,
    n_heads: u32,
    head_dim: u32,
    d_model: u32,
    gamma: Option<&Bound<'_, PyAny>>,
    centred: bool,
) -> PyResult<PyHeadGramKernel> {
    let gamma_vec = match gamma {
        Some(g) if !g.is_none() => Some(f32_vec_of(g)?),
        _ => None,
    };
    let inner = core(
        py,
        core_pack_head_gram(n_heads, head_dim, d_model, gamma_vec.as_deref(), centred),
    )?;
    Ok(PyHeadGramKernel { inner })
}

/// A compiled unit-activity replay wire (standalone or composed with a steering
/// program) and its state-buffer decoder.
#[pyclass(frozen, name = "ActivityWire", module = "drowse._core")]
pub struct PyActivityWire {
    inner: ActivityWire,
}

impl PyActivityWire {
    pub(crate) fn from_program(
        py: Python<'_>,
        program: &Program,
        plan: &ActivityPlan,
        sites: &MelatoninSites,
        down: &SparseDownRows,
    ) -> PyResult<Self> {
        let inner = core(
            py,
            build_activity_wire_with_steering(plan, Some((program, sites, down))),
        )?;
        Ok(Self { inner })
    }
}

#[pymethods]
impl PyActivityWire {
    #[getter]
    fn json(&self) -> &str {
        &self.inner.json
    }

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

    #[getter]
    fn state_slot(&self) -> &str {
        &self.inner.state_slot
    }

    #[getter]
    fn state_len(&self) -> usize {
        self.inner.state_len
    }

    #[getter]
    fn replay_actions(&self) -> usize {
        self.inner.replay_actions
    }

    #[getter]
    fn num_actions(&self) -> usize {
        self.inner.num_actions
    }

    #[getter]
    fn control_actions(&self) -> Vec<Vec<u32>> {
        self.inner.control_actions.clone()
    }

    #[getter]
    fn state(&self) -> Vec<(String, u32)> {
        self.inner
            .state
            .iter()
            .map(|s| (s.slot.clone(), s.len))
            .collect()
    }

    fn reads<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for read in &self.inner.reads {
            out.append(read_out(py, read)?)?;
        }
        Ok(out)
    }

    #[pyo3(signature = (frame=None))]
    fn mask(&self, py: Python<'_>, frame: Option<Vec<u32>>) -> PyResult<Vec<bool>> {
        let frame = super::frame_in(frame.unwrap_or_default())?;
        core(py, self.inner.mask(&frame))
    }

    #[pyo3(signature = (state, top=32))]
    fn decode<'py>(
        &self,
        py: Python<'py>,
        state: &Bound<'_, PyAny>,
        top: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let state_vec = f32_vec_of(state)?;
        let res = core(py, self.inner.decode(&state_vec, top))?;
        let out = PyDict::new(py);

        let top_list = PyList::empty(py);
        for peak in &res.top {
            let entry = PyDict::new(py);
            entry.set_item("unit", peak.unit().to_string())?;
            entry.set_item("kind", peak.kind.as_str())?;
            entry.set_item("layer", peak.layer)?;
            entry.set_item("index", peak.index)?;
            entry.set_item("peak", f64::from(peak.peak))?;
            entry.set_item("raw_index", peak.raw_index)?;
            entry.set_item("rank", f64::from(peak.rank))?;
            top_list.append(entry)?;
        }
        out.set_item("top", top_list)?;

        let traces_list = PyList::new(py, res.traces.iter().map(|t| PyArray1::from_slice(py, t)))?;
        out.set_item("traces", traces_list)?;

        match (&self.inner.layout.population_row, &res.population) {
            (Some(raw_index), Some(layers)) => {
                let pop = PyDict::new(py);
                pop.set_item("raw_index", *raw_index)?;
                let pop_layers = PyList::empty(py);
                for pl in layers {
                    let ld = PyDict::new(py);
                    ld.set_item("layer", pl.layer)?;
                    ld.set_item("neurons", PyArray1::from_slice(py, &pl.neurons))?;
                    ld.set_item("heads", PyArray1::from_slice(py, &pl.heads))?;
                    pop_layers.append(ld)?;
                }
                pop.set_item("layers", pop_layers)?;
                out.set_item("population", pop)?;
            }
            _ => out.set_item("population", py.None())?,
        }
        Ok(out)
    }
}

/// Build an unsteered unit-activity replay wire.
#[pyfunction]
#[pyo3(signature = (layers, row_count, spans, *, traces=Vec::new(), population_row=None, population_layers=Vec::new()))]
fn build_activity_wire(
    py: Python<'_>,
    layers: &Bound<'_, PyAny>,
    row_count: u32,
    spans: Vec<(u32, u32, i32)>,
    traces: Vec<(String, u32, u32)>,
    population_row: Option<u32>,
    population_layers: Vec<u32>,
) -> PyResult<PyActivityWire> {
    let plan = parse_plan(
        layers,
        row_count,
        spans,
        traces,
        population_row,
        population_layers,
    )?;
    let inner = core(py, core_build_activity_wire(&plan))?;
    Ok(PyActivityWire { inner })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn program_to_activity_wire(
    py: Python<'_>,
    program: &Program,
    layers: &Bound<'_, PyAny>,
    row_count: u32,
    spans: Vec<(u32, u32, i32)>,
    d_model: u32,
    site_layers: Vec<(u32, bool, bool)>,
    traces: Vec<(String, u32, u32)>,
    population_row: Option<u32>,
    population_layers: Vec<u32>,
    residual_probes: Option<BTreeMap<String, Vec<u32>>>,
    sparse_down: Option<BTreeMap<u32, BTreeMap<u32, Bound<'_, PyAny>>>>,
) -> PyResult<PyActivityWire> {
    let plan = parse_plan(
        layers,
        row_count,
        spans,
        traces,
        population_row,
        population_layers,
    )?;
    let sites = super::melatonin::sites_in(
        program.shape.n_layers,
        d_model,
        site_layers,
        residual_probes.unwrap_or_default(),
    );
    let down = match sparse_down {
        Some(rows) => super::melatonin::down_in(rows)?,
        None => SparseDownRows::new(),
    };
    PyActivityWire::from_program(py, program, &plan, &sites, &down)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ACTIVITY_STATE_SLOT", ACTIVITY_STATE_SLOT)?;
    m.add("REPLAY_MAX_HEAD_DIM", MAX_HEAD_DIM)?;
    m.add_class::<PyHeadGramKernel>()?;
    m.add_class::<PyActivityWire>()?;
    m.add_function(wrap_pyfunction!(pack_head_gram, m)?)?;
    m.add_function(wrap_pyfunction!(build_activity_wire, m)?)?;
    Ok(())
}
