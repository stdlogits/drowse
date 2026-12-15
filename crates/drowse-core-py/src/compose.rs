//! Composition and the lowered program for Python.
//!
//! `Composer` takes a resolved steering stack head term by term and
//! `finish()`es into a `Program`, which the torch executor
//! (`drowse/steering/hooks.py`) uploads once and runs: a hook reads only
//! `frame[control]` and the tensors built from `residual(layer)` /
//! `units(layer)`. Program arrays cross as f32 numpy (their storage dtype);
//! inputs are any float array.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use drowse_core::compose::synth::{
    AblateFragment, ORTHO_EPS, PushFragment, SYNTH_EPS, ortho_frame as core_ortho_frame,
    synthesize_subspace as core_synthesize,
};
use drowse_core::compose::{
    self as core_compose, Composer, ScopeEntry, TermSource, UnitPoint, UnitSpec,
};
use drowse_core::fit::subspace::Matrix;
use drowse_core::ir::Control;
use drowse_core::program::{Program, ResidualWrite, Rows, SitePoint, TriggerState, UnitWrite};
use drowse_core::reference;
use drowse_core::{CoreError, ErrorKind};
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::fit::{
    Mat, PyManifold, PyWhitener, mat, mat_of, out_mat, out_vec, spec_out, vec_map, vec_of,
};
use super::melatonin::{PyMelatoninWire, down_in, emit, sites_in};
use super::reads::channel_out;
use super::{TriggerWire, core, frame_in, layers_in, position_in, trigger_in, trigger_out};

// ----------------------------------------------------------- conversions ---

/// `pack_curved`'s answer: the WGSL source, its entry point, the packed
/// params, the foot's state length and the action's uniforms.
type PackedCurved<'py> = (
    &'static str,
    &'static str,
    Bound<'py, PyArray1<f32>>,
    usize,
    Vec<u32>,
);

fn control_of(trigger: Option<TriggerWire>) -> PyResult<Control> {
    trigger.map_or(Ok(Control::BOTH), trigger_in)
}

/// A `(R, D)` or `(D,)` float array as rows.
fn rows_of(obj: &Bound<'_, PyAny>) -> PyResult<Matrix> {
    if let Ok(m) = mat_of(obj) {
        return Ok(m);
    }
    let v = vec_of(obj)?;
    Ok(Matrix {
        rows: 1,
        cols: v.len(),
        data: v,
    })
}

fn rows_map(map: &BTreeMap<usize, Bound<'_, PyAny>>) -> PyResult<BTreeMap<usize, Matrix>> {
    map.iter().map(|(k, v)| Ok((*k, rows_of(v)?))).collect()
}

fn f32_mat<'py>(py: Python<'py>, rows: &Rows) -> PyResult<Bound<'py, PyArray2<f32>>> {
    PyArray1::from_slice(py, &rows.data).reshape([rows.rows, rows.cols])
}

fn f32_vec<'py>(py: Python<'py>, values: &[f32]) -> Bound<'py, PyArray1<f32>> {
    PyArray1::from_slice(py, values)
}

fn point_of(text: &str) -> PyResult<UnitPoint> {
    if text == "mlp.experts" {
        return Ok(UnitPoint::Experts);
    }
    SitePoint::parse(text)
        .map(UnitPoint::Dense)
        .ok_or_else(|| PyValueError::new_err(format!("unknown unit site point {text:?}")))
}

/// Gate scores aligned with `keys` (NaN where a probe has no score).
fn gates_of(keys: &[String], scores: Option<HashMap<String, f64>>) -> Vec<f64> {
    match scores {
        None => vec![f64::NAN; keys.len()],
        Some(scores) => keys
            .iter()
            .map(|k| scores.get(k).copied().unwrap_or(f64::NAN))
            .collect(),
    }
}

// --------------------------------------------------------------- composer ---

/// Builds one `Program` from a resolved steering stack head, term by term.
#[pyclass(name = "Composer", module = "drowse._core")]
pub struct PyComposer {
    inner: Option<Composer>,
}

impl PyComposer {
    fn composer(&mut self) -> PyResult<&mut Composer> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("this Composer has already finished"))
    }
}

#[pymethods]
impl PyComposer {
    /// `means` `{layer: (D,)}` neutral means; `whitener` the neutral metric.
    #[new]
    #[pyo3(signature = (n_layers, means, whitener=None))]
    fn new(
        n_layers: usize,
        means: BTreeMap<usize, Bound<'_, PyAny>>,
        whitener: Option<PyRef<'_, PyWhitener>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Some(Composer::new(
                n_layers,
                vec_map(&means)?,
                whitener.map(|w| w.inner.clone()),
            )),
        })
    }

    /// A raw push fragment into `trigger`'s group: per layer a `(R, D)`
    /// basis and its `(R,)` target coordinates, pushed by `coeff`.
    #[pyo3(signature = (basis, coords, coeff, trigger=None))]
    fn add_push(
        &mut self,
        basis: BTreeMap<usize, Bound<'_, PyAny>>,
        coords: BTreeMap<usize, Bound<'_, PyAny>>,
        coeff: f64,
        trigger: Option<TriggerWire>,
    ) -> PyResult<()> {
        let fragment = PushFragment {
            basis: rows_map(&basis)?,
            coords: vec_map(&coords)?,
            coeff,
        };
        let control = control_of(trigger)?;
        self.composer()?.add_push(fragment, &control);
        Ok(())
    }

    /// A raw ablation fragment into `trigger`'s group: per layer the
    /// directions to remove (`(D,)` or `(R, D)`), by `coeff`.
    #[pyo3(signature = (directions, coeff, trigger=None))]
    fn add_ablate(
        &mut self,
        directions: BTreeMap<usize, Bound<'_, PyAny>>,
        coeff: f64,
        trigger: Option<TriggerWire>,
    ) -> PyResult<()> {
        let fragment = AblateFragment {
            directions: rows_map(&directions)?,
            coeff,
        };
        let control = control_of(trigger)?;
        self.composer()?.add_ablate(fragment, &control);
        Ok(())
    }

    /// A vector or projected profile `{layer: (D,)}` pushed by `alpha`.
    #[pyo3(signature = (name, directions, alpha, trigger=None, layers=None))]
    fn add_vector(
        &mut self,
        py: Python<'_>,
        name: &str,
        directions: BTreeMap<usize, Bound<'_, PyAny>>,
        alpha: f64,
        trigger: Option<TriggerWire>,
        layers: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let directions = vec_map(&directions)?;
        let control = control_of(trigger)?;
        let scope = layers_in(layers.as_ref())?;
        core(
            py,
            self.composer()?
                .add_vector(name, &directions, alpha, &control, &scope),
        )
    }

    /// A `!` ablation of a profile `{layer: (D,)}` by `coeff`.
    #[pyo3(signature = (name, directions, coeff, trigger=None, layers=None))]
    fn add_ablation(
        &mut self,
        py: Python<'_>,
        name: &str,
        directions: BTreeMap<usize, Bound<'_, PyAny>>,
        coeff: f64,
        trigger: Option<TriggerWire>,
        layers: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let directions = vec_map(&directions)?;
        let control = control_of(trigger)?;
        let scope = layers_in(layers.as_ref())?;
        core(
            py,
            self.composer()?
                .add_ablation(name, &directions, coeff, &control, &scope),
        )
    }

    /// A `%` term at `position` (a node label or a coordinate tuple). `name`
    /// is the manifold's registry key; `term` the stack key a layer-clause
    /// error names (default `name`).
    #[pyo3(signature = (name, manifold, position, along, onto=0.0, trigger=None, layers=None, term=None))]
    #[allow(clippy::too_many_arguments)]
    fn add_manifold(
        &mut self,
        py: Python<'_>,
        name: &str,
        manifold: PyRef<'_, PyManifold>,
        position: Bound<'_, PyAny>,
        along: f64,
        onto: f64,
        trigger: Option<TriggerWire>,
        layers: Option<Bound<'_, PyAny>>,
        term: Option<&str>,
    ) -> PyResult<()> {
        let position = position_in(&position)?;
        let control = control_of(trigger)?;
        let scope = layers_in(layers.as_ref())?;
        let manifold = manifold.inner.clone();
        let term = term.unwrap_or(name);
        core(
            py,
            self.composer()?.add_manifold(
                term, name, manifold, &position, along, onto, &control, &scope,
            ),
        )
    }

    /// A unit mean-ablation: coordinates `[start, stop)` of the `width`-wide
    /// site `point` (`"mlp.act"`, `"attn.z"`, `"mlp.experts"`) at `layer`.
    #[pyo3(signature = (name, layer, point, start, stop, width, mean, coeff, trigger=None, expert=false))]
    #[allow(clippy::too_many_arguments)]
    fn add_unit(
        &mut self,
        py: Python<'_>,
        name: &str,
        layer: usize,
        point: &str,
        start: usize,
        stop: usize,
        width: usize,
        mean: Bound<'_, PyAny>,
        coeff: f64,
        trigger: Option<TriggerWire>,
        expert: bool,
    ) -> PyResult<()> {
        let spec = UnitSpec {
            layer,
            point: point_of(point)?,
            expert,
            start,
            stop,
            width,
            mean: vec_of(&mean)?,
        };
        let control = control_of(trigger)?;
        core(py, self.composer()?.add_unit(name, spec, coeff, &control))
    }

    /// Synthesize, lower and assemble; the composer is spent.
    fn finish(&mut self, py: Python<'_>) -> PyResult<PyProgram> {
        let composer = self
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("this Composer has already finished"))?;
        Ok(PyProgram {
            inner: Arc::new(core(py, composer.finish())?),
        })
    }
}

// ---------------------------------------------------------------- program ---

/// A lowered steering program.
#[pyclass(frozen, name = "Program", module = "drowse._core")]
pub struct PyProgram {
    inner: Arc<Program>,
}

fn residual_out<'py>(py: Python<'py>, write: &ResidualWrite) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    match write {
        ResidualWrite::Affine(affine) => {
            out.set_item("kind", "affine")?;
            out.set_item("control", affine.control)?;
            out.set_item("eff_along", affine.eff_along)?;
            match &affine.push {
                Some(push) => out.set_item("push", f32_vec(py, push))?,
                None => out.set_item("push", py.None())?,
            }
            match &affine.ablate {
                None => out.set_item("ablate", py.None())?,
                Some(ablate) => {
                    let inner = PyDict::new(py);
                    inner.set_item("read", f32_mat(py, &ablate.read.0)?)?;
                    inner.set_item("write", f32_mat(py, &ablate.write.0)?)?;
                    inner.set_item("scale", f32_vec(py, &ablate.scale))?;
                    inner.set_item("mean_proj", f32_vec(py, &ablate.mean_proj))?;
                    out.set_item("ablate", inner)?;
                }
            }
        }
        ResidualWrite::Curved(curved) => {
            out.set_item("kind", "curved")?;
            out.set_item("control", curved.control)?;
            out.set_item("name", &curved.name)?;
            out.set_item("mean", f32_vec(py, &curved.frame.mean))?;
            out.set_item("basis", f32_mat(py, &curved.frame.basis.0)?)?;
            out.set_item("read", f32_mat(py, &curved.frame.read.0)?)?;
            let s = &curved.surface;
            out.set_item("node_params", f32_mat(py, &s.node_params)?)?;
            out.set_item("rbf_weights", f32_mat(py, &s.rbf_weights)?)?;
            out.set_item("poly_coeffs", f32_mat(py, &s.poly_coeffs)?)?;
            out.set_item("coord_offset", f32_vec(py, &s.coord_offset))?;
            out.set_item("coord_scale", f32_vec(py, &s.coord_scale))?;
            match &s.sigma {
                Some((w, p)) => {
                    out.set_item("sigma_rbf_weights", f32_mat(py, w)?)?;
                    out.set_item("sigma_poly_coeffs", f32_mat(py, p)?)?;
                }
                None => {
                    out.set_item("sigma_rbf_weights", py.None())?;
                    out.set_item("sigma_poly_coeffs", py.None())?;
                }
            }
            out.set_item("domain", spec_out(py, &curved.domain.to_spec())?)?;
            out.set_item("target", f32_vec(py, &curved.target))?;
            out.set_item("origin", f32_vec(py, &curved.origin))?;
            out.set_item("along", curved.along)?;
            out.set_item("onto", curved.onto)?;
            out.set_item("norm_cap", curved.norm_cap)?;
            out.set_item("damping", curved.damping)?;
            out.set_item("foot", curved.foot)?;
            out.set_item("cold_steps", curved.cold_steps)?;
            out.set_item("warm_steps", curved.warm_steps)?;
        }
    }
    Ok(out)
}

fn unit_out<'py>(py: Python<'py>, write: &UnitWrite) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    match write {
        UnitWrite::Dense(dense) => {
            out.set_item("kind", "dense")?;
            out.set_item("control", dense.control)?;
            out.set_item("point", dense.point.as_str())?;
            out.set_item("width", dense.width)?;
            let coords: Vec<i64> = dense.coords.iter().map(|c| i64::from(*c)).collect();
            out.set_item("coords", PyArray1::from_vec(py, coords))?;
            out.set_item("keep", f32_vec(py, &dense.keep))?;
            out.set_item("shift", f32_vec(py, &dense.shift))?;
            out.set_item("from_position", dense.from_position)?;
        }
        UnitWrite::Sparse(sparse) => {
            out.set_item("kind", "sparse")?;
            out.set_item("control", sparse.control)?;
            out.set_item("point", "mlp.experts")?;
            let neurons = PyList::empty(py);
            for n in &sparse.neurons {
                neurons.append((n.index, n.keep, n.bias))?;
            }
            out.set_item("neurons", neurons)?;
            let experts = PyList::empty(py);
            for e in &sparse.experts {
                experts.append((e.index, e.keep, f32_vec(py, &e.bias)))?;
            }
            out.set_item("experts", experts)?;
            out.set_item("from_position", sparse.from_position)?;
        }
    }
    Ok(out)
}

fn feet_in(feet: Vec<Option<Bound<'_, PyAny>>>) -> PyResult<Vec<Option<Vec<f64>>>> {
    feet.into_iter()
        .map(|f| f.as_ref().map(vec_of).transpose())
        .collect()
}

#[pymethods]
impl PyProgram {
    fn __bool__(&self) -> bool {
        !self.inner.is_empty()
    }

    #[getter]
    fn format(&self) -> u32 {
        self.inner.format
    }

    #[getter]
    fn n_layers(&self) -> u32 {
        self.inner.shape.n_layers
    }

    #[getter]
    fn d_model(&self) -> u32 {
        self.inner.shape.d_model
    }

    /// The controls, `controls[0]` always-on, as trigger wire tuples.
    #[getter]
    fn controls(&self) -> Vec<TriggerWire> {
        self.inner.controls.iter().map(trigger_out).collect()
    }

    /// The probe keys the gated controls read, in first-use order.
    #[getter]
    fn gate_keys(&self) -> Vec<String> {
        self.inner.gate_keys.clone()
    }

    /// What the program reads back: `(probe, [(kind, arg), ...])` per read,
    /// one per gated probe in first-use order.
    fn reads<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for read in &self.inner.reads {
            let channels = PyList::empty(py);
            for channel in &read.channels {
                channels.append(channel_out(py, channel)?)?;
            }
            out.append((read.probe.as_str(), channels))?;
        }
        Ok(out)
    }

    /// Each gate key's source, `(key, read index, (kind, arg))`, in
    /// `gate_keys` order.
    fn gate_sources<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for (key, source) in self.inner.gate_keys.iter().zip(&self.inner.gate_sources) {
            out.append((key.as_str(), source.read, channel_out(py, &source.channel)?))?;
        }
        Ok(out)
    }

    /// One foot length per curved write's state.
    #[getter]
    fn state_lens(&self) -> Vec<u32> {
        self.inner.state.iter().map(|s| s.len).collect()
    }

    /// The steered layers, ascending.
    fn layers(&self) -> Vec<u32> {
        self.inner.layers.keys().copied().collect()
    }

    /// Where each control fires in one forward, as fire codes (`0` off, `1`
    /// every row, `2` the last row alone): a prefill (`ends_prompt` when its
    /// last row is the prompt's last position; `rows` its row count, `0`
    /// when unknown) or the decode step producing token `gen_step`
    /// (`scores`: last-step probe scores by key; a missing one leaves its
    /// gate shut).
    #[pyo3(signature = (
        prefill=false, thinking=false, gen_step=0, scores=None, ends_prompt=false, rows=0
    ))]
    fn frame(
        &self,
        prefill: bool,
        thinking: bool,
        gen_step: u32,
        scores: Option<HashMap<String, f64>>,
        ends_prompt: bool,
        rows: u32,
    ) -> Vec<u32> {
        let gates = gates_of(&self.inner.gate_keys, scores);
        self.inner
            .frame(&TriggerState {
                prefill,
                ends_prompt,
                rows,
                thinking,
                gen_step,
                gates: &gates,
            })
            .into_iter()
            .map(|fire| u32::from(fire.code()))
            .collect()
    }

    /// `layer`'s residual writes in order, as dicts.
    fn residual<'py>(&self, py: Python<'py>, layer: u32) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        if let Some(ops) = self.inner.layers.get(&layer) {
            for write in &ops.residual {
                out.append(residual_out(py, write)?)?;
            }
        }
        Ok(out)
    }

    /// `layer`'s unit writes in order, as dicts.
    fn units<'py>(&self, py: Python<'py>, layer: u32) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        if let Some(ops) = self.inner.layers.get(&layer) {
            for write in &ops.units {
                out.append(unit_out(py, write)?)?;
            }
        }
        Ok(out)
    }

    /// `{layer: (D,)}` constant adds when the program is one, else `None`.
    /// The sparse neurons whose down columns `to_melatonin_wire` needs, by
    /// layer: `{layer: [neuron, ...]}`.
    fn melatonin_down_needed(&self) -> BTreeMap<u32, Vec<u32>> {
        self.inner.sparse_down_needed()
    }

    /// The program as versioned, byte-stable JSON (`PROGRAM_JSON_VERSION`):
    /// the same text from every binding on every platform.
    fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        core(py, self.inner.to_json())
    }

    /// The program `to_json` wrote, checked so it executes as safely as a
    /// composed one (`RequestError` otherwise).
    #[staticmethod]
    fn from_json(py: Python<'_>, text: &str) -> PyResult<Self> {
        Ok(Self {
            inner: Arc::new(core(py, Program::from_json(text))?),
        })
    }

    /// The program as melatonin hook-program wire v1 on a model of width
    /// `d_model` whose `layers` hold one `(head_dim, attn_proj, mlp_proj)`
    /// each (from melatonin's `sites()`); `residual_probes` each residual-reading probe the
    /// generation serves with its layers, and `sparse_down` the columns
    /// `melatonin_down_needed` lists (`{layer: {neuron: [D]}}`).
    #[pyo3(signature = (d_model, layers, residual_probes=None, sparse_down=None))]
    fn to_melatonin_wire(
        &self,
        py: Python<'_>,
        d_model: u32,
        layers: Vec<(u32, bool, bool)>,
        residual_probes: Option<BTreeMap<String, Vec<u32>>>,
        sparse_down: Option<BTreeMap<u32, BTreeMap<u32, Bound<'_, PyAny>>>>,
    ) -> PyResult<PyMelatoninWire> {
        let sites = sites_in(
            layers.len() as u32,
            d_model,
            layers,
            residual_probes.unwrap_or_default(),
        );
        let down = down_in(sparse_down.unwrap_or_default())?;
        emit(py, &self.inner, &sites, &down)
    }

    fn static_offsets<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(offsets) = self.inner.static_offsets() else {
            return Ok(None);
        };
        let out = PyDict::new(py);
        for (layer, offset) in offsets {
            out.set_item(layer, f32_vec(py, &offset))?;
        }
        Ok(Some(out))
    }

    /// The f64 reference: `layer`'s residual writes on one forward's rows
    /// `h` (`T × D`) under `frame`, threading `feet` (one per state, `None`
    /// cold). Returns `(h, feet)`.
    fn reference_residual<'py>(
        &self,
        py: Python<'py>,
        layer: u32,
        h: Mat<'py>,
        frame: Vec<u32>,
        feet: Vec<Option<Bound<'py, PyAny>>>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyList>)> {
        let frame = frame_in(frame)?;
        let mut rows = mat(&h);
        let mut feet = feet_in(feet)?;
        core(
            py,
            reference::apply_residual(&self.inner, layer, &mut rows, &frame, &mut feet),
        )?;
        let out = PyList::empty(py);
        for foot in &feet {
            match foot {
                Some(f) => out.append(out_vec(py, f))?,
                None => out.append(py.None())?,
            }
        }
        Ok((out_mat(py, &rows)?, out))
    }

    /// The f64 reference: `layer`'s dense unit writes at `point` on one
    /// forward's site input `x` (`T × width`), the row `sink_column` kept.
    #[pyo3(signature = (layer, point, x, frame, sink_column=None))]
    fn reference_units<'py>(
        &self,
        py: Python<'py>,
        layer: u32,
        point: &str,
        x: Mat<'py>,
        frame: Vec<u32>,
        sink_column: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let frame = frame_in(frame)?;
        let UnitPoint::Dense(point) = point_of(point)? else {
            return Err(PyValueError::new_err(
                "the reference runs dense unit writes only",
            ));
        };
        let mut rows = mat(&x);
        core(
            py,
            reference::apply_units(&self.inner, layer, point, &mut rows, &frame, sink_column),
        )?;
        out_mat(py, &rows)
    }

    /// Pack the `index`-th residual write at `layer` (must be curved) into its
    /// melatonin WGSL kernel `(source, entry_point, params, state_len)`.
    #[pyo3(signature = (layer, index=0))]
    fn pack_curved<'py>(
        &self,
        py: Python<'py>,
        layer: u32,
        index: usize,
    ) -> PyResult<PackedCurved<'py>> {
        let write = self
            .inner
            .layers
            .get(&layer)
            .and_then(|ops| ops.residual.get(index))
            .ok_or_else(|| {
                PyValueError::new_err(format!("no residual write {index} at layer {layer}"))
            })?;
        let ResidualWrite::Curved(curved) = write else {
            return Err(PyValueError::new_err(format!(
                "residual write {index} at layer {layer} is not curved"
            )));
        };
        let packed = core(py, drowse_core::curved_wgsl::pack_curved(curved))?;
        Ok((
            packed.source,
            packed.entry_point,
            PyArray1::from_vec(py, packed.params),
            packed.state_len,
            packed.uniforms,
        ))
    }

    /// Emit a combined melatonin hook-program wire v1 running unit-activity
    /// replay reducers ahead of this steering program's writes.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (layers, row_count, spans, d_model, site_layers, *, traces=Vec::new(), population_row=None, population_layers=Vec::new(), residual_probes=None, sparse_down=None))]
    fn to_activity_wire(
        &self,
        py: Python<'_>,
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
    ) -> PyResult<super::replay::PyActivityWire> {
        super::replay::program_to_activity_wire(
            py,
            &self.inner,
            layers,
            row_count,
            spans,
            d_model,
            site_layers,
            traces,
            population_row,
            population_layers,
            residual_probes,
            sparse_down,
        )
    }
}

// -------------------------------------------------------------- functions ---

/// Whether `trigger` fires at one position (`scores` by probe key): a
/// prompt position (`prefill`) or generated position `gen_step` (0 is the
/// prompt's last position, which samples the first generated token).
#[pyfunction]
#[pyo3(signature = (trigger, prefill=false, thinking=false, gen_step=0, scores=None))]
fn trigger_fires(
    trigger: TriggerWire,
    prefill: bool,
    thinking: bool,
    gen_step: u32,
    scores: Option<HashMap<String, f64>>,
) -> PyResult<bool> {
    let control = trigger_in(trigger)?;
    let score = match (&control.gate, &scores) {
        (Some(gate), Some(scores)) => scores.get(&gate.probe).copied().unwrap_or(f64::NAN),
        _ => f64::NAN,
    };
    Ok(control.fires(prefill, thinking, gen_step, score))
}

/// The layers a term's `{…}` clause selects, or `None` for all it is
/// fitted at.
#[pyfunction]
#[pyo3(signature = (term, fitted, layers, n_layers))]
fn select_term_layers(
    py: Python<'_>,
    term: &str,
    fitted: Vec<usize>,
    layers: Option<Bound<'_, PyAny>>,
    n_layers: usize,
) -> PyResult<Option<Vec<usize>>> {
    let scope = layers_in(layers.as_ref())?;
    core(
        py,
        core_compose::select_term_layers(term, fitted, &scope, n_layers),
    )
}

/// An affine `%` term's push: `({layer: (R, D) basis}, {layer: (R,) coords})`.
#[pyfunction]
fn affine_manifold_push<'py>(
    py: Python<'py>,
    manifold: PyRef<'py, PyManifold>,
    position: Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let position = position_in(&position)?;
    let (basis, coords) = core(
        py,
        core_compose::affine_manifold_push(&manifold.inner, &position),
    )?;
    let basis_out = PyDict::new(py);
    for (layer, rows) in &basis {
        basis_out.set_item(layer, out_mat(py, rows)?)?;
    }
    let coords_out = PyDict::new(py);
    for (layer, c) in &coords {
        coords_out.set_item(layer, out_vec(py, c))?;
    }
    Ok((basis_out, coords_out))
}

/// `(role, notes)` for a scope's entries: `("additive", key)`,
/// `("manifold", manifold | None, position, coeff)` or `("other",)`.
#[pyfunction]
fn resolve_scope_role(
    py: Python<'_>,
    entries: Vec<Bound<'_, PyTuple>>,
) -> PyResult<(Option<String>, Vec<String>)> {
    enum Owned {
        Additive(String),
        Manifold(Option<Py<PyManifold>>, drowse_core::ir::Position, f64),
        Other,
    }
    let mut owned = Vec::with_capacity(entries.len());
    for entry in &entries {
        let kind: String = entry.get_item(0)?.extract()?;
        owned.push(match kind.as_str() {
            "additive" => Owned::Additive(entry.get_item(1)?.extract()?),
            "manifold" => {
                let manifold = entry.get_item(1)?;
                let manifold = if manifold.is_none() {
                    None
                } else {
                    Some(manifold.extract::<Py<PyManifold>>()?)
                };
                Owned::Manifold(
                    manifold,
                    position_in(&entry.get_item(2)?)?,
                    entry.get_item(3)?.extract()?,
                )
            }
            _ => Owned::Other,
        });
    }
    let manifolds: Vec<Option<Arc<drowse_core::fit::manifold::Manifold>>> = owned
        .iter()
        .map(|o| match o {
            Owned::Manifold(Some(m), _, _) => Some(m.get().inner.clone()),
            _ => None,
        })
        .collect();
    let scope: Vec<ScopeEntry<'_>> = owned
        .iter()
        .zip(&manifolds)
        .map(|(o, m)| match o {
            Owned::Additive(key) => ScopeEntry::Additive(key),
            Owned::Manifold(_, position, coeff) => ScopeEntry::Manifold {
                manifold: m.as_deref(),
                position,
                coeff: *coeff,
            },
            Owned::Other => ScopeEntry::Other,
        })
        .collect();
    core(py, core_compose::resolve_scope_role(&scope))
}

/// `(fitted, share, layers)` for one term, weighed alone: `source` is
/// `("unit", layer)`, `("ablation", fitted)`, `("manifold", manifold,
/// position)` or `("push", {layer: (D,)})`.
#[pyfunction]
#[pyo3(signature = (name, source, layers, n_layers, means, whitener=None))]
#[allow(clippy::type_complexity)]
fn term_layers(
    py: Python<'_>,
    name: &str,
    source: Bound<'_, PyTuple>,
    layers: Option<Bound<'_, PyAny>>,
    n_layers: usize,
    means: BTreeMap<usize, Bound<'_, PyAny>>,
    whitener: Option<PyRef<'_, PyWhitener>>,
) -> PyResult<(Vec<usize>, Vec<f64>, Vec<usize>)> {
    let scope = layers_in(layers.as_ref())?;
    let means = vec_map(&means)?;
    let whitener = whitener.map(|w| w.inner.clone());
    let kind: String = source.get_item(0)?.extract()?;
    let result = match kind.as_str() {
        "unit" => {
            let layer: usize = source.get_item(1)?.extract()?;
            core_compose::term_layers(
                name,
                TermSource::Unit { layer },
                &scope,
                n_layers,
                &means,
                whitener.as_deref(),
            )
        }
        "ablation" => {
            let fitted: Vec<usize> = source.get_item(1)?.extract()?;
            core_compose::term_layers(
                name,
                TermSource::Ablation { fitted: &fitted },
                &scope,
                n_layers,
                &means,
                whitener.as_deref(),
            )
        }
        "manifold" => {
            let manifold: PyRef<'_, PyManifold> = source.get_item(1)?.extract()?;
            let position = position_in(&source.get_item(2)?)?;
            core_compose::term_layers(
                name,
                TermSource::Manifold {
                    manifold: &manifold.inner,
                    position: &position,
                },
                &scope,
                n_layers,
                &means,
                whitener.as_deref(),
            )
        }
        "push" => {
            let directions: BTreeMap<usize, Bound<'_, PyAny>> = source.get_item(1)?.extract()?;
            let directions = vec_map(&directions)?;
            core_compose::term_layers(
                name,
                TermSource::Push {
                    directions: &directions,
                },
                &scope,
                n_layers,
                &means,
                whitener.as_deref(),
            )
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown term source {other:?}"
            )));
        }
    };
    let out = core(py, result)?;
    Ok((out.fitted, out.share, out.layers))
}

/// Merge push fragments `(basis {layer: (R, D)}, coords {layer: (R,)},
/// coeff)` and ablation fragments `({layer: (R, D) | (D,)}, coeff)` into one
/// frame per layer: `{layer: {mean, basis, read, target, kappa, share}}`.
#[pyfunction]
#[pyo3(signature = (push, ablate, means, whitener=None, eps=SYNTH_EPS))]
#[allow(clippy::type_complexity)]
fn synthesize_subspace<'py>(
    py: Python<'py>,
    push: Vec<(
        BTreeMap<usize, Bound<'py, PyAny>>,
        BTreeMap<usize, Bound<'py, PyAny>>,
        f64,
    )>,
    ablate: Vec<(BTreeMap<usize, Bound<'py, PyAny>>, f64)>,
    means: BTreeMap<usize, Bound<'py, PyAny>>,
    whitener: Option<PyRef<'py, PyWhitener>>,
    eps: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let push = push
        .iter()
        .map(|(basis, coords, coeff)| {
            Ok(PushFragment {
                basis: rows_map(basis)?,
                coords: vec_map(coords)?,
                coeff: *coeff,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let ablate = ablate
        .iter()
        .map(|(directions, coeff)| {
            Ok(AblateFragment {
                directions: rows_map(directions)?,
                coeff: *coeff,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let means = vec_map(&means)?;
    let whitener = whitener.map(|w| w.inner.clone());
    let synth = core(
        py,
        core_synthesize(&push, &ablate, &means, whitener.as_deref(), eps),
    )?;
    let out = PyDict::new(py);
    for (layer, s) in &synth {
        let d = PyDict::new(py);
        d.set_item("mean", out_vec(py, &s.mean))?;
        d.set_item("basis", out_mat(py, &s.basis)?)?;
        d.set_item("read", out_mat(py, &s.read)?)?;
        d.set_item("target", out_vec(py, &s.target))?;
        d.set_item("kappa", out_vec(py, &s.kappa))?;
        d.set_item("share", s.share)?;
        out.set_item(layer, d)?;
    }
    Ok(out)
}

/// Ordered Gram-Schmidt of write `rows` in the metric their `reads` define:
/// `(basis, read, kept)`.
#[pyfunction]
#[pyo3(signature = (rows, reads, eps=ORTHO_EPS))]
#[allow(clippy::type_complexity)]
fn ortho_frame<'py>(
    py: Python<'py>,
    rows: Bound<'py, PyAny>,
    reads: Bound<'py, PyAny>,
    eps: f64,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Vec<usize>,
)> {
    let rows = rows_of(&rows)?;
    let reads = rows_of(&reads)?;
    if rows.rows != reads.rows || rows.cols != reads.cols {
        return Err(core(
            py,
            Err::<(), _>(CoreError::new(
                ErrorKind::Value,
                "rows and reads must have one shape",
            )),
        )
        .unwrap_err());
    }
    let (basis, read, kept) = core(py, core_ortho_frame(&rows, &reads, eps))?;
    Ok((out_mat(py, &basis)?, out_mat(py, &read)?, kept))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyComposer>()?;
    m.add_class::<PyProgram>()?;
    m.add("PROGRAM_FORMAT", drowse_core::program::PROGRAM_FORMAT)?;
    m.add(
        "PROGRAM_JSON_VERSION",
        drowse_core::program_json::PROGRAM_JSON_VERSION,
    )?;
    {
        use drowse_core::compose::lower as gains;
        m.add("SUBSPACE_GAIN", gains::SUBSPACE_GAIN)?;
        m.add("MANIFOLD_ALONG_GAIN", gains::MANIFOLD_ALONG_GAIN)?;
        m.add("MANIFOLD_ONTO_GAIN", gains::MANIFOLD_ONTO_GAIN)?;
        m.add("CURVED_ORTHO_TOL", gains::CURVED_ORTHO_TOL)?;
        m.add("NORM_CAP", gains::NORM_CAP)?;
    }
    m.add_function(wrap_pyfunction!(trigger_fires, m)?)?;
    m.add_function(wrap_pyfunction!(select_term_layers, m)?)?;
    m.add_function(wrap_pyfunction!(affine_manifold_push, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_scope_role, m)?)?;
    m.add_function(wrap_pyfunction!(term_layers, m)?)?;
    m.add_function(wrap_pyfunction!(synthesize_subspace, m)?)?;
    m.add_function(wrap_pyfunction!(ortho_frame, m)?)?;
    Ok(())
}
