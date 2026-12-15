//! The read side for Python: gate keys, the geometry probe's attach algebra
//! and host read, nearest/assignment ranking, the unit taps' reading scales
//! and gate values ([`PyUnitGate`]), and the lens family's depth weights and
//! raise.
//!
//! The torch read engines (`drowse/readout/monitor*.py`) upload a
//! [`PyGeometryProbe`]'s factors once at attach and read on the device;
//! `GeometryProbe.read` is the same read on the host in f64, which tests
//! check the engines against. Arrays cross as f32 numpy (their storage
//! dtype); inputs are any float array.

use std::collections::BTreeMap;
use std::sync::Arc;

use drowse_core::fit::manifold::Manifold;
use drowse_core::fit::whitener::Whitener;
use drowse_core::naming::UnitKind;
use drowse_core::program::Rows;
use drowse_core::reads::geometry::{
    self as core_geometry, GeometryProbe, Overlay, ReadRequest, Reading,
};
use drowse_core::reads::{Channel, GateRef, MixerNorm, ReadFamily, UnitGate, lens, scales};
use numpy::{
    AllowTypeChange, PyArray1, PyArray2, PyArrayDyn, PyArrayLikeDyn, PyArrayMethods,
    PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::core;
use super::fit::{Mat, PyManifold, PyWhitener, mat, vec_map, vec_of};

fn f32_mat<'py>(py: Python<'py>, rows: &Rows) -> PyResult<Bound<'py, PyArray2<f32>>> {
    PyArray1::from_slice(py, &rows.data).reshape([rows.rows, rows.cols])
}

fn f32_list(values: &[f32]) -> Vec<f64> {
    values.iter().map(|v| f64::from(*v)).collect()
}

fn rows_list(rows: &Rows) -> Vec<Vec<f64>> {
    (0..rows.rows).map(|r| f32_list(rows.row(r))).collect()
}

/// A channel as `(kind, arg)`: `("axis", i)`, `("fraction", None)`,
/// `("membership", None)`, `("distance", label)`, `("assignment", label)`.
pub(crate) fn channel_out<'py>(
    py: Python<'py>,
    channel: &Channel,
) -> PyResult<Bound<'py, PyTuple>> {
    let (kind, arg): (&str, Bound<'py, PyAny>) = match channel {
        Channel::Axis { index } => ("axis", index.into_bound_py_any(py)?),
        Channel::Fraction => ("fraction", py.None().into_bound(py)),
        Channel::Membership => ("membership", py.None().into_bound(py)),
        Channel::Distance { label } => ("distance", label.into_bound_py_any(py)?),
        Channel::Assignment { label } => ("assignment", label.into_bound_py_any(py)?),
    };
    PyTuple::new(py, [kind.into_bound_py_any(py)?, arg])
}

fn family_of(name: &str) -> PyResult<ReadFamily> {
    ReadFamily::parse(name).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "unknown read family {name:?} (expected geometry, lens, sae or units)"
        ))
    })
}

// ------------------------------------------------------------- gate keys ---

/// A verbatim gate key as `(probe, kind, arg)`.
#[pyfunction]
fn parse_gate_ref<'py>(py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyTuple>> {
    let parsed = GateRef::parse(key);
    let channel = channel_out(py, &parsed.channel)?;
    PyTuple::new(
        py,
        [
            parsed.probe.into_bound_py_any(py)?,
            channel.get_item(0)?,
            channel.get_item(1)?,
        ],
    )
}

/// Raise `UnsupportedProbeChannelError` when a `family` probe never produces
/// the channel `key` reads.
#[pyfunction]
fn validate_gate_channel(py: Python<'_>, key: &str, family: &str) -> PyResult<()> {
    core(py, family_of(family)?.validate(&GateRef::parse(key)))
}

// ---------------------------------------------------------------- ranking ---

/// The `top_n` nearest candidates by raw distance, as `(index, distance /
/// label_scale)`; ties keep candidate order.
#[pyfunction]
fn rank_nearest(distances: Vec<f64>, top_n: usize, label_scale: f64) -> Vec<(usize, f64)> {
    core_geometry::rank_nearest(&distances, top_n, label_scale)
}

/// The soft assignment's `top_n` most probable candidates, as `(index, p)`.
#[pyfunction]
fn rank_assignment(
    distances: Vec<f64>,
    tau: Vec<f32>,
    logvol_bias: Vec<f32>,
    top_n: usize,
) -> Vec<(usize, f64)> {
    let probabilities = core_geometry::assignment_probabilities(&distances, &tau, &logvol_bias);
    core_geometry::rank_largest(&probabilities, top_n)
}

/// Per-axis depth center of mass and spread of `(layer, weight, coords)`.
#[pyfunction]
fn depth_stats(layers: Vec<(usize, f64, Vec<f64>)>, denom: f64) -> (Vec<f64>, Vec<f64>) {
    let refs: Vec<(usize, f64, &[f64])> = layers
        .iter()
        .map(|(layer, weight, coords)| (*layer, *weight, coords.as_slice()))
        .collect();
    core_geometry::depth_stats(&refs, denom)
}

// --------------------------------------------------------- geometry probe ---

/// A manifold attached as a whitened geometry probe: every factor a read
/// uploads, computed once on the host.
#[pyclass(frozen, name = "GeometryProbe", module = "drowse._core")]
pub struct PyGeometryProbe {
    inner: GeometryProbe,
    manifold: Arc<Manifold>,
    whitener: Arc<Whitener>,
}

fn reading_out<'py>(
    py: Python<'py>,
    probe: &GeometryProbe,
    reading: &Reading,
    subspace: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("empty", reading.is_empty())?;
    out.set_item("fraction", reading.fraction)?;
    out.set_item("coords", reading.coords.clone())?;
    out.set_item("residual", reading.residual)?;
    out.set_item("membership", reading.membership)?;
    out.set_item("distances", reading.distances.clone())?;
    out.set_item("probabilities", reading.probabilities.clone())?;
    let label = |index: usize| probe.candidate_labels[index].clone();
    let nearest: Vec<(String, f64)> = reading
        .nearest(probe)
        .into_iter()
        .map(|(c, d)| (label(c), d))
        .collect();
    let assignment: Vec<(String, f64)> = reading
        .assignment(probe)
        .into_iter()
        .map(|(c, p)| (label(c), p))
        .collect();
    out.set_item("nearest", nearest)?;
    out.set_item("assignment", assignment)?;
    let per_layer = |f: &dyn Fn(&core_geometry::LayerTerms) -> Bound<'py, PyAny>| {
        let dict = PyDict::new(py);
        for terms in &reading.layers {
            dict.set_item(terms.layer, f(terms))?;
        }
        Ok::<_, PyErr>(dict)
    };
    out.set_item(
        "fraction_per_layer",
        per_layer(&|t| t.fraction.into_bound_py_any(py).unwrap())?,
    )?;
    out.set_item(
        "coords_per_layer",
        per_layer(&|t| PyTuple::new(py, &t.coords).unwrap().into_any())?,
    )?;
    out.set_item(
        "residual_per_layer",
        per_layer(&|t| t.residual.into_bound_py_any(py).unwrap())?,
    )?;
    if subspace {
        out.set_item(
            "subspace_coords_per_layer",
            per_layer(&|t| PyTuple::new(py, &t.query).unwrap().into_any())?,
        )?;
    }
    out.set_item("depth_com", PyTuple::new(py, &reading.depth_com)?)?;
    out.set_item("depth_spread", PyTuple::new(py, &reading.depth_spread)?)?;
    out.set_item("feet", reading.feet.clone())?;
    Ok(out)
}

#[pymethods]
impl PyGeometryProbe {
    /// Attach `manifold` as the probe `name` under `whitener`, which must
    /// cover every fitted layer (`WhitenerError` otherwise).
    #[new]
    #[pyo3(signature = (name, manifold, whitener, top_n=core_geometry::DEFAULT_NEAREST_TOP_N))]
    fn new(
        py: Python<'_>,
        name: &str,
        manifold: PyRef<'_, PyManifold>,
        whitener: Option<PyRef<'_, PyWhitener>>,
        top_n: i64,
    ) -> PyResult<Self> {
        let manifold = manifold.inner.clone();
        let whitener = whitener.map(|w| w.inner.clone());
        let inner = core(
            py,
            py.detach(|| GeometryProbe::attach(name, &manifold, whitener.as_deref(), top_n)),
        )?;
        Ok(Self {
            inner,
            manifold,
            whitener: whitener.expect("attach refuses a missing whitener"),
        })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn is_affine(&self) -> bool {
        self.inner.is_affine
    }

    #[getter]
    fn inject_neutral(&self) -> bool {
        self.inner.inject_neutral
    }

    /// The requested nearest count (negative counts back from the
    /// candidates).
    #[getter]
    fn top_n(&self) -> i64 {
        self.inner.top_n
    }

    /// How many candidates a reading lists.
    #[getter]
    fn listed(&self) -> usize {
        self.inner.top_n()
    }

    #[getter]
    fn candidate_labels(&self) -> Vec<String> {
        self.inner.candidate_labels.clone()
    }

    #[getter]
    fn label_scale(&self) -> f64 {
        self.inner.label_scale
    }

    #[getter]
    fn has_sigma(&self) -> bool {
        self.inner.has_sigma
    }

    /// Each candidate's soft-assignment bandwidth `τ` (f32), or `None`.
    #[getter]
    fn tau<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f32>>> {
        self.inner.tau.as_ref().map(|t| PyArray1::from_slice(py, t))
    }

    /// `−R·log τ` per candidate (f32), or `None`.
    #[getter]
    fn logvol_bias<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f32>>> {
        self.inner
            .logvol_bias
            .as_ref()
            .map(|t| PyArray1::from_slice(py, t))
    }

    /// The authoring node coordinates as lists (the probe listing's).
    #[getter]
    fn node_coords(&self) -> Vec<Vec<f64>> {
        rows_list(&self.inner.node_coords)
    }

    /// The probed layers, ascending.
    #[getter]
    fn layers(&self) -> Vec<usize> {
        self.inner.layers.iter().map(|l| l.layer).collect()
    }

    /// The candidate a label names (a duplicated label names its last node).
    fn candidate(&self, label: &str) -> Option<usize> {
        self.inner.candidate(label)
    }

    /// One layer's factors: `rank`, `share` (normalized), `raw_share`, and
    /// f32 arrays `s_mean`, `m_r_inv`, `chol`, `node_reduced`, `node_white`,
    /// `neutral_white`, `candidates_white`, `coord_S` / `coord_b` (flat
    /// layers; else `None`).
    fn layer<'py>(&self, py: Python<'py>, layer: usize) -> PyResult<Bound<'py, PyDict>> {
        let l = self.inner.layer(layer).ok_or_else(|| {
            pyo3::exceptions::PyKeyError::new_err(format!("probe has no layer {layer}"))
        })?;
        let out = PyDict::new(py);
        out.set_item("rank", l.rank)?;
        out.set_item("share", l.share)?;
        out.set_item("raw_share", l.raw_share)?;
        out.set_item("s_mean", PyArray1::from_slice(py, &l.s_mean))?;
        out.set_item("m_r_inv", f32_mat(py, &l.m_r_inv)?)?;
        out.set_item("chol", f32_mat(py, &l.chol)?)?;
        out.set_item("node_reduced", f32_mat(py, &l.node_reduced)?)?;
        out.set_item("node_white", f32_mat(py, &l.node_white)?)?;
        out.set_item("neutral_white", PyArray1::from_slice(py, &l.neutral_white))?;
        out.set_item(
            "candidates_white",
            f32_mat(py, &l.candidates_white(self.inner.inject_neutral))?,
        )?;
        match &l.coord_map {
            Some((s, b)) => {
                out.set_item("coord_S", f32_mat(py, s)?)?;
                out.set_item("coord_b", PyArray1::from_slice(py, b))?;
            }
            None => {
                out.set_item("coord_S", py.None())?;
                out.set_item("coord_b", py.None())?;
            }
        }
        Ok(out)
    }

    /// The inspector's static plot payload (lists throughout).
    fn geometry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let layers = core(py, py.detach(|| self.inner.geometry(&self.manifold)))?;
        let n = self.inner.intrinsic_dim();
        let out = PyDict::new(py);
        out.set_item("name", &self.inner.name)?;
        out.set_item("manifold", &self.inner.manifold)?;
        out.set_item("intrinsic_dim", n)?;
        out.set_item("is_affine", self.inner.is_affine)?;
        out.set_item("node_labels", self.inner.node_labels.clone())?;
        let first = layers.first().map(|l| l.rank);
        out.set_item("rank_uniform", layers.iter().all(|l| Some(l.rank) == first))?;
        let per_layer = PyDict::new(py);
        for l in &layers {
            let entry = PyDict::new(py);
            entry.set_item("layer", l.layer)?;
            entry.set_item("rank", l.rank)?;
            entry.set_item("intrinsic_dim", n)?;
            entry.set_item("is_affine", l.is_affine)?;
            entry.set_item("node_white", rows_list(&l.node_white))?;
            entry.set_item("neutral_white", f32_list(&l.neutral_white))?;
            entry.set_item("pca_rotation", l.pca_rotation.as_ref().map(rows_list))?;
            entry.set_item("explained_variance_pcs", l.explained_variance.clone())?;
            entry.set_item("mahalanobis_share", l.share)?;
            let overlay = match &l.overlay {
                None => py.None().into_bound(py),
                Some(Overlay::Curve(points)) => {
                    let o = PyDict::new(py);
                    o.set_item("kind", "curve")?;
                    o.set_item("points", rows_list(points))?;
                    o.into_any()
                }
                Some(Overlay::Surface { points, grid }) => {
                    let o = PyDict::new(py);
                    o.set_item("kind", "surface")?;
                    o.set_item("points", rows_list(points))?;
                    o.set_item("grid_shape", vec![grid.0, grid.1])?;
                    o.into_any()
                }
            };
            entry.set_item("overlay", overlay)?;
            per_layer.set_item(l.layer.to_string(), entry)?;
        }
        out.set_item("layers", per_layer)?;
        Ok(out)
    }

    /// The probe read on the host in f64 at one state (`hidden`: `{layer:
    /// (D,)}`; the read sees the probe layers among them). `warm` carries a
    /// curved probe's feet from the previous sequential read.
    #[pyo3(signature = (
        hidden, foot=true, distances=true, traces=true, subspace=false,
        n_layers=None, warm=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn read<'py>(
        &self,
        py: Python<'py>,
        hidden: BTreeMap<usize, Bound<'py, PyAny>>,
        foot: bool,
        distances: bool,
        traces: bool,
        subspace: bool,
        n_layers: Option<usize>,
        warm: Option<Vec<Bound<'py, PyAny>>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let hidden = vec_map(&hidden)?;
        let warm = warm
            .map(|feet| feet.iter().map(vec_of).collect::<PyResult<Vec<_>>>())
            .transpose()?;
        let request = ReadRequest {
            foot,
            distances,
            traces,
            subspace,
            n_layers,
        };
        let reading = core(
            py,
            py.detach(|| {
                self.inner.read(
                    &self.manifold,
                    &self.whitener,
                    &hidden,
                    request,
                    warm.as_deref(),
                )
            }),
        )?;
        reading_out(py, &self.inner, &reading, subspace)
    }

    /// The gate scalar `key` reads from a host reading, or `None` when the
    /// reading does not carry it.
    fn gate_value(
        &self,
        py: Python<'_>,
        hidden: BTreeMap<usize, Bound<'_, PyAny>>,
        key: &str,
    ) -> PyResult<Option<f64>> {
        let hidden = vec_map(&hidden)?;
        let gate = GateRef::parse(key);
        let request = ReadRequest {
            foot: matches!(gate.channel, Channel::Axis { .. } | Channel::Membership),
            distances: matches!(
                gate.channel,
                Channel::Distance { .. } | Channel::Assignment { .. }
            ),
            traces: false,
            subspace: false,
            n_layers: None,
        };
        let reading = core(
            py,
            self.inner
                .read(&self.manifold, &self.whitener, &hidden, request, None),
        )?;
        Ok(reading.value(&self.inner, &gate.channel))
    }
}

// ------------------------------------------------------------ unit scales ---

/// One unit kind's reading scales over a model's layers: each layer's
/// `act_top` table (any shape) to its soft scales, same shapes. `neutral`
/// floors a layer's base at the model's typical scale.
#[pyfunction]
fn unit_reading_scales<'py>(
    py: Python<'py>,
    tables: Vec<PyReadonlyArrayDyn<'py, f32>>,
    neutral: bool,
) -> PyResult<Vec<Bound<'py, PyArrayDyn<f32>>>> {
    let values: Vec<Vec<f32>> = tables
        .iter()
        .map(|t| t.as_array().iter().copied().collect())
        .collect();
    let refs: Vec<&[f32]> = values.iter().map(Vec::as_slice).collect();
    let soft = scales::reading_scales(&refs, neutral);
    tables
        .iter()
        .zip(soft)
        .map(|(table, out)| PyArray1::from_vec(py, out).reshape(table.shape().to_vec()))
        .collect()
}

/// A table's typical scale: the median of its positive entries (0 if none).
#[pyfunction]
fn typical_scale(table: PyReadonlyArrayDyn<'_, f32>) -> f32 {
    let values: Vec<f32> = table.as_array().iter().copied().collect();
    scales::typical_scale(&values)
}

/// `sqrt(s² + (0.25·base)²)` per entry, same shape.
#[pyfunction]
fn soft_scale<'py>(
    py: Python<'py>,
    table: PyReadonlyArrayDyn<'py, f32>,
    base: f32,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let values: Vec<f32> = table.as_array().iter().copied().collect();
    PyArray1::from_vec(py, scales::soft_scale(&values, base)).reshape(table.shape().to_vec())
}

// ------------------------------------------------------------- unit gates ---

type AnyArray<'py> = PyArrayLikeDyn<'py, f64, AllowTypeChange>;

fn flat(array: &AnyArray<'_>) -> Vec<f64> {
    array.as_array().iter().copied().collect()
}

/// How a unit tap's last-row readback becomes its gate value, as drowse's
/// torch tap reads it (drowse-core's `reads::unit_gate`).
#[pyclass(frozen, name = "UnitGate", module = "drowse._core")]
pub struct PyUnitGate {
    inner: UnitGate,
}

#[pymethods]
impl PyUnitGate {
    /// `kind` a unit namespace; `scale` `(plus, minus)` for a neuron or an
    /// attention neuron, `(scale,)` for an expert or a head; a head's
    /// `gram` (`[head_dim, head_dim]`) and its normed mixer output's
    /// `(dim, eps)`.
    #[new]
    #[pyo3(signature = (kind, scale, gram=None, norm=None))]
    fn new(
        py: Python<'_>,
        kind: &str,
        scale: Vec<f64>,
        gram: Option<Mat<'_>>,
        norm: Option<(f64, f64)>,
    ) -> PyResult<Self> {
        let unit = UnitKind::from_namespace(kind).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("no gate reading for a {kind} unit"))
        })?;
        let gram = gram.map(|g| mat(&g)).map(|m| {
            if m.rows == m.cols {
                Ok(m.data)
            } else {
                Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "a head gate's gram must be square, got {} x {}",
                    m.rows, m.cols
                )))
            }
        });
        let inner = core(
            py,
            UnitGate::new(
                unit,
                &scale,
                gram.transpose()?,
                norm.map(|(dim, eps)| MixerNorm { dim, eps }),
            ),
        )?;
        Ok(Self { inner })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        self.inner.kind().namespace()
    }

    #[getter]
    fn scale<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.scale())
    }

    /// A head's `[head_dim, head_dim]` write gram, else `None`.
    #[getter]
    fn gram<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match &self.inner {
            UnitGate::Head { head_dim, gram, .. } => Ok(Some(
                PyArray1::from_slice(py, gram).reshape([*head_dim, *head_dim])?,
            )),
            _ => Ok(None),
        }
    }

    /// `(dim, eps)` of a head's normed mixer output, else `None`.
    #[getter]
    fn norm(&self) -> Option<(f64, f64)> {
        match &self.inner {
            UnitGate::Head {
                norm: Some(norm), ..
            } => Some((norm.dim, norm.eps)),
            _ => None,
        }
    }

    /// The gate value of the unit's readback `act` (any shape, flattened);
    /// `proj` is the last row of `attn.proj` for a head behind a normed
    /// mixer output.
    #[pyo3(signature = (act, proj=None))]
    fn value(
        &self,
        py: Python<'_>,
        act: AnyArray<'_>,
        proj: Option<AnyArray<'_>>,
    ) -> PyResult<f64> {
        let proj = proj.as_ref().map(flat);
        core(py, self.inner.score(&flat(&act), proj.as_deref()))
    }

    fn __repr__(&self) -> String {
        format!(
            "UnitGate(kind={:?}, scale={:?})",
            self.inner.kind().namespace(),
            self.inner.scale()
        )
    }
}

// ------------------------------------------------------------------- lens ---

/// Check an S→R crossover band (`ValueError` unless `0 ≤ lo ≤ hi ≤ 1`).
#[pyfunction]
fn lens_band(py: Python<'_>, lo: f64, hi: f64) -> PyResult<()> {
    core(py, lens::LensBand::new(lo, hi).map(|_| ()))
}

/// `(w_S, w_R)` for every layer of an `n_layers` model under the band.
#[pyfunction]
fn lens_kind_weights(
    py: Python<'_>,
    n_layers: usize,
    lo: f64,
    hi: f64,
) -> PyResult<Vec<(f64, f64)>> {
    let band = core(py, lens::LensBand::new(lo, hi))?;
    core(py, lens::kind_weights(n_layers, band))
}

/// `w_S` at each of `layers`, normalized over them (all zeros when none
/// has S weight).
#[pyfunction]
fn lens_s_weights(
    py: Python<'_>,
    layers: Vec<usize>,
    n_layers: usize,
    lo: f64,
    hi: f64,
) -> PyResult<Vec<f64>> {
    let band = core(py, lens::LensBand::new(lo, hi))?;
    core(py, lens::s_weights(&layers, n_layers, band))
}

/// `layer / (n_layers − 1)`, 0 for a one-layer model.
#[pyfunction]
fn layer_depth(layer: usize, n_layers: usize) -> f64 {
    lens::layer_depth(layer, n_layers)
}

/// A lens atom's read covectors `{layer: (D,)}` raised to its steering
/// profile `{layer: Σu}` (f64); `WhitenerError` unless `whitener` covers
/// every layer.
#[pyfunction]
fn raise_reads<'py>(
    py: Python<'py>,
    name: &str,
    whitener: Option<PyRef<'py, PyWhitener>>,
    reads: BTreeMap<usize, Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let reads = vec_map(&reads)?;
    let raised = core(
        py,
        lens::raise(name, whitener.as_ref().map(|w| w.inner.as_ref()), &reads),
    )?;
    let out = PyDict::new(py);
    for (layer, vector) in raised {
        out.set_item(layer, PyArray1::from_vec(py, vector))?;
    }
    Ok(out)
}

// ----------------------------------------------------------------- module ---

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "DEFAULT_NEAREST_TOP_N",
        core_geometry::DEFAULT_NEAREST_TOP_N,
    )?;
    m.add("NEUTRAL_LABEL", core_geometry::NEUTRAL_LABEL)?;
    m.add("SCALE_FLOOR_SHARE", scales::SCALE_FLOOR_SHARE)?;
    m.add("DEFAULT_BAND_LO", lens::DEFAULT_BAND_LO)?;
    m.add("DEFAULT_BAND_HI", lens::DEFAULT_BAND_HI)?;
    m.add("UNIT_SCALE_FLOOR", drowse_core::reads::UNIT_SCALE_FLOOR)?;
    m.add_class::<PyGeometryProbe>()?;
    m.add_class::<PyUnitGate>()?;
    m.add_function(wrap_pyfunction!(parse_gate_ref, m)?)?;
    m.add_function(wrap_pyfunction!(validate_gate_channel, m)?)?;
    m.add_function(wrap_pyfunction!(rank_nearest, m)?)?;
    m.add_function(wrap_pyfunction!(rank_assignment, m)?)?;
    m.add_function(wrap_pyfunction!(depth_stats, m)?)?;
    m.add_function(wrap_pyfunction!(unit_reading_scales, m)?)?;
    m.add_function(wrap_pyfunction!(typical_scale, m)?)?;
    m.add_function(wrap_pyfunction!(soft_scale, m)?)?;
    m.add_function(wrap_pyfunction!(lens_band, m)?)?;
    m.add_function(wrap_pyfunction!(lens_kind_weights, m)?)?;
    m.add_function(wrap_pyfunction!(lens_s_weights, m)?)?;
    m.add_function(wrap_pyfunction!(layer_depth, m)?)?;
    m.add_function(wrap_pyfunction!(raise_reads, m)?)?;
    Ok(())
}
