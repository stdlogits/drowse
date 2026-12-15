//! The fit and metric math for Python: whitener, frames, RBF plans,
//! topology, σ-field, inversion, fold, alignment, transfer and the
//! pipeline's geometry stage.
//!
//! Arrays cross as numpy: inputs are any float array (coerced to `f64`;
//! the whitener's rows and the row stream stay `f32`), outputs are `f64`
//! and Python casts them to its storage dtype. A subspace crosses as a dict
//! of its `LayerSubspace` fields; a manifold is the [`PyManifold`] pyclass,
//! which owns the canonical CPU arrays the Python dataclass is built from.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use drowse_core::fit::dls::compute_dls_axes as core_dls;
use drowse_core::fit::domain::{Domain, SpecValue, normalize_domain_spec, validate_domain_spec};
use drowse_core::fit::fold as core_fold;
use drowse_core::fit::invert::{self as core_invert, InvertOptions, SurfaceView};
use drowse_core::fit::kernel::{TopologyCandidate, TopologyDiagnostics};
use drowse_core::fit::manifold::Manifold;
use drowse_core::fit::pipeline::{self, FitMode, FitRequest, SigmaRows};
use drowse_core::fit::procrustes::{self, LayerAlignment};
use drowse_core::fit::subspace::{
    self as core_subspace, CurvedSurface, FrameRequest, LayerFit, Matrix, Metric, RbfPlan,
    Smoothing, Subspace, Whitened,
};
use drowse_core::fit::topology::{self as core_topology, DiscoverMethod, TopologyRequest};
use drowse_core::fit::transfer as core_transfer;
use drowse_core::fit::tube::{self as core_tube, RowSource};
use drowse_core::fit::whitener::{Projection, Whitener};
use drowse_core::{CoreError, ErrorKind};
use numpy::{
    AllowTypeChange, PyArray1, PyArray2, PyArray3, PyArrayLike1, PyArrayLike2, PyArrayMethods,
    PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

use super::core;

pub(crate) type Mat<'py> = PyArrayLike2<'py, f64, AllowTypeChange>;
pub(crate) type Vect<'py> = PyArrayLike1<'py, f64, AllowTypeChange>;
/// `(left, right, offset)` as Python hands an alignment over.
type AlignmentIn<'py> = BTreeMap<usize, (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)>;
/// `(coords, residuals)`.
type InvertOut<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>);

// ----------------------------------------------------------- conversions ---

pub(crate) fn mat(array: &Mat<'_>) -> Matrix {
    let view = array.as_array();
    Matrix {
        rows: view.nrows(),
        cols: view.ncols(),
        data: view.iter().copied().collect(),
    }
}

pub(crate) fn vect(array: &Vect<'_>) -> Vec<f64> {
    array.as_array().iter().copied().collect()
}

pub(crate) fn mat_of(obj: &Bound<'_, PyAny>) -> PyResult<Matrix> {
    let array: Mat<'_> = obj.extract()?;
    Ok(mat(&array))
}

pub(crate) fn vec_of(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let array: Vect<'_> = obj.extract()?;
    Ok(vect(&array))
}

fn opt_mat(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Matrix>> {
    match obj {
        Some(value) if !value.is_none() => Ok(Some(mat_of(value)?)),
        _ => Ok(None),
    }
}

pub(crate) fn out_mat<'py>(py: Python<'py>, m: &Matrix) -> PyResult<Bound<'py, PyArray2<f64>>> {
    PyArray1::from_slice(py, &m.data).reshape([m.rows, m.cols])
}

pub(crate) fn out_vec<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_slice(py, v)
}

pub(crate) fn mat_map(
    map: &BTreeMap<usize, Bound<'_, PyAny>>,
) -> PyResult<BTreeMap<usize, Matrix>> {
    map.iter().map(|(k, v)| Ok((*k, mat_of(v)?))).collect()
}

pub(crate) fn vec_map(
    map: &BTreeMap<usize, Bound<'_, PyAny>>,
) -> PyResult<BTreeMap<usize, Vec<f64>>> {
    map.iter().map(|(k, v)| Ok((*k, vec_of(v)?))).collect()
}

/// `None` (exact, unrecorded), `"auto"`, or a number (not a bool).
fn smoothing_of(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Smoothing>> {
    let Some(obj) = obj else { return Ok(None) };
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(text) = obj.cast::<PyString>()
        && text.to_str()? == "auto"
    {
        return Ok(Some(Smoothing::Auto));
    }
    if !obj.is_instance_of::<PyBool>()
        && (obj.is_instance_of::<PyInt>() || obj.is_instance_of::<PyFloat>())
    {
        return Ok(Some(Smoothing::Fixed(obj.extract::<f64>()?)));
    }
    let repr = obj.repr()?.to_string();
    Err(core(
        obj.py(),
        Err::<(), _>(CoreError::new(
            ErrorKind::ManifoldSpec,
            format!("smoothing must be 'auto', a float, or 0/None; got {repr}"),
        )),
    )
    .unwrap_err())
}

fn spec_of(obj: &Bound<'_, PyAny>) -> PyResult<SpecValue> {
    if obj.is_none() {
        return Ok(SpecValue::Null);
    }
    if let Ok(value) = obj.cast::<PyBool>() {
        return Ok(SpecValue::Bool(value.is_true()));
    }
    if obj.is_instance_of::<PyInt>() {
        return Ok(SpecValue::Int(obj.extract()?));
    }
    if obj.is_instance_of::<PyFloat>() {
        return Ok(SpecValue::Float(obj.extract()?));
    }
    if let Ok(text) = obj.cast::<PyString>() {
        return Ok(SpecValue::Str(text.to_str()?.to_string()));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut items = Vec::with_capacity(dict.len());
        for (key, value) in dict.iter() {
            let key = match key.cast::<PyString>() {
                Ok(text) => text.to_str()?.to_string(),
                Err(_) => key.repr()?.to_string(),
            };
            items.push((key, spec_of(&value)?));
        }
        return Ok(SpecValue::Dict(items));
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        let items: PyResult<Vec<SpecValue>> = obj.try_iter()?.map(|item| spec_of(&item?)).collect();
        return Ok(SpecValue::List(items?));
    }
    // Mappings that are not dicts (a frozen view): read them as dicts.
    if obj.hasattr("items")? {
        let dict = PyDict::new(obj.py());
        for item in obj.call_method0("items")?.try_iter()? {
            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item?.extract()?;
            dict.set_item(k, v)?;
        }
        return spec_of(dict.as_any());
    }
    Err(PyTypeError::new_err(format!(
        "unsupported domain spec value {}",
        obj.repr()?
    )))
}

pub(crate) fn spec_out<'py>(py: Python<'py>, spec: &SpecValue) -> PyResult<Bound<'py, PyAny>> {
    Ok(match spec {
        SpecValue::Null => py.None().into_bound(py),
        SpecValue::Bool(v) => v.into_bound_py_any(py)?,
        SpecValue::Int(v) => v.into_bound_py_any(py)?,
        SpecValue::Float(v) => v.into_bound_py_any(py)?,
        SpecValue::Str(v) => v.into_bound_py_any(py)?,
        SpecValue::List(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(spec_out(py, item)?)?;
            }
            list.into_any()
        }
        SpecValue::Dict(items) => {
            let dict = PyDict::new(py);
            for (key, value) in items {
                dict.set_item(key, spec_out(py, value)?)?;
            }
            dict.into_any()
        }
    })
}

pub(crate) fn domain_of(obj: &Bound<'_, PyAny>) -> PyResult<Domain> {
    core(obj.py(), validate_domain_spec(&spec_of(obj)?))
}

const SUBSPACE_FIELDS: [&str; 12] = [
    "mean",
    "basis",
    "read",
    "node_params",
    "rbf_weights",
    "poly_coeffs",
    "coord_offset",
    "coord_scale",
    "node_coords",
    "affine_map",
    "sigma_rbf_weights",
    "sigma_poly_coeffs",
];

fn subspace_of(obj: &Bound<'_, PyAny>) -> PyResult<Subspace> {
    let get = |key: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
        let value = obj.get_item(key)?;
        Ok((!value.is_none()).then_some(value))
    };
    let required = |key: &str| -> PyResult<Bound<'_, PyAny>> {
        get(key)?.ok_or_else(|| PyTypeError::new_err(format!("subspace field {key:?} is required")))
    };
    let surface = match (
        get("node_params")?,
        get("rbf_weights")?,
        get("poly_coeffs")?,
    ) {
        (Some(params), Some(weights), Some(poly)) => Some(CurvedSurface {
            node_params: mat_of(&params)?,
            rbf_weights: mat_of(&weights)?,
            poly_coeffs: mat_of(&poly)?,
            sigma_rbf_weights: opt_mat(get("sigma_rbf_weights")?.as_ref())?,
            sigma_poly_coeffs: opt_mat(get("sigma_poly_coeffs")?.as_ref())?,
        }),
        (None, None, None) => None,
        _ => {
            return Err(PyTypeError::new_err(
                "node_params, rbf_weights and poly_coeffs must be all set or all None",
            ));
        }
    };
    Ok(Subspace {
        mean: vec_of(&required("mean")?)?,
        basis: mat_of(&required("basis")?)?,
        read: mat_of(&required("read")?)?,
        surface,
        coord_offset: vec_of(&required("coord_offset")?)?,
        coord_scale: vec_of(&required("coord_scale")?)?,
        node_coords: opt_mat(get("node_coords")?.as_ref())?,
        affine_map: opt_mat(get("affine_map")?.as_ref())?,
    })
}

fn subspace_out<'py>(py: Python<'py>, s: &Subspace) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let opt = |m: Option<&Matrix>| -> PyResult<Bound<'py, PyAny>> {
        match m {
            Some(m) => Ok(out_mat(py, m)?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    };
    let surface = s.surface.as_ref();
    dict.set_item("mean", out_vec(py, &s.mean))?;
    dict.set_item("basis", out_mat(py, &s.basis)?)?;
    dict.set_item("read", out_mat(py, &s.read)?)?;
    dict.set_item("node_params", opt(surface.map(|c| &c.node_params))?)?;
    dict.set_item("rbf_weights", opt(surface.map(|c| &c.rbf_weights))?)?;
    dict.set_item("poly_coeffs", opt(surface.map(|c| &c.poly_coeffs))?)?;
    dict.set_item("coord_offset", out_vec(py, &s.coord_offset))?;
    dict.set_item("coord_scale", out_vec(py, &s.coord_scale))?;
    dict.set_item("node_coords", opt(s.node_coords.as_ref())?)?;
    dict.set_item("affine_map", opt(s.affine_map.as_ref())?)?;
    dict.set_item(
        "sigma_rbf_weights",
        opt(surface.and_then(|c| c.sigma_rbf_weights.as_ref()))?,
    )?;
    dict.set_item(
        "sigma_poly_coeffs",
        opt(surface.and_then(|c| c.sigma_poly_coeffs.as_ref()))?,
    )?;
    debug_assert_eq!(dict.len(), SUBSPACE_FIELDS.len());
    Ok(dict)
}

fn subspaces_of(map: &BTreeMap<usize, Bound<'_, PyAny>>) -> PyResult<BTreeMap<usize, Subspace>> {
    map.iter().map(|(k, v)| Ok((*k, subspace_of(v)?))).collect()
}

fn subspaces_out<'py>(
    py: Python<'py>,
    layers: &BTreeMap<usize, Subspace>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (layer, sub) in layers {
        dict.set_item(layer, subspace_out(py, sub)?)?;
    }
    Ok(dict)
}

// --------------------------------------------------------------- whitener ---

/// The neutral-activation Mahalanobis metric, per layer.
#[pyclass(frozen, name = "Whitener", module = "drowse._core")]
pub struct PyWhitener {
    pub inner: Arc<Whitener>,
}

fn rows_f32<'a>(
    arrays: &'a BTreeMap<usize, PyReadonlyArray2<'_, f32>>,
) -> PyResult<BTreeMap<usize, (&'a [f32], usize)>> {
    arrays
        .iter()
        .map(|(layer, array)| {
            let rows = array.shape()[0];
            Ok((*layer, (array.as_slice()?, rows)))
        })
        .collect()
}

fn means_f32<'a>(
    arrays: &'a BTreeMap<usize, PyReadonlyArray1<'_, f32>>,
) -> PyResult<BTreeMap<usize, &'a [f32]>> {
    arrays
        .iter()
        .map(|(layer, array)| Ok((*layer, array.as_slice()?)))
        .collect()
}

impl PyWhitener {
    fn rowwise<'py>(
        &self,
        py: Python<'py>,
        rows: Mat<'py>,
        op: impl Fn(&Whitener, &[f64], usize) -> drowse_core::Result<Vec<f64>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = mat(&rows);
        let out = core(py, op(&self.inner, &m.data, m.cols))?;
        out_mat(
            py,
            &Matrix::new(m.rows, m.cols, out).map_err(|e| to_err(py, e))?,
        )
    }
}

fn to_err(py: Python<'_>, error: CoreError) -> PyErr {
    core::<()>(py, Err(error)).unwrap_err()
}

#[pymethods]
impl PyWhitener {
    /// Fit from contiguous fp32 neutral rows `{layer: (N, D)}` and means.
    #[staticmethod]
    #[pyo3(signature = (activations, means, ridge_scale=1.0))]
    fn fit(
        py: Python<'_>,
        activations: BTreeMap<usize, PyReadonlyArray2<'_, f32>>,
        means: BTreeMap<usize, PyReadonlyArray1<'_, f32>>,
        ridge_scale: f64,
    ) -> PyResult<Self> {
        let rows = rows_f32(&activations)?;
        let means = means_f32(&means)?;
        let inner = core(py, Whitener::fit(&rows, &means, ridge_scale))?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// From already-centered fp32 rows and ridges (`K` is recomputed).
    #[staticmethod]
    fn from_factors(
        py: Python<'_>,
        centered: BTreeMap<usize, PyReadonlyArray2<'_, f32>>,
        ridge: BTreeMap<usize, f64>,
        means: BTreeMap<usize, PyReadonlyArray1<'_, f32>>,
    ) -> PyResult<Self> {
        let rows = rows_f32(&centered)?;
        let means = means_f32(&means)?;
        let inner = core(py, Whitener::from_factors(&rows, &ridge, &means))?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    fn layers(&self) -> Vec<usize> {
        self.inner.layers().collect()
    }

    fn dim(&self, py: Python<'_>, layer: usize) -> PyResult<usize> {
        Ok(core(py, self.inner.layer(layer))?.dim())
    }

    fn ridge(&self, py: Python<'_>, layer: usize) -> PyResult<f64> {
        Ok(core(py, self.inner.layer(layer))?.ridge())
    }

    fn mean<'py>(&self, py: Python<'py>, layer: usize) -> PyResult<Bound<'py, PyArray1<f32>>> {
        Ok(PyArray1::from_slice(
            py,
            core(py, self.inner.layer(layer))?.mean(),
        ))
    }

    fn centered<'py>(&self, py: Python<'py>, layer: usize) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let metric = core(py, self.inner.layer(layer))?;
        PyArray1::from_slice(py, metric.centered()).reshape([metric.rows(), metric.dim()])
    }

    fn small_inv<'py>(&self, py: Python<'py>, layer: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let metric = core(py, self.inner.layer(layer))?;
        PyArray1::from_slice(py, metric.small_inv()).reshape([metric.rows(), metric.rows()])
    }

    fn apply_inv<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        rows: Mat<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.rowwise(py, rows, |w, data, width| w.apply_inv(layer, data, width))
    }

    fn apply<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        rows: Mat<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.rowwise(py, rows, |w, data, width| w.apply(layer, data, width))
    }

    fn whiten<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        rows: Mat<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.rowwise(py, rows, |w, data, width| w.whiten(layer, data, width))
    }

    fn whiten_dual<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        rows: Mat<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.rowwise(py, rows, |w, data, width| w.whiten_dual(layer, data, width))
    }

    fn subspace_gram<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        basis: Mat<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let b = mat(&basis);
        let gram = core(py, self.inner.subspace_gram(layer, &b.data, b.rows))?;
        PyArray1::from_vec(py, gram).reshape([b.rows, b.rows])
    }

    fn mahalanobis_norms<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        rows: Mat<'py>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let m = mat(&rows);
        Ok(PyArray1::from_vec(
            py,
            core(py, self.inner.mahalanobis_norms(layer, &m.data, m.cols))?,
        ))
    }

    fn mahalanobis_cosine(
        &self,
        py: Python<'_>,
        layer: usize,
        u: Vect<'_>,
        v: Vect<'_>,
    ) -> PyResult<f64> {
        core(
            py,
            self.inner.mahalanobis_cosine(layer, &vect(&u), &vect(&v)),
        )
    }

    fn leace_project<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        base: Vect<'py>,
        onto: Vect<'py>,
        operator: &str,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let projection = core(py, Projection::parse(operator))?;
        let out = core(
            py,
            self.inner
                .leace_project(layer, &vect(&base), &vect(&onto), projection),
        )?;
        Ok(PyArray1::from_vec(py, out))
    }
}

/// The whitened branch whenever a whitener and layer are given (an
/// uncovered layer raises from the core, as Python's whitener did).
fn metric<'a>(whitener: Option<&'a PyWhitener>, layer: Option<usize>) -> Option<Metric<'a>> {
    match (whitener, layer) {
        (Some(w), Some(layer)) => Some(Metric {
            whitener: &w.inner,
            layer,
        }),
        _ => None,
    }
}

// ----------------------------------------------------------------- frames ---

/// `(basis, read, explained_variance)` of `x` (`K × D`, μ-centered).
#[pyfunction]
#[pyo3(signature = (x, n_components, whitener=None, layer=None, whitened_gram=None, whitened_rows=None))]
fn pca_basis<'py>(
    py: Python<'py>,
    x: Mat<'py>,
    n_components: usize,
    whitener: Option<PyRef<'py, PyWhitener>>,
    layer: Option<usize>,
    whitened_gram: Option<Mat<'py>>,
    whitened_rows: Option<Mat<'py>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let gram = whitened_gram.as_ref().map(mat);
    let rows = whitened_rows.as_ref().map(mat);
    let frame = core(
        py,
        core_subspace::pca_basis(
            &mat(&x),
            n_components,
            metric(whitener.as_deref(), layer),
            Whitened {
                gram: gram.as_ref(),
                rows: rows.as_ref(),
            },
        ),
    )?;
    PyTuple::new(
        py,
        [
            out_mat(py, &frame.basis)?.into_any(),
            out_mat(py, &frame.read)?.into_any(),
            frame.explained_variance.into_bound_py_any(py)?,
        ],
    )
}

fn layer_fit_out<'py>(py: Python<'py>, fit: &LayerFit) -> PyResult<Bound<'py, PyTuple>> {
    let rbf = match fit.rbf {
        Some(info) => (info.lambda, info.edf, info.gcv).into_bound_py_any(py)?,
        None => py.None().into_bound(py),
    };
    PyTuple::new(
        py,
        [
            subspace_out(py, &fit.subspace)?.into_any(),
            out_mat(py, &fit.mu_coords)?.into_any(),
            fit.explained_variance.into_bound_py_any(py)?,
            rbf,
        ],
    )
}

struct FrameArgs {
    gram: Option<Matrix>,
    rows: Option<Matrix>,
    mean: Option<Vec<f64>>,
    override_: Option<(Matrix, Matrix)>,
}

impl FrameArgs {
    fn new(
        whitened_gram: Option<&Mat<'_>>,
        whitened_rows: Option<&Mat<'_>>,
        neutral_mean: Option<&Vect<'_>>,
        basis_override: Option<(Mat<'_>, Mat<'_>)>,
    ) -> Self {
        Self {
            gram: whitened_gram.map(mat),
            rows: whitened_rows.map(mat),
            mean: neutral_mean.map(vect),
            override_: basis_override.map(|(b, r)| (mat(&b), mat(&r))),
        }
    }

    fn request<'a>(&'a self, n_components: usize, metric: Option<Metric<'a>>) -> FrameRequest<'a> {
        FrameRequest {
            n_components,
            metric,
            whitened: Whitened {
                gram: self.gram.as_ref(),
                rows: self.rows.as_ref(),
            },
            neutral_mean: self.mean.as_deref(),
            basis_override: self.override_.as_ref().map(|(b, r)| (b, r)),
        }
    }
}

/// `(subspace, mu_coords, explained_variance, None)`.
#[pyfunction]
#[pyo3(signature = (
    centroids, neutral_mean=None, n_components=64, whitener=None, layer=None,
    whitened_gram=None, whitened_rows=None, orient_to=Some(0), basis_override=None,
))]
#[allow(clippy::too_many_arguments)]
fn fit_affine_subspace<'py>(
    py: Python<'py>,
    centroids: Mat<'py>,
    neutral_mean: Option<Vect<'py>>,
    n_components: usize,
    whitener: Option<PyRef<'py, PyWhitener>>,
    layer: Option<usize>,
    whitened_gram: Option<Mat<'py>>,
    whitened_rows: Option<Mat<'py>>,
    orient_to: Option<usize>,
    basis_override: Option<(Mat<'py>, Mat<'py>)>,
) -> PyResult<Bound<'py, PyTuple>> {
    let args = FrameArgs::new(
        whitened_gram.as_ref(),
        whitened_rows.as_ref(),
        neutral_mean.as_ref(),
        basis_override,
    );
    let request = args.request(n_components, metric(whitener.as_deref(), layer));
    let fit = core(
        py,
        core_subspace::fit_affine_subspace(&mat(&centroids), &request, orient_to),
    )?;
    layer_fit_out(py, &fit)
}

/// `(subspace, mu_coords, explained_variance, (λ, edf, gcv) | None)`.
#[pyfunction]
#[pyo3(signature = (
    centroids, plan, smoothing=None, n_components=64, whitener=None, layer=None,
    neutral_mean=None, whitened_gram=None, whitened_rows=None, basis_override=None,
))]
#[allow(clippy::too_many_arguments)]
fn fit_curved_subspace<'py>(
    py: Python<'py>,
    centroids: Mat<'py>,
    plan: PyRef<'py, PyRbfPlan>,
    smoothing: Option<Bound<'py, PyAny>>,
    n_components: usize,
    whitener: Option<PyRef<'py, PyWhitener>>,
    layer: Option<usize>,
    neutral_mean: Option<Vect<'py>>,
    whitened_gram: Option<Mat<'py>>,
    whitened_rows: Option<Mat<'py>>,
    basis_override: Option<(Mat<'py>, Mat<'py>)>,
) -> PyResult<Bound<'py, PyTuple>> {
    let smoothing = smoothing_of(smoothing.as_ref())?;
    let args = FrameArgs::new(
        whitened_gram.as_ref(),
        whitened_rows.as_ref(),
        neutral_mean.as_ref(),
        basis_override,
    );
    let request = args.request(n_components, metric(whitener.as_deref(), layer));
    let fit = core(
        py,
        core_subspace::fit_curved_subspace(&mat(&centroids), &plan.inner, smoothing, &request),
    )?;
    layer_fit_out(py, &fit)
}

#[pyfunction]
fn subspace_share(
    py: Python<'_>,
    mu_coords: Mat<'_>,
    basis: Mat<'_>,
    whitener: PyRef<'_, PyWhitener>,
    layer: usize,
) -> PyResult<f64> {
    core(
        py,
        core_subspace::subspace_share(&mat(&mu_coords), &mat(&basis), &whitener.inner, layer),
    )
}

#[pyfunction]
fn select_axes<'py>(
    py: Python<'py>,
    subspace: Bound<'py, PyAny>,
    kept: Vec<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let sub = subspace_of(&subspace)?;
    subspace_out(py, &core(py, sub.select_axes(&kept))?)
}

#[pyfunction]
fn dual_read<'py>(
    py: Python<'py>,
    basis: Mat<'py>,
    read: Mat<'py>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let out = core(py, core_subspace::dual_read(&mat(&basis), &mat(&read)))?;
    out_mat(py, &out)
}

// -------------------------------------------------------------------- rbf ---

/// The layout-only RBF factorization a curved fit's layers share.
#[pyclass(frozen, name = "RbfPlan", module = "drowse._core")]
pub struct PyRbfPlan {
    pub inner: RbfPlan,
}

#[pymethods]
impl PyRbfPlan {
    #[new]
    fn new(py: Python<'_>, node_params: Mat<'_>) -> PyResult<Self> {
        Ok(Self {
            inner: core(py, RbfPlan::build(&mat(&node_params)))?,
        })
    }

    #[getter]
    fn node_count(&self) -> usize {
        self.inner.node_count()
    }

    #[getter]
    fn node_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        out_mat(py, &self.inner.node_params)
    }

    #[getter]
    fn coord_offset<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        out_vec(py, &self.inner.coord_offset)
    }

    #[getter]
    fn coord_scale<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        out_vec(py, &self.inner.coord_scale)
    }

    /// The mean off-diagonal kernel magnitude a fixed `λ` is scaled by.
    #[getter]
    fn e_scale(&self) -> f64 {
        self.inner.inner.kernel_scale()
    }

    /// The penalized eigenvalues `γ` of the kernel on the null space.
    #[getter]
    fn gamma<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        out_vec(py, self.inner.inner.gamma())
    }

    /// The 40-point `λ` grid GCV searches.
    #[getter]
    fn grid<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        out_vec(py, self.inner.inner.lambda_grid())
    }

    fn normalize<'py>(
        &self,
        py: Python<'py>,
        raw: Mat<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = mat(&raw);
        let out = Matrix::new(m.rows, m.cols, self.inner.normalize(&m.data))
            .map_err(|e| to_err(py, e))?;
        out_mat(py, &out)
    }

    fn edf(&self, lam: f64) -> f64 {
        self.inner.inner.edf_at(lam)
    }

    fn gcv(&self, py: Python<'_>, values: Mat<'_>, lam: f64) -> PyResult<f64> {
        let m = mat(&values);
        core(py, self.inner.inner.gcv_at(&m.data, m.cols, lam))
    }

    /// `(λ*, edf, gcv)` by GCV over the grid.
    fn select_lambda(&self, py: Python<'_>, values: Mat<'_>) -> PyResult<(f64, f64, f64)> {
        let fit = core(py, self.inner.fit(&mat(&values), Smoothing::Auto))?;
        Ok((fit.info.lambda, fit.info.edf, fit.info.gcv))
    }

    /// `(weights, poly, λ, edf, gcv)`.
    #[pyo3(signature = (values, smoothing=None))]
    fn fit<'py>(
        &self,
        py: Python<'py>,
        values: Mat<'py>,
        smoothing: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let smoothing = smoothing_of(smoothing.as_ref())?.unwrap_or(Smoothing::Exact);
        let fit = core(py, self.inner.fit(&mat(&values), smoothing))?;
        PyTuple::new(
            py,
            [
                out_mat(py, &fit.weights)?.into_any(),
                out_mat(py, &fit.poly)?.into_any(),
                fit.info.lambda.into_bound_py_any(py)?,
                fit.info.edf.into_bound_py_any(py)?,
                fit.info.gcv.into_bound_py_any(py)?,
            ],
        )
    }
}

#[pyfunction]
fn rbf_cardinal_weights<'py>(
    py: Python<'py>,
    node_coords: Mat<'py>,
    query: Vect<'py>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = core(
        py,
        core_subspace::rbf_cardinal_weights(&mat(&node_coords), &vect(&query)),
    )?;
    Ok(PyArray1::from_vec(py, out))
}

// --------------------------------------------------------------- topology ---

fn diagnostics_out<'py>(py: Python<'py>, d: &TopologyDiagnostics) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    match d {
        TopologyDiagnostics::Pca {
            per_component_variance,
            cumulative_variance,
            picked_dimensions,
            threshold,
        } => {
            dict.set_item("kind", "pca")?;
            dict.set_item("per_component_variance", per_component_variance.clone())?;
            dict.set_item("cumulative_variance", cumulative_variance.clone())?;
            dict.set_item("picked_k", picked_dimensions)?;
            dict.set_item("threshold", threshold)?;
        }
        TopologyDiagnostics::Spectral {
            eigenvalues,
            picked_dimensions,
            gap_magnitude,
            bandwidth,
            k_nn,
            heuristic_dimensions,
            min_dimensions,
            pinned,
        } => {
            dict.set_item("kind", "spectral")?;
            dict.set_item("eigenvalues", eigenvalues.clone())?;
            dict.set_item("picked_k", picked_dimensions)?;
            dict.set_item("gap_magnitude", gap_magnitude)?;
            dict.set_item("bandwidth", bandwidth)?;
            dict.set_item("k_nn", k_nn)?;
            dict.set_item("heuristic_k", heuristic_dimensions)?;
            dict.set_item("min_dim", *min_dimensions)?;
            dict.set_item("pinned", pinned)?;
        }
    }
    Ok(dict)
}

fn candidates_out<'py>(
    py: Python<'py>,
    candidates: &[TopologyCandidate],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for c in candidates {
        list.append((
            c.name.as_str(),
            c.fit_mode.as_str(),
            c.intrinsic_dimensions,
            c.score,
            c.viable,
            c.reason.as_str(),
        ))?;
    }
    Ok(list)
}

/// `(coords, diagnostics)` for `method` `"pca"` or `"spectral"`.
#[pyfunction]
#[pyo3(signature = (gram, method, max_dim=8, var_threshold=0.70, min_dim=None, k_nn=None, bandwidth=None))]
#[allow(clippy::too_many_arguments)]
fn discover_coords<'py>(
    py: Python<'py>,
    gram: Mat<'py>,
    method: &str,
    max_dim: usize,
    var_threshold: f64,
    min_dim: Option<usize>,
    k_nn: Option<usize>,
    bandwidth: Option<f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyDict>)> {
    let method = match method {
        "pca" => DiscoverMethod::Pca {
            max_dim,
            var_threshold,
        },
        "spectral" => DiscoverMethod::Spectral {
            max_dim,
            min_dim,
            k_nn,
            bandwidth,
        },
        other => {
            return Err(to_err(
                py,
                CoreError::new(
                    ErrorKind::Value,
                    format!(
                        "unknown discover method {} (expected 'pca' | 'spectral')",
                        drowse_core::pyfmt::str_repr(other)
                    ),
                ),
            ));
        }
    };
    let (coords, diagnostics) = core(py, core_topology::discover_coords(&mat(&gram), &method))?;
    Ok((out_mat(py, &coords)?, diagnostics_out(py, &diagnostics)?))
}

#[pyfunction]
fn neutral_layout_coord<'py>(
    py: Python<'py>,
    node_coords: Mat<'py>,
    cross_gram: Vect<'py>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = core(
        py,
        core_topology::neutral_layout_coord(&mat(&node_coords), &vect(&cross_gram)),
    )?;
    Ok(PyArray1::from_vec(py, out))
}

fn topology_request(
    max_dim: usize,
    smoothing: Option<&Bound<'_, PyAny>>,
    persistence_frac: f64,
    score_dim: Option<usize>,
    k_nn: Option<usize>,
    bandwidth: Option<f64>,
) -> PyResult<TopologyRequest> {
    Ok(TopologyRequest {
        max_dim,
        smoothing: smoothing_of(smoothing)?.unwrap_or(Smoothing::Auto),
        score_dim,
        k_nn,
        bandwidth,
        persistence_frac,
    })
}

/// The `auto` contest: a dict with `winner_name`, `fit_mode`, `coords`,
/// `domain` (spec), `candidates`, `diagnostics`, `rbf_plan`, `fisher_bases`.
#[pyfunction]
#[pyo3(signature = (
    stacks, layer_grams, consensus_gram, whitener, whitened_rows=None, max_dim=8,
    smoothing=None, persistence_frac=0.5, score_dim=None, k_nn=None, bandwidth=None,
))]
#[allow(clippy::too_many_arguments)]
fn select_topology<'py>(
    py: Python<'py>,
    stacks: BTreeMap<usize, Bound<'py, PyAny>>,
    layer_grams: BTreeMap<usize, Bound<'py, PyAny>>,
    consensus_gram: Mat<'py>,
    whitener: PyRef<'py, PyWhitener>,
    whitened_rows: Option<BTreeMap<usize, Bound<'py, PyAny>>>,
    max_dim: usize,
    smoothing: Option<Bound<'py, PyAny>>,
    persistence_frac: f64,
    score_dim: Option<usize>,
    k_nn: Option<usize>,
    bandwidth: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let request = topology_request(
        max_dim,
        smoothing.as_ref(),
        persistence_frac,
        score_dim,
        k_nn,
        bandwidth,
    )?;
    let rows = whitened_rows.as_ref().map(mat_map).transpose()?;
    let choice = core(
        py,
        core_topology::select_topology(
            &mat_map(&stacks)?,
            &mat_map(&layer_grams)?,
            &mat(&consensus_gram),
            &whitener.inner,
            rows.as_ref(),
            &request,
        ),
    )?;
    let out = PyDict::new(py);
    out.set_item("winner_name", &choice.winner_name)?;
    out.set_item("fit_mode", &choice.fit_mode)?;
    out.set_item("coords", out_mat(py, &choice.coords)?)?;
    out.set_item("domain", spec_out(py, &choice.domain.to_spec())?)?;
    out.set_item("candidates", candidates_out(py, &choice.candidates)?)?;
    out.set_item("diagnostics", diagnostics_out(py, &choice.diagnostics)?)?;
    match choice.rbf_plan {
        Some(plan) => out.set_item("rbf_plan", Py::new(py, PyRbfPlan { inner: plan })?)?,
        None => out.set_item("rbf_plan", py.None())?,
    }
    let bases = PyDict::new(py);
    for (layer, (basis, read)) in &choice.fisher_bases {
        bases.set_item(layer, (out_mat(py, basis)?, out_mat(py, read)?))?;
    }
    out.set_item("fisher_bases", bases)?;
    Ok(out)
}

/// The bounded Rips H1 bar count `select_topology`'s periodic stage reads
/// off a `(K, K)` distance matrix.
#[pyfunction]
#[pyo3(signature = (distances, persistence_frac=0.5, max_dim=8))]
fn count_persistent_loops(
    py: Python<'_>,
    distances: Mat<'_>,
    persistence_frac: f64,
    max_dim: usize,
) -> PyResult<usize> {
    let d = mat(&distances);
    core(
        py,
        drowse_core::fit::kernel::count_persistent_loops(
            &d.data,
            d.rows,
            persistence_frac,
            max_dim,
        ),
    )
}

/// The guarded faint single-cycle angles (`K`), or `None`.
#[pyfunction]
fn faint_cycle_coords<'py>(
    py: Python<'py>,
    distances: Mat<'py>,
) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
    let d = mat(&distances);
    let out = core(
        py,
        drowse_core::fit::kernel::detect_faint_cycle(&d.data, d.rows),
    )?;
    Ok(out.map(|angles| PyArray1::from_vec(py, angles)))
}

// ------------------------------------------------------------- σ and foot ---

/// Each node's off-surface variance from `(R, R)` covariances.
#[pyfunction]
fn off_surface_vars<'py>(
    py: Python<'py>,
    covs: Vec<Bound<'py, PyAny>>,
    tangents: Vec<Bound<'py, PyAny>>,
    r: usize,
    n: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let covs: PyResult<Vec<Matrix>> = covs.iter().map(mat_of).collect();
    let tangents: PyResult<Vec<Matrix>> = tangents.iter().map(mat_of).collect();
    let out = core(py, core_tube::off_surface_vars(&covs?, &tangents?, r, n))?;
    Ok(PyArray1::from_vec(py, out))
}

/// `(layers, info)`: the curved layers with their σ surface set, and per
/// layer `{sigma_mean, sigma_min, sigma_max, lambda}`. `smoothing` `None`
/// fits the `log σ` surface exactly.
#[pyfunction]
#[pyo3(signature = (layers, domain, node_coords, covs, plan, smoothing=None, floor_frac=1e-3))]
#[allow(clippy::too_many_arguments)]
fn fit_sigma_field<'py>(
    py: Python<'py>,
    layers: BTreeMap<usize, Bound<'py, PyAny>>,
    domain: Bound<'py, PyAny>,
    node_coords: Mat<'py>,
    covs: BTreeMap<usize, Vec<Bound<'py, PyAny>>>,
    plan: PyRef<'py, PyRbfPlan>,
    smoothing: Option<Bound<'py, PyAny>>,
    floor_frac: f64,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let mut subs = subspaces_of(&layers)?;
    let domain = domain_of(&domain)?;
    let covs: PyResult<BTreeMap<usize, Vec<Matrix>>> = covs
        .iter()
        .map(|(layer, list)| {
            Ok((
                *layer,
                list.iter().map(mat_of).collect::<PyResult<Vec<_>>>()?,
            ))
        })
        .collect();
    let smoothing = smoothing_of(smoothing.as_ref())?.unwrap_or(Smoothing::Exact);
    let info = core(
        py,
        core_tube::fit_sigma_field(
            &mut subs,
            &domain,
            &mat(&node_coords),
            &covs?,
            smoothing,
            floor_frac,
            &plan.inner,
        ),
    )?;
    let info_out = PyDict::new(py);
    for (layer, i) in &info {
        let d = PyDict::new(py);
        d.set_item("sigma_mean", i.sigma_mean)?;
        d.set_item("sigma_min", i.sigma_min)?;
        d.set_item("sigma_max", i.sigma_max)?;
        d.set_item("lambda", i.lambda)?;
        info_out.set_item(layer, d)?;
    }
    Ok((subspaces_out(py, &subs)?, info_out))
}

/// Python's row store, streamed in fp32 chunks.
struct PyRows<'py> {
    source: Bound<'py, PyAny>,
    /// Read from `source.node_sizes` up front, or after `prepare` when the
    /// store only exists once the host has captured.
    sizes: Vec<usize>,
    stream: Bound<'py, PyAny>,
    prepare: Option<Bound<'py, PyAny>>,
    finish: Option<Bound<'py, PyAny>>,
    failure: Option<PyErr>,
}

fn host_error(message: &str) -> CoreError {
    CoreError::new(ErrorKind::Host, message)
}

impl PyRows<'_> {
    fn hold<T>(&mut self, result: PyResult<T>) -> drowse_core::Result<T> {
        result.map_err(|error| {
            self.failure = Some(error);
            host_error("row source failed")
        })
    }
}

impl RowSource for PyRows<'_> {
    fn node_sizes(&self) -> Vec<usize> {
        self.sizes.clone()
    }

    fn stream(
        &mut self,
        layer: usize,
        sink: &mut dyn FnMut(&[f32], usize) -> drowse_core::Result<()>,
    ) -> drowse_core::Result<()> {
        let iterator = self.stream.call1((layer,)).and_then(|it| it.try_iter());
        let iterator = self.hold(iterator)?;
        for chunk in iterator {
            let chunk = self.hold(chunk)?;
            let array = self.hold(chunk.extract::<PyReadonlyArray2<'_, f32>>())?;
            let rows = array.shape()[0];
            let slice = self.hold(array.as_slice().map_err(PyErr::from))?;
            sink(slice, rows)?;
        }
        Ok(())
    }
}

impl SigmaRows for PyRows<'_> {
    fn prepare(&mut self, layers: &[usize]) -> drowse_core::Result<()> {
        if let Some(prepare) = self.prepare.clone() {
            let result = prepare.call1((layers.to_vec(),)).map(|_| ());
            self.hold(result)?;
            let sizes = self.source.getattr("node_sizes").and_then(|v| v.extract());
            self.sizes = self.hold(sizes)?;
        }
        Ok(())
    }

    fn finish(&mut self) {
        if let Some(finish) = self.finish.clone()
            && let Err(error) = finish.call0()
        {
            self.failure.get_or_insert(error);
        }
    }
}

fn rows_of<'py>(source: &Bound<'py, PyAny>) -> PyResult<PyRows<'py>> {
    let optional = |name: &str| -> PyResult<Option<Bound<'py, PyAny>>> {
        if source.hasattr(name)? {
            Ok(Some(source.getattr(name)?))
        } else {
            Ok(None)
        }
    };
    let prepare = optional("prepare")?;
    let sizes = match prepare {
        Some(_) => Vec::new(),
        None => source.getattr("node_sizes")?.extract()?,
    };
    Ok(PyRows {
        source: source.clone(),
        sizes,
        stream: source.getattr("stream")?,
        prepare,
        finish: optional("finish")?,
        failure: None,
    })
}

fn finish_rows<T>(
    py: Python<'_>,
    result: drowse_core::Result<T>,
    rows: Option<&mut PyRows<'_>>,
) -> PyResult<T> {
    result.map_err(
        |error| match (error.kind, rows.and_then(|r| r.failure.take())) {
            (ErrorKind::Host, Some(failure)) => failure,
            _ => to_err(py, error),
        },
    )
}

/// Per-layer `(K, R, R)` within-node covariances of the reduced rows.
/// `source` has `node_sizes` and `stream(layer)` yielding fp32 `(n, D)`
/// chunks in node order.
#[pyfunction]
fn reduced_covariances<'py>(
    py: Python<'py>,
    layers: BTreeMap<usize, Bound<'py, PyAny>>,
    source: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let subs = subspaces_of(&layers)?;
    let mut rows = rows_of(&source)?;
    let result = core_tube::reduced_covariances(&subs, &mut rows);
    let covs = finish_rows(py, result, Some(&mut rows))?;
    let out = PyDict::new(py);
    for (layer, list) in &covs {
        let k = list.len();
        let r = list.first().map_or(subs[layer].rank(), |m| m.rows);
        let flat: Vec<f64> = list.iter().flat_map(|m| m.data.iter().copied()).collect();
        let array: Bound<'py, PyArray3<f64>> = PyArray1::from_vec(py, flat).reshape([k, r, r])?;
        out.set_item(layer, array)?;
    }
    Ok(out)
}

#[pyfunction]
fn neutral_origin<'py>(
    py: Python<'py>,
    subspace: Bound<'py, PyAny>,
    domain: Bound<'py, PyAny>,
    neutral_mean: Vect<'py>,
    node_coords: Mat<'py>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let sub = subspace_of(&subspace)?;
    let out = core(
        py,
        core_invert::neutral_origin(
            &sub,
            &domain_of(&domain)?,
            &vect(&neutral_mean),
            &mat(&node_coords),
        ),
    )?;
    Ok(PyArray1::from_vec(py, out))
}

/// `(coords (B, n), residuals (B,))`: the nearest surface foot per reduced
/// query, warm-started from `warm` when given.
#[pyfunction]
#[pyo3(signature = (subspace, domain, queries, node_coords, warm=None, max_iter=12, n_restarts=3, warm_iter=4, damping=1e-3))]
#[allow(clippy::too_many_arguments)]
fn invert<'py>(
    py: Python<'py>,
    subspace: Bound<'py, PyAny>,
    domain: Bound<'py, PyAny>,
    queries: Mat<'py>,
    node_coords: Mat<'py>,
    warm: Option<Mat<'py>>,
    max_iter: usize,
    n_restarts: usize,
    warm_iter: usize,
    damping: f64,
) -> PyResult<InvertOut<'py>> {
    let sub = subspace_of(&subspace)?;
    let view = core(py, SurfaceView::of(&sub))?;
    let warm = warm.as_ref().map(mat);
    let (coords, residuals) = core(
        py,
        core_invert::invert(
            &view,
            &domain_of(&domain)?,
            &mat(&queries),
            &mat(&node_coords),
            warm.as_ref(),
            InvertOptions {
                max_iter,
                n_restarts,
                warm_iter,
                damping,
            },
        ),
    )?;
    Ok((out_mat(py, &coords)?, PyArray1::from_vec(py, residuals)))
}

// ---------------------------------------------------------------- domains ---

#[pyfunction]
fn normalize_domain<'py>(py: Python<'py>, spec: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let normalized = core(py, normalize_domain_spec(&spec_of(&spec)?))?;
    spec_out(py, &normalized)
}

// --------------------------------------------------------------- manifold ---

/// A fitted manifold's canonical CPU geometry.
#[pyclass(frozen, name = "Manifold", module = "drowse._core")]
pub struct PyManifold {
    pub inner: Arc<Manifold>,
}

#[pymethods]
impl PyManifold {
    /// From the dataclass's parts (`layers` as `{layer: subspace dict}`).
    #[new]
    #[pyo3(signature = (
        name, domain, node_labels, node_coords, layers, feature_space="raw",
        node_roles=None, node_kinds=None, shares=None, origins=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        name: String,
        domain: Bound<'_, PyAny>,
        node_labels: Vec<String>,
        node_coords: Mat<'_>,
        layers: BTreeMap<usize, Bound<'_, PyAny>>,
        feature_space: &str,
        node_roles: Option<Vec<Option<String>>>,
        node_kinds: Option<Vec<Option<String>>>,
        shares: Option<BTreeMap<usize, f64>>,
        origins: Option<BTreeMap<usize, Bound<'_, PyAny>>>,
    ) -> PyResult<Self> {
        let k = node_labels.len();
        Ok(Self {
            inner: Arc::new(Manifold {
                name,
                domain: domain_of(&domain)?,
                node_coords: mat(&node_coords),
                layers: subspaces_of(&layers)?,
                feature_space: feature_space.to_string(),
                node_roles: node_roles.unwrap_or_else(|| vec![None; k]),
                node_kinds: node_kinds.unwrap_or_else(|| vec![None; k]),
                node_labels,
                shares: shares.unwrap_or_default(),
                origins: origins
                    .as_ref()
                    .map(vec_map)
                    .transpose()?
                    .unwrap_or_default(),
            }),
        })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn domain<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        spec_out(py, &self.inner.domain.to_spec())
    }

    #[getter]
    fn node_labels(&self) -> Vec<String> {
        self.inner.node_labels.clone()
    }

    #[getter]
    fn node_coords<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        out_mat(py, &self.inner.node_coords)
    }

    #[getter]
    fn layers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        subspaces_out(py, &self.inner.layers)
    }

    #[getter]
    fn feature_space(&self) -> &str {
        &self.inner.feature_space
    }

    #[getter]
    fn node_roles(&self) -> Vec<Option<String>> {
        self.inner.node_roles.clone()
    }

    #[getter]
    fn node_kinds(&self) -> Vec<Option<String>> {
        self.inner.node_kinds.clone()
    }

    #[getter]
    fn shares(&self) -> BTreeMap<usize, f64> {
        self.inner.shares.clone()
    }

    #[getter]
    fn origins<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (layer, origin) in &self.inner.origins {
            out.set_item(layer, out_vec(py, origin))?;
        }
        Ok(out)
    }

    fn is_foldable_vector(&self) -> bool {
        self.inner.is_foldable_vector()
    }
}

fn manifold_out(py: Python<'_>, manifold: Manifold) -> PyResult<Py<PyManifold>> {
    Py::new(
        py,
        PyManifold {
            inner: Arc::new(manifold),
        },
    )
}

// ------------------------------------------------------------- fold / LEACE ---

#[pyfunction]
#[pyo3(signature = (name, directions, neutral_means, whitener=None, label="+", feature_space="raw"))]
fn fold_directions_to_subspace(
    py: Python<'_>,
    name: &str,
    directions: BTreeMap<usize, Bound<'_, PyAny>>,
    neutral_means: BTreeMap<usize, Bound<'_, PyAny>>,
    whitener: Option<PyRef<'_, PyWhitener>>,
    label: &str,
    feature_space: &str,
) -> PyResult<Py<PyManifold>> {
    let manifold = core(
        py,
        core_fold::fold_directions_to_subspace(
            name,
            &vec_map(&directions)?,
            &vec_map(&neutral_means)?,
            whitener.as_deref().map(|w| w.inner.as_ref()),
            label,
            feature_space,
        ),
    )?;
    manifold_out(py, manifold)
}

/// `[(layer, vector)]` in `base`'s order.
#[pyfunction]
#[pyo3(signature = (base, onto, operator, whitener=None))]
fn project_profile<'py>(
    py: Python<'py>,
    base: Vec<(usize, Bound<'py, PyAny>)>,
    onto: BTreeMap<usize, Bound<'py, PyAny>>,
    operator: &str,
    whitener: Option<PyRef<'py, PyWhitener>>,
) -> PyResult<Vec<(usize, Bound<'py, PyArray1<f64>>)>> {
    let base: PyResult<Vec<(usize, Vec<f64>)>> =
        base.iter().map(|(l, v)| Ok((*l, vec_of(v)?))).collect();
    let out = core(
        py,
        core_fold::project_profile(
            &base?,
            &vec_map(&onto)?,
            operator,
            whitener.as_deref().map(|w| w.inner.as_ref()),
        ),
    )?;
    Ok(out
        .into_iter()
        .map(|(l, v)| (l, PyArray1::from_vec(py, v)))
        .collect())
}

// ------------------------------------------------------- alignment, transfer ---

type AlignmentOut<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// `{layer: (left, right, offset)}`.
#[pyfunction]
#[pyo3(signature = (src, tgt, min_shared_layers=10, requested_layers=None, available_shared_layers=None))]
fn fit_alignment<'py>(
    py: Python<'py>,
    src: BTreeMap<usize, Bound<'py, PyAny>>,
    tgt: BTreeMap<usize, Bound<'py, PyAny>>,
    min_shared_layers: usize,
    requested_layers: Option<Vec<usize>>,
    available_shared_layers: Option<Vec<usize>>,
) -> PyResult<BTreeMap<usize, AlignmentOut<'py>>> {
    let maps = core(
        py,
        procrustes::fit_alignment(
            &mat_map(&src)?,
            &mat_map(&tgt)?,
            min_shared_layers,
            requested_layers.as_deref(),
            available_shared_layers.as_deref(),
        ),
    )?;
    maps.iter()
        .map(|(layer, a)| {
            Ok((
                *layer,
                (
                    out_mat(py, &a.left)?,
                    out_mat(py, &a.right)?,
                    out_vec(py, &a.offset),
                ),
            ))
        })
        .collect()
}

fn alignment_of(
    py: Python<'_>,
    map: &AlignmentIn<'_>,
) -> PyResult<BTreeMap<usize, LayerAlignment>> {
    map.iter()
        .map(|(layer, (left, right, offset))| {
            let alignment = LayerAlignment::new(mat_of(left)?, mat_of(right)?, vec_of(offset)?)
                .map_err(|e| to_err(py, e))?;
            Ok((*layer, alignment))
        })
        .collect()
}

#[pyfunction]
fn alignment_quality(
    py: Python<'_>,
    alignment: AlignmentIn<'_>,
    src: BTreeMap<usize, Bound<'_, PyAny>>,
    tgt: BTreeMap<usize, Bound<'_, PyAny>>,
) -> PyResult<BTreeMap<usize, f64>> {
    core(
        py,
        procrustes::alignment_quality(
            &alignment_of(py, &alignment)?,
            &mat_map(&src)?,
            &mat_map(&tgt)?,
        ),
    )
}

#[pyfunction]
#[pyo3(signature = (src, alignment, whitener, target_layer_means, from_model, to_model))]
fn transfer_manifold_subspaces(
    py: Python<'_>,
    src: PyRef<'_, PyManifold>,
    alignment: AlignmentIn<'_>,
    whitener: Option<PyRef<'_, PyWhitener>>,
    target_layer_means: BTreeMap<usize, Bound<'_, PyAny>>,
    from_model: &str,
    to_model: &str,
) -> PyResult<Py<PyManifold>> {
    let out = core(
        py,
        core_transfer::transfer_manifold_subspaces(
            &src.inner,
            &alignment_of(py, &alignment)?,
            whitener.as_deref().map(|w| w.inner.as_ref()),
            &vec_map(&target_layer_means)?,
            from_model,
            to_model,
        ),
    )?;
    manifold_out(py, out)
}

// --------------------------------------------------------------------- DLS ---

#[pyfunction]
#[pyo3(signature = (node_centroids, reads, layer_means=None))]
fn compute_dls_axes(
    node_centroids: BTreeMap<usize, Bound<'_, PyAny>>,
    reads: BTreeMap<usize, Bound<'_, PyAny>>,
    layer_means: Option<BTreeMap<usize, Bound<'_, PyAny>>>,
) -> PyResult<BTreeMap<usize, BTreeSet<usize>>> {
    let means = layer_means.as_ref().map(vec_map).transpose()?;
    Ok(core_dls(
        &mat_map(&node_centroids)?,
        &mat_map(&reads)?,
        means.as_ref(),
    ))
}

// ---------------------------------------------------------------- pipeline ---

/// The geometry stage. `request` carries `name`, `mode` (`"authored"`,
/// `"auto"`, `"pca"` or `"spectral"`), `stacks`, `layer_means`, `dls`,
/// `node_labels`, `node_roles`, `node_kinds`, `feature_space` and the mode's
/// knobs (`stacks` is consumed: removed from the dict); `rows` (curved raw fits) has `node_sizes`, `stream(layer)`,
/// `prepare(layers)` and `finish()`. Returns a dict with `manifold` (a
/// [`PyManifold`]) and the provenance the sidecar records.
#[pyfunction]
#[pyo3(signature = (request, whitener, rows=None, progress=None))]
fn fit_geometry<'py>(
    py: Python<'py>,
    request: Bound<'py, PyDict>,
    whitener: PyRef<'py, PyWhitener>,
    rows: Option<Bound<'py, PyAny>>,
    progress: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let item = |key: &str| -> PyResult<Bound<'py, PyAny>> {
        request
            .get_item(key)?
            .ok_or_else(|| PyTypeError::new_err(format!("fit request needs {key:?}")))
    };
    let opt = |key: &str| -> PyResult<Option<Bound<'py, PyAny>>> {
        Ok(request.get_item(key)?.filter(|v| !v.is_none()))
    };
    let mode_name: String = item("mode")?.extract()?;
    let max_dim: usize = opt("max_dim")?.map_or(Ok(8), |v| v.extract())?;
    let mode = match mode_name.as_str() {
        "authored" => FitMode::Authored {
            domain: domain_of(&item("domain")?)?,
            node_coords: mat_of(&item("node_coords")?)?,
            max_subspace_dim: opt("max_subspace_dim")?.map(|v| v.extract()).transpose()?,
        },
        "auto" => FitMode::Auto(topology_request(
            max_dim,
            opt("smoothing")?.as_ref(),
            opt("persistence_frac")?.map_or(Ok(0.5), |v| v.extract())?,
            opt("score_dim")?.map(|v| v.extract()).transpose()?,
            None,
            None,
        )?),
        "pca" | "spectral" => FitMode::Discover {
            method: if mode_name == "pca" {
                DiscoverMethod::Pca {
                    max_dim,
                    var_threshold: opt("var_threshold")?.map_or(Ok(0.70), |v| v.extract())?,
                }
            } else {
                DiscoverMethod::Spectral {
                    max_dim,
                    min_dim: opt("min_dim")?.map(|v| v.extract()).transpose()?,
                    k_nn: opt("k_nn")?.map(|v| v.extract()).transpose()?,
                    bandwidth: opt("bandwidth")?.map(|v| v.extract()).transpose()?,
                }
            },
            max_subspace_dim: opt("max_subspace_dim")?.map(|v| v.extract()).transpose()?,
            smoothing: smoothing_of(opt("smoothing")?.as_ref())?,
        },
        other => {
            return Err(PyTypeError::new_err(format!("unknown fit mode {other:?}")));
        }
    };
    let stacks: BTreeMap<usize, Bound<'py, PyAny>> = item("stacks")?.extract()?;
    let stacks = mat_map(&stacks)?;
    // The request's stacks are consumed: dropping the caller's arrays lets the
    // host roster go before the row pass, as the f64 copy does in core.
    request.del_item("stacks")?;
    let means: BTreeMap<usize, Bound<'py, PyAny>> = item("layer_means")?.extract()?;
    let means = vec_map(&means)?;
    let mut py_rows = rows.as_ref().map(rows_of).transpose()?;
    let mut progress_failure: Option<PyErr> = None;
    let mut report = |message: &str| {
        if let Some(callback) = progress.as_ref()
            && progress_failure.is_none()
            && let Err(error) = callback.call1((message,))
        {
            progress_failure = Some(error);
        }
    };
    let result = pipeline::fit_geometry(FitRequest {
        name: item("name")?.extract()?,
        mode,
        stacks,
        whitener: &whitener.inner,
        layer_means: &means,
        dls: opt("dls")?.map_or(Ok(true), |v| v.extract())?,
        node_labels: item("node_labels")?.extract()?,
        node_roles: item("node_roles")?.extract()?,
        node_kinds: item("node_kinds")?.extract()?,
        feature_space: opt("feature_space")?.map_or(Ok("raw".to_string()), |v| v.extract())?,
        rows: py_rows.as_mut().map(|r| r as &mut dyn SigmaRows),
        progress: &mut report,
    });
    if let Some(error) = progress_failure {
        return Err(error);
    }
    let fit = finish_rows(py, result, py_rows.as_mut())?;
    let out = PyDict::new(py);
    out.set_item("manifold", manifold_out(py, fit.manifold)?)?;
    out.set_item("effective_fit_mode", fit.effective_fit_mode)?;
    out.set_item("node_spread", fit.node_spread)?;
    let rbf = PyDict::new(py);
    for (layer, info) in &fit.rbf_smoothing {
        let d = PyDict::new(py);
        d.set_item("lambda", info.lambda)?;
        d.set_item("edf", info.edf)?;
        d.set_item("gcv", info.gcv)?;
        rbf.set_item(layer, d)?;
    }
    out.set_item("rbf_smoothing", rbf)?;
    let sigma = PyDict::new(py);
    for (layer, info) in &fit.sigma_field {
        let d = PyDict::new(py);
        d.set_item("sigma_mean", info.sigma_mean)?;
        d.set_item("sigma_min", info.sigma_min)?;
        d.set_item("sigma_max", info.sigma_max)?;
        d.set_item("lambda", info.lambda)?;
        sigma.set_item(layer, d)?;
    }
    out.set_item("sigma_field", sigma)?;
    match &fit.topology {
        Some(topology) => {
            out.set_item("topology_winner", &topology.winner_name)?;
            out.set_item(
                "topology_candidates",
                candidates_out(py, &topology.candidates)?,
            )?;
        }
        None => {
            out.set_item("topology_winner", py.None())?;
            out.set_item("topology_candidates", py.None())?;
        }
    }
    match &fit.diagnostics {
        Some(d) => out.set_item("diagnostics", diagnostics_out(py, d)?)?,
        None => out.set_item("diagnostics", py.None())?,
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyWhitener>()?;
    m.add_class::<PyRbfPlan>()?;
    m.add_class::<PyManifold>()?;
    m.add_function(wrap_pyfunction!(pca_basis, m)?)?;
    m.add_function(wrap_pyfunction!(fit_affine_subspace, m)?)?;
    m.add_function(wrap_pyfunction!(fit_curved_subspace, m)?)?;
    m.add_function(wrap_pyfunction!(subspace_share, m)?)?;
    m.add_function(wrap_pyfunction!(select_axes, m)?)?;
    m.add_function(wrap_pyfunction!(dual_read, m)?)?;
    m.add_function(wrap_pyfunction!(rbf_cardinal_weights, m)?)?;
    m.add_function(wrap_pyfunction!(discover_coords, m)?)?;
    m.add_function(wrap_pyfunction!(neutral_layout_coord, m)?)?;
    m.add_function(wrap_pyfunction!(select_topology, m)?)?;
    m.add_function(wrap_pyfunction!(count_persistent_loops, m)?)?;
    m.add_function(wrap_pyfunction!(faint_cycle_coords, m)?)?;
    m.add_function(wrap_pyfunction!(off_surface_vars, m)?)?;
    m.add_function(wrap_pyfunction!(fit_sigma_field, m)?)?;
    m.add_function(wrap_pyfunction!(reduced_covariances, m)?)?;
    m.add_function(wrap_pyfunction!(neutral_origin, m)?)?;
    m.add_function(wrap_pyfunction!(invert, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_domain, m)?)?;
    m.add_function(wrap_pyfunction!(fold_directions_to_subspace, m)?)?;
    m.add_function(wrap_pyfunction!(project_profile, m)?)?;
    m.add_function(wrap_pyfunction!(fit_alignment, m)?)?;
    m.add_function(wrap_pyfunction!(alignment_quality, m)?)?;
    m.add_function(wrap_pyfunction!(transfer_manifold_subspaces, m)?)?;
    m.add_function(wrap_pyfunction!(compute_dls_axes, m)?)?;
    m.add_function(wrap_pyfunction!(fit_geometry, m)?)?;
    Ok(())
}
