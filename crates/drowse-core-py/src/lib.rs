//! `drowse._core`: drowse-core's Python binding. maturin builds it into the
//! wheel next to the pure-Python package.

use pyo3::prelude::*;

#[pymodule]
fn _core(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
