//! Plain JS values in and out of the runtime surface.
//!
//! In: a vector is any typed array or an array of numbers; a matrix is an
//! array of its rows (where Python takes a `(D,)` or `(R, D)` array, a
//! vector is one row); a per-layer map is a `Map` or an object keyed by
//! layer. Out: vectors are typed arrays (`Float64Array` for f64 results,
//! `Float32Array` for stored f32), matrices arrays of row vectors, and
//! per-layer maps plain objects keyed by layer, so a result feeds straight
//! back in.

use std::collections::BTreeMap;

use drowse_core::fit::subspace::Matrix;
use js_sys::{Array, ArrayBuffer, Float64Array, Map, Object, Reflect};
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

use crate::{JsResult, core, type_error};

/// `null` or `undefined`.
pub(crate) fn is_absent(value: &JsValue) -> bool {
    value.is_null() || value.is_undefined()
}

/// `obj[key]`, which must be present.
pub(crate) fn field(obj: &JsValue, key: &str) -> JsResult<JsValue> {
    optional_field(obj, key)?.ok_or_else(|| type_error(format!("missing field {key:?}")))
}

/// `obj[key]`, or `None` when it is absent or null.
pub(crate) fn optional_field(obj: &JsValue, key: &str) -> JsResult<Option<JsValue>> {
    if !obj.is_object() {
        return Err(type_error(format!("expected an object with {key:?}")));
    }
    let value = Reflect::get(obj, &JsValue::from_str(key))?;
    Ok((!is_absent(&value)).then_some(value))
}

/// Refuse an object with a key outside `known` (serde would skip it, so a
/// misspelt option would silently take its default).
pub(crate) fn known_keys(obj: &JsValue, known: &[&str], what: &str) -> JsResult<()> {
    if !obj.is_object() || Array::is_array(obj) {
        return Err(type_error(format!("{what} must be an object")));
    }
    for key in Object::keys(obj.unchecked_ref::<Object>()).iter() {
        let key = key.as_string().unwrap_or_default();
        if !known.contains(&key.as_str()) {
            return Err(type_error(format!(
                "{what}: unknown key {key:?} (expected {})",
                known.join(", ")
            )));
        }
    }
    Ok(())
}

/// Any typed array or array of numbers, as f64.
pub(crate) fn vector(value: &JsValue, what: &str) -> JsResult<Vec<f64>> {
    if let Some(array) = value.dyn_ref::<Float64Array>() {
        return Ok(array.to_vec());
    }
    if ArrayBuffer::is_view(value) && !value.is_instance_of::<js_sys::DataView>() {
        return Ok(Float64Array::new(value).to_vec());
    }
    if Array::is_array(value) {
        return Array::from(value)
            .iter()
            .map(|v| {
                v.as_f64()
                    .ok_or_else(|| type_error(format!("{what}: expected numbers")))
            })
            .collect();
    }
    Err(type_error(format!(
        "{what}: expected a typed array or an array of numbers"
    )))
}

/// A matrix as an array of its rows (equal lengths).
pub(crate) fn rows(value: &JsValue, what: &str) -> JsResult<Matrix> {
    if !Array::is_array(value) {
        return Err(type_error(format!(
            "{what}: expected a matrix as an array of its rows"
        )));
    }
    let list = Array::from(value);
    let mut data = Vec::new();
    let mut cols = None;
    for row in list.iter() {
        if row.as_f64().is_some() {
            return Err(type_error(format!(
                "{what}: expected a matrix as an array of its rows, got numbers"
            )));
        }
        let row = vector(&row, what)?;
        match cols {
            None => cols = Some(row.len()),
            Some(width) if width != row.len() => {
                return Err(type_error(format!("{what}: rows differ in length")));
            }
            Some(_) => {}
        }
        data.extend(row);
    }
    core(Matrix::new(list.length() as usize, cols.unwrap_or(0), data))
}

/// A matrix as its rows, or a vector as one row.
pub(crate) fn rows_or_vector(value: &JsValue, what: &str) -> JsResult<Matrix> {
    let is_rows = Array::is_array(value) && {
        let list = Array::from(value);
        list.length() > 0 && list.get(0).as_f64().is_none()
    };
    if is_rows {
        return rows(value, what);
    }
    let data = vector(value, what)?;
    Ok(Matrix {
        rows: 1,
        cols: data.len(),
        data,
    })
}

fn layer_key(key: &JsValue, what: &str) -> JsResult<usize> {
    let bad = || type_error(format!("{what}: keys must be layer indices"));
    if let Some(number) = key.as_f64() {
        return (number.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&number))
            .then_some(number as usize)
            .ok_or_else(bad);
    }
    let text = key.as_string().ok_or_else(bad)?;
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(bad());
    }
    text.parse().map_err(|_| bad())
}

/// A per-layer map (`Map` or object keyed by layer), each value through `each`.
pub(crate) fn layer_map<T>(
    value: &JsValue,
    what: &str,
    mut each: impl FnMut(&JsValue) -> JsResult<T>,
) -> JsResult<BTreeMap<usize, T>> {
    keyed(value, what, |key| layer_key(key, what), &mut each)
}

/// A string-keyed map (`Map` or object), each value through `each`.
pub(crate) fn string_map<T>(
    value: &JsValue,
    what: &str,
    mut each: impl FnMut(&JsValue) -> JsResult<T>,
) -> JsResult<BTreeMap<String, T>> {
    keyed(
        value,
        what,
        |key| {
            key.as_string()
                .ok_or_else(|| type_error(format!("{what}: keys must be strings")))
        },
        &mut each,
    )
}

fn keyed<K: Ord, T>(
    value: &JsValue,
    what: &str,
    key_of: impl Fn(&JsValue) -> JsResult<K>,
    each: &mut impl FnMut(&JsValue) -> JsResult<T>,
) -> JsResult<BTreeMap<K, T>> {
    let entries = if let Some(map) = value.dyn_ref::<Map>() {
        Array::from(&map.entries())
    } else if value.is_object() && !ArrayBuffer::is_view(value) {
        Object::entries(value.unchecked_ref())
    } else {
        return Err(type_error(format!("{what}: expected a Map or an object")));
    };
    let mut out = BTreeMap::new();
    for entry in entries.iter() {
        let pair: Array = entry.unchecked_into();
        out.insert(key_of(&pair.get(0))?, each(&pair.get(1))?);
    }
    Ok(out)
}

/// Per-layer vectors.
pub(crate) fn layer_vectors(value: &JsValue, what: &str) -> JsResult<BTreeMap<usize, Vec<f64>>> {
    layer_map(value, what, |v| vector(v, what))
}

pub(crate) fn string_list(value: &JsValue, what: &str) -> JsResult<Vec<String>> {
    if !Array::is_array(value) {
        return Err(type_error(format!("{what}: expected an array of strings")));
    }
    Array::from(value)
        .iter()
        .map(|v| {
            v.as_string()
                .ok_or_else(|| type_error(format!("{what}: expected strings")))
        })
        .collect()
}

/// A list of non-negative integers (typed array or array).
pub(crate) fn indices(value: &JsValue, what: &str) -> JsResult<Vec<usize>> {
    vector(value, what)?
        .into_iter()
        .map(|x| {
            if x.fract() == 0.0 && x >= 0.0 && x <= f64::from(u32::MAX) {
                Ok(x as usize)
            } else {
                Err(type_error(format!("{what}: {x} is not an index")))
            }
        })
        .collect()
}

pub(crate) fn put(object: &Object, key: &str, value: &JsValue) {
    // Setting a property on a fresh plain object cannot fail.
    let _ = Reflect::set(object, &JsValue::from_str(key), value);
}

pub(crate) fn f64_array(values: &[f64]) -> JsValue {
    Float64Array::from(values).into()
}

/// A matrix as an array of `Float64Array` rows.
pub(crate) fn row_arrays(matrix: &Matrix) -> JsValue {
    (0..matrix.rows)
        .map(|r| f64_array(matrix.row(r)))
        .collect::<Array>()
        .into()
}

/// A per-layer map as an object keyed by layer.
pub(crate) fn layer_object<T>(map: &BTreeMap<usize, T>, out: impl Fn(&T) -> JsValue) -> JsValue {
    let object = Object::new();
    for (layer, value) in map {
        put(&object, &layer.to_string(), &out(value));
    }
    object.into()
}
