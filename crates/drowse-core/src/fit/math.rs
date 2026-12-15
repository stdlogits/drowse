//! The transcendentals the fit math uses, all through `libm`.
//!
//! A fit must come out the same to the bit in the Python wheel and in the
//! browser's wasm build. IEEE 754 fixes `+ - * /` and `sqrt`, but std's
//! `exp`, `ln`, `sin`, `cos`, `acos`, `atan2`, `powf` and `hypot` call the
//! platform's math library, which differs between macOS, Linux and wasm32.
//! `libm` is one pure-Rust implementation compiled the same way on every
//! target (`default-features = false` keeps its per-architecture paths out).
//! `clippy.toml` disallows the std methods so a new call can't slip past,
//! and `mul_add` with them: an explicit fma rounds once where `a * b + c`
//! rounds twice, and hardware and wasm emulation disagree on it.

/// `e^x`.
#[inline]
pub fn exp(x: f64) -> f64 {
    libm::exp(x)
}

/// Natural logarithm.
#[inline]
pub fn ln(x: f64) -> f64 {
    libm::log(x)
}

#[inline]
pub fn sin(x: f64) -> f64 {
    libm::sin(x)
}

#[inline]
pub fn cos(x: f64) -> f64 {
    libm::cos(x)
}

/// `arccos(x)`, for `x` in `[-1, 1]`.
#[inline]
pub fn acos(x: f64) -> f64 {
    libm::acos(x)
}

/// The angle of `(x, y)`: `atan2(y, x)` with the receiver-first argument
/// order of `f64::atan2` (`y.atan2(x)` becomes `atan2(y, x)`).
#[inline]
pub fn atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}

#[inline]
pub fn powf(base: f64, exponent: f64) -> f64 {
    libm::pow(base, exponent)
}

/// `sqrt(x² + y²)` without intermediate overflow.
#[inline]
pub fn hypot(x: f64, y: f64) -> f64 {
    libm::hypot(x, y)
}

/// `x²` as one multiplication (`powi`'s precision is unspecified).
#[inline]
pub fn square(x: f64) -> f64 {
    x * x
}

/// `x³` as two multiplications, left to right.
#[inline]
pub fn cube(x: f64) -> f64 {
    x * x * x
}

/// fp32 machine epsilon, the unit of drowse's two fp32 rank policies
/// (`linalg::matrix_rank` and the σ-field's tangent rank).
pub const F32_EPSILON: f64 = f32::EPSILON as f64;
