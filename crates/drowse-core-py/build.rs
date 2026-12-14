//! macOS links an extension module with `-undefined dynamic_lookup`: the
//! interpreter that loads it supplies the Python symbols. maturin adds the
//! same flag; this makes a plain `cargo build` link too.

fn main() {
    pyo3_build_config::add_extension_module_link_args();
}
