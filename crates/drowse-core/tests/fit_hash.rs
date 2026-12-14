//! The fixture set hashes to `tests/fit_hash.txt`; the wasm build's node test
//! (`crates/drowse-core-wasm/tests/fit_hash.mjs`) checks the same file, so a
//! fit agrees to the bit between the wheel and the browser.
//!
//! After a deliberate numeric change, regenerate with
//! `DROWSE_BLESS_FIT_HASH=1 cargo test -p drowse-core --test fit_hash` and
//! rebuild the wasm dist.

use drowse_core::fit::fixtures::fixture_hash;

#[test]
fn fixture_set_hash_is_pinned() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fit_hash.txt");
    let hash = fixture_hash().expect("the fixture set fits");
    if std::env::var_os("DROWSE_BLESS_FIT_HASH").is_some() {
        std::fs::write(path, format!("{hash}\n")).expect("write fit_hash.txt");
    }
    let pinned = std::fs::read_to_string(path).expect("read fit_hash.txt");
    assert_eq!(hash, pinned.trim(), "fit fixture hash moved");
}
