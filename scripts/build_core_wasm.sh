#!/usr/bin/env bash
# Build drowse-core's wasm module into crates/drowse-core-wasm/dist/, the
# committed output drowse.ai imports as `@stdlogits/drowse/core`. dist/SOURCE_HASH
# names the sources it was built from (scripts/core_wasm_source_hash.sh), and
# dist/NOTICE the third-party crates it compiles, with their licenses
# (scripts/core_wasm_notice.sh).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BINDGEN_VERSION="0.2.130"   # must equal the wasm-bindgen pin in Cargo.toml
WASM_BINDGEN="${WASM_BINDGEN:-$ROOT/.tools/bin/wasm-bindgen}"
if [[ ! -x "$WASM_BINDGEN" ]]; then
  if command -v wasm-bindgen >/dev/null 2>&1 && wasm-bindgen --version | grep -q " $BINDGEN_VERSION\$"; then
    WASM_BINDGEN="$(command -v wasm-bindgen)"
  else
    echo "Installing wasm-bindgen-cli $BINDGEN_VERSION into .tools..." >&2
    cargo install --root "$ROOT/.tools" wasm-bindgen-cli --version "$BINDGEN_VERSION" --locked
    WASM_BINDGEN="$ROOT/.tools/bin/wasm-bindgen"
  fi
fi

# Panic locations embed source paths. Map the host-specific ones (the cargo
# registry, a local rust-src, this checkout) to fixed prefixes, so the committed
# build is the same byte for byte on any machine (CI checks it against Linux).
CARGO_HOME_DIR="${CARGO_HOME:-$HOME/.cargo}"
RUST_COMMIT="$(rustc -vV | sed -n 's/^commit-hash: //p')"
REMAP=(
  "--remap-path-prefix=$(rustc --print sysroot)/lib/rustlib/src/rust=/rustc/$RUST_COMMIT"
  "--remap-path-prefix=$ROOT=/drowse"
)
for index in "$CARGO_HOME_DIR"/registry/src/*/; do
  REMAP+=("--remap-path-prefix=${index%/}=/cargo/registry/src/crates.io")
done
OUT="$ROOT/crates/drowse-core-wasm/dist"
RUSTFLAGS="${REMAP[*]}" cargo build -p drowse-core-wasm --target wasm32-unknown-unknown --release
rm -rf "$OUT"
# No producers section: it records the CLI's build ("0.2.130 (9d8914e16)" from
# a git build, "0.2.130" from crates.io), and the dist must not depend on it.
"$WASM_BINDGEN" --target web --remove-producers-section --remove-name-section --out-dir "$OUT" \
  "$ROOT/target/wasm32-unknown-unknown/release/drowse_core_wasm.wasm"
rm -f "$OUT/.gitignore" "$OUT/package.json"
"$ROOT/scripts/core_wasm_source_hash.sh" > "$OUT/SOURCE_HASH"
"$ROOT/scripts/core_wasm_notice.sh" > "$OUT/NOTICE"
echo "Built drowse-core wasm into $OUT"
