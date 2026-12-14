#!/usr/bin/env bash
# Build drowse-core's wasm module into crates/drowse-core-wasm/dist/, the
# committed output drowse.ai imports as `@stdlogits/drowse/core`.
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

OUT="$ROOT/crates/drowse-core-wasm/dist"
cargo build -p drowse-core-wasm --target wasm32-unknown-unknown --release
rm -rf "$OUT"
# No producers section: it records the CLI's build ("0.2.130 (9d8914e16)" from
# a git build, "0.2.130" from crates.io), and the dist must not depend on it.
"$WASM_BINDGEN" --target web --remove-producers-section --out-dir "$OUT" \
  "$ROOT/target/wasm32-unknown-unknown/release/drowse_core_wasm.wasm"
rm -f "$OUT/.gitignore" "$OUT/package.json"
echo "Built drowse-core wasm into $OUT"
