#!/usr/bin/env bash
# Print the third-party notice for drowse-core's wasm build: every crate the
# build compiles for wasm32-unknown-unknown with its license text, as
# cargo-about reads them from Cargo.lock and the crates' own license files
# (configuration crates/drowse-core-wasm/about.toml, template about.hbs).
# scripts/build_core_wasm.sh writes it to dist/NOTICE, and
# scripts/check_core_wasm_dist.sh fails when the committed one is stale. It is
# the same on any machine for the same tree: the target is fixed, the crate
# sources are the registry's, and nothing host-specific enters the template.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ABOUT_VERSION="0.9.3"
CARGO_ABOUT="${CARGO_ABOUT:-$ROOT/.tools/bin/cargo-about}"
if [[ ! -x "$CARGO_ABOUT" ]]; then
  if command -v cargo-about >/dev/null 2>&1 && cargo-about --version | grep -q " $ABOUT_VERSION\$"; then
    CARGO_ABOUT="$(command -v cargo-about)"
  else
    echo "Installing cargo-about $ABOUT_VERSION into .tools..." >&2
    cargo install --root "$ROOT/.tools" cargo-about --version "$ABOUT_VERSION" --features cli --locked >&2
    CARGO_ABOUT="$ROOT/.tools/bin/cargo-about"
  fi
fi

# The license files come from the crates' sources: fetch any the registry
# lacks, then read them offline so nothing else varies.
cargo fetch --locked --quiet
CRATE=crates/drowse-core-wasm
"$CARGO_ABOUT" generate --offline --locked --fail \
  --manifest-path "$CRATE/Cargo.toml" --config "$CRATE/about.toml" "$CRATE/about.hbs"
