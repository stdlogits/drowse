#!/usr/bin/env bash
# Print one hash of every input the wasm build reads: the workspace manifests,
# the lockfile, the toolchain pin, this build's scripts and the two crates'
# manifests and sources. It is the same on any machine for the same tree, which
# the wasm bytes are not: rustc mixes the host into crate hashes, so a macOS and
# a Linux build of one tree can order functions differently.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

{
  printf '%s\n' Cargo.toml Cargo.lock rust-toolchain.toml \
    scripts/build_core_wasm.sh scripts/core_wasm_source_hash.sh \
    crates/drowse-core/Cargo.toml crates/drowse-core-wasm/Cargo.toml
  find crates/drowse-core/src crates/drowse-core/wgsl crates/drowse-core-wasm/src -type f
} | LC_ALL=C sort | while IFS= read -r file; do
  printf '%s\0' "$file"
  cat "$file"
  printf '\0'
done | shasum -a 256 | cut -d' ' -f1
