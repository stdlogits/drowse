#!/usr/bin/env bash
# Fail if the committed drowse-core wasm dist/ differs from a fresh build.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DIST=crates/drowse-core-wasm/dist
"$ROOT/scripts/build_core_wasm.sh" >/dev/null
if ! git diff --quiet -- "$DIST" || [[ -n "$(git ls-files --others --exclude-standard -- "$DIST")" ]]; then
  echo "ERROR: committed $DIST is out of date. Run scripts/build_core_wasm.sh and commit it." >&2
  git status --short -- "$DIST" >&2
  exit 1
fi
echo "$DIST is up to date."
