#!/usr/bin/env bash
# Fail if the committed drowse-core wasm dist/ was not built from this tree.
#
# The wasm bytes differ between hosts for one tree (rustc mixes the host into
# crate hashes, which reorders functions), so the check is what holds on any
# machine: dist/SOURCE_HASH must name the current sources, dist/NOTICE must
# list the crates the build compiles now with their licenses, and the
# generated JavaScript and TypeScript glue must equal a fresh build byte for
# byte. The node tests then exercise the committed wasm itself.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DIST=crates/drowse-core-wasm/dist
want="$("$ROOT/scripts/core_wasm_source_hash.sh")"
have="$(cat "$DIST/SOURCE_HASH" 2>/dev/null || true)"
if [[ "$want" != "$have" ]]; then
  echo "ERROR: $DIST was built from other sources (SOURCE_HASH $have, tree $want)." >&2
  echo "Run scripts/build_core_wasm.sh and commit $DIST." >&2
  exit 1
fi
if ! "$ROOT/scripts/core_wasm_notice.sh" | cmp -s - "$DIST/NOTICE"; then
  echo "ERROR: $DIST/NOTICE does not match the crates and licenses the build compiles now." >&2
  echo "Run scripts/build_core_wasm.sh and commit $DIST." >&2
  exit 1
fi

FRESH="$(mktemp -d)"
trap 'rm -rf "$FRESH"' EXIT
cp -R "$DIST" "$FRESH/committed"
"$ROOT/scripts/build_core_wasm.sh" >/dev/null
status=0
for file in "$DIST"/*; do
  name="$(basename "$file")"
  [[ "$name" == *.wasm ]] && continue
  if ! cmp -s "$file" "$FRESH/committed/$name"; then
    echo "ERROR: $DIST/$name differs from a fresh build." >&2
    status=1
  fi
done
if [[ "$(ls "$DIST" | LC_ALL=C sort)" != "$(ls "$FRESH/committed" | LC_ALL=C sort)" ]]; then
  echo "ERROR: $DIST holds other files than a fresh build." >&2
  status=1
fi
# Put the committed files back: on another host the fresh .wasm differs in layout only.
rm -rf "$DIST" && cp -R "$FRESH/committed" "$DIST"
if [[ $status -ne 0 ]]; then
  echo "Run scripts/build_core_wasm.sh and commit $DIST." >&2
  exit 1
fi
echo "$DIST is up to date."
