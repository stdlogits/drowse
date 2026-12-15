"""Programs as JSON, pinned for every binding.

``tests/fixtures/program_json.json`` holds the text ``Program.to_json`` writes
for every program ``tests/fixtures/melatonin_wire.json`` composes (built from
that fixture's inputs), and the refusals ``Program.from_json`` gives a few
broken texts. ``tests/steering/test_program_json.py`` checks that the Python
binding writes the same text and reads it back to a program that writes it
again and emits the wire ``melatonin_wire.json`` pins;
``crates/drowse-core-wasm/tests/program_json.mjs`` checks the same through the
browser binding, so a program recorded on one side replays on the other.
Regenerate when the program or its JSON changes::

    python -m tests.support.program_json

The layout itself is documented in ``crates/drowse-core/src/program_json.rs``.
"""

from __future__ import annotations

import base64
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from drowse import _core
from tests.support import wire_identity

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "program_json.json"


def wire_inputs() -> dict[str, Any]:
    """``melatonin_wire.json``'s inputs, the source of truth for the programs."""
    return json.loads(wire_identity.FIXTURE_PATH.read_text())["inputs"]


def programs(inputs: dict[str, Any]) -> dict[str, _core.Program]:
    """Every case's program, composed through ``drowse._core``."""
    whitener = wire_identity.whitener_of(inputs["model"])
    manifolds = {
        name: wire_identity.manifold_of(parts) for name, parts in inputs["manifolds"].items()
    }
    return {
        case["name"]: wire_identity._compose(case, inputs["model"], whitener, manifolds)
        for case in inputs["cases"]
    }


def _f32s(values: list[float]) -> str:
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode()


def _broken(texts: dict[str, str]) -> list[dict[str, str]]:
    """Texts the reader must refuse, each one edit away from a real program."""
    def edit(case: str, change: Callable[[dict[str, Any]], None]) -> str:
        body = json.loads(texts[case])
        change(body)
        return json.dumps(body, separators=(",", ":"))

    def drop(key: str) -> Callable[[dict[str, Any]], None]:
        return lambda body: body.pop(key)

    def residual(body: dict[str, Any]) -> dict[str, Any]:
        return body["layers"][0]["residual"][0]

    out = {
        "not_an_object": "[1, 1]",
        "not_json": texts["affine"][:-1],
        "other_version": edit("affine", lambda b: b.update(program_json=2)),
        "other_format": edit("affine", lambda b: b.update(format=2)),
        "unknown_key": edit("affine", lambda b: b.update(extra=True)),
        "missing_key": edit("affine", drop("gate_sources")),
        "ragged_base64": edit("affine", lambda b: residual(b).update(push="AACAPw=")),
        "short_push": edit("affine", lambda b: residual(b).update(push=_f32s([1.0]))),
        "unknown_control": edit(
            "affine", lambda b: residual(b).update(control=len(b["controls"]))),
        "layer_past_the_model": edit(
            "affine", lambda b: b["layers"][-1].update(layer=b["shape"]["n_layers"])),
        "foot_without_state": edit("curved", lambda b: b.update(state=[])),
        "unknown_domain": edit(
            "curved", lambda b: residual(b)["domain"].update(type="torus")),
        "gate_without_key": edit("gated", lambda b: b.update(gate_keys=[], gate_sources=[])),
    }
    return [{"name": name, "text": text} for name, text in out.items()]


def refusal(text: str) -> dict[str, str]:
    """What ``Program.from_json`` raises on ``text``."""
    out = wire_identity._refused(lambda: _core.Program.from_json(text))
    if not isinstance(out, dict):
        raise AssertionError(f"{text[:80]!r} was not refused")
    return out


def build_fixture() -> dict[str, Any]:
    texts = {name: program.to_json() for name, program in programs(wire_inputs()).items()}
    return {
        "program_json": _core.PROGRAM_JSON_VERSION,
        "programs": texts,
        "refusals": [
            {**broken, **refusal(broken["text"])} for broken in _broken(texts)
        ],
    }


def main() -> None:
    fixture = build_fixture()
    FIXTURE_PATH.write_text(json.dumps(fixture, indent=1, ensure_ascii=False) + "\n")
    sys.stderr.write(f"wrote {FIXTURE_PATH}\n")


if __name__ == "__main__":
    main()
