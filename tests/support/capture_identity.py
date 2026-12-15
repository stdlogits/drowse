"""A fit's capture identity through drowse._core, pinned for the browser binding.

``tests/fixtures/capture_identity.json`` holds what the Python binding
computes for a set of inputs: ``renders`` (a node partition and its rows,
each ``[ids, pool]``, with ``capture_render_sha256``), ``captures`` (a render
digest and a model fingerprint, with ``capture_sha256``), ``prompts`` (an
elicitation prompt list, with ``baseline_prompts_sha256``) and ``refusals``
(the error class and message a malformed input raises). The ``golden/*``
renders are every capture row ``tests/fixtures/prompt_goldens.json`` pins for
a tokenizer (the ones it renders, not its refusals), as one node: a runtime that renders and tokenizes those rows
itself and reaches the same digest agrees with native drowse end to end.

``crates/drowse-core-wasm/tests/capture_identity.mjs`` computes every case
through the wasm binding and asserts the same digests and refusals;
``tests/fit/test_capture_identity.py`` recomputes them here, and from the
byte layout ``crates/drowse-core/src/capture.rs`` documents. Regenerate
after a deliberate change (which bumps ``CAPTURE_VERSION``)::

    python -m tests.support.capture_identity
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from drowse import _core

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "capture_identity.json"
GOLDENS_PATH = ROOT / "tests" / "fixtures" / "prompt_goldens.json"
BASELINE_PATH = ROOT / "drowse" / "data" / "baseline_prompts.json"

#: Synthetic renders: one row, ids at the u32 extremes, an empty node, pools
#: at either end of a row, and two partitions of the same rows.
RENDERS: list[dict[str, Any]] = [
    {"name": "one_row", "node_sizes": [1], "rows": [[[42], 0]]},
    {"name": "u32_extremes", "node_sizes": [2], "rows": [
        [[0, 4294967295, 1], 1], [[4294967295], 0],
    ]},
    {"name": "three_nodes", "node_sizes": [2, 1, 2], "rows": [
        [[151644, 8948, 198, 9707], 3], [[151644, 872, 198], 0],
        [[2, 106, 1645], 2], [[1, 2, 3, 4, 5, 6, 7, 8], 5], [[9, 10], 1],
    ]},
    {"name": "three_nodes_regrouped", "node_sizes": [1, 2, 2], "rows": [
        [[151644, 8948, 198, 9707], 3], [[151644, 872, 198], 0],
        [[2, 106, 1645], 2], [[1, 2, 3, 4, 5, 6, 7, 8], 5], [[9, 10], 1],
    ]},
    {"name": "empty_node", "node_sizes": [1, 0, 1], "rows": [[[5, 6], 1], [[7], 0]]},
]

#: Fingerprints: a hex digest like both runtimes record, and an opaque UTF-8
#: string whose byte length differs from its character count.
FINGERPRINTS = [
    "5f2b9c1e0a7d4e3f8b6c2a1d0e9f8a7b6c5d4e3f2a1b0c9d8e7f6a5b4c3d2e1f",
    "modèle/ünïcode",
]

#: Template-context prompts: keys in either order, non-ASCII and the escapes
#: Python's JSON writes.
_TURNS = [
    {"role": "user", "content": "Café?\n\t\"quoted\" \\ back"},
    {"content": "Oui — ☕ 😀", "role": "assistant"},
]


def _prompt_cases() -> list[dict[str, Any]]:
    baseline = json.loads(BASELINE_PATH.read_text())
    return [
        {"name": "empty", "prompts": []},
        {"name": "baseline_prompts.json", "prompts": baseline},
        {"name": "template_contexts", "prompts": [_TURNS, _TURNS[:1]]},
        {"name": "mixed", "prompts": ["Who are you?", _TURNS, "\u0001\u007f"]},
    ]


def _golden_renders() -> list[dict[str, Any]]:
    goldens = json.loads(GOLDENS_PATH.read_text())
    renders = []
    for family in goldens["families"]:
        rows = [
            [case["ids"], case["content_end"]]
            for case in family.get("capture", []) if "error" not in case
        ]
        if rows:
            renders.append({
                "name": f"golden/{family['name']}", "node_sizes": [len(rows)], "rows": rows,
            })
    return renders


def _render(case: dict[str, Any]) -> str:
    return _core.capture_render_sha256(
        case["node_sizes"], [(ids, pool) for ids, pool in case["rows"]],
    )


def _refusal(call: Any) -> dict[str, str]:
    try:
        call()
    except ValueError as error:
        return {"error": type(error).__name__, "message": str(error)}
    raise AssertionError("expected a refusal")


def refusals() -> list[dict[str, Any]]:
    """Malformed inputs, each with what the binding raises."""
    render = _render(RENDERS[0])
    cases: list[dict[str, Any]] = [
        {"call": "render", "node_sizes": [2], "rows": [[[1], 0]]},
        {"call": "render", "node_sizes": [1], "rows": [[[1], 0], [[2], 0]]},
        {"call": "render", "node_sizes": [1], "rows": [[[], 0]]},
        {"call": "render", "node_sizes": [1, 1], "rows": [[[1], 0], [[1, 2], 2]]},
        {"call": "capture", "render": render.upper(), "model_fingerprint": FINGERPRINTS[0]},
        {"call": "capture", "render": render[:-1], "model_fingerprint": FINGERPRINTS[0]},
        {"call": "capture", "render": render, "model_fingerprint": ""},
    ]
    for case in cases:
        if case["call"] == "render":
            case.update(_refusal(lambda c=case: _render(c)))
        else:
            case.update(_refusal(
                lambda c=case: _core.capture_sha256(c["render"], c["model_fingerprint"]),
            ))
    return cases


def generate() -> dict[str, Any]:
    renders = [
        {**case, "capture_render_sha256": _render(case)}
        for case in [*RENDERS, *_golden_renders()]
    ]
    captures = [
        {
            "render": case["name"],
            "model_fingerprint": fingerprint,
            "capture_sha256": _core.capture_sha256(case["capture_render_sha256"], fingerprint),
        }
        for case in renders[:2]
        for fingerprint in FINGERPRINTS
    ]
    prompts = [
        {**case, "baseline_prompts_sha256": _core.baseline_prompts_sha256(case["prompts"])}
        for case in _prompt_cases()
    ]
    return {
        "capture_version": _core.CAPTURE_VERSION,
        "renders": renders,
        "captures": captures,
        "prompts": prompts,
        "refusals": refusals(),
    }


def main() -> None:
    fixture = generate()
    FIXTURE_PATH.write_text(json.dumps(fixture, indent=1, ensure_ascii=False) + "\n")
    sys.stderr.write(f"wrote {FIXTURE_PATH} ({len(fixture['renders'])} renders)\n")


if __name__ == "__main__":
    main()
