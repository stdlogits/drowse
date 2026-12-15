"""The Python binding still renders what ``tests/fixtures/prompt_render.json`` pins.

The fixture is shared with ``crates/drowse-core-wasm/tests/prompt_render.mjs``,
which renders every case through the browser binding and asserts the same
segments, flags and refusals; this side re-renders them through
``drowse._core``. Together they pin the two bindings to each other.
``tests/support/prompt_render.py`` says what the cases are and regenerates
the fixture.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from drowse._core import TurnGrammar
from tests.support import prompt_render

FIXTURE = json.loads(prompt_render.FIXTURE_PATH.read_text())
GRAMMARS = prompt_render.grammars()
SCENES = {scene["name"]: scene for scene in FIXTURE["scenes"]}


def test_the_fixture_covers_the_current_cases() -> None:
    assert FIXTURE["scenes"] == prompt_render.SCENES
    assert FIXTURE["grammars"] == {
        name: json.loads(grammar.to_json()) for name, grammar in GRAMMARS.items()
    }
    for name, spelled in FIXTURE["grammars"].items():
        assert TurnGrammar.from_json(json.dumps(spelled)) == GRAMMARS[name]


@pytest.mark.parametrize(
    "case", FIXTURE["cases"], ids=lambda case: f"{case['grammar']}-{case['scene']}",
)
def test_each_scene_renders_the_pinned_segments(case: dict[str, Any]) -> None:
    grammar = None if case["grammar"] is None else GRAMMARS[case["grammar"]]
    expected = {k: v for k, v in case.items() if k not in ("grammar", "scene")}
    assert prompt_render.render(grammar, SCENES[case["scene"]]) == expected


def test_role_rules_and_stops_hold() -> None:
    fresh = prompt_render.generate()
    for key in ("role_labels", "roles", "stops"):
        assert fresh[key] == FIXTURE[key]
