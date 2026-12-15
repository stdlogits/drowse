"""Prompt token ids against ``tests/fixtures/prompt_goldens.json``.

The goldens pin what ``PromptRenderer.prepare_input`` feeds the model for
every case in ``tests/support/prompt_goldens.py`` on real tokenizers (both
seats, thinking on and off, system prompts and their fold and trim,
``gen_extra``, labels, multi-turn and non-alternating histories, closed
renders, a continuation's forced prefix, and the base models' flat and marker
renders). A family whose tokenizer is not in the local Hugging Face cache is
skipped; nothing is downloaded.
"""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

from tests.support import prompt_goldens

FIXTURE = json.loads(prompt_goldens.FIXTURE_PATH.read_text())
FAMILIES = {family.name: family for family in prompt_goldens.FAMILIES}


def _cases() -> list[Any]:
    return [
        pytest.param(entry["name"], case, id=f"{entry['name']}-{case['case']['name']}")
        for entry in FIXTURE["families"]
        for case in entry["cases"]
    ]


_LOADED: dict[str, tuple[Any, Any]] = {}


def _load(name: str) -> tuple[Any, Any]:
    if name not in _LOADED:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        try:
            _LOADED[name] = prompt_goldens.load(FAMILIES[name])
        except Exception as error:  # noqa: BLE001 — not cached here
            pytest.skip(f"{FAMILIES[name].repo} is not in the local Hugging Face cache: {error}")
    return _LOADED[name]


def test_every_family_has_its_cases() -> None:
    for entry in FIXTURE["families"]:
        family = FAMILIES[entry["name"]]
        names = [case["case"]["name"] for case in entry["cases"]]
        assert names == [case["name"] for case in prompt_goldens.cases_for(family)]


@pytest.mark.parametrize(("family", "golden"), _cases())
def test_prepare_input_reproduces_the_golden_ids(family: str, golden: dict[str, Any]) -> None:
    tokenizer, model = _load(family)
    got = prompt_goldens.render_case(tokenizer, model, golden["case"])
    expected = {key: value for key, value in golden.items() if key != "case"}
    assert got == expected
