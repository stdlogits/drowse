"""Prompt token ids against ``tests/fixtures/prompt_goldens.json``.

The goldens pin what ``PromptRenderer.prepare_input`` feeds the model for
every case in ``tests/support/prompt_goldens.py`` on real tokenizers (both
seats, thinking on and off, system prompts and their fold and trim, a system
turn mid-conversation, ``gen_extra``, labels, multi-turn and non-alternating
histories, closed renders, a continuation's forced prefix, and the base
models' flat and marker renders), the fit capture rows ``drowse.fit.capture``
tokenizes, and the sequences choice scoring scores. They were generated from
the renderers drowse-core's replaced, so passing here says the port changed
no prompt id beyond the changes the fixture's history records. Two more
checks keep the browser's half honest: the drowse-core render behind each
case, capture row and scoring context, tokenized segment by segment the way
drowse.ai does it (a special segment by vocabulary lookup, text on its own),
gives the same ids, and on a family with a built-in grammar every render
that succeeds is drowse-core's (none reaches the chat template); and the
grammar template autopsy derives for each family with a built-in grammar
equals that built-in. A family whose tokenizer is not in the local Hugging
Face cache is skipped; nothing is downloaded.
"""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

from drowse.fit import capture
from drowse.generation import decode
from drowse.model.scene import Prompt, TurnGrammar
from tests.support import prompt_goldens

FIXTURE = json.loads(prompt_goldens.FIXTURE_PATH.read_text())
FAMILIES = {family.name: family for family in prompt_goldens.FAMILIES}


def _cases(key: str = "cases") -> list[Any]:
    return [
        pytest.param(entry["name"], case, id=f"{entry['name']}-{case['case']['name']}")
        for entry in FIXTURE["families"]
        for case in entry[key]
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
        for key, cases_for in (
            ("cases", prompt_goldens.cases_for),
            ("capture", prompt_goldens.capture_cases_for),
            ("score", prompt_goldens.score_cases_for),
        ):
            assert [case["case"] for case in entry[key]] == cases_for(family)


@pytest.mark.parametrize(("family", "golden"), _cases())
def test_prepare_input_reproduces_the_golden_ids(family: str, golden: dict[str, Any]) -> None:
    tokenizer, model = _load(family)
    got = prompt_goldens.render_case(tokenizer, model, golden["case"])
    expected = {key: value for key, value in golden.items() if key != "case"}
    assert got == expected


@pytest.mark.parametrize(("family", "golden"), _cases("capture"))
def test_capture_rows_reproduce_the_golden_ids(family: str, golden: dict[str, Any]) -> None:
    tokenizer, model = _load(family)
    got = prompt_goldens.capture_case(tokenizer, model, golden["case"])
    assert got == {key: value for key, value in golden.items() if key != "case"}


@pytest.mark.parametrize(("family", "golden"), _cases("score"))
def test_choice_sequences_reproduce_the_golden_ids(
    family: str, golden: dict[str, Any],
) -> None:
    tokenizer, model = _load(family)
    got = prompt_goldens.score_case(tokenizer, model, golden["case"])
    assert got == {key: value for key, value in golden.items() if key != "case"}


def _segment_ids(tokenizer: Any, prompt: Prompt) -> list[int]:
    """The prompt's ids as drowse.ai builds them: the tokenizer's own
    leading specials when the prompt asks for them, then each segment."""
    ids: list[int] = []
    if prompt.add_special_tokens:
        ids.extend(tokenizer("", add_special_tokens=True)["input_ids"])
    for text, special, _thinking in prompt.segments:
        if special:
            token_id = tokenizer.convert_tokens_to_ids(text)
            assert token_id != tokenizer.unk_token_id, text
            ids.append(token_id)
        else:
            ids.extend(tokenizer.encode(text, add_special_tokens=False))
    return ids


def _recorded(monkeypatch: pytest.MonkeyPatch) -> list[Prompt]:
    """Every prompt drowse-core renders for the chat and scoring paths."""
    prompts: list[Prompt] = []
    encode = decode._encode_prompt  # pyright: ignore[reportPrivateUsage]

    def record(tokenizer: Any, prompt: Prompt) -> Any:
        prompts.append(prompt)
        return encode(tokenizer, prompt)

    monkeypatch.setattr(decode, "_encode_prompt", record)
    return prompts


def _core_rendered(family: str, golden: dict[str, Any], prompts: list[Prompt]) -> None:
    """Skip a case drowse-core did not render, unless its family has a
    built-in grammar and it rendered: those all go through the core."""
    if prompts:
        return
    if FAMILIES[family].builtin is not None and "text" in golden:
        raise AssertionError(f"{family} rendered through the chat template")
    pytest.skip("rendered through the chat template or the flat path, or refused")


@pytest.mark.parametrize(("family", "golden"), _cases())
def test_segments_tokenize_to_the_golden_ids(
    family: str, golden: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer, model = _load(family)
    prompts = _recorded(monkeypatch)
    got = prompt_goldens.render_case(tokenizer, model, golden["case"])
    if golden["case"].get("raw"):
        pytest.skip("the flat path")
    _core_rendered(family, golden, prompts)
    assert len(prompts) == 1
    assert prompts[0].text == golden["text"]
    assert _segment_ids(tokenizer, prompts[0]) == golden["ids"] == got["ids"]


@pytest.mark.parametrize(("family", "golden"), _cases("capture"))
def test_capture_segments_tokenize_to_the_golden_ids(
    family: str, golden: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer, model = _load(family)
    prompts: list[Prompt] = []
    render = capture.render_scene

    def record(*args: Any, **kwargs: Any) -> Prompt | None:
        prompt = render(*args, **kwargs)
        if prompt is not None:
            prompts.append(prompt)
        return prompt

    monkeypatch.setattr(capture, "render_scene", record)
    prompt_goldens.capture_case(tokenizer, model, golden["case"])
    if FAMILIES[family].kind == "base":
        pytest.skip("a base model's capture row is plain text")
    _core_rendered(family, golden, prompts)
    assert {prompt.text for prompt in prompts} == {golden["text"]}
    assert _segment_ids(tokenizer, prompts[0]) == golden["ids"]


@pytest.mark.parametrize(("family", "golden"), _cases("score"))
def test_choice_segments_tokenize_to_the_golden_ids(
    family: str, golden: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer, model = _load(family)
    prompts = _recorded(monkeypatch)
    prompt_goldens.score_case(tokenizer, model, golden["case"])
    _core_rendered(family, golden, prompts)
    assert len(prompts) == 1
    assert prompts[0].text == golden["text"]
    context = _segment_ids(tokenizer, prompts[0])
    for seq in golden["seqs"]:
        assert seq[:len(context)] == context


@pytest.mark.parametrize(
    "family", [f.name for f in prompt_goldens.FAMILIES if f.builtin is not None],
)
def test_autopsy_derives_the_builtin_grammar(family: str) -> None:
    tokenizer, model = _load(family)
    grammar = prompt_goldens.renderer_for(tokenizer, model, []).scene_grammar
    builtin = TurnGrammar.builtin(FAMILIES[family].builtin or "")
    assert grammar is not None and builtin is not None
    assert grammar.replace(model_type=builtin.model_type) == builtin
