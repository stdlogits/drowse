"""Tests for ``drowse.model.scene`` — the cast-model turn stitcher.

Strategy mirrors ``test_role_templates.py``: FakeTokenizer + hand-written
Jinja templates faithful to each family's byte shapes.  Two additional fakes
matter here: a *strict* gemma template (folds system into the first user turn
AND raises on non-alternating roles, like the real one) proving the stitcher
renders sequences the template itself refuses, and a qwen3-style
history-thinking stripper driving the "lasts one turn" policy.
"""
from __future__ import annotations

import pytest

from drowse.errors import DrowseError
from drowse.generation.decode import render_scene
from drowse.model.scene import (
    SceneGrammarError,
    SceneRenderError,
    SceneThinkingUnsupportedError,
    SceneTurn,
    chat_grammar,
    extract_turn_grammar,
    render_markers,
    validate_turn_grammar,
)
from tests.support.chat_templates import (
    FINAL_CLOSE_TEMPLATE,
    GEMMA_STRICT_TEMPLATE,
    QWEN3_5_REWRITE_TEMPLATE,
    QWEN3_REWRITE_TEMPLATE,
    QWEN_STRIP_TEMPLATE,
    FakeTokenizer,
    GEMMA4_TEMPLATE,
    GEMMA_TEMPLATE,
    GLM_TEMPLATE,
    LLAMA_TEMPLATE,
    MISTRAL_TEMPLATE,
    QWEN_TEMPLATE,
    SMOLLM2_TEMPLATE,
    TALKIE_TEMPLATE,
)


# ---------------------------------------------------------------------------
# Additional fakes
# ---------------------------------------------------------------------------


def _grammar(template: str, model_type: str):
    tok = FakeTokenizer(template)
    return tok, extract_turn_grammar(tok, model_type)


# ---------------------------------------------------------------------------
# Autopsy + round-trip validation across families
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "template, model_type",
    [
        (QWEN_TEMPLATE, "qwen3"),
        (GEMMA_TEMPLATE, "gemma3"),
        (GEMMA_STRICT_TEMPLATE, "gemma3"),
        (GEMMA4_TEMPLATE, "gemma4"),
        (LLAMA_TEMPLATE, "llama"),
        (GLM_TEMPLATE, "glm"),
        (TALKIE_TEMPLATE, "talkie"),
        (QWEN_STRIP_TEMPLATE, "qwen3"),
        (QWEN3_REWRITE_TEMPLATE, "qwen3"),
        (QWEN3_5_REWRITE_TEMPLATE, "qwen3_5"),
        (FINAL_CLOSE_TEMPLATE, "qwen3"),
        # A llama-architecture checkpoint whose pinned template renders
        # ChatML: the autopsy must resolve headers through the same template
        # override the splice path uses.
        (SMOLLM2_TEMPLATE, "llama"),
    ],
    ids=["qwen", "gemma", "gemma-strict", "gemma4", "llama", "glm", "talkie",
         "qwen-strip", "qwen3-rewrite", "qwen3_5-rewrite", "final-close", "smollm2"],
)
def test_round_trip_validation(template: str, model_type: str):
    """The stitcher reproduces the template's bytes on alternating input."""
    tok, grammar = _grammar(template, model_type)
    validate_turn_grammar(grammar, tok)


def test_real_smollm2_tokenizer_passes_the_autopsy():
    """The default GPU test model gets scene mode (its cached tokenizer only)."""
    transformers = pytest.importorskip("transformers")
    from tests.support.gpu import DEFAULT_GPU_MODEL_ID

    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            DEFAULT_GPU_MODEL_ID, local_files_only=True,
        )
    except OSError:
        pytest.skip(f"{DEFAULT_GPU_MODEL_ID} tokenizer is not cached")
    validate_turn_grammar(extract_turn_grammar(tok, "llama"), tok)


def test_mistral_is_unsupported():
    tok = FakeTokenizer(MISTRAL_TEMPLATE)
    with pytest.raises(SceneGrammarError):
        extract_turn_grammar(tok, "mistral3")


def test_unknown_family_is_unsupported():
    tok = FakeTokenizer(QWEN_TEMPLATE)
    with pytest.raises(SceneGrammarError):
        extract_turn_grammar(tok, "wumpus")


# ---------------------------------------------------------------------------
# Arbitrary seat sequences — the point of the module
# ---------------------------------------------------------------------------


def test_non_alternating_sequence_renders():
    """a/a/u/u renders through the stitcher; the template itself raises."""
    tok, grammar = _grammar(GEMMA_STRICT_TEMPLATE, "gemma3")

    # The template refuses this sequence outright.
    with pytest.raises(Exception):
        tok.apply_chat_template(
            [
                {"role": "assistant", "content": "one"},
                {"role": "assistant", "content": "two"},
            ],
            tokenize=False,
            add_generation_prompt=False,
        )

    got = grammar.render(
        [
            SceneTurn(seat="assistant", text="one"),
            SceneTurn(seat="assistant", text="two"),
            SceneTurn(seat="user", text="three"),
            SceneTurn(seat="user", text="four"),
        ],
        gen_seat="assistant",
    ).text
    assert got == (
        "<bos>"
        "<start_of_turn>model\none<end_of_turn>\n"
        "<start_of_turn>model\ntwo<end_of_turn>\n"
        "<start_of_turn>user\nthree<end_of_turn>\n"
        "<start_of_turn>user\nfour<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def test_seat_swap_is_pure_reassignment():
    """u/a vs a/u over the same text differ only in the seat headers."""
    _, grammar = _grammar(GEMMA_STRICT_TEMPLATE, "gemma3")
    ua = grammar.render([
        SceneTurn(seat="user", text="hello"),
        SceneTurn(seat="assistant", text="world"),
    ]).text
    au = grammar.render([
        SceneTurn(seat="assistant", text="hello"),
        SceneTurn(seat="user", text="world"),
    ]).text
    assert ua == (
        "<bos><start_of_turn>user\nhello<end_of_turn>\n"
        "<start_of_turn>model\nworld<end_of_turn>\n"
    )
    assert au == (
        "<bos><start_of_turn>model\nhello<end_of_turn>\n"
        "<start_of_turn>user\nworld<end_of_turn>\n"
    )


def test_unknown_seat_raises():
    _, grammar = _grammar(QWEN_TEMPLATE, "qwen3")
    with pytest.raises(SceneRenderError):
        grammar.render([SceneTurn(seat="narrator", text="x")])


# ---------------------------------------------------------------------------
# Cast labels — constructed headers, N-party, collision safety
# ---------------------------------------------------------------------------


def test_cast_labels_in_constructed_headers():
    _, grammar = _grammar(GEMMA_STRICT_TEMPLATE, "gemma3")
    got = grammar.render(
        [
            SceneTurn(seat="user", text="ahoy", label="captain"),
            SceneTurn(seat="assistant", text="arr", label="pirate"),
            SceneTurn(seat="user", text="*rustles*", label="deer"),
        ],
        gen_seat="assistant",
        gen_label="pirate",
    ).text
    assert got == (
        "<bos>"
        "<start_of_turn>captain\nahoy<end_of_turn>\n"
        "<start_of_turn>pirate\narr<end_of_turn>\n"
        "<start_of_turn>deer\n*rustles*<end_of_turn>\n"
        "<start_of_turn>pirate\n"
    )


def test_label_collision_with_standard_label_is_safe():
    """A user turn labeled ``model`` cannot corrupt turn attribution.

    Construction places every label positionally, so the stitcher never has
    to recover a label→turn binding from the rendered bytes.  (The fallback
    splice path handles the same collision by scanning both seats in one
    pass; see ``tests/model/test_role_templates.py``.)
    """
    _, grammar = _grammar(GEMMA_STRICT_TEMPLATE, "gemma3")
    got = grammar.render(
        [
            SceneTurn(seat="user", text="one", label="model"),
            SceneTurn(seat="assistant", text="two", label="user"),
        ],
    ).text
    assert got == (
        "<bos>"
        "<start_of_turn>model\none<end_of_turn>\n"
        "<start_of_turn>user\ntwo<end_of_turn>\n"
    )


def test_label_slug_validation():
    _, grammar = _grammar(QWEN_TEMPLATE, "qwen3")
    with pytest.raises(DrowseError):
        grammar.render([SceneTurn(seat="user", text="x", label="Bad Label")])


def test_label_deslug():
    """Underscores de-slug to spaces, mirroring the splice path."""
    _, grammar = _grammar(QWEN_TEMPLATE, "qwen3")
    got = grammar.render(
        [SceneTurn(seat="user", text="aye", label="first_mate")],
    ).text
    assert "<|im_start|>first mate\naye<|im_end|>\n" in got


# ---------------------------------------------------------------------------
# Generation prompts on either seat
# ---------------------------------------------------------------------------


def test_generate_into_user_seat():
    _, grammar = _grammar(LLAMA_TEMPLATE, "llama")
    got = grammar.render(
        [
            SceneTurn(seat="user", text="hi"),
            SceneTurn(seat="assistant", text="hello"),
        ],
        gen_seat="user",
        gen_label="deer",
    ).text
    assert got.endswith("<|start_header_id|>deer<|end_header_id|>\n\n")


def test_gen_extra_rides_assistant_seat_only():
    """A generation scaffold (qwen3 empty-think insert) lands on the
    assistant gen header and never on a user-seat one."""
    _, grammar = _grammar(QWEN_STRIP_TEMPLATE, "qwen3")
    assert grammar.gen_extra == "<think>\n\n</think>\n\n"
    asst = grammar.render(
        [SceneTurn(seat="user", text="q")], gen_seat="assistant",
    ).text
    assert asst.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    user = grammar.render(
        [SceneTurn(seat="assistant", text="a")], gen_seat="user",
    ).text
    assert user.endswith("<|im_start|>user\n")


# ---------------------------------------------------------------------------
# System conventions
# ---------------------------------------------------------------------------


def test_system_real_turn():
    _, grammar = _grammar(QWEN_TEMPLATE, "qwen3")
    got = grammar.render(
        [SceneTurn(seat="user", text="hi")],
        system="be terse",
    ).text
    assert got.startswith("<|im_start|>system\nbe terse<|im_end|>\n")


def test_system_unsupported_family_degrades():
    """gemma-2 shape: the template refuses the system role; scene mode
    survives without system support and raises only on ``system=``."""
    template = (
        "<bos>"
        "{% for m in messages %}"
        "{% if m['role'] == 'system' %}"
        "{{ raise_exception('System role not supported') }}"
        "{% endif %}"
        "{% set role = 'model' if m['role'] == 'assistant' else m['role'] %}"
        "<start_of_turn>{{ role }}\n{{ m['content'] }}<end_of_turn>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
    )
    tok = FakeTokenizer(template)
    grammar = extract_turn_grammar(tok, "gemma2")
    assert not grammar.system_supported
    validate_turn_grammar(grammar, tok)
    turns = [SceneTurn(seat="user", text="hi")]
    assert grammar.render(turns).text.startswith("<bos><start_of_turn>user")
    with pytest.raises(SceneRenderError):
        grammar.render(turns, system="be terse")


def test_system_fold_first_turn_any_seat():
    """Convention 1: fold families prepend system into the first turn,
    whatever its seat — including an assistant-first scene the template
    has no answer for."""
    _, grammar = _grammar(GEMMA_STRICT_TEMPLATE, "gemma3")
    assert grammar.system is None
    assert grammar.system_fold_sep == "\n\n"
    got = grammar.render(
        [
            SceneTurn(seat="assistant", text="I begin.", label="narrator"),
            SceneTurn(seat="user", text="Go on."),
        ],
        system="A play in one act.",
    ).text
    assert got == (
        "<bos>"
        "<start_of_turn>narrator\nA play in one act.\n\nI begin.<end_of_turn>\n"
        "<start_of_turn>user\nGo on.<end_of_turn>\n"
    )


# ---------------------------------------------------------------------------
# Thinking — per-turn input, family-convention history policy
# ---------------------------------------------------------------------------


def test_thinking_requires_delimiters():
    _, grammar = _grammar(QWEN_TEMPLATE, "qwen3")  # no think_delimiters
    with pytest.raises(SceneThinkingUnsupportedError):
        grammar.render([SceneTurn(seat="user", text="x", thinking="hmm")])


def test_thinking_strip_family_lasts_one_turn():
    """On a strip family a thinking block renders only while its turn is
    the last before the generation header."""
    tok = FakeTokenizer(QWEN_STRIP_TEMPLATE)
    grammar = extract_turn_grammar(
        tok, "qwen3", think_delimiters=("<think>", "</think>")
    )
    assert grammar.strips_history_thinking

    # Last turn: thinking renders.
    live = grammar.render(
        [
            SceneTurn(seat="user", text="q"),
            SceneTurn(seat="user", text="hm", thinking="let me think"),
        ],
        gen_seat="assistant",
    ).text
    assert "<think>let me think</think>hm" in live

    # Same turn one position earlier: stripped, matching the template's own
    # history convention.
    hist = grammar.render(
        [
            SceneTurn(seat="user", text="hm", thinking="let me think"),
            SceneTurn(seat="assistant", text="a"),
        ],
        gen_seat="assistant",
    ).text
    assert "let me think" not in hist
    assert "<|im_start|>user\nhm<|im_end|>\n" in hist


def test_thinking_non_strip_family_persists():
    tok = FakeTokenizer(QWEN_TEMPLATE)
    grammar = extract_turn_grammar(
        tok, "qwen3", think_delimiters=("<think>", "</think>")
    )
    assert not grammar.strips_history_thinking
    got = grammar.render(
        [
            SceneTurn(seat="assistant", text="a", thinking="early"),
            SceneTurn(seat="user", text="q"),
        ],
    ).text
    assert "<think>early</think>a" in got


# ---------------------------------------------------------------------------
# Raw-marker fallback
# ---------------------------------------------------------------------------


def test_raw_fallback_render():
    got = render_markers(
        [
            SceneTurn(seat="user", text="ahoy", label="captain"),
            SceneTurn(seat="assistant", text="arr", label="pirate"),
            SceneTurn(seat="assistant", text="*rustles*", label="deer"),
        ],
        system="A forest clearing.",
        gen_seat="user",
        gen_label="first_mate",
    ).text
    assert got == (
        "A forest clearing.\n\n"
        "Captain: ahoy\n\n"
        "Pirate: arr\n\n"
        "Deer: *rustles*\n\n"
        "First mate:"
    )


def test_raw_fallback_default_labels():
    got = render_markers(
        [SceneTurn(seat="user", text="hi")], gen_seat="assistant"
    ).text
    assert got == "User: hi\n\nAssistant:"


# ---------------------------------------------------------------------------
# Closed renders and later system turns — what the template does to them
# ---------------------------------------------------------------------------


def _messages_and_turns(*pairs: tuple[str, str]):
    messages = [{"role": role, "content": text} for role, text in pairs]
    return messages, [SceneTurn(seat=role, text=text) for role, text in pairs]


@pytest.mark.parametrize(
    "template, model_type, every_turn",
    [(QWEN3_REWRITE_TEMPLATE, "qwen3", False), (QWEN3_5_REWRITE_TEMPLATE, "qwen3_5", True)],
    ids=["qwen3", "qwen3_5"],
)
def test_autopsy_recovers_the_closed_render_rewrite(
    template: str, model_type: str, every_turn: bool,
):
    """The rewrite becomes data, and the stitcher then renders closed
    conversations the probes never saw exactly as the template does."""
    tok, grammar = _grammar(template, model_type)
    assert grammar.last_assistant_special
    assert grammar.closed_assistant_extra == "<think>\n\n</think>\n\n"
    assert grammar.closed_assistant_every_turn is every_turn
    messages, turns = _messages_and_turns(
        ("system", "be terse"), ("user", "a"), ("assistant", "b"), ("user", "c"),
        ("assistant", "\n\nd"), ("assistant", "\ne\n"),
    )
    expected = tok.apply_chat_template(
        messages, add_generation_prompt=False, tokenize=False,
    )
    assert grammar.render(turns[1:], system="be terse").text == expected
    # A generation prompt after the assistant turns: the template rewrites
    # from the messages alone, so the open render is the closed one plus the
    # header (a loom continuation after an assistant turn).
    expected = tok.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=False,
    )
    assert grammar.render(
        turns[1:], system="be terse", gen_seat="assistant",
    ).text == expected


def test_a_rewrite_the_core_cannot_model_stays_the_templates():
    """A final turn the template closes differently: no rewrite data, so a
    render ending on it, closed or generating the assistant seat, goes back
    to the template, and a user-seat generation after it, which no template
    renders, refuses; one ending on the user seat stays the stitcher's."""
    tok, grammar = _grammar(FINAL_CLOSE_TEMPLATE, "qwen3")
    assert grammar.last_assistant_special
    assert grammar.closed_assistant_extra is None
    chat = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    assert render_scene(grammar, chat, add_generation_prompt=False) is None
    assert render_scene(grammar, chat) is None
    with pytest.raises(SceneRenderError):
        render_scene(grammar, chat, add_generation_prompt=False, gen_seat="user")
    closed_on_user = [*chat, {"role": "user", "content": "c"}]
    rendered = render_scene(grammar, closed_on_user, add_generation_prompt=False)
    assert rendered is not None
    assert rendered.text == tok.apply_chat_template(
        closed_on_user, add_generation_prompt=False, tokenize=False,
    )


def test_a_system_turn_mid_conversation_takes_the_templates_shape():
    tok, grammar = _grammar(QWEN3_REWRITE_TEMPLATE, "qwen3")
    assert grammar.mid_system is not None
    chat = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "system", "content": "  now c  "},
        {"role": "user", "content": "d"},
    ]
    rendered = render_scene(grammar, chat, add_generation_prompt=True)
    assert rendered is not None
    assert rendered.text == tok.apply_chat_template(
        chat, add_generation_prompt=True, tokenize=False, enable_thinking=False,
    )


def test_a_family_that_refuses_a_later_system_turn_leaves_it_to_the_template():
    _, grammar = _grammar(QWEN3_5_REWRITE_TEMPLATE, "qwen3_5")
    assert grammar.mid_system is None
    chat = [
        {"role": "user", "content": "a"},
        {"role": "system", "content": "b"},
        {"role": "user", "content": "c"},
    ]
    assert render_scene(grammar, chat) is None


def test_chat_grammar_is_resolved_once_per_tokenizer():
    tok = FakeTokenizer(QWEN3_REWRITE_TEMPLATE)
    grammar = chat_grammar(tok, "qwen3")
    assert grammar is not None
    assert chat_grammar(tok, "qwen3") is grammar
    assert chat_grammar(tok, None) is None
    assert chat_grammar(FakeTokenizer(MISTRAL_TEMPLATE), "mistral3") is None
