"""Golden prompt token ids per model family, from cached Hugging Face tokenizers.

``tests/fixtures/prompt_goldens.json`` pins, on real tokenizers, three things
that feed a model a rendered prompt:

- ``cases``: what ``PromptRenderer.prepare_input`` feeds it for a fixed set of
  calls: both seats, thinking on and off, system prompts (a real turn,
  Gemma's fold, trimming, an empty one, a system turn mid-conversation),
  labels, multi-turn and non-alternating histories, history thinking, closed
  renders (replay scoring's shape, including those ending on the assistant
  turn Qwen's templates rewrite), continuations after either seat, a
  continuation's prompt plus its separately tokenized forced prefix, and the
  base models' flat and marker renders. Each case records the exact text
  handed to the tokenizer, whether the tokenizer added its special tokens,
  and the ids; a call that refuses records the error class.
- ``capture``: the fit capture rows ``drowse.fit.capture`` renders and
  tokenizes (``[length directive, *history, assistant: response]``, closed),
  with the row's ``content_end``.
- ``score``: the sequences ``drowse.generation.scoring.choice_sequences``
  scores (the context with a generation prompt, then ``assistant_prefix +
  choice``) and each one's cut.

The ``cases`` were first generated from the Python renderer that predates
drowse-core's (the template autopsy plus Python stitching); the renderer moved
into drowse-core with every case unchanged. The closed-render, mid-system,
capture and scoring goldens were added from the code in which those shapes
still rendered through ``apply_chat_template``, before they moved too.
Since then one change was deliberate (2026-12-15): a continuation after an
assistant turn on Qwen 3 and 3.5 (``continue_after_assistant``, and Qwen 3's
``mid_system_continue``) gives that turn the template's empty think block, as
``apply_chat_template`` with a generation prompt does; the Python renderer
before drowse-core's, and the core until then, left it out.
``tests/generation/test_prompt_goldens.py`` checks the current path against
them on whichever tokenizers this machine has cached, and checks
drowse-core's built-in grammars against the text without any tokenizer.
Regenerate (every tokenizer below must be cached, offline)::

    HF_HUB_OFFLINE=1 python -m tests.support.prompt_goldens
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "prompt_goldens.json"


@dataclass(frozen=True)
class Family:
    """One tokenizer, pinned to a cached revision."""

    name: str
    repo: str
    revision: str
    #: Chat models run the chat cases; ``base`` models the flat and marker
    #: cases (``flat`` runs on every family).
    kind: str
    #: drowse-core's built-in grammar this tokenizer's autopsy must equal.
    builtin: str | None = None
    skip: frozenset[str] = field(default_factory=frozenset)


FAMILIES: tuple[Family, ...] = (
    Family("qwen3", "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", "chat",
           builtin="qwen3"),
    Family("qwen3_5", "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17", "chat",
           builtin="qwen3_5"),
    Family("gemma3", "google/gemma-3-4b-it", "093f9f388b31de276ce2de164bdc2081324b9767", "chat",
           builtin="gemma3"),
    Family("gemma2", "google/gemma-2-9b-it", "11c9b309abf73637e4b6f9a3fa1e92e615547819", "chat",
           builtin="gemma2"),
    Family("smollm2", "HuggingFaceTB/SmolLM2-360M-Instruct",
           "a10cc1512eabd3dde888204e902eca88bddb4951", "chat", builtin="smollm2"),
    # Not in the role-header registry: no grammar, so every render is the
    # chat template's own (the unsupported-family path).
    Family("olmo_hybrid", "allenai/Olmo-Hybrid-Instruct-DPO-7B",
           "ec62da5af0106ab4e83a60e07c4796ff358fd204", "chat"),
    Family("gpt2", "openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e", "base"),
    Family("pythia", "EleutherAI/pythia-70m", "a39f36b100fe8a5377810d56c3f4789b9c53ac42", "base"),
    Family("gemma3_pt", "google/gemma-3-270m", "9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1", "base"),
    # A base checkpoint that ships a chat template: drowse.ai runs it as a
    # completion model, so only the flat cases.
    Family("qwen3_5_base", "Qwen/Qwen3.5-2B-Base", "b1485b2fa6dfa1287294f269f5fb618e03d52d7c",
           "flat"),
)


def _u(content: str, label: str | None = None, thinking: str | None = None) -> dict[str, Any]:
    return _msg("user", content, label, thinking)


def _a(content: str, label: str | None = None, thinking: str | None = None) -> dict[str, Any]:
    return _msg("assistant", content, label, thinking)


def _s(content: str) -> dict[str, Any]:
    return _msg("system", content, None, None)


def _msg(role: str, content: str, label: str | None, thinking: str | None) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": role, "content": content, "label": label}
    if thinking is not None:
        msg["thinking"] = thinking
    return msg


#: ``prepare_input`` calls. ``history`` is the loom path the call renders
#: (``messages_for(..., with_labels=True)``'s shape, or ``flat_text`` for a
#: raw call); ``forced`` is a continuation's forced prefix, tokenized on its
#: own as the engine does.
CHAT_CASES: list[dict[str, Any]] = [
    {"name": "user_turn", "input": "Hello there."},
    {"name": "user_turn_thinking", "input": "Hello there.", "thinking": True},
    {"name": "system", "system_prompt": "Answer briefly.", "input": "What is a marmot?"},
    {"name": "system_thinking", "system_prompt": "Answer briefly.", "input": "What is a marmot?",
     "thinking": True},
    {"name": "system_padded", "system_prompt": "  Be terse.  \n", "input": "  padded content  \n"},
    {"name": "empty_system", "system_prompt": "", "input": "Hi."},
    {"name": "multi_turn", "history": [_u("Hi."), _a("Hello! How can I help?")],
     "input": "Tell me a joke."},
    {"name": "multi_turn_system_thinking", "system_prompt": "You are kind.",
     "history": [_u("Hi."), _a("Hello! How can I help?")], "input": "Tell me a joke.",
     "thinking": True},
    {"name": "history_thinking",
     "history": [_u("Hi."), _a("Hello!", thinking="I should greet them."), _u("Joke?"),
                 _a("Why did the marmot cross the road?", thinking="A short one.")],
     "input": "Another?"},
    {"name": "user_seat", "history": [_u("Hi."), _a("Hello!")], "input": None,
     "gen_seat": "user"},
    {"name": "user_seat_thinking", "history": [_u("Hi."), _a("Hello!")], "input": None,
     "gen_seat": "user", "thinking": True},
    {"name": "user_seat_after_thinking",
     "history": [_u("Hi."), _a("Hello!", thinking="Be warm.")], "input": None,
     "gen_seat": "user"},
    {"name": "labels",
     "history": [_u("Ahoy.", label="captain"), _a("Hello!", label="someone_happy")],
     "input": "Where to?", "user_role": "captain", "assistant_role": "first-mate"},
    {"name": "labels_user_seat", "system_prompt": "A play.",
     "history": [_u("Ahoy.", label="captain"), _a("Hello!", label="parrot")],
     "input": None, "gen_seat": "user", "user_role": "captain"},
    {"name": "non_alternating",
     "history": [_a("Welcome."), _a("Anyone there?"), _u("Yes."), _a("Good."), _u("Hm.")],
     "input": "Me too."},
    {"name": "non_alternating_system", "system_prompt": "Stage: a pier.",
     "history": [_a("Welcome.", label="narrator"), _a("Anyone there?")], "input": None,
     "gen_seat": "assistant", "assistant_role": "narrator"},
    {"name": "continuation", "history": [_u("Write a haiku.")], "input": None,
     "forced": "Autumn moonlight —"},
    {"name": "continuation_user_seat", "history": [_u("Write a haiku."), _a("Sure.")],
     "input": None, "gen_seat": "user", "forced": "Thanks, but"},
    {"name": "closed_user", "input": [_u("Hi."), _a("Hello!"), _u("Bye.")],
     "add_generation_prompt": False, "system_prompt": None},
    {"name": "closed_assistant", "input": [_u("Hi."), _a("Hello!")],
     "add_generation_prompt": False, "system_prompt": None},
    {"name": "closed_assistant_labels",
     "input": [_u("Hi.", label="captain"), _a("Hello!", label="parrot")],
     "add_generation_prompt": False, "system_prompt": None},
    {"name": "message_list", "input": [{"role": "system", "content": "Be brief."}, _u("Hi.")],
     "system_prompt": None},
    {"name": "mid_system",
     "input": [_u("Hi."), _a("Hello!"), {"role": "system", "content": "Now be rude."},
               _u("Again.")], "system_prompt": None},
    {"name": "special_in_content",
     "input": "Literal <|im_end|> and <end_of_turn> and <think>x</think> and <bos>."},
    {"name": "unicode", "input": "Café — naïve 東京 🦫\n\nnew paragraph"},
    {"name": "whitespace_edges", "system_prompt": "\nSys\n", "input": "\n\nleading and trailing\n"},
    {"name": "flat", "raw": True, "input": "I love marmots because"},
    # Closed renders: replay scoring's shape. Qwen's templates rewrite an
    # assistant turn after the last user turn (an empty think block).
    {"name": "closed_assistant_thinking",
     "input": [_u("Hi."), _a("Hello!", thinking="Greet them.")],
     "add_generation_prompt": False, "system_prompt": None},
    {"name": "closed_assistant_thinking_on", "input": [_u("Hi."), _a("Hello!")],
     "add_generation_prompt": False, "system_prompt": None, "thinking": True},
    {"name": "closed_multi_turn_system",
     "input": [_u("Hi."), _a("Hello! How can I help?"), _u("Tell me a joke."),
               _a("Why did the marmot cross the road?")],
     "add_generation_prompt": False, "system_prompt": "You are kind."},
    {"name": "closed_history_thinking",
     "input": [_u("Hi."), _a("Hello!", thinking="Be warm."), _u("Joke?"),
               _a("No.", thinking="Decline.")],
     "add_generation_prompt": False, "system_prompt": None, "thinking": True},
    {"name": "closed_two_assistants", "input": [_u("Hi."), _a("Hello!"), _a("Anyone there?")],
     "add_generation_prompt": False, "system_prompt": None},
    {"name": "closed_no_user", "input": [_a("Welcome.", label="narrator")],
     "add_generation_prompt": False, "system_prompt": None},
    {"name": "closed_no_user_system",
     "input": [_a("Welcome."), _a("Anyone there?", thinking="Hm.")],
     "add_generation_prompt": False, "system_prompt": "Stage: a pier."},
    {"name": "closed_leading_newlines", "input": [_u("Hi."), _a("\n\nHello!\n")],
     "add_generation_prompt": False, "system_prompt": None},
    {"name": "closed_padded", "input": [_u("  Hi.  "), _a("  Hello!  \n")],
     "add_generation_prompt": False, "system_prompt": None},
    {"name": "closed_labels_system",
     "input": [_u("Ahoy.", label="captain"), _a("Aye.", label="first-mate"),
               _u("Where to?", label="captain"), _a("North.", label="first-mate")],
     "add_generation_prompt": False, "system_prompt": "A play."},
    {"name": "closed_user_after_assistant",
     "input": [_a("Welcome.", label="narrator"), _u("Thanks.", label="captain")],
     "add_generation_prompt": False, "system_prompt": None},
    # Open renders continuing after an assistant turn.
    {"name": "continue_after_assistant", "history": [_u("Hi."), _a("Hello!")], "input": None},
    {"name": "continue_after_assistant_thinking",
     "history": [_u("Hi."), _a("Hello!", thinking="Be warm.")], "input": None,
     "thinking": True},
    # A system turn after the first.
    {"name": "mid_system_odd", "input": [_u("Hi."), _s("Now be rude."), _u("Again.")],
     "system_prompt": None},
    {"name": "mid_system_padded", "input": [_u("Hi."), _s("  Now be rude.  \n"), _u("Again.")],
     "system_prompt": None},
    {"name": "mid_system_leading",
     "input": [_s("Be kind."), _u("Hi."), _s("Now be rude."), _u("Again.")],
     "system_prompt": None},
    {"name": "mid_system_after_system_prompt", "input": [_s("Context: a pier."), _u("Hi.")],
     "system_prompt": "Answer briefly."},
    {"name": "mid_system_labels",
     "input": [_u("Ahoy.", label="captain"), _a("Aye.", label="parrot"), _s("A storm hits."),
               _u("Hold on!", label="captain")],
     "assistant_role": "parrot", "system_prompt": None},
    {"name": "mid_system_closed",
     "input": [_u("Hi."), _a("Hello!"), _s("Now be rude."), _u("Again."), _a("Go away.")],
     "add_generation_prompt": False, "system_prompt": None},
    {"name": "mid_system_thinking",
     "input": [_u("Hi."), _a("Hello!", thinking="Be warm."), _s("Now be rude."), _u("Again.")],
     "system_prompt": None, "thinking": True},
    {"name": "mid_system_continue", "history": [_u("Hi."), _s("Now be rude."), _a("Go away.")],
     "input": None},
    {"name": "mid_system_user_seat",
     "history": [_u("Hi."), _a("Hello!"), _s("The user leaves.")], "input": None,
     "gen_seat": "user"},
]

BASE_CASES: list[dict[str, Any]] = [
    {"name": "flat", "raw": True, "input": "I love marmots because"},
    {"name": "flat_history", "raw": True, "history": "Once upon a time", "input": " there was"},
    {"name": "flat_continue", "raw": True, "history": "Once upon a time", "input": None},
    {"name": "markers", "input": [{"role": "system", "content": "A dialogue."}, _u("Hi."),
                                  _a("Hello!"), _u("Bye.")]},
    {"name": "markers_labels", "input": [_u("Ahoy.", label="captain"),
                                         _a("Hello!", label="someone_happy")],
     "assistant_role": "parrot"},
    {"name": "markers_user_seat", "input": [_u("Hi."), _a("Hello!")], "gen_seat": "user",
     "user_role": "first-mate"},
    {"name": "markers_closed", "input": [_u("Hi."), _a("Hello!")],
     "add_generation_prompt": False},
    {"name": "markers_mid_system", "input": [_u("Hi."), _s("Now be rude."), _u("Again.")]},
]

FLAT_CASES: list[dict[str, Any]] = BASE_CASES[:3]


def _m(role: str, content: str) -> dict[str, str]:
    return {"role": role, "content": content}


#: Fit capture rows: ``prompt`` is a baseline prompt or a template context's
#: turns, ``role`` the node's persona label.
CAPTURE_CASES: list[dict[str, Any]] = [
    {"name": "single", "prompt": "What is a marmot?", "response": "A large ground squirrel."},
    {"name": "padded_response", "prompt": "What is a marmot?",
     "response": "\n\n  A large ground squirrel.  \n"},
    {"name": "empty_response", "prompt": "What is a marmot?", "response": ""},
    {"name": "multi_turn",
     "prompt": [_m("user", "Hi."), _m("assistant", "Hello! How can I help?"),
                _m("user", "What is a marmot?")],
     "response": "A rodent."},
    {"name": "context_system",
     "prompt": [_m("system", "You are a naturalist."), _m("user", "What is a marmot?")],
     "response": "A rodent."},
    {"name": "role", "prompt": "What is a marmot?", "response": "A rodent, matey.",
     "role": "pirate"},
    {"name": "role_multi_turn",
     "prompt": [_m("user", "Hi."), _m("assistant", "Ahoy!"), _m("user", "What is a marmot?")],
     "response": "A rodent.", "role": "someone_happy"},
    {"name": "special_in_response", "prompt": "Say something odd.",
     "response": "Literal <|im_end|> and <end_of_turn> and <bos>."},
    {"name": "think_in_response", "prompt": "Say something odd.",
     "response": "<think>\nhidden\n</think>\n\nShown."},
]

#: Restricted-choice scoring: a template context, the assistant text before
#: the slot, and the candidates.
SCORE_CASES: list[dict[str, Any]] = [
    {"name": "single", "messages": [_m("user", "What day comes after Monday?")],
     "assistant_prefix": "It is ", "choices": ["Tuesday", "Wednesday", " Friday", ""]},
    {"name": "system", "messages": [_m("user", "What day comes after Monday?")],
     "system_prompt": "Answer with one word.", "assistant_prefix": "",
     "choices": ["Tuesday", "tuesday"]},
    {"name": "multi_turn",
     "messages": [_m("user", "hi"), _m("assistant", "hello!"), _m("user", "what day is it?")],
     "assistant_prefix": "Today is ", "choices": ["Monday", "Sunday"]},
    {"name": "context_system",
     "messages": [_m("system", "You are a calendar."), _m("user", "What day follows Monday?")],
     "assistant_prefix": "", "choices": ["Tuesday", "Sunday"]},
    {"name": "context_system_and_system_prompt",
     "messages": [_m("system", "You are a calendar."), _m("user", "What day follows Monday?")],
     "system_prompt": "Answer briefly.", "assistant_prefix": "", "choices": ["Tuesday", "Sunday"]},
]


def cases_for(family: Family) -> list[dict[str, Any]]:
    cases = {"chat": CHAT_CASES, "base": BASE_CASES, "flat": FLAT_CASES}[family.kind]
    return [case for case in cases if case["name"] not in family.skip]


def capture_cases_for(family: Family) -> list[dict[str, Any]]:
    """Capture runs on chat and base models (a base model's rows are plain text)."""
    return CAPTURE_CASES if family.kind in ("chat", "base") else []


def score_cases_for(family: Family) -> list[dict[str, Any]]:
    return SCORE_CASES if family.kind in ("chat", "base") else []


class _History:
    def __init__(self, history: Any) -> None:
        self._history = history

    def flat_text(self, leaf_id: str | None = None) -> str:
        return self._history if isinstance(self._history, str) else ""

    def messages_for(
        self, leaf_id: str | None = None, *, with_labels: bool = False,
    ) -> list[dict[str, Any]]:
        return [dict(m) for m in self._history] if isinstance(self._history, list) else []


class _Recorder:
    """The tokenizer, recording the last text it was asked to tokenize."""

    def __init__(self, tokenizer: Any) -> None:
        self.__dict__["_tok"] = tokenizer
        self.__dict__["last"] = None
        self.__dict__["first"] = None

    def _record(self, text: Any, add_special: bool) -> None:
        self.__dict__["last"] = (text, add_special)
        if self.__dict__["first"] is None:
            self.__dict__["first"] = (text, add_special)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tok, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._tok, name, value)

    def __call__(self, text: Any, *args: Any, **kwargs: Any) -> Any:
        self._record(text, bool(kwargs.get("add_special_tokens", True)))
        return self._tok(text, *args, **kwargs)

    def encode(self, text: Any, *args: Any, **kwargs: Any) -> Any:
        self._record(text, bool(kwargs.get("add_special_tokens", True)))
        return self._tok.encode(text, *args, **kwargs)

    def apply_chat_template(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("tokenize", True):
            plain = {
                k: v for k, v in kwargs.items()
                if k not in ("tokenize", "return_tensors", "return_dict")
            }
            text = self._tok.apply_chat_template(messages, *args, tokenize=False, **plain)
            self._record(text, False)
        return self._tok.apply_chat_template(messages, *args, **kwargs)


def load(family: Family) -> tuple[Any, Any]:
    """The family's tokenizer and a model stand-in carrying its config."""
    from transformers import AutoConfig, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        family.repo, revision=family.revision, local_files_only=True,
    )
    if len(tokenizer) < 2:
        # A snapshot cached for its weights alone: transformers builds the
        # tokenizer class with an empty vocabulary rather than raising, and
        # every text encodes to ``[]``.
        raise LookupError(f"{family.repo} has no vocabulary in the local cache")
    config = AutoConfig.from_pretrained(
        family.repo, revision=family.revision, local_files_only=True,
    )
    return tokenizer, SimpleNamespace(config=config)


def template_sha256(tokenizer: Any) -> str | None:
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str):
        return None
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


def renderer_for(tokenizer: Any, model: Any, history: Any) -> Any:
    """A ``PromptRenderer`` over ``tokenizer`` reading ``history``, no default system."""
    import torch

    from drowse.generation.render import PromptRenderer
    from drowse.model.chat import ChatTraits

    return PromptRenderer(
        tokenizer=tokenizer,
        model=model,
        traits=ChatTraits(tokenizer),
        device=torch.device("cpu"),
        history=lambda: _History(history),
        default_system_prompt=lambda: None,
        steering_role=lambda: None,
    )


def render_case(tokenizer: Any, model: Any, case: dict[str, Any]) -> dict[str, Any]:
    """One case through ``prepare_input``: text, special-token flag and ids, or the error."""
    recorder = _Recorder(tokenizer)
    renderer = renderer_for(recorder, model, case.get("history"))
    try:
        ids = renderer.prepare_input(
            case.get("input"),
            raw=bool(case.get("raw", False)),
            thinking=bool(case.get("thinking", False)),
            user_role=case.get("user_role"),
            assistant_role=case.get("assistant_role"),
            to_device=False,
            gen_seat=case.get("gen_seat", "assistant"),
            add_generation_prompt=case.get("add_generation_prompt", True),
            system_prompt=case.get("system_prompt"),
        )
    except Exception as error:  # noqa: BLE001 — a refusal is a pinned outcome
        return {"error": type(error).__name__}
    text, add_special = recorder.last
    out: dict[str, Any] = {
        "text": text,
        "add_special_tokens": add_special,
        "ids": [int(t) for t in ids[0].tolist()],
    }
    if case.get("forced") is not None:
        out["forced_ids"] = [
            int(t) for t in tokenizer.encode(case["forced"], add_special_tokens=False)
        ]
    return out


def _model_type(model: Any) -> str | None:
    from drowse.model.chat import resolve_model_type

    return resolve_model_type(model)


def capture_case(tokenizer: Any, model: Any, case: dict[str, Any]) -> dict[str, Any]:
    """One fit capture row: the rendered text, its ids and ``content_end``."""
    from drowse.fit import capture

    role = case.get("role")
    model_type = _model_type(model)
    try:
        text = capture._render_capture_text(  # pyright: ignore[reportPrivateUsage]
            tokenizer, case["prompt"], case["response"], role=role, model_type=model_type,
        )
        ((ids, content_end),) = capture._prepare_capture_batch(  # pyright: ignore[reportPrivateUsage]
            tokenizer, [case["prompt"]], [case["response"]], roles=[role],
            model_type=model_type,
        )
    except Exception as error:  # noqa: BLE001 — a refusal is a pinned outcome
        return {"error": type(error).__name__}
    return {
        "text": text,
        "ids": [int(t) for t in ids[0].tolist()],
        "content_end": int(content_end),
    }


def score_case(tokenizer: Any, model: Any, case: dict[str, Any]) -> dict[str, Any]:
    """One scoring context: the context's render text, each choice's sequence and cut."""
    from drowse.generation.scoring import choice_sequences
    from drowse.model.scene import chat_grammar

    recorder = _Recorder(tokenizer)
    try:
        seqs, cuts = choice_sequences(
            recorder, case["messages"], case["choices"],
            assistant_prefix=case["assistant_prefix"],
            system_prompt=case.get("system_prompt"),
            scene=chat_grammar(tokenizer, _model_type(model)),
        )
    except Exception as error:  # noqa: BLE001 — a refusal is a pinned outcome
        return {"error": type(error).__name__}
    text, add_special = recorder.first
    return {"text": text, "add_special_tokens": add_special, "seqs": seqs, "cuts": cuts}


def generate() -> dict[str, Any]:
    families = []
    for family in FAMILIES:
        tokenizer, model = load(family)
        families.append({
            "name": family.name,
            "repo": family.repo,
            "revision": family.revision,
            "kind": family.kind,
            "builtin": family.builtin,
            "template_sha256": template_sha256(tokenizer),
            "cases": [
                {"case": case, **render_case(tokenizer, model, case)}
                for case in cases_for(family)
            ],
            "capture": [
                {"case": case, **capture_case(tokenizer, model, case)}
                for case in capture_cases_for(family)
            ],
            "score": [
                {"case": case, **score_case(tokenizer, model, case)}
                for case in score_cases_for(family)
            ],
        })
    return {"format": 2, "families": families}


def main() -> None:
    fixture = generate()
    FIXTURE_PATH.write_text(json.dumps(fixture, indent=1, ensure_ascii=False) + "\n")
    counts = {
        key: sum(len(f[key]) for f in fixture["families"])
        for key in ("cases", "capture", "score")
    }
    sys.stderr.write(
        f"wrote {FIXTURE_PATH} ({len(fixture['families'])} families, "
        f"{counts['cases']} prompt cases, {counts['capture']} capture rows, "
        f"{counts['score']} scoring contexts)\n",
    )


if __name__ == "__main__":
    main()
