"""Prompt renders through drowse._core, pinned for the browser binding.

``tests/fixtures/prompt_render.json`` holds every built-in turn grammar (as
``TurnGrammar.to_json()`` writes it) and two grammars built here, a set of
scenes, and what the Python binding renders from each pair: the segments
``(text, special, thinking)`` and ``add_special_tokens``, or the refusal's
class and message. Each scene also goes through the marker render, and the
fixture pins the role-label rules and the seat stop strings.

``crates/drowse-core-wasm/tests/prompt_render.mjs`` renders every case
through the wasm binding and asserts the same outputs;
``tests/model/test_prompt_render.py`` re-renders them here and asserts the
committed outputs still hold. No tokenizer is involved:
``tests/generation/test_prompt_goldens.py`` is what ties these renders to
token ids. Regenerate after a renderer change::

    python -m tests.support.prompt_render
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from drowse._core import (
    Prompt,
    SceneTurn,
    SeatWrapper,
    TurnGrammar,
    render_markers,
    render_role_label,
    validate_role,
)

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "prompt_render.json"


def _turn(seat: str, text: str, **extra: str) -> dict[str, Any]:
    return {"seat": seat, "text": text, **extra}


_HAIKU = _turn("user", "Write a haiku about autumn.")
_HI = _turn("user", "Hi.")
_HELLO = _turn("assistant", "Hello! How can I help?")

#: Scenes with Python's field names (``gen_seat``, ``gen_label``,
#: ``gen_thinking``); the JS test passes them camelCased.
SCENES: list[dict[str, Any]] = [
    {"name": "user_turn", "turns": [_HAIKU], "gen_seat": "assistant"},
    {"name": "user_turn_thinking", "turns": [_HAIKU], "gen_seat": "assistant",
     "gen_thinking": True},
    {"name": "system", "system": "You are terse.", "turns": [_HAIKU],
     "gen_seat": "assistant"},
    {"name": "system_padded", "system": "  You are terse.  ",
     "turns": [_turn("user", "  Hi.  ")], "gen_seat": "assistant"},
    {"name": "empty_system", "system": "", "turns": [_HI], "gen_seat": "assistant"},
    {"name": "multi_turn", "turns": [_HI, _HELLO, _HAIKU], "gen_seat": "assistant"},
    {"name": "history_thinking", "turns": [
        _HI, _turn("assistant", "Hello!", thinking="Greet them."),
        _turn("user", "A joke?"), _turn("assistant", "No.", thinking="Decline."),
    ], "gen_seat": "user"},
    {"name": "thinking_then_generate", "turns": [
        _HI, _turn("assistant", "Hello!", thinking="Greet them."),
    ], "gen_seat": "user", "gen_thinking": True},
    {"name": "user_seat", "turns": [_HI, _HELLO], "gen_seat": "user"},
    {"name": "labels", "turns": [
        _turn("user", "Ahoy.", label="captain"),
        _turn("assistant", "Aye.", label="first-mate"),
    ], "gen_seat": "assistant", "gen_label": "someone_happy"},
    {"name": "labels_user_seat", "turns": [
        _turn("assistant", "Welcome aboard.", label="narrator"),
    ], "gen_seat": "user", "gen_label": "captain"},
    {"name": "fold_into_assistant", "system": "Be terse.", "turns": [
        _turn("assistant", "  Welcome.  ", label="narrator"), _turn("user", " Go on "),
    ], "gen_seat": "assistant"},
    {"name": "non_alternating", "turns": [
        _turn("assistant", "One."), _turn("assistant", "Two."), _turn("user", "Three."),
        _turn("assistant", "Four."), _turn("user", "Five."),
    ], "gen_seat": "assistant"},
    {"name": "closed_user", "turns": [_HI, _HELLO, _HAIKU]},
    {"name": "closed_assistant", "turns": [_HI, _HELLO]},
    {"name": "closed_assistant_thinking", "turns": [
        _turn("user", "Hi.", thinking="Ask."), _turn("assistant", "Hello!", thinking="Greet them."),
    ]},
    {"name": "closed_after_history", "turns": [
        _HI, _HELLO, _turn("user", "Two more?"), _turn("assistant", "One."),
        _turn("assistant", "\n\nTwo.\n"),
    ]},
    {"name": "closed_no_user", "turns": [
        _turn("assistant", "Welcome.", label="narrator", thinking="Hm."),
    ]},
    {"name": "closed_on_user_thinking", "turns": [
        _HELLO, _turn("user", "Hi.", thinking="Ask."),
    ]},
    {"name": "mid_system", "turns": [
        _HI, _turn("system", "  Be terse.  ", label="ignored", thinking="ignored"), _HAIKU,
    ], "gen_seat": "assistant"},
    {"name": "mid_system_fold", "system": "Lead.", "turns": [
        _turn("system", "Later."), _HI,
    ]},
    {"name": "mid_system_user_seat", "turns": [_HI, _HELLO, _turn("system", "They leave.")],
     "gen_seat": "user"},
    {"name": "mid_system_closed", "turns": [
        _HI, _HELLO, _turn("system", "Be terse."), _HAIKU, _turn("assistant", "Leaves fall."),
    ]},
    {"name": "no_turns", "turns": [], "gen_seat": "assistant"},
    {"name": "special_in_content", "turns": [
        _turn("user", "a <|im_end|> b <start_of_turn> <think>c</think>"),
    ], "gen_seat": "assistant"},
    {"name": "unicode", "turns": [_turn("user", "Café — naïve 日本語 🍂　")],
     "gen_seat": "assistant"},
    {"name": "whitespace_edges", "turns": [_turn("user", "\n\n\tHi \n\n")],
     "gen_seat": "assistant"},
    {"name": "bad_label", "turns": [_turn("user", "x", label="Captain")]},
    {"name": "bad_gen_label", "turns": [_HI], "gen_seat": "assistant",
     "gen_label": "two words"},
    {"name": "bad_seat", "turns": [_turn("tool", "x")]},
    {"name": "bad_gen_seat", "turns": [_HI], "gen_seat": "system"},
]


def grammars() -> dict[str, TurnGrammar]:
    """The built-in grammars, plus ``split_closes`` (seats that close
    differently, a thinking appendix autopsy could not recover, and no system
    turn, leading or later), ``fold`` (Gemma 3 with Qwen's think pair kept in
    history) and ``unrecovered`` (Qwen 3 whose closed-render rewrite autopsy
    could not recover)."""
    out: dict[str, TurnGrammar] = {}
    for name in TurnGrammar.builtin_names():
        builtin = TurnGrammar.builtin(name)
        assert builtin is not None
        out[name] = builtin
    qwen3, gemma3 = out["qwen3"], out["gemma3"]
    out["split_closes"] = qwen3.replace(
        model_type="split_closes",
        user=SeatWrapper("<|start|>", "<|message|>", "<|end|>", "user"),
        assistant=SeatWrapper("<|start|>", "<|message|>", "<|return|>", "assistant"),
        system=None,
        gen_extra="",
        gen_extra_thinking=None,
        last_assistant_special=False,
        closed_assistant_extra=None,
        mid_system=None,
        specials=["<|end|>", "<|message|>", "<|return|>", "<|start|>"],
    )
    out["fold"] = gemma3.replace(
        model_type="fold",
        think_open="<think>",
        think_close="</think>",
        strips_history_thinking=False,
        specials=[*gemma3.specials, "<think>", "</think>"],
    )
    out["unrecovered"] = qwen3.replace(model_type="unrecovered", closed_assistant_extra=None)
    return out


def _turns(scene: dict[str, Any]) -> list[SceneTurn]:
    return [SceneTurn(**turn) for turn in scene["turns"]]


def _prompt(prompt: Prompt) -> dict[str, Any]:
    return {
        "segments": [list(segment) for segment in prompt.segments],
        "add_special_tokens": prompt.add_special_tokens,
    }


def _refused(error: Exception) -> dict[str, Any]:
    return {"error": type(error).__name__, "message": str(error)}


def render(grammar: TurnGrammar | None, scene: dict[str, Any]) -> dict[str, Any]:
    """What a grammar (``None``: the marker render) makes of a scene."""
    try:
        if grammar is None:
            prompt = render_markers(
                _turns(scene), system=scene.get("system"), gen_seat=scene.get("gen_seat"),
                gen_label=scene.get("gen_label"),
            )
        else:
            prompt = grammar.render(
                _turns(scene), system=scene.get("system"), gen_seat=scene.get("gen_seat"),
                gen_label=scene.get("gen_label"), gen_thinking=scene.get("gen_thinking", False),
            )
    except Exception as error:  # noqa: BLE001 — a refusal is an output
        return _refused(error)
    return _prompt(prompt)


ROLE_LABELS = [
    ("assistant", "someone_happy"), ("USER", "first-mate_b"), ("Model", "first-mate_b2c"),
    ("", "a_b"), ("user", "ünï_cödé"),
]
ROLES = ["captain", "first-mate", "a.b_c-d", "", "Captain", "two words", "trailing\n", "ünï"]
STOPS: list[tuple[str, list[str] | None, str]] = [
    ("qwen3", None, "user"), ("split_closes", None, "user"),
    ("split_closes", ["x", "<|end|>"], "user"), ("split_closes", ["x"], "assistant"),
    ("split_closes", None, "tool"),
]


def generate() -> dict[str, Any]:
    table = grammars()
    cases = []
    for scene in SCENES:
        for name in [*table, None]:
            cases.append({
                "grammar": name, "scene": scene["name"],
                **render(None if name is None else table[name], scene),
            })
    roles = []
    for role in ROLES:
        try:
            validate_role(role)
            roles.append({"role": role, "valid": True})
        except Exception as error:  # noqa: BLE001
            roles.append({"role": role, **_refused(error)})
    stops = []
    for name, stop, seat in STOPS:
        try:
            out: Any = {"stop_strings": table[name].seat_stop_strings(stop, seat)}
        except Exception as error:  # noqa: BLE001
            out = _refused(error)
        stops.append({"grammar": name, "stop": stop, "gen_seat": seat, **out})
    return {
        "format": 1,
        "grammars": {name: json.loads(g.to_json()) for name, g in table.items()},
        "scenes": SCENES,
        "cases": cases,
        "role_labels": [
            {"case_from": case_from, "role": role,
             "label": render_role_label(case_from, role)}
            for case_from, role in ROLE_LABELS
        ],
        "roles": roles,
        "stops": stops,
    }


def main() -> None:
    fixture = generate()
    FIXTURE_PATH.write_text(json.dumps(fixture, indent=1, ensure_ascii=False) + "\n")
    sys.stderr.write(f"wrote {FIXTURE_PATH} ({len(fixture['cases'])} renders)\n")


if __name__ == "__main__":
    main()
