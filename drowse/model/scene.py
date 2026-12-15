"""Scene rendering's Python half: template autopsy into a turn grammar.

The cast model needs renders no chat template can produce: arbitrary seat
sequences (a/a/u/a/u/u), per-turn cast labels, generation prompts on either
seat.  Gemma and Mistral templates hard-raise on non-alternating roles, so
``apply_chat_template`` cannot be the renderer, and hand-maintaining a
per-family turn grammar would drift against live templates (the failure mode
``RoleTemplateDriftError`` guards on the splice path).

The resolution is **template autopsy**: render small sentinel-content probe
conversations through the *real* chat template once per model, locate the
sentinels, and mechanically slice out the segments (prelude, per-seat turn
wrappers with their label site and close, the system-block shape, real turn
or gemma-style fold into the first turn, the shape of a system turn
mid-conversation, the generation-prompt appendix, and what a closed render
adds to the assistant turns that end a conversation) into a :class:`TurnGrammar`.  The grammar and the stitcher that
renders a scene through it live in drowse-core (``drowse._core``,
``crates/drowse-core/src/prompt/``), so drowse.ai renders the same prompt
from the same grammar: ``grammar.render(turns, ...)`` stitches
``open(seat, label) + content + close(seat)`` per turn plus a trailing
generation header for whichever seat speaks next, and returns the prompt as
segments split at the family's special tokens.  Labels are placed in headers
the stitcher *constructs*, so the label-to-turn binding is positional by
construction rather than recovered after the fact.  This module keeps what
needs the live Hugging Face template: the autopsy, the special-token list
from the tokenizer, and the round-trip check.

``validate_turn_grammar`` is the load-bearing check: stitch canonical
conversations (alternating, closed on either seat, with system turns leading
and mid-conversation) and byte-compare against the template's own render.  A
family that passes gets scene mode, and because extraction, capture and
scoring render exactly such conversations, routing them through the stitcher
is bit-identical to ``apply_chat_template`` (the baseline-match contract
holds with no manifold re-fit).  :func:`chat_grammar` runs both once per
tokenizer and model type.  A family that fails keeps the chat-template and
per-turn splice renders (``build_chat_input``) with a one-time warning;
``render_markers`` serves only template-less base models.

Thinking is a per-turn optional input on any seat (a9 convention,
2026-07-10): rendered through the family think delimiters when supplied.
History policy follows the family template's own convention: when the
template strips thinking from prior turns (detected empirically by the
autopsy), the stitcher renders a turn's thinking only while that turn is the
*last* before the generation header ("lasts one turn"); non-strip families
keep it everywhere.
"""
from __future__ import annotations

import logging
import threading
import weakref
from typing import Any, Literal

from drowse._core import (
    Prompt,
    SceneTurn,
    SeatWrapper,
    SystemShape,
    TurnGrammar,
    render_markers,
)
from drowse.errors import DrowseError
from drowse.model.chat import takes_enable_thinking
from drowse.model.role_templates import RoleHeader, resolve_seat_headers

__all__ = [
    "Prompt",
    "SceneGrammarError",
    "SceneRenderError",
    "SceneThinkingUnsupportedError",
    "SceneTurn",
    "Seat",
    "SeatWrapper",
    "SystemShape",
    "TurnGrammar",
    "chat_grammar",
    "extract_turn_grammar",
    "render_markers",
    "validate_turn_grammar",
]

Seat = Literal["user", "assistant"]

_log = logging.getLogger(__name__)

# Sentinel contents for the autopsy probes.  Single alphanumeric "words" so
# any reasonable template passes them through verbatim (no whitespace for a
# ``| trim`` filter to eat, nothing a Jinja escape would rewrite).  A template
# that transforms them fails sentinel location and the family falls back —
# self-guarding, not silently wrong.
_S_SYS = "SKLSPROBESYS"
_S_U1 = "SKLSPROBEUONE"
_S_A1 = "SKLSPROBEAONE"
_S_U2 = "SKLSPROBEUTWO"
_S_A2 = "SKLSPROBEATWO"
_S_THINK = "SKLSPROBETHK"
# Whitespace-padded sentinels for the content-trim probe: many templates
# apply ``| trim`` to message content (gemma, llama, qwen3.5) and the
# stitcher must reproduce it or diverge on whitespace-adorned content.
_S_PAD_U = "  SKLSPADU  "
_S_PAD_A = "  SKLSPADA  "
_S_PAD_S = "  SKLSPADS  "


class SceneRenderError(DrowseError, RuntimeError):
    """A scene could not be rendered (bad seat, missing grammar support).

    drowse-core raises it from ``TurnGrammar.render``.
    """

    def user_message(self) -> tuple[int, str]:
        return (400, str(self) or self.__class__.__name__)


class SceneGrammarError(SceneRenderError):
    """Template autopsy or round-trip validation failed for this family.

    Raised when the chat template's rendered bytes cannot be sliced into a
    consistent turn grammar (unknown/label-free family, first-turn-special
    template, sentinel transformation) or when the stitched reconstruction
    diverges from the template's own render.  Callers fall back to the
    chat-template renders.
    """

    def user_message(self) -> tuple[int, str]:
        return (422, str(self) or self.__class__.__name__)


class SceneThinkingUnsupportedError(DrowseError, ValueError):
    """A turn carries ``thinking`` but the grammar has no think delimiters.

    drowse-core raises it from ``TurnGrammar.render``.
    """

    def user_message(self) -> tuple[int, str]:
        return (400, str(self) or self.__class__.__name__)


def _find_once(rendered: str, needle: str, *, what: str) -> int:
    n = rendered.count(needle)
    if n != 1:
        raise SceneGrammarError(
            f"template autopsy: expected exactly one occurrence of {what} "
            f"({needle!r}), found {n} — the chat template transforms content "
            f"or repeats it; scene mode unavailable for this family"
        )
    return rendered.index(needle)


def _render_probe(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    **kwargs: Any,
) -> str:
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
            **kwargs,
        )
    except Exception as exc:  # noqa: BLE001 — any template failure = no scene mode
        raise SceneGrammarError(
            f"template autopsy: probe render failed: {exc}"
        ) from exc
    if not isinstance(rendered, str):
        raise SceneGrammarError(
            f"template autopsy: probe render returned "
            f"{type(rendered).__name__}, expected str"
        )
    return rendered


def _split_header(
    segment: str, header: RoleHeader, *, what: str
) -> tuple[str, str]:
    """Split ``segment`` at the start of ``header``'s standard pattern.

    Returns ``(before_header, header_to_end)``.  Uses the *last* occurrence —
    the header nearest the content — so a template-default system block that
    happens to contain role-header bytes lands in the preceding segment.
    """
    pattern = f"{header.before}{header.label}{header.after}"
    idx = segment.rfind(pattern)
    if idx < 0:
        raise SceneGrammarError(
            f"template autopsy: {what} header {pattern!r} not found in "
            f"rendered segment {segment!r}"
        )
    return segment[:idx], segment[idx:]


def _wrapper_from_open(
    open_full: str, header: RoleHeader, close: str
) -> SeatWrapper:
    # ``open_full`` starts with ``before + label`` by construction
    # (``_split_header`` located that exact pattern).
    return SeatWrapper(
        open_before=header.before,
        open_after=open_full[len(header.before) + len(header.label):],
        close=close,
        label=header.label,
    )


def _grammar_specials(tokenizer: Any, *structural: str | None) -> list[str]:
    """The tokenizer's added tokens that occur in the grammar's own text.

    The stitcher splits the grammar's structural text (never content) at
    these, so a runtime can resolve each by vocabulary lookup and encode the
    text between them on its own.  Whitespace-only added tokens (Gemma's
    newline runs) are left out: they can merge with a neighbouring newline
    in content, so a split at one would change the ids.
    """
    added = getattr(tokenizer, "added_tokens_encoder", None) or {}
    texts = [text for text in structural if text]
    return sorted(
        token for token in added
        if token.strip() and any(token in text for text in texts)
    )


def extract_turn_grammar(
    tokenizer: Any,
    model_type: str,
    *,
    think_delimiters: tuple[str, str] | None = None,
) -> TurnGrammar:
    """Autopsy the live chat template into a :class:`TurnGrammar`.

    Renders sentinel-content probe conversations (all strictly alternating,
    so even alternation-enforcing templates cooperate) and slices the
    rendered strings into reusable segments.  Raises
    :class:`SceneGrammarError` when the family is label-free / unknown
    (mistral) or the template's shape defeats the slicer (first-turn-special
    wrappers, content transforms); callers fall back to the chat-template
    renders.

    **``think_delimiters``** is the family's ``(open, close)`` reasoning-block
    pair: the literal strings that bracket a turn's thinking in the
    family's own render (Qwen's ``("<think>", "</think>")``).  It becomes the
    grammar's ``think_open``/``think_close``, which the renderer uses twice:
    a turn's thinking renders as ``open + thinking + close`` ahead of its
    text, and a prompt's segments split at the pair, so each segment's
    ``thinking`` flag gives the thinking state after it (the browser, which
    encodes segment by segment, reads its thinking boundaries there, and the
    last flag is the state decode starts in).  The contract is deliberately
    narrow: a literal string pair.  Section-style reasoning channels (gpt-oss
    Harmony's ``<|channel|>analysis<|message|>`` … ``<|end|>``) are not a
    bracketing pair and have no valid value here (the decode loop tracks
    them by token id, :func:`~drowse.model.chat.detect_think_delimiters`).

    The autopsy never discovers the pair; it takes the caller's and only
    keeps or drops it.  :func:`chat_grammar`, the one production caller,
    passes ``("<think>", "</think>")`` exactly when the template's source
    contains ``<think>`` (Qwen 3 and 3.5, where it reproduces the
    ``qwen3``/``qwen3_5`` built-ins' pair, as
    ``tests/generation/test_prompt_goldens.py`` pins) and ``None`` otherwise
    (Gemma, SmolLM2, gpt-oss).  Given a pair, one probe renders a history
    assistant turn whose content is ``open + sentinel + close + text``: if
    it renders, the pair is kept as given and ``strips_history_thinking``
    records whether the template dropped the sentinel from history (a9
    convention 3); if the template raises on the markers, the pair is
    dropped and scene mode stays.  Nothing checks the pair beyond that probe
    (``validate_turn_grammar``'s byte comparisons carry no thinking).  The
    thinking-on generation appendix (``gen_extra_thinking``) comes from the
    ``enable_thinking`` probes, not from this pair.

    So ``think_open`` is ``None`` when the caller passes ``None`` or the
    probe raised.  Such a grammar refuses a turn carrying thinking
    (:class:`~drowse.model.scene.SceneThinkingUnsupportedError` on commit
    and render), leaves a generated turn's ``thinking_text`` unstamped, and
    renders prompts with no thinking boundary in their segments.
    """
    seats = resolve_seat_headers(tokenizer, model_type)
    asst_header = seats.assistant if seats is not None else None
    user_header = seats.user if seats is not None else None
    if asst_header is None or user_header is None:
        raise SceneGrammarError(
            f"scene mode is not supported for model_type {model_type!r}: "
            f"family is label-free or not in the role-header registry"
        )

    base_msgs = [
        {"role": "user", "content": _S_U1},
        {"role": "assistant", "content": _S_A1},
        {"role": "user", "content": _S_U2},
    ]
    # When the template takes ``enable_thinking``, every probe renders with
    # it pinned False — matching ``build_chat_input``'s default path — and a
    # separate probe pair recovers the True-variant generation appendix.
    takes_thinking_kwarg = takes_enable_thinking(tokenizer)
    render_kwargs: dict[str, Any] = (
        {"enable_thinking": False} if takes_thinking_kwarg else {}
    )
    r0 = _render_probe(
        tokenizer, base_msgs, add_generation_prompt=False, **render_kwargs
    )
    r1 = _render_probe(
        tokenizer, base_msgs, add_generation_prompt=True, **render_kwargs
    )
    try:
        rs: str | None = _render_probe(
            tokenizer,
            [{"role": "system", "content": _S_SYS}] + base_msgs[:2],
            add_generation_prompt=False,
            **render_kwargs,
        )
    except SceneGrammarError:
        # A family whose template refuses the system role outright (gemma-2)
        # keeps scene mode without system support — ``TurnGrammar.render``
        # raises on a ``system=`` argument, mirroring the template's own behavior.
        rs = None

    i_u1 = _find_once(r0, _S_U1, what="user sentinel 1")
    i_a1 = _find_once(r0, _S_A1, what="assistant sentinel")
    i_u2 = _find_once(r0, _S_U2, what="user sentinel 2")
    if not (i_u1 < i_a1 < i_u2):
        raise SceneGrammarError(
            "template autopsy: sentinel order diverges from message order"
        )

    # Slice the alternating render into prelude + wrappers.
    prelude, user_open = _split_header(
        r0[:i_u1], user_header, what="first user"
    )
    user_close, asst_open = _split_header(
        r0[i_u1 + len(_S_U1):i_a1], asst_header, what="assistant"
    )
    asst_close, steady_user_open = _split_header(
        r0[i_a1 + len(_S_A1):i_u2], user_header, what="steady-state user"
    )
    if steady_user_open != user_open:
        raise SceneGrammarError(
            f"template autopsy: first-turn user header {user_open!r} differs "
            f"from steady-state {steady_user_open!r}; first-turn-special "
            f"templates are not stitchable"
        )
    tail = r0[i_u2 + len(_S_U2):]
    if tail != user_close:
        raise SceneGrammarError(
            f"template autopsy: trailing user close {tail!r} differs from "
            f"mid-conversation close {user_close!r}"
        )

    # Generation prompt: whatever add_generation_prompt appends, split into
    # the assistant open (label-swappable) + a fixed appendix.
    if not r1.startswith(r0):
        raise SceneGrammarError(
            "template autopsy: the generation-prompt render is not an "
            "extension of the plain render"
        )
    gen_append = r1[len(r0):]
    if not gen_append.startswith(asst_open):
        raise SceneGrammarError(
            f"template autopsy: generation prompt {gen_append!r} does not "
            f"begin with the assistant open {asst_open!r}"
        )
    gen_extra = gen_append[len(asst_open):]

    # The ``enable_thinking=True`` generation appendix.  Sliced from its own
    # probe pair (thinking mode may reshape history too, so the False-mode
    # ``r0`` is not a valid prefix reference).  A slicing defeat degrades to
    # ``None`` — thinking-mode stitching unsupported, not scene mode lost.
    gen_extra_thinking: str | None = gen_extra
    if takes_thinking_kwarg:
        gen_extra_thinking = None
        try:
            r0t = _render_probe(
                tokenizer, base_msgs, add_generation_prompt=False,
                enable_thinking=True,
            )
            r1t = _render_probe(
                tokenizer, base_msgs, add_generation_prompt=True,
                enable_thinking=True,
            )
            # ``r0t == r0`` is required, not just prefix consistency: the
            # stitched history always uses the False-mode wrappers, so a
            # template that reshapes *history* under the flag cannot be
            # reproduced in thinking mode at all.
            if r0t == r0 and r1t.startswith(r0t):
                gen_append_t = r1t[len(r0t):]
                if gen_append_t.startswith(asst_open):
                    gen_extra_thinking = gen_append_t[len(asst_open):]
        except SceneGrammarError:
            pass

    # System shape: a real turn (sentinel precedes the first user header) or
    # a fold into the first turn's content (gemma).
    system: SystemShape | None = None
    system_fold_sep: str | None = None
    if rs is not None:
        _find_once(rs, _S_SYS, what="system sentinel")
        i_u1s = _find_once(rs, _S_U1, what="user sentinel (system probe)")
        sys_prefix, rest = _split_header(
            rs[:i_u1s], user_header, what="user (system probe)"
        )
        if not rest.startswith(user_open):
            raise SceneGrammarError(
                "template autopsy: the user header changes shape when a "
                "system prompt is present; not stitchable"
            )
        # ``after_open`` is what sits between the user open and the first
        # user content: empty for a real-system-turn family, ``system +
        # sep`` for a fold family (gemma).
        after_open = rest[len(user_open):]
        if _S_SYS in sys_prefix:
            if after_open:
                raise SceneGrammarError(
                    "template autopsy: system content appears both before "
                    "and inside the first turn; not stitchable"
                )
            j = sys_prefix.index(_S_SYS)
            system = SystemShape(
                before=sys_prefix[:j],
                after=sys_prefix[j + len(_S_SYS):],
            )
        elif after_open.startswith(_S_SYS) and sys_prefix == prelude:
            system_fold_sep = after_open[len(_S_SYS):]
        else:
            raise SceneGrammarError(
                "template autopsy: system content lands neither in a leading "
                "block nor at the head of the first turn; not stitchable"
            )

    # Content-trim probe: does the template ``| trim`` message content?
    # The padded turns sit in *history* position (a plain user turn closes
    # the probe) so a last-turn-special transform can't contaminate the
    # trim verdict.
    r_pad = _render_probe(
        tokenizer,
        [
            {"role": "user", "content": _S_PAD_U},
            {"role": "assistant", "content": _S_PAD_A},
            {"role": "user", "content": _S_U2},
        ],
        add_generation_prompt=False,
        **render_kwargs,
    )
    user_trim = _S_PAD_U not in r_pad
    asst_trim = _S_PAD_A not in r_pad
    if user_trim != asst_trim:
        raise SceneGrammarError(
            "template autopsy: the template trims one seat's content but "
            "not the other's; not stitchable"
        )
    if user_trim and _S_PAD_U.strip() not in r_pad:
        raise SceneGrammarError(
            "template autopsy: content transformation is not a plain trim; "
            "not stitchable"
        )
    content_trim = user_trim
    system_trim = False
    if system is not None:
        rs_pad = _render_probe(
            tokenizer,
            [
                {"role": "system", "content": _S_PAD_S},
                {"role": "user", "content": _S_U1},
            ],
            add_generation_prompt=False,
            **render_kwargs,
        )
        system_trim = _S_PAD_S not in rs_pad
        if system_trim and _S_PAD_S.strip() not in rs_pad:
            raise SceneGrammarError(
                "template autopsy: system-content transformation is not a "
                "plain trim; not stitchable"
            )

    # Last-assistant-turn probe: a closed render ending on an assistant
    # turn may be transformed (qwen3's empty-think insert).  Compare the
    # template's own [user, assistant] render against the stitched
    # reconstruction from the extracted wrappers.
    r_last = _render_probe(
        tokenizer,
        [
            {"role": "user", "content": _S_U1},
            {"role": "assistant", "content": _S_A1},
        ],
        add_generation_prompt=False,
        **render_kwargs,
    )
    head = f"{prelude}{user_open}{_S_U1}{user_close}{asst_open}"
    last_assistant_special = r_last != f"{head}{_S_A1}{asst_close}"
    # The rewrite as data: what the template puts between the assistant open
    # and the content.  ``_recover_rewrite`` then proves the core's model of
    # it (which turns take it, the leading-newline strip) against the
    # template, and drops it when the template does something else.
    closed_extra: str | None = None
    tail = f"{_S_A1}{asst_close}"
    if (
        last_assistant_special
        and r_last.startswith(head)
        and r_last.endswith(tail)
        and len(r_last) >= len(head) + len(tail)
    ):
        closed_extra = r_last[len(head):len(r_last) - len(tail)]

    # A system turn mid-conversation, at an odd index so an
    # alternation-checking template (Gemma's) takes it.
    mid_system: SystemShape | None = None
    try:
        r_mid: str | None = _render_probe(
            tokenizer,
            [
                {"role": "user", "content": _S_U1},
                {"role": "system", "content": _S_SYS},
                {"role": "user", "content": _S_U2},
            ],
            add_generation_prompt=False,
            **render_kwargs,
        )
    except SceneGrammarError:
        r_mid = None  # the template refuses one (Qwen 3.5)
    mid_head = f"{prelude}{user_open}{_S_U1}{user_close}"
    mid_tail = f"{user_open}{_S_U2}{user_close}"
    if (
        r_mid is not None
        and r_mid.startswith(mid_head)
        and r_mid.endswith(mid_tail)
        and r_mid.count(_S_SYS) == 1
    ):
        middle = r_mid[len(mid_head):len(r_mid) - len(mid_tail)]
        j = middle.find(_S_SYS)
        if j >= 0:
            mid_system = SystemShape(
                before=middle[:j], after=middle[j + len(_S_SYS):],
            )

    think_open: str | None = None
    think_close: str | None = None
    strips = False
    if think_delimiters is not None:
        think_open, think_close = think_delimiters
        try:
            rt = _render_probe(
                tokenizer,
                [
                    {"role": "user", "content": _S_U1},
                    {
                        "role": "assistant",
                        "content": f"{think_open}{_S_THINK}{think_close}{_S_A1}",
                    },
                    {"role": "user", "content": _S_U2},
                ],
                add_generation_prompt=True,
                **render_kwargs,
            )
            strips = _S_THINK not in rt
        except SceneGrammarError:
            # A template that chokes on embedded think markers loses the
            # thinking *feature*, not scene mode.
            think_open = think_close = None

    user = _wrapper_from_open(user_open, user_header, user_close)
    assistant = _wrapper_from_open(asst_open, asst_header, asst_close)
    closed_assistant_extra: str | None = None
    closed_assistant_every_turn = False
    if closed_extra is not None:
        rewrite = _recover_rewrite(
            tokenizer,
            TurnGrammar(
                model_type=model_type, prelude=prelude, user=user,
                assistant=assistant, system=system,
                system_fold_sep=system_fold_sep, gen_extra=gen_extra,
                gen_extra_thinking=gen_extra_thinking,
                content_trim=content_trim, last_assistant_special=True,
            ),
            closed_extra,
            render_kwargs,
            takes_thinking_kwarg=takes_thinking_kwarg,
        )
        if rewrite is not None:
            closed_assistant_extra, closed_assistant_every_turn = rewrite
    return TurnGrammar(
        model_type=model_type,
        prelude=prelude,
        user=user,
        assistant=assistant,
        system=system,
        system_fold_sep=system_fold_sep,
        gen_extra=gen_extra,
        gen_extra_thinking=gen_extra_thinking,
        think_open=think_open,
        think_close=think_close,
        strips_history_thinking=strips,
        content_trim=content_trim,
        system_trim=system_trim,
        last_assistant_special=last_assistant_special,
        closed_assistant_extra=closed_assistant_extra,
        closed_assistant_every_turn=closed_assistant_every_turn,
        mid_system=mid_system,
        specials=_grammar_specials(
            tokenizer,
            prelude,
            user.open_before, user.open_after, user.close,
            assistant.open_before, assistant.open_after, assistant.close,
            system.before if system is not None else None,
            system.after if system is not None else None,
            mid_system.before if mid_system is not None else None,
            mid_system.after if mid_system is not None else None,
            system_fold_sep, gen_extra, gen_extra_thinking,
            closed_assistant_extra,
            think_open, think_close,
        ),
    )


def _recover_rewrite(
    tokenizer: Any,
    grammar: TurnGrammar,
    extra: str,
    render_kwargs: dict[str, Any],
    *,
    takes_thinking_kwarg: bool,
) -> tuple[str, bool] | None:
    """Prove the core's model of the template's assistant rewrite.

    The model: a render whose messages end on an assistant turn, closed or
    with a generation prompt after, puts ``extra`` after the assistant open
    of the turns after its last user turn (only the final one, or every
    one), and their text loses its leading newlines; turns before the last
    user turn, and a scene with no user turn, are left alone.  Probe
    conversations rendered through the template, with and without a
    generation prompt, must match the stitcher under one of the two scopes,
    with the thinking switch off and on; ``None`` when neither does, and the
    shapes stay the template's.
    """
    a = {"role": "assistant", "content": _S_A1}
    probes: list[list[dict[str, str]]] = [
        [{"role": "user", "content": _S_U1}, {"role": "assistant", "content": f"\n\n{_S_A1}"}],
        [{"role": "user", "content": _S_U1}, a, {"role": "user", "content": _S_U2},
         {"role": "assistant", "content": _S_A2}],
        [{"role": "user", "content": _S_U1}, a, {"role": "assistant", "content": _S_A2}],
        [a],
    ]
    switches: list[dict[str, Any]] = [render_kwargs]
    if takes_thinking_kwarg:
        switches.append({**render_kwargs, "enable_thinking": True})
    for every_turn in (False, True):
        candidate = grammar.replace(
            closed_assistant_extra=extra, closed_assistant_every_turn=every_turn,
        )
        if all(
            _probe_matches(tokenizer, candidate, messages, kwargs, generation=generation)
            for messages in probes
            for kwargs in switches
            for generation in (False, True)
        ):
            return extra, every_turn
    return None


def _probe_matches(
    tokenizer: Any,
    grammar: TurnGrammar,
    messages: list[dict[str, str]],
    kwargs: dict[str, Any],
    *,
    generation: bool,
) -> bool:
    """Whether the stitcher renders a probe as the template does, closed or
    with an assistant generation prompt after (``generation``).

    A probe the template refuses (an alternation check, Qwen 3.5's "no user
    query") proves nothing either way.
    """
    try:
        expected = _render_probe(
            tokenizer, messages, add_generation_prompt=generation, **kwargs,
        )
    except SceneGrammarError:
        return True
    turns = [SceneTurn(seat=m["role"], text=m["content"]) for m in messages]
    got = grammar.render(
        turns,
        gen_seat="assistant" if generation else None,
        gen_thinking=bool(kwargs.get("enable_thinking", False)) and generation,
    )
    return got.text == expected


def validate_turn_grammar(
    grammar: TurnGrammar,
    tokenizer: Any,
    *,
    system: str = "Answer briefly.",
) -> None:
    """Round-trip check: the stitcher must reproduce the template's bytes.

    Stitches canonical strictly-alternating conversations (standard labels)
    and byte-compares against ``apply_chat_template`` — plain, with a
    generation prompt, and with a system prompt.  Raises
    :class:`SceneGrammarError` at the first divergence.  This is the
    load-bearing gate: a passing family's extraction renders are bit-identical
    through the stitcher (the baseline-match contract), and a template
    revision flips the family to the chat-template renders instead of
    corrupting silently.
    """
    messages = [
        {"role": "user", "content": "alpha beta"},
        {"role": "assistant", "content": "gamma delta"},
        {"role": "user", "content": "epsilon"},
    ]
    turns = [
        SceneTurn(seat=m["role"], text=m["content"]) for m in messages
    ]
    padded = [
        {"role": "user", "content": "  alpha beta  "},
        {"role": "assistant", "content": "  gamma  delta  "},
        {"role": "user", "content": "epsilon"},
    ]
    padded_turns = [
        SceneTurn(seat=m["role"], text=m["content"]) for m in padded
    ]
    cases: list[tuple[str, list[dict[str, str]], list[SceneTurn], str | None, Seat | None]] = [
        ("plain", messages, turns, None, None),
        ("generation prompt", messages, turns, None, "assistant"),
        # Whitespace-padded content — proves the trim probe's verdict, so a
        # template with a content transform the stitcher doesn't model can
        # never pass silently.
        ("padded content", padded, padded_turns, None, None),
    ]
    later = [
        {"role": "assistant", "content": "zeta"},
        {"role": "user", "content": "eta"},
        {"role": "assistant", "content": "  theta\n"},
    ]
    later_turns = [SceneTurn(seat=m["role"], text=m["content"]) for m in later]
    if not grammar.last_assistant_special or grammar.closed_assistant_extra is not None:
        # Renders ending on an assistant turn (the capture-row and replay
        # shape closed, a loom continuation open), with a turn before the
        # last user turn left alone — proves the last-assistant probe's
        # verdict and, on a family that rewrites the turn (Qwen), the
        # recovered rewrite.
        cases.append((
            "closed on assistant",
            messages[:2],
            turns[:2],
            None,
            None,
        ))
        cases.append((
            "closed on assistant after history",
            messages + later,
            turns + later_turns,
            None,
            None,
        ))
        # The same shapes with a generation prompt after: the template
        # rewrites from the messages alone, so a loom continuation after an
        # assistant turn renders what ``apply_chat_template`` does.
        cases.append((
            "generation prompt after assistant",
            messages[:2],
            turns[:2],
            None,
            "assistant",
        ))
        cases.append((
            "generation prompt after assistant after history",
            messages + later,
            turns + later_turns,
            None,
            "assistant",
        ))
    if grammar.mid_system is not None:
        mid = [
            {"role": "user", "content": "alpha beta"},
            {"role": "system", "content": "  iota  "},
            {"role": "user", "content": "kappa"},
        ]
        mid_turns = [SceneTurn(seat=m["role"], text=m["content"]) for m in mid]
        cases.append(("mid-conversation system turn", mid, mid_turns, None, None))
        cases.append((
            "mid-conversation system turn, generation prompt",
            mid, mid_turns, None, "assistant",
        ))
    if grammar.system_supported:
        cases.append((
            "system prompt",
            [{"role": "system", "content": system}] + messages,
            turns,
            system,
            None,
        ))
        cases.append((
            "padded system",
            [{"role": "system", "content": f"  {system}  "}] + padded,
            padded_turns,
            f"  {system}  ",
            None,
        ))
    takes_thinking_kwarg = takes_enable_thinking(tokenizer)
    render_kwargs: dict[str, Any] = (
        {"enable_thinking": False} if takes_thinking_kwarg else {}
    )
    for name, msgs, scene_turns, sys_prompt, gen_seat in cases:
        expected = _render_probe(
            tokenizer, msgs, add_generation_prompt=gen_seat is not None,
            **render_kwargs,
        )
        got = grammar.render(
            scene_turns, system=sys_prompt, gen_seat=gen_seat
        ).text
        if got != expected:
            div = next(
                (k for k, (a, b) in enumerate(zip(expected, got)) if a != b),
                min(len(expected), len(got)),
            )
            raise SceneGrammarError(
                f"round-trip validation failed ({name}) for model_type "
                f"{grammar.model_type!r} at byte {div}: template "
                f"{expected[div:div + 40]!r} vs stitched {got[div:div + 40]!r}"
            )
    # Thinking-mode generation prompt, when the template takes the kwarg
    # and the autopsy recovered the variant.
    if takes_thinking_kwarg and grammar.gen_extra_thinking is not None:
        expected = _render_probe(
            tokenizer, messages, add_generation_prompt=True,
            enable_thinking=True,
        )
        got = grammar.render(
            turns, gen_seat="assistant", gen_thinking=True
        ).text
        if got != expected:
            raise SceneGrammarError(
                f"round-trip validation failed (thinking generation prompt) "
                f"for model_type {grammar.model_type!r}: template "
                f"{expected[-60:]!r} vs stitched {got[-60:]!r}"
            )


# One autopsy per tokenizer, model type and template inputs: the session's
# renderer, fit capture and choice scoring all ask for the same grammar, and a
# tokenizer's entries die with it.
_GRAMMARS: weakref.WeakKeyDictionary[Any, dict[tuple[Any, ...], TurnGrammar | None]] = (
    weakref.WeakKeyDictionary()
)
_GRAMMARS_LOCK = threading.Lock()


def _grammar_key(tokenizer: Any, model_type: str, template: Any) -> tuple[Any, ...]:
    if isinstance(template, dict):
        template = tuple(sorted(template.items()))
    return (
        model_type,
        template,
        tuple(
            (name, tuple(value) if isinstance(value, list) else value)
            for name, value in sorted(getattr(tokenizer, "special_tokens_map", {}).items())
        ),
        len(getattr(tokenizer, "added_tokens_encoder", {})),
    )


def chat_grammar(tokenizer: Any, model_type: str | None) -> TurnGrammar | None:
    """The validated turn grammar of ``tokenizer``'s chat template, or ``None``.

    Runs :func:`extract_turn_grammar` (with Qwen's think pair when the
    template mentions ``<think>``) and :func:`validate_turn_grammar` once per
    tokenizer, model type and template inputs.  ``None`` means scene mode is
    unavailable (no chat template, no ``model_type``, a label-free family, a
    template shape that defeated the autopsy); the warning naming the reason
    is logged once, and rendering falls back to the chat template.
    """
    template = getattr(tokenizer, "chat_template", None)
    if not template or not model_type:
        return None
    key = _grammar_key(tokenizer, model_type, template)
    cache: dict[tuple[Any, ...], TurnGrammar | None] = {}
    try:
        with _GRAMMARS_LOCK:
            cache = _GRAMMARS.setdefault(tokenizer, cache)
            if key in cache:
                return cache[key]
    except TypeError:
        pass  # a tokenizer stand-in that cannot be weakly keyed: no cache
    think = ("<think>", "</think>") if "<think>" in template else None
    grammar: TurnGrammar | None = None
    try:
        grammar = extract_turn_grammar(tokenizer, model_type, think_delimiters=think)
        validate_turn_grammar(grammar, tokenizer)
    except SceneGrammarError as e:
        grammar = None
        _log.warning(
            "scene mode unavailable for this model (%s); "
            "rendering falls back to the chat template", e,
        )
    with _GRAMMARS_LOCK:
        cache[key] = grammar
    return grammar
