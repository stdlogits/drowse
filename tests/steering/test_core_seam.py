"""The Python side of the drowse-core seam: what crosses must come back as
Python itself would have written it.

drowse-core reimplements a few CPython behaviours the grammar's text depends
on (``%g``, ``repr`` of a float and of a str, ``str.isspace``); these check
them against the interpreter, and check that parsed triggers are the preset
objects the hooks compare by identity.
"""
from __future__ import annotations

import random

import pytest

from drowse.errors import SteeringExprError
from drowse.naming import UNIT_TYPES, parse_unit_ref
from drowse.steering.grammar import AblationTerm, format_expr, parse_expr
from drowse.steering.terms import Steering
from drowse.steering.triggers import ProbeGate, Trigger

_EDGE_FLOATS = [
    0.0, -0.0, 1.0, -1.0, 0.5, 0.1 + 0.2, 1e-4, 9.99999e-5, 1e-5, 123456.0,
    999999.5, 1234567.0, 1e16, 1e22, 2.5e-308, 5e-324, 1.7976931348623157e308,
    0.30000000000000004, 1 / 3, 2 / 3, 100.0, 1e100, 123.456789, 0.000123456789,
]


def _floats() -> list[float]:
    rng = random.Random(1234)
    out = list(_EDGE_FLOATS)
    for _ in range(400):
        out.append(rng.uniform(-10, 10) * 10.0 ** rng.randint(-12, 12))
    return out


def test_coefficients_render_as_percent_g() -> None:
    for x in _floats():
        assert format_expr(Steering({"x": x})) == f"{x:g} x"


def test_gate_thresholds_render_as_percent_g() -> None:
    for x in _floats():
        text = format_expr(Steering({"x": (0.5, Trigger.when("p", ">", x))}))
        assert text == f"0.5 x@when:p>{x:g}"


def test_trigger_reprs_in_errors_are_pythons() -> None:
    for x in _floats():
        gate = ProbeGate("p\u00e9'", "<=", x)
        trig = Trigger(prompt=False, first_n=2, after_n=3, gate=gate)
        with pytest.raises(SteeringExprError) as info:
            format_expr(Steering({"x": (0.5, trig)}))
        assert str(info.value) == (
            f"trigger {trig!r} has no steering-expression form; it is "
            f"programmatic-only and cannot be rendered to a string"
        )


@pytest.mark.parametrize("ch", [
    "\xe9", "\x00", "\x7f", "\u200b", "\xad", "\\", "\U0001f600", "\u0378",
    "\ud7ff", "\ufeff", "\U000e0001", "\U0002fa1e",
])
def test_unexpected_characters_render_as_python_repr(ch: str) -> None:
    with pytest.raises(SteeringExprError) as info:
        parse_expr(f"0.5 a + {ch}")
    assert str(info.value) == f"unexpected character {ch!r} (col 8)"
    assert info.value.col == 8


@pytest.mark.parametrize("space", ["\u2003", "\u3000", "\x1c", "\x85", "\u2028", "\xa0"])
def test_whitespace_is_str_isspace(space: str) -> None:
    assert space.isspace()
    with pytest.raises(SteeringExprError, match="empty steering expression"):
        parse_expr(space * 3)


@pytest.mark.parametrize(("name", "preset"), [
    ("both", "BOTH"), ("after", "AFTER_THINKING"), ("before", "PROMPT_ONLY"),
    ("prompt", "PROMPT_ONLY"), ("thinking", "THINKING_ONLY"),
    ("response", "GENERATED_ONLY"), ("generated", "GENERATED_ONLY"),
])
def test_parsed_presets_are_the_preset_objects(name: str, preset: str) -> None:
    term = parse_expr(f"!jlens/x@{name}").alphas["!jlens/x"]
    assert isinstance(term, AblationTerm)
    assert term.trigger is getattr(Trigger, preset)


def test_unit_letters_agree_with_the_core() -> None:
    for namespace, cls in UNIT_TYPES.items():
        unit = parse_unit_ref(namespace, f"l12{cls.letter.upper()}34")
        assert type(unit) is cls and str(unit) == f"L12{cls.letter}34"
        assert unit.qualified == f"{namespace}/L12{cls.letter}34"
