"""Unit atoms in the grammar, named as neuron-lens.com addresses units: MLP
and OV neuron pushes (``L8/mlp344``, ``L3/ov165``), ``!<unit>`` ablations of
every kind, unit probes."""

from __future__ import annotations

import re
from typing import Any

import pytest

from drowse.naming import OvNeuronRef, ExpertRef, HeadRef, MlpNeuronRef, QkNeuronRef
from drowse.steering.grammar import (
    AblationTerm,
    SteeringExprError,
    UnitAblationTerm,
    format_expr,
    parse_expr,
    referenced_selectors,
)
from drowse.steering.triggers import Trigger


def test_a_neuron_push_is_a_plain_term_under_its_canonical_key() -> None:
    steering = parse_expr("0.2 L8/mlp344")
    assert dict(steering.alphas) == {"L8/mlp344": 0.2}
    assert format_expr(steering) == "0.2 L8/mlp344"
    negative = parse_expr("-0.3 L8/mlp344@response")
    assert dict(negative.alphas) == {"L8/mlp344": (-0.3, Trigger.GENERATED_ONLY)}


@pytest.mark.parametrize("text,unit,coeff", [
    ("!L8/mlp344", MlpNeuronRef(8, 344), 1.0),
    ("!L20/Q17", HeadRef(20, 17), 1.0),
    ("0.5 !L20/Q17", HeadRef(20, 17), 0.5),
    ("!L21/V19", HeadRef(21, 19, deltanet=True), 1.0),
    ("!L08/mlp0344", MlpNeuronRef(8, 344), 1.0),
    ("-!L1/mlp2", MlpNeuronRef(1, 2), -1.0),
    ("!L3/ov165", OvNeuronRef(3, 165), 1.0),
    ("0.5 !L7/qk440", QkNeuronRef(7, 440), 0.5),
    ("!L5/MLP12", ExpertRef(5, 12), 1.0),
])
def test_unit_ablation_is_its_own_term(text: str, unit: Any, coeff: float) -> None:
    (key, term), = parse_expr(text).alphas.items()
    assert key == f"!{str(unit)}"
    assert term == UnitAblationTerm(unit=unit, coeff=coeff, trigger=Trigger.BOTH)
    assert not isinstance(term, AblationTerm)


def test_an_attention_neuron_push_is_a_plain_term_under_its_canonical_key() -> None:
    steering = parse_expr("0.2 L3/ov165")
    assert dict(steering.alphas) == {"L3/ov165": 0.2}
    assert format_expr(steering) == "0.2 L3/ov165"


def test_repeated_unit_ablations_merge_and_conflicting_triggers_raise() -> None:
    merged = parse_expr("!L1/mlp2 + 0.5 !L1/mlp2")
    assert dict(merged.alphas) == {
        "!L1/mlp2": UnitAblationTerm(MlpNeuronRef(1, 2), 1.5, Trigger.BOTH),
    }
    with pytest.raises(SteeringExprError, match="conflicting triggers"):
        parse_expr("!L1/mlp2 + !L1/mlp2@response")


@pytest.mark.parametrize("text", [
    "0.2 L8/mlp344",
    "!L8/mlp344",
    "-!L20/Q17@after",
    "0.5 !L3/Q1@first:4",
    "0.3 honest + !L3/Q1 - 0.2 L2/mlp5@after",
    "x@when:L8/mlp344>2",
    "x@when:L20/Q17<=-0.5",
    "0.2 L8/mlp344@response&when:L2/Q1>0",
    "!L8/mlp344@when:L8/mlp344>1",
    "0.2 L3/ov165@when:L7/qk440>1",
    "!L21/V19@when:L21/V3>0",
    "!L5/MLP12@response&when:L3/ov165<0",
])
def test_unit_expressions_round_trip(text: str) -> None:
    steering = parse_expr(text)
    assert parse_expr(format_expr(steering)) == steering


def test_unit_probes_are_canonical_probe_names() -> None:
    (entry,) = parse_expr("x@when:L8/mlp344 > 2").alphas.values()
    assert isinstance(entry, tuple) and entry[1].gate is not None
    assert entry[1].gate.probe == "L8/mlp344"
    (entry,) = parse_expr("x@when:L20/Q17<0").alphas.values()
    assert isinstance(entry, tuple) and entry[1].gate is not None
    assert entry[1].gate.probe == "L20/Q17"
    for text, probe in [
        ("x@when:L3/ov165 > 2", "L3/ov165"),
        ("x@when:L7/qk440 > 2", "L7/qk440"),
        ("x@when:L5/MLP12 > 2", "L5/MLP12"),
    ]:
        (entry,) = parse_expr(text).alphas.values()
        assert isinstance(entry, tuple) and entry[1].gate is not None
        assert entry[1].gate.probe == probe


def test_referenced_selectors_carry_canonical_unit_names() -> None:
    assert referenced_selectors("0.2 L08/mlp0344 + !L1/Q2") == [
        ("L8", "mlp344", "raw"), ("L1", "Q2", "raw"),
    ]


@pytest.mark.parametrize("text,fragment,col", [
    ("0.5 L20/Q17", "a head has no single write direction; silence it with !L20/Q17", 4),
    ("L3/Q1@response", "silence it with !L3/Q1", 0),
    ("0.5 L21/V19", "a head has no single write direction; silence it with !L21/V19", 4),
    ("0.5 L5/MLP12", "an expert has no single write direction; silence it with !L5/MLP12", 4),
    ("0.5 L7/qk440", "writes its layer's recurrent state, not the residual", 4),
    ("0.2 L8/Mlp344", "'L8/Mlp344' names no unit; write L<layer>/", 7),
    ("!L3/n1", "'L3/n1' names no unit", 4),
    ("!L21/QK9", "'L21/QK9' names no unit", 5),
    ("L1/ov2~honest", "does not compose", 6),
    ("!L7/qk440{7}", "carries its own layer and takes no layer clause", 9),
    ("0.2 L8/8", "'L8/' takes a unit, e.g. 'L8/mlp344'", 7),
    ("L8/#3", "'L8/' takes a unit", 3),
    ("L8/mlp344.x", "takes no '.'", 9),
    ("!L8/mlp344~honest", "does not compose", 10),
    ("honest~L1/mlp2", "does not compose", 7),
    ("honest|L1/Q2", "does not compose", 7),
    ("L1/mlp2%x", "does not compose", 7),
    ("0.2 L8/mlp344{8}", "carries its own layer and takes no layer clause", 13),
    ("!L3/Q1{3}", "carries its own layer and takes no layer clause", 6),
    ("x@when:L8/x3>0", "'L8/x3' names no unit", 10),
    ("x@when:L8/Q3.y>0", "takes no '.'", 12),
    ("0.5 honest@when:L8/mlp344~x > 0.5", "takes no channel suffix ('~')", 25),
    ("x@when:L3/Q1~foo > 0.5", "takes no channel suffix ('~')", 12),
    ("x@when:L8/mlp344:fraction>0", "takes no channel suffix (':')", 16),
    ("x@when:L8/mlp344@x>0", "takes no channel suffix ('@')", 16),
    ("x@when:L3/Q1[0]>0", "takes no channel suffix ('[')", 12),
])
def test_malformed_unit_expressions_fail_with_a_column(text: str, fragment: str, col: int) -> None:
    with pytest.raises(SteeringExprError, match=re.escape(fragment)) as info:
        parse_expr(text)
    assert info.value.col == col


def test_a_neuron_push_steers_through_the_units_family(tiny_session: Any) -> None:
    # The full semantics are pinned in tests/units/test_unit_steering.py.
    with tiny_session.steering("0.2 L1/mlp3"):
        assert set(tiny_session._steering.hooks) == {1}
    assert "L1/mlp3" in tiny_session.profiles


@pytest.mark.parametrize("text", ["!L1/mlp3", "0.5 !L0/Q1@response"])
def test_a_unit_ablation_composes_to_a_unit_hook(tiny_session: Any, text: str) -> None:
    with tiny_session.steering(text):
        assert tiny_session._steering.unit_hooks
        assert not tiny_session._steering.hooks
