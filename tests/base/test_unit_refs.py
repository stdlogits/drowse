"""Unit references, named as neuron-lens.com addresses units: ``L8/mlp344``,
``L3/ov165``, ``L7/qk440``, ``L20/Q17`` / ``L21/V19`` and ``L24/MLP17``."""

from __future__ import annotations

import pytest

from drowse.errors import RequestError, UnitRefError
from drowse.naming import (
    RESERVED_NAMESPACES,
    UNIT_KINDS,
    ExpertRef,
    HeadRef,
    MlpNeuronRef,
    OvNeuronRef,
    QkNeuronRef,
    is_reserved_namespace,
    is_unit_namespace,
    parse_unit_ref,
)


@pytest.mark.parametrize("text,ref", [
    ("L8/mlp344", MlpNeuronRef(8, 344)),
    ("L08/mlp0344", MlpNeuronRef(8, 344)),
    ("L3/ov165", OvNeuronRef(3, 165)),
    ("L7/qk440", QkNeuronRef(7, 440)),
    ("L20/Q17", HeadRef(20, 17)),
    ("L21/V19", HeadRef(21, 19, deltanet=True)),
    ("L24/MLP17", ExpertRef(24, 17)),
])
def test_unit_names_parse_to_canonical_text(text: str, ref: object) -> None:
    """Leading zeros are dropped; ``str`` of the result is the canonical
    name, the unit's neuron-lens.com address."""
    parsed = parse_unit_ref(text)
    assert parsed == ref
    assert str(parsed) == text.replace("L08/mlp0344", "L8/mlp344")


@pytest.mark.parametrize("text", [
    "L8/Mlp344",         # the kind token's case is exact
    "L24/mlp17x",
    "L21/QK9",           # a QK head is no drowse unit
    "L8/q344",           # Q and K neurons are reserved, not built
    "l8/mlp344",
    "L8/mlp",
    "L8/344",
    "Lx/mlp344",
    "L-1/mlp3",
    " L8/mlp344",
    "L8/ mlp344",
    "",
    "L\u0668/mlp344",    # an Arabic-Indic eight: units are ASCII
    "L20/Q\uff11\uff17",  # fullwidth digits
    "mlp344",
    "neuron/L8n344",     # drowse 6.0-6.2's form (scripts/migrate_unit_refs.py)
    "jlens/L8",
])
def test_malformed_unit_names_raise_a_request_error(text: str) -> None:
    with pytest.raises(UnitRefError) as info:
        parse_unit_ref(text)
    assert isinstance(info.value, RequestError)
    assert info.value.user_message()[0] == 400


def test_range_is_not_checked_here() -> None:
    """Whether the layer and index exist, and a head's letter is its
    layer's, is a check against the model."""
    assert parse_unit_ref("L999/mlp123456") == MlpNeuronRef(999, 123456)
    assert parse_unit_ref("L0/V3") == HeadRef(0, 3, deltanet=True)


def test_refs_are_frozen_ordered_and_distinct_by_kind() -> None:
    assert sorted([MlpNeuronRef(2, 1), MlpNeuronRef(1, 5)]) == [MlpNeuronRef(1, 5), MlpNeuronRef(2, 1)]
    assert MlpNeuronRef(1, 2) != HeadRef(1, 2)
    assert MlpNeuronRef(1, 2) != OvNeuronRef(1, 2)
    assert HeadRef(1, 2) != HeadRef(1, 2, deltanet=True)
    assert len({MlpNeuronRef(1, 2), MlpNeuronRef(1, 2), HeadRef(1, 2), ExpertRef(1, 2)}) == 3
    with pytest.raises(AttributeError):
        MlpNeuronRef(1, 2).layer = 3  # type: ignore[misc]


def test_a_units_layer_is_a_reserved_namespace() -> None:
    assert UNIT_KINDS == {"mlp", "head", "ov", "qk", "expert"}
    assert RESERVED_NAMESPACES == {"jlens", "sae", "slens"}
    assert is_unit_namespace("L8") and is_unit_namespace("L0")
    assert not is_unit_namespace("l8") and not is_unit_namespace("L") and not is_unit_namespace("neuron")
    assert is_reserved_namespace("L12") and is_reserved_namespace("jlens")
    assert not is_reserved_namespace("neuron")
