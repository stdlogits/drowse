"""``scripts/migrate_unit_refs.py``: drowse 6.0-6.2's unit names rewritten
into the current form, which ``naming.parse_unit_ref`` reads."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from drowse.naming import HeadRef, parse_unit_ref


def _script() -> Any:
    path = Path(__file__).resolve().parents[2] / "scripts" / "migrate_unit_refs.py"
    spec = importlib.util.spec_from_file_location("migrate_unit_refs", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_old_form_becomes_a_unit_the_parser_reads() -> None:
    rewrite = _script().rewrite
    old = ("0.2 neuron/L8n344 + !head/l3H1 - 0.5 attn/L03a0165@when:query/L7q440 > 2 "
           "+ !expert/L5e12 + L9n4 + default/deceptive")
    new, count = rewrite(old)
    assert count == 6
    assert new == ("0.2 L8/mlp344 + !L3/Q1 - 0.5 L3/ov165@when:L7/qk440 > 2 "
                   "+ !L5/MLP12 + L9/mlp4 + default/deceptive")
    for name in ("L8/mlp344", "L3/Q1", "L3/ov165", "L7/qk440", "L5/MLP12", "L9/mlp4"):
        assert str(parse_unit_ref(name)) == name
    assert rewrite(new) == (new, 0), "a second run rewrites nothing"


def test_a_deltanet_layers_head_becomes_a_v_head_and_a_mismatch_stays() -> None:
    rewrite = _script().rewrite
    new, count = rewrite("!head/L20h17 + !head/L3h1 + neuron/L8h3", deltanet={20}.__contains__)
    assert (new, count) == ("!L20/V17 + !L3/Q1 + neuron/L8h3", 2)
    assert parse_unit_ref("L20/V17") == HeadRef(20, 17, deltanet=True)


def test_files_are_rewritten_in_place(tmp_path: Path) -> None:
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    (recipes / "r.json").write_text('{"steering": "0.2 neuron/L8n344"}')
    (tmp_path / "notes.bin").write_text("neuron/L8n344")
    script = _script()
    assert script.main(["--dry-run", str(tmp_path)]) == 0
    assert (recipes / "r.json").read_text() == '{"steering": "0.2 neuron/L8n344"}'
    assert script.main([str(tmp_path)]) == 0
    assert (recipes / "r.json").read_text() == '{"steering": "0.2 L8/mlp344"}'
    assert (tmp_path / "notes.bin").read_text() == "neuron/L8n344", "only text formats are walked"
