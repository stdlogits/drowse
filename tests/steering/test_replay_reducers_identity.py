"""The Python binding still builds what ``tests/fixtures/replay_reducers.json`` pins.

Shared with ``crates/drowse-core-wasm/tests/replay_reducers.mjs`` so Python
(``drowse._core``) and WASM (``@stdlogits/drowse/core``) are pinned byte for
byte on head-gram packing, unsteered and steered activity wires, active masks
(including out-of-span silent frames), state decoding and refusals.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from drowse import _core
from tests.support import replay_identity

FIXTURE = json.loads(replay_identity.FIXTURE_PATH.read_text())
INPUTS = FIXTURE["inputs"]
EXPECTED = FIXTURE["outputs"]


def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value))


def test_replay_constants_match_fixture() -> None:
    assert _core.ACTIVITY_STATE_SLOT == EXPECTED["constants"]["ACTIVITY_STATE_SLOT"]
    assert _core.REPLAY_MAX_HEAD_DIM == EXPECTED["constants"]["REPLAY_MAX_HEAD_DIM"]


@pytest.mark.parametrize("spec", INPUTS["head_grams"], ids=lambda s: s["name"])
def test_head_gram_kernels_match_fixture(spec: dict[str, Any]) -> None:
    got = _plain(replay_identity.head_gram_output(spec))
    assert got == EXPECTED["head_grams"][spec["name"]]


def test_unsteered_activity_wire_and_decode_match_fixture() -> None:
    got = _plain(replay_identity.unsteered_output(INPUTS["unsteered"]))
    assert got == EXPECTED["unsteered"]


def test_steered_activity_wire_and_masks_match_fixture() -> None:
    got = _plain(replay_identity.steered_output(INPUTS["steered"]))
    assert got == EXPECTED["steered"]
    # Verify the out-of-span silent frame keeps replay reducers and gate reads active.
    replay_n = got["wire"]["replay_actions"]
    silent_mask = got["masks"][-1]
    assert silent_mask[:replay_n] == "1" * replay_n
    assert "0" in silent_mask[replay_n:]


@pytest.mark.parametrize("spec", INPUTS["errors"], ids=lambda s: s["name"])
def test_replay_refusals_match_fixture(spec: dict[str, Any]) -> None:
    got = replay_identity.error_output(spec, INPUTS["unsteered"])
    assert got == EXPECTED["errors"][spec["name"]]
