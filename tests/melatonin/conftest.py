"""Live melatonin parity: shared checkpoints, sessions and models.

Every test under ``tests/melatonin/`` carries the ``melatonin`` marker and
skips when melatonin-py (``melatonin_native``) is not importable, so CI
(which deselects the marker) and the Linux pass never need a GPU. Run it on
a Mac with melatonin-py on the path::

    PYTHONPATH=~/Work/melatonin/python:~/Work/melatonin/python/build \\
        pytest -q -m melatonin -p no:xdist tests/melatonin

The checkpoints are the tiny families of :mod:`tests.support.tiny_models`
(``d = 32``, below melatonin's 256-wide workgroup) with a wider init
(``initializer_range = 0.2``) so greedy decoding has clear margins, plus a
``qwen3_moe`` (8 experts, top-2) and a ``gpt2`` (``Conv1D`` projections, a
fused ``c_attn``, learned positions) built on the qwen3 chat format. Sessions
and models are built once per test session.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.support.tiny_models import FAMILIES, ChatFamily, write_tiny_checkpoint

_HERE = Path(__file__).parent

#: Config overrides per parity family (on top of the family's own).
_MOE = {
    "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
    "decoder_sparse_step": 1, "norm_topk_prob": True,
}


#: Parity families that wear qwen3's chat format on another architecture.
_ON_QWEN3 = ("qwen3_moe", "gpt2")


def parity_family(name: str, **overrides: Any) -> ChatFamily:
    """A tiny chat family for live parity: ``qwen3``, ``gemma3_text``,
    ``qwen3_moe`` or ``gpt2`` (qwen3's chat format on the MoE and GPT-2
    architectures)."""
    base = FAMILIES["qwen3" if name in _ON_QWEN3 else name]
    config = {**base.config_overrides, "initializer_range": 0.2}
    if name == "qwen3_moe":
        config.update(_MOE)
    config.update(overrides)
    model_type = name if name in _ON_QWEN3 else base.model_type
    return dataclasses.replace(base, name=name, model_type=model_type, config_overrides=config)


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if _HERE in Path(str(item.path)).parents:
            item.add_marker(pytest.mark.melatonin)


@pytest.fixture(scope="session")
def melatonin() -> Any:
    pytest.importorskip("melatonin_native")
    import melatonin as module

    return module


@pytest.fixture(scope="session")
def parity_checkpoints(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("melatonin-parity")
    return {
        name: write_tiny_checkpoint(root / name, parity_family(name))
        for name in ("qwen3", "gemma3_text", "qwen3_moe", "gpt2")
    }


@pytest.fixture(scope="session")
def parity_rigs(
    melatonin: Any, parity_checkpoints: dict[str, Path],
) -> Iterator[dict[str, tuple[Any, Any]]]:
    """``{family: (DrowseSession, melatonin.Model)}`` on one checkpoint each,
    CPU fp32 for the torch side. The qwen3 session also carries the
    geometry the parity cases steer and gate on (see
    :func:`tests.melatonin.parity.fit_geometry`)."""
    from drowse.session.session import DrowseSession
    from tests.melatonin.parity import fit_geometry
    from tests.support.sessions import register_vectors

    rigs: dict[str, tuple[Any, Any]] = {}
    try:
        for name, path in parity_checkpoints.items():
            session = DrowseSession.from_pretrained(str(path), device="cpu", probes=[])
            rigs[name] = (session, melatonin.Model.load(str(path)))
            register_vectors(session, "a", "b", "c", "d")
        fit_geometry(rigs["qwen3"][0])
        yield rigs
    finally:
        for session, _model in rigs.values():
            session.close()
