"""A fit's capture identity is drowse-core's, so every runtime computes the same one.

``tests/fixtures/capture_identity.json`` is shared with
``crates/drowse-core-wasm/tests/capture_identity.mjs``, which computes every
case through the browser binding; this side checks the Python binding
reproduces it and that each digest is the byte layout
``crates/drowse-core/src/capture.rs`` documents, recomputed here with
``hashlib`` and ``struct``. The rest checks the pipeline's use of it: a
capture names its model by the fingerprint alone (so a fit from another
runtime on the same model is current), and fits written as capture version
3, before the identity moved into drowse-core, still load, still count as
current for a refit, and still prove off-model.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import pytest
import torch

from drowse import _core
from drowse.base.paths import tensor_filename
from drowse.errors import ManifoldNotRegisteredError
from drowse.events import EventBus
from drowse.fit import pipeline
from drowse.fit.pipeline import ManifoldExtractionPipeline, prepare_manifold_capture_identity
from drowse.model.fingerprint import loaded_model_fingerprint
from drowse.session.registry import ArtifactRegistry, ModelBinding
from drowse.store.manifold_authoring import create_discover_manifold_folder
from drowse.store.manifold_folder import ManifoldFolder
from tests.support import capture_identity
from tests.support.capture import StubHandle, install_capture

FIXTURE = json.loads(capture_identity.FIXTURE_PATH.read_text())
RENDERS = {case["name"]: case for case in FIXTURE["renders"]}
_CORPORA = {
    "calm": ["calm statement 0", "calm statement 1"],
    "frantic": ["frantic statement 0", "frantic statement 1"],
}


# ---- the byte layout, from its definition ----------------------------------


def _u32(*values: int) -> bytes:
    return struct.pack(f"<{len(values)}I", *values)


def _spec_render(node_sizes: list[int], rows: list[list[Any]]) -> str:
    digest = hashlib.sha256(b"drowse.capture.render\0" + _u32(4, len(node_sizes), *node_sizes))
    for ids, pool in rows:
        digest.update(_u32(len(ids), *ids, pool))
    return digest.hexdigest()


def _spec_capture(render: str, fingerprint: str) -> str:
    encoded = fingerprint.encode("utf-8")
    return hashlib.sha256(
        b"drowse.capture\0" + _u32(4) + bytes.fromhex(render) + _u32(len(encoded)) + encoded,
    ).hexdigest()


def _spec_prompts(prompts: list[Any]) -> str:
    return hashlib.sha256(json.dumps(
        prompts, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def test_the_fixture_is_current() -> None:
    assert FIXTURE["capture_version"] == _core.CAPTURE_VERSION == pipeline.MANIFOLD_CAPTURE_VERSION == 4
    assert capture_identity.generate() == FIXTURE


@pytest.mark.parametrize("case", FIXTURE["renders"], ids=lambda case: case["name"])
def test_each_render_digest_is_the_documented_bytes(case: dict[str, Any]) -> None:
    rows = [(ids, pool) for ids, pool in case["rows"]]
    assert _core.capture_render_sha256(case["node_sizes"], rows) == case["capture_render_sha256"]
    assert _spec_render(case["node_sizes"], case["rows"]) == case["capture_render_sha256"]


@pytest.mark.parametrize("case", FIXTURE["captures"], ids=lambda c: f"{c['render']}-{c['model_fingerprint'][:8]}")
def test_each_capture_digest_is_the_documented_bytes(case: dict[str, Any]) -> None:
    render = RENDERS[case["render"]]["capture_render_sha256"]
    assert _core.capture_sha256(render, case["model_fingerprint"]) == case["capture_sha256"]
    assert _spec_capture(render, case["model_fingerprint"]) == case["capture_sha256"]


@pytest.mark.parametrize("case", FIXTURE["prompts"], ids=lambda case: case["name"])
def test_each_prompt_digest_is_pythons_json(case: dict[str, Any]) -> None:
    assert _core.baseline_prompts_sha256(case["prompts"]) == case["baseline_prompts_sha256"]
    assert _spec_prompts(case["prompts"]) == case["baseline_prompts_sha256"]


# ---- the pipeline ----------------------------------------------------------


class _OtherRuntime(torch.nn.Module):
    """A model under another class and config path, as another loader names it."""

    def __init__(self) -> None:
        super().__init__()
        self.config = type("Config", (), {"_name_or_path": "/elsewhere/model", "model_type": None})()


@pytest.fixture
def folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("DROWSE_HOME", str(tmp_path / "home"))
    install_capture(monkeypatch)
    return create_discover_manifold_folder(
        "local", "mood", "", fit_mode="pca", node_corpora=dict(_CORPORA),
    )


def test_a_capture_names_its_model_by_the_fingerprint_alone(folder: Path) -> None:
    """Two loads that name the model differently but agree on its fingerprint
    agree on the capture: the identity is the render and the fingerprint."""
    mf = ManifoldFolder.load(folder)
    one = StubHandle(model_id="stub-model")
    other = StubHandle(model_id="another/name")
    other.model = _OtherRuntime()
    a = prepare_manifold_capture_identity(one, mf, "f" * 64)
    b = prepare_manifold_capture_identity(other, mf, "f" * 64)
    assert a.capture_render_sha256 == b.capture_render_sha256
    assert a.capture_sha256 == b.capture_sha256 == _core.capture_sha256(
        a.capture_render_sha256, "f" * 64,
    )
    assert prepare_manifold_capture_identity(one, mf, "e" * 64).capture_sha256 != a.capture_sha256
    # Version 3 put the class and path in, so these two disagreed there.
    assert pipeline.legacy_capture_sha256(
        a.legacy_model_header, a.node_sizes, a.prepared_rows,
    ) != pipeline.legacy_capture_sha256(b.legacy_model_header, b.node_sizes, b.prepared_rows)


def test_version_3_digests_are_the_ones_drowse_6_1_4_wrote(folder: Path) -> None:
    """Pinned from 6.1.4's ``prepare_manifold_capture_identity`` on this input."""
    identity = prepare_manifold_capture_identity(StubHandle(), ManifoldFolder.load(folder), "f" * 64)
    assert identity.matches(
        3, "b1301c1273d0e52a9db0d3903c7c0289ae8cae68b82594092a7b86289796f663",
    )
    assert pipeline.legacy_capture_render_sha256(identity.node_sizes, identity.prepared_rows) == (
        "18ca474920f81e7765dfddb3791e7bfc163df4519cecc652f9c68a4b29f86bd8"
    )
    assert not identity.matches(4, identity.capture_sha256.replace("0", "1", 1))
    assert not identity.matches(None, identity.capture_sha256)
    assert not identity.matches(99, identity.capture_sha256)


class _Fitted:
    """A published fit of ``local/mood`` by ``handle``."""

    def __init__(self, handle: StubHandle, folder: Path) -> None:
        self.handle = handle
        self.folder = folder
        ManifoldExtractionPipeline(handle, EventBus()).fit(folder)
        self.sidecar_path = (folder / tensor_filename(handle.model_id)).with_suffix(".json")

    def identity(self, fingerprint: str) -> Any:
        return prepare_manifold_capture_identity(
            self.handle, ManifoldFolder.load(self.folder), fingerprint,
        )

    def sidecar(self) -> dict[str, Any]:
        return json.loads(self.sidecar_path.read_text())

    def rewrite(self, **fields: Any) -> None:
        self.sidecar_path.write_text(json.dumps({**self.sidecar(), **fields}))

    def load(self) -> Any:
        registry = ArtifactRegistry(ModelBinding(
            model=self.handle.model, tokenizer=self.handle.tokenizer,
            model_id=self.handle.model_id, device=torch.device("cpu"), dtype=torch.float32,
        ))
        return registry.ensure_manifold_loaded("local/mood")


@pytest.fixture
def fitted_v3(folder: Path) -> _Fitted:
    """A fit whose sidecar records its capture as drowse 6.1.4 did."""
    handle = StubHandle()
    fitted = _Fitted(handle, folder)
    identity = fitted.identity(loaded_model_fingerprint(handle.model, handle.model_id))
    assert fitted.sidecar()["capture_sha256"] == identity.capture_sha256
    fitted.rewrite(
        capture_version=3,
        capture_sha256=pipeline.legacy_capture_sha256(
            identity.legacy_model_header, identity.node_sizes, identity.prepared_rows,
        ),
        capture_render_sha256=pipeline.legacy_capture_render_sha256(
            identity.node_sizes, identity.prepared_rows,
        ),
    )
    return fitted


def test_a_version_3_fit_still_loads(fitted_v3: _Fitted) -> None:
    assert fitted_v3.load().node_labels == list(_CORPORA)


def test_a_version_3_fit_is_current_for_a_refit(fitted_v3: _Fitted) -> None:
    before = fitted_v3.sidecar_path.read_text()
    ManifoldExtractionPipeline(fitted_v3.handle, EventBus()).fit(fitted_v3.folder)
    assert fitted_v3.sidecar_path.read_text() == before


@pytest.mark.parametrize("fields", [
    {"capture_sha256": "0" * 64},
    {"capture_version": 4},
    {"capture_version": 2},
], ids=["tampered", "read-as-4", "unknown-version"])
def test_a_version_3_fit_that_does_not_match_is_refused(
    fitted_v3: _Fitted, fields: dict[str, Any],
) -> None:
    fitted_v3.rewrite(**fields)
    with pytest.raises(ManifoldNotRegisteredError, match="capture inputs changed"):
        fitted_v3.load()


def test_a_fit_another_runtime_recorded_loads(folder: Path) -> None:
    """A sidecar whose capture digests were computed from the render and the
    fingerprint alone, as the browser computes them, is current here."""
    fitted = _Fitted(StubHandle(), folder)
    fingerprint = fitted.sidecar()["model_fingerprint"]
    rows = [[ids[0].tolist(), pool] for ids, pool in fitted.identity(fingerprint).prepared_rows]
    render = _spec_render([len(r) for r in _CORPORA.values()], rows)
    fitted.rewrite(
        capture_version=4,
        capture_render_sha256=render,
        capture_sha256=_spec_capture(render, fingerprint),
    )
    assert fitted.load().node_labels == list(_CORPORA)
