"""Spy on drowse-core's geometry stage from a fit test.

The fit pipeline calls ``drowse._core.fit_geometry`` by module attribute, so
wrapping that attribute sees every geometry request (its knobs, the ``dls``
gate, the means) and can rewrite the result before the pipeline assembles
the manifold — the seam tests use where they once patched a Python stage.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest


def spy_core_fit(
    monkeypatch: pytest.MonkeyPatch,
    *,
    before: Callable[[dict[str, Any]], None] | None = None,
    after: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Run ``before(request)`` ahead of the real fit and ``after(result)`` on it."""
    from drowse import _core

    real = _core.fit_geometry

    def wrapped(request: Any, whitener: Any, rows: Any = None, progress: Any = None) -> Any:
        if before is not None:
            before(request)
        out = real(request, whitener, rows=rows, progress=progress)
        if after is not None:
            after(out)
        return out

    monkeypatch.setattr(_core, "fit_geometry", wrapped)


def keep_first_layer(result: dict[str, Any]) -> None:
    """An ``after`` hook that keeps only the lowest fitted layer, as a DLS
    pass that dropped every other layer would."""
    from drowse.geometry.coreconv import manifold_from_core, manifold_to_core

    manifold = manifold_from_core(result["manifold"])
    first = min(manifold.layers)
    manifold.layers = {first: manifold.layers[first]}
    manifold.mahalanobis_share = {first: manifold.mahalanobis_share[first]}
    manifold.origin = {k: v for k, v in manifold.origin.items() if k == first}
    result["manifold"] = manifold_to_core(manifold)


__all__ = ["keep_first_layer", "spy_core_fit"]
