"""Shadow mode (stage 4): the pre-core read algebra run beside drowse-core.

With ``DROWSE_CORE_SHADOW=1`` every switched read function also runs its old
Python implementation, kept verbatim in this package, and compares the two:
gate-key parsing and channel validation, a probe's attach factors and
inspector payload, the unit taps' reading scales, the lens depth weights and
the curved depth statistics.  Every live reading the torch Monitor scores is
also read on the host by drowse-core (``GeometryProbe.read``) and compared:
the census doubles as the engines' conformance check.  Results go to the
JSON-lines file ``DROWSE_CORE_SHADOW_LOG`` when set (one record per
comparison); without it a mismatch raises :class:`ShadowMismatch`.  With the
variable unset nothing here runs.

Tolerances: decisions (labels, rankings, candidate order, errors) match
exactly; values compare at ``rtol 1e-3`` of their own scale (the old path is
fp32 on systems conditioned to ~1e3, core computes in f64 and stores fp32);
principal axes compare up to sign.  Deleted with the old path once the
census is clean.
"""
# pyright: basic
from __future__ import annotations

import json
import math
import os
from typing import Any

import torch

ENABLED = os.environ.get("DROWSE_CORE_SHADOW") == "1"
_LOG = os.environ.get("DROWSE_CORE_SHADOW_LOG")

RTOL = 1e-3


class ShadowMismatch(AssertionError):
    """The old path and drowse-core disagree beyond the stated tolerance."""


def record(site: str, ok: bool, **detail: Any) -> None:
    """Log one comparison (or raise on a mismatch when no log is set)."""
    if _LOG:
        line = {
            "site": site, "ok": bool(ok),
            "test": os.environ.get("PYTEST_CURRENT_TEST", ""),
            **{k: _jsonable(v) for k, v in detail.items()},
        }
        with open(_LOG, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")
        return
    if not ok:
        raise ShadowMismatch(f"{site}: {detail}")


def _jsonable(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return repr(value)


def rel(new: Any, old: Any) -> float:
    """``‖new − old‖ / max(‖old‖, ‖new‖, 1e-12)`` in f64 (inf on a shape
    mismatch)."""
    a = torch.as_tensor(new).detach().double().cpu()
    b = torch.as_tensor(old).detach().double().cpu()
    if a.shape != b.shape:
        return math.inf
    scale = max(float(b.norm()), float(a.norm()), 1e-12)
    return float((a - b).norm()) / scale


def close(new: Any, old: Any, rtol: float = RTOL) -> bool:
    return rel(new, old) <= rtol
