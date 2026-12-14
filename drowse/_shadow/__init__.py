"""Shadow mode for the drowse-core switch (temporary; deleted when stage 1 lands).

With ``DROWSE_CORE_SHADOW=1`` every function decorated :func:`shadowed` also
runs its pre-core Python implementation (``drowse/_shadow/legacy_*.py``) on
the same arguments and asserts that both return equal results, or raise the
same error class with the same text and column.  Without it the decorator
returns the function unchanged.
"""
from __future__ import annotations

import dataclasses
import functools
import importlib
import os
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

ENABLED = os.environ.get("DROWSE_CORE_SHADOW") == "1"

# ``DROWSE_CORE_SHADOW_LOG=<dir>``: each process writes how many calls it
# compared, per function, so a green run can show the shadow was exercised.
_counts: dict[str, int] = {}
_LOG = os.environ.get("DROWSE_CORE_SHADOW_LOG")
if ENABLED and _LOG:
    import atexit
    import json

    def _dump(log_dir: str = _LOG) -> None:
        with open(os.path.join(log_dir, f"{os.getpid()}.json"), "w") as f:
            json.dump(_counts, f)

    atexit.register(_dump)

F = TypeVar("F", bound=Callable[..., Any])


def _canon(x: Any) -> Any:
    """A comparable form that keeps what equality forgets: float signs,
    container types, key order, and which triggers are the preset objects."""
    from drowse.steering.triggers import Trigger

    if isinstance(x, Trigger):
        presets = (Trigger.BOTH, Trigger.GENERATED_ONLY, Trigger.PROMPT_ONLY,
                   Trigger.AFTER_THINKING, Trigger.THINKING_ONLY)
        return ("Trigger", repr(x), any(x is p for p in presets))
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return (type(x).__name__, x)
    if isinstance(x, int):
        return ("int", x)
    if isinstance(x, float):
        return ("float", repr(x))
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return (type(x).__name__, tuple(
            (f.name, _canon(getattr(x, f.name))) for f in dataclasses.fields(x)
        ))
    if isinstance(x, (list, tuple)):
        return (type(x).__name__, tuple(_canon(i) for i in x))
    if isinstance(x, Mapping):
        return ("map", tuple((_canon(k), _canon(v)) for k, v in x.items()))
    slots = getattr(type(x), "__slots__", None)
    if slots:
        return (type(x).__name__, tuple(_canon(getattr(x, s)) for s in slots))
    return ("other", repr(x))


def _error_form(e: BaseException) -> Any:
    return (type(e).__name__, str(e), getattr(e, "col", None), getattr(e, "offset", None))


def _known_difference(new: BaseException, old: BaseException) -> bool:
    """Deliberate changes: Python's ``int(inf)`` OverflowError is now the
    grammar's own error, and a merge refusing a trigger names its clause
    rather than the ``Trigger`` repr."""
    if isinstance(old, OverflowError):
        return True
    prefix = "merge expressions do not accept triggers (got @"
    return (
        type(new) is type(old)
        and str(new).startswith(prefix) and str(old).startswith(prefix)
    )


def _run(fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, BaseException | None]:
    try:
        return fn(*args, **kwargs), None
    except Exception as e:  # noqa: BLE001 — compared, then re-raised
        return None, e


def shadowed(legacy: str) -> Callable[[F], F]:
    """Compare the decorated function with ``drowse._shadow.<legacy>`` when enabled."""
    def wrap(fn: F) -> F:
        if not ENABLED:
            return fn
        module_name, attr = legacy.rsplit(".", 1)

        @functools.wraps(fn)
        def both(*args: Any, **kwargs: Any) -> Any:
            old_fn = getattr(importlib.import_module(f"drowse._shadow.{module_name}"), attr)
            new, new_err = _run(fn, args, kwargs)
            old, old_err = _run(old_fn, args, kwargs)
            name = f"{fn.__module__}.{fn.__qualname__}"
            _counts[name] = _counts.get(name, 0) + 1
            where = f"{name}{args!r}{kwargs!r}"
            if new_err is not None and old_err is not None and _known_difference(new_err, old_err):
                pass
            elif (new_err is None) != (old_err is None):
                raise AssertionError(
                    f"shadow mismatch in {where}: core "
                    f"{_error_form(new_err) if new_err else _canon(new)!r} vs Python "
                    f"{_error_form(old_err) if old_err else _canon(old)!r}"
                ) from (new_err or old_err)
            elif new_err is not None:
                assert old_err is not None
                if _error_form(new_err) != _error_form(old_err):
                    raise AssertionError(
                        f"shadow error mismatch in {where}: core {_error_form(new_err)!r} "
                        f"vs Python {_error_form(old_err)!r}"
                    ) from new_err
            elif _canon(new) != _canon(old):
                raise AssertionError(
                    f"shadow result mismatch in {where}: core {_canon(new)!r} vs Python {_canon(old)!r}"
                )
            if new_err is not None:
                raise new_err
            return new

        return both  # type: ignore[return-value]

    return wrap
