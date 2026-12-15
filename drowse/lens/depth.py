"""Which lens kind reads a place, by depth: S early, R late, both in a band.

The S lens (input Jacobians) is the faithful read of what a vector at a
shallow layer has *read*; the R lens (output Jacobians) of what a deep one
will make the model *say*.  Between them is a crossover band where both reads
show, weighted.  The band is a per-model prior (neuron-lens §6–7 put Qwen3-8B's S
reads through about L8 and R reads from about L4 on writes, L9 on reads); until
it is measured per model the default is 15–35% of depth.

Depth is ``layer / (n_layers − 1)``, the same normalized depth the lens
readout reports.  Below ``lo`` the weight is all S, above ``hi`` all R, and
linear in between, so ``w_S + w_R = 1`` at every layer.  drowse-core computes
the rule (``crates/drowse-core/src/reads/lens.rs``); this module keeps the
band as the hashable value the lens caches key on.
"""

from __future__ import annotations

from dataclasses import dataclass

from drowse import _core

DEFAULT_BAND_LO: float = _core.DEFAULT_BAND_LO
DEFAULT_BAND_HI: float = _core.DEFAULT_BAND_HI


@dataclass(frozen=True)
class LensBand:
    """The S→R crossover band as fractions of depth, ``0 ≤ lo ≤ hi ≤ 1``.

    ``lo == hi`` is a hard switch at that depth (S at or below it).
    """

    lo: float = DEFAULT_BAND_LO
    hi: float = DEFAULT_BAND_HI

    def __post_init__(self) -> None:
        _core.lens_band(float(self.lo), float(self.hi))


def layer_depth(layer: int, n_layers: int) -> float:
    """``layer / (n_layers − 1)``, 0 for a one-layer model."""
    return _core.layer_depth(int(layer), max(int(n_layers), 0))


def s_weights(
    layers: "list[int] | tuple[int, ...]", n_layers: int, band: LensBand | None = None,
) -> list[float]:
    """``w_S`` at each of ``layers``, normalized to sum 1 over them (all
    zeros when none has S weight): the ``slens/`` probe's layer weights."""
    band = LensBand() if band is None else band
    out = _core.lens_s_weights([int(layer) for layer in layers], int(n_layers), band.lo, band.hi)
    _shadow_check("s_weights", out, layers, n_layers, band)
    return out


def kind_weights(
    n_layers: int, band: LensBand | None = None,
) -> list[tuple[float, float]]:
    """``(w_S, w_R)`` for every layer ``0..n_layers−1``, each pair summing to 1."""
    band = LensBand() if band is None else band
    out = [tuple(pair) for pair in _core.lens_kind_weights(int(n_layers), band.lo, band.hi)]
    _shadow_check("kind_weights", out, n_layers, band)
    return out  # pyright: ignore[reportReturnType]


def _shadow_check(name: str, new: object, *args: object) -> None:
    from drowse._shadow import ENABLED

    if not ENABLED:
        return
    from drowse._shadow import record
    from drowse._shadow import reads as old_reads

    band = args[-1]
    assert isinstance(band, LensBand)
    old_band = old_reads.LensBand(band.lo, band.hi)
    old = getattr(old_reads, name)(*args[:-1], old_band)
    record(f"lens.{name}", list(old) == list(new), new=new, old=old)  # pyright: ignore[reportArgumentType]


__all__ = [
    "DEFAULT_BAND_HI",
    "DEFAULT_BAND_LO",
    "LensBand",
    "kind_weights",
    "layer_depth",
    "s_weights",
]
