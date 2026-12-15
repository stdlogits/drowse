# pyright: basic
"""The pre-core host read algebra, verbatim (stage-4 shadow; deleted when the
stage lands): gate-key parsing and channel validation, the unit taps' reading
scales, the lens depth weights and the curved depth statistics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from drowse.errors import UnsupportedProbeChannelError
from drowse.readout.types import (
    Assignment, Axis, Distance, Fraction, GateRef, Membership,
)

DEFAULT_BAND_LO = 0.15
DEFAULT_BAND_HI = 0.35
SCALE_FLOOR_SHARE = 0.25


def parse_gate_ref(key: str) -> GateRef:
    """Parse a verbatim gate scalar key into its structured form.

    The inverse of the key family ``Monitor.flat_scalars`` emits.  Safe
    on namespaced (``ns/name``) and variant-suffixed (``name:role-x``)
    probe names: ``@`` and ``~`` cannot appear inside a probe name or a
    node label (``NAME_REGEX`` forbids both), and ``:`` is treated as a
    channel separator only for the two exact channel words.
    """
    if key.endswith("]"):
        head, bracket, idx = key[:-1].rpartition("[")
        if bracket and head and idx.isdigit():
            return GateRef(head, Axis(int(idx)))
    if key.endswith(":fraction"):
        return GateRef(key[: -len(":fraction")], Fraction())
    if key.endswith(":membership"):
        return GateRef(key[: -len(":membership")], Membership())
    for sep, ctor in (("@", Distance), ("~", Assignment)):
        if sep in key:
            head, _, label = key.partition(sep)
            if head and label:
                return GateRef(head, ctor(label))
    return GateRef(key, Axis(0))


def validate_gate_channels(
    ref: GateRef,
    allowed: tuple[type, ...],
    *,
    family: str,
) -> None:
    """Raise :class:`UnsupportedProbeChannelError` when ``ref.channel``
    is not one of ``allowed`` for this family.

    The runtime rule is unchanged for *supported* channels: a valid
    channel whose value is temporarily absent this step (prefill, capture
    not yet available) stays quietly inactive.  This guard rejects only
    configuration that can never fire.
    """
    if not isinstance(ref.channel, allowed):
        raise UnsupportedProbeChannelError(
            f"probe gate '{ref.scalar_key()}' references the "
            f"{ref.describe_channel()} channel, which a {family} probe "
            f"does not produce"
        )



def typical_scale(scale: torch.Tensor) -> torch.Tensor:
    """A layer's typical unit scale: the median of ``scale``'s positive
    entries (0-dim fp32; 0 when none is positive)."""
    flat = scale.reshape(-1).float()
    positive = flat[flat > 0]
    if positive.numel() == 0:
        return torch.zeros((), dtype=torch.float32)
    return positive.median()


def soft_scale(scale: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """``sqrt(s² + (c · m)²)``: a unit's own scale ``s`` blended with the floor
    ``c · m`` (``m`` the floor's base, :func:`reading_scales`; ``c`` =
    :data:`SCALE_FLOOR_SHARE`), the scale every ``activation_over_scale``
    divides by."""
    floor = SCALE_FLOOR_SHARE * base.float()
    return torch.sqrt(scale.float().pow(2) + floor.pow(2))


def reading_scales(
    neuron_top: Mapping[int, torch.Tensor],
    head_top: Mapping[int, torch.Tensor],
    *,
    source: str,
    detail: str,
    attn_top: Mapping[int, torch.Tensor] | None = None,
    expert_top: Mapping[int, torch.Tensor] | None = None,
) -> dict[int, dict[str, torch.Tensor]]:
    """The reading scales over per-layer ``act_top`` tables (``[2, d_ff]``
    per block for the neurons, ``[n_heads]`` for the heads, ``[2, width]``
    for a gated layer's attention neurons, ``[n_experts]`` for a sparse
    layer's experts; a layer absent from ``attn_top`` / ``expert_top`` has
    none).

    The floor's base ``m`` per layer and kind: over the catalog, the layer's
    :func:`typical_scale`; over the neutral statistics, the larger of the
    layer's and the model's (every layer's units of that kind together), so a
    layer whose neutral statistics collapsed still reads against a floor.
    """
    layers = sorted(int(layer) for layer in neuron_top)
    tables = {
        "neuron": {L: neuron_top[L].float() for L in layers},
        "head": {L: head_top[L].float() for L in layers},
        "attn": {L: (attn_top or {}).get(L, torch.zeros(2, 0)).float() for L in layers},
        "expert": {L: (expert_top or {}).get(L, torch.zeros(0)).float() for L in layers},
    }
    zero = torch.zeros((), dtype=torch.float32)
    model_base = {kind: zero for kind in tables}
    if source == "neutral":
        for kind, per_layer in tables.items():
            flat = [t.reshape(-1) for t in per_layer.values()]
            model_base[kind] = typical_scale(torch.cat(flat)) if flat else zero
    out: dict[int, dict[str, torch.Tensor]] = {}
    for L in layers:
        out[L] = {
            kind: soft_scale(per_layer[L], torch.maximum(typical_scale(per_layer[L]), model_base[kind]))
            for kind, per_layer in tables.items()
        }
    return out


@dataclass(frozen=True)
class LensBand:
    """The S→R crossover band as fractions of depth, ``0 ≤ lo ≤ hi ≤ 1``.

    ``lo == hi`` is a hard switch at that depth (S at or below it).
    """

    lo: float = DEFAULT_BAND_LO
    hi: float = DEFAULT_BAND_HI

    def __post_init__(self) -> None:
        if not 0.0 <= self.lo <= self.hi <= 1.0:
            raise ValueError(
                f"a lens band needs 0 <= lo <= hi <= 1, got ({self.lo}, {self.hi})"
            )

    def s_weight(self, depth: float) -> float:
        """``w_S`` at normalized ``depth``; ``w_R = 1 − w_S``."""
        if depth <= self.lo:
            return 1.0
        if depth >= self.hi:
            return 0.0
        return (self.hi - depth) / (self.hi - self.lo)


def layer_depth(layer: int, n_layers: int) -> float:
    """``layer / (n_layers − 1)``, 0 for a one-layer model."""
    return 0.0 if n_layers <= 1 else int(layer) / (int(n_layers) - 1)


def s_weights(
    layers: "list[int] | tuple[int, ...]", n_layers: int, band: LensBand | None = None,
) -> list[float]:
    """``w_S`` at each of ``layers``, normalized to sum 1 over them (all
    zeros when none has S weight): the ``slens/`` probe's layer weights."""
    table = kind_weights(n_layers, band)
    raw = [table[int(layer)][0] for layer in layers]
    total = sum(raw)
    return [w / total for w in raw] if total > 0 else [0.0] * len(raw)


def kind_weights(
    n_layers: int, band: LensBand | None = None,
) -> list[tuple[float, float]]:
    """``(w_S, w_R)`` for every layer ``0..n_layers−1``, each pair summing to 1."""
    if n_layers < 1:
        raise ValueError(f"n_layers must be at least 1, got {n_layers}")
    band = LensBand() if band is None else band
    out: list[tuple[float, float]] = []
    for layer in range(n_layers):
        w_s = band.s_weight(layer_depth(layer, n_layers))
        out.append((w_s, 1.0 - w_s))
    return out



def _depth_stats(
    coords_per_layer: dict[int, tuple[float, ...]],
    weights: dict[int, float],
    denom: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Per-axis depth center of mass (+ std) of a per-layer coordinate trace.

    Mass per (layer, axis) is ``weight_L · |coord_L[axis]|`` — where in depth
    the probe's signal actually reads, weighted the same way the cross-layer
    aggregate coordinate is (the Mahalanobis share).  Depths are
    ``layer / denom`` (``denom = n_layers − 1``), so 0 = first block, 1 =
    last.  Empty tuples when the trace is empty or ``denom`` unset; a
    zero-mass axis (activation at neutral) reports ``(0.0, 0.0)``.  The flat
    roster computes the same statistic on device
    (:meth:`_FlatEngine.depth_moments`); this host form serves curved probes.
    """
    if not coords_per_layer or denom <= 0.0:
        return (), ()
    n_dim = max(len(c) for c in coords_per_layer.values())
    coms: list[float] = []
    spreads: list[float] = []
    for axis in range(n_dim):
        total = 0.0
        first_moment = 0.0
        for layer, coords in coords_per_layer.items():
            if axis >= len(coords):
                continue
            m = weights.get(layer, 0.0) * abs(coords[axis])
            total += m
            first_moment += m * (layer / denom)
        if total <= 1e-12:
            coms.append(0.0)
            spreads.append(0.0)
            continue
        com = first_moment / total
        var = 0.0
        for layer, coords in coords_per_layer.items():
            if axis >= len(coords):
                continue
            m = weights.get(layer, 0.0) * abs(coords[axis])
            var += m * ((layer / denom) - com) ** 2
        coms.append(com)
        spreads.append(max(var / total, 0.0) ** 0.5)
    return tuple(coms), tuple(spreads)
