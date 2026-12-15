from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from drowse.readout.types import Axis, Distance, Fraction, Membership, parse_gate_ref
from drowse.readout.monitor_attach import (
    DEFAULT_NEAREST_TOP_N,
    AttachedManifoldProbe,
    _FactorStack,
    _attach_manifold_probe,
)
from drowse.readout.monitor_flat import _FlatEngine, _last_row, stack_hidden
from drowse.readout.types import ProbeReading

if TYPE_CHECKING:
    from collections.abc import Mapping

    from drowse.geometry.manifold import Manifold

#: Tokens per batched chunk of the FULL-mode coordinate stream — bounds the
#: ``(n_layers, T, D)`` working set on long generations.
_STREAM_CHUNK = 64


def _empty_reading() -> ProbeReading:
    return ProbeReading(fraction=0.0, nearest=[], coords=())


def _host_rows(
    probe: AttachedManifoldProbe, hidden: "Mapping[int, torch.Tensor]",
) -> dict[int, np.ndarray]:
    """The probe's layers among ``hidden`` as fp32 host rows, one transfer.

    A ``[T, D]`` stack reads its last row.  The rows go to drowse-core as
    fp32, as the browser hands it a melatonin readback, so both editions'
    curved reads see the same bytes.
    """
    layers = [layer for layer in probe.core.layers if layer in hidden]
    if not layers:
        return {}
    block = torch.stack(
        [_last_row(hidden[layer]).to(torch.float32) for layer in layers],
    ).cpu().numpy()
    return {layer: block[i] for i, layer in enumerate(layers)}


def _ranked(values: torch.Tensor, k: int, *, largest: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's ``k`` best entries and their indices, ties in index order:
    drowse-core's ``rank_nearest`` / ``rank_largest``.

    The rows are the flat engine's ``(P, Kmax)`` candidate grid, each probe's
    candidates first and its padding (``+inf`` distance, zero probability)
    after them, so a tie never ranks padding ahead of a candidate.
    ``torch.topk`` promises no order among ties: on CUDA, where a far state's
    assignment probabilities underflow to exactly 0, it returned padding
    slots, indices past the probe's labels.
    """
    values, indices = torch.sort(values, dim=1, descending=largest, stable=True)
    return values[:, :k], indices[:, :k]


def _core_reading(read: dict[str, Any], *, subspace: bool) -> ProbeReading:
    """drowse-core's reading (``GeometryProbe.read``) as a :class:`ProbeReading`."""
    reading = ProbeReading(
        fraction=float(read["fraction"]),
        nearest=[(str(label), float(d)) for label, d in read["nearest"]],
        coords=tuple(float(c) for c in read["coords"] or ()),
        residual=float(read["residual"]),
        fraction_per_layer={int(k): float(v) for k, v in read["fraction_per_layer"].items()},
        coords_per_layer={
            int(k): tuple(float(c) for c in v) for k, v in read["coords_per_layer"].items()
        },
        residual_per_layer={int(k): float(v) for k, v in read["residual_per_layer"].items()},
        assignment=[(str(label), float(p)) for label, p in read["assignment"]],
        membership=float(read["membership"]),
        depth_com=tuple(float(v) for v in read["depth_com"]),
        depth_spread=tuple(float(v) for v in read["depth_spread"]),
    )
    if subspace:
        reading.subspace_coords_per_layer = {
            int(k): tuple(float(c) for c in v)
            for k, v in read["subspace_coords_per_layer"].items()
        }
    return reading


@dataclass(frozen=True, slots=True)
class _ProbeGateScalarPlan:
    """Attach/generation-stable parse of the scalar channels a gate consumes."""

    probe_name: str
    coord_axes: tuple[tuple[int, str], ...] = ()
    fraction_key: str | None = None
    membership_key: str | None = None
    dist_requests: tuple[tuple[str, int], ...] = ()
    assign_requests: tuple[tuple[str, int], ...] = ()


@dataclass(eq=False)
class _GatePlan:
    """A generation's monitor gate plan: per-probe channel parses.

    Flat probes are scored together through a :class:`_FlatEngine` over just
    the gated flat probes (one batched pass, one gather, one transfer); curved
    probes through the need-masked per-probe read.  ``_gather`` caches the
    flat gather layout against the engine it was derived for.
    """

    items: tuple[_ProbeGateScalarPlan, ...]
    flat_names: frozenset[str]
    _gather: "tuple[_FlatEngine, torch.Tensor, list[tuple[int, str, str, int]], bool, bool] | None" = field(
        default=None, repr=False,
    )

    def __bool__(self) -> bool:
        return bool(self.items)


class Monitor:
    """Reads probes as whitened subspace coordinates — flat and curved alike.

    Each probe is a :class:`~drowse.geometry.manifold.Manifold`; every read —
    live per token (gate / stream) and the end-of-generation aggregate —
    produces one full :class:`ProbeReading` (``coords`` + ``fraction`` +
    ``nearest`` + ``residual`` + assignment / membership, their per-layer
    traces and depth statistics).  A flat (affine) probe recovers ``coords``
    through its affine reduced→domain map (``residual`` 0); a curved probe
    through the foot solve.

    Execution: the flat roster reads on the device — one stacked ``Σ⁻¹h``
    apply per read covers every flat layer (:class:`_FactorStack`, the single
    device copy of the whitener's factors), then one batched pass
    (:class:`~drowse.readout.monitor_flat._FlatEngine`) and one host
    transfer.  A curved probe reads on the host through drowse-core
    (:meth:`drowse._core.GeometryProbe.read`), the read drowse.ai runs on a
    melatonin readback: its rows go over as fp32 and every foot is solved
    cold, from the nearest nodes, so a reading depends only on its state.

    Coordinates are **domain-frame**: each layer's reduced coordinate is
    mapped into the shared domain *before* share-averaging, because raw
    per-layer coords live in per-layer ``‖δ_L‖`` units.  At rank-1 this is
    the pole-normalized coordinate (``1.0`` at the positive node).

    The Mahalanobis whitener is mandatory and covers every probed layer;
    there is no Euclidean readout (on real LMs the Euclidean metric is
    rogue-dominated — a wrong answer, not a degraded one).
    """

    def __init__(self, probe_manifolds: dict[str, "Manifold"] | None = None,
                 whitener: Any = None,
                 n_layers: int | None = None):
        """
        probe_manifolds: probe name → :class:`Manifold` to attach at once.
        whitener: the :class:`~drowse.geometry.whitener.LayerWhitener`;
            mandatory at attach (covers every probed layer or raise).
        n_layers: the model's block count — the depth axis for the
            ``depth_com``/``depth_spread`` statistics (``None`` leaves them
            empty).
        """
        self._probes: dict[str, AttachedManifoldProbe] = {}
        self._whitener: Any = whitener
        self._n_layers: int | None = n_layers
        self._depth_denom: float = (
            float(n_layers - 1) if n_layers is not None and n_layers > 1 else 0.0
        )
        # Device → the factor stack every read and attach on that device uses.
        self._stacks: dict[torch.device, _FactorStack] = {}
        # Per-device read state, rebuilt lazily after any roster change: the
        # stack covering the whole roster, and flat engines keyed by the probe
        # subset they read (``None`` = the full flat roster).
        self._read_stacks: dict[torch.device, _FactorStack] = {}
        self._engines: dict[
            tuple[torch.device, frozenset[str] | None], _FlatEngine | None
        ] = {}

        # Probe-inspector trail: stamp each reading's per-layer whitened query
        # coords (``subspace_coords_per_layer``) — on only while a client asks.
        self._emit_subspace_coords: bool = False

        if probe_manifolds:
            for _name, _m in probe_manifolds.items():
                self.add_probe(_name, _m)

    @property
    def probe_names(self) -> list[str]:
        """Probe names in insertion order."""
        return list(self._probes.keys())

    @property
    def manifolds(self) -> dict[str, "Manifold"]:
        """Attached probe manifolds: name -> :class:`Manifold`."""
        return {n: p.manifold for n, p in self._probes.items()}

    def probe_layers(self, names: set[str] | None = None) -> set[int]:
        """Union of fit-layer indices across attached probes (or ``names``)."""
        out: set[int] = set()
        probes = (
            (p for n, p in self._probes.items() if n in names)
            if names is not None else self._probes.values()
        )
        for probe in probes:
            out.update(probe.manifold.layers.keys())
        return out

    @property
    def whitener(self) -> Any:
        """The wired :class:`LayerWhitener` (required for reads)."""
        return self._whitener

    def set_whitener(self, whitener: Any) -> None:
        """Wire (or clear) the Mahalanobis whitener.

        Every attached probe is re-attached under the new whitener — its
        whitened factors, soft-assignment bandwidths and label scale all
        derive from the metric — atomically: if the new whitener cannot carry
        the roster (e.g. it misses a probed layer), the Monitor keeps the old
        whitener and roster and the error propagates.  Same-instance re-wiring
        is a no-op.
        """
        if whitener is self._whitener:
            return
        old = (self._whitener, self._stacks, self._probes)
        self._whitener = whitener
        self._stacks = {}
        self._invalidate()
        try:
            self._probes = {
                name: _attach_manifold_probe(
                    name, probe.manifold, top_n=probe.top_n, whitener=whitener,
                )
                for name, probe in self._probes.items()
            }
        except Exception:
            self._whitener, self._stacks, self._probes = old
            self._invalidate()
            raise

    def set_subspace_coords(self, flag: bool) -> None:
        """Enable/disable the probe-inspector per-layer whitened-coords trail."""
        self._emit_subspace_coords = bool(flag)

    @contextmanager
    def subspace_coords_emitted(self) -> Iterator[None]:
        """Every reading inside carries its per-layer whitened coordinates
        (``subspace_coords_per_layer``, the probe plot's frame), the live
        trail's flag restored after: a token replay places its token in the
        fit's geometry whether or not a generation asked for the trail."""
        emit = self._emit_subspace_coords
        self._emit_subspace_coords = True
        try:
            yield
        finally:
            self._emit_subspace_coords = emit

    # ------------------------------------------------------------ factors

    def _stack_for(
        self, device: torch.device, layers: "list[int] | set[int]",
    ) -> _FactorStack:
        """The factor stack on ``device``, grown to cover ``layers``."""
        stack = self._stacks.get(device)
        if stack is None:
            stack = _FactorStack.build(self._whitener, sorted(set(layers)), device)
        else:
            grown = stack.grown(self._whitener, layers)
            if grown is stack:
                return stack
            stack = grown
        self._stacks[device] = stack
        self._invalidate()
        return stack

    def _invalidate(self) -> None:
        """Drop the per-device read state (rebuilt lazily on the next read)."""
        self._read_stacks = {}
        self._engines = {}

    def _read_stack(self, device: torch.device) -> _FactorStack:
        """The factor stack the flat roster reads (curved probes read on the
        host and need no device factors)."""
        stack = self._read_stacks.get(device)
        if stack is None:
            flat = {n for n, p in self._probes.items() if p.is_affine}
            stack = self._stack_for(device, self.probe_layers(flat))
            self._read_stacks[device] = stack
        return stack

    def _engine(
        self, device: torch.device, names: frozenset[str] | None = None,
    ) -> _FlatEngine | None:
        """The batched engine over the flat probes in ``names`` (all if None)."""
        key = (device, names)
        if key in self._engines:
            return self._engines[key]
        probes = [
            p for n, p in self._probes.items()
            if p.is_affine and (names is None or n in names)
        ]
        engine = (
            _FlatEngine(probes, self._read_stack(device), depth_denom=self._depth_denom)
            if probes else None
        )
        self._engines[key] = engine
        return engine

    # -------------------------------------------------------------- reads

    def _score_full(
        self, hidden_per_layer: dict[int, torch.Tensor],
        *, coords_only: bool = False,
    ) -> dict[str, ProbeReading]:
        """Full readings for every attached probe at one state.

        ``coords_only`` returns the lean reading (``coords`` + ``fraction``;
        no nearest / assignment / residual / membership / traces) for the
        axis-0 live consumers; the full aggregate is re-scored at finalize.
        """
        if not hidden_per_layer or not self._probes:
            return {}
        device = next(iter(hidden_per_layer.values())).device
        out: dict[str, ProbeReading] = {}
        engine = self._engine(device)
        if engine is not None:
            H, present = stack_hidden(engine.stack, hidden_per_layer)
            sih = engine.stack.apply_stack(H)
            out.update(self._flat_readings(engine, H, present, sih, coords_only))
        for name, probe in self._probes.items():
            if name not in out:
                out[name] = self._curved_reading(
                    probe, hidden_per_layer, coords_only=coords_only,
                )
        return {name: out[name] for name in self._probes}

    def _flat_readings(
        self,
        engine: _FlatEngine,
        H: torch.Tensor,
        present: frozenset[int],
        sih: torch.Tensor,
        coords_only: bool,
    ) -> dict[str, ProbeReading]:
        """The flat roster's readings from one batched pass + one transfer."""
        P = engine.P
        nd_total = engine.nd_total
        if coords_only:
            r = engine.read(H, present, sih=sih)
            blob = torch.cat(
                [r.frac.reshape(-1), r.coords.reshape(-1)],
            ).detach().cpu().tolist()
            out: dict[str, ProbeReading] = {}
            for pi, name in enumerate(engine.names):
                if present.isdisjoint(engine.probe_layers[pi]):
                    out[name] = _empty_reading()
                    continue
                g = P + engine.nd_off[pi]
                out[name] = ProbeReading(
                    fraction=blob[pi],
                    nearest=[],
                    coords=tuple(blob[g:g + engine.nd_list[pi]]),
                    residual=0.0,
                    assignment=[],
                    membership=1.0,
                )
            return out

        subspace = self._emit_subspace_coords
        r = engine.read(
            H, present, sih=sih, dist=True, traces=True, subspace=subspace,
        )
        assert r.dist is not None and r.frac_seg is not None
        assert r.coords_seg is not None
        tw = engine.topk_width
        if tw:
            nd_sorted, ni_sorted = _ranked(r.dist, tw, largest=False)
            # Rank by raw whitened distance (``nearest`` stays literally
            # nearest), report in units of the probe's label spacing.
            nd_sorted = nd_sorted / engine.label_scale
        else:
            nd_sorted = r.dist.new_zeros((P, 0))
            ni_sorted = torch.zeros((P, 0), device=r.dist.device, dtype=torch.long)
        if tw and engine.band_any:
            ap_sorted, ai_sorted = _ranked(engine.assignment_probs(r.dist), tw, largest=True)
        else:
            ap_sorted = r.dist.new_zeros((P, tw))
            ai_sorted = torch.zeros((P, tw), device=r.dist.device, dtype=torch.long)
        parts = [
            r.frac.reshape(-1), r.coords.reshape(-1),
            nd_sorted.reshape(-1), ni_sorted.to(torch.float32).reshape(-1),
            ap_sorted.reshape(-1), ai_sorted.to(torch.float32).reshape(-1),
        ]
        with_depth = self._depth_denom > 0.0
        if with_depth:
            com, spread = engine.depth_moments(r.coords_seg, r.pres_el)
            parts += [com, spread]
        parts += [r.frac_seg.reshape(-1), r.coords_seg.reshape(-1)]
        if subspace:
            assert r.cq_seg is not None
            parts.append(r.cq_seg.reshape(-1))
        blob = torch.cat(parts).detach().cpu().tolist()

        o_frac, o_coords = 0, P
        o_nd = o_coords + nd_total
        o_ni = o_nd + P * tw
        o_ap = o_ni + P * tw
        o_ai = o_ap + P * tw
        o_com = o_ai + P * tw
        o_spread = o_com + (nd_total if with_depth else 0)
        o_fseg = o_spread + (nd_total if with_depth else 0)
        o_cseg = o_fseg + engine.S
        o_cq = o_cseg + int(r.coords_seg.shape[0])
        out = {}
        for pi, name in enumerate(engine.names):
            segs = [seg for seg in engine.probe_segs[pi] if seg[0] in present]
            if not segs:
                out[name] = _empty_reading()
                continue
            nd = engine.nd_list[pi]
            g = engine.nd_off[pi]
            labels = engine.labels[pi]
            row = pi * tw
            top_n = engine.top_n[pi]
            nearest = [
                (labels[int(round(blob[o_ni + row + j]))], blob[o_nd + row + j])
                for j in range(top_n)
            ]
            assignment = (
                [
                    (labels[int(round(blob[o_ai + row + j]))], blob[o_ap + row + j])
                    for j in range(top_n)
                ]
                if engine.band_present[pi] else []
            )
            reading = ProbeReading(
                fraction=blob[o_frac + pi],
                nearest=nearest,
                coords=tuple(blob[o_coords + g:o_coords + g + nd]),
                residual=0.0,
                fraction_per_layer={L: blob[o_fseg + s] for L, s, _c, _q, _r in segs},
                coords_per_layer={
                    L: tuple(blob[o_cseg + c:o_cseg + c + nd])
                    for L, _s, c, _q, _r in segs
                },
                residual_per_layer={L: 0.0 for L, *_ in segs},
                assignment=assignment,
                membership=1.0,
                depth_com=(
                    tuple(blob[o_com + g:o_com + g + nd]) if with_depth else ()
                ),
                depth_spread=(
                    tuple(blob[o_spread + g:o_spread + g + nd]) if with_depth else ()
                ),
            )
            if subspace:
                reading.subspace_coords_per_layer = {
                    L: tuple(blob[o_cq + q:o_cq + q + rk])
                    for L, _s, _c, q, rk in segs
                }
            out[name] = reading
        return out

    def _curved_read(
        self,
        probe: AttachedManifoldProbe,
        hidden: "Mapping[int, torch.Tensor]",
        *,
        foot: bool = True,
        distances: bool = False,
        traces: bool = False,
        subspace: bool = False,
    ) -> dict[str, Any] | None:
        """drowse-core's read of a curved probe at one state (a ``[T, D]``
        stack reads its last row), or ``None`` when it saw none of the probe's
        layers.  The need flags gate the work as
        :meth:`~drowse._core.GeometryProbe.read` documents: ``foot`` runs the
        solve (coords, residual, membership), ``distances`` the per-candidate
        distances, ``traces`` the per-layer terms and depth statistics.  The
        solve is cold: no foot carries from an earlier read."""
        rows = _host_rows(probe, hidden)
        if not rows:
            return None
        read = probe.core.read(
            rows, foot=foot, distances=distances, traces=traces,
            subspace=subspace, n_layers=self._n_layers,
        )
        return None if read["empty"] else read

    def _curved_reading(
        self,
        probe: AttachedManifoldProbe,
        hidden: "Mapping[int, torch.Tensor]",
        *,
        coords_only: bool = False,
    ) -> ProbeReading:
        """One curved probe's :class:`ProbeReading`.  The lean form
        (``coords_only``) skips the distances and the per-layer traces; the
        foot it runs gives ``residual`` and ``membership`` with the coords."""
        subspace = self._emit_subspace_coords and not coords_only
        read = self._curved_read(
            probe, hidden, distances=not coords_only, traces=not coords_only,
            subspace=subspace,
        )
        if read is None:
            return _empty_reading()
        if coords_only:
            return ProbeReading(
                fraction=float(read["fraction"]),
                nearest=[],
                coords=tuple(float(c) for c in read["coords"] or ()),
                residual=float(read["residual"]),
                membership=float(read["membership"]),
            )
        return _core_reading(read, subspace=subspace)

    # -------------------------------------------------------------- gates

    def _plan_probe_gate_scalars(
        self,
        probe: AttachedManifoldProbe,
        gate_keys: set[str],
    ) -> _ProbeGateScalarPlan | None:
        """Parse one probe's requested gate scalar keys once per generation."""
        name = probe.name
        coord_axes: dict[int, str] = {}
        fraction_key = membership_key = None
        dist_labels: dict[str, str] = {}
        assign_labels: dict[str, str] = {}
        for key in gate_keys:
            ref = parse_gate_ref(key)
            if ref.probe != name:
                continue
            channel = ref.channel
            if isinstance(channel, Axis):
                coord_axes[channel.index] = key
            elif isinstance(channel, Fraction):
                fraction_key = key
            elif isinstance(channel, Membership):
                membership_key = key
            elif isinstance(channel, Distance):
                dist_labels[channel.label] = key
            else:
                assign_labels[channel.label] = key
        if not (coord_axes or fraction_key or membership_key or dist_labels or assign_labels):
            return None
        label_to_idx = probe.label_to_candidate_idx
        dist_requests = tuple(
            (key, label_to_idx[label])
            for label, key in dist_labels.items() if label in label_to_idx
        )
        assign_requests = tuple(
            (key, label_to_idx[label])
            for label, key in assign_labels.items() if label in label_to_idx
        )
        return _ProbeGateScalarPlan(
            probe_name=name,
            coord_axes=tuple(sorted(coord_axes.items())),
            fraction_key=fraction_key,
            membership_key=membership_key,
            dist_requests=dist_requests,
            assign_requests=assign_requests,
        )

    def plan_gate_scalars(
        self,
        gate_keys: set[str],
        *,
        probe_names: set[str] | None = None,
    ) -> _GatePlan:
        """Pre-parse exact monitor gate scalar keys for the decode hot path.

        Every key goes through :func:`parse_gate_ref` (the one key-shape
        parser); ``probe_names`` narrows the plan to a roster subset.
        """
        if not gate_keys or not self._probes:
            return _GatePlan(items=(), flat_names=frozenset())
        names = (
            set(probe_names)
            if probe_names is not None
            else {parse_gate_ref(k).probe for k in gate_keys}
        )
        items: list[_ProbeGateScalarPlan] = []
        for name, probe in self._probes.items():
            if name not in names:
                continue
            plan = self._plan_probe_gate_scalars(probe, gate_keys)
            if plan is not None:
                items.append(plan)
        flat_names = frozenset(
            it.probe_name for it in items if self._probes[it.probe_name].is_affine
        )
        return _GatePlan(items=tuple(items), flat_names=flat_names)

    def _flat_gate_layout(
        self, plan: _GatePlan, engine: _FlatEngine,
    ) -> "tuple[_FlatEngine, torch.Tensor, list[tuple[int, str, str, int]], bool, bool]":
        """Gather layout of a plan's flat keys over ``engine``'s read.

        The read is packed as ``[frac (P) | coords (Σnd) | dist/label_scale
        (P·Kmax) | assignment probs (P·Kmax)]``; each key gathers one entry.
        Slots are ``(probe index, key, kind, blob position)``.
        """
        if plan._gather is not None and plan._gather[0] is engine:
            return plan._gather
        P, Kmax = engine.P, engine.Kmax
        o_coords, o_dist = P, P + engine.nd_total
        o_prob = o_dist + P * Kmax
        index: list[int] = []
        slots: list[tuple[int, str, str, int]] = []
        need_dist = need_prob = False
        local = {name: pi for pi, name in enumerate(engine.names)}

        def _slot(pi: int, key: str, kind: str, pos: int) -> None:
            slots.append((pi, key, kind, len(index)))
            index.append(pos)

        for item in plan.items:
            pi = local.get(item.probe_name)
            if pi is None:
                continue
            if item.fraction_key is not None:
                _slot(pi, item.fraction_key, "value", pi)
            for axis, key in item.coord_axes:
                if axis < engine.nd_list[pi]:
                    _slot(pi, key, "value", o_coords + engine.nd_off[pi] + axis)
            if item.membership_key is not None:
                # A flat surface fills its subspace: membership is exactly 1.
                slots.append((pi, item.membership_key, "one", -1))
            for key, cand in item.dist_requests:
                need_dist = True
                _slot(pi, key, "negate", o_dist + pi * Kmax + cand)
            if engine.band_present[pi]:
                for key, cand in item.assign_requests:
                    need_dist = need_prob = True
                    _slot(pi, key, "value", o_prob + pi * Kmax + cand)
        gather = torch.tensor(index, device=engine.stack.device, dtype=torch.long)
        plan._gather = (engine, gather, slots, need_dist, need_prob)
        return plan._gather

    def _curved_gate_scalars(
        self,
        probe: AttachedManifoldProbe,
        hidden: "Mapping[int, torch.Tensor]",
        plan: _ProbeGateScalarPlan,
    ) -> dict[str, float]:
        """A curved probe's planned gate scalars — only the geometry they need.

        ``:fraction`` and ``@label`` / ``~label`` gates skip the foot solve;
        coord and membership gates run it.  A key the read does not carry (an
        axis past the domain, an assignment without bandwidths) is absent.
        """
        need_membership = plan.membership_key is not None
        read = self._curved_read(
            probe, hidden,
            foot=bool(plan.coord_axes) or need_membership,
            distances=bool(plan.dist_requests or plan.assign_requests),
        )
        if read is None:
            return {}
        out: dict[str, float] = {}
        if plan.fraction_key is not None:
            out[plan.fraction_key] = float(read["fraction"])
        coords = read["coords"] or ()
        for axis, key in plan.coord_axes:
            if axis < len(coords):
                out[key] = float(coords[axis])
        if plan.membership_key is not None:
            out[plan.membership_key] = float(read["membership"])
        distances = read["distances"]
        if distances is not None:
            for key, cand in plan.dist_requests:
                out[key] = -float(distances[cand]) / probe.label_scale
        probabilities = read["probabilities"]
        if probabilities is not None:
            for key, cand in plan.assign_requests:
                out[key] = float(probabilities[cand])
        return out

    def score_planned_gate_scalars(
        self,
        hidden_per_layer: dict[int, torch.Tensor],
        plan: _GatePlan,
    ) -> dict[str, float]:
        """Score a pre-parsed gate plan: only the gated probes do any work.

        :meth:`plan_gate_scalars` parses the key space once per generation;
        this runs every token — the gated flat probes as one batched pass and
        one transfer, each gated curved probe through its need-masked host
        read.
        """
        if not hidden_per_layer or not self._probes or not plan.items:
            return {}
        out: dict[str, float] = {}
        if plan.flat_names:
            device = next(iter(hidden_per_layer.values())).device
            engine = self._engine(device, plan.flat_names)
            if engine is not None:
                H, present = stack_hidden(engine.stack, hidden_per_layer)
                sih = engine.stack.apply_stack(H)
                out.update(self._flat_gate_scalars(engine, plan, H, present, sih))
        for item in plan.items:
            if item.probe_name in plan.flat_names:
                continue
            probe = self._probes.get(item.probe_name)
            if probe is None:
                continue
            out.update(self._curved_gate_scalars(probe, hidden_per_layer, item))
        return out

    def _flat_gate_scalars(
        self,
        engine: _FlatEngine,
        plan: _GatePlan,
        H: torch.Tensor,
        present: frozenset[int],
        sih: torch.Tensor,
    ) -> dict[str, float]:
        _eng, gather, slots, need_dist, need_prob = self._flat_gate_layout(plan, engine)
        if not slots:
            return {}
        live = [not present.isdisjoint(layers) for layers in engine.probe_layers]
        values: list[float] = []
        if gather.numel():
            r = engine.read(H, present, sih=sih, dist=need_dist)
            parts = [r.frac.reshape(-1), r.coords.reshape(-1)]
            if need_dist:
                assert r.dist is not None
                parts.append((r.dist / engine.label_scale).reshape(-1))
                parts.append(
                    engine.assignment_probs(r.dist).reshape(-1) if need_prob
                    else r.dist.new_zeros(engine.P * engine.Kmax)
                )
            values = torch.cat(parts).index_select(0, gather).detach().cpu().tolist()
        out: dict[str, float] = {}
        for pi, key, kind, pos in slots:
            if not live[pi]:
                continue
            if kind == "one":
                out[key] = 1.0
            elif kind == "negate":
                out[key] = -float(values[pos])
            else:
                out[key] = float(values[pos])
        return out

    # ---------------------------------------------------- public scoring

    def score_single_token(
        self, hidden_per_layer: dict[int, torch.Tensor],
        *, coords_only: bool = False,
    ) -> dict[str, "ProbeReading"]:
        """Per-probe full reading for one state (``[D]`` per layer; a stack
        reads its last row).

        The live per-token read and the public single-state read:
        ``{name: ProbeReading}`` for every probe.  ``coords_only`` returns the
        lean coords + fraction reading for the axis-0-only live consumers.
        """
        return self._score_full(hidden_per_layer, coords_only=coords_only)

    @staticmethod
    def flat_scalars(
        readings: dict[str, "ProbeReading"],
    ) -> dict[str, float]:
        """Flatten per-probe readings into namespaced gate-callback scalars.

        The single gate emitter for every probe shape: ``"<probe>"`` (coord
        axis 0), ``"<probe>[<i>]"`` per axis, ``"<probe>:fraction"``,
        ``"<probe>@<label>"`` per nearest node as ``-distance`` (larger =
        closer), ``"<probe>~<label>"`` per assigned node as the soft-assignment
        probability, and ``"<probe>:membership"`` (tube fit).  The inverse is
        :func:`~drowse.readout.types.parse_gate_ref`.
        """
        out: dict[str, float] = {}
        for name, reading in readings.items():
            coords = reading.coords
            if coords:
                out[name] = coords[0]
                for i, c in enumerate(coords):
                    out[f"{name}[{i}]"] = c
            out[f"{name}:fraction"] = reading.fraction
            for label, dist in reading.nearest:
                out[f"{name}@{label}"] = -dist
            for label, prob in reading.assignment:
                out[f"{name}~{label}"] = prob
            out[f"{name}:membership"] = reading.membership
        return out

    def _per_token_coord_stream(
        self, captured: dict[int, torch.Tensor], n: int,
    ) -> dict[str, list[float]]:
        """Axis-0 domain-coordinate stream per probe over ``n`` tokens.

        The flat roster reads every token of a chunk in one batched pass and
        one transfer; a curved probe reads each token on the host, the chunk
        moved over once.  Row ``i`` reads ``captured[L][i]`` where it exists —
        a layer shorter than ``n`` (EOS overshoot raggedness) simply drops out
        of that token's share-weighted mean, and a token no layer covers reads
        ``0.0``.
        """
        per_token: dict[str, list[float]] = {name: [0.0] * n for name in self._probes}
        if not self._probes or not captured or n <= 0:
            return per_token
        device = next(iter(captured.values())).device
        engine = self._engine(device)
        if engine is not None:
            self._flat_coord_stream(engine, captured, n, per_token)
        curved = [p for p in self._probes.values() if not p.is_affine]
        if curved:
            self._curved_coord_stream(curved, captured, n, per_token)
        return per_token

    def _flat_coord_stream(
        self,
        engine: _FlatEngine,
        captured: dict[int, torch.Tensor],
        n: int,
        per_token: dict[str, list[float]],
    ) -> None:
        """The flat roster's axis-0 stream into ``per_token``, chunk by chunk."""
        stack = engine.stack
        device = stack.device
        lengths = {L: int(h.shape[0]) for L, h in captured.items()}
        needed = self.probe_layers(set(engine.names))
        axis0 = torch.tensor(engine.nd_off, device=device, dtype=torch.long)
        D = int(stack.X.shape[-1])
        for t0 in range(0, n, _STREAM_CHUNK):
            tc = min(_STREAM_CHUNK, n - t0)
            rows: list[torch.Tensor] = []
            ragged = False
            for L in stack.layers:
                h = captured.get(L)
                avail = max(0, min(lengths.get(L, 0) - t0, tc))
                ragged = ragged or (avail < tc and L in needed)
                if h is None or avail == 0:
                    rows.append(torch.zeros((tc, D), device=device, dtype=torch.float32))
                    continue
                block = h[t0:t0 + avail].to(device=device, dtype=torch.float32)
                if avail < tc:
                    block = torch.cat([block, block.new_zeros((tc - avail, D))])
                rows.append(block)
            H = torch.stack(rows)                                 # (n, tc, D)
            sih = stack.apply_stack(H)
            present = frozenset(L for L in stack.layers if lengths.get(L, 0) > t0)
            pres_t = None
            if ragged:
                pres_t = torch.tensor(
                    [
                        [1.0 if lengths.get(L, 0) > t0 + t else 0.0 for t in range(tc)]
                        for L in stack.layers
                    ],
                    device=device, dtype=torch.float32,
                )
            r = engine.read(H, present, pres_t=pres_t, sih=sih)
            vals = r.coords.index_select(0, axis0).detach().cpu().tolist()
            for pi, name in enumerate(engine.names):
                per_token[name][t0:t0 + tc] = vals[pi]

    def _curved_coord_stream(
        self,
        curved: list[AttachedManifoldProbe],
        captured: dict[int, torch.Tensor],
        n: int,
        per_token: dict[str, list[float]],
    ) -> None:
        """The curved probes' axis-0 stream into ``per_token``: one host
        transfer per chunk, then one drowse-core read per probe per token."""
        layers = sorted({L for p in curved for L in p.core.layers if L in captured})
        if not layers:
            return
        for t0 in range(0, n, _STREAM_CHUNK):
            tc = min(_STREAM_CHUNK, n - t0)
            host = {
                L: captured[L][t0:t0 + tc].to(torch.float32).cpu().numpy()
                for L in layers if int(captured[L].shape[0]) > t0
            }
            for t in range(tc):
                rows = {L: h[t] for L, h in host.items() if h.shape[0] > t}
                for probe in curved:
                    mine = {L: rows[L] for L in probe.core.layers if L in rows}
                    if not mine:
                        continue
                    read = probe.core.read(
                        mine, foot=True, distances=False, traces=False,
                        subspace=False, n_layers=None,
                    )
                    coords = read["coords"]
                    per_token[probe.name][t0 + t] = float(coords[0]) if coords else 0.0

    def score_per_token(
        self,
        captured: dict[int, torch.Tensor],
        generated_ids: list[int],
        tokenizer: Any,
        *,
        aggregate_index: int | None = None,
    ) -> tuple[dict[str, "ProbeReading"], dict[str, list[float]]]:
        """Score probes per generated token using pre-captured hidden states.

        ``captured[layer_idx]`` is a ``(n, dim)`` stack where row ``k`` is
        the hidden state that produced generated token ``k``.  Returns
        ``(aggregate_readings, per_token_coord_stream)``: the aggregate is
        the full :class:`ProbeReading` per probe pooled at the last
        non-special token (or ``aggregate_index``; negative = none); the
        stream is the per-token axis-0 domain coordinate.
        """
        n = len(generated_ids)
        if n == 0 or not captured:
            return (
                {name: _empty_reading() for name in self._probes},
                {name: [] for name in self._probes},
            )
        per_token = self._per_token_coord_stream(captured, n)
        if aggregate_index is not None and int(aggregate_index) < 0:
            return {name: _empty_reading() for name in self._probes}, per_token
        if aggregate_index is None:
            from drowse.model.tokens import last_content_index
            agg_idx = last_content_index(generated_ids, tokenizer)
        else:
            agg_idx = max(0, min(int(aggregate_index), n - 1))
        agg_hidden = {
            layer_idx: h[agg_idx] for layer_idx, h in captured.items()
            if h.shape[0] > agg_idx
        }
        return self._score_full(agg_hidden), per_token

    def score_stack(
        self,
        captured: dict[int, torch.Tensor],
        *,
        agg_index: int | None = None,
    ) -> tuple[dict[str, "ProbeReading"], dict[str, list[float]]]:
        """Score probes over a pre-captured ``[T, D]`` stack per layer.

        Like :meth:`score_per_token` without ``generated_ids`` / tokenizer —
        the aggregate pools row ``agg_index`` (default the last row).
        """
        empty_agg = {name: _empty_reading() for name in self._probes}
        if not captured:
            return empty_agg, {name: [] for name in self._probes}

        any_h = next(iter(captured.values()))
        if any_h.ndim != 2:
            raise ValueError(
                f"score_stack expects [T, D] per layer; got shape {tuple(any_h.shape)}",
            )
        n = any_h.shape[0]
        if n == 0:
            return empty_agg, {name: [] for name in self._probes}
        for layer_idx, h in captured.items():
            if h.ndim != 2 or h.shape[0] != n:
                raise ValueError(
                    f"score_stack: layer {layer_idx} has shape {tuple(h.shape)}, "
                    f"expected [{n}, D]",
                )
        agg_row = n - 1 if agg_index is None else int(agg_index)
        if not (0 <= agg_row < n):
            raise ValueError(
                f"score_stack: agg_index={agg_index} out of range for T={n}",
            )
        agg_hidden = {layer_idx: h[agg_row] for layer_idx, h in captured.items()}
        return self._score_full(agg_hidden), self._per_token_coord_stream(captured, n)

    def add_probe(self, name: str, manifold: "Manifold", *, top_n: int = DEFAULT_NEAREST_TOP_N):
        """Register a :class:`Manifold` probe — flat (any rank) or curved.

        drowse-core computes the per-layer node values, share weights,
        whitened factors and bandwidths (:func:`_attach_manifold_probe`); the
        wired whitener must cover the fit's layers.  A read takes the Woodbury
        factors from (and, for a new layer, grows) the Monitor's shared
        :class:`_FactorStack`.
        """
        self._probes[name] = _attach_manifold_probe(
            name, manifold, top_n=top_n, whitener=self._whitener,
        )
        self._invalidate()

    def remove_probe(self, name: str):
        """Detach ``name``.  The shared factor stack stays: the remaining
        probes (and any later attach on the same layers) keep reading the one
        device copy rather than re-uploading it."""
        self._probes.pop(name, None)
        self._invalidate()

    def attached_probes(self) -> dict[str, "AttachedManifoldProbe"]:
        """Live attached-probe map (read-only view) — name → probe."""
        return dict(self._probes)

    def score_aggregate(
        self,
        captured_per_layer: dict[int, torch.Tensor],
        *,
        agg_index: int | None = None,
    ) -> dict[str, ProbeReading]:
        """End-of-generation aggregate over pooled captures — all probes.

        ``captured_per_layer[L]`` is the per-layer ``[T, D]`` stack (or a
        single ``[D]`` state).  The pooled activation is one row — the **last
        non-special token** (``agg_index``, default the final row), the same
        single-state discipline extraction uses — read through the same full
        scorer as a live single-token read.
        """
        if not captured_per_layer or not self._probes:
            return {}
        pooled: dict[int, torch.Tensor] = {}
        for layer_idx, stack in captured_per_layer.items():
            if stack is None or stack.numel() == 0:
                continue
            if stack.ndim == 1:
                pooled[layer_idx] = stack
            else:
                t = stack.shape[0]
                row = t - 1 if agg_index is None else max(0, min(agg_index, t - 1))
                pooled[layer_idx] = stack[row]
        return self._score_full(pooled)

    def probe_geometry(self, name: str) -> dict[str, Any]:
        """Static geometry payload for one attached probe (inspector plot),
        in the whitened frame the reads use: per layer the nodes and the
        neutral anchor, the node cloud's principal axes when ``rank >= 3``,
        and a curved box surface of dimension 1 or 2 sampled into the same
        frame when it lives in a higher rank
        (:meth:`drowse._core.GeometryProbe.geometry`).  It reads only the
        core's host arrays, so it answers beside a model op that holds the
        device.  ``KeyError`` for a name not attached."""
        probe = self._probes.get(name)
        if probe is None:
            raise KeyError(name)
        return probe.core.geometry()
