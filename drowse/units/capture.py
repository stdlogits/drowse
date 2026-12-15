"""The unit tap: the probed units' activations at the last position, per forward.

Hooks installed only while a probe or gate reads a touched module:

- a dense neuron's down projection, a gated mixer's output projection for
  its attention neurons: one ``index_select`` of the units' coordinates at
  the last position into a preallocated ring row (``out=``);
- a mixer's output projection for its heads: their ``head_dim`` slices, plus
  the output row's norm where a norm follows the mixer (its per-position
  scale, the LN rule);
- a sparse layer's experts module for its neurons and experts: their
  activations recomputed at the last row from the experts' input and the
  model's own routing (a routed neuron's ``ρ · act(g) · u``, a shared one's
  ``σ(s) · act(g) · u``, an expert's ``‖ρ W_down^e (act(g) ⊙ u)‖``), a few
  small matrix-vector products into the ring.

Device work only: no allocation in a dense hook, no host sync in any.

A unit reads its site before that forward's writes at the site
(``crates/drowse-core/DESIGN.md`` §8, decision 12): a gate describes the
model's state, not the echo of our own intervention.  The coordinate and
head reads are forward pre-hooks registered ahead of every other pre-hook
(``prepend``), so they copy the projection's input before a unit ablation
(:class:`~drowse.steering.hooks.UnitHook`) rewrites it in place; a sparse
unit is recomputed from the experts' input, before an ablation's correction
of their output.  Writes at earlier sites still reach a read: an expert's
output is computed from its neurons, so its read applies the keeps the
steering's active neuron ablations give its neurons this forward
(``neuron_keep``), as melatonin's ``mlp.expert_norm`` sees its ``mlp.act``
writes; a head's sandwich-norm scale is the output row's norm, which the
projection makes from the written input.  The ring is
:data:`~drowse.readout.types.AGG_TAIL_DEPTH` forwards deep; the hook that
runs last in a forward advances the count.

Values are computed after the forward (:meth:`UnitTap.values_at`): a
neuron's or an attention neuron's activation over its pole's scale, a
head's write norm or an expert's output norm over its scale, as one fp32
vector the caller moves to the host once.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from drowse import _core
from drowse.model.anatomy import LayerAnatomy, SparseMLP, experts_call, proj_out, proj_weight
from drowse.model.units import head_write_matrix
from drowse.units.runtime import UnitSite
from drowse.units.stats import ScaleSource

#: Numeric guard under a unit's reading scale (already soft-floored,
#: :class:`~drowse.units.stats.UnitScales`), for a layer whose units never
#: fired; drowse-core's, which scores melatonin's unit readbacks with it.
SCALE_FLOOR: float = _core.UNIT_SCALE_FLOOR

#: ``(layer, expert) -> keep``: the per-neuron keep ``[expert_dim]`` (fp32,
#: on the device) the steering's active ablations give an expert's routed
#: neurons at the coming forward's last row, or ``None`` when none touches
#: them (:meth:`~drowse.steering.hooks.SteeringManager.expert_neuron_keep`).
NeuronKeep = Callable[[int, int], "torch.Tensor | None"]


@dataclass(frozen=True, eq=False)
class TapUnit:
    """One unit the tap reads: its site and reading scale (a neuron's or an
    attention neuron's ``[+, −]`` pole pair, a head's or an expert's single
    scale)."""

    name: str
    site: UnitSite
    scale: torch.Tensor

    @property
    def anatomy(self) -> LayerAnatomy:
        lay = self.site.anatomy
        if lay is None:
            raise ValueError(f"{self.name}: its site carries no layer anatomy")
        return lay


@dataclass
class _Module:
    module: nn.Module
    kind: str          # "coordinate" | "head" | "sparse"
    order: tuple[int, int]
    index: torch.Tensor
    start: int
    stop: int
    rows: int
    norm_col: int | None
    sparse: "_Sparse | None" = None


@dataclass(eq=False)
class _Hooks:
    """One touched module's tap hooks: a forward pre-hook reading its input
    (``reads``: coordinate and head entries) ahead of every write, and a
    forward hook for what comes after it (``norms``: a head entry's output
    norm; ``sparse``: a sparse layer's recompute).  ``terminal``: this
    module runs last in a forward, so its last hook advances the count."""

    module: nn.Module
    order: tuple[int, int]
    reads: list[_Module] = field(default_factory=list)
    norms: list[_Module] = field(default_factory=list)
    sparse: _Module | None = None
    terminal: bool = False


@dataclass(frozen=True, eq=False)
class _Sparse:
    """A sparse layer's tapped units: its neurons' gate and up rows ``[k, d]``,
    their experts (``-1`` for the shared expert's), and the experts read
    whole."""

    mlp: SparseMLP
    gate: torch.Tensor
    up: torch.Tensor
    expert_of: torch.Tensor
    neuron_cols: torch.Tensor
    experts: tuple[int, ...]
    expert_cols: tuple[int, ...]


@dataclass(frozen=True, eq=False)
class _HeadGroup:
    """The heads of one ``head_dim`` in a tap: their positions in
    :attr:`UnitTap.names`, ring columns ``[k, head_dim]``, write grams
    ``[k, head_dim, head_dim]``, scales, and output-norm columns (``-1``
    for a head without one)."""

    pos: torch.Tensor
    cols: torch.Tensor
    gram: torch.Tensor
    scale: torch.Tensor
    norm_col: torch.Tensor
    norm_dim: torch.Tensor
    norm_eps: torch.Tensor


def _signed(unit: TapUnit) -> bool:
    """Whether the unit's activation is signed with a scale per pole."""
    return unit.site.kind in ("neuron", "attn")


class UnitTap:
    """Hooks + device ring for one bound run's units (see the module doc).

    ``neuron_keep`` gives the keeps the steering's active neuron ablations
    apply inside an expert this forward (an expert's read sees them); without
    it an expert reads as if no neuron of its layer were ablated."""

    def __init__(
        self,
        units: Sequence[TapUnit],
        *,
        device: torch.device,
        dtype: torch.dtype,
        depth: int,
        scale_source: ScaleSource,
        neuron_keep: NeuronKeep | None = None,
    ) -> None:
        if not units:
            raise ValueError("a unit tap needs at least one unit")
        self.names = [unit.name for unit in units]
        self.depth = int(depth)
        #: Where the units' scales come from (a reading's ``meta.scale``).
        self.scale_source: ScaleSource = scale_source
        self._device = device
        self._neuron_keep = neuron_keep
        self._handles: list[Any] = []
        self._fwd = 0
        # Group units by module and kind: one hook and one index tensor each.
        groups: dict[tuple[int, str], list[int]] = {}
        for i, unit in enumerate(units):
            site = unit.site
            kind = "sparse" if site.sparse else ("head" if site.kind == "head" else "coordinate")
            groups.setdefault((id(site.module), kind), []).append(i)
        modules: list[_Module] = []
        act_cols = 0
        norm_cols = 0
        # ring columns of each unit's activation (heads: head_dim, others: 1)
        unit_cols: dict[int, tuple[int, int]] = {}
        unit_norm: dict[int, int | None] = {}
        for (_key, kind), members in groups.items():
            first = units[members[0]]
            site = first.site
            width = site.stop - site.start if kind == "head" else 1
            norm_col = None
            if kind == "head" and first.anatomy.mixer_out_norm is not None:
                norm_col = norm_cols
                norm_cols += 1
            start = act_cols
            for slot, i in enumerate(members):
                unit_cols[i] = (start + slot * width, start + (slot + 1) * width)
                unit_norm[i] = norm_col
            act_cols += width * len(members)
            sparse = self._sparse(units, members, unit_cols) if kind == "sparse" else None
            modules.append(_Module(
                module=site.module,
                kind=kind,
                order=(site.layer, 0 if site.module is first.anatomy.mixer.out else 1),
                index=torch.tensor([units[i].site.ref.index for i in members], dtype=torch.long, device=device),
                start=start,
                stop=act_cols,
                rows=len(members),
                norm_col=norm_col,
                sparse=sparse,
            ))
        self._modules = modules
        # One pre-hook and at most one forward hook per touched module (a
        # mixer's heads and its attention neurons share its input), so the
        # hook that runs last in a forward is well defined: the latest
        # module's forward hook if it has one, else its pre-hook.
        hooks: dict[int, _Hooks] = {}
        for entry in modules:
            group = hooks.setdefault(id(entry.module), _Hooks(entry.module, entry.order))
            if entry.kind == "sparse":
                group.sparse = entry
                continue
            group.reads.append(entry)
            if entry.norm_col is not None:
                group.norms.append(entry)
        self._hooks = list(hooks.values())
        max(self._hooks, key=lambda group: group.order).terminal = True
        self.acts = torch.zeros(self.depth, act_cols, dtype=dtype, device=device)
        self.norms = torch.zeros(
            self.depth, max(norm_cols, 1), dtype=torch.float32, device=device,
        )
        self._build_readout(units, unit_cols, unit_norm)

    def _sparse(
        self, units: Sequence[TapUnit], members: list[int], unit_cols: dict[int, tuple[int, int]],
    ) -> _Sparse:
        """The rows a sparse layer's hook recomputes its units from."""
        mlp = units[members[0]].anatomy.mlp
        assert isinstance(mlp, SparseMLP)
        device = self._device
        routed = mlp.n_experts * mlp.expert_dim
        gate_rows, up_rows, expert_of, neuron_cols = [], [], [], []
        experts, expert_cols = [], []
        gate_up = mlp.gate_up.detach()
        for i in members:
            site = units[i].site
            if site.kind == "expert":
                experts.append(site.ref.index)
                expert_cols.append(unit_cols[i][0])
                continue
            n = site.ref.index
            if n < routed:
                e, j = divmod(n, mlp.expert_dim)
                gate_rows.append(gate_up[e, j])
                up_rows.append(gate_up[e, mlp.expert_dim + j])
                expert_of.append(e)
            else:
                assert mlp.shared is not None and mlp.shared.up is not None
                j = n - routed
                gate_rows.append(proj_weight(mlp.shared.gate).detach()[j])
                up_rows.append(proj_weight(mlp.shared.up).detach()[j])
                expert_of.append(-1)
            neuron_cols.append(unit_cols[i][0])
        d = int(gate_up.shape[2])

        def stack(rows: list[torch.Tensor]) -> torch.Tensor:
            if not rows:
                return torch.zeros(0, d, dtype=gate_up.dtype, device=gate_up.device)
            return torch.stack(rows).to(device=gate_up.device)

        return _Sparse(
            mlp=mlp, gate=stack(gate_rows), up=stack(up_rows),
            expert_of=torch.tensor(expert_of, dtype=torch.long, device=gate_up.device),
            neuron_cols=torch.tensor(neuron_cols, dtype=torch.long, device=device),
            experts=tuple(experts), expert_cols=tuple(expert_cols),
        )

    def _build_readout(
        self,
        units: Sequence[TapUnit],
        unit_cols: dict[int, tuple[int, int]],
        unit_norm: dict[int, int | None],
    ) -> None:
        device = self._device
        signed = [i for i, u in enumerate(units) if _signed(u)]
        single = [i for i, u in enumerate(units) if u.site.kind == "expert"]
        heads = [i for i, u in enumerate(units) if u.site.kind == "head"]
        self._n_units = len(units)
        self._signed_pos = torch.tensor(signed, dtype=torch.long, device=device)
        self._signed_cols = torch.tensor(
            [unit_cols[i][0] for i in signed], dtype=torch.long, device=device,
        )
        scales = [units[i].scale.clamp_min(SCALE_FLOOR) for i in signed]
        pair = torch.stack(scales) if scales else torch.zeros(0, 2)
        self._signed_plus = pair[:, 0].to(device=device, dtype=torch.float32)
        self._signed_minus = pair[:, 1].to(device=device, dtype=torch.float32)
        self._single_pos = torch.tensor(single, dtype=torch.long, device=device)
        self._single_cols = torch.tensor(
            [unit_cols[i][0] for i in single], dtype=torch.long, device=device,
        )
        self._single_scale = torch.stack([
            units[i].scale.reshape(()).clamp_min(SCALE_FLOOR) for i in single
        ]).to(device=device, dtype=torch.float32) if single else torch.zeros(0, device=device)
        # Heads read in one group per head width: a model may mix sizes
        # (Gemma 4's sliding and global layers), and each group's write norm
        # is one batched quadratic form ``zᵀ G z`` over its own ``head_dim``.
        by_width: dict[int, list[int]] = {}
        for i in heads:
            by_width.setdefault(units[i].site.stop - units[i].site.start, []).append(i)
        self._head_groups = [
            self._head_group(units, members, unit_cols, unit_norm)
            for members in by_width.values()
        ]

    def _head_group(
        self,
        units: Sequence[TapUnit],
        members: list[int],
        unit_cols: dict[int, tuple[int, int]],
        unit_norm: dict[int, int | None],
    ) -> "_HeadGroup":
        device = self._device
        grams = []
        for i in members:
            m = head_write_matrix(units[i].anatomy, units[i].site.ref.index)
            grams.append(m.T @ m)
        norm_index: list[int] = []
        norm_dim: list[float] = []
        norm_eps: list[float] = []
        for i in members:
            col = unit_norm[i]
            out_norm = units[i].anatomy.mixer_out_norm
            norm_index.append(-1 if col is None else int(col))
            norm_dim.append(float(proj_out(units[i].anatomy.mixer.out)))
            norm_eps.append(0.0 if out_norm is None else float(out_norm.eps))
        return _HeadGroup(
            pos=torch.tensor(members, dtype=torch.long, device=device),
            cols=torch.stack([
                torch.arange(unit_cols[i][0], unit_cols[i][1]) for i in members
            ]).to(device),
            gram=torch.stack(grams).to(device=device, dtype=torch.float32),
            scale=torch.stack([
                units[i].scale.reshape(()).clamp_min(SCALE_FLOOR) for i in members
            ]).to(device=device, dtype=torch.float32),
            norm_col=torch.tensor(norm_index, dtype=torch.long, device=device),
            norm_dim=torch.tensor(norm_dim, dtype=torch.float32, device=device),
            norm_eps=torch.tensor(norm_eps, dtype=torch.float32, device=device),
        )

    # ------------------------------------------------------------- hooks

    @property
    def attached(self) -> bool:
        return bool(self._handles)

    @property
    def forwards(self) -> int:
        """Forwards the tap has recorded since it attached."""
        return self._fwd

    def attach(self) -> None:
        """Register each touched module's hooks (idempotent): its read
        pre-hook ahead of every other pre-hook, so it sees the input before
        any write, and its forward hook."""
        if self._handles:
            return
        self._fwd = 0
        try:
            for group in self._hooks:
                if group.reads:
                    self._handles.append(group.module.register_forward_pre_hook(
                        self._read_hook(group), prepend=True,
                    ))
                if group.sparse is not None:
                    self._handles.append(group.module.register_forward_hook(
                        self._sparse_hook(group), with_kwargs=True,
                    ))
                elif group.norms:
                    self._handles.append(group.module.register_forward_hook(
                        self._norm_hook(group),
                    ))
        except BaseException:
            self.detach()
            raise

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def _read_hook(self, group: _Hooks) -> Any:
        """The module's input at the last position, before any write: each
        coordinate entry's units, each head entry's ``head_dim`` slices."""
        acts = self.acts
        reads = [
            (entry.index, entry.start, entry.stop, entry.rows,
             None if entry.kind == "coordinate" else (entry.stop - entry.start) // entry.rows)
            for entry in group.reads
        ]
        advance = group.terminal and group.sparse is None and not group.norms

        def hook(module: nn.Module, args: tuple[Any, ...]) -> None:
            x = args[0]
            last = x[0, -1] if x.dim() == 3 else x[-1]
            if last.dtype != acts.dtype:
                last = last.to(acts.dtype)
            slot = self._fwd % self.depth
            for index, start, stop, rows, width in reads:
                if width is None:
                    torch.index_select(last, 0, index, out=acts[slot, start:stop])
                else:
                    torch.index_select(
                        last.reshape(-1, width), 0, index,
                        out=acts[slot, start:stop].view(rows, width),
                    )
            if advance:
                self._fwd += 1

        return hook

    def _norm_hook(self, group: _Hooks) -> Any:
        """The output row's norm for a head entry behind a normed mixer."""
        norms = self.norms
        cols = [entry.norm_col for entry in group.norms]
        advance = group.terminal

        def hook(module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
            out = output if isinstance(output, torch.Tensor) else output[0]
            row = out[0, -1] if out.dim() == 3 else out[-1]
            slot = self._fwd % self.depth
            for col in cols:
                torch.linalg.vector_norm(row, dtype=torch.float32, out=norms[slot, col])
            if advance:
                self._fwd += 1

        return hook

    def _sparse_hook(self, group: _Hooks) -> Any:
        acts = self.acts
        entry = group.sparse
        assert entry is not None and entry.sparse is not None
        sparse = entry.sparse
        mlp = sparse.mlp
        layer = entry.order[0]
        neuron_keep = self._neuron_keep
        advance = group.terminal

        def hook(
            module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], _output: Any,
        ) -> None:
            x, idx, weight = experts_call(args, kwargs)
            x, idx, weight = x[-1], idx[-1], weight[-1].float()
            slot = self._fwd % self.depth
            if sparse.expert_of.numel():
                act = mlp.act(torch.mv(sparse.gate, x).float()) * torch.mv(sparse.up, x).float()
                rho = (weight[None, :] * (idx[None, :] == sparse.expert_of[:, None])).sum(-1)
                if mlp.shared_gate is not None:
                    shared = torch.sigmoid(mlp.shared_gate(x[None]).float()).reshape(())
                else:
                    shared = torch.ones((), dtype=torch.float32, device=x.device)
                factor = torch.where(sparse.expert_of >= 0, rho, shared)
                acts[slot].index_copy_(0, sparse.neuron_cols, (act * factor).to(acts.dtype))
            for e, col in zip(sparse.experts, sparse.expert_cols, strict=True):
                gate, up = torch.mv(mlp.gate_up[e], x).float().chunk(2)
                h = mlp.act(gate) * up
                keep = None if neuron_keep is None else neuron_keep(layer, e)
                if keep is not None:
                    h = h * keep
                out = torch.mv(mlp.down[e], h.to(x.dtype)).float()
                rho_e = (weight * (idx == e)).sum()
                acts[slot, col] = (out.norm() * rho_e).to(acts.dtype)
            if advance:
                self._fwd += 1

        return hook

    # ------------------------------------------------------------- reads

    def has(self, fwd: int) -> bool:
        """Whether forward ``fwd`` (0-based since attach) is still in the ring."""
        return 0 <= fwd < self._fwd and fwd >= self._fwd - self.depth

    def values_at(self, fwd: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """``(values, raw)`` for forward ``fwd``, fp32 on the device, one entry
        per unit in :attr:`names` order: the probe value and the raw firing
        (a neuron's or attention neuron's activation, a head's write norm, an
        expert's output norm).  ``None`` once the forward has left the ring
        (or before it ran)."""
        if not self.has(fwd):
            return None
        slot = fwd % self.depth
        row = self.acts[slot].float()
        values = torch.zeros(self._n_units, dtype=torch.float32, device=row.device)
        raw = torch.zeros_like(values)
        if self._signed_pos.numel():
            act = row.index_select(0, self._signed_cols)
            scale = torch.where(act >= 0, self._signed_plus, self._signed_minus)
            values.index_copy_(0, self._signed_pos, act / scale)
            raw.index_copy_(0, self._signed_pos, act)
        if self._single_pos.numel():
            norm = row.index_select(0, self._single_cols)
            values.index_copy_(0, self._single_pos, norm / self._single_scale)
            raw.index_copy_(0, self._single_pos, norm)
        for group in self._head_groups:
            z = row[group.cols]
            norm = torch.einsum(
                "ki,kij,kj->k", z, group.gram, z,
            ).clamp_min(0.0).sqrt()
            out_norm = self.norms[slot].index_select(0, group.norm_col.clamp_min(0))
            r = torch.rsqrt(out_norm.square() / group.norm_dim + group.norm_eps)
            norm = torch.where(group.norm_col >= 0, norm * r, norm)
            values.index_copy_(0, group.pos, norm / group.scale)
            raw.index_copy_(0, group.pos, norm)
        return values, raw

    def latest(self) -> int | None:
        """The most recent recorded forward, or ``None`` before the first."""
        return self._fwd - 1 if self._fwd > 0 else None


__all__ = ["SCALE_FLOOR", "TapUnit", "UnitTap"]
