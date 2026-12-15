"""The torch executor: a composed steering program and the hooks that run it.

drowse-core composes a steering stack head into one backend-neutral
:class:`drowse._core.Program` (``crates/drowse-core/DESIGN.md`` §2.1): per
steered layer its residual writes (curved first, then affine) and its unit
writes, each under one control.  A :class:`SteeringPlan` is that program
plus the model sites its unit writes sit on; :meth:`SteeringPlan.lower`
uploads it once per device/dtype into :class:`AffineOp` / :class:`CurvedOp`
residual ops and :meth:`SteeringPlan.lower_units` into :class:`UnitOp` /
:class:`SparseUnitOp` unit ops.

:meth:`SteeringManager.install` is the only way steering reaches the model:
it writes the persistent compiled offset buffers (a static pure-push
program) or attaches one :class:`SteeringHook` per steered layer and one
unit hook per steered site.  :meth:`SteeringManager.clear_all` is its
inverse.  Every driver calls :meth:`SteeringManager.begin_forward` before a
steered forward and :meth:`SteeringManager.reset` at its rest points: the
program's controls are evaluated once there (``Program.frame``), so a hook
reads only ``frame[control]`` and the tensors it was built with.  No core
call runs inside a hook.  A control fires on none of a forward's rows, on
every row, or (:data:`LAST_ROW`) on the last row alone: a generated-scope
control at the forward that ends the prompt, whose last row is generated
position 0 (it samples the first generated token).

Every affine write (transient or compiled) runs through one
:class:`AffineOp`; curved writes run the curved branch of
:func:`~drowse.geometry.inject.subspace_inject`; unit writes rewrite a
projection's input (or a sparse layer's experts' output), never the
residual.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch

from drowse import _core
from drowse.geometry.domains import ManifoldDomain, domain_from_spec
from drowse.geometry.inject import subspace_inject
from drowse.geometry.subspace import LayerSubspace
from drowse.model.anatomy import SparseMLP, experts_call, proj_weight
from drowse.steering.triggers import Trigger

if TYPE_CHECKING:
    from drowse.units.runtime import UnitSite

#: The always-on control: every program's ``controls[0]``.
ALWAYS = 0

#: ``frame[control]`` codes (``Program.frame``): the control fires on none
#: of the forward's rows, on every row, or on the last row alone.
OFF, EVERY_ROW, LAST_ROW = 0, 1, 2


def _last_row(x: torch.Tensor) -> torch.Tensor:
    """The view of ``x``'s last position (sequence dim ``-2``): in-place
    writes through it steer that row alone."""
    return x.narrow(-2, x.shape[-2] - 1, 1)



def _t32(array: Any, device: torch.device) -> torch.Tensor:
    """An fp32 tensor on ``device`` from a program array."""
    return torch.from_numpy(array).to(device=device, dtype=torch.float32)


class AffineOp:
    """One affine write: ``h += c − ((h·Pₐᵀ − μPₐᵀ) ⊙ s) Bₐ``.

    The program's fixed push ``c = eff_along·target@B`` and its
    activation-dependent ablation, restricted to the nonzero-κ axes (read
    rows ``Pₐ``, write rows ``Bₐ``) with ``s = eff_along·κ`` (the requested
    ablation coefficient).  A full ablation reads with the ``Σ⁻¹`` covector
    and writes along the direction: LEACE.  A pure push is one in-place
    ``add_``; a rank-1 ablation is a dot plus an in-place ``addcmul_`` (MPS
    dispatch dominates a rank-1 GEMM).  Runs in the residual stream's dtype;
    the constants arrive fp32 and are cast once.

    No ``norm_cap``: a flat fit has no RBF to extrapolate, so the bounded
    displacement cannot push ``‖h‖`` past the curved path's ``3·‖h‖`` guard.
    """

    __slots__ = (
        "_dtype", "const", "control", "mean_proj", "reads", "reads_t", "rows",
        "scale", "scaled_row",
    )

    def __init__(
        self,
        const: "torch.Tensor | None",
        rows: "torch.Tensor | None" = None,
        reads: "torch.Tensor | None" = None,
        scale: "torch.Tensor | None" = None,
        mean_proj: "torch.Tensor | None" = None,
        *,
        control: int = ALWAYS,
    ) -> None:
        self.control = control
        self.const = const
        self.rows = rows
        self.reads = reads
        self.scale = scale
        self.mean_proj = mean_proj
        self.reads_t = None if reads is None else reads.T.contiguous()
        self.scaled_row = (
            None if rows is None or scale is None or rows.shape[0] != 1
            else (scale[0] * rows[0]).contiguous()
        )
        carrier = rows if rows is not None else const
        self._dtype = None if carrier is None else carrier.dtype

    @classmethod
    def from_program(
        cls, write: Mapping[str, Any], *, device: torch.device, dtype: torch.dtype,
    ) -> "AffineOp":
        """The op for one program affine write (``Program.residual`` dict)."""
        push = write["push"]
        const = None if push is None else _t32(push, device).to(dtype)
        ablate = write["ablate"]
        if ablate is None:
            return cls(const, control=int(write["control"]))
        return cls(
            const,
            rows=_t32(ablate["write"], device).to(dtype).contiguous(),
            reads=_t32(ablate["read"], device).to(dtype).contiguous(),
            scale=_t32(ablate["scale"], device).to(dtype),
            mean_proj=_t32(ablate["mean_proj"], device).to(dtype),
            control=int(write["control"]),
        )

    def _recast(self, dtype: torch.dtype) -> None:
        # The residual stream can be narrower than the wrapper's first
        # parameter (multimodal / mixed-precision stacks).  Recast once and
        # keep it, so steady state stays allocation-free.
        self._dtype = dtype
        if self.const is not None:
            self.const = self.const.to(dtype)
        if self.rows is not None:
            assert self.reads is not None
            assert self.scale is not None and self.mean_proj is not None
            self.rows = self.rows.to(dtype)
            self.reads = self.reads.to(dtype)
            self.reads_t = self.reads.T.contiguous()
            self.scale = self.scale.to(dtype)
            self.mean_proj = self.mean_proj.to(dtype)
            if self.scaled_row is not None:
                self.scaled_row = self.scaled_row.to(dtype)

    def apply(self, hidden: torch.Tensor) -> None:
        """Steer ``hidden`` in place."""
        if self._dtype is not hidden.dtype and self._dtype is not None:
            self._recast(hidden.dtype)
        rows = self.rows
        if rows is None:
            if self.const is not None:
                hidden.add_(self.const)
            return
        mean_proj = self.mean_proj
        reads = self.reads
        assert mean_proj is not None and reads is not None
        scaled_row = self.scaled_row
        if scaled_row is not None:
            q = (hidden * reads[0]).sum(dim=-1, keepdim=True) - mean_proj
            if self.const is not None:
                hidden.add_(self.const)
            hidden.addcmul_(q, scaled_row, value=-1)
            return
        assert self.reads_t is not None and self.scale is not None
        q = hidden @ self.reads_t - mean_proj
        if self.const is not None:
            hidden.add_(self.const)
        hidden.sub_((q * self.scale) @ rows)


class CurvedOp:
    """One curved write: the subspace, surface and gains a program carries,
    fp32 on the model device, run through
    :func:`~drowse.geometry.inject.subspace_inject`.

    ``foot`` indexes the program state holding the write's per-token
    nearest-point foot (:class:`_Forward`); ``cold_steps`` / ``warm_steps``
    are the Gauss-Newton steps from the origin and from a carried foot.
    """

    __slots__ = (
        "along", "cold_steps", "control", "damping", "domain", "foot", "name",
        "norm_cap", "onto", "origin", "subspace", "target", "warm_steps",
    )

    def __init__(self, write: Mapping[str, Any], *, device: torch.device) -> None:
        def opt(key: str) -> torch.Tensor | None:
            value = write[key]
            return None if value is None else _t32(value, device)

        self.control = int(write["control"])
        self.name = str(write["name"])
        self.subspace = LayerSubspace(
            mean=_t32(write["mean"], device),
            basis=_t32(write["basis"], device),
            read=_t32(write["read"], device),
            node_params=_t32(write["node_params"], device),
            rbf_weights=_t32(write["rbf_weights"], device),
            poly_coeffs=_t32(write["poly_coeffs"], device),
            coord_offset=_t32(write["coord_offset"], device),
            coord_scale=_t32(write["coord_scale"], device),
            sigma_rbf_weights=opt("sigma_rbf_weights"),
            sigma_poly_coeffs=opt("sigma_poly_coeffs"),
        )
        self.domain: ManifoldDomain = domain_from_spec(write["domain"])
        self.target = _t32(write["target"], device)
        self.origin = _t32(write["origin"], device)
        self.along = float(write["along"])
        self.onto = float(write["onto"])
        self.norm_cap = float(write["norm_cap"])
        self.damping = float(write["damping"])
        self.foot = int(write["foot"])
        self.cold_steps = int(write["cold_steps"])
        self.warm_steps = int(write["warm_steps"])

    def apply(self, hidden: torch.Tensor, feet: "list[torch.Tensor | None]") -> None:
        """Steer ``hidden`` in place, threading the foot in ``feet``.

        The previous forward's foot seeds ``warm_steps`` steps when its
        leading shape still broadcasts (a decode step); otherwise (first
        fire, a re-prefill or a batch change) every position seeds at the
        origin with ``cold_steps``.  The last position's foot carries, so a
        prefill hands its final prompt position to decode.
        """
        lead = hidden.shape[:-1]
        seed = feet[self.foot]
        if seed is not None and seed.shape[:-1] == lead:
            foot_seed, gn_steps = seed, self.warm_steps
        else:
            n = int(self.origin.shape[-1])
            foot_seed = self.origin.reshape((1,) * len(lead) + (n,)).expand(*lead, n)
            gn_steps = self.cold_steps
        h_new, foot = subspace_inject(
            hidden, self.subspace, self.domain, self.target, foot_seed,
            self.along, self.onto, gn_steps=gn_steps, norm_cap=self.norm_cap,
            damping=self.damping, origin=self.origin,
        )
        hidden.copy_(h_new)
        feet[self.foot] = foot[..., -1:, :].detach()


ResidualOp = AffineOp | CurvedOp


class UnitOp:
    """``x ← x ⊙ keep + bias`` over a dense site's input, in place.

    ``keep`` is 1 and ``bias`` 0 off the ablated coordinates; on them the
    program's composed ``keep`` and ``shift``.  Two elementwise ops on the
    input the projection was about to read: no gather, no allocation, no
    host sync.  Constants are built in fp32 and cast once to the
    activation's dtype/device (re-cast once if the activation arrives
    otherwise).
    """

    __slots__ = ("_bias32", "_keep32", "bias", "control", "keep")

    def __init__(
        self, keep: torch.Tensor, bias: torch.Tensor, *,
        device: torch.device, dtype: torch.dtype, control: int = ALWAYS,
    ) -> None:
        self.control = control
        self._keep32 = keep.to(torch.float32)
        self._bias32 = bias.to(torch.float32)
        self.keep = self._keep32.to(device=device, dtype=dtype)
        self.bias = self._bias32.to(device=device, dtype=dtype)

    @classmethod
    def from_program(
        cls, write: Mapping[str, Any], *, device: torch.device, dtype: torch.dtype,
    ) -> "UnitOp":
        """The op for one program dense unit write (``Program.units`` dict)."""
        width = int(write["width"])
        coords = torch.from_numpy(write["coords"]).to(torch.long)
        keep = torch.ones(width, dtype=torch.float32)
        bias = torch.zeros(width, dtype=torch.float32)
        keep[coords] = torch.from_numpy(write["keep"])
        bias[coords] = torch.from_numpy(write["shift"])
        return cls(keep, bias, device=device, dtype=dtype, control=int(write["control"]))

    def _recast(self, x: torch.Tensor) -> None:
        self.keep = self._keep32.to(device=x.device, dtype=x.dtype)
        self.bias = self._bias32.to(device=x.device, dtype=x.dtype)

    def apply(self, x: torch.Tensor) -> None:
        if x.dtype != self.keep.dtype or x.device != self.keep.device:
            self._recast(x)
        x.mul_(self.keep).add_(self.bias)


class SparseUnitOp:
    """A sparse layer's unit writes as one correction to its experts' output.

    Each ablated unit acts where the model computes it.  A neuron's
    activation ``a`` (a routed neuron's ``ρ · act(g) · u``, a shared one's
    ``σ(s) · act(g) · u``) is scaled by its ``keep`` inside its expert, and an
    expert's weighted output (``ρ_e W_down^e (act(g) ⊙ u)``, computed from its
    neurons) by the expert's; each unit's ``bias`` (its mean contribution) is
    added to the MLP's output.  So an expert ablated with one of its own
    neurons scales the neuron's edit too, and the experts' output becomes

        ``out + Σₙ (keep_e(n)·(keepₙ − 1)·aₙ + biasₙ)·downₙ
              + Σₑ ((keepₑ − 1)·oₑ + biasₑ)``

    with ``keep_e(n)`` the neuron's expert's keep (1 for a shared neuron or an
    expert this op leaves alone), every activation recomputed from the
    experts' input at every row and the model's own routing.  This is what
    melatonin runs: its ``mlp.act`` keeps sync into the expert slots, the
    ``mlp.expert_norm`` keep rescales the slot's output, and the biases are one
    ``add`` on ``mlp.out``.  Gathered rows and columns are built once in the
    model's dtype; a forward is a few small products, no host sync.
    """

    def __init__(
        self,
        mlp: SparseMLP,
        neurons: "list[tuple[int, float, float]]",
        experts: "list[tuple[int, float, torch.Tensor]]",
        *,
        device: torch.device,
        dtype: torch.dtype,
        control: int = ALWAYS,
    ) -> None:
        self.control = control
        self.mlp = mlp
        self._spec = (list(neurons), list(experts))
        self._device, self._dtype = device, dtype
        routed, width = mlp.n_experts * mlp.expert_dim, mlp.expert_dim
        gate_up, down = mlp.gate_up.detach(), mlp.down.detach()
        expert_keep = {int(e): float(k) for e, k, _b in experts}
        gate, up, write, owner = [], [], [], []
        #: Per routed expert this op ablates neurons in, their keeps
        #: ``[expert_dim]`` (1 elsewhere): what the expert's read sees.
        self.neuron_keep: dict[int, torch.Tensor] = {}
        for n, keep, _bias in neurons:
            if n < routed:
                e, i = divmod(n, width)
                gate.append(gate_up[e, i])
                up.append(gate_up[e, width + i])
                write.append(down[e, :, i])
                owner.append(e)
                row = self.neuron_keep.get(e)
                if row is None:
                    row = self.neuron_keep[e] = torch.ones(width, dtype=torch.float32)
                row[i] *= keep
            else:
                assert mlp.shared is not None and mlp.shared.up is not None
                j = n - routed
                gate.append(proj_weight(mlp.shared.gate).detach()[j])
                up.append(proj_weight(mlp.shared.up).detach()[j])
                write.append(proj_weight(mlp.shared.down).detach()[:, j])
                owner.append(-1)
        self.neuron_keep = {e: row.to(device) for e, row in self.neuron_keep.items()}

        def stacked(rows: list[torch.Tensor]) -> torch.Tensor:
            return torch.stack(rows).to(device=device, dtype=dtype)

        self.n_neurons = len(neurons)
        if neurons:
            self.gate, self.up, self.write = stacked(gate), stacked(up), stacked(write)
        self.owner = torch.tensor(owner, dtype=torch.long, device=device)
        self.has_shared = any(o < 0 for o in owner)
        # A neuron's activation term: (keep − 1), times its expert's keep
        # when this op ablates that expert as well.
        self.act_coef = torch.tensor(
            [(k - 1.0) * (expert_keep.get(o, 1.0) if o >= 0 else 1.0)
             for (_n, k, _b), o in zip(neurons, owner, strict=True)],
            dtype=torch.float32, device=device,
        )
        self.bias = torch.tensor([b for _n, _k, b in neurons], dtype=torch.float32, device=device)
        self.experts = [
            (e, k - 1.0, b.to(device=device, dtype=torch.float32)) for e, k, b in experts
        ]

    @classmethod
    def from_program(
        cls, write: Mapping[str, Any], mlp: SparseMLP, *,
        device: torch.device, dtype: torch.dtype,
    ) -> "SparseUnitOp":
        """The op for one program sparse unit write (``Program.units`` dict)."""
        return cls(
            mlp,
            [(int(n), float(k), float(b)) for n, k, b in write["neurons"]],
            [(int(e), float(k), torch.from_numpy(b)) for e, k, b in write["experts"]],
            device=device, dtype=dtype, control=int(write["control"]),
        )

    @classmethod
    def merged(cls, ops: "Sequence[SparseUnitOp]") -> "SparseUnitOp":
        """One op running ``ops`` (one layer's groups under different
        controls, all firing) together: each unit's keeps multiply (melatonin
        chains its ``scale_shift_units`` actions) and its biases add (one
        ``add`` each on ``mlp.out``)."""
        neurons: dict[int, tuple[float, float]] = {}
        experts: dict[int, tuple[float, torch.Tensor]] = {}
        for op in ops:
            op_neurons, op_experts = op._spec
            for n, k, b in op_neurons:
                keep, bias = neurons.get(n, (1.0, 0.0))
                neurons[n] = (keep * k, bias + b)
            for e, k, b in op_experts:
                held = experts.get(e)
                experts[e] = (k, b.float()) if held is None else (held[0] * k, held[1] + b.float())
        first = ops[0]
        return cls(
            first.mlp,
            [(n, k, b) for n, (k, b) in neurons.items()],
            [(e, k, b) for e, (k, b) in experts.items()],
            device=first._device, dtype=first._dtype,
        )

    def correction(self, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
        """``[N, d]`` fp32: what the ablations add to the experts' output at
        rows ``x`` ``[N, d]`` routed to ``idx`` with weights ``w`` ``[N, k]``."""
        mlp = self.mlp
        corr: torch.Tensor | None = None
        if self.n_neurons:
            xs = x.to(self.gate.dtype)
            act = mlp.act(xs @ self.gate.T) * (xs @ self.up.T)
            factor = (w.float()[:, :, None] * (idx[:, :, None] == self.owner)).sum(1)
            if self.has_shared:
                gate = mlp.shared_gate
                shared = (
                    torch.sigmoid(gate(x).float()) if gate is not None
                    else torch.ones(x.shape[0], 1, dtype=torch.float32, device=x.device)
                )
                factor = torch.where(self.owner >= 0, factor, shared)
            delta = act.float() * factor * self.act_coef + self.bias
            corr = (delta.to(self.write.dtype) @ self.write).float()
        for e, keep_m1, bias in self.experts:
            g, u = torch.nn.functional.linear(x, mlp.gate_up[e]).chunk(2, dim=-1)
            out = torch.nn.functional.linear(mlp.act(g) * u, mlp.down[e]).float()
            out = out * (w.float() * (idx == e)).sum(-1, keepdim=True)
            part = out * keep_m1 + bias
            corr = part if corr is None else corr + part
        return corr


def _site_point(site: "UnitSite") -> str:
    """The program site point a unit site writes at."""
    if site.sparse:
        return "mlp.experts"
    return "mlp.act" if site.kind == "neuron" else "attn.z"


class SteeringPlan:
    """A composed steering program and the model sites its unit writes sit on.

    Built by the composer (:class:`~drowse.steering.composer.PlanBuilder`).
    Lowering to torch ops (:meth:`lower`, :meth:`lower_units`) and the
    compiled offsets (:meth:`static_offsets`) are memoized, so a cached plan
    re-installs without re-uploading.
    """

    def __init__(
        self,
        program: "_core.Program",
        sites: "Mapping[tuple[int, str], UnitSite] | None" = None,
    ) -> None:
        self.program = program
        #: The program's controls as triggers (``controls[0]`` always-on).
        self.controls: tuple[Trigger, ...] = tuple(
            Trigger.from_wire(wire) for wire in program.controls
        )
        self.sites: dict[tuple[int, str], UnitSite] = dict(sites or {})
        self.layers: tuple[int, ...] = tuple(program.layers())
        self.rest_frame: tuple[int, ...] = tuple(program.frame())
        self._lowered: dict[tuple[torch.device, torch.dtype], dict[int, tuple[ResidualOp, ...]]] = {}
        self._lowered_units: dict[
            tuple[torch.device, torch.dtype], dict[tuple[int, str], Any],
        ] = {}
        self._offsets: "dict[int, torch.Tensor] | None | bool" = False

    def __bool__(self) -> bool:
        return bool(self.program)

    def lower(
        self, device: torch.device, dtype: torch.dtype,
    ) -> dict[int, tuple[ResidualOp, ...]]:
        """Per-layer residual ops for ``device``/``dtype`` (memoized), in
        program order: curved writes first, then affine."""
        memo_key = (device, dtype)
        memo = self._lowered.get(memo_key)
        if memo is not None:
            return memo
        out: dict[int, tuple[ResidualOp, ...]] = {}
        for layer in self.layers:
            ops: list[ResidualOp] = []
            for write in self.program.residual(layer):
                if write["kind"] == "affine":
                    ops.append(AffineOp.from_program(write, device=device, dtype=dtype))
                else:
                    ops.append(CurvedOp(write, device=device))
            if ops:
                out[layer] = tuple(ops)
        self._lowered[memo_key] = out
        return out

    def lower_units(
        self, device: torch.device, dtype: torch.dtype,
    ) -> "dict[tuple[int, str], tuple[UnitSite, tuple[UnitOp, ...] | tuple[SparseUnitOp, ...]]]":
        """Per-site unit ops for ``device``/``dtype`` (memoized), keyed by
        ``(layer, point)``, each with the site it hooks."""
        memo_key = (device, dtype)
        memo = self._lowered_units.get(memo_key)
        if memo is not None:
            return memo
        by_site: dict[tuple[int, str], list[Any]] = {}
        for layer in self.layers:
            for write in self.program.units(layer):
                key = (layer, str(write["point"]))
                site = self.sites[key]
                if write["kind"] == "sparse":
                    mlp = site.anatomy.mlp if site.anatomy is not None else None
                    assert isinstance(mlp, SparseMLP)
                    op: Any = SparseUnitOp.from_program(write, mlp, device=device, dtype=dtype)
                else:
                    op = UnitOp.from_program(write, device=device, dtype=dtype)
                by_site.setdefault(key, []).append(op)
        out = {key: (self.sites[key], tuple(ops)) for key, ops in by_site.items()}
        self._lowered_units[memo_key] = out
        return out

    def static_offsets(self) -> "dict[int, torch.Tensor] | None":
        """Per-layer constant offsets, or ``None`` if not a constant add.

        ``{}`` for an empty plan; a ``{layer: (D,)}`` fp32 map when every
        write is an always-on affine pure push; ``None`` for anything that
        needs the per-token kernel (curved ``%``, a gate / phase trigger, an
        ``!`` ablation) or a unit hook (a module pre-hook the compiled graph
        was not traced with).
        """
        if self._offsets is not False:
            return self._offsets  # pyright: ignore[reportReturnType]  # memo sentinel is False only
        raw = self.program.static_offsets()
        offsets = None if raw is None else {
            int(layer): torch.from_numpy(value) for layer, value in raw.items()
        }
        self._offsets = offsets
        return offsets


class _Forward:
    """What the hooks read about the coming forward, set by the manager.

    ``frame[control]`` says where a control fires (:data:`OFF`,
    :data:`EVERY_ROW`, :data:`LAST_ROW`); ``sink_column`` is the input column
    holding absolute position 0 (the attention sink), which unit writes leave
    alone, or ``None``; ``feet`` holds each curved write's carried foot
    (``None``: cold).
    """

    __slots__ = ("feet", "frame", "sink_column")

    def __init__(self) -> None:
        self.frame: "tuple[int, ...] | list[int]" = (EVERY_ROW,)
        self.sink_column: int | None = 0
        self.feet: list[torch.Tensor | None] = []


class SteeringHook:
    """One steered layer: its residual ops and the forward hook running them.

    One always-on affine op makes the hook static: a single
    :meth:`AffineOp.apply`, no frame read (what makes a steered generation
    StaticCache / ``torch.compile`` eligible, see
    :meth:`SteeringManager.static_steerable`).  Otherwise the ops run in
    order, skipping those whose control is off this forward; one firing on
    the last row alone steers that row's view.
    """

    def __init__(self, state: _Forward) -> None:
        self.ops: tuple[ResidualOp, ...] = ()
        self._static: AffineOp | None = None
        self._state = state
        self._handle: Any = None

    @property
    def is_static(self) -> bool:
        return self._static is not None

    def recompose(self, ops: "tuple[ResidualOp, ...]") -> None:
        self.ops = tuple(ops)
        only = self.ops[0] if len(self.ops) == 1 else None
        self._static = (
            only if isinstance(only, AffineOp) and only.control == ALWAYS else None
        )

    def hook_fn(self, module: Any, input: Any, output: Any) -> Any:
        static = self._static
        if static is not None:
            static.apply(output if isinstance(output, torch.Tensor) else output[0])
            return output
        hidden = output if isinstance(output, torch.Tensor) else output[0]
        state = self._state
        frame = state.frame
        for op in self.ops:
            fire = frame[op.control] if op.control else EVERY_ROW
            if not fire:
                continue
            rows = _last_row(hidden) if fire == LAST_ROW else hidden
            if isinstance(op, AffineOp):
                op.apply(rows)
            else:
                op.apply(rows, state.feet)
        return output

    def attach(self, layer_module: torch.nn.Module) -> None:
        """Register the forward hook on a layer module."""
        self._handle = layer_module.register_forward_hook(self.hook_fn)

    def detach(self) -> None:
        """Remove the forward hook."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class UnitHook:
    """One dense site carrying unit writes: a forward pre-hook running them.

    One always-on op makes the hook static (no frame read); otherwise the
    ops run in order, skipping those whose control is off (one firing on the
    last row alone rewrites that row's view).  The input is
    rewritten in place before the projection reads it, so every position
    the forward carries (the whole prompt in a prefill) is ablated, except
    the attention sink: the unit means count positions from 1, so the column
    the forward's ``sink_column`` names keeps its own activation (held
    aside and written back; only a forward that carries position 0 pays the
    one-column copy).
    """

    def __init__(self, module: torch.nn.Module, state: _Forward) -> None:
        self.module = module
        self.ops: tuple[UnitOp, ...] = ()
        self._static: UnitOp | None = None
        self._state = state
        self._handle: Any = None

    @property
    def is_static(self) -> bool:
        return self._static is not None

    def recompose(self, ops: "tuple[UnitOp, ...]") -> None:
        self.ops = tuple(ops)
        only = self.ops[0] if len(self.ops) == 1 else None
        self._static = only if only is not None and only.control == ALWAYS else None

    def hook_fn(self, module: Any, args: Any) -> None:
        x = args[0]
        state = self._state
        sink = state.sink_column
        held = (
            x.narrow(-2, sink, 1).clone()
            if sink is not None and x.shape[-2] > sink else None
        )
        static = self._static
        if static is not None:
            static.apply(x)
        else:
            frame = state.frame
            for op in self.ops:
                fire = frame[op.control] if op.control else EVERY_ROW
                if fire == LAST_ROW:
                    op.apply(_last_row(x))
                elif fire:
                    op.apply(x)
        if held is not None:
            x.narrow(-2, sink, 1).copy_(held)
        return None

    def attach(self) -> None:
        self._handle = self.module.register_forward_pre_hook(self.hook_fn)

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class SparseUnitHook:
    """A sparse layer's experts carrying unit writes: a forward hook adding
    the firing ops' correction to the experts' output, the attention sink's
    row excepted (the MLP block's input, recorded by a pre-hook, gives the
    rows' sequence length).  One op firing runs as it is; several (groups
    under different controls) run as their :meth:`SparseUnitOp.merged` op,
    built the first time that combination fires and kept.  An op firing on
    the last row alone joins the merge there: the last rows take the
    correction of every firing op, the others that of the ops firing on
    every row.
    """

    def __init__(self, module: torch.nn.Module, block: torch.nn.Module, state: _Forward) -> None:
        self.module = module
        self.block = block
        self.ops: tuple[SparseUnitOp, ...] = ()
        self._state = state
        self._handles: list[Any] = []
        self._seq = 1
        self._merged: dict[tuple[int, ...], SparseUnitOp] = {}

    @property
    def is_static(self) -> bool:
        return len(self.ops) == 1 and self.ops[0].control == ALWAYS

    def recompose(self, ops: "tuple[SparseUnitOp, ...]") -> None:
        self.ops = tuple(ops)
        self._merged = {}

    def active(self, *, every_row: bool = False) -> SparseUnitOp | None:
        """The op the coming forward runs at its last row (``every_row``:
        at every row): the one firing, the merge of several, or ``None``."""
        frame = self._state.frame
        firing = tuple(
            i for i, op in enumerate(self.ops)
            if not op.control or frame[op.control] == EVERY_ROW
            or (frame[op.control] == LAST_ROW and not every_row)
        )
        if not firing:
            return None
        if len(firing) == 1:
            return self.ops[firing[0]]
        merged = self._merged.get(firing)
        if merged is None:
            merged = self._merged[firing] = SparseUnitOp.merged([self.ops[i] for i in firing])
        return merged

    def neuron_keep(self, expert: int) -> torch.Tensor | None:
        """The keeps the coming forward's ablations give ``expert``'s
        neurons at its last row (``None``: none, or the row is the sink)."""
        sink = self._state.sink_column
        if sink is not None and self._seq - 1 == sink:
            return None
        op = self.active()
        return None if op is None else op.neuron_keep.get(expert)

    def _record(self, _module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        x = args[0] if args else kwargs["hidden_states"]
        self._seq = int(x.shape[-2]) if x.dim() >= 3 else 1

    def hook_fn(self, _module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], out: Any) -> Any:
        op, last = self.active(every_row=True), self.active()
        if last is None:
            return None
        x, idx, w = experts_call(args, kwargs)
        sink, seq = self._state.sink_column, self._seq
        corr = None if op is None else op.correction(x, idx, w)
        if last is not op and x.shape[0] % seq == 0:
            tail = last.correction(x[seq - 1::seq], idx[seq - 1::seq], w[seq - 1::seq])
            if tail is not None:
                if corr is None:
                    corr = x.new_zeros((x.shape[0], tail.shape[-1]), dtype=torch.float32)
                corr[seq - 1::seq] = tail
        if corr is None:
            return None
        if sink is not None and seq > sink and corr.shape[0] % seq == 0:
            corr.view(-1, seq, corr.shape[-1])[:, sink] = 0.0
        return out + corr.reshape(out.shape).to(out.dtype)

    def attach(self) -> None:
        self._handles = [
            self.block.register_forward_pre_hook(self._record, with_kwargs=True),
            self.module.register_forward_hook(self.hook_fn, with_kwargs=True),
        ]

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []


class SteeringManager:
    """The installed steering state of one model.

    Owns the installed :class:`SteeringPlan`, the per-forward state every
    hook reads (:meth:`begin_forward` sets it, :meth:`reset` returns it to
    rest) and, on compiled CUDA/MPS sessions, the persistent per-layer
    offset buffers traced into the compiled graph.
    """

    def __init__(self) -> None:
        self.hooks: dict[int, SteeringHook] = {}
        #: Unit hooks, keyed by the ``(layer, point)`` site they sit on.
        self.unit_hooks: dict[tuple[int, str], UnitHook | SparseUnitHook] = {}
        self.plan: SteeringPlan | None = None
        self._state = _Forward()
        # True iff the installed plan rides the persistent offset buffers
        # (routes the decode loop to the compiled module + StaticCache).
        self.uses_compiled_offsets: bool = False
        self._compiled_offsets: dict[int, torch.Tensor] = {}
        self._compiled_offset_handles: list[Any] = []

    # -- the forward ---------------------------------------------------------

    @property
    def frame(self) -> "tuple[int, ...] | list[int]":
        """Where each control fires in the coming forward (:data:`OFF`,
        :data:`EVERY_ROW`, :data:`LAST_ROW`)."""
        return self._state.frame

    @property
    def sink_column(self) -> int | None:
        return self._state.sink_column

    def begin_forward(
        self,
        *,
        prefill: bool = False,
        ends_prompt: bool = False,
        thinking: bool = False,
        gen_step: int = 0,
        sink_column: int | None = 0,
        scores: "Mapping[str, float] | None" = None,
    ) -> None:
        """Set what the coming forward is, before it runs.

        ``prefill``: the forward processes prompt positions; ``ends_prompt``:
        its last row is the prompt's last position, which samples the first
        generated token (generated position 0), so a generated-scope control
        steers that row; ``thinking``: the position the forward produces is
        inside a thinking section (in a prefill, the phase the prompt ends
        in); ``gen_step``: the index of the generated token the forward
        produces, which ``@first:N`` and ``@after:N`` window on (0 in the
        prefill; 1 on the first decode step, which feeds it back), so
        ``@first:N`` steers exactly ``N`` generated tokens;
        ``sink_column``: the input column holding absolute position 0 in
        every row (``0`` on a prefill from position 0 or a
        cacheless re-feed, ``None`` on an incremental step); ``scores``: the
        probe readings the gates read (last step's).  The program's controls
        are evaluated here, once.
        """
        state = self._state
        state.sink_column = sink_column
        plan = self.plan
        if plan is None or len(plan.controls) == 1:
            return
        state.frame = plan.program.frame(
            prefill, thinking, gen_step, dict(scores) if scores else None,
            ends_prompt=ends_prompt,
        )

    def expert_neuron_keep(self, layer: int, expert: int) -> torch.Tensor | None:
        """The keeps the coming forward's sparse ablations give ``expert``'s
        neurons at ``layer`` (``[expert_dim]`` fp32 on the device), or
        ``None`` when none fires there: what the expert's unit tap applies,
        since an expert's output is computed from its neurons
        (:class:`~drowse.units.capture.UnitTap`)."""
        hook = self.unit_hooks.get((layer, "mlp.experts"))
        return hook.neuron_keep(expert) if isinstance(hook, SparseUnitHook) else None

    def reset(self) -> None:
        """Back to rest: no prefill, response phase, step 0, no scores, the
        sink in column 0 (a forward no loop drives runs a sequence from
        position 0), and every curved foot cold."""
        state = self._state
        state.sink_column = 0
        plan = self.plan
        state.frame = plan.rest_frame if plan is not None else (EVERY_ROW,)
        state.feet = [None] * len(state.feet)

    # -- install -------------------------------------------------------------

    def install(
        self,
        plan: SteeringPlan,
        model_layers: torch.nn.ModuleList,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Make ``plan`` the installed steering, replacing whatever was there.

        A static pure-push plan on a session with adopted offset buffers
        writes them in place (valid on both the compiled graph and the eager
        fallback, which carry the same persistent hooks) and attaches no
        transient hook.  Anything else zeroes the buffers and attaches one
        :class:`SteeringHook` per steered layer and one unit hook per steered
        site.  Lowering runs before any state changes, so a raising install
        leaves the previous plan in place.  The forward state returns to
        rest with every foot cold.
        """
        offsets = plan.static_offsets() if self._compiled_offsets else None
        lowered = plan.lower(device, dtype) if offsets is None else {}
        lowered_units = plan.lower_units(device, dtype) if offsets is None else {}
        state = self._state
        if offsets is not None:
            self._detach_hooks()
            self._write_offsets(offsets)
            self.uses_compiled_offsets = True
        else:
            self._write_offsets({})
            self.uses_compiled_offsets = False
            for idx in list(self.hooks):
                if idx not in lowered:
                    self.hooks.pop(idx).detach()
            for idx, ops in lowered.items():
                hook = self.hooks.get(idx)
                if hook is None:
                    hook = SteeringHook(state)
                    hook.attach(model_layers[idx])
                    self.hooks[idx] = hook
                hook.recompose(ops)
            for key in list(self.unit_hooks):
                if key not in lowered_units:
                    self.unit_hooks.pop(key).detach()
            for key, (site, unit_ops) in lowered_units.items():
                unit_hook = self.unit_hooks.get(key)
                if unit_hook is None:
                    if key[1] == "mlp.experts":
                        assert site.anatomy is not None and isinstance(site.anatomy.mlp, SparseMLP)
                        unit_hook = SparseUnitHook(site.module, site.anatomy.mlp.module, state)
                    else:
                        unit_hook = UnitHook(site.module, state)
                    unit_hook.attach()
                    self.unit_hooks[key] = unit_hook
                unit_hook.recompose(unit_ops)  # type: ignore[arg-type]
        self.plan = plan
        state.feet = [None] * len(plan.program.state_lens)
        state.frame = plan.rest_frame
        state.sink_column = 0

    def clear_all(self) -> None:
        """Uninstall all steering: detach hooks and zero the offset buffers."""
        self._detach_hooks()
        self._write_offsets({})
        self.uses_compiled_offsets = False
        self.plan = None
        self._state.frame = (EVERY_ROW,)
        self._state.feet = []

    def all_fast_path(self) -> bool:
        """True iff no transient steering hook is attached.

        Holds both unsteered and when the plan rides the compiled offsets, so
        it answers "is graph capture eligible", not "is this unsteered" (read
        :attr:`uses_compiled_offsets` alongside it for that).  A unit hook is
        transient: the compiled graph was traced without it.
        """
        return not self.hooks and not self.unit_hooks

    def static_steerable(self) -> bool:
        """True iff steering is attached and every hook is static (one
        always-on affine op per layer, one always-on unit op per site).

        Each hook then runs one fixed tensor-op sequence with no frame read
        or foot state, so StaticCache stays valid.  False when unsteered
        (:meth:`all_fast_path`'s case).
        """
        return bool(self.hooks or self.unit_hooks) and all(
            h.is_static for h in self.hooks.values()
        ) and all(h.is_static for h in self.unit_hooks.values())

    def _detach_hooks(self) -> None:
        for hook in self.hooks.values():
            hook.detach()
        self.hooks.clear()
        for unit_hook in self.unit_hooks.values():
            unit_hook.detach()
        self.unit_hooks.clear()

    # -- persistent compile-clean offset buffers -------------------------------

    def adopt_compiled_offsets(
        self, buffers: dict[int, torch.Tensor], handles: list[Any],
    ) -> None:
        """Adopt the per-layer offset buffers + hook handles.

        Built by :func:`install_persistent_offset_hooks` before
        ``torch.compile`` so the branchless ``add_(offset)`` hooks are traced
        into the captured graph.
        """
        self._compiled_offsets = buffers
        self._compiled_offset_handles = handles

    def has_compiled_offsets(self) -> bool:
        return bool(self._compiled_offsets)

    def _write_offsets(self, offsets: dict[int, torch.Tensor]) -> None:
        # In place (``copy_`` casts to the buffer's device/dtype): reassigning
        # a buffer would change its identity and force a retrace.  Layers the
        # plan doesn't touch are zeroed.
        for L, buf in self._compiled_offsets.items():
            c = offsets.get(L)
            if c is None:
                buf.zero_()
            else:
                buf.copy_(c)

    def detach_compiled_offsets(self) -> None:
        """Remove the persistent offset hooks (compile failure / teardown)."""
        for h in self._compiled_offset_handles:
            h.remove()
        self._compiled_offset_handles = []
        self._compiled_offsets = {}
        self.uses_compiled_offsets = False


def install_persistent_offset_hooks(
    layers: "torch.nn.ModuleList",
    hidden_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> "tuple[dict[int, torch.Tensor], list[Any]]":
    """Attach one branchless ``hidden.add_(offset)`` forward hook per layer.

    Call **before** ``torch.compile`` so the add is captured in the traced
    graph; :meth:`SteeringManager.install` then updates the zero-initialized
    buffers in place without retracing.  Returns ``(buffers, handles)`` for
    :meth:`SteeringManager.adopt_compiled_offsets`.
    """
    buffers: dict[int, torch.Tensor] = {}
    handles: list[Any] = []

    def _make(buf: torch.Tensor) -> Any:
        def _hook(module: Any, inp: Any, out: Any) -> Any:
            h = out if isinstance(out, torch.Tensor) else out[0]
            h.add_(buf)
            return out
        return _hook

    for idx in range(len(layers)):
        buf = torch.zeros(hidden_size, device=device, dtype=dtype)
        buffers[idx] = buf
        handles.append(layers[idx].register_forward_hook(_make(buf)))
    return buffers, handles


__all__ = [
    "ALWAYS",
    "AffineOp",
    "CurvedOp",
    "ResidualOp",
    "SparseUnitHook",
    "SparseUnitOp",
    "SteeringHook",
    "SteeringManager",
    "SteeringPlan",
    "UnitHook",
    "UnitOp",
    "install_persistent_offset_hooks",
]
