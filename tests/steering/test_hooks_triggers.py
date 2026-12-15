"""SteeringHook per-control conditional apply and the shared AffineOp.

Every affine write lowers to one :class:`AffineOp`; an op fires only on the
forwards where its program control is on, which the manager evaluates once
per forward (:meth:`SteeringManager.begin_forward`) into the frame every
hook reads.  A ``nn.Identity``-equivalent module is enough to drive a hook.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from drowse import _core
from drowse.geometry.domains import CustomDomain
from drowse.geometry.inject import subspace_inject
from drowse.geometry.subspace import LayerSubspace
from drowse.steering.composer import PlanBuilder
from drowse.steering.hooks import AffineOp, SteeringManager, SteeringPlan
from drowse.steering.triggers import Trigger
from tests.support.whitener import isotropic_whitener, synthetic_whitener

_DIM = 16
_CPU = torch.device("cpu")


def _unit(dim: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(dim, generator=g)
    return v / v.norm()


def _plan(*triggers: Trigger, layers: int = 1) -> SteeringPlan:
    """One rank-1 push per trigger at every layer, each its own group."""
    neutral = 20.0 + torch.randn(_DIM, generator=torch.Generator().manual_seed(1))
    builder = PlanBuilder(
        n_layers=layers, means={L: neutral for L in range(layers)},
        whitener=isotropic_whitener(list(range(layers)), _DIM),
    )
    for i, trigger in enumerate(triggers):
        u = _unit(_DIM, seed=i)
        builder.add_push(
            {L: u.reshape(1, -1) for L in range(layers)},
            {L: torch.tensor([1.0]) for L in range(layers)},
            0.8, trigger=trigger,
        )
    return builder.build()


def _installed(*triggers: Trigger, layers: int = 1) -> SteeringManager:
    mgr = SteeringManager()
    mods = nn.ModuleList([nn.Identity() for _ in range(layers)])
    mgr.install(_plan(*triggers, layers=layers), mods, _CPU, torch.float32)
    return mgr


def _oblique_frame(rank: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A Mahalanobis-orthonormal frame under an anisotropic metric: its reads
    differ from its rows, so the parity below exercises the typing."""
    whitener = synthetic_whitener([0], _DIM, seed=seed)
    rows = torch.randn(rank, _DIM, generator=torch.Generator().manual_seed(seed))
    basis, read, kept = _core.ortho_frame(rows.numpy(), whitener.apply_inv(0, rows).numpy())
    basis_t = torch.from_numpy(basis).float()
    read_t = torch.from_numpy(read).float()
    assert len(kept) == rank and not torch.allclose(read_t, basis_t, atol=1e-2)
    return basis_t, read_t


def _op_for(
    sub: LayerSubspace, target: torch.Tensor, along: float, kappa: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> AffineOp:
    """The op the unified kernel ``p_new = q + along·(target − κ·q)`` splits
    into: the fixed push ``along·target@B`` plus the ablation on κ ≠ 0."""
    const = along * target @ sub.basis
    active = kappa != 0
    if not bool(active.any()):
        return AffineOp(const.to(dtype))
    reads = sub.read[active]
    return AffineOp(
        const.to(dtype),
        rows=sub.basis[active].to(dtype).contiguous(),
        reads=reads.to(dtype).contiguous(),
        scale=(along * kappa[active]).to(dtype),
        mean_proj=(sub.mean @ reads.T).to(dtype),
    )


def _mixed(kappa: torch.Tensor, along: float, dtype: torch.dtype = torch.float32):
    basis, read = _oblique_frame(2, seed=5)
    mean = torch.linspace(-0.2, 0.3, _DIM)
    sub = LayerSubspace.affine(mean, basis, read)
    target = torch.tensor([0.7, -0.25])
    return _op_for(sub, target, along, kappa, dtype), sub, target, mean, read


# ----------------------------------------------------------------- grouping ---

def test_a_gated_op_carries_its_control_and_is_not_static():
    mgr = _installed(Trigger.AFTER_THINKING)
    hook = mgr.hooks[0]
    (op,) = hook.ops
    assert isinstance(op, AffineOp)
    assert op.control != 0
    assert mgr.plan is not None and mgr.plan.controls[op.control] == Trigger.AFTER_THINKING
    assert not hook.is_static  # a gated op reads the frame


def test_single_always_on_affine_op_is_static():
    assert _installed(Trigger.BOTH).hooks[0].is_static


# ------------------------------------------------------- conditional apply ---

def test_both_trigger_always_applies():
    mgr = _installed(Trigger.BOTH)
    hidden = (20.0 + torch.randn(1, 3, _DIM)).to(torch.float32)
    before = hidden.clone()
    mgr.hooks[0].hook_fn(None, None, hidden)
    assert not torch.allclose(hidden, before, atol=1e-3)


@pytest.mark.parametrize(
    "kappa",
    [torch.tensor([0.0, 1.0]), torch.tensor([0.4, 1.0]), torch.tensor([0.0, 0.0])],
)
def test_affine_op_matches_unified_kernel(kappa: torch.Tensor) -> None:
    """The split push + compact ablation is algebraically the affine kernel."""
    along = 0.65
    op, sub, target, mean, read = _mixed(kappa, along)
    hidden = torch.randn(1, 3, _DIM)
    expected, _ = subspace_inject(
        hidden, sub, CustomDomain(2), target, torch.zeros(2), along, 0.0,
        mean_proj=mean @ read.T, kappa=kappa,
    )
    actual = hidden.clone()
    op.apply(actual)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_rank_one_ablation_matches_unified_kernel() -> None:
    """The rank-1 dot + ``addcmul_`` path is the same projection."""
    basis, read = _oblique_frame(1, seed=3)
    mean = torch.linspace(-0.2, 0.3, _DIM)
    sub = LayerSubspace.affine(mean, basis, read)
    target = torch.tensor([0.3])
    kappa = torch.tensor([0.8])
    op = _op_for(sub, target, 1.5, kappa)
    assert op.scaled_row is not None
    hidden = torch.randn(2, 4, _DIM)
    expected, _ = subspace_inject(
        hidden, sub, CustomDomain(1), target, torch.zeros(1), 1.5, 0.0, kappa=kappa,
    )
    actual = hidden.clone()
    op.apply(actual)
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_affine_op_recast_is_memoized_and_exact() -> None:
    """A block output narrower than the lowering dtype recasts once.

    A wrapper model can emit a narrower block output than its first
    parameter's dtype.  The recast lands back on the op so the per-token path
    allocates nothing after the first fire, and the result still matches the
    unified kernel.
    """
    kappa = torch.tensor([0.0, 1.0])
    along = 0.65
    op, sub, target, mean, read = _mixed(kappa, along)
    assert op.rows is not None and op.rows.dtype is torch.float32

    hidden = torch.randn(1, 3, _DIM).to(torch.float16)
    expected, _ = subspace_inject(
        hidden.to(torch.float32), sub, CustomDomain(2), target, torch.zeros(2),
        along, 0.0, mean_proj=mean @ read.T, kappa=kappa,
    )
    actual = hidden.clone()
    op.apply(actual)
    assert torch.allclose(actual.to(torch.float32), expected, atol=2e-3, rtol=2e-3)

    rows = op.rows
    assert rows is not None and rows.dtype is torch.float16
    assert op.const is not None and op.const.dtype is torch.float16
    second = hidden.clone()
    op.apply(second)
    assert op.rows is rows
    assert torch.allclose(second, actual, atol=0, rtol=0)


def test_an_op_whose_control_is_off_skips():
    mgr = _installed(Trigger.AFTER_THINKING)
    # Inside the thinking section ⇒ AFTER_THINKING is off.
    mgr.begin_forward(thinking=True, sink_column=None)
    hidden = (20.0 + torch.randn(1, 3, _DIM)).to(torch.float32)
    before = hidden.clone()
    mgr.hooks[0].hook_fn(None, None, hidden)
    assert torch.allclose(hidden, before, atol=1e-6)


def test_the_frame_between_forwards_gates_apply():
    mgr = _installed(Trigger.AFTER_THINKING)
    mgr.begin_forward(thinking=True, sink_column=None)
    hidden = (20.0 + torch.randn(1, 1, _DIM)).to(torch.float32)
    before = hidden.clone()
    mgr.hooks[0].hook_fn(None, None, hidden)  # off → no-op
    assert torch.allclose(hidden, before, atol=1e-6)

    # Leave the thinking section; the same hook now fires on response tokens.
    mgr.begin_forward(thinking=False, gen_step=1, sink_column=None)
    hidden2 = (20.0 + torch.randn(1, 1, _DIM)).to(torch.float32)
    before2 = hidden2.clone()
    mgr.hooks[0].hook_fn(None, None, hidden2)
    assert not torch.allclose(hidden2, before2, atol=1e-3)


def test_two_groups_fire_independently():
    """Each trigger group is its own control: a prompt-only push and a
    generated-only push at one layer fire on disjoint forwards."""
    mgr = _installed(Trigger.PROMPT_ONLY, Trigger.GENERATED_ONLY)
    plan = mgr.plan
    assert plan is not None and len(plan.controls) == 3
    hook = mgr.hooks[0]
    probe = torch.zeros(1, 1, _DIM) + 20.0

    def delta() -> torch.Tensor:
        h = probe.clone()
        hook.hook_fn(None, None, h)
        return h - probe

    mgr.begin_forward(prefill=True)
    in_prefill = delta()
    mgr.begin_forward(gen_step=1, sink_column=None)
    in_decode = delta()
    assert in_prefill.norm() > 1e-3 and in_decode.norm() > 1e-3
    assert not torch.allclose(in_prefill, in_decode, atol=1e-3)
    mgr.reset()
    assert mgr.frame == plan.rest_frame


def test_manager_shares_one_forward_state_across_hooks():
    mgr = _installed(Trigger.AFTER_THINKING, layers=2)
    states = {id(hook._state) for hook in mgr.hooks.values()}
    assert states == {id(mgr._state)}
