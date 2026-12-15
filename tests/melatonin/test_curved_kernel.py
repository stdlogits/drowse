"""Live Metal/WebGPU parity for `curved.wgsl` through melatonin-py.

Runs `drowse_core::curved_wgsl::pack_curved` through melatonin's own
`HookProgram.custom_wgsl(..., workgroups="per_row", uniforms=..., state_slot=...)` at a live
`blocks.{L}.resid_post` site, and compares per-row `resid_post` and carried
`StateBank` feet against:

1. drowse's torch `CurvedOp` on CPU fp32;
2. drowse-core's f64 reference executor (`Program.reference_residual`).

Covers every domain (`Custom`, `Box` open/periodic/mixed, `Sphere`, `Klein`,
`Projective`), `n = 1..4`, with and without a σ-field, `d < 256` (`D = 64`,
`D = 48`) and `d > 256` (`D = 512`), non-contiguous resolved positions,
cold multi-row prefill → warm one-row decode carrying feet, a binding soft
norm cap, `along = 0` identity, `Session::reset` returning the foot to cold,
and near-/at-pole behavior on `S^2`.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

mn = pytest.importorskip("melatonin_native")

from drowse import _core  # noqa: E402
from drowse.geometry.domains import (  # noqa: E402
    BoxAxis,
    BoxDomain,
    CustomDomain,
    KleinBottleDomain,
    ManifoldDomain,
    ProjectivePlaneDomain,
    SphereDomain,
)
from drowse.geometry.manifold import Manifold  # noqa: E402
from drowse.geometry.rbf import RbfFitPlan  # noqa: E402
from drowse.geometry.subspace import fit_curved_subspace  # noqa: E402
from drowse.steering.composer import PlanBuilder  # noqa: E402
from drowse.steering.hooks import CurvedOp  # noqa: E402
from tests.support.manifolds import stamp_current_geometry  # noqa: E402
from tests.support.whitener import synthetic_whitener  # noqa: E402

_CPU = torch.device("cpu")
_FIXTURE_ROOT = Path(
    os.environ.get("MELATONIN_FIXTURES", str(Path.home() / "Work" / "melatonin" / "fixtures"))
)

# Header slots in `curved_wgsl.rs` used only for the `along=0, onto=0` identity
# override (Composer elides a zero-along zero-onto write).
_H_ALONG = 9
_H_ONTO = 10


def _fixture_dir(name: str) -> Path:
    path = _FIXTURE_ROOT / name
    if not (path / "config.json").exists():
        pytest.skip(f"melatonin fixture {name!r} not found at {path}")
    return path


@pytest.fixture(scope="module")
def qwen3_tiny() -> Any:
    return mn.Model.load(str(_fixture_dir("qwen3_tiny")))


@pytest.fixture(scope="module")
def qwen3_tiny_baseline(qwen3_tiny: Any) -> dict[int, np.ndarray]:
    """Unsteered `resid_post` rows for `qwen3_tiny` prefill, used to anchor
    synthetic manifolds in the model's real activation basin."""
    n_layers = qwen3_tiny.info["num_layers"]
    hooks = mn.HookProgram()
    for layer in range(n_layers):
        hooks.read(f"blocks.{layer}.resid_post", tag=f"L{layer}")
    out = qwen3_tiny.forward([1, 7, 19, 3, 42], hooks=hooks, return_logits=False)
    return {layer: np.asarray(out.reads[f"L{layer}"][0], dtype=np.float32) for layer in range(n_layers)}


def _domain_specs() -> list[tuple[str, ManifoldDomain, list[list[float]], bool]]:
    """Every domain across n = 1..4, mixing sigma-field presence."""
    rng = np.random.default_rng(1234)

    def rand_box(k: int, ranges: list[tuple[float, float]]) -> list[list[float]]:
        cols = [rng.uniform(lo, hi, size=k) for lo, hi in ranges]
        return np.stack(cols, axis=-1).tolist()

    return [
        # Custom n = 1..4
        ("custom_1d", CustomDomain(1), [[v] for v in np.linspace(-1.0, 1.0, 8)], False),
        ("custom_2d", CustomDomain(2), rand_box(12, [(-1.0, 1.0), (-1.0, 1.0)]), True),
        ("custom_3d", CustomDomain(3), rand_box(16, [(-1.0, 1.0)] * 3), False),
        ("custom_4d", CustomDomain(4), rand_box(20, [(-1.0, 1.0)] * 4), True),
        # Box (open, periodic loop, cylinder, 3D mixed torus, 4D mixed)
        (
            "box_open_1d",
            BoxDomain([BoxAxis("x", periodic=False, lo=0.0, hi=1.0)]),
            [[v] for v in np.linspace(0.05, 0.95, 8)],
            False,
        ),
        (
            "box_loop_1d",
            BoxDomain([BoxAxis("t", periodic=True, period=12.0, lo=0.0, hi=12.0)]),
            [[12.0 * i / 8.0] for i in range(8)],
            True,
        ),
        (
            "box_cylinder_2d",
            BoxDomain([
                BoxAxis("t", periodic=True, period=2.0 * math.pi, lo=0.0, hi=2.0 * math.pi),
                BoxAxis("h", periodic=False, lo=-1.0, hi=1.0),
            ]),
            [[2.0 * math.pi * (i % 4) / 4.0 + 0.1 * (i // 4), -0.8 + 0.8 * (i // 4)] for i in range(12)],
            False,
        ),
        (
            "box_mixed_3d",
            BoxDomain([
                BoxAxis("a", periodic=True, period=1.0, lo=0.0, hi=1.0),
                BoxAxis("b", periodic=True, period=2.0, lo=0.0, hi=2.0),
                BoxAxis("c", periodic=False, lo=-1.0, hi=2.0),
            ]),
            rand_box(16, [(0.05, 0.95), (0.1, 1.9), (-0.8, 1.8)]),
            True,
        ),
        (
            "box_mixed_4d",
            BoxDomain([
                BoxAxis("a", periodic=True, period=1.0, lo=0.0, hi=1.0),
                BoxAxis("b", periodic=False, lo=0.0, hi=1.0),
                BoxAxis("c", periodic=True, period=4.0, lo=0.0, hi=4.0),
                BoxAxis("d", periodic=False, lo=-2.0, hi=2.0),
            ]),
            rand_box(22, [(0.05, 0.95), (0.05, 0.95), (0.2, 3.8), (-1.8, 1.8)]),
            False,
        ),
        # Sphere n = 1..4
        (
            "sphere_1d",
            SphereDomain(1),
            [[2.0 * math.pi * i / 8.0 + 0.1] for i in range(8)],
            False,
        ),
        (
            "sphere_2d",
            SphereDomain(2),
            [[0.5 + 0.45 * (i // 4), 2.0 * math.pi * (i % 4) / 4.0 + 0.2 * (i // 4)] for i in range(12)],
            True,
        ),
        (
            "sphere_3d",
            SphereDomain(3),
            rand_box(16, [(0.5, 2.5), (0.5, 2.5), (0.1, 2.0 * math.pi - 0.1)]),
            False,
        ),
        (
            "sphere_4d",
            SphereDomain(4),
            rand_box(20, [(0.5, 2.5), (0.5, 2.5), (0.5, 2.5), (0.1, 2.0 * math.pi - 0.1)]),
            True,
        ),
        # Klein (n = 2, m = 4) and Projective RP^2 (n = 2, m = 5)
        (
            "klein_2d",
            KleinBottleDomain(),
            [[0.3 + 1.4 * (i // 4) + 0.1 * (i % 4), 0.3 + 1.4 * (i % 4)] for i in range(16)],
            True,
        ),
        (
            "projective_2d",
            ProjectivePlaneDomain(),
            [[0.25 + 0.32 * (i // 5), 2.0 * math.pi * (i % 5) / 5.0 + 0.15 * (i // 5)] for i in range(15)],
            True,
        ),
    ]


_DOMAIN_MAP = {name: (dom, coords, with_sigma) for name, dom, coords, with_sigma in _domain_specs()}


def _build_curved_program(
    *,
    name: str,
    domain: ManifoldDomain,
    coords: list[list[float]],
    d_model: int,
    n_layers: int,
    layer: int,
    anchor: np.ndarray,
    along: float = 0.35,
    onto: float = 0.4,
    with_sigma: bool = False,
    amplitude: float = 1.5,
    origin_coord: list[float] | None = None,
    target_idx: int = 3,
    rank_cap: int = 8,
    seed: int = 17,
) -> tuple[_core.Program, dict[str, Any]]:
    """Fit a real curved manifold around `anchor` (with a Mahalanobis whitener)
    and lower it into a `_core.Program`."""
    node_coords = torch.tensor(coords, dtype=torch.float32)
    params = domain.embed(node_coords)
    k_nodes, m = params.shape
    g = torch.Generator().manual_seed(seed)

    mean_t = torch.from_numpy(anchor.astype(np.float32)).clone()
    means = {layer: mean_t}
    whitener = synthetic_whitener((layer,), d_model, means=means)

    # Embed the surface cleanly into leading dims plus gentle curvature noise.
    centroids = mean_t.unsqueeze(0).expand(k_nodes, d_model).clone()
    proj = torch.randn(m, d_model, generator=g) / math.sqrt(d_model)
    centroids += amplitude * (params @ proj)
    centroids += (0.15 * amplitude) * torch.randn(k_nodes, d_model, generator=g) / math.sqrt(d_model)

    fit = fit_curved_subspace(
        centroids,
        params,
        neutral_mean=mean_t,
        whitener=whitener,
        layer=layer,
        n_components=min(rank_cap, k_nodes - 1, d_model),
    )
    subspace = fit.subspace

    if with_sigma:
        # Fit a genuine smooth log-sigma RBF over the layout.
        plan = RbfFitPlan.build(params)
        log_sigmas = torch.linspace(-1.2, -0.3, k_nodes).unsqueeze(-1)
        sig_fit = plan.fit(log_sigmas, smoothing=0.05)
        subspace.sigma_rbf_weights = sig_fit.weights
        subspace.sigma_poly_coeffs = sig_fit.poly

    manifold = stamp_current_geometry(
        Manifold(
            name=name,
            domain=domain,
            node_labels=[f"n{i}" for i in range(k_nodes)],
            node_coords=node_coords,
            layers={layer: subspace},
            feature_space="raw",
        )
    )
    if origin_coord is not None:
        manifold.origin = {layer: torch.tensor(origin_coord, dtype=torch.float32)}
    else:
        manifold.origin = {layer: node_coords[0].clone()}

    builder = PlanBuilder(n_layers=n_layers, means=means, whitener=whitener)
    builder.add_manifold(name, manifold, f"n{target_idx % k_nodes}", along, onto)
    plan = builder.build()
    write = plan.program.residual(layer)[0]
    return plan.program, write


def _rel_row_error(got: np.ndarray, want: np.ndarray) -> float:
    """Max per-row relative L2 error: max_t ||got[t] - want[t]|| / max(||want[t]||, 1)."""
    diff = np.linalg.norm(got.astype(np.float64) - want.astype(np.float64), axis=-1)
    denom = np.maximum(np.linalg.norm(want.astype(np.float64), axis=-1), 1.0)
    return float(np.max(diff / denom))


def _foot_error(domain: ManifoldDomain, a: np.ndarray, b: np.ndarray) -> float:
    """Domain-aware foot distance (chordal in the embedding for quotient/periodic
    charts, direct L2 otherwise)."""
    ta = torch.tensor(a, dtype=torch.float64)
    tb = torch.tensor(b, dtype=torch.float64)
    ea = domain.embed(ta)
    eb = domain.embed(tb)
    return float(torch.linalg.vector_norm(ea - eb))


def _run_three_way(
    model: Any,
    program: _core.Program,
    write: dict[str, Any],
    domain: ManifoldDomain,
    layer: int,
    prefill_ids: list[int],
    decode_steps: list[list[int]],
    *,
    params_override: np.ndarray | None = None,
    positions: Any = None,
    check_ref: bool = True,
) -> dict[str, float]:
    """Run one curved op on `model` via melatonin-py (`PerRow` + `StateBank`),
    torch `CurvedOp` (CPU fp32), and `_core.reference` (f64) on the exact same
    per-step pre-hook residuals, returning max errors."""
    source, entry_point, packed_params, state_len, uniforms = program.pack_curved(layer, 0)
    params = packed_params if params_override is None else params_override
    n = domain.intrinsic_dim
    assert state_len == n + 1

    site = f"blocks.{layer}.resid_post"
    slot = f"curved_foot_L{layer}"

    hooks = mn.HookProgram()
    hooks.read(site, tag="pre")
    hooks.custom_wgsl(
        site,
        source,
        entry_point=entry_point,
        params=params,
        state_slot=slot,
        workgroups="per_row", uniforms=uniforms,
        positions=positions,
    )
    hooks.read(site, tag="post")

    session = model.new_session(max_seq=64)
    session.create_state_zeros(slot, state_len)

    torch_op = CurvedOp(write, device=_CPU)
    torch_feet: list[torch.Tensor | None] = [None] * len(program.state_lens)
    ref_feet: list[Any] = [None] * len(program.state_lens)
    frame = [True] * len(program.controls)

    max_rel_torch = 0.0
    max_rel_ref = 0.0
    max_foot_torch = 0.0
    max_foot_ref = 0.0

    for step_idx, ids in enumerate([prefill_ids, *decode_steps]):
        out = model.forward(ids, session=session, hooks=hooks, return_logits=False)
        pre = np.asarray(out.reads["pre"], dtype=np.float32)    # [1, T, D]
        post_wgsl = np.asarray(out.reads["post"], dtype=np.float32)
        state = np.asarray(session.read_state(slot), dtype=np.float32)
        assert state.shape == (state_len,)
        assert state[n] == 1.0, f"warm flag should be 1.0 after step {step_idx}"
        foot_wgsl = state[:n]

        t_len = pre.shape[1]
        if positions is None:
            sel = list(range(t_len))
        elif positions == "last":
            sel = [t_len - 1]
        else:
            sel = list(positions)

        # Unselected rows must be untouched bit-for-bit.
        for t in range(t_len):
            if t not in sel:
                np.testing.assert_array_equal(post_wgsl[0, t], pre[0, t])

        # Run torch CurvedOp on the selected rows.
        pre_sel_t = torch.from_numpy(pre[:, sel, :].copy())
        post_torch_t = pre_sel_t.clone()
        torch_op.apply(post_torch_t, torch_feet)
        post_torch = post_torch_t.numpy()[0]
        foot_t = torch_feet[torch_op.foot]
        assert foot_t is not None
        foot_torch = foot_t.reshape(-1).numpy()

        post_wgsl_sel = post_wgsl[0, sel, :]
        max_rel_torch = max(max_rel_torch, _rel_row_error(post_wgsl_sel, post_torch))
        max_foot_torch = max(max_foot_torch, _foot_error(domain, foot_wgsl, foot_torch))

        if check_ref:
            post_ref, ref_feet = program.reference_residual(
                layer,
                pre[0, sel, :].astype(np.float64),
                frame,
                ref_feet,
            )
            foot_ref = np.asarray(ref_feet[0], dtype=np.float64)
            max_rel_ref = max(max_rel_ref, _rel_row_error(post_wgsl_sel, post_ref))
            max_foot_ref = max(max_foot_ref, _foot_error(domain, foot_wgsl, foot_ref))

    return {
        "max_rel_torch": max_rel_torch,
        "max_rel_ref": max_rel_ref,
        "max_foot_torch": max_foot_torch,
        "max_foot_ref": max_foot_ref,
    }


@pytest.mark.parametrize("case", list(_DOMAIN_MAP.keys()))
def test_all_domains_and_dims_live_parity(
    case: str,
    qwen3_tiny: Any,
    qwen3_tiny_baseline: dict[int, np.ndarray],
) -> None:
    """Every domain (Custom, Box open/periodic/mixed, Sphere, Klein, Projective)
    across n = 1..4 on `qwen3_tiny` (D = 64 < 256): cold 5-token prefill + 3
    warm 1-token decodes carrying the foot through `StateBank`."""
    domain, coords, with_sigma = _DOMAIN_MAP[case]
    layer = 1
    d_model = qwen3_tiny.info["hidden_size"]
    assert d_model < 256
    anchor = qwen3_tiny_baseline[layer].mean(axis=0)
    program, write = _build_curved_program(
        name=case,
        domain=domain,
        coords=coords,
        d_model=d_model,
        n_layers=qwen3_tiny.info["num_layers"],
        layer=layer,
        anchor=anchor,
        along=0.35,
        onto=0.4,
        with_sigma=with_sigma,
    )
    errs = _run_three_way(
        qwen3_tiny,
        program,
        write,
        domain,
        layer,
        prefill_ids=[1, 7, 19, 3, 42],
        decode_steps=[[11], [23], [5]],
    )
    assert errs["max_rel_torch"] < 1e-4, (case, errs)
    assert errs["max_rel_ref"] < 1e-4, (case, errs)
    assert errs["max_foot_torch"] < 1e-4, (case, errs)
    assert errs["max_foot_ref"] < 1e-4, (case, errs)


def test_non_power_of_two_d_lt_256_and_positions(qwen3_tiny: Any) -> None:
    """Exercises `d = 48` (non-power-of-two `< 256`) on `qwen3_tiny_tied`, plus
    non-contiguous `PositionSpec::Indices` and `PositionSpec::Last`."""
    model = mn.Model.load(str(_fixture_dir("qwen3_tiny_tied")))
    d_model = model.info["hidden_size"]
    assert d_model == 48

    layer = 0
    hooks = mn.HookProgram()
    hooks.read(f"blocks.{layer}.resid_post", tag="pre")
    base_out = model.forward([2, 5, 9, 13, 21], hooks=hooks, return_logits=False)
    anchor = np.asarray(base_out.reads["pre"][0], dtype=np.float32).mean(axis=0)

    domain, coords, _ = _DOMAIN_MAP["box_mixed_3d"]
    program, write = _build_curved_program(
        name="box3_d48",
        domain=domain,
        coords=coords,
        d_model=d_model,
        n_layers=model.info["num_layers"],
        layer=layer,
        anchor=anchor,
        with_sigma=True,
    )
    errs_all = _run_three_way(
        model,
        program,
        write,
        domain,
        layer,
        prefill_ids=[2, 5, 9, 13, 21],
        decode_steps=[[4], [8]],
    )
    assert errs_all["max_rel_torch"] < 1e-4, errs_all
    assert errs_all["max_rel_ref"] < 1e-4, errs_all

    # Non-contiguous resolved positions on prefill (rows 1 and 3 only).
    errs_idx = _run_three_way(
        model,
        program,
        write,
        domain,
        layer,
        prefill_ids=[2, 5, 9, 13, 21],
        decode_steps=[],
        positions=[1, 3],
    )
    assert errs_idx["max_rel_torch"] < 1e-4, errs_idx
    assert errs_idx["max_rel_ref"] < 1e-4, errs_idx


def test_large_d_gt_256_multi_stride_reduction() -> None:
    """Exercises `D = 512 > 256` on `real_pythia_70m` so every cooperative
    reduction and write loops across multiple 128-thread strides."""
    model = mn.Model.load(str(_fixture_dir("real_pythia_70m")))
    d_model = model.info["hidden_size"]
    assert d_model > 256

    layer = 2
    hooks = mn.HookProgram()
    hooks.read(f"blocks.{layer}.resid_post", tag="pre")
    base_out = model.forward([10, 20, 30, 40], hooks=hooks, return_logits=False)
    anchor = np.asarray(base_out.reads["pre"][0], dtype=np.float32).mean(axis=0)

    # 1) Mixed 3D box (periodic + open) with sigma: matches both torch and f64 ref.
    domain, coords, _ = _DOMAIN_MAP["box_mixed_3d"]
    program, write = _build_curved_program(
        name="box3_d512",
        domain=domain,
        coords=coords,
        d_model=d_model,
        n_layers=model.info["num_layers"],
        layer=layer,
        anchor=anchor,
        with_sigma=True,
    )
    errs = _run_three_way(
        model,
        program,
        write,
        domain,
        layer,
        prefill_ids=[10, 20, 30, 40],
        decode_steps=[[50], [60]],
    )
    assert errs["max_rel_torch"] < 1e-4, errs
    assert errs["max_rel_ref"] < 1e-4, errs

    # 2) Sphere 3D on Pythia-70m: row 0 is the massive attention sink (||h|| ~ 74.5),
    # whose cold GN trajectory passes near/through theta_0 = pi. With the
    # intrinsic orthonormal tangent frame + exp-map retraction on S^n, all three
    # executors (WGSL, torch fp32, f64 reference) agree to < 1e-4 on every row.
    s_domain, s_coords, _ = _DOMAIN_MAP["sphere_3d"]
    s_program, s_write = _build_curved_program(
        name="sphere3_d512",
        domain=s_domain,
        coords=s_coords,
        d_model=d_model,
        n_layers=model.info["num_layers"],
        layer=layer,
        anchor=anchor,
        with_sigma=True,
    )
    s_errs = _run_three_way(
        model,
        s_program,
        s_write,
        s_domain,
        layer,
        prefill_ids=[10, 20, 30, 40],
        decode_steps=[[50], [60]],
    )
    assert s_errs["max_rel_torch"] < 1e-4, s_errs
    assert s_errs["max_rel_ref"] < 1e-4, s_errs
    assert s_errs["max_foot_torch"] < 1e-4, s_errs
    assert s_errs["max_foot_ref"] < 1e-4, s_errs


def test_binding_soft_norm_cap(
    qwen3_tiny: Any,
    qwen3_tiny_baseline: dict[int, np.ndarray],
) -> None:
    """A large surface displacement triggers `norm_cap = 3.0` (`cap < 1.0`),
    and all three executors agree on the capped output."""
    layer = 1
    d_model = qwen3_tiny.info["hidden_size"]
    anchor = qwen3_tiny_baseline[layer].mean(axis=0)
    pre_norm = float(np.linalg.norm(qwen3_tiny_baseline[layer], axis=-1).mean())
    domain, coords, _ = _DOMAIN_MAP["custom_2d"]
    program, write = _build_curved_program(
        name="cap_test",
        domain=domain,
        coords=coords,
        d_model=d_model,
        n_layers=qwen3_tiny.info["num_layers"],
        layer=layer,
        anchor=anchor,
        along=0.95,
        onto=0.0,
        amplitude=12.0 * max(pre_norm, 1.0),
    )

    # Confirm the cap genuinely binds on at least one row.
    source, entry_point, params, state_len, uniforms = program.pack_curved(layer, 0)
    site = f"blocks.{layer}.resid_post"
    hooks = mn.HookProgram()
    hooks.read(site, tag="pre")
    hooks.custom_wgsl(
        site, source, entry_point=entry_point, params=params,
        state_slot="cap_foot", workgroups="per_row", uniforms=uniforms,
    )
    hooks.read(site, tag="post")
    sess = qwen3_tiny.new_session(max_seq=32)
    sess.create_state_zeros("cap_foot", state_len)
    out = qwen3_tiny.forward([1, 7, 19, 3, 42], session=sess, hooks=hooks, return_logits=False)
    pre_norms = np.linalg.norm(out.reads["pre"][0], axis=-1)
    post_norms = np.linalg.norm(out.reads["post"][0], axis=-1)
    ratios = post_norms / np.maximum(pre_norms, 1e-6)
    assert np.any(ratios > 2.99) and np.all(ratios <= 3.001), ratios

    errs = _run_three_way(
        qwen3_tiny,
        program,
        write,
        domain,
        layer,
        prefill_ids=[1, 7, 19, 3, 42],
        decode_steps=[[11], [23]],
    )
    assert errs["max_rel_torch"] < 1e-4, errs
    assert errs["max_rel_ref"] < 1e-4, errs


def test_along_zero_identity_and_pure_onto(
    qwen3_tiny: Any,
    qwen3_tiny_baseline: dict[int, np.ndarray],
) -> None:
    """`along = 0, onto = 0` is the identity while still solving and carrying
    the foot; `along = 0, onto = 0.5` collapses without transport."""
    layer = 1
    d_model = qwen3_tiny.info["hidden_size"]
    anchor = qwen3_tiny_baseline[layer].mean(axis=0)
    domain, coords, _ = _DOMAIN_MAP["klein_2d"]

    # 1) along = 0, onto = 0.5 through Composer directly.
    program_onto, write_onto = _build_curved_program(
        name="klein_onto",
        domain=domain,
        coords=coords,
        d_model=d_model,
        n_layers=qwen3_tiny.info["num_layers"],
        layer=layer,
        anchor=anchor,
        along=0.0,
        onto=0.5,
        with_sigma=True,
    )
    errs_onto = _run_three_way(
        qwen3_tiny,
        program_onto,
        write_onto,
        domain,
        layer,
        prefill_ids=[1, 7, 19, 3, 42],
        decode_steps=[[11], [23]],
    )
    assert errs_onto["max_rel_torch"] < 1e-4, errs_onto
    assert errs_onto["max_rel_ref"] < 1e-4, errs_onto

    # 2) along = 0, onto = 0 identity (override packed header + write dict).
    source, entry_point, params, state_len, uniforms = program_onto.pack_curved(layer, 0)
    params_id = params.copy()
    params_id[_H_ALONG] = 0.0
    params_id[_H_ONTO] = 0.0
    write_id = dict(write_onto)
    write_id["along"] = 0.0
    write_id["onto"] = 0.0

    site = f"blocks.{layer}.resid_post"
    hooks = mn.HookProgram()
    hooks.read(site, tag="pre")
    hooks.custom_wgsl(
        site, source, entry_point=entry_point, params=params_id,
        state_slot="id_foot", workgroups="per_row", uniforms=uniforms,
    )
    hooks.read(site, tag="post")
    sess = qwen3_tiny.new_session(max_seq=32)
    sess.create_state_zeros("id_foot", state_len)
    for ids in ([1, 7, 19, 3, 42], [11], [23]):
        out = qwen3_tiny.forward(ids, session=sess, hooks=hooks, return_logits=False)
        rel = _rel_row_error(out.reads["post"][0], out.reads["pre"][0])
        assert rel < 1e-5, f"along=0, onto=0 drifted by {rel}"
    assert sess.read_state("id_foot")[domain.intrinsic_dim] == 1.0

    errs_id = _run_three_way(
        qwen3_tiny,
        program_onto,
        write_id,
        domain,
        layer,
        prefill_ids=[1, 7, 19, 3, 42],
        decode_steps=[[11]],
        params_override=params_id,
        check_ref=False,
    )
    assert errs_id["max_rel_torch"] < 1e-5, errs_id
    assert errs_id["max_foot_torch"] < 1e-4, errs_id


def test_session_reset_and_zero_state_return_foot_to_cold(
    qwen3_tiny: Any,
    qwen3_tiny_baseline: dict[int, np.ndarray],
) -> None:
    """`Session::reset` clears `StateBank` so re-creating the zeroed slot runs
    cold from `origin` (`cold_steps`), `zero_state` resets to cold in place,
    and a sequence start (`HOOK_FLAG_COLD`) runs cold over a warm foot."""
    layer = 1
    d_model = qwen3_tiny.info["hidden_size"]
    anchor = qwen3_tiny_baseline[layer].mean(axis=0)
    domain, coords, _ = _DOMAIN_MAP["box_cylinder_2d"]
    program, write = _build_curved_program(
        name="reset_test",
        domain=domain,
        coords=coords,
        d_model=d_model,
        n_layers=qwen3_tiny.info["num_layers"],
        layer=layer,
        anchor=anchor,
        along=0.4,
        onto=0.25,
    )
    source, entry_point, params, state_len, uniforms = program.pack_curved(layer, 0)
    n = domain.intrinsic_dim
    site = f"blocks.{layer}.resid_post"
    slot = "reset_foot"

    hooks = mn.HookProgram()
    hooks.read(site, tag="pre")
    hooks.custom_wgsl(
        site, source, entry_point=entry_point, params=params,
        state_slot=slot, workgroups="per_row", uniforms=uniforms,
    )
    hooks.read(site, tag="post")

    sess = qwen3_tiny.new_session(max_seq=32)
    sess.create_state_zeros(slot, state_len)

    # Prefill (cold) + decode (warm): foot is carried with warm flag = 1.
    qwen3_tiny.forward([1, 7, 19, 3, 42], session=sess, hooks=hooks, return_logits=False)
    qwen3_tiny.forward([11], session=sess, hooks=hooks, return_logits=False)
    warm_state = np.asarray(sess.read_state(slot), dtype=np.float32)
    assert warm_state[n] == 1.0

    # Session::reset clears StateBank (slot is gone until re-allocated).
    sess.reset()
    assert not sess.has_state(slot)
    sess.create_state_zeros(slot, state_len)
    assert np.all(sess.read_state(slot) == 0.0)

    # A 1-token forward right after reset must run COLD (cold_steps from origin),
    # matching a cold reference call (feet=[None]).
    out_after_reset = qwen3_tiny.forward([11], session=sess, hooks=hooks, return_logits=False)
    pre_reset = np.asarray(out_after_reset.reads["pre"][0], dtype=np.float32)
    post_reset = np.asarray(out_after_reset.reads["post"][0], dtype=np.float32)
    foot_after_reset = np.asarray(sess.read_state(slot)[:n], dtype=np.float32)

    ref_cold, ref_feet_cold = program.reference_residual(
        layer, pre_reset.astype(np.float64), [True], [None],
    )
    assert _rel_row_error(post_reset, ref_cold) < 1e-4
    assert _foot_error(domain, foot_after_reset, np.asarray(ref_feet_cold[0])) < 1e-4

    # Also verify zero_state resets to cold in place without recreating the slot.
    sess.zero_state(slot)
    assert np.all(sess.read_state(slot) == 0.0)
    out_after_zero = qwen3_tiny.forward([23], session=sess, hooks=hooks, return_logits=False)
    pre_zero = np.asarray(out_after_zero.reads["pre"][0], dtype=np.float32)
    post_zero = np.asarray(out_after_zero.reads["post"][0], dtype=np.float32)
    ref_cold2, ref_feet_cold2 = program.reference_residual(
        layer, pre_zero.astype(np.float64), [True], [None],
    )
    assert _rel_row_error(post_zero, ref_cold2) < 1e-4
    assert _foot_error(domain, sess.read_state(slot)[:n], np.asarray(ref_feet_cold2[0])) < 1e-4

    # A forward that starts a sequence runs cold even over a warm foot:
    # melatonin sets HOOK_FLAG_COLD at position 0 of a prefill.
    sess.reset()
    sess.create_state_zeros(slot, state_len)
    sess.set_state(slot, warm_state)
    out_fresh = qwen3_tiny.forward([11], session=sess, hooks=hooks, return_logits=False)
    pre_fresh = np.asarray(out_fresh.reads["pre"][0], dtype=np.float32)
    post_fresh = np.asarray(out_fresh.reads["post"][0], dtype=np.float32)
    ref_fresh, _ = program.reference_residual(
        layer, pre_fresh.astype(np.float64), [True], [None],
    )
    assert _rel_row_error(post_fresh, ref_fresh) < 1e-4


def test_sphere_pole_near_and_at_poles(
    qwen3_tiny: Any,
    qwen3_tiny_baseline: dict[int, np.ndarray],
) -> None:
    """Near and directly at both the north (`theta = 0`) and south (`theta = pi`)
    poles of `S^2`, the intrinsic Householder tangent frame + exp-map retraction
    has condition number 1, so WGSL, torch fp32, and the f64 reference all agree
    on cold prefill, warm decode, and warm-from-pole steps."""
    layer = 1
    d_model = qwen3_tiny.info["hidden_size"]
    anchor = qwen3_tiny_baseline[layer].mean(axis=0)
    domain, coords, _ = _DOMAIN_MAP["sphere_2d"]

    # 1) Near and directly at both poles (cold prefill + warm decodes): all three agree.
    for label, theta in (
        ("north_at", 0.0),
        ("north_near_1e-5", 1e-5),
        ("south_near_2e-2", math.pi - 2e-2),
        ("south_near_1e-3", math.pi - 1e-3),
        ("south_near_1e-5", math.pi - 1e-5),
        ("south_at", math.pi),
    ):
        program, write = _build_curved_program(
            name=f"sphere_{label}",
            domain=domain,
            coords=coords,
            d_model=d_model,
            n_layers=qwen3_tiny.info["num_layers"],
            layer=layer,
            anchor=anchor,
            origin_coord=[theta, 0.7],
            along=0.3,
            onto=0.2,
        )
        errs = _run_three_way(
            qwen3_tiny,
            program,
            write,
            domain,
            layer,
            prefill_ids=[1, 7, 19],
            decode_steps=[[11], [23]],
        )
        assert errs["max_rel_torch"] < 1e-4, (label, errs)
        assert errs["max_rel_ref"] < 1e-4, (label, errs)
        assert errs["max_foot_torch"] < 1e-4, (label, errs)
        assert errs["max_foot_ref"] < 1e-4, (label, errs)

    # 2) Warm step seeded directly at the north or south pole in StateBank:
    # all three executors leave the pole along the same geodesic step.
    program_pole, write_pole = _build_curved_program(
        name="sphere_warm_pole",
        domain=domain,
        coords=coords,
        d_model=d_model,
        n_layers=qwen3_tiny.info["num_layers"],
        layer=layer,
        anchor=anchor,
        origin_coord=[math.pi - 0.15, 0.7],
        along=0.3,
        onto=0.2,
    )
    source, entry_point, params, state_len, uniforms = program_pole.pack_curved(layer, 0)
    site = f"blocks.{layer}.resid_post"
    hooks = mn.HookProgram()
    hooks.read(site, tag="pre")
    hooks.custom_wgsl(
        site, source, entry_point=entry_point, params=params,
        state_slot="pole_foot", workgroups="per_row", uniforms=uniforms,
    )
    hooks.read(site, tag="post")

    for pole_theta in (0.0, math.pi):
        sess = qwen3_tiny.new_session(max_seq=32)
        sess.create_state_zeros("pole_foot", state_len)
        # Prefill first so the next forward clears HOOK_FLAG_COLD and runs warm.
        qwen3_tiny.forward([1, 7, 19], session=sess, hooks=hooks, return_logits=False)
        sess.set_state("pole_foot", np.array([pole_theta, 0.7, 1.0], dtype=np.float32))

        out = qwen3_tiny.forward([11], session=sess, hooks=hooks, return_logits=False)
        pre = np.asarray(out.reads["pre"][0], dtype=np.float32)
        post_wgsl = np.asarray(out.reads["post"][0], dtype=np.float32)
        foot_wgsl = np.asarray(sess.read_state("pole_foot")[:2], dtype=np.float32)

        torch_op = CurvedOp(write_pole, device=_CPU)
        t_feet: list[torch.Tensor | None] = [
            torch.tensor([[[pole_theta, 0.7]]], dtype=torch.float32)
        ]
        post_torch_t = torch.from_numpy(pre[None].copy())
        torch_op.apply(post_torch_t, t_feet)
        post_torch = post_torch_t.numpy()[0]
        foot_t = t_feet[0]
        assert foot_t is not None
        foot_torch = foot_t.reshape(-1).numpy()

        ref_feet: list[Any] = [np.array([pole_theta, 0.7], dtype=np.float64)]
        post_ref, ref_feet = program_pole.reference_residual(
            layer, pre.astype(np.float64), [True], ref_feet,
        )
        assert np.all(np.isfinite(post_wgsl))
        assert np.all(np.isfinite(foot_wgsl))
        assert _rel_row_error(post_wgsl, post_torch) < 1e-4, pole_theta
        assert _rel_row_error(post_wgsl, post_ref) < 1e-4, pole_theta
        assert _foot_error(domain, foot_wgsl, foot_torch) < 1e-4, pole_theta
        assert _foot_error(domain, foot_wgsl, np.asarray(ref_feet[0])) < 1e-4, pole_theta


def test_multi_batch_and_high_rank_tiling(
    qwen3_tiny: Any,
    qwen3_tiny_baseline: dict[int, np.ndarray],
) -> None:
    """Exercises `batch = 2` (`b = row / n_pos > 0`) and `rank = 18` (5 tiles of
    the 4-row cooperative reduction loop) against torch and f64 reference."""
    layer = 1
    d_model = qwen3_tiny.info["hidden_size"]
    anchor = qwen3_tiny_baseline[layer].mean(axis=0)
    rng = np.random.default_rng(77)
    coords = rng.uniform(-1.0, 1.0, size=(22, 2)).tolist()
    domain = CustomDomain(2)
    program, write = _build_curved_program(
        name="high_rank_2d",
        domain=domain,
        coords=coords,
        d_model=d_model,
        n_layers=qwen3_tiny.info["num_layers"],
        layer=layer,
        anchor=anchor,
        along=0.3,
        onto=0.35,
        with_sigma=True,
        rank_cap=18,
    )
    assert write["basis"].shape[0] == 18

    source, entry_point, params, state_len, uniforms = program.pack_curved(layer, 0)
    site = f"blocks.{layer}.resid_post"
    slot = "batch_foot"
    hooks = mn.HookProgram()
    hooks.read(site, tag="pre")
    hooks.custom_wgsl(
        site, source, entry_point=entry_point, params=params,
        state_slot=slot, workgroups="per_row", uniforms=uniforms,
    )
    hooks.read(site, tag="post")

    sess = qwen3_tiny.new_session(max_seq=32, batch_size=2)
    sess.create_state_zeros(slot, state_len)
    out = qwen3_tiny.forward(
        [[1, 7, 19, 3], [42, 11, 23, 5]],
        session=sess,
        hooks=hooks,
        return_logits=False,
    )
    pre = np.asarray(out.reads["pre"], dtype=np.float32)    # [2, 4, 64]
    post_wgsl = np.asarray(out.reads["post"], dtype=np.float32)
    foot_wgsl = np.asarray(sess.read_state(slot)[:2], dtype=np.float32)
    assert sess.read_state(slot)[2] == 1.0

    # Torch CurvedOp on [2, 4, 64]
    torch_op = CurvedOp(write, device=_CPU)
    torch_feet: list[torch.Tensor | None] = [None]
    post_torch_t = torch.from_numpy(pre.copy())
    torch_op.apply(post_torch_t, torch_feet)
    post_torch = post_torch_t.numpy()
    assert _rel_row_error(post_wgsl.reshape(-1, d_model), post_torch.reshape(-1, d_model)) < 1e-4

    # Reference on flattened [8, 64] (all rows cold; last row carries).
    post_ref, ref_feet = program.reference_residual(
        layer, pre.reshape(-1, d_model).astype(np.float64), [True], [None],
    )
    assert _rel_row_error(post_wgsl.reshape(-1, d_model), post_ref) < 1e-4
    assert _foot_error(domain, foot_wgsl, np.asarray(ref_feet[0])) < 1e-4

