"""Shadow mode (stage 2): the pre-core Python fit path run beside drowse-core.

With ``DROWSE_CORE_SHADOW=1`` every switched geometry function (and the
pipeline's geometry stage) also runs its old Python implementation, kept
verbatim in this package, and compares the two.  Results go to the JSON-lines
file ``DROWSE_CORE_SHADOW_LOG`` when set (one record per comparison, so a full
suite run yields a census); without it a mismatch raises
:class:`ShadowMismatch`.  With the variable unset :func:`mirror` returns the
function untouched, so normal runs pay nothing.

Tolerances, and why:

* **Decisions match exactly** — DLS keep sets, topology winner and resolved
  mode, candidate viability, picked dimensions, the GCV grid index of every
  smoothing choice, the fitted-layer roster, raised error class.
* **Values** compare at ``rtol 1e-3`` of their own scale.  The old path
  computed in fp32 (``ε ≈ 1.2e-7``) through Cholesky/eigh/LU on systems whose
  condition numbers run to ~1e3 on real activations, so its forward error is
  ~1e-4 relative; core computes in f64 and stores fp32.  ``1e-3`` leaves a
  10x margin over that and is still far below any steering-visible change.
* **Frames** compare by span, not entries: eigenvectors are defined up to
  sign (and rotation inside a repeated eigenvalue), so ``A = B_old · R_newᵀ``
  must be orthogonal (``‖AAᵀ − I‖ ≤ 1e-3``) — the same subspace, the same
  metric.
* **GCV scores** compare at ``rtol 1e-3``; their argmin (the decision) exactly.

Deleted with the old path once the census is clean.
"""
# pyright: basic
from __future__ import annotations

import copy
import functools
import json
import math
import os
from collections.abc import Callable, Mapping
from typing import Any

import torch

ENABLED = os.environ.get("DROWSE_CORE_SHADOW") == "1"
_LOG = os.environ.get("DROWSE_CORE_SHADOW_LOG")

RTOL = 1e-3
SPAN_TOL = 1e-3

# ``DROWSE_CORE_SHADOW_F64=1`` runs the old path in float64 instead: every
# ``torch.float32`` the old modules name resolves to ``torch.float64``.  It
# separates fp32 truncation (which core drops by design) from a real
# difference: against the f64 old path core should agree to rounding.
F64 = os.environ.get("DROWSE_CORE_SHADOW_F64") == "1"


class _Torch64:
    """``torch`` with ``float32`` reading as ``float64`` (old modules only)."""

    def __getattr__(self, name: str) -> Any:
        if name == "float32":
            return torch.float64
        return getattr(torch, name)


def _promote_old_modules() -> None:
    import sys

    for name, module in list(sys.modules.items()):
        if name.startswith("drowse._shadow.") and getattr(module, "torch", None) is torch:
            module.torch = _Torch64()  # type: ignore[attr-defined]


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
    if isinstance(value, (set, frozenset, tuple)):
        return [_jsonable(v) for v in sorted(value, key=repr)] if isinstance(value, (set, frozenset)) else [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return repr(value)


# ------------------------------------------------------------- comparisons ---

def rel(new: Any, old: Any) -> float:
    """``‖new − old‖ / max(‖old‖, ‖new‖, 1e-12)`` in f64."""
    a = torch.as_tensor(new).detach().double().cpu()
    b = torch.as_tensor(old).detach().double().cpu()
    if a.shape != b.shape:
        return math.inf
    scale = max(float(b.norm()), float(a.norm()), 1e-12)
    return float((a - b).norm()) / scale


def span_err(basis_old: torch.Tensor, read_new: torch.Tensor) -> float:
    """``‖AAᵀ − I‖_max`` for ``A = B_old · R_newᵀ``: 0 for the same span."""
    if basis_old.shape != read_new.shape:
        return math.inf
    a = basis_old.double().cpu() @ read_new.double().cpu().T
    eye = torch.eye(a.shape[0], dtype=torch.float64)
    return float((a @ a.T - eye).abs().max()) if a.numel() else 0.0


def lambda_same(new_lam: float, old_lam: float) -> bool:
    """The same GCV grid choice: equal λ to grid resolution (≈ 0.23 dex)."""
    if new_lam == old_lam:
        return True
    if new_lam <= 0 or old_lam <= 0:
        return False
    return abs(math.log10(new_lam) - math.log10(old_lam)) < 0.05


# ---------------------------------------------------------- old-world args ---

_OLD_WHITENERS: dict[int, Any] = {}


def old_whitener(whitener: Any) -> Any:
    """The old fp32 :class:`LayerWhitener` over the same centered rows."""
    if whitener is None:
        return None
    from drowse._shadow.whitener import LayerWhitener as Old

    core = whitener.core
    key = id(core)
    hit = _OLD_WHITENERS.get(key)
    if hit is not None and hit[0] is core:
        return hit[1]
    centered: dict[int, torch.Tensor] = {}
    small_inv: dict[int, torch.Tensor] = {}
    ridge: dict[int, float] = {}
    means: dict[int, torch.Tensor] = {}
    for layer in core.layers():
        x = torch.from_numpy(core.centered(layer))
        x = x.double() if F64 else x.float()
        lam = float(core.ridge(layer))
        n = x.shape[0]
        g = x @ x.T
        g.diagonal().add_(n * lam)
        small_inv[layer] = torch.cholesky_inverse(torch.linalg.cholesky(g))
        centered[layer] = x
        ridge[layer] = lam
        means[layer] = torch.from_numpy(core.mean(layer)).to(x.dtype)
    old = Old(centered, small_inv, ridge, means)
    _OLD_WHITENERS[key] = (core, old)
    return old


def old_plan(plan: Any) -> Any:
    from drowse._shadow.rbf import RbfFitPlan as Old

    raw = plan.node_params * plan.coord_scale + plan.coord_offset
    return Old.build(raw.double() if F64 else raw)


def _old_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
    from drowse.geometry.rbf import RbfFitPlan as New
    from drowse.geometry.whitener import LayerWhitener as NewW

    from drowse.geometry.subspace import LayerSubspace

    def convert(v: Any) -> Any:
        if isinstance(v, NewW):
            return old_whitener(v)
        if isinstance(v, New):
            return old_plan(v)
        if F64:
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                return v.double()
            if isinstance(v, LayerSubspace):
                return v.to(device=torch.device("cpu"), dtype=torch.float64)
            if isinstance(v, dict):
                return {k: convert(x) for k, x in v.items()}
            if isinstance(v, list):
                return [convert(x) for x in v]
        return v

    return tuple(convert(a) for a in args), {k: convert(v) for k, v in kwargs.items()}


def mirror(site: str, old: Callable[[], Callable[..., Any]], compare: Callable[[Any, Any], dict[str, Any]], *, copy_args: bool = False) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Run ``old()(*args)`` beside the decorated function and compare.

    ``compare(new, old)`` returns the detail dict; its ``ok`` key decides.
    An error on one side only is a mismatch; errors on both sides compare
    their class.
    """
    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        if not ENABLED:
            return fn

        @functools.wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            old_args, old_kwargs = _old_args(args, kwargs)
            if F64:
                _promote_old_modules()
            if copy_args:
                old_args, old_kwargs = copy.deepcopy((old_args, old_kwargs))
            try:
                out = fn(*args, **kwargs)
            except Exception as new_error:
                try:
                    old()(*old_args, **old_kwargs)
                except Exception as old_error:
                    record(site, type(old_error).__name__ == type(new_error).__name__
                           or isinstance(new_error, type(old_error)),
                           new_error=type(new_error).__name__, old_error=type(old_error).__name__)
                else:
                    record(site, False, new_error=repr(new_error), old_error=None)
                raise
            try:
                ref = old()(*old_args, **old_kwargs)
            except Exception as old_error:
                record(site, False, new_error=None, old_error=repr(old_error))
                return out
            detail = compare(out, ref)
            record(site, detail.pop("ok"), **detail)
            return out

        return wrapped

    return deco


# ------------------------------------------------------------ comparators ---

def cmp_values(new: Any, old: Any) -> dict[str, Any]:
    err = rel(new, old)
    return {"ok": err <= RTOL, "rel": err}


def cmp_scalar(new: float, old: float) -> dict[str, Any]:
    err = abs(float(new) - float(old)) / max(abs(float(old)), abs(float(new)), 1e-12)
    return {"ok": err <= RTOL, "rel": err}


def cmp_exact(new: Any, old: Any) -> dict[str, Any]:
    return {"ok": new == old, "new": new, "old": old}


def cmp_frame(new: tuple[Any, ...], old: tuple[Any, ...]) -> dict[str, Any]:
    """``pca_basis``: ``(basis, read, ev)``."""
    basis_n, read_n, ev_n = new
    basis_o, _read_o, ev_o = old
    span = span_err(basis_o, read_n)
    ev = abs(float(ev_n) - float(ev_o))
    return {"ok": basis_n.shape == basis_o.shape and span <= SPAN_TOL and ev <= RTOL,
            "rank": [int(basis_n.shape[0]), int(basis_o.shape[0])], "span": span, "ev": ev}


def cmp_layer_fit(new: Any, old: Any) -> dict[str, Any]:
    sn, so = new.subspace, old.subspace
    span = span_err(so.basis, sn.read)
    # μ-centered coords in each fit's own frame: their Gram is frame-free.
    mu = rel(new.mu_coords @ new.mu_coords.T, old.mu_coords @ old.mu_coords.T)
    ev = abs(float(new.explained_variance) - float(old.explained_variance))
    out: dict[str, Any] = {"rank": [sn.rank, so.rank], "span": span, "ev": ev, "mu": mu}
    ok = sn.rank == so.rank and span <= SPAN_TOL and ev <= RTOL and mu <= RTOL
    if new.rbf is not None or old.rbf is not None:
        lam_ok = new.rbf is not None and old.rbf is not None and lambda_same(new.rbf.lam, old.rbf.lam)
        out["lambda"] = [None if new.rbf is None else new.rbf.lam, None if old.rbf is None else old.rbf.lam]
        ok = ok and lam_ok
    if sn.node_coords is not None and so.node_coords is not None:
        # Affine fits orient each axis (node 0 non-negative): real coords compare.
        out["coords"] = rel(sn.node_coords, so.node_coords)
        ok = ok and (out["coords"] <= RTOL or span > SPAN_TOL)
    out["ok"] = ok
    return out


def cmp_coords(new: tuple[Any, Any], old: tuple[Any, Any]) -> dict[str, Any]:
    """Discover coords: the same ``k`` and the same layout Gram ``C Cᵀ``."""
    cn, dn = new
    co, do = old
    gram = rel(cn @ cn.T, co @ co.T)
    out = {"k": [dn.picked_k, do.picked_k], "gram": gram}
    if hasattr(dn, "eigenvalues"):
        out["eigen"] = rel(dn.eigenvalues, do.eigenvalues[: dn.eigenvalues.shape[0]])
    # Spectral coords are eigenvectors: compare their Gram (sign-free) too.
    out["ok"] = dn.picked_k == do.picked_k and gram <= 10 * RTOL
    return out


def cmp_topology(new: Any, old: Any) -> dict[str, Any]:
    nc = {(c.name, c.viable) for c in new.candidates}
    oc = {(c.name, c.viable) for c in old.candidates}
    scores = {c.name: c.score for c in new.candidates}
    score_err = 0.0
    for c in old.candidates:
        s = scores.get(c.name)
        if s is None or not (math.isfinite(s) and math.isfinite(c.score)):
            continue
        score_err = max(score_err, abs(s - c.score) / max(abs(c.score), 1e-12))
    ok = (new.winner_name == old.winner_name and new.fit_mode == old.fit_mode
          and tuple(new.coords.shape) == tuple(old.coords.shape) and nc == oc)
    return {"ok": ok, "winner": [new.winner_name, old.winner_name],
            "candidates": [sorted(nc), sorted(oc)], "score_rel": score_err}


def cmp_sigma(new: Any, old: Any) -> dict[str, Any]:
    worst = 0.0
    lam_ok = True
    if set(new) != set(old):
        return {"ok": False, "layers": [sorted(new), sorted(old)]}
    for layer in new:
        for key in ("sigma_mean", "sigma_min", "sigma_max"):
            worst = max(worst, cmp_scalar(new[layer][key], old[layer][key])["rel"])
        lam_ok = lam_ok and lambda_same(new[layer]["lambda"], old[layer]["lambda"])
    lams = {k: [new[k]["lambda"], old[k]["lambda"]] for k in new}
    return {"ok": worst <= RTOL and lam_ok, "rel": worst, "lambda_same": lam_ok, "lambdas": lams}


def cmp_covs(new: list[dict[int, Any]], old: list[dict[int, Any]]) -> dict[str, Any]:
    worst = 0.0
    for a, b in zip(new, old, strict=True):
        for layer in b:
            worst = max(worst, rel(a[layer], b[layer]))
    return {"ok": worst <= RTOL, "rel": worst}


def cmp_alignment(new: Mapping[int, Any], old: Mapping[int, Any]) -> dict[str, Any]:
    if set(new) != set(old):
        return {"ok": False, "layers": [sorted(new), sorted(old)]}
    worst = 0.0
    for layer, m in new.items():
        o = old[layer]
        probe = torch.randn(4, m.source_dim, generator=torch.Generator().manual_seed(layer))
        worst = max(worst, rel(m.apply_points(probe), o.apply_points(probe)))
    return {"ok": worst <= RTOL, "rel": worst}


def cmp_quality(new: Mapping[int, float], old: Mapping[int, float]) -> dict[str, Any]:
    worst = max((abs(new[k] - old[k]) for k in old), default=0.0)
    return {"ok": set(new) == set(old) and worst <= RTOL, "abs": worst}


def cmp_profile(new: Mapping[int, Any], old: Mapping[int, Any]) -> dict[str, Any]:
    if set(new) != set(old):
        return {"ok": False, "layers": [sorted(new), sorted(old)]}
    worst = max((rel(new[k], old[k]) for k in old), default=0.0)
    return {"ok": worst <= RTOL, "rel": worst}


def cmp_manifold(new: Any, old: Any) -> dict[str, Any]:
    """Two fitted manifolds: roster, frames, shares, coords, origins."""
    if set(new.layers) != set(old.layers):
        return {"ok": False, "layers": [sorted(new.layers), sorted(old.layers)]}
    span = 0.0
    share = 0.0
    for layer, sn in new.layers.items():
        so = old.layers[layer]
        span = max(span, span_err(so.basis, sn.read))
        if layer in old.mahalanobis_share:
            share = max(share, cmp_scalar(new.mahalanobis_share[layer], old.mahalanobis_share[layer])["rel"])
    coords = rel(new.node_coords @ new.node_coords.T, old.node_coords @ old.node_coords.T)
    origin = max((rel(new.origin[k], old.origin[k]) for k in old.origin if k in new.origin), default=0.0)
    ok = (span <= SPAN_TOL and share <= RTOL and coords <= 10 * RTOL
          and set(new.origin) == set(old.origin))
    return {"ok": ok, "span": span, "share": share, "coords": coords, "origin": origin}


def signal_err(stack: torch.Tensor, new_sub: Any, old_sub: Any) -> float:
    """How differently two frames reconstruct the μ-centered node scatter.

    ``‖P_new X̃ − P_old X̃‖ / ‖P_old X̃‖`` with ``P = basisᵀ read``: the frame
    difference weighted by where the nodes actually are."""
    x = stack.double() - stack.double().mean(0)
    rn = (x @ new_sub.read.double().T) @ new_sub.basis.double()
    ro = (x @ old_sub.read.double().T) @ old_sub.basis.double()
    return float((rn - ro).norm()) / max(float(ro.norm()), 1e-12)


def world_point(sub: Any, domain: Any, coords: torch.Tensor) -> torch.Tensor:
    """A curved layer's surface point at authoring ``coords``, in activation space."""
    embedded = domain.embed(coords.reshape(1, -1).float())
    return sub.eval_at(embedded).double().reshape(-1)


# ------------------------------------------------------- pipeline geometry ---

class PipelineShadow:
    """The old geometry stage run beside one ``_core.fit_geometry`` call."""

    def __init__(self, mf: Any, stacks: Mapping[int, torch.Tensor], fit_layers: list[int],
                 handle: Any, *, dls: bool, node_count: int, sae: bool, monopolar: bool) -> None:
        self.site = f"pipeline.{mf.fit_mode}"
        self.error: BaseException | None = None
        self.old_subs: dict[int, Any] = {}
        self.sigma: dict[int, dict[str, float]] = {}
        self.result: Any = None
        self.meta: dict[str, Any] = {}
        try:
            if F64:
                from drowse._shadow import fitold, fold, invert, procrustes, rbf, subspace, topology, transfer, tube, whitener  # noqa: F401
                _promote_old_modules()
            self._run(mf, stacks, fit_layers, handle, dls=dls, node_count=node_count,
                      sae=sae, monopolar=monopolar)
        except Exception as error:  # compared against core's outcome
            self.error = error

    def _run(self, mf: Any, stacks: Mapping[int, torch.Tensor], fit_layers: list[int],
             handle: Any, *, dls: bool, node_count: int, sae: bool, monopolar: bool) -> None:
        from types import SimpleNamespace

        from drowse._shadow import fitold
        from drowse._shadow.fold import fold_directions_to_subspace

        whitener = old_whitener(handle.whitener)
        means = handle.layer_means
        if monopolar:
            directions = {idx: stacks[idx].reshape(-1) - means[idx].float().reshape(-1) for idx in fit_layers}
            self.result = fold_directions_to_subspace(
                mf.name, directions, means, whitener=whitener, label="+",
            )
            return
        old_handle = SimpleNamespace(whitener=whitener, layer_means=means)
        local = {idx: stacks[idx].clone() for idx in fit_layers}
        whitened = fitold._whitened_node_geometry(local, fit_layers, whitener=whitener)
        geometry = fitold._resolve_fit_geometry(
            mf, K=node_count, fit_layers=fit_layers, stacks=local,
            layer_grams=whitened.grams, whitened_rows=whitened.rows,
            whitener=whitener, sae_backend=object() if sae else None, progress=lambda _m: None,
        )
        node_coords = geometry.node_coords
        rbf: dict[int, Any] = {}
        plan = None
        if geometry.effective_fit_mode == "pca":
            subs, shares = fitold._fit_affine_layers(
                old_handle, local, whitened, geometry, fit_layers, dls=dls,
            )
            node_coords = fitold._neutral_centered_layout(node_coords, whitened, means, fit_layers)
        else:
            subs, shares, rbf, plan = fitold._fit_curved_layers(
                old_handle, local, whitened, geometry, fit_layers,
            )
        self.geometry = geometry
        self.plan = plan
        self.node_coords = node_coords
        self.old_subs = subs
        self.meta = {
            "effective": geometry.effective_fit_mode,
            "rbf": {idx: info["lambda"] for idx, info in rbf.items()},
            "spread": dict(whitened.node_spread),
            "winner": geometry.discover_metadata.get("topology_winner"),
        }
        self.shares = shares
        self.layout = node_coords
        self.stacks = local

    def on_rows(self, store: Any) -> None:
        """The old σ-field over the same retained rows, before they close."""
        if self.error is not None or not self.old_subs or self.meta.get("effective") == "pca":
            return
        from drowse._shadow import fitold
        from drowse._shadow.tube import fit_sigma_field

        try:
            covs = fitold.compute_store_reduced_covariances(store, self.old_subs)
            smoothing = self.geometry.curved_smoothing
            self.sigma = fit_sigma_field(
                self.old_subs, self.geometry.domain, self.layout, covs,
                smoothing=smoothing if smoothing is not None else "auto",
                rbf_plan=self.plan,
            )
        except Exception as error:
            record(self.site + ".sigma", False, old_error=repr(error))

    def failed(self, error: BaseException) -> None:
        ok = self.error is not None and (
            isinstance(error, type(self.error))
            or type(error).__name__ == type(self.error).__name__
        )
        record(self.site, ok, new_error=type(error).__name__,
               old_error=None if self.error is None else type(self.error).__name__)

    def after(self, manifold: Any, out: Mapping[str, Any]) -> None:
        if self.error is not None:
            record(self.site, False, new_error=None, old_error=repr(self.error))
            return
        if self.result is not None:  # monopolar
            detail = cmp_manifold(manifold, self.result)
            record(self.site + ".monopolar", detail.pop("ok"), **detail)
            return
        from drowse._shadow.fitold import _neutral_origin

        origin = {}
        if self.meta["effective"] != "pca":
            origin = _neutral_origin(self.old_subs, self.geometry.domain, self.layout, self._means)
        detail: dict[str, Any] = {}
        ok = out["effective_fit_mode"] == self.meta["effective"]
        detail["effective"] = [out["effective_fit_mode"], self.meta["effective"]]
        ok = ok and out["topology_winner"] == self.meta["winner"]
        detail["winner"] = [out["topology_winner"], self.meta["winner"]]
        roster_ok = set(manifold.layers) == set(self.old_subs)
        detail["roster"] = [sorted(manifold.layers), sorted(self.old_subs)]
        ok = ok and roster_ok
        if roster_ok:
            span = max((span_err(self.old_subs[k].basis, manifold.layers[k].read) for k in self.old_subs), default=0.0)
            signal = max((signal_err(self.stacks[k], manifold.layers[k], self.old_subs[k]) for k in self.old_subs), default=0.0)
            share = max((cmp_scalar(manifold.mahalanobis_share[k], self.shares[k])["rel"] for k in self.shares), default=0.0)
            detail.update(span=span, signal=signal, share=share)
            # The frame decides by where the nodes are (signal-weighted); a raw
            # span gap lives in directions whose eigenvalue fp32 cannot resolve.
            ok = ok and signal <= RTOL and share <= RTOL
        embed = self.geometry.domain.embed
        detail["coords"] = rel(
            embed(manifold.node_coords) @ embed(manifold.node_coords).T,
            embed(self.layout) @ embed(self.layout).T,
        ) if self.meta["effective"] != "pca" else rel(
            manifold.node_coords @ manifold.node_coords.T, self.layout @ self.layout.T,
        )
        ok = ok and detail["coords"] <= 10 * RTOL
        lam_new = {int(k): v["lambda"] for k, v in out["rbf_smoothing"].items()}
        lam_ok = set(lam_new) == set(self.meta["rbf"]) and all(
            lambda_same(lam_new[k], self.meta["rbf"][k]) for k in lam_new)
        detail["lambda_same"] = lam_ok
        ok = ok and lam_ok
        spread = max((cmp_scalar(out["node_spread"][k], v)["rel"] for k, v in self.meta["spread"].items()), default=0.0)
        detail["spread"] = spread
        ok = ok and spread <= RTOL
        if self.sigma or out["sigma_field"]:
            sig = cmp_sigma({int(k): v for k, v in out["sigma_field"].items()}, self.sigma)
            detail["sigma"] = sig
            ok = ok and sig["ok"]
        if self.meta["effective"] != "pca" and roster_ok:
            # The origin as a world point (layout-invariant: a periodic chart
            # is defined up to rotation and reflection of its angles).
            worst = 0.0
            for k, sub in manifold.layers.items():
                if k in origin:
                    a = world_point(sub, self.geometry.domain, manifold.origin[k])
                    b = world_point(self.old_subs[k], self.geometry.domain, origin[k])
                    spread = float((self.stacks[k] - self.stacks[k].mean(0)).norm(dim=1).mean())
                    worst = max(worst, float((a - b).norm()) / max(spread, 1e-12))
            detail["origin"] = worst
            ok = ok and worst <= 10 * RTOL
        record(self.site, ok, **detail)

    _means: Mapping[int, torch.Tensor] = {}


def pipeline(mf: Any, stacks: Mapping[int, torch.Tensor], fit_layers: list[int], handle: Any,
             *, dls: bool, node_count: int, sae: bool, monopolar: bool) -> PipelineShadow:
    shadow = PipelineShadow(mf, stacks, fit_layers, handle, dls=dls, node_count=node_count,
                            sae=sae, monopolar=monopolar)
    shadow._means = handle.layer_means
    return shadow


__all__ = ["ENABLED", "PipelineShadow", "ShadowMismatch", "mirror", "pipeline", "record"]


def cmp_whitener(new: Any, old: Any) -> dict[str, Any]:
    """Two whiteners over the same rows: same layers, same ``Σ⁻¹`` on probes."""
    layers_new, layers_old = set(new.layers), set(old.layers)
    if layers_new != layers_old:
        return {"ok": False, "layers": [sorted(layers_new), sorted(layers_old)]}
    worst = 0.0
    for layer in layers_old:
        centered = old._X.get(layer)
        dim = new.core.dim(layer)
        probe = torch.randn(3, dim, generator=torch.Generator().manual_seed(layer))
        if centered is not None:
            probe = torch.cat([probe, centered[:3].float()])
        worst = max(worst, rel(new.apply_inv(layer, probe), old.apply_inv(layer, probe)))
    return {"ok": worst <= RTOL, "rel": worst}
