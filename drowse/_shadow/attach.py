# pyright: basic
"""Shadow comparisons for a geometry probe's attach and its readings."""

from __future__ import annotations

import math
from typing import Any

import torch

from drowse._shadow import close, record, rel


def _old_probe(manifold: Any, whitener: Any, top_n: int) -> Any:
    from drowse._shadow import readout_attach as old

    def stack_for(device: torch.device, layers: Any) -> Any:
        return old._FactorStack.build(whitener, sorted(set(layers)), device)

    return old._attach_on_host(
        "shadow", manifold, top_n=top_n, whitener=whitener, stack_for=stack_for,
    )


def _axes_close(new: Any, old: Any) -> bool:
    """Principal axes equal up to each column's sign."""
    if new is None or old is None:
        return new is None and old is None
    a, b = torch.tensor(new, dtype=torch.float64), torch.tensor(old, dtype=torch.float64)
    if a.shape != b.shape:
        return False
    signs = torch.sign((a * b).sum(0))
    signs[signs == 0] = 1.0
    return close(a * signs, b)


def compare_attach(probe: Any, manifold: Any, whitener: Any, *, top_n: int) -> None:
    """The core attach against the pre-core attach of the same manifold."""
    try:
        old = _old_probe(manifold, whitener, top_n)
    except Exception as exc:  # the core attach succeeded, so the old must too
        record("attach", False, manifold=manifold.name, old_error=repr(exc))
        return
    decisions = (
        probe.candidate_labels == old.candidate_labels
        and probe.label_to_candidate_idx == old.label_to_candidate_idx
        and probe.inject_neutral == old.inject_neutral
        and probe.is_affine == old.is_affine
        and set(probe.whitened) == set(old.whitened)
    )
    errs: dict[str, float] = {}

    def check(key: str, new: Any, ref: Any) -> None:
        if new is None or ref is None:
            errs[key] = 0.0 if new is None and ref is None else math.inf
        else:
            errs[key] = max(errs.get(key, 0.0), rel(new, ref))

    for layer, wh in probe.whitened.items():
        ow = old.whitened.get(layer)
        if ow is None:
            continue
        for name in (
            "m_r_inv", "chol", "node_white", "neutral_white", "node_white_aug",
            "s_mean", "coord_S",
        ):
            check(name, getattr(wh, name), getattr(ow, name))
        if wh.coord_b is not None and ow.coord_b is not None:
            # The intercept is ~0 for a neutral-anchored frame: compare it on
            # the scale of the map it shifts (its node predictions).
            pred_new = probe.node_values_reduced[layer] @ wh.coord_S.T + wh.coord_b
            pred_old = probe.node_values_reduced[layer] @ ow.coord_S.T + ow.coord_b
            scale = max(float(pred_old.norm()), 1.0)
            errs["coord_b"] = max(errs.get("coord_b", 0.0), float((wh.coord_b - ow.coord_b).norm()) / scale)
            errs["coord_map"] = max(errs.get("coord_map", 0.0), float((pred_new - pred_old).norm()) / scale)
        elif (wh.coord_b is None) != (ow.coord_b is None):
            errs["coord_b"] = math.inf
        check("node_values_reduced", probe.node_values_reduced[layer], old.node_values_reduced[layer])
        check("share", probe.share_weights[layer], old.share_weights[layer])
    check("tau", probe.assign_bandwidth, old.assign_bandwidth)
    check("logvol_bias", probe.assign_logvol_bias, old.assign_logvol_bias)
    check("label_scale", probe.label_scale, old.label_scale)
    geometry = probe.core.geometry()
    og = old.geometry
    payload_ok = (
        geometry["rank_uniform"] == og["rank_uniform"]
        and geometry["node_labels"] == og["node_labels"]
        and set(geometry["layers"]) == set(og["layers"])
    )
    for key, entry in geometry["layers"].items():
        oe = og["layers"].get(key)
        if oe is None:
            continue
        check("payload.node_white", entry["node_white"], oe["node_white"])
        check("payload.neutral_white", entry["neutral_white"], oe["neutral_white"])
        if (entry["explained_variance_pcs"] is None) != (oe["explained_variance_pcs"] is None):
            payload_ok = False
        elif entry["explained_variance_pcs"] is not None:
            check("payload.explained_variance", entry["explained_variance_pcs"], oe["explained_variance_pcs"])
            # Degenerate spectra (repeated eigenvalues) rotate their axes freely.
            ev = oe["explained_variance_pcs"]
            distinct = all(abs(a - b) > 1e-3 for a, b in zip(ev, ev[1:]))
            if distinct and not _axes_close(entry["pca_rotation"], oe["pca_rotation"]):
                payload_ok = False
                errs["payload.pca_rotation"] = math.inf
        ov, oo = entry["overlay"], oe["overlay"]
        if (ov is None) != (oo is None):
            payload_ok = False
        elif ov is not None:
            payload_ok = payload_ok and ov["kind"] == oo["kind"] and (
                ov.get("grid_shape") == oo.get("grid_shape")
            )
            check("payload.overlay", ov["points"], oo["points"])
    ok = decisions and payload_ok and all(e <= 1e-3 for e in errs.values())
    record(
        "attach", ok, manifold=manifold.name, affine=bool(probe.is_affine),
        decisions=decisions, payload=payload_ok, errs=errs,
    )


def compare_reading(probe: Any, hidden: dict[int, torch.Tensor], reading: Any, *,
                    n_layers: int | None, warm: bool) -> None:
    """A torch Monitor reading against drowse-core's f64 host read of the
    same state (the engines' conformance, suite-wide)."""
    host = {
        int(layer): h.detach().to(device="cpu", dtype=torch.float64).reshape(-1).numpy()
        for layer, h in hidden.items()
        if layer in probe.whitened
    }
    want_coords = probe.is_affine or not warm
    core = probe.core.read(host, n_layers=n_layers)
    if core["empty"]:
        record("reading", not reading.nearest and reading.fraction == 0.0, probe=probe.name, empty=True)
        return
    errs: dict[str, float] = {"fraction": abs(core["fraction"] - reading.fraction)}
    # Rankings compare exactly unless two candidates sit within rounding of
    # each other.
    ranking_ok = True
    if reading.nearest:
        dist = core["distances"]
        scale = probe.label_scale
        order = [label for label, _d in reading.nearest]
        want = [label for label, _d in core["nearest"]]
        if order != want:
            by_label = {label: dist[probe.label_to_candidate_idx[label]] / scale for label in set(order) | set(want)}
            got = [by_label[label] for label in order]
            ranking_ok = all(abs(a - b) <= 1e-3 * max(1.0, abs(b)) for a, b in zip(got, sorted(by_label.values())[: len(got)]))
        errs["nearest"] = max(
            (abs(d - core["distances"][probe.label_to_candidate_idx[label]] / probe.label_scale)
             / max(1.0, abs(d)) for label, d in reading.nearest),
            default=0.0,
        )
    if reading.assignment and core["probabilities"] is not None:
        errs["assignment"] = max(
            abs(p - core["probabilities"][probe.label_to_candidate_idx[label]])
            for label, p in reading.assignment
        )
    if want_coords and reading.coords and core["coords"] is not None:
        # In the embedding (a circle's 0 and 2π are one point), on a unit
        # floor (coordinates at the origin carry no relative scale).
        domain = probe.manifold.domain
        e_new = domain.embed(torch.tensor(list(reading.coords), dtype=torch.float64))
        e_core = domain.embed(torch.tensor(core["coords"], dtype=torch.float64))
        errs["coords"] = float((e_new - e_core).norm()) / max(float(e_core.norm()), 1.0)
        if not probe.is_affine:
            errs["membership"] = abs(core["membership"] - reading.membership)
            errs["residual"] = abs(core["residual"] - reading.residual) / max(1.0, abs(reading.residual))
    # Values: the torch read is fp32 on the device, the host read f64.
    tol = {"coords": 2e-3}
    ok = ranking_ok and all(e <= tol.get(k, 2e-3) for k, e in errs.items())
    record("reading", ok, probe=probe.name, affine=bool(probe.is_affine), errs=errs, ranking=ranking_ok)
