"""Steering plans from raw fragments, and reads of what they lowered to.

``fragments(push=..., ablate=..., neutral_means=...)`` takes the shapes the
old ``synthesize_subspace`` took (a push fragment ``({L: (R, D) basis},
{L: (R,) coords}, coeff)``, an ablation ``({L: (D,) | (R, D)}, coeff)``) and
defers the composition to drowse-core: :meth:`Fragments.plan` builds the
:class:`~drowse.steering.hooks.SteeringPlan` under a trigger.  ``affine``
reads one lowered affine write (its ``eff_along`` diagnostic, push and
ablation arrays) back from a plan's program.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from drowse.steering.composer import PlanBuilder
from drowse.steering.hooks import SteeringPlan
from drowse.steering.triggers import Trigger
from tests.support.whitener import isotropic_whitener

Push = tuple[Mapping[int, torch.Tensor], Mapping[int, torch.Tensor], float]
Ablate = tuple[Mapping[int, torch.Tensor], float]


@dataclass
class Fragments:
    """Push and ablation fragments over one neutral baseline, uncomposed."""

    push: list[Push] = field(default_factory=list)
    ablate: list[Ablate] = field(default_factory=list)
    neutral_means: dict[int, torch.Tensor] = field(default_factory=dict)
    whitener: Any = None

    @property
    def layers(self) -> list[int]:
        return sorted(self.neutral_means)

    def into(self, builder: PlanBuilder, *, trigger: Trigger = Trigger.BOTH) -> None:
        for basis, coords, coeff in self.push:
            builder.add_push(basis, coords, coeff, trigger=trigger)
        for directions, coeff in self.ablate:
            builder.add_ablate(directions, coeff, trigger=trigger)

    def builder(self, n_layers: int | None = None) -> PlanBuilder:
        n = n_layers if n_layers is not None else max(self.layers, default=-1) + 1
        return PlanBuilder(n_layers=n, means=self.neutral_means, whitener=self.whitener)

    def plan(self, *, trigger: Trigger = Trigger.BOTH, n_layers: int | None = None) -> SteeringPlan:
        builder = self.builder(n_layers)
        self.into(builder, trigger=trigger)
        return builder.build()


def fragments(
    push: Sequence[Push] = (),
    ablate: Sequence[Ablate] = (),
    *,
    neutral_means: Mapping[int, torch.Tensor],
    whitener: Any = None,
    dim: int | None = None,
) -> Fragments:
    """Fragments under ``whitener`` (isotropic over the means when ``None``)."""
    means = {int(L): m for L, m in neutral_means.items()}
    if whitener is None:
        width = dim if dim is not None else int(next(iter(means.values())).numel())
        whitener = isotropic_whitener(means, width)
    return Fragments(list(push), list(ablate), means, whitener)


def combined_plan(
    parts: Sequence[tuple[Fragments, Trigger]], *, n_layers: int | None = None,
) -> SteeringPlan:
    """One plan from several fragment sets, each its own trigger group (they
    share the first set's means and whitener)."""
    first = parts[0][0]
    builder = first.builder(n_layers)
    for frags, trigger in parts:
        frags.into(builder, trigger=trigger)
    return builder.build()


def affine(plan: SteeringPlan, layer: int, index: int = 0) -> dict[str, Any]:
    """The ``index``-th affine residual write at ``layer`` (a program dict)."""
    writes = [w for w in plan.program.residual(layer) if w["kind"] == "affine"]
    return writes[index]


def curved(plan: SteeringPlan, layer: int, index: int = 0) -> dict[str, Any]:
    """The ``index``-th curved residual write at ``layer`` (a program dict)."""
    writes = [w for w in plan.program.residual(layer) if w["kind"] == "curved"]
    return writes[index]


def eff_along(plan: SteeringPlan, layer: int, index: int = 0) -> float:
    return float(affine(plan, layer, index)["eff_along"])


def is_pure_push(plan: SteeringPlan, layer: int, index: int = 0) -> bool:
    return affine(plan, layer, index)["ablate"] is None


__all__ = [
    "Fragments",
    "affine",
    "combined_plan",
    "curved",
    "eff_along",
    "fragments",
    "is_pure_push",
]
