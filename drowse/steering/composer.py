"""SteeringComposer — steering scopes, the steering stack, and plan composition.

Holds the LIFO steering stack and everything that runs at steering push/pop
frequency: opening a scope from a parsed :class:`~drowse.steering.terms.Steering`
(:meth:`SteeringComposer.open_scope` — resolution to registry keys plus the
scope's assistant-role policy), composing the flattened stack head into a
:class:`~drowse.steering.hooks.SteeringPlan` (cached by stack head),
installing it on the :class:`~drowse.steering.hooks.SteeringManager`, and the
stack queries the decode loop asks (which probe gates are active, whether
anything steers the prompt prefill).  Scoring a gate is the read plane's job.

Its dependencies are explicit: the artifact registry it resolves through, the
neutral baseline it composes against, the steering manager it installs on, the
exclusive model lock and the event bus.
"""
from __future__ import annotations

import math
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from types import TracebackType
from typing import TYPE_CHECKING, Any, Protocol

import torch

from drowse.errors import (
    ConcurrentExtractionError,
    ConcurrentGenerationError,
    ManifoldArityError,
    RoleBaselineMismatchWarning,
    SteeringCompositionError,
    SteeringExprError,
)
from drowse.events import EventBus, SteeringApplied, SteeringCleared
from drowse.geometry.fold import fold_directions_to_subspace, project_profile
from drowse.geometry.inject import synthesize_subspace
from drowse.model.anatomy import SparseMLP
from drowse.model.layers import format_layer_indices, resolve_layer_selector
from drowse.steering.grammar import (
    AblationTerm,
    UnitAblationTerm,
    LayerScope,
    ManifoldTerm,
    ProjectedTerm,
    format_layer_clause,
    split_layer_clause,
)
from drowse.steering.hooks import SteeringManager, SteeringPlan
from drowse.steering.terms import (
    Steering,
    SteeringStackEntry,
    entry_coeff,
    entry_trigger,
    term_entry,
)
from drowse.steering.triggers import Trigger

if TYPE_CHECKING:
    from drowse.geometry.manifold import Manifold
    from drowse.naming import UnitRef
    from drowse.readout.types import GateRef
    from drowse.units.runtime import UnitSite
    from drowse.units.stats import UnitStats


# Plans retained by stack head.  A ``generate(steering=…)`` composes twice
# (push, and pop back to the outer scope), so a small LRU covers the repeats.
_PLAN_CACHE_SIZE = 16


class ArtifactSource(Protocol):
    """The registry surface steering resolves through."""

    @property
    def profiles(self) -> Mapping[str, dict[int, torch.Tensor]]: ...

    @property
    def manifolds(self) -> "Mapping[str, Manifold]": ...

    def concretize_key(self, key: str) -> str: ...

    def ensure_profile_registered(
        self, name: str, *, role: str = "vector",
    ) -> dict[int, torch.Tensor]: ...

    def ensure_manifold_loaded(self, key: str) -> "Manifold": ...


class NeutralSource(Protocol):
    """The neutral baseline steering composes against."""

    @property
    def means(self) -> dict[int, torch.Tensor]: ...

    @property
    def resident_whitener(self) -> Any: ...

    @property
    def unit_stats(self) -> "UnitStats | None": ...

    def ensure(self) -> None: ...

    def require_means(self) -> dict[int, torch.Tensor]: ...


class UnitSource(Protocol):
    """The model's units, as unit ablation resolves them
    (:class:`~drowse.units.runtime.UnitsRuntime`)."""

    def check(self, ref: "UnitRef") -> "UnitRef": ...

    def stats(self) -> "UnitStats": ...

    def site(self, ref: "UnitRef", *, stats: "UnitStats | None" = None) -> "UnitSite": ...


def _fires_in_prefill(trigger: Trigger) -> bool:
    """True iff ``trigger`` touches the prompt residual stream.

    A term steers the prefill exactly when its phase includes the prompt and
    it carries no probe gate (gates report inactive during prefill — there is
    no post-forward score yet).
    """
    return trigger.prompt and trigger.gate is None


def select_term_layers(
    term: str,
    fitted: Iterable[int],
    scope: LayerScope,
    *,
    n_layers: int,
) -> tuple[int, ...] | None:
    """The layers a steering term acts on, or ``None`` for all it is fitted at.

    ``scope`` is the term's :data:`~drowse.steering.grammar.LayerScope`.  An
    index scope must lie inside ``fitted``; ``workspace`` resolves against the
    model depth ``n_layers`` and intersects ``fitted``.  A layer outside the
    fit, or an empty workspace intersection, raises
    :class:`~drowse.errors.SteeringCompositionError` (422) naming the term and
    its fitted layers.
    """
    if scope is None:
        return None
    have = sorted({int(layer) for layer in fitted})
    have_text = format_layer_indices(have) if have else "none"
    if scope == "workspace":
        band = resolve_layer_selector(
            "workspace", range(n_layers), n_layers=n_layers,
        )
        chosen = tuple(sorted(set(band) & set(have)))
        if not chosen:
            band_text = format_layer_indices(band) if band else "none"
            raise SteeringCompositionError(
                f"steering term {term!r} selects the workspace band (layers "
                f"{band_text}) but is fitted at layers {have_text}"
            )
        return chosen
    missing = sorted(set(scope) - set(have))
    if missing:
        raise SteeringCompositionError(
            f"steering term {term!r} selects layer(s) "
            f"{format_layer_indices(missing)} it is not fitted at; fitted "
            f"layers: {have_text}"
        )
    return tuple(scope)


@dataclass(frozen=True)
class TermLayers:
    """Where one resolved steering term acts, for the term editor's depth strip.

    ``fitted`` are the layers the term can act on (a vector's or ablation
    target's profile layers, a projection's projected layers, a manifold's
    fitted layers, a unit's own layer); ``share`` is the term's weight at each
    of them, mean 1 over ``fitted``; ``layers`` are the ones its ``{…}`` clause
    selects (``fitted`` when it has none).  See
    :meth:`SteeringComposer.term_layers`.
    """

    fitted: tuple[int, ...]
    share: tuple[float, ...]
    layers: tuple[int, ...]


def _push_share(
    basis_dirs: dict[int, torch.Tensor],
    coord_dirs: dict[int, torch.Tensor],
    whitener: Any,
) -> dict[int, float]:
    """A lone push's raw per-layer share: its whitened displacement ``‖Δ_L‖_M``.

    The share :func:`~drowse.geometry.inject.synthesize_subspace` weights a
    push by when it is the only term at a layer (``Δ_L = coords_L @ basis_L``).
    """
    out: dict[int, float] = {}
    for L, basis in basis_dirs.items():
        rows = basis.detach().to(device="cpu", dtype=torch.float32)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        coords = coord_dirs.get(L)
        if coords is None:
            out[L] = 0.0
            continue
        delta = coords.detach().to(device="cpu", dtype=torch.float32).reshape(-1) @ rows
        out[L] = float(whitener.mahalanobis_norms(L, delta.reshape(1, -1))[0])
    return out


def _mean_one(raw: Mapping[int, float], layers: tuple[int, ...]) -> tuple[float, ...]:
    """``raw`` over ``layers`` scaled to mean 1; uniform when it carries no signal."""
    values = [max(0.0, float(raw.get(L, 0.0))) for L in layers]
    total = sum(values)
    if not layers or not math.isfinite(total) or total <= 0.0:
        return tuple(1.0 for _ in layers)
    return tuple(v / total * len(layers) for v in values)


def _restrict(
    tensors: dict[int, torch.Tensor], layers: tuple[int, ...] | None,
) -> dict[int, torch.Tensor]:
    """``tensors`` limited to ``layers`` (all of them when ``None``)."""
    if layers is None:
        return tensors
    return {L: tensors[L] for L in layers}


def affine_manifold_push(
    manifold: "Manifold", position: "tuple[float, ...] | str",
) -> "tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]":
    """An affine ``%`` term → a rank-R push fragment per layer.

    Both position forms are supported and **equivalent at the nodes**:

    - **Label form** (``position`` a ``str``): the node's per-layer real coords
      (``LayerSubspace.node_coords[idx]``) are the push target on that layer's
      basis — a direct table lookup, no interpolation.
    - **Coord form** (``position`` a coord tuple): the free authoring
      coordinate is mapped into each layer's reduced frame by cardinal RBF
      interpolation over the node layout (:func:`rbf_cardinal_weights` on the
      shared ``Manifold.node_coords``), so the per-layer target is the layout
      blend ``node_coords_L.T @ w``.  The weights are solved once in authoring
      space (layer-agnostic) and are exact at the nodes (``w = e_idx`` at node
      ``idx``), so placing a coord-form term at a node's coords reproduces the
      label-form push toward that node, and interpolates the per-layer target
      between nodes off-node — the flat-subspace analogue of a curved ``%``
      following its RBF surface instead of a straight chord.

    The affine fit's domain is the identity carrier (authoring == embedded), so
    the weights are built directly in authoring-coordinate space.  Arity
    (coord form) is validated against the domain's intrinsic dim, matching the
    curved :meth:`SteeringPlan.add_manifold` path; a non-poised layout (no
    interpolant) raises ``SteeringExprError`` advising the user to steer by
    node label instead.
    """
    from drowse.geometry.rbf import rbf_cardinal_weights

    weights: "torch.Tensor | None" = None
    idx = 0
    if isinstance(position, str):
        idx = manifold.nearest_node_index(position)
    else:
        n = manifold.domain.intrinsic_dim
        pos = tuple(float(c) for c in position)
        if len(pos) != n:
            raise ManifoldArityError(
                f"manifold {manifold.name!r} has a {n}-dimensional domain but "
                f"the steering position has {len(pos)} coordinate(s)"
            )
        query = torch.tensor(pos, dtype=torch.float32)
        try:
            weights = rbf_cardinal_weights(manifold.node_coords, query)
        except ValueError as exc:
            raise SteeringExprError(
                f"manifold {manifold.name!r}: cannot place free coord-form "
                f"position {pos!r} — {exc}; steer by node label instead "
                f"(e.g. '{manifold.name}%<label>')"
            ) from exc

    basis_dirs: dict[int, torch.Tensor] = {}
    coord_dirs: dict[int, torch.Tensor] = {}
    for L, sub in manifold.layers.items():
        if sub.node_coords is None:
            raise SteeringExprError(
                f"affine manifold {manifold.name!r} layer {L} carries no "
                f"per-layer node_coords; re-fit to steer it by node label"
            )
        basis_dirs[L] = sub.basis
        if weights is None:
            coord_dirs[L] = sub.node_coords[idx]
        else:
            w = weights.to(device=sub.node_coords.device, dtype=sub.node_coords.dtype)
            coord_dirs[L] = sub.node_coords.transpose(0, 1) @ w   # (R,)
    return basis_dirs, coord_dirs


def resolve_scope_role(
    entries: Mapping[str, SteeringStackEntry],
    manifolds: "Mapping[str, Manifold]",
) -> tuple[str | None, list[str]]:
    """The assistant-role label a scope's resolved entries imply.

    Two tiers.  Explicit ``:role-<id>`` variants on additive terms must agree
    (mixing roles in one scope has no defined semantics, so a conflict raises
    :class:`SteeringExprError`); a plain term mixed in is allowed but warned
    about, since its extraction baseline was the standard assistant role.
    Each manifold term implies a role through its nearest node; distinct
    implied roles resolve to the highest ``|coeff|`` with a warning.  An
    explicit role wins over a manifold-implied one, again with a warning when
    they disagree.  Nodes that opt out of role substitution abstain.

    Returns ``(role, warning_messages)``.
    """
    role_variants: set[str] = set()
    any_plain_term = False
    for scoped_key, entry in entries.items():
        if not isinstance(entry, (tuple, ProjectedTerm)):
            continue
        key = split_layer_clause(scoped_key)[0]
        if ":" not in key:
            any_plain_term = True
            continue
        variant = key.rsplit(":", 1)[1]
        if variant.startswith("role-"):
            role_variants.add(variant[len("role-"):])
        else:
            # Non-role variants (sae, sae-<rel>) share the standard assistant
            # baseline — plain for baseline-mismatch tracking.
            any_plain_term = True
    if len(role_variants) > 1:
        raise SteeringExprError(
            f"conflicting roles in expression: {sorted(role_variants)}; "
            f"all role-augmented terms must agree on role"
        )
    notes: list[str] = []
    active_role: str | None = next(iter(role_variants), None)
    if active_role is not None and any_plain_term:
        notes.append(
            f"steering scope mixes plain terms with role-augmented "
            f"terms (role={active_role!r}); the plain term's "
            f"extraction baseline was the standard assistant role, "
            f"not {active_role!r}"
        )

    manifold_role: str | None = None
    manifold_role_coeff = -1.0
    disagreement = False
    for entry in entries.values():
        if not isinstance(entry, ManifoldTerm):
            continue
        manifold = manifolds.get(entry.manifold)
        if manifold is None:
            continue
        try:
            implied = manifold.nearest_node_role(entry.position)
        except ValueError:
            implied = None
        if implied is None:
            continue
        abs_c = abs(entry.coeff)
        if manifold_role is None:
            manifold_role, manifold_role_coeff = implied, abs_c
        elif implied == manifold_role:
            manifold_role_coeff = max(manifold_role_coeff, abs_c)
        else:
            disagreement = True
            if abs_c > manifold_role_coeff:
                manifold_role, manifold_role_coeff = implied, abs_c
    if disagreement:
        notes.append(
            f"steering scope has manifold terms implying distinct "
            f"per-node roles; highest-coefficient term wins "
            f"(role={manifold_role!r}, |coeff|={manifold_role_coeff:.3f}). "
            f"Compose with a single manifold term or align the active "
            f"nodes if you want a different role."
        )

    if active_role is None:
        active_role = manifold_role
    elif manifold_role is not None and manifold_role != active_role:
        notes.append(
            f"steering scope has an explicit role={active_role!r} "
            f"and a manifold term implying role={manifold_role!r}; "
            f"explicit role wins, manifold-implied role ignored. "
            f"Use the same role on both, or drop the explicit "
            f":role-{active_role} variant to let the manifold drive."
        )
    return active_role, notes


class SteeringScope:
    """One resolved steering scope (``with session.steering(...)``).

    Entering pushes the resolved entries — and the scope's assistant role —
    onto the composer stack; exiting pops them.  Nested scopes flatten (inner
    entries overwrite outer ones for the inner block) and the innermost scope
    that names a role wins.  The role rides the stack frame, so a failed exit
    cannot leave it bound.
    """

    __slots__ = ("_composer", "_entered", "_entries", "_role")

    def __init__(
        self,
        composer: "SteeringComposer",
        entries: dict[str, SteeringStackEntry],
        role: str | None,
    ) -> None:
        self._composer = composer
        self._entries = entries
        self._role = role
        self._entered = False

    @property
    def entries(self) -> dict[str, SteeringStackEntry]:
        return dict(self._entries)

    @property
    def role(self) -> str | None:
        """The assistant-role label this scope selects (``None`` inherits)."""
        return self._role

    def __enter__(self) -> "SteeringScope":
        self._composer.push(self._entries, role=self._role)
        self._entered = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def term_layers(self) -> dict[str, TermLayers]:
        """Where each of this scope's terms acts (:meth:`SteeringComposer.term_layers`)."""
        return self._composer.term_layers(self._entries)

    def close(self, *, internal: bool = False, swallow: bool = False) -> None:
        """Pop this scope if it is entered (idempotent).

        ``internal`` is the generation's own teardown of the scope it opened:
        it passes the mid-generation phase guard that rejects callback
        re-entry.  ``swallow`` drops an ``Exception`` from the pop, for a
        caller already propagating another failure; a ``BaseException``
        always propagates.
        """
        if not self._entered:
            return
        self._entered = False
        try:
            self._composer.pop(internal=internal)
        except Exception:
            if not swallow:
                raise


@dataclass
class _CachedPlan:
    """A composed plan plus the registry objects it was composed from.

    The plan is reusable exactly while every dependency still resolves to the
    same object (registries replace values rather than mutating them), so a
    re-extract, an eviction, a whitener rebuild, or a neutral refresh misses.
    """

    plan: SteeringPlan
    deps: list[tuple[Callable[[], object], object]]

    def valid(self) -> bool:
        return all(get() is obj for get, obj in self.deps)


class SteeringComposer:
    """Owns the steering stack and steering resolution/composition for a session."""

    def __init__(
        self,
        *,
        artifacts: ArtifactSource,
        neutral: NeutralSource,
        manager: SteeringManager,
        layers: Any,
        device: torch.device,
        dtype: torch.dtype,
        lock: Any,
        events: EventBus,
        generation_phase: Callable[[], str | None],
        on_prefill_steering_change: Callable[[], None],
        units: "UnitSource | None" = None,
    ) -> None:
        """
        ``generation_phase`` returns the phase name while a generation is
        mid-step (``RUNNING`` / ``FINALIZING``) and ``None`` otherwise; a
        stack mutation then is callback re-entry and is refused.
        ``on_prefill_steering_change`` runs when a push or pop leaves the
        prompt prefill steered (the cached prefix is unsteered).  ``units``
        resolves ``!neuron/…`` / ``!head/…`` ablation sites (``None``: unit
        ablation is unavailable, a 422 at composition).
        """
        self._units = units
        self._artifacts = artifacts
        self._neutral = neutral
        self._manager = manager
        self._layers = layers
        self._device = device
        self._dtype = dtype
        self._lock = lock
        self._events = events
        self._generation_phase = generation_phase
        self._on_prefill_steering_change = on_prefill_steering_change
        # LIFO stack of resolved per-scope entries; the flattened head (later
        # scopes overwrite earlier keys) is what gets installed.
        self._stack: list[dict[str, SteeringStackEntry]] = []
        # ``(stack depth, role)`` for each frame that names a role.
        self._roles: list[tuple[int, str]] = []
        self._plans: OrderedDict[tuple[Any, ...], _CachedPlan] = OrderedDict()
        # Projection operands by synthetic key, and the projected profile
        # memoized on the identities of its inputs (base, onto, whitener) so
        # plans that use it stay cached.  Projections never enter the registry.
        self._projections: dict[str, tuple[object, object, object, dict[int, torch.Tensor]]] = {}

    # ------------------------------------------------------------- scopes

    @property
    def active(self) -> bool:
        """True while any steering scope is pushed."""
        return bool(self._stack)

    def assert_unsteered(self) -> None:
        """Refuse artifact-producing model work (neutral capture, fits, lens
        and SAE training) while a steering scope is open: its hooks would
        bake the steering into the persisted artifact."""
        if self._stack:
            raise ConcurrentExtractionError(
                "artifact-producing model operations cannot run inside an "
                "active steering scope; exit session.steering() first"
            )

    @property
    def active_role(self) -> str | None:
        """The assistant-role label of the innermost scope that names one."""
        return self._roles[-1][1] if self._roles else None

    def open_scope(
        self, value: "str | Steering", *, stacklevel: int = 1,
    ) -> SteeringScope:
        """Resolve ``value`` into an un-entered :class:`SteeringScope`.

        ``value`` is a steering expression string or a pre-built
        :class:`Steering`.  Every artifact loads here, so an unknown name
        raises before the scope is entered.  Role-policy warnings are issued
        ``stacklevel`` frames above this call.

        Resolution loads artifacts onto the device and may read the model (a
        ``jlens/`` or ``neuron/`` atom), so it holds the exclusive model lock
        the way :meth:`push` does: a resolve from another thread waits for an
        in-flight model op instead of sharing the device with it.
        """
        steering = Steering.from_value(
            value, profile_names=set(self._artifacts.profiles),
        )
        if steering is None:
            raise TypeError(
                "session.steering() requires a non-None expression string "
                "or Steering instance"
            )
        # The role pass reads a resident manifold on its device (a coordinate
        # ``%`` position's nearest node), so it runs in the section too.  The
        # neutral baseline goes resident first, through the unguarded
        # ``ensure`` (this section is the lock): a ``jlens/``/``slens/`` atom
        # raises its read with the whitener while resolving, and a scope
        # opened inside ``generate`` may not build it through the public
        # getter.  Composition needs it anyway.
        with self._lock:
            self._neutral.ensure()
            entries = self.resolve(steering)
            role, notes = resolve_scope_role(
                entries, self._artifacts.manifolds,
            )
        for note in notes:
            warnings.warn(
                note, RoleBaselineMismatchWarning, stacklevel=stacklevel + 1,
            )
        return SteeringScope(self, entries, role)

    def resolve(self, steering: Steering) -> dict[str, SteeringStackEntry]:
        """Resolve a parsed steering value to stack entries, loading artifacts.

        The one resolution pass after parsing: every vector / ablation target
        concretizes to its registry key (bare ``:sae`` / ``:role`` / ``:from``
        variants pick the unique fitted tensor for this model) and loads,
        every manifold term loads its artifact, and every ``~``/``|`` term
        carries its concrete operands (the projection itself is computed at
        composition, against the composed whitener).  Failures raise here —
        an unknown name is :class:`~drowse.errors.ProfileNotRegisteredError` —
        so composition only ever looks loaded artifacts up.
        """
        artifacts = self._artifacts
        entries: dict[str, SteeringStackEntry] = {}
        for name, val in steering.alphas.items():
            if isinstance(val, UnitAblationTerm):
                # Nothing to load; the unit is checked against the model here
                # (a bad layer or index is a 400 before the scope is entered)
                # and its site resolves at composition.
                if self._units is not None:
                    self._units.check(val.unit)
                entries[name] = val
                continue
            if isinstance(val, AblationTerm):
                target = artifacts.concretize_key(val.target)
                artifacts.ensure_profile_registered(target, role="ablation target")
                entries[f"!{target}{format_layer_clause(val.layers)}"] = (
                    val if target == val.target else replace(val, target=target)
                )
                continue
            if isinstance(val, ManifoldTerm):
                manifold_key = artifacts.concretize_key(val.manifold)
                artifacts.ensure_manifold_loaded(manifold_key)
                entries[name] = (
                    val if manifold_key == val.manifold
                    else replace(val, manifold=manifold_key)
                )
                continue
            if isinstance(val, ProjectedTerm):
                base = artifacts.concretize_key(val.base)
                onto = artifacts.concretize_key(val.onto)
                artifacts.ensure_profile_registered(base, role="projection base")
                artifacts.ensure_profile_registered(onto, role="projection onto")
                entries[name] = (
                    val if (base, onto) == (val.base, val.onto)
                    else replace(val, base=base, onto=onto)
                )
                continue
            alpha, trig = term_entry(val, steering.trigger)
            # A plain vector carries its layer clause only in its key.
            bare, scope = split_layer_clause(name)
            key = bare if bare in artifacts.profiles else artifacts.concretize_key(bare)
            artifacts.ensure_profile_registered(key)
            key += format_layer_clause(scope)
            prev = entries.get(key)
            if isinstance(prev, tuple):
                alpha += prev[0]
            entries[key] = (alpha, trig)
        return entries

    def projection(self, key: str) -> dict[int, torch.Tensor] | None:
        """The projected profile the ``~``/``|`` term ``key`` composed with.

        ``None`` until a plan using it has been composed.  Projections live
        here, never in the artifact registry, and one projection serves every
        layer clause on the same operands.
        """
        memo = self._projections.get(split_layer_clause(key)[0])
        return None if memo is None else memo[3]

    # -------------------------------------------------------- stack push / pop

    def push(
        self,
        entries: dict[str, SteeringStackEntry],
        *,
        role: str | None = None,
    ) -> None:
        """Push an entries dict (and its role) and install the new head.

        Transactional: the rebuild composes and lowers before it touches the
        installed plan, so if it raises (a composition error, an overlapping
        manifold) the entry is popped and the outer scope stays installed.

        Thread-safety: acquires the exclusive model lock (blocking), which
        in-flight generations hold for their whole loop, so a push from
        another thread waits instead of mutating hook tensors mid-step.  A
        push from the generation thread while it is mid-step is an
        ``on_token`` callback re-entering the API and raises (the re-entrant
        lock alone would let it through).
        """
        phase = self._generation_phase()
        if phase is not None:
            raise ConcurrentGenerationError(
                "cannot enter session.steering() from inside a generation "
                "callback (e.g. on_token) — the steering stack mutation "
                f"would clobber hook tensors mid-step (gen_phase={phase})"
            )
        with self._lock:
            self._stack.append(dict(entries))
            if role is not None:
                self._roles.append((len(self._stack), role))
            try:
                self.rebuild_hooks()
            except BaseException:
                self._stack.pop()
                self._drop_orphan_roles()
                raise
            # A cached prefix is *unsteered* (``cache_prefix`` refuses to run
            # inside a steering scope), so it only stops matching the
            # pre-attention residual stream when the new head steers the
            # prefill.  A prefill-inactive scope (``@response`` /
            # ``@generated`` / probe-gated) keeps it — which is what lets
            # ``generate_batch`` reuse one prefill across a steered batch.
            if self.steering_active_in_prefill():
                self._on_prefill_steering_change()
        self.emit_steering_applied()

    def pop(self, *, internal: bool = False) -> None:
        """Pop the top of the steering stack and rebuild hooks.

        Mirrors :meth:`push` for thread-safety and the mid-generation guard;
        ``internal`` marks the generation's own teardown of its scope, which
        legitimately runs while the phase is still ``RUNNING`` /
        ``FINALIZING``.

        Unlike :meth:`push`, a failed rebuild cannot keep the previous plan:
        that plan belongs to the scope being exited.  The frame and its role
        still pop and all steering is uninstalled before the error propagates.
        """
        if not self._stack:
            return
        phase = None if internal else self._generation_phase()
        if phase is not None:
            raise ConcurrentGenerationError(
                "cannot exit session.steering() from inside a generation "
                "callback — the steering stack mutation would clobber "
                f"hook tensors mid-step (gen_phase={phase})"
            )
        with self._lock:
            self._stack.pop()
            self._drop_orphan_roles()
            # Fail closed: when the outer head no longer composes (a profile
            # it named was unregistered inside the inner scope), the exited
            # inner plan must not stay installed, so steering goes off and the
            # error propagates.  The next push or pop re-installs from the
            # stack.
            try:
                self.rebuild_hooks()
            except BaseException:
                self._manager.clear_all()
                raise
            if self.steering_active_in_prefill():
                self._on_prefill_steering_change()
        if not self._stack:
            self._events.emit(SteeringCleared())
        else:
            self.emit_steering_applied()

    def _drop_orphan_roles(self) -> None:
        depth = len(self._stack)
        while self._roles and self._roles[-1][0] > depth:
            self._roles.pop()

    def emit_steering_applied(self) -> None:
        """Emit SteeringApplied with alphas-only + full entries.

        ``alphas`` carries the flat ``{name: alpha}`` shape; ``entries``
        carries the full ``{name: (alpha, trigger)}`` mapping.  Ablation
        entries keyed under ``!<target>`` flatten to their ``(coeff,
        trigger)`` pair so subscribers see one uniform tuple shape.
        """
        flat = self.flatten_stack()
        alphas_only: dict[str, float] = {}
        entries_out: dict[str, tuple[float, Trigger]] = {}
        for name, entry in flat.items():
            coeff = entry_coeff(entry)
            alphas_only[name] = coeff
            entries_out[name] = (coeff, entry_trigger(entry))
        self._events.emit(
            SteeringApplied(alphas=alphas_only, entries=entries_out)
        )

    def flatten_stack(self) -> dict[str, SteeringStackEntry]:
        """Collapse the LIFO stack into a single entries dict (later wins)."""
        flat: dict[str, SteeringStackEntry] = {}
        for entry in self._stack:
            flat.update(entry)
        return flat

    # -------------------------------------------------------------- gates

    def steering_needs_probe_gating(self) -> bool:
        """Return True iff any active steering trigger carries a
        :class:`~drowse.steering.triggers.ProbeGate`.

        Cheap pre-flight check that lets generation decide whether to wire
        the per-step score callback at all.
        """
        return any(
            entry_trigger(entry).gate is not None
            for entry in self.flatten_stack().values()
        )

    def gate_refs(self) -> "list[tuple[str, GateRef]]":
        """Every active probe-gate reference as ``(scalar key, GateRef)``,
        parsed once (:func:`parse_gate_ref` is the one key-shape parser).
        The read plane resolves them against the attached rosters."""
        from drowse.readout.types import parse_gate_ref

        refs = []
        for entry in self.flatten_stack().values():
            gate = entry_trigger(entry).gate
            if gate is None:
                continue
            refs.append((gate.probe, parse_gate_ref(gate.probe)))
        return refs

    def steering_active_in_prefill(self) -> bool:
        """Return True iff any active steering term fires during prompt prefill.

        When this is False the prefill is numerically identical to the
        *unsteered* prefill, so a cached unsteered prefix KV stays valid for
        reuse; it is the gate the prefix-cache consume path keys on.
        """
        return any(
            _fires_in_prefill(entry_trigger(entry))
            for entry in self.flatten_stack().values()
        )

    def steering_value_prefill_inactive(
        self, value: "str | Steering | None",
    ) -> bool:
        """Return True iff steering ``value`` would not touch the prompt prefill.

        Pre-flight form of :meth:`steering_active_in_prefill` over an
        *incoming* steering value (before any scope push).  ``None`` is
        trivially prefill-inactive; a malformed expression is conservatively
        reported active so the caller skips caching and lets the normal path
        surface the error.
        """
        try:
            s = Steering.from_value(
                value, profile_names=set(self._artifacts.profiles),
            )
        except Exception:
            return False
        if s is None:
            return True
        return not any(_fires_in_prefill(trig) for trig in s.triggers())

    # ------------------------------------------------------------- dispatch

    def compose(
        self,
        entries: dict[str, SteeringStackEntry],
        deps: "list[tuple[Callable[[], object], object]] | None" = None,
    ) -> SteeringPlan:
        """Compose resolved stack entries into a fresh :class:`SteeringPlan`.

        Pure with respect to the installed state: nothing on the manager
        changes, so a raising composition leaves the outer scope installed.

        - push terms (vectors, poles, projections, affine ``%``) and ablation
          terms (``!``) are grouped by trigger, and each group is synthesized
          into one merged affine subspace
          (:func:`~drowse.geometry.inject.synthesize_subspace`);
        - each curved ``%`` term registers on its own.

        A vector lowers through the one push path: folded to a neutral-anchored
        one-pole ray and pushed label-form, exactly like an affine ``%`` term.
        Ablations slide their axis to the neutral-anchored origin.  A term's
        ``{…}`` layer clause (:func:`select_term_layers`) restricts its
        per-layer fragments, or a curved term's layers, before grouping.
        ``deps`` (when given) collects every registry object read, for the
        plan cache.

        The neutral baseline is built here if absent: composition runs under
        the push's exclusive lock, so it goes through the unguarded
        ``ensure`` rather than the public getters.
        """
        record = deps.append if deps is not None else (lambda _dep: None)
        artifacts = self._artifacts
        neutral = self._neutral
        neutral.ensure()
        neutral_means = neutral.require_means()
        whitener = neutral.resident_whitener
        record((lambda: neutral.means, neutral_means))
        record((lambda: neutral.resident_whitener, whitener))

        def _profile(name: str, role: str) -> dict[int, torch.Tensor]:
            prof = artifacts.ensure_profile_registered(name, role=role)
            record((lambda: artifacts.profiles.get(name), prof))
            return prof

        def _projected(key: str, term: ProjectedTerm) -> dict[int, torch.Tensor]:
            base = _profile(term.base, "projection base")
            onto = _profile(term.onto, "projection onto")
            memo = self._projections.get(key)
            if (
                memo is not None and memo[0] is base and memo[1] is onto
                and memo[2] is whitener
            ):
                return memo[3]
            projected = project_profile(base, onto, term.operator, whitener=whitener)
            self._projections[key] = (base, onto, whitener, projected)
            return projected

        def _layers(
            name: str, fitted: Iterable[int], scope: LayerScope,
        ) -> tuple[int, ...] | None:
            return select_term_layers(name, fitted, scope, n_layers=n_layers)

        n_layers = len(self._layers)
        plan = SteeringPlan()
        # trigger -> push [(basis_dirs, coord_dirs, coeff)] / ablate [(dirs, coeff)]
        # Ablation coefficients stay attached to their directions into
        # synthesis (``0.15 !x`` is a partial ablation, not a full one).  A
        # term's layer clause restricts its fragments before grouping, so
        # synthesis and the mean-1 share normalization see only those layers.
        grouped: dict[Trigger, tuple[list[Any], list[Any]]] = {}
        for name, entry in entries.items():
            if isinstance(entry, UnitAblationTerm):
                # A module pre-hook replacing the unit's activation by its
                # neutral mean, blended by the coefficient: never a residual
                # direction, so it joins no affine group.
                units = self._units
                if units is None:
                    raise SteeringCompositionError(
                        f"unit ablation {name!r} needs the model's units, which "
                        "this composer was built without"
                    )
                unit_stats = units.stats()
                record((lambda: neutral.unit_stats, unit_stats))
                site = units.site(entry.unit, stats=unit_stats)
                mlp = site.anatomy.mlp if site.sparse and site.anatomy is not None else None
                plan.add_unit_ablation(
                    name, module=site.module, start=site.start, stop=site.stop,
                    width=site.width, mean=site.mean, coeff=entry.coeff,
                    trigger=entry.trigger,
                    sparse=mlp if isinstance(mlp, SparseMLP) else None, kind=site.kind,
                )
                continue
            if isinstance(entry, AblationTerm):
                ablate_prof = _profile(entry.target, "ablation target")
                keep = _layers(name, ablate_prof, entry.layers)
                ablate_dirs = {
                    L: v.to(torch.float32).reshape(-1)
                    for L, v in _restrict(ablate_prof, keep).items()
                }
                grouped.setdefault(entry.trigger, ([], []))[1].append(
                    (ablate_dirs, entry.coeff),
                )
                continue
            if isinstance(entry, ManifoldTerm):
                manifold = artifacts.ensure_manifold_loaded(entry.manifold)
                record((lambda key=entry.manifold: artifacts.manifolds.get(key), manifold))
                keep = _layers(name, manifold.layers, entry.layers)
                if manifold.is_affine:
                    # Affine ``%`` joins the merged subspace as a rank-R push
                    # toward the position's per-layer coords.
                    basis_dirs, coord_dirs = affine_manifold_push(
                        manifold, entry.position,
                    )
                    grouped.setdefault(entry.trigger, ([], []))[0].append(
                        (_restrict(basis_dirs, keep), _restrict(coord_dirs, keep),
                         entry.along),
                    )
                else:
                    plan.add_manifold(
                        entry.manifold, manifold,
                        position=entry.position,
                        along=entry.along, onto=entry.onto,
                        trigger=entry.trigger,
                        layers=keep,
                    )
                continue
            bare, scope = split_layer_clause(name)
            if isinstance(entry, ProjectedTerm):
                alpha, trigger = float(entry.coeff), entry.trigger
                directions = _projected(bare, entry)
                scope = entry.layers
            else:
                alpha, trigger = entry
                directions = _profile(bare, "vector")
            directions = _restrict(directions, _layers(name, directions, scope))
            folded = fold_directions_to_subspace(
                bare, directions, neutral_means, whitener=whitener,
            )
            if not folded.layers:
                continue
            basis_dirs, coord_dirs = affine_manifold_push(
                folded, folded.node_labels[0],
            )
            grouped.setdefault(trigger, ([], []))[0].append(
                (basis_dirs, coord_dirs, alpha),
            )

        for i, (trigger, (push, ablate)) in enumerate(grouped.items()):
            synth = synthesize_subspace(
                push, ablate, neutral_means=neutral_means, whitener=whitener,
            )
            if synth.layers:
                plan.add_subspace(f"__affine__{i}", synth, trigger=trigger)
        return plan

    def term_layers(
        self, entries: Mapping[str, SteeringStackEntry],
    ) -> dict[str, TermLayers]:
        """Where each resolved term acts: its fitted layers, its share there, its selection.

        What the term editor draws a term's depth strip from (``POST
        .../steering/validate``).  Each term is weighed alone and unscoped, the
        way composition weighs it: a push (a vector, a pole, a projection, an
        affine ``%`` position) by its whitened displacement ``‖Δ_L‖_M``, a
        curved ``%`` term by its baked Mahalanobis share, an ablation evenly
        (its coefficient is exact at every layer it touches), a unit at its own
        layer.  Shares are mean 1 over the fitted layers; the selection is
        :func:`select_term_layers`, so a clause composition would refuse raises
        the same :class:`~drowse.errors.SteeringCompositionError`.  ``entries``
        come from :meth:`resolve`.  Nothing installed changes.
        """
        artifacts = self._artifacts
        n_layers = len(self._layers)
        with self._lock:
            neutral = self._neutral
            neutral.ensure()
            means = neutral.require_means()
            whitener = neutral.resident_whitener
            out: dict[str, TermLayers] = {}
            for name, entry in entries.items():
                scope: LayerScope
                if isinstance(entry, UnitAblationTerm):
                    layer = int(entry.unit.layer)
                    out[name] = TermLayers((layer,), (1.0,), (layer,))
                    continue
                if isinstance(entry, AblationTerm):
                    fitted = tuple(sorted(artifacts.profiles[entry.target]))
                    raw: dict[int, float] = dict.fromkeys(fitted, 1.0)
                    scope = entry.layers
                elif isinstance(entry, ManifoldTerm):
                    manifold = artifacts.manifolds[entry.manifold]
                    fitted = tuple(sorted(manifold.layers))
                    if manifold.is_affine:
                        raw = _push_share(
                            *affine_manifold_push(manifold, entry.position), whitener,
                        )
                    else:
                        raw = {L: float(manifold.mahalanobis_share[L]) for L in fitted}
                    scope = entry.layers
                else:
                    bare, scope = split_layer_clause(name)
                    if isinstance(entry, ProjectedTerm):
                        scope = entry.layers
                        directions = self.projection(name)
                        if directions is None:
                            directions = project_profile(
                                artifacts.profiles[entry.base],
                                artifacts.profiles[entry.onto],
                                entry.operator, whitener=whitener,
                            )
                    else:
                        directions = artifacts.profiles[bare]
                    fitted = tuple(sorted(directions))
                    folded = fold_directions_to_subspace(
                        bare, directions, means, whitener=whitener,
                    )
                    raw = _push_share(
                        *affine_manifold_push(folded, folded.node_labels[0]), whitener,
                    ) if folded.layers else {}
                chosen = select_term_layers(name, fitted, scope, n_layers=n_layers)
                out[name] = TermLayers(
                    fitted, _mean_one(raw, fitted), fitted if chosen is None else chosen,
                )
            return out

    def plan_for(self, entries: dict[str, SteeringStackEntry]) -> SteeringPlan:
        """The composed plan for a flattened stack head, cached by its entries.

        Stack entries are frozen, so the head itself is the key; a hit is
        reused only while every registry object it was composed from is still
        the one registered.  The plan memoizes its own lowering, so a hit also
        skips :class:`~drowse.steering.hooks.AffineOp` compilation.
        """
        key = tuple(entries.items())
        cached = self._plans.get(key)
        if cached is not None and cached.valid():
            self._plans.move_to_end(key)
            return cached.plan
        deps: list[tuple[Callable[[], object], object]] = []
        plan = self.compose(entries, deps)
        self._plans[key] = _CachedPlan(plan, deps)
        self._plans.move_to_end(key)
        while len(self._plans) > _PLAN_CACHE_SIZE:
            self._plans.popitem(last=False)
        return plan

    def rebuild_hooks(self) -> None:
        """Install the flattened stack head (or clear, when the stack is empty).

        The installed steering is a function of the stack: an empty stack
        uninstalls everything (offset buffers included), and a non-empty one
        installs its composed plan.  Composition and lowering run before the
        manager changes, so a failure leaves the previous plan installed.
        """
        flat = self.flatten_stack()
        if not flat:
            self._manager.clear_all()
            return
        plan = self.plan_for(flat)
        self._manager.install(plan, self._layers, self._device, self._dtype)

    def snapshot_steering_alphas(self) -> dict[str, float]:
        """Flatten the active steering stack for result steering receipts.

        For a plain vector entry, ``entry[0]`` is the signed push alpha.  For
        an ablation it is the ablation strength, and for a
        :class:`~drowse.steering.grammar.ManifoldTerm` it is ``along``: the
        push magnitude toward the position on an affine fit, a slide fraction
        capped at 1 on a curved one.  All are reported as one ``float`` for a
        uniform receipt; callers that need the kind read ``Steering.alphas``.
        """
        snap: dict[str, float] = {}
        for name, entry in self.flatten_stack().items():
            if isinstance(entry, (AblationTerm, UnitAblationTerm, ManifoldTerm, ProjectedTerm)):
                snap[name] = entry.coeff
                continue
            snap[name] = entry[0]
        return snap
