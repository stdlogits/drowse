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

import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, Protocol

import torch

from drowse.errors import (
    ConcurrentExtractionError,
    ConcurrentGenerationError,
    RoleBaselineMismatchWarning,
    SteeringCompositionError,
)
from drowse import _core
from drowse.events import EventBus, SteeringApplied, SteeringCleared
from drowse.geometry.coreconv import core_manifold, np32, t32, whitener_core
from drowse.geometry.fold import project_profile
from drowse.steering.grammar import (
    AblationTerm,
    UnitAblationTerm,
    LayerScope,
    ManifoldTerm,
    ProjectedTerm,
    format_layer_clause,
    split_layer_clause,
)
from drowse.steering.hooks import SteeringManager, SteeringPlan, _site_point
from drowse.steering.terms import (
    Steering,
    SteeringStackEntry,
    entry_coeff,
    entry_trigger,
    term_entry,
)
from drowse.steering.triggers import Trigger

if TYPE_CHECKING:
    import numpy as np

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
    """True iff ``trigger`` touches the prompt residual stream before its
    last position.

    A term steers the prompt's positions exactly when its phase includes the
    prompt and it carries no probe gate (gates report inactive during
    prefill — there is no post-forward score yet).  A generated-scope term
    steers the prompt's last position (generated position 0) as well, which
    no cached prefix holds: a prefix cache hit always leaves a non-empty
    suffix to prefill.
    """
    return trigger.fires(prefill=True)


def _np32(t: torch.Tensor) -> "np.ndarray":
    """A flat fp32 numpy copy of a direction or mean."""
    return np32(t.reshape(-1))


def _np32_map(tensors: Mapping[int, torch.Tensor]) -> "dict[int, np.ndarray]":
    return {int(layer): _np32(t) for layer, t in tensors.items()}


def _scope_wire(scope: LayerScope) -> "Literal['workspace'] | tuple[int, ...] | None":
    if scope is None or scope == "workspace":
        return scope
    return tuple(int(i) for i in scope)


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
    its fitted layers.  drowse-core's ``compose::select_term_layers``.
    """
    chosen = _core.select_term_layers(
        term, [int(layer) for layer in fitted], _scope_wire(scope), int(n_layers),
    )
    return None if chosen is None else tuple(chosen)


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


def affine_manifold_push(
    manifold: "Manifold", position: "tuple[float, ...] | str",
) -> "tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]":
    """An affine ``%`` term as a rank-R push fragment per layer:
    ``({layer: (R, D) basis}, {layer: (R,) target coords})``, fp32 CPU.

    A label targets its node's per-layer coordinates.  A coordinate position
    interpolates them with the node layout's cardinal RBF weights (exact at
    the nodes, so a node's coordinates reproduce its label), its arity
    checked against the domain (:class:`~drowse.errors.ManifoldArityError`);
    a layout with no interpolant is a :class:`~drowse.errors.SteeringExprError` advising
    the label form.  drowse-core's ``compose::affine_manifold_push``.
    """
    basis, coords = _core.affine_manifold_push(core_manifold(manifold), position)
    return (
        {int(layer): t32(rows) for layer, rows in basis.items()},
        {int(layer): t32(c) for layer, c in coords.items()},
    )


def resolve_scope_role(
    entries: Mapping[str, SteeringStackEntry],
    manifolds: "Mapping[str, Manifold]",
) -> tuple[str | None, list[str]]:
    """The assistant-role label a scope's resolved entries imply.

    Two tiers.  Explicit ``:role-<id>`` variants on additive terms must agree
    (mixing roles in one scope has no defined semantics, so a conflict raises
    :class:`~drowse.errors.SteeringExprError`); a plain term mixed in is allowed but warned
    about, since its extraction baseline was the standard assistant role.
    Each manifold term implies a role through its nearest node; distinct
    implied roles resolve to the highest ``|coeff|`` with a warning.  An
    explicit role wins over a manifold-implied one, again with a warning when
    they disagree.  Nodes that opt out of role substitution abstain.
    drowse-core's ``compose::resolve_scope_role``.

    Returns ``(role, warning_messages)``.
    """
    wire: list[tuple[Any, ...]] = []
    for scoped_key, entry in entries.items():
        if isinstance(entry, (tuple, ProjectedTerm)):
            wire.append(("additive", scoped_key))
        elif isinstance(entry, ManifoldTerm):
            manifold = manifolds.get(entry.manifold)
            wire.append((
                "manifold", None if manifold is None else core_manifold(manifold),
                entry.position, float(entry.coeff),
            ))
        else:
            wire.append(("other",))
    return _core.resolve_scope_role(wire)


class PlanBuilder:
    """A steering program composed term by term, plus its unit sites.

    The torch side of drowse-core's ``Composer``: each ``add_*`` converts
    its operands to the core's CPU arrays and registers the term, checking
    it as it registers; :meth:`build` synthesizes each trigger group's
    affine terms into one frame per layer, lowers the curved terms (then
    the affine frames against them) and the unit terms, and returns the
    :class:`~drowse.steering.hooks.SteeringPlan`.  ``means`` are the neutral
    means (``{layer: (D,)}``, tensors or fp32 arrays) and ``whitener`` the
    neutral :class:`~drowse.geometry.whitener.LayerWhitener`; a builder
    with only curved or unit terms needs neither.
    """

    def __init__(
        self,
        *,
        n_layers: int,
        means: "Mapping[int, torch.Tensor | np.ndarray] | None" = None,
        whitener: Any = None,
    ) -> None:
        core_means = {
            int(layer): mean if not isinstance(mean, torch.Tensor) else _np32(mean)
            for layer, mean in (means or {}).items()
        }
        self._composer = _core.Composer(int(n_layers), core_means, whitener_core(whitener))
        self._sites: dict[tuple[int, str], UnitSite] = {}

    def add_push(
        self,
        basis: Mapping[int, torch.Tensor],
        coords: Mapping[int, torch.Tensor],
        coeff: float,
        *,
        trigger: Trigger = Trigger.BOTH,
    ) -> None:
        """A raw push fragment: per layer an ``(R, D)`` basis and its ``(R,)``
        target coordinates, pushed by ``coeff`` (what a vector or an affine
        ``%`` term lowers to)."""
        self._composer.add_push(
            {int(L): np32(b.reshape(-1, b.shape[-1])) for L, b in basis.items()},
            _np32_map(coords), float(coeff), trigger.wire(),
        )

    def add_ablate(
        self,
        directions: Mapping[int, torch.Tensor],
        coeff: float,
        *,
        trigger: Trigger = Trigger.BOTH,
    ) -> None:
        """A raw ablation fragment: per layer the directions to remove
        (``(D,)`` or ``(R, D)``), by ``coeff``."""
        self._composer.add_ablate(
            {int(L): np32(d.reshape(-1, d.shape[-1])) for L, d in directions.items()},
            float(coeff), trigger.wire(),
        )

    def add_vector(
        self,
        name: str,
        directions: Mapping[int, torch.Tensor],
        alpha: float,
        *,
        trigger: Trigger = Trigger.BOTH,
        layers: LayerScope = None,
    ) -> None:
        """A vector or projected profile ``{layer: (D,)}`` pushed by ``alpha``:
        folded to a neutral-anchored one-node ray and pushed label-form, like
        an affine ``%`` term.  ``name`` is the stack key (its bare key names
        the fold)."""
        self._composer.add_vector(
            name, _np32_map(directions), float(alpha), trigger.wire(), _scope_wire(layers),
        )

    def add_ablation(
        self,
        name: str,
        directions: Mapping[int, torch.Tensor],
        coeff: float,
        *,
        trigger: Trigger = Trigger.BOTH,
        layers: LayerScope = None,
    ) -> None:
        """A ``!`` ablation of a profile ``{layer: (D,)}`` by ``coeff`` (a
        fraction, signed or past 1 for the extrapolating forms)."""
        self._composer.add_ablation(
            name, _np32_map(directions), float(coeff), trigger.wire(), _scope_wire(layers),
        )

    def add_manifold(
        self,
        name: str,
        manifold: "Manifold",
        position: "tuple[float, ...] | str",
        along: float,
        onto: float = 0.0,
        *,
        trigger: Trigger = Trigger.BOTH,
        layers: LayerScope = None,
        term: str | None = None,
    ) -> None:
        """A ``%`` term toward ``position`` (a coord tuple or a node label).

        On an affine fit it joins its trigger group as a rank-R push by
        ``along``.  On a curved fit ``along`` slides the foot toward the
        position as a fraction in ``[0, 1]`` (values above 1 cap at 1) and
        ``onto`` collapses the off-surface residual; a negative value has no
        meaning there and raises (a curved position has no opposite, so the
        loom's ``inverted`` regen lands here too).  ``name`` is the
        manifold's registry key, ``term`` the stack key a ``{…}`` clause
        error names (default ``name``).
        """
        if not manifold.is_affine:
            manifold.validate_runtime_geometry()
        self._composer.add_manifold(
            name, core_manifold(manifold),
            position if isinstance(position, str) else tuple(float(c) for c in position),
            float(along), float(onto), trigger.wire(), _scope_wire(layers), term,
        )

    def add_unit_ablation(
        self,
        name: str,
        site: "UnitSite",
        coeff: float,
        *,
        trigger: Trigger = Trigger.BOTH,
    ) -> None:
        """A unit mean-ablation at ``site``: its coordinates become
        ``(1 − coeff)·x + coeff·mean`` (``coeff`` 1 is exact mean-ablation)."""
        point = _site_point(site)
        self._composer.add_unit(
            name, int(site.layer), point, int(site.start), int(site.stop), int(site.width),
            _np32(site.mean), float(coeff), trigger.wire(), site.kind == "expert",
        )
        self._sites.setdefault((int(site.layer), point), site)

    def build(self) -> SteeringPlan:
        """The plan; this builder is spent."""
        return SteeringPlan(self._composer.finish(), self._sites)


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
        resolves unit ablation sites (``!L8/mlp344``, ``!L20/Q17``) (``None``: unit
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
        # The neutral means as core arrays, keyed on the means object.
        self._means_memo: "tuple[object, dict[int, np.ndarray]] | None" = None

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
        ``jlens/`` atom or a unit), so it holds the exclusive model lock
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
        """Every probe gate the installed program reads, as ``(scalar key,
        GateRef)`` in first-use order: the program's typed gate sources
        (``Program.gate_sources``, one per distinct key), converted.  The read
        plane resolves them against the attached rosters."""
        from drowse.readout.types import gate_ref_of

        plan = self._manager.plan
        if plan is None:
            return []
        program = plan.program
        reads = program.reads()
        return [
            (key, gate_ref_of(reads[read][0], kind, arg))
            for key, read, (kind, arg) in program.gate_sources()
        ]

    def steering_active_in_prefill(self) -> bool:
        """Return True iff any active steering term fires on the prompt's
        positions before its last.

        When this is False the prompt's prefill up to its last position is
        numerically identical to the *unsteered* prefill, so a cached
        unsteered prefix KV stays valid for reuse (a prefix never holds the
        prompt's last position, which a generated-scope term steers); it is
        the gate the prefix-cache consume path keys on.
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
        The math is drowse-core's (``compose``; :class:`PlanBuilder`):

        - push terms (vectors, poles, projections, affine ``%``) and ablation
          terms (``!``) are grouped by trigger, and each group is synthesized
          into one merged affine frame per layer;
        - each curved ``%`` term lowers on its own, before the affine writes
          at its layers, which are orthogonalized against it;
        - each unit ablation lowers to its site.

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

        builder = PlanBuilder(
            n_layers=len(self._layers), means=self._core_means(neutral_means),
            whitener=whitener,
        )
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
                builder.add_unit_ablation(name, site, entry.coeff, trigger=entry.trigger)
                continue
            if isinstance(entry, AblationTerm):
                builder.add_ablation(
                    name, _profile(entry.target, "ablation target"), entry.coeff,
                    trigger=entry.trigger, layers=entry.layers,
                )
                continue
            if isinstance(entry, ManifoldTerm):
                manifold = artifacts.ensure_manifold_loaded(entry.manifold)
                record((lambda key=entry.manifold: artifacts.manifolds.get(key), manifold))
                builder.add_manifold(
                    entry.manifold, manifold, entry.position, entry.along, entry.onto,
                    trigger=entry.trigger, layers=entry.layers, term=name,
                )
                continue
            bare, scope = split_layer_clause(name)
            if isinstance(entry, ProjectedTerm):
                alpha, trigger = float(entry.coeff), entry.trigger
                directions = self._projected(bare, entry, _profile, whitener)
                scope = entry.layers
            else:
                alpha, trigger = entry
                directions = _profile(bare, "vector")
            builder.add_vector(name, directions, alpha, trigger=trigger, layers=scope)
        return builder.build()

    def _projected(
        self,
        key: str,
        term: ProjectedTerm,
        profile: Callable[[str, str], dict[int, torch.Tensor]],
        whitener: Any,
    ) -> dict[int, torch.Tensor]:
        """The projected profile a ``~``/``|`` term composes with, memoized on
        the identities of its operands and the whitener."""
        base = profile(term.base, "projection base")
        onto = profile(term.onto, "projection onto")
        memo = self._projections.get(key)
        if (
            memo is not None and memo[0] is base and memo[1] is onto
            and memo[2] is whitener
        ):
            return memo[3]
        projected = project_profile(base, onto, term.operator, whitener=whitener)
        self._projections[key] = (base, onto, whitener, projected)
        return projected

    def _core_means(self, means: dict[int, torch.Tensor]) -> "dict[int, np.ndarray]":
        """The neutral means as fp32 arrays, converted once per means object."""
        memo = self._means_memo
        if memo is not None and memo[0] is means:
            return memo[1]
        arrays = _np32_map(means)
        self._means_memo = (means, arrays)
        return arrays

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
        drowse-core's ``compose::term_layers``.
        """
        artifacts = self._artifacts
        n_layers = len(self._layers)
        with self._lock:
            neutral = self._neutral
            neutral.ensure()
            means = self._core_means(neutral.require_means())
            whitener = whitener_core(neutral.resident_whitener)
            out: dict[str, TermLayers] = {}
            for name, entry in entries.items():
                scope: LayerScope
                source: tuple[Any, ...]
                if isinstance(entry, UnitAblationTerm):
                    source, scope = ("unit", int(entry.unit.layer)), None
                elif isinstance(entry, AblationTerm):
                    source = ("ablation", [int(L) for L in artifacts.profiles[entry.target]])
                    scope = entry.layers
                elif isinstance(entry, ManifoldTerm):
                    manifold = artifacts.manifolds[entry.manifold]
                    source = ("manifold", core_manifold(manifold), entry.position)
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
                                entry.operator, whitener=neutral.resident_whitener,
                            )
                    else:
                        directions = artifacts.profiles[bare]
                    source = ("push", _np32_map(directions))
                fitted, share, layers = _core.term_layers(
                    name, source, _scope_wire(scope), n_layers, means, whitener,
                )
                out[name] = TermLayers(tuple(fitted), tuple(share), tuple(layers))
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
