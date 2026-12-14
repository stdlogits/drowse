"""Unified steering-expression grammar and IR compiler.

One parser + formatter for the steering expression language shared across
every drowse input surface (Python, YAML, HTTP, CLI). Every surface
turns a user-supplied string into the same :class:`Steering` IR.

drowse-core implements the language (``crates/drowse-core/src/grammar/``:
lexer, parser, fold, formatter), and drowse.ai runs the same code through
its wasm build.  This module is the Python surface: the IR dataclasses, and
the conversion between them and the tuples ``drowse._core`` speaks.

Grammar::

    expr        := term (("+" | "-") term)*
    term        := [coeff ["*"]] ["!"] selector ["{" layers "}"] ["@" trigger]
    layers      := the layer-selector language of drowse.model.layers:
                   indices and a-b ranges ("4-8,20"), "all" or "workspace"
    selector    := atom (("~" | "|") atom | "%" position)?
    position    := signed_num ("," signed_num)* | label   # coord list | node label
    label       := NAME                                # a manifold node label
    atom        := [ns "/"] NAME ["." NAME] [":" variant]
                 | "sae" "/" INT
                 | ("jlens" | "slens") "/" "#" INT      # exact vocab id
                 | ("neuron" | "head") "/" UNIT         # L8n344 / L20h17
    trigger     := phase ["&" gate] | gate
    phase       := preset | ("first" | "after") ":" INT
    preset      := "before" | "after" | "both" | "thinking" | "response"
                 | "prompt" | "generated"
    gate        := "when" ":" probe_atom op NUM
    probe_atom  := [ns "/"] NAME ["." NAME] ["[" INT "]"]  # vector probe (e.g.
                                                       # "angry.calm"), optional
                                                       # coord-axis index ("personas[3]")
                 | [ns "/"] NAME ":" ("fraction" | "membership")  # subspace
                                                       # fraction / tube-fit density
                 | [ns "/"] NAME "@" NAME              # manifold label similarity (−dist)
                 | [ns "/"] NAME "~" NAME              # soft-assignment prob ∈ [0,1]
                 | "sae" "/" INT                       # resident SAE feature
                 | ("jlens" | "slens") "/" "#" INT     # token probe by vocab id
                 | ("neuron" | "head") "/" UNIT        # unit probe (one scalar:
                                                       # no channel suffix)
    op          := ">" | ">=" | "<" | "<="
    coeff       := signed_float ("," signed_float)?  # comma-run of ≤2;
                                                       # >1 value is valid
                                                       # ONLY on a "%" term.
                                                       # 1→along (onto off),
                                                       # 2→along,onto.
                                                       # Optional; defaults
                                                       # to DEFAULT_COEFF = 0.5
    variant     := "raw" | "sae" | "sae-" ID
                 | "role" | "role-" ID | "from" | "from-" ID

Reserved instrument namespaces (:data:`RESERVED_NAMESPACES`: ``jlens``,
``slens``, ``sae`` and the unit namespaces ``neuron``, ``head``, ``attn``,
``query``, ``expert``) name instrument units, not fitted concepts: the name after the ``/`` is kept verbatim (case-preserving, so
``jlens/Paris`` and ``@when:jlens/Paris`` agree and differ from
``jlens/paris``), takes no ``:variant``, and never routes through the
manifold tiers.

Unit atoms name one unit of the kinds neuron-lens catalogs
(:func:`~drowse.naming.parse_unit_ref`: case-insensitive input, canonical
text): ``neuron/L8n344`` an MLP neuron, ``head/L20h17`` a head,
``attn/L3a165`` an attention neuron, ``query/L7q440`` a query neuron,
``expert/L5e12`` an expert.  ``α neuron/…`` and ``α attn/…`` are plain terms
keyed by the atom (a push along the unit's write column; the sign of ``α``
picks the pole).  A head and an expert have no single write direction and a
query neuron writes the layer's recurrent state, not the residual, so ``α``
on those is a parse error; ``!<unit>`` is a :class:`UnitAblationTerm` (the
unit's activation replaced by its neutral mean, not a residual direction
ablation).
Unit atoms do not compose with ``~``, ``|`` or ``%`` and take no layer clause.

A ``{…}`` layer clause scopes the term to exact layers (``0.5 deceptive{12-20}``,
``!jlens/Paris{24-30}@response``, ``0.4 personas%hacker{workspace}``).  It
follows the whole selector, precedes ``@``, and is part of the term's
identity: the ``Steering.alphas`` key carries the canonical clause, so the
same selector under two clauses is two terms.  Unit atoms carry their own
layer and take no clause.

``!`` mean-ablates the selector (``h' = h − α(h·d̂ − μ·d̂)d̂``; bare
``!x`` is α=1.0); it does not compose with ``~`` / ``|`` / ``%``.  The
``%`` operator places a generation on a fitted manifold — the
``position`` is either a comma-separated list of authoring coordinates
(one per intrinsic dimension) or a single node-label string (sugar for
that node's coords); the parser only collects the payload, arity /
label-existence is validated at manifold-load time.

Probe gates: ``@when:<probe><op><threshold>`` fires the term only on
decode steps where the named probe's last reading satisfies the
comparison.  Implicit ``prompt=False`` (no probe reading during prefill).
A gate composes with a phase window as ``@<phase>&when:...``
(``@after&when:angry.calm>0.4`` = post-thinking *and* gated).

Counted decode windows: ``@first:N`` / ``@after:N`` are the grammar forms
of :meth:`Trigger.first` / :meth:`Trigger.after` — apply only to the first
``N`` generated tokens, or only from token ``N`` on.  The ``:N`` is
required, and is what separates ``@after:5`` (token window) from the bare
``@after`` preset (post-thinking).

Between them these cover every ``Trigger`` a public factory builds, so
``parse_expr(format_expr(s)) == s`` holds for any ``Steering`` whose
triggers came from the public surface.  A ``Trigger`` hand-built outside
that set has no grammar form and :func:`format_expr` raises rather than
emitting an unparseable string.

Manifold-probe gates extend the same shape over the two scalar channels
:class:`Monitor` exposes: ``@when:<manifold>:fraction <op> N``
fires on the subspace-fraction reading (the share of the centered
activation living in the manifold's PCA subspace), and
``@when:<manifold>@<label> <op> N`` fires on the negated distance to a
named node (larger = closer; label-similarity gates routinely use
negative thresholds).  The gate's probe string is stored verbatim
(``"emotions:fraction"``, ``"emotions@happy"``) so it matches the
key ``Monitor.flat_scalars`` already merges into
``TriggerContext.probe_scores``; no runtime gate machinery changes.

Coordinate-axis gates: a vector probe now reads out a coordinate per
intrinsic axis, so ``@when:<probe>[<i>] <op> N`` gates on one axis of the
probe's coordinate vector (``@when:personas[3] > 0.4``).  The index is
appended to the verbatim probe string (``"personas[3]"``) and the session
writes a matching per-axis scalar channel into ``probe_scores`` for every
axis, aliasing the bare ``<probe>`` to axis 0 — so an un-indexed gate on a
2-node concept (``@when:angry.calm > 0.4``) reads its single coordinate
exactly as before.

Concept names are ASCII identifiers: letter followed by any of
``[a-z0-9_-]``.  Multi-word concepts use underscores
(``artificial_intelligence``) — spaces separate tokens, so
``artificial intelligence`` errors with an underscore hint.  Quoted
identifiers are rejected.  Bipolar pairs join with ``.``
(``human.artificial_intelligence``).

A bare atom resolves through the bare-atom ladder
(:func:`drowse.store.selectors.resolve_bare_atom`: manifold-label tier, then
2-node manifold name, then plain canonical concept)
before the term lands in ``Steering.alphas``; a bipolar pole is itself a node
label, lowered to an affine ``%`` push.  Projection terms produce
:class:`ProjectedTerm` values that the composer materializes on scope entry.

Manifold steering: the ``%`` infix operator places a generation at a
point of a fitted manifold — ``manifold % coord_list``, e.g.
``0.7 emotions%0.3,0.8,0.0@response``.  The left operand is a manifold name
(not a concept; no pole resolution), the right is a comma-separated list
of authoring coordinates — one per intrinsic dimension of the manifold's
domain.  The parser only collects the coordinate tuple; arity and range
are validated at manifold-load time, when the domain is known.  A ``%``
selector does not compose with the ``~`` / ``|`` projection operators or
with ``!`` ablation.  Manifold terms produce :class:`ManifoldTerm` values;
the composer loads the manifold artifact and lowers it into the steering plan.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Optional, TYPE_CHECKING, cast

from drowse import _core
from drowse._shadow import shadowed
from drowse.errors import SteeringExprError
from drowse.naming import RESERVED_NAMESPACES, UNIT_TYPES, UnitRef
from drowse.steering.triggers import ProbeGate, Trigger

if TYPE_CHECKING:
    from drowse.steering.terms import AlphaEntry, Steering


#: A term's layer scope in the IR.  ``None`` acts on every layer the term is
#: fitted at; ``"workspace"`` on the model's workspace band intersected with
#: them; a sorted tuple on exactly those layers.  ``{all}`` canonicalizes to
#: ``None``.
LayerScope = tuple[int, ...] | Literal["workspace"] | None

#: Default coefficient when a term omits the explicit number — the observed
#: coherent-α sweet spot post-share-baking.
DEFAULT_COEFF: float = _core.DEFAULT_COEFF

#: Default coefficient for ablation terms.  Bare ``!x`` means "fully replace
#: the component along d̂ with the neutral-baseline mean"; partial ablation
#: (``0.5 !x``) blends the original component toward the mean.
DEFAULT_ABLATION_COEFF: float = _core.DEFAULT_ABLATION_COEFF

#: The parse error both "a manifold term doesn't compose" guards raise.
_MANIFOLD_COMPOSE_MSG: str = _core.MANIFOLD_COMPOSE_MSG

#: A trigger window's preset name (``TermPart.phase``).
TriggerPhase = Literal["both", "before", "response", "after", "thinking"]


@dataclass(frozen=True)
class ProjectedTerm:
    """Runtime projection entry in ``Steering.alphas``.

    Keyed by ``"<base><op><onto>[{clause}]"`` so duplicate references
    compose.  The steering composer projects the ``base`` profile against
    ``onto`` (``project_profile``) at lowering time and folds the result like
    a plain vector; the derived direction is never registered as a profile.
    ``layers`` is the term's :data:`LayerScope`.
    """
    coeff: float
    trigger: Trigger
    operator: Literal["~", "|"]
    base: str
    onto: str
    layers: LayerScope = None


@dataclass(frozen=True)
class AblationTerm:
    """Mean-replacement ablation entry in ``Steering.alphas``.

    ``SteeringComposer.compose`` lowers it to an ablate fragment that
    ``synthesize_subspace`` folds into the merged affine subspace (per-axis
    ``κ`` on the ablation axes). Stored as a value inside
    ``Steering.alphas``; the key is ``"!<target>[{clause}]"`` so ablation
    entries never collide with plain-term entries on the same concept.
    ``layers`` is the term's :data:`LayerScope`.
    """
    coeff: float
    trigger: Trigger
    target: str
    layers: LayerScope = None


@dataclass(frozen=True)
class UnitAblationTerm:
    """Unit mean-ablation entry in ``Steering.alphas``: ``!neuron/…``, ``!head/…``,
    ``!attn/…``, ``!query/…``, ``!expert/…``.

    Silences one unit: its activation (a neuron's ``act``, a head's ``z_h``,
    an attention neuron's gated coordinate, an expert's output) is replaced
    by its neutral mean, blended by ``coeff`` (bare ``!`` is 1.0).
    Lowered as a unit hook, never as a residual direction ablation, so it is
    not an :class:`AblationTerm`.  Keyed ``"!neuron/L8n344"``; a unit carries
    its layer, so there is no layer clause.
    """
    unit: UnitRef
    coeff: float
    trigger: Trigger


@dataclass(frozen=True)
class ManifoldTerm:
    """Manifold-steering entry in ``Steering.alphas``.

    Produced by a ``manifold % position`` term.  The composer loads the
    named :class:`~drowse.geometry.manifold.Manifold` artifact on scope entry
    and lowers the term into the steering plan: an affine (flat) fit joins
    the merged push subspace, a curved fit gets its own along/onto injection
    (:func:`~drowse.geometry.inject.subspace_inject`).  Stored as a value
    inside ``Steering.alphas`` under the key
    ``"<manifold>%<position>[{clause}]"`` so two positions on the same
    manifold compose as distinct entries and never collide with plain /
    projected / ablation keys.  ``layers`` is the term's :data:`LayerScope`.

    The two coefficients:

    - ``along`` — slide the projected foot toward ``position`` geodesically
      in coordinate space (the principled "directional" op).  On an affine
      fit it is the signed, unclamped push magnitude (negative pushes away);
      on a curved fit it is a fraction of the way to the position — values
      above 1 cap at 1 and a negative value raises
      :class:`~drowse.errors.SteeringCompositionError`, since a curved
      position has no opposite.
    - ``onto`` — collapse the off-manifold, in-subspace residual onto the
      surface, a fraction in ``[0, 1]`` (vacuous when the surface fills its
      subspace, so ignored on an affine fit).

    The off-*subspace* residual is always kept verbatim, which is what lets a
    manifold term compose with neighbors at zero cross-talk; ``~`` / ``|``
    semantics live inside the subspace, as push/ablation axes of the merged
    affine basis.

    The grammar's coefficient slot expands to a comma-run of ≤ 2: one coeff
    ⇒ ``along`` (``onto`` off); two ⇒ ``along, onto``.  ``manifold`` is the
    registry key — namespace-qualified when the user typed a namespace,
    variant-suffixed when not ``raw``.

    ``position`` is either:

    - A tuple of authoring coordinates — one float per intrinsic
      dimension of the manifold's domain (the historical shape, e.g.
      ``(0.3, 0.8)`` on a 2-D affect manifold).
    - A node label string — sugar for "the coords of the node labeled
      <s> on this manifold", resolved at scope entry via
      :meth:`Manifold.resolve_position`.  The label form makes
      ``persona%pirate`` a first-class steering term parallel to
      ``persona%0.3,0.8``.

    Round-trip via :func:`format_expr` preserves the authored form.
    """
    along: float
    onto: float
    trigger: Trigger
    manifold: str
    position: tuple[float, ...] | str
    layers: LayerScope = None

    @property
    def coeff(self) -> float:
        """Representative scalar — the ``along`` (directional) coefficient.

        Read by the uniform telemetry / snapshot / role-aggregation sites
        that want one "how strongly is this term steering" number; ``along``
        is the directional strength that picks the node, so it is the right
        representative.  Not a stored field — there is no dual shape.
        """
        return self.along


# ---------------------------------------------------------- the seam ---
#
# ``drowse._core`` speaks tuples (see ``crates/drowse-core-py/src/lib.rs``):
# a trigger is ``(prompt, generated, thinking, response, first_n, after_n,
# gate)`` with the gate ``(probe, op, threshold)``; an IR entry is a tuple
# tagged by kind.  These convert both ways.

_TriggerWire = tuple[
    bool, bool, bool, bool, Optional[int], Optional[int],
    Optional[tuple[str, str, float]],
]
_U32 = 1 << 32
_GATE_OPS = frozenset({">", ">=", "<", "<="})


def _trigger_wire(trig: Trigger) -> _TriggerWire:
    gate = trig.gate
    counts_ok = all(n is None or 0 <= n < _U32 for n in (trig.first_n, trig.after_n))
    if not counts_ok or (gate is not None and gate.op not in _GATE_OPS):
        raise SteeringExprError(
            f"trigger {trig!r} has no steering-expression form; it is "
            f"programmatic-only and cannot be rendered to a string"
        )
    return (
        bool(trig.prompt), bool(trig.generated), bool(trig.thinking),
        bool(trig.response), trig.first_n, trig.after_n,
        None if gate is None else (gate.probe, gate.op, float(gate.threshold)),
    )


#: The preset objects by wire form: a parsed trigger equal to a preset *is*
#: the preset, since hooks short-circuit on ``trigger is Trigger.BOTH``.
_PRESETS: dict[_TriggerWire, Trigger] = {
    _trigger_wire(t): t
    for t in (
        Trigger.BOTH, Trigger.GENERATED_ONLY, Trigger.PROMPT_ONLY,
        Trigger.AFTER_THINKING, Trigger.THINKING_ONLY,
    )
}


def _trigger(wire: _TriggerWire) -> Trigger:
    preset = _PRESETS.get(wire)
    if preset is not None:
        return preset
    prompt, generated, thinking, response, first_n, after_n, gate = wire
    return Trigger(
        prompt=prompt, generated=generated, thinking=thinking, response=response,
        first_n=first_n, after_n=after_n,
        gate=None if gate is None else ProbeGate(
            probe=gate[0], op=cast(Any, gate[1]), threshold=gate[2],
        ),
    )


def _entry(item: tuple[Any, ...]) -> tuple[str, "AlphaEntry"]:
    kind, key = item[0], item[1]
    if kind == "vector":
        _, _, coeff, wire = item
        return key, coeff if wire is None else (coeff, _trigger(wire))
    if kind == "projected":
        _, _, coeff, wire, op, base, onto, layers = item
        return key, ProjectedTerm(coeff, _trigger(wire), op, base, onto, layers)
    if kind == "ablation":
        _, _, coeff, wire, target, layers = item
        return key, AblationTerm(coeff, _trigger(wire), target, layers)
    if kind == "unit":
        _, _, namespace, layer, index, coeff, wire = item
        return key, UnitAblationTerm(UNIT_TYPES[namespace](layer, index), coeff, _trigger(wire))
    _, _, along, onto, wire, manifold, position, layers = item
    return key, ManifoldTerm(along, onto, _trigger(wire), manifold, position, layers)


def _wire(key: str, val: "AlphaEntry") -> tuple[Any, ...]:
    if isinstance(val, ProjectedTerm):
        return ("projected", key, float(val.coeff), _trigger_wire(val.trigger),
                val.operator, val.base, val.onto, val.layers)
    if isinstance(val, AblationTerm):
        return ("ablation", key, float(val.coeff), _trigger_wire(val.trigger),
                val.target, val.layers)
    if isinstance(val, UnitAblationTerm):
        unit = val.unit
        return ("unit", key, unit.namespace, unit.layer, unit.index,
                float(val.coeff), _trigger_wire(val.trigger))
    if isinstance(val, ManifoldTerm):
        position = val.position if isinstance(val.position, str) else tuple(
            float(x) for x in val.position
        )
        return ("manifold", key, float(val.along), float(val.onto),
                _trigger_wire(val.trigger), val.manifold, position, val.layers)
    if isinstance(val, tuple):
        return ("vector", key, float(val[0]), _trigger_wire(val[1]))
    return ("vector", key, float(cast(float, val)), None)


def _steering_wire(steering: "Steering") -> tuple[list[tuple[Any, ...]], _TriggerWire]:
    return (
        [_wire(key, val) for key, val in steering.alphas.items()],
        _trigger_wire(steering.trigger),
    )


def _index_provider() -> Callable[[], _core.SelectorIndex]:
    # ``store`` sits below ``steering``; imported at call time like the
    # selector walk it reads.
    from drowse.store.selectors import selector_index

    return selector_index


# ---------------------------------------------------------------- public ---

@shadowed("legacy_grammar.format_layer_clause")
def format_layer_clause(layers: LayerScope) -> str:
    """The canonical ``{…}`` clause of a :data:`LayerScope` (``""`` for ``None``).

    Indices render sorted with each run of consecutive layers as ``a-b``
    (:func:`~drowse.model.layers.format_layer_indices`); ``workspace``
    renders lower-case.
    """
    return _core.format_layer_clause(layers)


@shadowed("legacy_grammar.split_layer_clause")
def split_layer_clause(key: str) -> tuple[str, LayerScope]:
    """Split a ``Steering.alphas`` key into its bare key and :data:`LayerScope`.

    ``"deceptive{12-20}"`` → ``("deceptive", (12, …, 20))``; a key without a clause
    returns ``(key, None)``.  A plain vector carries its clause only in its
    key, so the composer reads it back through here.
    """
    return _core.split_layer_clause(key)


@shadowed("legacy_grammar.parse_expr")
def parse_expr(
    text: str,
    *,
    namespace: Optional[str] = None,
    profile_names: Optional[set[str]] = None,
) -> "Steering":
    """Parse a steering expression string into a :class:`Steering` IR.

    ``namespace`` scopes bare-atom resolution to a single namespace; when
    ``None``, the bare-atom ladder raises
    :class:`~drowse.store.selectors.AmbiguousSelectorError` if a bare atom
    matches manifolds across multiple namespaces.  The installed-manifold
    index is read only if some bare atom needs a manifold tier.

    ``profile_names`` is a session-local override set: when a plain term's
    canonical registry key exactly matches an in-memory profile, that profile
    wins over the installed-manifold tiers for that parse only.
    """
    from drowse.steering.terms import Steering

    items = _core.parse_expr(text, namespace, profile_names, _index_provider())
    return Steering(alphas=dict(_entry(item) for item in items))


@shadowed("legacy_grammar.format_expr")
def format_expr(steering: "Steering") -> str:
    """Render a :class:`Steering` back into canonical expression form.

    Round-trips with :func:`parse_expr` for any IR produced by the parser.
    Entries whose trigger equals :data:`Trigger.BOTH` omit the ``@`` tag;
    entries whose coefficient is negative are emitted via ``-`` separators
    (first term carries the sign verbatim).  A layer clause renders in
    canonical form (:func:`format_layer_clause`); a plain term's rides in its
    key.
    """
    return _core.format_expr(*_steering_wire(steering))


TermOp = Literal["push", "ablate", "project", "position"]


@dataclass(frozen=True)
class TermPart:
    """One term of a :class:`Steering`, in order: its text and its fields.

    ``text`` is the term alone as :func:`format_expr` writes it (its leading
    sign included: ``-!jlens/storm``); :func:`format_expr` is these texts
    joined.  The fields are what a client needs to show the term as a chip
    without a parser of its own (the dashboard's recipe row,
    ``POST .../steering/validate``):

    - ``op``: ``push`` (a plain term: a vector, a pole, an instrument atom, a
      neuron), ``ablate`` (``!x``, units included), ``project`` (``a~b`` /
      ``a|b``) or ``position`` (``m%pos``);
    - ``target``: the selector without coefficient, clause or trigger
      (``default/deceptive:sae``, ``jlens/#12``, ``neuron/L8n344``; a
      projection's ``a~b``; a position's manifold);
    - ``coeff`` (a position's ``along``) and ``onto`` (a position's collapse,
      0 otherwise);
    - ``position``: a position's node label or coordinates, else ``None``;
    - ``layers``: the ``{…}`` clause as a :data:`LayerScope`;
    - ``trigger``: the ``@`` clause without the ``@`` (``response``,
      ``when:slens/owl>3``), ``None`` for :data:`Trigger.BOTH`;
    - the same trigger in fields: ``phase``, its window's preset name
      (``both``, ``before``, ``response``, ``after``, ``thinking``; ``None``
      for a counted window), ``first_n`` / ``after_n`` (``@first:N`` /
      ``@after:N``) and ``gate``, its probe gate (``@…&when:…``; a bare
      ``@when:`` is phase ``response`` with a gate);
    - ``projection``: a projection's ``(base, operator, onto)``, else ``None``.
    """

    text: str
    op: TermOp
    target: str
    coeff: float
    onto: float
    position: str | tuple[float, ...] | None
    layers: LayerScope
    trigger: str | None
    phase: TriggerPhase | None
    first_n: int | None
    after_n: int | None
    gate: ProbeGate | None
    projection: tuple[str, Literal["~", "|"], str] | None


@shadowed("legacy_grammar.term_parts")
def term_parts(steering: "Steering") -> list[TermPart]:
    """Every term of ``steering`` in order, each as :class:`TermPart`."""
    out: list[TermPart] = []
    for part in _core.term_parts(*_steering_wire(steering)):
        gate = part[11]
        out.append(TermPart(
            *part[:11],
            None if gate is None else ProbeGate(gate[0], cast(Any, gate[1]), gate[2]),
            part[12],
        ))
    return out


@shadowed("legacy_grammar.referenced_selectors")
def referenced_selectors(
    text: str,
) -> list[tuple[Optional[str], str, str]]:
    """Return every **concept atom** ``(namespace, concept, variant)`` in ``text``.

    Walks the syntax before pole resolution so namespace prefixes survive —
    useful at install time, when the CLI needs to know which pack to fetch
    for each atom.  Projection terms contribute two entries (base + onto);
    a ``{…}`` layer clause is not part of an atom and never appears.

    Concept atoms *only*: a ``%`` manifold term names an artifact, not a
    concept, and is skipped.  A caller preflighting artifacts (rather than
    concepts) — deciding what to fetch or register before a generation — has
    to handle manifold terms itself by walking ``parse_expr(text).alphas``
    for :class:`ManifoldTerm` values.
    """
    return _core.referenced_selectors(text)


__all__ = [
    "DEFAULT_COEFF",
    "DEFAULT_ABLATION_COEFF",
    "RESERVED_NAMESPACES",
    "AblationTerm",
    "LayerScope",
    "ManifoldTerm",
    "ProjectedTerm",
    "SteeringExprError",
    "TermOp",
    "TriggerPhase",
    "TermPart",
    "UnitAblationTerm",
    "format_layer_clause",
    "parse_expr",
    "format_expr",
    "term_parts",
    "referenced_selectors",
    "split_layer_clause",
]
