"""Token-window triggers for selective steering activation.

A ``Trigger`` gates when a steering contribution fires during generation:
only during prompt prefill, only during response tokens, only within
thinking sections, only within the first/last N generated tokens, only
when a probe reading crosses a threshold, etc.  Attach one to a steering
entry (``Steering.alphas["name"] = (alpha, trigger)``) or at the
per-``Steering`` default (``Steering(..., trigger=Trigger.AFTER_THINKING)``).

Triggers compose in the steering program: entries sharing a trigger merge
into one affine write, distinct triggers get distinct writes, and each
trigger becomes one program control.  The predicate is drowse-core's
(``ir::Control::fires``): the steering manager evaluates every control once
per forward (:meth:`~drowse.steering.hooks.SteeringManager.begin_forward`)
and a hook reads the result.  :meth:`Trigger.fires` evaluates one trigger
at one position the same way.

**Generated positions**.  Generated position ``n`` is the one whose output
samples generated token ``n``.  Position 0 is the prompt's last position,
which the prefill runs; position ``n ≥ 1`` is the decode step feeding token
``n − 1`` back.  A generated-scope trigger (``@response``, ``@first:N``,
``@after:N``, ``@thinking``) steers position 0 too, on the prefill's last
row alone, so ``@first:N`` steers exactly ``N`` generated tokens
(2026-12-15; before, the prefill's last row was a prompt position and
``@first:N`` steered ``N − 1``).

**Probe gates**.  ``Trigger.gate`` carries an optional :class:`ProbeGate`
that consults the live monitor reading for a named probe at the current
generation step, e.g. "fire calm-steering only when the angry probe reads
above 0.4".  The generation loop's score callback supplies last-step scores
to the next forward; when a gate is present and the score isn't available
(prefill, or no reading for the probe) the trigger reports inactive.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Optional, cast

from drowse import _core


# Comparison operators a :class:`ProbeGate` accepts.  Stored as the raw
# string so format/parse round-trip cleanly through the steering grammar.
ProbeGateOp = Literal[">", ">=", "<", "<="]

#: drowse-core's control tuple: ``(prompt, generated, thinking, response,
#: first_n, after_n, (probe, op, threshold) | None)``.
TriggerWire = tuple[
    bool, bool, bool, bool, Optional[int], Optional[int],
    Optional[tuple[str, str, float]],
]
_U32_MAX = (1 << 32) - 1


@dataclass(frozen=True)
class ProbeGate:
    """Threshold gate on a live probe reading.

    Fires iff the probe's last-step score satisfies ``score <op>
    threshold``.  When the score is missing (during prompt prefill there is
    no reading yet) the gate reports inactive; it never raises.

    ``probe`` is the verbatim scalar key an instrument emits for the gated
    probe — a geometry probe and channel (``"angry.calm"``,
    ``"emotions:fraction"``, ``"default/emotions@happy"``) or an instrument
    atom (``"jlens/Paris"``, ``"jlens/#1234"``, ``"sae/12"``).

    Frozen so two ``Trigger`` instances with identical gates compare
    equal, which the composer's per-trigger grouping relies on.
    """

    probe: str
    op: ProbeGateOp
    threshold: float


@dataclass(frozen=True)
class Trigger:
    """When a steering contribution should fire during generation.

    prompt:    apply at the prompt's positions (the prefill).
    generated: apply at generated positions: the prompt's last position,
               whose output samples the first token, then every decode
               step.
    thinking:  apply when the position produces thinking content (at the
               prompt's last position, when the prompt ends inside a
               thinking section).
    response:  apply when the position produces the non-thinking response
               region (all post-thinking states). A preamble/channel-
               delimiter step is treated as response-like — ``thinking``
               is False unless actively inside the thinking section.
    first_n:   if set, apply only when ``gen_step < first_n``. A position's
               ``gen_step`` is the index of the generated token it
               produces: the prompt's last position produces token 0, the
               first decode step token 1, so ``first_n=N`` steers exactly
               ``N`` generated tokens. Applies to generated positions only.
    after_n:   if set, apply only when ``gen_step >= after_n``: every
               generated token after the first ``after_n``.

    Presets are defined as class-level constants at the bottom of this
    module (``Trigger.BOTH``, ``Trigger.GENERATED_ONLY``, etc.). Build
    custom triggers by constructing the dataclass directly.
    """

    prompt: bool = True
    generated: bool = True
    thinking: bool = True
    response: bool = True
    first_n: int | None = None
    after_n: int | None = None
    gate: ProbeGate | None = None

    # Preset slots — assigned at module load below the class.  ClassVar
    # keeps the dataclass machinery from treating them as instance fields.
    BOTH: ClassVar["Trigger"]
    GENERATED_ONLY: ClassVar["Trigger"]
    PROMPT_ONLY: ClassVar["Trigger"]
    AFTER_THINKING: ClassVar["Trigger"]
    THINKING_ONLY: ClassVar["Trigger"]

    def wire(self) -> "TriggerWire":
        """The trigger as drowse-core's control tuple ``(prompt, generated,
        thinking, response, first_n, after_n, gate)``.

        A window count past ``u32`` saturates (no generation reaches it).
        """
        def count(n: int | None) -> int | None:
            return None if n is None else max(0, min(int(n), _U32_MAX))

        gate = self.gate
        return (
            bool(self.prompt), bool(self.generated), bool(self.thinking),
            bool(self.response), count(self.first_n), count(self.after_n),
            None if gate is None else (gate.probe, gate.op, float(gate.threshold)),
        )

    @classmethod
    def from_wire(cls, wire: "TriggerWire") -> "Trigger":
        """The trigger a control tuple describes (a preset when it is one)."""
        preset = _PRESETS.get(wire)
        if preset is not None:
            return preset
        prompt, generated, thinking, response, first_n, after_n, gate = wire
        return cls(
            prompt=prompt, generated=generated, thinking=thinking, response=response,
            first_n=first_n, after_n=after_n,
            gate=None if gate is None else ProbeGate(
                probe=gate[0], op=cast(Any, gate[1]), threshold=float(gate[2]),
            ),
        )

    def fires(
        self,
        *,
        prefill: bool = False,
        thinking: bool = False,
        gen_step: int = 0,
        scores: "Mapping[str, float] | None" = None,
    ) -> bool:
        """Whether this trigger fires at one position.

        At a prompt position (``prefill``) it fires iff it steers the prompt
        and carries no gate (there is no score yet).  At generated position
        ``gen_step`` it needs ``generated``, then the phase (``thinking`` or
        ``response``), then the ``first_n`` / ``after_n`` window on
        ``gen_step``, then the gate against ``scores`` (a missing score
        shuts it).  The prompt's last position is both prompt position and
        generated position 0, where a gate has no score yet;
        ``Program.frame`` combines the two for the forward that ends the
        prompt.  drowse-core's ``Control::fires``.
        """
        return _core.trigger_fires(
            self.wire(), prefill, thinking, int(gen_step),
            dict(scores) if scores else None,
        )

    @classmethod
    def first(cls, n: int) -> "Trigger":
        """Apply only to the first ``n`` generated tokens (the prompt's
        positions off but its last, which produces the first)."""
        return cls(prompt=False, first_n=n)

    @classmethod
    def after(cls, n: int) -> "Trigger":
        """Apply only after the first ``n`` generated tokens (the prompt
        off)."""
        return cls(prompt=False, after_n=n)

    @classmethod
    def when(
        cls, probe: str, op: ProbeGateOp, threshold: float,
    ) -> "Trigger":
        """Probe-gated trigger: fire only on decode steps where the named
        probe's last reading satisfies ``score <op> threshold``.

        The constructed trigger has ``prompt=False`` (probe scores
        aren't available during prefill), ``thinking=True`` and
        ``response=True`` so the gate can fire across the whole
        generation window.  Compose with explicit field overrides to
        narrow further, e.g. ``replace(Trigger.when("angry.calm", ">",
        0.4), thinking=False)`` to fire only on response tokens.
        """
        return cls(
            prompt=False,
            gate=ProbeGate(probe=probe, op=op, threshold=float(threshold)),
        )


# Preset constants. Assigned after the class so they themselves are
# Trigger instances — users pass them directly: ``Trigger.AFTER_THINKING``.
#
# ``BOTH`` is the default (steer every prompt + response + thinking token).
# A program whose writes are all ``BOTH`` has one control and skips the
# per-forward evaluation, so default generations pay nothing for triggers.
Trigger.BOTH = Trigger()
Trigger.GENERATED_ONLY = Trigger(prompt=False)
Trigger.PROMPT_ONLY = Trigger(generated=False)
Trigger.AFTER_THINKING = Trigger(prompt=False, thinking=False)
Trigger.THINKING_ONLY = Trigger(prompt=False, response=False)


_PRESETS: dict["TriggerWire", Trigger] = {
    t.wire(): t
    for t in (
        Trigger.BOTH, Trigger.GENERATED_ONLY, Trigger.PROMPT_ONLY,
        Trigger.AFTER_THINKING, Trigger.THINKING_ONLY,
    )
}


# Re-exported to keep internal imports tidy.
__all__ = ["ProbeGate", "ProbeGateOp", "Trigger", "TriggerWire"]
