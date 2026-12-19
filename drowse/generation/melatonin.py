"""A drowse-core steering program run on melatonin: the reference host loop.

drowse.ai steers in the browser on melatonin (WebGPU); this module is the
same loop over melatonin-py, the reference its TypeScript port follows and
what ``tests/melatonin/`` checks against drowse's torch executor.

The program is emitted once as melatonin hook-program wire v1
(``Program.to_melatonin_wire``) and prepared once.  Each forward then:

1. evaluates the program's controls (``Program.frame``) from the prefill
   flag, the thinking phase, the decode step, the last forward's gate
   scores and the forward's row count.  The one prefill carries the whole
   prompt, so it ends it: its last row samples generated token 0, and a
   generated-scope control fires there alone;
2. turns the frame into melatonin's per-action active mask
   (``MelatoninWire.mask``: a control firing on the last row alone runs its
   writes' last-row forms) and sets it on the prepared program;
3. runs the forward (``Model.forward_prepared``, or ``Model.sample_next``
   to sample on the device);
4. reads the program's readbacks into gate scores for the *next* forward
   (unit taps through drowse-core's :data:`UnitGate`, geometry probes
   through its host read).

No gate fires in the prefill (it has no last forward), and a decode step's
gates see the previous forward's last row: the one-forward lag the torch
loop has.  :meth:`MelatoninSteering.reset` starts a generation: it clears
the session (its KV cache; melatonin zeroes the state slots the wire
declares, the curved feet, in place) and forgets the scores.

melatonin-py is optional: it is imported when a :class:`MelatoninSteering`
is built, and a missing install raises
:class:`~drowse.errors.MelatoninImportError`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from drowse import _core
from drowse.errors import MelatoninImportError

if TYPE_CHECKING:
    from drowse.session.session import DrowseSession

#: How a unit tap's last-row readback becomes its gate value, as
#: :class:`~drowse.units.capture.UnitTap` reads it: drowse-core's
#: ``reads::unit_gate``, which the browser's host loop scores through too.
#: ``UnitGate(kind, scale, gram=None, norm=None)``: a neuron's or an
#: OV neuron's activation over its pole's scale (``scale`` is
#: ``(plus, minus)``), an expert's output norm over its scale, a head's write
#: norm ``sqrt(zᵀGz)`` (``gram`` is ``G``; behind a normed mixer output also
#: over ``sqrt(‖o‖²/dim + eps)``, ``norm`` being ``(dim, eps)``) over its
#: scale; ``.value(act, proj=None)`` reads one readback.
UnitGate = _core.UnitGate

def require_melatonin() -> Any:
    """The ``melatonin`` package, or :class:`MelatoninImportError`."""
    try:
        import melatonin  # type: ignore[import-not-found]
    except ImportError as exc:
        raise MelatoninImportError(
            "running a steering program on melatonin needs melatonin-py "
            "(the `melatonin` package with its `melatonin_native` extension; "
            "build it from the melatonin repository's python/ directory)"
        ) from exc
    return melatonin


def unit_gates(session: "DrowseSession", program: _core.Program) -> dict[str, _core.UnitGate]:
    """The :class:`UnitGate` of every unit probe ``program`` reads, from a
    drowse session's units runtime (its neutral unit statistics, reading
    scales and layer anatomy): the torch side's numbers, for a host loop
    that runs the same model on melatonin."""
    import torch

    from drowse.model.anatomy import proj_out
    from drowse.model.units import head_write_matrix
    from drowse.naming import HeadRef, QkNeuronRef, is_unit_namespace, parse_unit_ref
    from drowse.units.instrument import UnitsInstrument

    runtime = session.units.runtime
    stats = runtime.stats()
    scales = runtime.scales(stats=stats)
    out: dict[str, _core.UnitGate] = {}
    for probe, _channels in program.reads():
        namespace, _, _ = probe.partition("/")
        if not is_unit_namespace(namespace):
            continue
        ref = parse_unit_ref(probe)
        if isinstance(ref, QkNeuronRef):
            continue
        ref = runtime.check(ref)
        scale = UnitsInstrument._scale(scales, ref).float().reshape(-1)
        values = tuple(float(v) for v in scale.tolist())
        if not isinstance(ref, HeadRef):
            out[probe] = UnitGate(ref.kind, values)
            continue
        site = runtime.site(ref, stats=stats)
        lay = site.anatomy
        assert lay is not None
        with torch.no_grad():
            m = head_write_matrix(lay, ref.index).double().cpu()
            gram = (m.T @ m).numpy()
        norm = lay.mixer_out_norm
        out[probe] = UnitGate(
            "head", values, gram=gram,
            norm=None if norm is None else (
                float(proj_out(lay.mixer.out)), float(norm.eps),
            ),
        )
    return out


def layer_sites(model: Any) -> list[tuple[int, bool, bool]]:
    """``(head_dim, attn_proj, mlp_proj)`` per layer of a melatonin model,
    from its ``sites()``: what ``Program.to_melatonin_wire`` needs."""
    n_layers = int(model.info["num_layers"])
    head_dim = [0] * n_layers
    names = set()
    for site in model.sites():
        names.add(site["name"])
        layer = site["layer"]
        if layer is not None and site["name"] == f"blocks.{layer}.attn.z":
            head_dim[layer] = int(site["unit_width"] or 0)
    return [
        (
            head_dim[layer],
            f"blocks.{layer}.attn.proj" in names,
            f"blocks.{layer}.mlp.proj" in names,
        )
        for layer in range(n_layers)
    ]


@dataclass
class ForwardRecord:
    """What one forward ran under: its frame and the scores it read."""

    prefill: bool
    gen_step: int
    #: ``Program.frame``'s fire codes (0 off, 1 every row, 2 the last row).
    frame: list[int]
    scores: dict[str, float] | None
    mask: list[bool] = field(repr=False)


class MelatoninSteering:
    """One steering program prepared on one melatonin model, with the
    session it runs in.

    ``probes`` binds each geometry probe the program's gates read (by
    attached name) to its drowse-core :class:`~drowse._core.GeometryProbe`,
    read on the host from the residual rows melatonin reads back;
    ``unit_gates`` gives each unit probe's reading (:func:`unit_gates`
    builds them from a drowse session).  A gate on a probe neither covers
    stays shut, as a gate naming no attached probe does in drowse.
    ``extra_reads`` names sites to read back at every position of every
    forward, under their own names as tags (a display or a parity check),
    after the program's writes there; ``pre_write_reads`` names sites to read
    before any write on them (melatonin's ``before_writes``), tagged
    ``pre:<site>``: a write's input, such as the residual a curved write
    sees.  Both are appended after the program's actions, so its action ids
    and active mask are unchanged.
    """

    def __init__(
        self,
        model: Any,
        program: "_core.Program",
        *,
        unit_gates: Mapping[str, _core.UnitGate] | None = None,
        probes: "Mapping[str, _core.GeometryProbe] | None" = None,
        extra_reads: Sequence[str] = (),
        pre_write_reads: Sequence[str] = (),
        max_seq: int = 4096,
    ) -> None:
        require_melatonin()
        self.model = model
        self.program = program
        self.unit_gates = dict(unit_gates or {})
        self.probes = dict(probes or {})
        down: dict[int, dict[int, np.ndarray]] = {}
        for layer, neurons in program.melatonin_down_needed().items():
            rows = np.asarray(model.neuron_weights(layer, list(neurons))["down"], dtype=np.float32)
            down[layer] = {n: rows[i] for i, n in enumerate(neurons)}
        #: The emitted wire (its JSON, buffers, controls and read tags).
        self.wire = program.to_melatonin_wire(
            int(model.info["hidden_size"]),
            layer_sites(model),
            {name: probe.layers for name, probe in self.probes.items()},
            down,
        )
        wire_json = self.wire.json
        appended = [
            {"op": "read", "site": site, "tag": site, "positions": {"kind": "all"}}
            for site in extra_reads
        ] + [
            {"op": "read", "site": site, "tag": f"pre:{site}", "positions": {"kind": "all"},
             "before_writes": True}
            for site in pre_write_reads
        ]
        if appended:
            import json

            body = json.loads(wire_json)
            body["actions"].extend(appended)
            wire_json = json.dumps(body)
        self._extra = [True] * len(appended)
        self.prepared = model.prepare_hooks_from_wire(wire_json, self.wire.buffers)
        self._reads = self.wire.reads()
        self._probe_names = [probe for probe, _ in program.reads()]
        self._sources = program.gate_sources()
        self.session = model.new_session(max_seq)
        self.scores: dict[str, float] | None = None
        #: One record per forward since the last :meth:`reset`.
        self.records: list[ForwardRecord] = []
        self.reset()

    def reset(self) -> None:
        """Start a generation: an empty session, zeroed state, no scores.

        The wire declares its state slots (``state_slots``), so melatonin
        allocates them zeroed and ``Session.reset`` zeroes them in place."""
        self.session.reset()
        self.scores = None
        self.records = []

    def _begin(self, prefill: bool, thinking: bool, gen_step: int, rows: int) -> None:
        frame = self.program.frame(
            prefill=prefill, thinking=thinking, gen_step=gen_step, scores=self.scores,
            ends_prompt=prefill, rows=rows,
        )
        mask = self.wire.mask(frame) + self._extra
        self.prepared.set_active(mask)
        self.records.append(ForwardRecord(
            prefill=prefill, gen_step=gen_step, frame=frame,
            scores=None if self.scores is None else dict(self.scores), mask=mask,
        ))

    def forward(
        self, ids: Sequence[int], *, prefill: bool, gen_step: int, thinking: bool = False,
        return_logits: bool = True,
    ) -> Any:
        """One steered forward of the new tokens ``ids`` (with ``prefill``,
        the whole prompt); returns melatonin's ``ForwardOutput`` (logits
        ``[1, T, V]``, readbacks by tag) and scores the gates for the next
        forward."""
        self._begin(prefill, thinking, gen_step, len(ids))
        out, _uploads = self.model.forward_prepared(
            [list(ids)], prepared=self.prepared, session=self.session,
            return_logits=return_logits,
        )
        self.scores = self.score(out.reads)
        return out

    def score(self, reads: Mapping[str, np.ndarray]) -> dict[str, float]:
        """Each gate key's value from one forward's readbacks (a key whose
        probe is unbound, or whose reading lacks it, is absent)."""
        out: dict[str, float] = {}
        unit_values: dict[int, float] = {}
        for key, index, _channel in self._sources:
            read = self._reads[index]
            probe = self._probe_names[index]
            if read["kind"] == "unit":
                gate = self.unit_gates.get(probe)
                if gate is None:
                    continue
                if index not in unit_values:
                    proj = read["proj_tag"]
                    unit_values[index] = gate.value(
                        reads[read["tag"]], None if proj is None else reads[proj],
                    )
                out[key] = unit_values[index]
            elif read["kind"] == "residual":
                hidden = {
                    layer: np.asarray(reads[tag], dtype=np.float32).reshape(-1)
                    for layer, tag in read["layers"]
                }
                value = self.probes[probe].gate_value(hidden, key)
                if value is not None:
                    out[key] = float(value)
        return out

    def generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        top_k: int = 64,
        top_p: float = 1.0,
        seed: int = 0,
        stop_ids: Sequence[int] = (),
        thinking: Callable[[list[int]], bool] | None = None,
    ) -> list[int]:
        """Generate up to ``max_new_tokens`` tokens after ``prompt_ids``,
        sampling on the device (``temperature <= 0`` is greedy).

        ``thinking`` says, from the tokens generated so far, whether the next
        forward is in the thinking phase (default: never; drowse's decode
        loop runs a think-state machine over the family's think tokens).
        Stops after a token in ``stop_ids``."""
        self.reset()
        generated: list[int] = []
        pending = list(prompt_ids)
        for step in range(max_new_tokens):
            self._begin(
                prefill=step == 0,
                thinking=thinking(generated) if thinking is not None else False,
                gen_step=step,
                rows=len(pending),
            )
            sample = self.model.sample_next(
                [pending], session=self.session, hooks=self.prepared,
                temperature=temperature, top_k=top_k, top_p=top_p, seed=seed + step,
                return_top_k=0,
            )
            self.scores = self.score(sample["reads"])
            token = int(sample["token_id"])
            generated.append(token)
            if token in stop_ids:
                break
            pending = [token]
        return generated


__all__ = [
    "ForwardRecord",
    "MelatoninSteering",
    "UnitGate",
    "layer_sites",
    "require_melatonin",
    "unit_gates",
]
