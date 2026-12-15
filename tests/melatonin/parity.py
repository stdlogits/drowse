"""Run one steering expression on both executors and line the runs up.

The torch side is drowse itself: a CPU fp32 session generating greedily
under ``session.steering(expr)``. Hooks record, per forward, the token ids
the model was fed, every layer's ``resid_post`` (the next layer's input, so
the steering hooks have run), the last-position logits, and the frame and
gate scores the steering manager evaluated.

The melatonin side replays the same forwards (the same ids, prefill then one
token per step) through :class:`~drowse.generation.melatonin.MelatoninSteering`
on the program the torch scope composed, reading every layer's
``resid_post`` back, then generates freely with on-device greedy sampling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from drowse.generation.melatonin import MelatoninSteering, unit_gates
from drowse.generation.sampling import SamplingConfig

PROMPT = "Hello there, how are you doing today?"


def fit_geometry(session: Any) -> None:
    """Fit the qwen3 session's geometry: ``local/mood`` (a two-node PCA
    axis, attached as a probe for geometry gates) and ``local/temp`` (an
    authored three-node open curve, a curved ``%`` term)."""
    from drowse.base.paths import manifold_dir
    from drowse.store.manifold_authoring import (
        create_discover_manifold_folder,
        create_manifold_folder,
    )
    from tests.support.sessions import baseline_corpus

    if not manifold_dir("local", "mood").exists():
        create_discover_manifold_folder(
            "local", "mood", "test axis", fit_mode="pca",
            node_corpora={
                "calm": baseline_corpus("I feel calm and settled today."),
                "angry": baseline_corpus("I am furious about all of this!"),
            },
            hyperparams={"max_dim": 1},
        )
    if not manifold_dir("local", "temp").exists():
        domain = {"type": "box", "axes": [
            {"name": "t", "periodic": False, "period": 1.0, "lo": 0.0, "hi": 2.0},
        ]}
        nodes = [
            {"label": label, "coords": [float(i)], "statements": baseline_corpus(text)}
            for i, (label, text) in enumerate([
                ("cold", "It is freezing outside."),
                ("mild", "The weather is mild."),
                ("hot", "It is scorching hot outside."),
            ])
        ]
        create_manifold_folder("local", "temp", "", domain, nodes)
    session.fit(manifold_dir("local", "mood"))
    session.fit(manifold_dir("local", "temp"))
    session.add_probe("local/mood")


@dataclass
class TorchRun:
    program: Any
    ids: list[list[int]] = field(default_factory=list)
    resid: list[dict[int, np.ndarray]] = field(default_factory=list)
    logits: list[np.ndarray] = field(default_factory=list)
    frames: list[list[bool]] = field(default_factory=list)
    scores: list[dict[str, float] | None] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)
    unit_gates: dict[str, Any] = field(default_factory=dict)
    probes: dict[str, Any] = field(default_factory=dict)


def run_torch(session: Any, expr: str, *, max_tokens: int = 32, prompt: str = PROMPT) -> TorchRun:
    """Greedy generation under ``expr`` on the torch executor, recorded."""
    from drowse.model.arch import get_layers
    from drowse.model.readout import get_final_norm

    model = session.model
    layers = get_layers(model)
    n_layers = len(layers)
    manager = session._steering
    with session.steering(expr):
        run = TorchRun(program=manager.plan.program)
        current: dict[int, np.ndarray] = {}

        def layer_input(index: int) -> Any:
            def hook(_mod: Any, args: Any, kwargs: Any) -> None:
                h = args[0] if args else kwargs["hidden_states"]
                current[index - 1] = h[0].detach().double().numpy().copy()
            return hook

        def top_pre(_mod: Any, args: Any, kwargs: Any) -> None:
            ids = kwargs.get("input_ids", args[0] if args else None)
            run.ids.append([int(t) for t in ids[0].tolist()])

        def top_post(_mod: Any, _args: Any, _kwargs: Any, out: Any) -> None:
            run.logits.append(out.logits[0, -1].detach().double().numpy().copy())
            run.resid.append(dict(current))

        def final_norm(_mod: Any, args: Any) -> None:
            current[n_layers - 1] = args[0][0].detach().double().numpy().copy()

        handles = [
            layers[i].register_forward_pre_hook(layer_input(i), with_kwargs=True)
            for i in range(1, n_layers)
        ]
        handles.append(get_final_norm(model).register_forward_pre_hook(final_norm))
        handles.append(model.register_forward_pre_hook(top_pre, with_kwargs=True))
        handles.append(model.register_forward_hook(top_post, with_kwargs=True))
        begin = manager.begin_forward

        def recording_begin(**kwargs: Any) -> None:
            begin(**kwargs)
            scores = kwargs.get("scores")
            run.scores.append(None if scores is None else dict(scores))
            run.frames.append(list(manager.frame))

        manager.begin_forward = recording_begin
        try:
            result = session.generate(
                prompt, raw=True, stateless=True,
                sampling=SamplingConfig(temperature=0, max_tokens=max_tokens),
            )
        finally:
            del manager.begin_forward
            for handle in handles:
                handle.remove()
        run.tokens = [int(t) for t in result.first.tokens]
        run.unit_gates = unit_gates(session, run.program)
        run.probes = {name: p.core for name, p in session.monitor.attached_probes().items()}
    return run


@dataclass
class MelatoninRun:
    resid: list[dict[int, np.ndarray]]
    logits: list[np.ndarray]
    argmax: list[int]
    frames: list[list[bool]]
    scores: list[dict[str, float] | None]
    generated: list[int]
    steering: MelatoninSteering


def run_melatonin(
    model: Any, torch_run: TorchRun, *, pre_write_reads: tuple[str, ...] = (),
) -> MelatoninRun:
    """Replay ``torch_run``'s forwards on melatonin, then generate freely.

    Every layer's ``resid_post`` is read back after the writes;
    ``pre_write_reads`` adds sites read before them (tagged ``pre:<site>``)."""
    n_layers = int(model.info["num_layers"])
    sites = tuple(f"blocks.{layer}.resid_post" for layer in range(n_layers))
    steering = MelatoninSteering(
        model, torch_run.program, unit_gates=torch_run.unit_gates,
        probes=torch_run.probes, extra_reads=sites, pre_write_reads=pre_write_reads,
    )
    resid, logits, argmax = [], [], []
    for step, ids in enumerate(torch_run.ids):
        out = steering.forward(ids, prefill=step == 0, gen_step=step)
        resid.append({
            layer: np.asarray(out.reads[site], dtype=np.float64)[0]
            for layer, site in enumerate(sites)
        })
        row = np.asarray(out.logits, dtype=np.float64)[0, -1]
        logits.append(row)
        argmax.append(int(row.argmax()))
    records = list(steering.records)
    generated = steering.generate(torch_run.ids[0], len(torch_run.tokens))
    return MelatoninRun(
        resid=resid, logits=logits, argmax=argmax,
        frames=[r.frame for r in records], scores=[r.scores for r in records],
        generated=generated, steering=steering,
    )


def rel(a: np.ndarray, b: np.ndarray) -> float:
    """``max |a − b| / max |b|``."""
    return float(np.abs(a - b).max() / max(float(np.abs(b).max()), 1e-12))


@dataclass
class Parity:
    """The worst disagreements of one run pair."""

    resid: float
    logits: float
    tokens_match: bool
    generated_match: bool
    frames_match: bool
    score_err: float
    n_forwards: int

    def summary(self) -> str:
        return (
            f"resid {self.resid:.1e} logits {self.logits:.1e} tokens "
            f"{'=' if self.tokens_match else '≠'} generated "
            f"{'=' if self.generated_match else '≠'} frames "
            f"{'=' if self.frames_match else '≠'} scores {self.score_err:.1e} "
            f"({self.n_forwards} forwards)"
        )


def compare(t: TorchRun, m: MelatoninRun) -> Parity:
    resid = max(
        rel(m.resid[step][layer], t.resid[step][layer])
        for step in range(len(t.ids)) for layer in t.resid[step]
    )
    logits = max(rel(m.logits[s], t.logits[s]) for s in range(len(t.ids)))
    score_err = 0.0
    for ts, ms in zip(t.scores, m.scores):
        for key, value in (ms or {}).items():
            score_err = max(score_err, abs(value - (ts or {})[key]) / max(1.0, abs((ts or {})[key])))
    return Parity(
        resid=resid, logits=logits,
        tokens_match=m.argmax == t.tokens, generated_match=m.generated == t.tokens,
        frames_match=m.frames == t.frames, score_err=score_err, n_forwards=len(t.ids),
    )


def unsteered_logits(model: Any, ids: list[int]) -> np.ndarray:
    """melatonin's last-position logits with no program."""
    out = model.forward([ids])
    return np.asarray(out.logits, dtype=np.float64)[0, -1]


__all__ = [
    "PROMPT", "MelatoninRun", "Parity", "TorchRun", "compare", "fit_geometry", "rel",
    "run_melatonin", "run_torch", "unsteered_logits",
]
