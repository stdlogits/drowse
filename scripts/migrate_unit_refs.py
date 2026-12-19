#!/usr/bin/env python
"""Rewrite drowse 6.0–6.2 unit references into the current form.

drowse names a unit as neuron-lens.com addresses it, ``L<layer>/<id>``: an
MLP neuron ``L8/mlp344``, an OV neuron ``L3/ov165``, a QK neuron
``L7/qk440``, a head ``L20/Q17`` (an attention layer's Q head) or ``L21/V19``
(a Gated DeltaNet's V head), an expert ``L24/MLP17``.  drowse 6.0–6.2 wrote
them ``neuron/L8n344``, ``attn/L3a165``, ``query/L7q440``, ``head/L20h17``
and ``expert/L24e17``, and no longer reads that form.  This rewrites it in
saved recipes, loom trees, conversation snapshots and scripts, in place:
every qualified reference, and every bare one (``L8n344``) too.

An old head reference doesn't say which kind of layer it sits on, so a head
becomes a Q head unless ``--model`` names the model, whose Gated DeltaNet
layers' heads become V heads (the model is built on the meta device: config
only, no weights).  drowse refuses a Q head on a DeltaNet layer and names the
V head to write, so a head rewritten without ``--model`` fails loudly, never
silently.  Run with ``--dry-run`` first; a file without old references is
left untouched.

    python scripts/migrate_unit_refs.py [--model ID] [--dry-run] PATH...

A directory is walked for ``.json``, ``.jsonl``, ``.yaml``, ``.yml``,
``.txt``, ``.md`` and ``.py`` files.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from pathlib import Path
import re
import sys

#: An old kind's namespace and letter, and its current token.
_TOKENS = {"neuron": "mlp", "attn": "ov", "query": "qk", "head": "Q", "expert": "MLP"}
_LETTERS = {"n": "neuron", "a": "attn", "q": "query", "h": "head", "e": "expert"}
_QUALIFIED = re.compile(
    r"\b(neuron|attn|query|head|expert)/[Ll](\d+)([nNaAqQhHeE])(\d+)\b"
)
_BARE = re.compile(r"(?<![\w/])L(\d+)([nhaqe])(\d+)\b")
_SUFFIXES = {".json", ".jsonl", ".yaml", ".yml", ".txt", ".md", ".py"}


def _new(kind: str, layer: str, index: str, deltanet: Callable[[int], bool]) -> str:
    token = _TOKENS[kind]
    if kind == "head" and deltanet(int(layer)):
        token = "V"
    return f"L{int(layer)}/{token}{int(index)}"


def rewrite(text: str, deltanet: Callable[[int], bool] = lambda _: False) -> tuple[str, int]:
    """``text`` with every old unit reference in the current form, and how
    many it rewrote.  A qualified reference whose letter isn't its
    namespace's is left alone: drowse never wrote one."""
    count = 0

    def qualified(m: re.Match[str]) -> str:
        nonlocal count
        kind, layer, letter, index = m.groups()
        if _LETTERS[letter.lower()] != kind:
            return m.group(0)
        count += 1
        return _new(kind, layer, index, deltanet)

    def bare(m: re.Match[str]) -> str:
        nonlocal count
        layer, letter, index = m.groups()
        count += 1
        return _new(_LETTERS[letter], layer, index, deltanet)

    text = _QUALIFIED.sub(qualified, text)
    return _BARE.sub(bare, text), count


def deltanet_layers(model_id: str) -> frozenset[int]:
    """The Gated DeltaNet layers of ``model_id``: its decoder layers built on
    the meta device, a layer whose mixer is ``linear_attn`` (the anatomy's
    rule) a DeltaNet."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    from drowse.model.arch import get_layers

    config = AutoConfig.from_pretrained(model_id)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    return frozenset(
        index for index, block in enumerate(get_layers(model)) if hasattr(block, "linear_attn")
    )


def _files(paths: Iterable[Path]) -> Iterable[Path]:
    for path in paths:
        if path.is_dir():
            yield from sorted(
                p for p in path.rglob("*") if p.is_file() and p.suffix in _SUFFIXES
            )
        else:
            yield path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--model", help="the model whose Gated DeltaNet layers' heads are V heads")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    layers = deltanet_layers(args.model) if args.model else frozenset()
    total = 0
    for path in _files(args.paths):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            print(f"skip {path}: {exc}", file=sys.stderr)
            continue
        new, count = rewrite(text, layers.__contains__)
        if not count:
            continue
        total += count
        print(f"{'would rewrite' if args.dry_run else 'rewrote'} {count} in {path}")
        if not args.dry_run:
            staging = path.with_name(f".{path.name}.unit-refs")
            staging.write_text(new, encoding="utf-8")
            staging.replace(path)
    print(f"{total} reference(s){' to rewrite' if args.dry_run else ' rewritten'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
