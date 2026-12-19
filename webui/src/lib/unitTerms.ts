// A unit's terms in the recipe: an MLP neuron or an OV neuron pushed along its write (either
// pole), or any unit but a QK neuron mean-ablated. Import-free, so the snapshot validator (lib/conversationSnapshot.ts, which loads
// outside the Svelte build too) shares the one rule with WebMCP, the rack's mutators
// (stores/steering.svelte.ts: setUnitTerm, patchSteerEntry) and the term editor. The term's text is
// lib/expression.ts::formatUnitTerm's, like every other term's.

export type UnitTerm = "plus" | "minus" | "silence";

/** The unit kinds. A unit's name is its neuron-lens.com address (``L31/mlp4410``): units in lower
 *  case, ``mlp``, ``ov`` and ``qk`` neurons; blocks in capitals, named by the weights they own, a
 *  head ``Q`` (an attention layer's) or ``V`` (a Gated DeltaNet layer's) and an expert ``MLP``. */
export type UnitKind = "mlp" | "head" | "ov" | "qk" | "expert";
export const UNIT_KINDS: readonly UnitKind[] = ["mlp", "head", "ov", "qk", "expert"];

/** Each name token's kind; the case is exact (``mlp`` a neuron, ``MLP`` an expert). */
export const UNIT_TOKENS: Readonly<Record<string, UnitKind>> = { mlp: "mlp", ov: "ov", qk: "qk", Q: "head", V: "head", MLP: "expert" };

/** What a kind is, in a view's words. */
export const UNIT_NOUNS: Record<UnitKind, string> = {
  mlp: "MLP neuron",
  head: "attention head",
  ov: "OV neuron",
  qk: "QK neuron",
  expert: "expert",
};

/** The kinds with two poles (a signed activation): an MLP, OV or QK neuron. */
export function isPoled(kind: UnitKind): boolean {
  return kind === "mlp" || kind === "ov" || kind === "qk";
}

/** The kinds with one write direction to push along: an MLP neuron and an OV neuron. */
export function canPush(kind: UnitKind): boolean {
  return kind === "mlp" || kind === "ov";
}

/** The kinds the engine taps (probes, gates, ablation): all but a QK neuron, whose activation
 *  lives inside its DeltaNet's recurrence. */
export function isTapped(kind: UnitKind): boolean {
  return kind !== "qk";
}

const REF = /^L(?:0|[1-9]\d*)\/(mlp|ov|qk|Q|V|MLP)(?:0|[1-9]\d*)$/u;

/** A canonical name's kind (``L3/ov165`` → ``ov``), or null when it names no unit. */
export function unitKindOf(name: string): UnitKind | null {
  const m = REF.exec(name);
  return m ? UNIT_TOKENS[m[1]] : null;
}

/** The default push strength. A neuron pushes at its one layer, where a lens atom or a concept
 *  pushes at each of its layers with the same per-layer budget (the composer's mean-1 shares), so a
 *  neuron needs a larger α to show. On SmolLM2-360M (temperature 0) a top writer's word first
 *  appears near 3 from layers 26–27, while the last layer's writers already loop by 2 and early
 *  layers' only shift the theme even at 8. */
export const UNIT_PUSH_ALPHA = 3;

/** The push dial's reach either way. */
export const UNIT_PUSH_MAX = 8;

/** An ablation's strength: exact mean-ablation, the unit held at its neutral mean. */
export const UNIT_ABLATE_ALPHA = 1;

/** What is wrong with a unit term (a rack row keyed by its reference), or null. A neuron or an
 *  OV neuron is pushed (signed α, the − pole's below zero) or ablated; a head or an expert is
 *  only ablated; a QK neuron is read, not steered. An ablation blends the
 *  unit toward its neutral mean (``x ← (1 − α)·x + α·mean``), so a negative α would amplify the
 *  unit's deviation from it instead: the snapshot validator and WebMCP refuse one. */
export function unitTermProblem(name: string, entry: { ablate: unknown; alpha: unknown }): string | null {
  if (typeof entry.alpha !== "number" || !Number.isFinite(entry.alpha)) return `${name} needs a finite alpha`;
  if (typeof entry.ablate !== "boolean") return `${name} needs ablate true or false`;
  const kind = unitKindOf(name);
  if (kind === null) return `${name} names no unit`;
  if (!isTapped(kind)) return `${name}: a QK neuron's activation lives inside its DeltaNet's recurrence, so it is read, not steered`;
  if (!canPush(kind) && !entry.ablate) return `${name}: ${kind === "head" ? "a head" : "an expert"} has no push, only ablation`;
  if (entry.ablate && entry.alpha < 0) return `${name}: an ablation's alpha must not be negative (1 holds the unit at its neutral mean)`;
  return null;
}
