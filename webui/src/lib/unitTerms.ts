// A unit's terms in the recipe: a neuron or an attention neuron pushed along its write (either
// pole), or any unit but a query neuron mean-ablated. Import-free, so the snapshot validator (lib/conversationSnapshot.ts, which loads
// outside the Svelte build too) shares the one rule with WebMCP, the rack's mutators
// (stores/steering.svelte.ts: setUnitTerm, patchSteerEntry) and the term editor. The term's text is
// lib/expression.ts::formatUnitTerm's, like every other term's.

export type UnitTerm = "plus" | "minus" | "silence";

/** The unit kinds, each with its letter in a reference (neuron-lens.com's: ``neuron/L31n4410``,
 *  ``head/L28h12``, ``attn/L3a165``, ``query/L7q440``, ``expert/L5e12``). */
export const UNIT_LETTERS = { neuron: "n", head: "h", attn: "a", query: "q", expert: "e" } as const;
export type UnitKind = keyof typeof UNIT_LETTERS;
export const UNIT_KINDS = Object.keys(UNIT_LETTERS) as UnitKind[];

/** What a kind is, in a view's words. */
export const UNIT_NOUNS: Record<UnitKind, string> = {
  neuron: "MLP neuron",
  head: "attention head",
  attn: "attention neuron",
  query: "query neuron",
  expert: "expert",
};

/** The kinds with two poles (a signed activation): a neuron, an attention neuron, a query neuron. */
export function isPoled(kind: UnitKind): boolean {
  return kind === "neuron" || kind === "attn" || kind === "query";
}

/** The kinds with one write direction to push along: a neuron and an attention neuron. */
export function canPush(kind: UnitKind): boolean {
  return kind === "neuron" || kind === "attn";
}

/** The kinds the engine taps (probes, gates, ablation): all but a query neuron, whose activation
 *  lives inside its DeltaNet's recurrence. */
export function isTapped(kind: UnitKind): boolean {
  return kind !== "query";
}

const REF = /^(neuron|head|attn|query|expert)\/L(?:0|[1-9]\d*)([nhaqe])(?:0|[1-9]\d*)$/u;

/** A canonical reference's kind (``attn/L3a165`` → ``attn``), or null when it names no unit. */
export function unitKindOf(name: string): UnitKind | null {
  const m = REF.exec(name);
  if (!m) return null;
  const kind = m[1] as UnitKind;
  return UNIT_LETTERS[kind] === m[2] ? kind : null;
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
 *  attention neuron is pushed (signed α, the − pole's below zero) or ablated; a head or an expert is
 *  only ablated; a query neuron is read, not steered. An ablation blends the
 *  unit toward its neutral mean (``x ← (1 − α)·x + α·mean``), so a negative α would amplify the
 *  unit's deviation from it instead: the snapshot validator and WebMCP refuse one. */
export function unitTermProblem(name: string, entry: { ablate: unknown; alpha: unknown }): string | null {
  if (typeof entry.alpha !== "number" || !Number.isFinite(entry.alpha)) return `${name} needs a finite alpha`;
  if (typeof entry.ablate !== "boolean") return `${name} needs ablate true or false`;
  const kind = unitKindOf(name);
  if (kind === null) return `${name} names no unit`;
  if (!isTapped(kind)) return `${name}: a query neuron's activation lives inside its DeltaNet's recurrence, so it is read, not steered`;
  if (!canPush(kind) && !entry.ablate) return `${name}: ${kind === "head" ? "a head" : "an expert"} has no push, only ablation`;
  if (entry.ablate && entry.alpha < 0) return `${name}: an ablation's alpha must not be negative (1 holds the unit at its neutral mean)`;
  return null;
}
