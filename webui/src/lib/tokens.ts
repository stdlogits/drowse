// Per-token highlighting: the pure ramp math.
//
// Saturation knob, score lookup, and score → CSS colour mapping for
// per-token probe highlighting.  Deliberately store-free — ``lib/highlight``
// is the thin layer that reads ``highlightState`` and drives these, and it
// is what the rendering surfaces call.
//
// The two-stripe variant renders two probes simultaneously by splitting each
// token's background vertically.

/** Saturation cutoff — score / HIGHLIGHT_SAT clamps to [-1, 1] before
 * mapping to RGB. */
export const HIGHLIGHT_SAT = 0.5;

/** Sentinel ``highlightState.target`` value that selects the inline
 *  surprise mode (logit-pass).  Picked to be unmistakably distinct from
 *  any real probe name (probes are slugged ``[a-z0-9._-]``); ``__``-bracketed
 *  reserves the namespace without colliding. */
export const SURPRISE_TARGET = "__surprise__";
export const PROBABILITY_TARGET = "__probability__";
export const ENTROPY_TARGET = "__entropy__";

/** Split a highlight target into its base probe name and coordinate axis.
 *  ``"personas[3]"`` → ``{base: "personas", axis: 3}``; a bare name → axis 0.
 *  Mirrors the ``<probe>[<i>]`` gate-channel grammar ``Monitor.flat_scalars``
 *  emits, so a per-axis highlight target lines up with the steering gate that
 *  reads the same coordinate. */
export function parseProbeTarget(target: string): { base: string; axis: number } {
  const m = /^(.+)\[(\d+)\]$/.exec(target);
  if (m) return { base: m[1], axis: Number(m[2]) };
  return { base: target, axis: 0 };
}

/** Look up a token's score for a (possibly axis-indexed) probe target.
 *
 *  Axis ``i`` reads the live per-token domain coordinates captured under
 *  ``coordsByProbe`` (the full rank-R reading off the ``probe_readings`` wire
 *  channel); axis 0 falls back to the collapsed ``probes`` row streamed on the
 *  token frame and restored by a tree reload.
 *  Returns ``undefined`` when neither source carries the target, so the caller
 *  can fall through to its own default (transparent tint). */
export function probeScoreForTarget(
  t: {
    probes?: Record<string, number>;
    coordsByProbe?: Record<string, number[]>;
  },
  target: string,
): number | undefined {
  const { base, axis } = parseProbeTarget(target);
  const coords = t.coordsByProbe?.[base];
  if (coords && axis < coords.length) return coords[axis];
  if (t.probes && target in t.probes) return t.probes[target];
  return undefined;
}

/** Map a chosen-token logprob to a positive-scale score suitable for
 *  ``scoreToRgb``.
 *
 *  Logic:
 *    tint = 1 - exp(logprob) = 1 - probability   # [0, 1)
 *
 *  Then scaled by ``HIGHLIGHT_SAT`` so the full surprise range
 *  ``[0, 1]`` lands in ``scoreToRgb``'s positive-saturation band and
 *  reuses the existing diverging probe color scale (positive half only).
 *  Returns ``undefined`` when logprob is null / not finite. */
export function surpriseScore(
  logprob: number | null | undefined,
): number | undefined {
  if (logprob == null || !Number.isFinite(logprob)) return undefined;
  // ``logprob`` is the log of a probability so it's always ≤ 0 —
  // ``exp(logprob)`` is in (0, 1] and ``tint`` lands in [0, 1).
  const tint = 1 - Math.exp(logprob);
  return tint * HIGHLIGHT_SAT;
}

/** High-probability counterpart to ``surpriseScore``. */
export function probabilityScore(
  logprob: number | null | undefined,
): number | undefined {
  if (logprob == null || !Number.isFinite(logprob)) return undefined;
  return Math.exp(Math.min(0, logprob)) * HIGHLIGHT_SAT;
}

/** Normalize sampler entropy for a color ramp while preserving the raw nats
 * value for tooltips. ``1 - exp(-H)`` is monotonic and bounded. */
export function entropyScore(
  entropy: number | null | undefined,
): number | undefined {
  if (entropy == null || !Number.isFinite(entropy) || entropy < 0) return undefined;
  return (1 - Math.exp(-entropy)) * HIGHLIGHT_SAT;
}

/** Which ramp a tint reads in.  ``signed`` is the probe ramp (the depth
 *  tint for the + pole, faint ink for the − pole); ``surprise`` and ``sae``
 *  read in the depth tint. */
export type TintHue = "signed" | "surprise" | "sae";

/* Ramp poles and the ceiling. A tint is Logprob's: the depth accent (or, for
 * a signed reading's negative pole, ink) mixed with transparent in oklch,
 * its strength the mix, up to the 22% Logprob gives the token a unit fired
 * on. The text keeps its contrast at every strength. */
const TINT_POS = "var(--tint)";
const TINT_NEG = "var(--ink)";
const TINT_SURPRISE = "var(--tint)";
const TINT_SAE = "var(--tint)";
export const TINT_MAX_ALPHA = 0.22;

/** Map a probe score to a CSS color background (stronger score =
 * more opaque tint of a constant hue).  Returns ``"transparent"`` when
 * score is effectively zero or null/undefined.
 *
 * ``scale`` is the value at which the ramp reaches full strength:
 * ``t = score / scale``, clamped to [-1, 1].  It defaults to
 * ``HIGHLIGHT_SAT`` so the fixed-[-1,1] callers (the correlation matrix,
 * the cross-layer cosine grid) are unchanged; the probe surfaces pass a
 * per-probe node-coordinate extent (see ``nodeCoordExtent``) so a fan
 * whose coords run to ±tens isn't pinned fully saturated from the first
 * token.  A degenerate (0 / non-finite) scale falls back to the fixed
 * cutoff rather than dividing by zero.
 *
 * ``hue`` picks the ramp: ``signed`` (default: tint for +, faint ink for −),
 * ``surprise`` (unsigned logit/J-lens), or ``sae`` (unsigned SAE).
 * J-LENS and metadata-backed SAE probes pass scale=1; metadata-less SAE
 * probes pass their shared raw-activation denominator.  Either way the
 * readout strength saturates on the same unit interval as surprise. */
export function scoreToRgb(
  score: number | null | undefined,
  scale: number = HIGHLIGHT_SAT,
  hue: TintHue = "signed",
): string {
  if (score == null || !Number.isFinite(score)) return "transparent";
  const s = Number.isFinite(scale) && scale > 1e-6 ? scale : HIGHLIGHT_SAT;
  const t = Math.max(-1, Math.min(1, score / s));
  if (t === 0) return "transparent";
  const amount = (Math.abs(t) * TINT_MAX_ALPHA * 100).toFixed(1);
  const color =
    hue === "surprise"
      ? TINT_SURPRISE
      : hue === "sae"
        ? TINT_SAE
        : t > 0
          ? TINT_POS
          : TINT_NEG;
  return `color-mix(in oklch, ${color} ${amount}%, transparent)`;
}

/** Color family for a selected transcript-highlight channel. */
export function highlightHue(target: string | null): TintHue {
  if (
    target === SURPRISE_TARGET ||
    target === PROBABILITY_TARGET ||
    target === ENTROPY_TARGET ||
    target?.startsWith("jlens/")
  ) {
    return "surprise";
  }
  if (target?.startsWith("sae/")) return "sae";
  return "signed";
}

/** Per-probe color/bar scale: the largest ``|node coordinate|`` on the
 * given intrinsic axis — how far the most extreme fitted node sits from
 * the (neutral-centered) origin, in the same domain-frame units the
 * monitor reports ``coords`` and ``coords_per_layer`` in.  Bars, layer
 * cells, and token highlighting all normalize by this so "full" means "as
 * far along the axis as the most extreme node" rather than the old fixed
 * ±1 / ±HIGHLIGHT_SAT cutoff.
 *
 * Returns 1 when the manifold carries no node coords (an unfitted discover
 * fan, or a rank-1 fold whose coordinate is already pole-normalized to
 * ~1.0 — the fixed unit scale is correct there). */
export function nodeCoordExtent(
  nodeCoords: number[][] | null | undefined,
  axis = 0,
): number {
  if (!nodeCoords || nodeCoords.length === 0) return 1;
  let m = 0;
  for (const row of nodeCoords) {
    const v = row?.[axis];
    if (typeof v === "number" && Number.isFinite(v)) {
      const a = Math.abs(v);
      if (a > m) m = a;
    }
  }
  return m > 1e-6 ? m : 1;
}

/** Composite background style for compare-two mode.  Stripes the token
 * with probe-A on top and probe-B on bottom via a CSS linear gradient
 * with a hard color stop at 50%.  Either side can be transparent — the
 * gradient still works because CSS overlays transparent stops cleanly. */
export function twoStripeStyle(
  scoreA: number | null | undefined,
  scoreB: number | null | undefined,
  scaleA: number = HIGHLIGHT_SAT,
  scaleB: number = HIGHLIGHT_SAT,
  hueA: TintHue = "signed",
  hueB: TintHue = "signed",
): { backgroundImage: string } {
  const top = scoreToRgb(scoreA, scaleA, hueA);
  const bot = scoreToRgb(scoreB, scaleB, hueB);
  return {
    backgroundImage: `linear-gradient(to bottom, ${top} 0%, ${top} 50%, ${bot} 50%, ${bot} 100%)`,
  };
}

/** Smooth-blend variant of ``twoStripeStyle`` — useful when the user
 * wants a continuous gradient between the two probes rather than a hard
 * stripe boundary.  Drop-in replacement; same call site. */
export function twoBlendStyle(
  scoreA: number | null | undefined,
  scoreB: number | null | undefined,
  scaleA: number = HIGHLIGHT_SAT,
  scaleB: number = HIGHLIGHT_SAT,
  hueA: TintHue = "signed",
  hueB: TintHue = "signed",
): { backgroundImage: string } {
  const top = scoreToRgb(scoreA, scaleA, hueA);
  const bot = scoreToRgb(scoreB, scaleB, hueB);
  return {
    backgroundImage: `linear-gradient(to bottom, ${top}, ${bot})`,
  };
}

/** Combine the ramp helpers above into one per-token style spec the
 * renderer spreads onto an element.  ``scoreB`` null/undefined means
 * single-probe mode (a ``backgroundColor`` off ``scoreToRgb``); with both
 * scores present it emits the two-stripe (or, with ``smooth``, blended)
 * gradient.  ``lib/highlight::highlightStyleFor`` is the caller that binds
 * the scales and hues to the live highlight selection. */
export function tokenBackgroundStyle(
  scoreA: number | null | undefined,
  scoreB: number | null | undefined = null,
  smooth = false,
  scaleA: number = HIGHLIGHT_SAT,
  scaleB: number = HIGHLIGHT_SAT,
  hueA: TintHue = "signed",
  hueB: TintHue = "signed",
): { backgroundColor?: string; backgroundImage?: string } {
  if (scoreB === null || scoreB === undefined) {
    const bg = scoreToRgb(scoreA, scaleA, hueA);
    return bg === "transparent" ? {} : { backgroundColor: bg };
  }
  return smooth
    ? twoBlendStyle(scoreA, scoreB, scaleA, scaleB, hueA, hueB)
    : twoStripeStyle(scoreA, scoreB, scaleA, scaleB, hueA, hueB);
}

/** A token's leading whitespace and the rest. Every surface that boxes a token (the tint, the
 *  selection, the hover wash) draws the space before a word outside the box, so the box starts at
 *  the token's first glyph: a token that wraps to the next line leaves no sliver of itself at the
 *  end of the line before (where pre-wrap hangs that space). The two parts sit side by side, so the
 *  text copies as it was. A token that is only whitespace keeps it all in its box. */
export function tokenLead(text: string): { lead: string; body: string } {
  const lead = /^\s+/.exec(text)?.[0] ?? "";
  return lead.length === 0 || lead.length === text.length ? { lead: "", body: text } : { lead, body: text.slice(lead.length) };
}
