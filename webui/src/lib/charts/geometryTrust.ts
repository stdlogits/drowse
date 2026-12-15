// How far a curved probe's coordinates can be read at face value, from its reading's residual.
// Kept free of stores and components so the node suites can load it directly.
//
// A curved probe's coordinates are its foot: the point of the fitted surface nearest the state.
// ``residual`` is the state's distance off that surface over its in-subspace norm, averaged over
// the layers read (drowse-core's GeometryProbe.read): 0 on the surface, 0.5 when the state is half
// as far from the surface as from neutral, about 1 when the surface is as far as neutral is. The
// foot is still the nearest point there, but the state is not near it, and where the nearest point
// falls turns on small differences. So coordinates fade in proportion to the residual, from full
// ink at RESIDUAL_FADE to FLOOR_OPACITY at RESIDUAL_FLOOR, and past RESIDUAL_OFF_SURFACE the
// reading says so in words. A flat probe's residual is 0: its coordinates are its projection,
// exact wherever the state is.
//
// The levels come from the months ring on gemma-3-1b-it (2026-12): the fit's own corpus, read at
// its pooled token, sat at residual 0.42 to 0.63 (median 0.50) with coordinates a median 1.8
// months from their month; replies on other subjects, and month names in a list, sat at 0.82 to
// 1.2, where the rounding gap between a live decode's states and a teacher-forced pass (at most
// 0.035 an element) moved the coordinate by up to 2.4 months. The words mark the second
// population; the fade carries the first.

/** Below this the coordinates draw in full ink. */
export const RESIDUAL_FADE = 0.25;
/** At or past this the reading is named off its surface. */
export const RESIDUAL_OFF_SURFACE = 0.75;
/** At or past this the coordinates draw at the floor opacity. */
export const RESIDUAL_FLOOR = 1;
const FLOOR_OPACITY = 0.35;

const known = (residual: number | null | undefined): residual is number =>
  residual != null && Number.isFinite(residual);

/** The opacity a reading's coordinates draw at: 1 to RESIDUAL_FADE (or with no residual), then
 *  falling linearly to FLOOR_OPACITY at RESIDUAL_FLOOR. */
export function coordOpacity(residual: number | null | undefined): number {
  if (!known(residual) || residual <= RESIDUAL_FADE) return 1;
  const t = Math.min(1, (residual - RESIDUAL_FADE) / (RESIDUAL_FLOOR - RESIDUAL_FADE));
  return 1 - t * (1 - FLOOR_OPACITY);
}

/** Whether a reading sits off its surface (residual at or past RESIDUAL_OFF_SURFACE). */
export function offSurface(residual: number | null | undefined): residual is number {
  return known(residual) && residual >= RESIDUAL_OFF_SURFACE;
}

/** The words an off-surface reading carries beside its coordinates. */
export function offSurfaceNote(residual: number): string {
  return `off its surface (residual ${residual.toFixed(2)}): the coordinates name the nearest point, which this state is not near`;
}
