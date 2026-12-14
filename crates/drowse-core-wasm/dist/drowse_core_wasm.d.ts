/* tslint:disable */
/* eslint-disable */

/** A probe gate: fire while `probe <op> threshold` held after the last forward. */
export interface ProbeGate { probe: string; op: ">" | ">=" | "<" | "<="; threshold: number }
/** When a term fires (Python's `Trigger`); a missing field is `@both`'s. */
export interface Control {
    prompt: boolean; generated: boolean; thinking: boolean; response: boolean;
    first_n: number | null; after_n: number | null; gate: ProbeGate | null;
}
/** Every fitted layer (`null`), the workspace band, or exactly these indices. */
export type LayerScope = readonly number[] | "workspace" | null;
/** Authoring coordinates or a node label. */
export type Position = readonly number[] | string;
export type Term =
| { kind: "vector"; coeff: number; control: Control | null }
| { kind: "projected"; coeff: number; control: Control; operator: "~" | "|"; base: string; onto: string; layers: LayerScope }
| { kind: "ablation"; coeff: number; control: Control; target: string; layers: LayerScope }
| { kind: "unit_ablation"; unit: string; coeff: number; control: Control }
| { kind: "manifold"; along: number; onto: number; control: Control; manifold: string; position: Position; layers: LayerScope };
/** A steering: its terms in order, keyed by registry key; `control` is what a
 *  vector term with `control: null` fires under. */
export interface Steering { terms: { key: string; term: Term }[]; control: Control }
/** One term as `POST .../steering/validate` answers it. */
export interface TermPart {
    text: string; op: "push" | "ablate" | "project" | "position"; target: string;
    coeff: number; onto: number; position: Position | null; layers: LayerScope;
    trigger: string | null; phase: "both" | "before" | "response" | "after" | "thinking" | null;
    first_n: number | null; after_n: number | null; gate: ProbeGate | null;
    projection: { base: string; operator: "~" | "|"; onto: string } | null;
}
/** One installed manifold, as bare-atom resolution reads it. */
export interface ManifoldEntry { namespace: string; name: string; fitMode?: string; labels?: string[] }
/** What bare atoms resolve against; `typedNamespace` and `variant` are for `resolveBareAtom`. */
export interface Resolution {
    namespace?: string | null; profileNames?: string[]; manifolds?: ManifoldEntry[];
    typedNamespace?: string | null; variant?: string | null;
}
export type BareAtom =
| { kind: "label"; namespace: string; manifold_name: string; label: string }
| { kind: "name"; namespace: string; manifold_name: string; pole_label: string }
| { kind: "pole"; canonical: string; variant: string };
export interface MergeTerm { namespace: string; name: string; variant: string; coeff: number }
export interface UnitRef { namespace: string; layer: number; index: number; name: string; qualified: string }
export type LayerSelector = readonly number[] | string | null;
export interface Constants {
    DEFAULT_COEFF: number; DEFAULT_ABLATION_COEFF: number; MANIFOLD_COMPOSE_MSG: string;
    UNIT_NAMESPACES: string[]; RESERVED_NAMESPACES: string[]; SAMPLE_COUNT: number; MAX_LAYER: number;
}



export function canonicalConceptName(concept: string, baseline?: string | null): string;

/**
 * `[canonical, variant]` of a concept reference.
 */
export function canonicalizeAtom(raw: string): [string, string];

/**
 * The grammar's constants, by their Python names.
 */
export function constants(): Constants;

/**
 * The canonical text of a steering IR.
 */
export function formatExpr(steering: Steering): string;

/**
 * The canonical `{…}` clause of a scope (`""` for `null`).
 */
export function formatLayerClause(scope: LayerScope): string;

export function formatLayerIndices(indices: Float64Array | number[]): string;

/**
 * The offline merge subset: `{namespace, name, variant, coeff}` per term.
 */
export function mergeTerms(expression: string): MergeTerm[];

/**
 * Parse an expression into its steering IR.
 */
export function parseExpr(text: string, resolution: Resolution | null): Steering;

/**
 * A layer-selector text as an index list, `"all"`, `"workspace"`,
 * `"sample"` or `null` (blank).
 */
export function parseLayerSelector(text?: string | null, allow_sample?: boolean | null): number[] | "all" | "workspace" | "sample" | null;

/**
 * `{namespace, layer, index, name, qualified}` of a unit name
 * (`neuron`, `l8N0344` is `neuron/L8n344`).
 */
export function parseUnitRef(namespace: string, text: string): UnitRef;

/**
 * `[namespace | null, concept, variant]` of every concept atom, as typed.
 */
export function referencedSelectors(text: string): [string | null, string, string][];

/**
 * The bare-atom ladder: `{kind: "label", namespace, manifold_name, label}`,
 * `{kind: "name", namespace, manifold_name, pole_label}` or
 * `{kind: "pole", canonical, variant}`. The resolution may also carry
 * `typedNamespace` and `variant` (default `"raw"`).
 */
export function resolveBareAtom(concept: string, resolution: Resolution | null): BareAtom;

export function resolveLayerSelector(selector: LayerSelector, available: Float64Array | number[], n_layers: number, allow_sample?: boolean | null): number[];

export function resolveModelLayers(selector: LayerSelector, n_layers: number): number[];

export function slug(text: string): string;

/**
 * `[bareKey, scope]` of a registry key; a scope is `null`, `"workspace"`
 * or a sorted index list.
 */
export function splitLayerClause(key: string): [string, LayerScope];

/**
 * Every term of a steering IR as its validate part, in order.
 */
export function termParts(steering: Steering): TermPart[];

export function workspaceLayerIndices(candidates: Float64Array | number[], n_layers: number): number[];

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly canonicalConceptName: (a: number, b: number, c: number, d: number) => [number, number];
    readonly canonicalizeAtom: (a: number, b: number) => [number, number, number];
    readonly constants: () => [number, number, number];
    readonly formatExpr: (a: any) => [number, number, number, number];
    readonly formatLayerClause: (a: number) => [number, number, number, number];
    readonly formatLayerIndices: (a: number, b: number) => [number, number, number, number];
    readonly mergeTerms: (a: number, b: number) => [number, number, number];
    readonly parseExpr: (a: number, b: number, c: number) => [number, number, number];
    readonly parseLayerSelector: (a: number, b: number, c: number) => [number, number, number];
    readonly parseUnitRef: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly referencedSelectors: (a: number, b: number) => [number, number, number];
    readonly resolveBareAtom: (a: number, b: number, c: number) => [number, number, number];
    readonly resolveLayerSelector: (a: any, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly resolveModelLayers: (a: any, b: number) => [number, number, number];
    readonly slug: (a: number, b: number) => [number, number];
    readonly splitLayerClause: (a: number, b: number) => [number, number, number];
    readonly termParts: (a: any) => [number, number, number];
    readonly workspaceLayerIndices: (a: number, b: number, c: number) => [number, number, number];
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
