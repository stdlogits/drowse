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
    PROGRAM_FORMAT: number; PROGRAM_JSON_VERSION: number; HOOK_WIRE_FORMAT: number;
    SUBSPACE_GAIN: number; MANIFOLD_ALONG_GAIN: number;
    MANIFOLD_ONTO_GAIN: number; CURVED_ORTHO_TOL: number; NORM_CAP: number;
    DEFAULT_NEAREST_TOP_N: number; NEUTRAL_LABEL: string; SCALE_FLOOR_SHARE: number;
    UNIT_SCALE_FLOOR: number; DEFAULT_BAND_LO: number; DEFAULT_BAND_HI: number;
    ACTIVITY_STATE_SLOT: string; REPLAY_MAX_HEAD_DIM: number;
}
/** A per-layer map: a `Map` or an object keyed by layer. */
export type LayerMap<T> = Map<number, T> | Record<number, T>;
/** Per-layer vectors (`{layer: D values}`), any typed array or number array. */
export type LayerVectors = LayerMap<ArrayLike<number>>;
/** A matrix as its rows. */
export type Rows = ArrayLike<number>[];
/** Per-layer row stacks; a vector is one row. */
export type LayerRows = LayerMap<ArrayLike<number> | Rows>;



/** A verbatim gate key, parsed: the attached probe name and the channel it reads. */
export interface GateRef { probe: string; channel: Channel }
/** What `GeometryProbe.read` computes beyond the fraction: the curved foot solve (coordinates,
 *  membership), the per-candidate distances (nearest, assignment), the per-layer terms and, with
 *  `nLayers`, the depth statistics; `subspace` adds each layer's whitened query. Every flag but
 *  `subspace` defaults on. */
export interface GeometryReadOptions {
    foot?: boolean; distances?: boolean; traces?: boolean; subspace?: boolean; nLayers?: number | null;
}
/** A geometry probe's host reading of one state, with the Python binding's keys
 *  (`GeometryProbe.read`): layer-keyed maps are objects keyed by layer, distances are in label
 *  spacings in `nearest`, and `feet` carries a curved read's feet to warm-start the next one. */
export interface GeometryReading {
    empty: boolean; fraction: number; coords: number[] | null; residual: number; membership: number;
    distances: number[] | null; probabilities: number[] | null;
    nearest: [string, number][]; assignment: [string, number][];
    fraction_per_layer: Record<number, number>; coords_per_layer: Record<number, number[]>;
    residual_per_layer: Record<number, number>; subspace_coords_per_layer?: Record<number, number[]>;
    depth_com: number[]; depth_spread: number[]; feet: number[][];
}



/** One layer's sites, from melatonin's `sites()`: one head's width in `attn.z` (0 without heads to
 *  tap), and whether a norm follows the mixer's output projection (`attn.proj`) or the MLP (`mlp.proj`). */
export interface LayerSites { headDim: number; attnProj?: boolean; mlpProj?: boolean }
/** The model melatonin runs, one entry per layer, and each residual-reading probe (geometry, lens,
 *  SAE) the generation serves with the layers it reads; any other read is unbound. */
export interface MelatoninSites { dModel: number; layers: LayerSites[]; residualProbes?: Record<string, number[]> }
/** The sparse neurons' down columns `melatoninDownNeeded` lists: `{layer: {neuron: D values}}`. */
export type SparseDown = LayerMap<LayerMap<ArrayLike<number>>>;
/** Where one of the program's reads lands in a forward's readback, by read tag. */
export type WireRead =
| { kind: "unit"; unit: { kind: "neuron" | "head" | "attn" | "query" | "expert"; layer: number; index: number };
tag: string; proj_tag: string | null }
| { kind: "residual"; layers: [number, string][] }
| { kind: "unbound" };
/** A state slot the wire declares in `state_slots` (melatonin allocates it zeroed; `Session.reset` zeroes it). */
export interface WireState { slot: string; len: number }



/** One rendered capture row: its token ids and the index its state pools at. */
export interface PreparedCaptureRow { inputIds: ArrayLike<number>; position: number }
/** A prompt the node responses answer: a user turn's text, or a template context's turns. */
export type ElicitationPrompt = string | Record<string, string>[];



/** Options for `packHeadGram`. */
export interface HeadGramOptions {
    /** Post-attention sandwich norm gain `[dModel]`, or null without a sandwich norm. */
    gamma?: ArrayLike<number> | null;
    /** True on LayerNorm models (GPT-2, Pythia) to centre output columns over `dModel`. */
    centred?: boolean;
}
/** One contiguous span mapping node rows `[firstRow, firstRow + rows)` to absolute forward
 *  positions `[firstPosition, firstPosition + rows)`. Positions `< 1` are sink/unproduced. */
export interface ActivitySpan { firstRow: number; rows: number; firstPosition: number }
/** One requested per-token trace `(kind, layer, index)`. */
export interface ActivityTrace { kind: "neuron" | "head"; layer: number; index: number }
/** Per-layer scales, head write Grams and dimensions for unit-activity replay. */
export interface ActivityLayer {
    dFf: number;
    nHeads: number;
    headDim: number;
    attnOutNormEps?: number | null;
    neuronScalePlus: ArrayLike<number>;
    neuronScaleMinus: ArrayLike<number>;
    headScale: ArrayLike<number>;
    headGrams: ArrayLike<number>;
}
/** Complete unit-activity replay plan. */
export interface ActivityPlan {
    layers: ActivityLayer[];
    rowCount: number;
    spans: ActivitySpan[];
    traces?: ActivityTrace[];
    populationRow?: number | null;
    populationLayers?: number[] | null;
}
/** One decoded unit peak (native `ActivityPeak`, plus `rank = |peak|`). */
export interface ActivityPeak {
    unit: string;
    kind: "neuron" | "head";
    layer: number;
    index: number;
    peak: number;
    raw_index: number;
    rank: number;
}
/** One layer's decoded population at `populationRow`. */
export interface ActivityPopulationLayer {
    layer: number;
    neurons: Float32Array;
    heads: Float32Array;
}
/** Decoded population across requested layers. */
export interface ActivityPopulation {
    raw_index: number;
    layers: ActivityPopulationLayer[];
}
/** Decoded output of `ActivityWire.decode(state, top)`. */
export interface ActivityResult {
    top: ActivityPeak[];
    traces: Float32Array[];
    population: ActivityPopulation | null;
}



/** The text a family wraps around one seat's turn: `open_before + label + open_after`, content, `close`. */
export interface SeatWrapper { open_before: string; open_after: string; close: string; label: string }
/** One chat family's turn segments, with Python's field names (`TurnGrammar.to_json()`). */
export interface TurnGrammar {
    model_type: string; prelude: string; user: SeatWrapper; assistant: SeatWrapper;
    system: { before: string; after: string } | null; system_fold_sep: string | null;
    gen_extra: string; gen_extra_thinking: string | null; think_open: string | null; think_close: string | null;
    strips_history_thinking: boolean; content_trim: boolean; system_trim: boolean;
    last_assistant_special: boolean; closed_assistant_extra?: string | null;
    closed_assistant_every_turn?: boolean; mid_system?: { before: string; after: string } | null;
    specials?: string[];
}
/** One turn: `seat` is "user", "assistant" or, after the first turn, "system" (a marker render takes any role); `label` a role slug. */
export interface SceneTurn { seat: string; text: string; label?: string | null; thinking?: string | null }
/** A conversation to render; no `genSeat` renders a closed transcript. */
export interface Scene {
    turns: SceneTurn[]; system?: string | null; genSeat?: string | null; genLabel?: string | null;
    genThinking?: boolean;
}
/** A run of the prompt: one special token, or text; `thinking` is the state after it. */
export interface PromptSegment { text: string; special: boolean; thinking: boolean }
export interface Prompt { segments: PromptSegment[]; addSpecialTokens: boolean }



/** `addPush` / `addAblate` / `addUnit` options: the control the term fires under (default `@both`). */
export interface ControlOptions { control?: Control | null }
/** `addVector` / `addAblation` options: the control and the term's `{…}` layer scope. */
export interface TermOptions extends ControlOptions { layers?: LayerScope }
/** `addManifold` options: also `onto` (default 0) and `term`, the stack key a layer-clause error names (default the name). */
export interface ManifoldTermOptions extends TermOptions { onto?: number; term?: string }
/** One unit mean-ablation: coordinates `[start, stop)` of a `width`-wide site at `layer`; on
 *  `"mlp.experts"`, `start` is a neuron, or with `expert` an expert whose `mean` is its mean output. */
export interface UnitSpec {
    layer: number; point: "mlp.act" | "attn.z" | "mlp.experts"; start: number; stop: number;
    width: number; mean: ArrayLike<number>; expert?: boolean;
}
/** A gate scalar of a probe's reading. */
export type Channel =
| { kind: "axis"; index: number } | { kind: "fraction" } | { kind: "membership" }
| { kind: "distance"; label: string } | { kind: "assignment"; label: string };
/** One probe a program reads back each forward, with the channels its gates consume. */
export interface ReadOp { probe: string; channels: Channel[] }
/** Where a gate key's scalar comes from: `reads()[read]`, one channel of it. */
export interface GateSource { key: string; read: number; channel: Channel }
/** Each gate's last score: aligned with `gateKeys` (NaN or null missing), or by key. */
export type GateScores = ArrayLike<number | null> | Map<string, number> | Record<string, number>;
/** A curved write packed for `curved.wgsl`, with the action's uniform scalars (`u0..`). */
export interface CurvedKernel {
    source: string; entry_point: string; params: Float32Array; state_len: number; uniforms: Uint32Array;
}
/** A scope entry for `resolveScopeRole`. */
export type ScopeEntry =
| { kind: "additive"; key: string }
| { kind: "manifold"; manifold: Manifold | null; position: Position; coeff: number }
| { kind: "other" };
/** What a term is, for `termLayers`. */
export type TermSource =
| { kind: "unit"; layer: number }
| { kind: "ablation"; fitted: ArrayLike<number> }
| { kind: "manifold"; manifold: Manifold; position: Position }
| { kind: "push"; directions: LayerVectors };
/** Where a term acts: the layers it can act on, its mean-1 weight at each, and the ones its clause selects. */
export interface TermLayers { fitted: number[]; share: number[]; layers: number[] }



/** `fitGeometry`'s request: `drowse._core.fit_geometry`'s dict without the arrays. */
export interface GeometryRequest {
    name: string; mode: "authored" | "pca" | "spectral" | "auto";
    node_labels: string[]; node_roles?: (string | null)[]; node_kinds?: (string | null)[];
    feature_space?: string; dls?: boolean;
    domain?: object; node_coords?: number[][];
    max_dim?: number; var_threshold?: number; min_dim?: number | null; k_nn?: number | null;
    bandwidth?: number | null; max_subspace_dim?: number | null; smoothing?: "auto" | number | null;
    persistence_frac?: number; score_dim?: number | null;
}
/** One fitted layer's stored arrays (row-major `Float32Array`s, shapes beside). */
export interface ManifoldLayer {
    rank: number; dim: number; mean: Float32Array; basis: Float32Array; read: Float32Array;
    coord_offset: Float32Array; coord_scale: Float32Array; node_count: number | null;
    node_params: Float32Array | null; rbf_weights: Float32Array | null; poly_coeffs: Float32Array | null;
    sigma_rbf_weights: Float32Array | null; sigma_poly_coeffs: Float32Array | null;
    node_coords: Float32Array | null; affine_map: Float32Array | null;
}
/** One fitted layer as `Manifold.fromParts` takes it: vectors, and matrices as their rows. */
export interface SubspaceParts {
    mean: ArrayLike<number>; basis: Rows; read: Rows;
    coord_offset: ArrayLike<number>; coord_scale: ArrayLike<number>;
    node_params?: Rows | null; rbf_weights?: Rows | null; poly_coeffs?: Rows | null;
    sigma_rbf_weights?: Rows | null; sigma_poly_coeffs?: Rows | null;
    node_coords?: Rows | null; affine_map?: Rows | null;
}
/** A stored manifold, as `drowse._core.Manifold(...)` takes it. */
export interface ManifoldParts {
    name: string; domain: object; node_labels: string[]; node_coords: Rows;
    layers: LayerMap<SubspaceParts>; feature_space?: string;
    node_roles?: (string | null)[] | null; node_kinds?: (string | null)[] | null;
    shares?: LayerMap<number> | null; origins?: LayerVectors | null;
}



/**
 * A compiled unit-activity replay wire (unsteered or composed with a steering
 * `Program`) and its state-buffer decoder.
 */
export class ActivityWire {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Decode the read-back `"drowse.activity"` state buffer into ranked top
     * units, traces and optional population.
     */
    decode(state: Float32Array | ArrayLike<number>, top?: number | null): ActivityResult;
    /**
     * Melatonin active mask (`1` active) for one replay forward; replay
     * reducers and gate reads remain `1` unconditionally. Omit or pass `[]`
     * when unsteered.
     */
    mask(frame?: Uint8Array | boolean[] | null): Uint8Array;
    reads(): WireRead[];
    readonly buffers: Float32Array[];
    readonly controlActions: number[][];
    readonly json: string;
    readonly numActions: number;
    readonly replayActions: number;
    readonly stateLen: number;
    readonly stateSlot: string;
    readonly state: WireState[];
}

/**
 * Builds one `Program` from a resolved steering stack head, term by term.
 */
export class Composer {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * A raw ablation fragment: per layer the directions to remove (a
     * vector, or `R` rows), by `coeff`.
     */
    addAblate(directions: LayerRows, coeff: number, options?: ControlOptions | null): void;
    /**
     * A `!` ablation of a profile `{layer: D values}` by `coeff`.
     */
    addAblation(name: string, directions: LayerVectors, coeff: number, options?: TermOptions | null): void;
    /**
     * A `%` term at `position` (a node label or coordinates). `name` is
     * the manifold's registry key.
     */
    addManifold(name: string, manifold: Manifold, position: Position, along: number, options?: ManifoldTermOptions | null): void;
    /**
     * A raw push fragment: per layer an `R × D` basis (a vector is one
     * row) and its `R` target coordinates, pushed by `coeff`.
     */
    addPush(basis: LayerRows, coords: LayerVectors, coeff: number, options?: ControlOptions | null): void;
    /**
     * A unit mean-ablation blended by `coeff`.
     */
    addUnit(name: string, unit: UnitSpec, coeff: number, options?: ControlOptions | null): void;
    /**
     * A vector or projected profile `{layer: D values}` pushed by `alpha`.
     */
    addVector(name: string, directions: LayerVectors, alpha: number, options?: TermOptions | null): void;
    /**
     * Synthesize, lower and assemble; the composer is spent.
     */
    finish(): Program;
    /**
     * A composer for an `nLayers` model against the neutral `means`
     * (`{layer: D values}`) and the neutral whitener (needed by affine
     * terms; a composer with only curved or unit terms needs neither).
     */
    constructor(nLayers: number, means: LayerVectors, whitener?: Whitener | null);
}

/**
 * The arrays a geometry fit reads, gathered before `fitGeometry` consumes them.
 */
export class FitInputs {
    free(): void;
    [Symbol.dispose](): void;
    constructor();
    /**
     * One layer's neutral mean (DLS reads it; curved fits anchor on it).
     */
    setLayerMean(layer: number, mean: Float32Array | number[]): void;
    /**
     * Rows per node for the σ-field, in node order.
     */
    setNodeSizes(sizes: Uint32Array | number[]): void;
    /**
     * One layer's σ-field rows: every node's rows stacked in node order
     * (`Σ nodeSizes × D`). A curved fit without rows has no σ-field.
     */
    setRows(layer: number, rows: Float32Array | number[]): void;
    /**
     * One layer's node centroids (`nodes × D`, row-major, node order).
     */
    setStack(layer: number, centroids: Float32Array | number[], nodes: number): void;
}

export class GeometryProbe {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * The candidate a label names (a duplicated label names its last node).
     */
    candidate(label: string): number | undefined;
    /**
     * The gate scalar `key` reads from the probe's host reading of one
     * state (`hidden`: `{layer: D values}`, the last `resid_post` row at
     * each probe layer), or `undefined` when the reading does not carry it.
     */
    gateValue(hidden: LayerVectors, key: string): number | undefined;
    /**
     * Attach `manifold` as the probe `name` under `whitener`, which must
     * cover every fitted layer (`WhitenerError` otherwise). `topN` is the
     * nearest count (default 3; negative counts back from the candidates).
     */
    constructor(name: string, manifold: Manifold, whitener: Whitener, topN?: number | null);
    /**
     * The probe's host reading of one state (`hidden`: `{layer: D values}`;
     * the read sees the probe layers among them), as the Python binding's
     * `read` returns it. `warm` carries a curved probe's feet from the
     * previous sequential read (its `feet`, aligned with the layers this
     * read sees); without it the foot solve starts cold.
     */
    read(hidden: LayerVectors, options?: GeometryReadOptions | null, warm?: ArrayLike<number>[] | null): GeometryReading;
    readonly candidateLabels: string[];
    readonly hasSigma: boolean;
    readonly injectNeutral: boolean;
    readonly isAffine: boolean;
    readonly labelScale: number;
    /**
     * The probed layers, ascending.
     */
    readonly layers: Uint32Array;
    /**
     * How many candidates a reading lists.
     */
    readonly listed: number;
    /**
     * `−R·log τ` per candidate, if any.
     */
    readonly logvolBias: Float32Array | undefined;
    readonly name: string;
    /**
     * Each candidate's soft-assignment bandwidth `τ`, if any.
     */
    readonly tau: Float32Array | undefined;
    /**
     * The requested nearest count.
     */
    readonly topN: number;
}

/**
 * One fitted layer's per-node reduced covariances, streamed: what
 * `Manifold.covarianceAccumulator` returns. Append the layer's rows in node
 * order, then hand `finalize()` to `Manifold.fitSigmaField`.
 */
export class GroupedReducedCovarianceAccumulator {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    append(values: Float32Array | number[], start_row: number, rows: number): void;
    finalize(): Float64Array;
}

/**
 * Packed head write Gram kernel ready for melatonin's standalone `runCustomWgsl`.
 */
export class HeadGramKernel {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    readonly entryPoint: string;
    readonly params: Float32Array;
    readonly source: string;
    readonly stateLen: number;
    readonly uniforms: Uint32Array;
    readonly workgroups: Uint32Array;
}

/**
 * A per-layer neutral whitener: the eigenbasis of the rows' covariance,
 * its eigenvalues and inverse scales, and the ridge drowse's rule picks.
 */
export class MahalanobisWhitener {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    basis(): Float64Array;
    eigenvalues(): Float64Array;
    inverseScales(): Float64Array;
    mean(): Float64Array;
    readonly rank: number;
    readonly ridge: number;
}

/**
 * A manifold held in wasm memory: fitted here (with its provenance, and
 * the σ-field stage a curved fit leaves pending when `fitGeometry` had no
 * rows) or built from a store's parts.
 */
export class Manifold {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * The accumulator of one fitted layer's per-node reduced covariances,
     * for its rows grouped node by node (`nodeSizes`, in node order): append
     * the layer's rows in order (`append(rows, startRow, count)`), then pass
     * its `finalize()` to `fitSigmaField`. The rows path in drowse-core
     * builds the same one.
     */
    covarianceAccumulator(layer: number, node_sizes: Uint32Array | number[]): GroupedReducedCovarianceAccumulator;
    /**
     * The σ-field stage from every pending layer's finalized covariances
     * (`Map<layer, Float64Array>`, `nodes × R × R`). Runs once.
     */
    fitSigmaField(covariances: Map<number, Float64Array>): void;
    /**
     * A stored manifold from its parts (`drowse._core.Manifold(...)`'s
     * arguments); its `provenance` is `null`.
     */
    static fromParts(parts: ManifoldParts): Manifold;
    /**
     * One layer's stored arrays.
     */
    layer(layer: number): ManifoldLayer;
    /**
     * The fitted layers, ascending.
     */
    layers(): Uint32Array;
    /**
     * Authoring coordinates, `nodeCount × coordDim`.
     */
    nodeCoords(): Float32Array;
    /**
     * A curved layer's neutral foot in authoring coordinates.
     */
    origin(layer: number): Float32Array | undefined;
    /**
     * The layer's Mahalanobis share of node variance.
     */
    share(layer: number): number | undefined;
    /**
     * The layers whose σ-field is pending, ascending: a curved fit run
     * without rows. Empty once [`fitSigmaField`](Self::fit_sigma_field)
     * has run, and for flat and monopolar fits.
     */
    sigmaLayers(): Uint32Array;
    readonly coordDim: number;
    /**
     * The domain spec, as `manifold.json` stores it.
     */
    readonly domain: object;
    readonly featureSpace: string;
    readonly name: string;
    readonly nodeLabels: string[];
    /**
     * The fit's provenance: `effective_fit_mode`, `node_spread`,
     * `rbf_smoothing`, `sigma_field`, `topology_winner`,
     * `topology_candidates`, `diagnostics`, `spectral_knobs`; `null` for a
     * manifold built from parts.
     */
    readonly provenance: object | null;
}

/**
 * A program as melatonin hook-program wire v1: `json` and `buffers` for
 * `prepareHooksFromWire`, and how to drive the prepared program.
 */
export class MelatoninWire {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * melatonin's active mask (`1` active) for a forward whose controls
     * fire as `frame` (`Program.frame`'s fire codes).
     */
    mask(frame: Uint8Array | boolean[]): Uint8Array;
    /**
     * Where each program read lands, parallel to `Program.reads()`.
     */
    reads(): WireRead[];
    /**
     * Each action's control (reads are control 0, always on).
     */
    readonly actionControls: Uint32Array;
    /**
     * Whether each action (`1`) is a write's last-row form, active when its
     * control fires on the last row alone.
     */
    readonly actionLast: Uint8Array;
    /**
     * The `f32` payloads the JSON's `*_buf_idx` fields index.
     */
    readonly buffers: Float32Array[];
    /**
     * The action ids each control gates, by control.
     */
    readonly controlActions: number[][];
    /**
     * The wire JSON, `{"format": 1, "actions": [...]}`.
     */
    readonly json: string;
    /**
     * The number of actions (melatonin action ids `0..numActions`).
     */
    readonly numActions: number;
    /**
     * The state slots the wire declares in its JSON's `state_slots`.
     */
    readonly state: WireState[];
}

/**
 * A lowered steering program.
 */
export class Program {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Where each control fires in one forward, as fire codes (`0` off, `1`
     * every row, `2` the last row alone), from the prefill flag, the
     * thinking phase, `genStep` (the index of the generated token the
     * forward produces: 0 for the prefill, whose last row samples the first
     * token, 1 for the first decode step), the last forward's gate scores (a
     * missing one leaves its gate shut), `endsPrompt` (a prefill whose last
     * row is the prompt's last position, generated position 0) and `rows`
     * (the forward's row count; 0 when unknown).
     */
    frame(prefill: boolean, thinking: boolean, genStep: number, scores?: GateScores | null, endsPrompt?: boolean, rows?: number): Uint8Array;
    /**
     * The program `toJson` wrote, checked so it executes as safely as a
     * composed one (a `RequestError` otherwise).
     */
    static fromJson(text: string): Program;
    /**
     * Each gate key's source, in `gateKeys` order.
     */
    gateSources(): GateSource[];
    /**
     * The steered layers, ascending.
     */
    layers(): Uint32Array;
    /**
     * The sparse neurons whose down columns `toMelatoninWire` needs, by
     * layer: `{layer: [neuron, ...]}`.
     */
    melatoninDownNeeded(): Record<number, number[]>;
    /**
     * Pack the `index`-th residual write at `layer` (default 0; it must be
     * curved) for melatonin's WGSL kernel.
     */
    packCurved(layer: number, index?: number | null): CurvedKernel;
    /**
     * What the program reads back, one read per gated probe in first-use
     * order.
     */
    reads(): ReadOp[];
    /**
     * Emit a combined melatonin hook-program wire v1 running unit-activity
     * replay reducers ahead of this steering program's writes.
     */
    toActivityWire(plan: ActivityPlan, sites: MelatoninSites, sparseDown?: SparseDown | null): ActivityWire;
    /**
     * The program as versioned, byte-stable JSON
     * (`constants().PROGRAM_JSON_VERSION`): the same text from every
     * binding on every platform.
     */
    toJson(): string;
    /**
     * The program as melatonin hook-program wire v1 on the model `sites`
     * describes; `sparseDown` holds the columns `melatoninDownNeeded`
     * lists (`{layer: {neuron: D values}}`).
     */
    toMelatoninWire(sites: MelatoninSites, sparseDown?: SparseDown | null): MelatoninWire;
    /**
     * The controls, `controls[0]` always-on.
     */
    readonly controls: Control[];
    readonly dModel: number;
    readonly format: number;
    /**
     * The probe keys the gated controls read, in first-use order.
     */
    readonly gateKeys: string[];
    /**
     * No writes at all.
     */
    readonly isEmpty: boolean;
    readonly nLayers: number;
    /**
     * One foot length per curved write's state.
     */
    readonly stateLens: Uint32Array;
}

/**
 * How a unit tap's last-row readback becomes its gate value, as drowse's
 * torch tap reads it (drowse-core's `reads::unit_gate`).
 */
export class UnitGate {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * `kind` a unit namespace; `scale` `[plus, minus]` for a neuron or an
     * attention neuron, `[scale]` for an expert or a head; a head's square
     * `gram` (row-major, or its rows) and its normed mixer output's
     * `[dim, eps]`.
     */
    constructor(kind: string, scale: ArrayLike<number>, gram?: ArrayLike<number> | ArrayLike<number>[] | null, norm?: [number, number] | null);
    /**
     * The gate value of the unit's readback `act` (a neuron's one value, a
     * head's row); `proj` is the last row of `attn.proj` for a head behind a
     * normed mixer output.
     */
    value(act: ArrayLike<number>, proj?: ArrayLike<number> | null): number;
    readonly kind: string;
    readonly scale: Float64Array;
}

/**
 * The Mahalanobis whitener `Σ = XᵀX/N + λI` per layer.
 */
export class Whitener {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * `Σ⁻¹ v` for each `dim`-wide row of `rows`.
     */
    applyInv(layer: number, rows: Float64Array | number[]): Float64Array;
    /**
     * `Σ v` for each row.
     */
    apply(layer: number, rows: Float64Array | number[]): Float64Array;
    dim(layer: number): number;
    /**
     * The covered layers, ascending.
     */
    layers(): Uint32Array;
    /**
     * `⟨u, v⟩_M / (‖u‖_M ‖v‖_M)`, `0` when either norm is near zero.
     */
    mahalanobisCosine(layer: number, u: Float64Array | number[], v: Float64Array | number[]): number;
    /**
     * The neutral mean the rows were centered by.
     */
    mean(layer: number): Float32Array;
    ridge(layer: number): number;
    /**
     * `Σ^{-1/2} v` for each row.
     */
    whiten(layer: number, rows: Float64Array | number[]): Float64Array;
}

/**
 * Low-rank factors gathered layer by layer, then built into a
 * [`JsWhitener`]: the form a hosted core pack stores, `Σ = Σᵢ λᵢ·bᵢbᵢᵀ +
 * ridge·I` (drowse-core's `Whitener::from_low_rank`).
 */
export class WhitenerFactors {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * One layer's neutral mean (`D`), basis (`R × D`, row-major), its `R`
     * eigenvalues and the ridge.
     */
    addLayer(layer: number, mean: Float32Array | number[], basis: Float64Array | number[], eigenvalues: Float64Array | number[], ridge: number): void;
    /**
     * The whitener; throws `WhitenerError` on a malformed layer.
     */
    finish(): Whitener;
    constructor();
}

/**
 * Neutral activations gathered layer by layer, then fitted into a [`JsWhitener`].
 */
export class WhitenerFit {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * One layer's neutral activations (`rows × mean.length`, row-major)
     * and the mean that centers them.
     */
    addLayer(layer: number, activations: Float32Array | number[], mean: Float32Array | number[]): void;
    /**
     * The whitener (`ridgeScale` defaults to 1); throws `WhitenerError`.
     */
    finish(ridge_scale?: number | null): Whitener;
    constructor();
}

/**
 * An affine `%` term's push: `{basis: {layer: rows}, coords: {layer:
 * coordinates}}`, which `addPush` takes back.
 */
export function affineManifoldPush(manifold: Manifold, position: Position): { basis: Record<number, Float64Array[]>; coords: Record<number, Float64Array> };

/**
 * The digest of the elicitation prompts, in order
 * (`baseline_prompts_sha256`).
 */
export function baselinePromptsSha256(prompts: ElicitationPrompt[]): string;

/**
 * Build an unsteered unit-activity replay wire.
 */
export function buildActivityWire(plan: ActivityPlan): ActivityWire;

/**
 * The built-in grammar called `name` (`gemma2`, `gemma3`, `qwen3`,
 * `qwen3_5`, `smollm2`), or `null`.
 */
export function builtinGrammar(name: string): TurnGrammar | null;

/**
 * The built-in grammars' names, sorted.
 */
export function builtinGrammarNames(): string[];

export function canonicalConceptName(concept: string, baseline?: string | null): string;

/**
 * `[canonical, variant]` of a concept reference.
 */
export function canonicalizeAtom(raw: string): [string, string];

/**
 * The digest of a fit's rendered rows (`capture_render_sha256`):
 * `nodeSizes[i]` rows belong to node `i`, in order. Throws `ValueError`
 * when the rows do not fill the partition, a row is empty or a position
 * falls outside its row.
 */
export function captureRenderSha256(node_sizes: ArrayLike<number>, rows: PreparedCaptureRow[]): string;

/**
 * The whole capture identity (`capture_sha256`): the render digest bound
 * to `modelFingerprint`, exactly the string the fit's sidecar records as
 * `model_fingerprint`.
 */
export function captureSha256(capture_render_sha256: string, model_fingerprint: string): string;

/**
 * The capture identity's version: what a fitted sidecar's
 * `capture_version` records beside the digests below.
 */
export function captureVersion(): number;

/**
 * The grammar's, composition's and the read side's constants, by their
 * Python names.
 */
export function constants(): Constants;

/**
 * The fixture set's hash (`crates/drowse-core/tests/fit_hash.txt`): CI
 * compares it with the native build's to prove the fit math is bit-identical.
 */
export function fitFixtureHash(): string;

/**
 * Run the geometry stage. `inputs` is consumed; `progress` gets each
 * status line. Throws the typed fit errors (`ManifoldSpecError`,
 * `PoisednessError`, `WhitenerError`, ...).
 */
export function fitGeometry(request: GeometryRequest, inputs: FitInputs, whitener: Whitener, progress?: Function | null): Manifold;

export function fitMahalanobisWhitener(values: Float64Array | number[], rows: number, columns: number, ridge_scale: number): MahalanobisWhitener;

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
 * Row means per node: `offsets` (length nodes + 1) splits the `rows`
 * row-major rows of width `columns` into consecutive groups.
 */
export function groupRowMeans(values: Float64Array | number[], rows: number, columns: number, offsets: Uint32Array | number[]): Float64Array;

/**
 * `layer / (nLayers − 1)`, 0 for a one-layer model.
 */
export function layerDepth(layer: number, nLayers: number): number;

/**
 * `[w_S, w_R]` for every layer of an `nLayers` model under the S→R band
 * (default `[0.15, 0.35]`).
 */
export function lensKindWeights(nLayers: number, lo?: number | null, hi?: number | null): [number, number][];

/**
 * `w_S` at each of `layers`, normalized over them (all zeros when none
 * has S weight).
 */
export function lensSWeights(layers: ArrayLike<number>, nLayers: number, lo?: number | null, hi?: number | null): Float64Array;

/**
 * The offline merge subset: `{namespace, name, variant, coeff}` per term.
 */
export function mergeTerms(expression: string): MergeTerm[];

/**
 * Pack one layer's head write Gram kernel for melatonin's `runCustomWgsl`.
 */
export function packHeadGram(nHeads: number, headDim: number, dModel: number, options?: HeadGramOptions | null): HeadGramKernel;

/**
 * Parse an expression into its steering IR.
 */
export function parseExpr(text: string, resolution: Resolution | null): Steering;

/**
 * A verbatim gate key as `{probe, channel}`.
 */
export function parseGateRef(key: string): GateRef;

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
 * A lens atom's read covectors `{layer: D values}` raised to its steering
 * profile `{layer: Σu}` under `whitener` (`WhitenerError` unless it covers
 * every layer).
 */
export function raiseReads(name: string, whitener: Whitener, reads: LayerVectors): Record<number, Float64Array>;

/**
 * `[namespace | null, concept, variant]` of every concept atom, as typed.
 */
export function referencedSelectors(text: string): [string | null, string, string][];

/**
 * A template-less base model's `Label: text` render (`genThinking` is
 * ignored: a marker render has no thinking section).
 */
export function renderMarkers(scene: Scene): Prompt;

/**
 * Stitch `scene` through `grammar`. Throws `SceneRenderError`,
 * `SceneThinkingUnsupportedError` or `InvalidRoleError` as Python raises
 * them.
 */
export function renderPrompt(grammar: TurnGrammar, scene: Scene): Prompt;

/**
 * The header text for a role slug: `_` as a space, cased like `caseFrom`.
 */
export function renderRoleLabel(case_from: string, role: string): string;

/**
 * The bare-atom ladder: `{kind: "label", namespace, manifold_name, label}`,
 * `{kind: "name", namespace, manifold_name, pole_label}` or
 * `{kind: "pole", canonical, variant}`. The resolution may also carry
 * `typedNamespace` and `variant` (default `"raw"`).
 */
export function resolveBareAtom(concept: string, resolution: Resolution | null): BareAtom;

export function resolveLayerSelector(selector: LayerSelector, available: Float64Array | number[], n_layers: number, allow_sample?: boolean | null): number[];

export function resolveModelLayers(selector: LayerSelector, n_layers: number): number[];

/**
 * The assistant role a scope's entries imply, and the notes to warn with.
 */
export function resolveScopeRole(entries: ScopeEntry[]): { role: string | null; notes: string[] };

/**
 * What generating into `genSeat` stops on: `stop` plus that seat's close
 * when it differs from the assistant's.
 */
export function seatStopStrings(grammar: TurnGrammar, stop: string[] | null | undefined, gen_seat: string): string[] | null;

/**
 * The layers a term's `{…}` clause selects, or `null` for all it is
 * fitted at.
 */
export function selectTermLayers(term: string, fitted: ArrayLike<number>, layers: LayerScope, nLayers: number): number[] | null;

export function slug(text: string): string;

/**
 * `sqrt(s² + (0.25·base)²)` per entry.
 */
export function softScale(table: Float32Array | number[], base: number): Float32Array;

/**
 * `[bareKey, scope]` of a registry key; a scope is `null`, `"workspace"`
 * or a sorted index list.
 */
export function splitLayerClause(key: string): [string, LayerScope];

/**
 * Where a term acts, weighed alone (the term editor's depth strip).
 */
export function termLayers(name: string, source: TermSource, layers: LayerScope, nLayers: number, means: LayerVectors, whitener?: Whitener | null): TermLayers;

/**
 * Every term of a steering IR as its validate part, in order.
 */
export function termParts(steering: Steering): TermPart[];

/**
 * Whether `control` fires at one position (`scores` by probe key): a
 * prompt position (`prefill`) or generated position `genStep` (0 is the
 * prompt's last position, which samples the first generated token).
 */
export function triggerFires(control: Control, prefill: boolean, thinking: boolean, genStep: number, scores?: Map<string, number> | Record<string, number> | null): boolean;

/**
 * A table's typical scale: the median of its positive entries (0 if none).
 */
export function typicalScale(table: Float32Array | number[]): number;

/**
 * One unit kind's reading scales over a model's layers: each layer's
 * `act_top` table to its soft scales. `neutral` floors a layer's base at
 * the model's typical scale.
 */
export function unitReadingScales(tables: Float32Array[], neutral: boolean): Float32Array[];

/**
 * Throw `UnsupportedProbeChannelError` when a `family` (`geometry`,
 * `lens`, `sae`, `units`) probe never produces the channel `key` reads.
 */
export function validateGateChannel(key: string, family: string): void;

/**
 * Throw `InvalidRoleError` unless `role` is a role slug, `[a-z0-9._-]+`.
 */
export function validateRole(role: string): void;

export function workspaceLayerIndices(candidates: Float64Array | number[], n_layers: number): number[];

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_activitywire_free: (a: number, b: number) => void;
    readonly __wbg_composer_free: (a: number, b: number) => void;
    readonly __wbg_fitinputs_free: (a: number, b: number) => void;
    readonly __wbg_geometryprobe_free: (a: number, b: number) => void;
    readonly __wbg_groupedreducedcovarianceaccumulator_free: (a: number, b: number) => void;
    readonly __wbg_headgramkernel_free: (a: number, b: number) => void;
    readonly __wbg_mahalanobiswhitener_free: (a: number, b: number) => void;
    readonly __wbg_manifold_free: (a: number, b: number) => void;
    readonly __wbg_melatoninwire_free: (a: number, b: number) => void;
    readonly __wbg_program_free: (a: number, b: number) => void;
    readonly __wbg_unitgate_free: (a: number, b: number) => void;
    readonly __wbg_whitener_free: (a: number, b: number) => void;
    readonly __wbg_whitenerfactors_free: (a: number, b: number) => void;
    readonly __wbg_whitenerfit_free: (a: number, b: number) => void;
    readonly activitywire_buffers: (a: number) => any;
    readonly activitywire_controlActions: (a: number) => [number, number, number];
    readonly activitywire_decode: (a: number, b: any, c: number) => [number, number, number];
    readonly activitywire_json: (a: number) => [number, number];
    readonly activitywire_mask: (a: number, b: number, c: number) => [number, number, number, number];
    readonly activitywire_numActions: (a: number) => number;
    readonly activitywire_reads: (a: number) => [number, number, number];
    readonly activitywire_replayActions: (a: number) => number;
    readonly activitywire_state: (a: number) => [number, number, number];
    readonly activitywire_stateLen: (a: number) => number;
    readonly activitywire_stateSlot: (a: number) => [number, number];
    readonly affineManifoldPush: (a: number, b: any) => [number, number, number];
    readonly baselinePromptsSha256: (a: any) => [number, number, number, number];
    readonly buildActivityWire: (a: any) => [number, number, number];
    readonly builtinGrammar: (a: number, b: number) => [number, number, number];
    readonly builtinGrammarNames: () => [number, number, number];
    readonly canonicalConceptName: (a: number, b: number, c: number, d: number) => [number, number];
    readonly canonicalizeAtom: (a: number, b: number) => [number, number, number];
    readonly captureRenderSha256: (a: any, b: any) => [number, number, number, number];
    readonly captureSha256: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly captureVersion: () => number;
    readonly composer_addAblate: (a: number, b: any, c: number, d: number) => [number, number];
    readonly composer_addAblation: (a: number, b: number, c: number, d: any, e: number, f: number) => [number, number];
    readonly composer_addManifold: (a: number, b: number, c: number, d: number, e: any, f: number, g: number) => [number, number];
    readonly composer_addPush: (a: number, b: any, c: any, d: number, e: number) => [number, number];
    readonly composer_addUnit: (a: number, b: number, c: number, d: any, e: number, f: number) => [number, number];
    readonly composer_addVector: (a: number, b: number, c: number, d: any, e: number, f: number) => [number, number];
    readonly composer_finish: (a: number) => [number, number, number];
    readonly composer_new: (a: number, b: any, c: number) => [number, number, number];
    readonly constants: () => [number, number, number];
    readonly fitFixtureHash: () => [number, number, number, number];
    readonly fitGeometry: (a: any, b: number, c: number, d: number) => [number, number, number];
    readonly fitMahalanobisWhitener: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly fitinputs_new: () => number;
    readonly fitinputs_setLayerMean: (a: number, b: number, c: number, d: number) => void;
    readonly fitinputs_setNodeSizes: (a: number, b: number, c: number) => void;
    readonly fitinputs_setRows: (a: number, b: number, c: number, d: number) => void;
    readonly fitinputs_setStack: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly formatExpr: (a: any) => [number, number, number, number];
    readonly formatLayerClause: (a: number) => [number, number, number, number];
    readonly formatLayerIndices: (a: number, b: number) => [number, number, number, number];
    readonly geometryprobe_candidate: (a: number, b: number, c: number) => number;
    readonly geometryprobe_candidateLabels: (a: number) => [number, number];
    readonly geometryprobe_gateValue: (a: number, b: any, c: number, d: number) => [number, number, number, number];
    readonly geometryprobe_hasSigma: (a: number) => number;
    readonly geometryprobe_injectNeutral: (a: number) => number;
    readonly geometryprobe_isAffine: (a: number) => number;
    readonly geometryprobe_labelScale: (a: number) => number;
    readonly geometryprobe_layers: (a: number) => [number, number];
    readonly geometryprobe_listed: (a: number) => number;
    readonly geometryprobe_logvolBias: (a: number) => [number, number];
    readonly geometryprobe_name: (a: number) => [number, number];
    readonly geometryprobe_new: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly geometryprobe_read: (a: number, b: any, c: number, d: number) => [number, number, number];
    readonly geometryprobe_tau: (a: number) => [number, number];
    readonly geometryprobe_topN: (a: number) => number;
    readonly groupRowMeans: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number, number];
    readonly groupedreducedcovarianceaccumulator_append: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly groupedreducedcovarianceaccumulator_finalize: (a: number) => [number, number, number, number];
    readonly headgramkernel_entryPoint: (a: number) => [number, number];
    readonly headgramkernel_params: (a: number) => any;
    readonly headgramkernel_source: (a: number) => [number, number];
    readonly headgramkernel_stateLen: (a: number) => number;
    readonly headgramkernel_uniforms: (a: number) => any;
    readonly headgramkernel_workgroups: (a: number) => any;
    readonly layerDepth: (a: number, b: number) => number;
    readonly lensKindWeights: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly lensSWeights: (a: any, b: number, c: number, d: number, e: number, f: number) => [number, number, number, number];
    readonly mahalanobiswhitener_basis: (a: number) => [number, number];
    readonly mahalanobiswhitener_eigenvalues: (a: number) => [number, number];
    readonly mahalanobiswhitener_inverseScales: (a: number) => [number, number];
    readonly mahalanobiswhitener_mean: (a: number) => [number, number];
    readonly mahalanobiswhitener_rank: (a: number) => number;
    readonly mahalanobiswhitener_ridge: (a: number) => number;
    readonly manifold___share: (a: number) => number;
    readonly manifold_coordDim: (a: number) => number;
    readonly manifold_covarianceAccumulator: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly manifold_domain: (a: number) => any;
    readonly manifold_featureSpace: (a: number) => [number, number];
    readonly manifold_fitSigmaField: (a: number, b: any) => [number, number];
    readonly manifold_fromParts: (a: any) => [number, number, number];
    readonly manifold_layer: (a: number, b: number) => [number, number, number];
    readonly manifold_layers: (a: number) => [number, number];
    readonly manifold_name: (a: number) => [number, number];
    readonly manifold_nodeCoords: (a: number) => any;
    readonly manifold_nodeLabels: (a: number) => [number, number];
    readonly manifold_origin: (a: number, b: number) => [number, number];
    readonly manifold_provenance: (a: number) => [number, number, number];
    readonly manifold_share: (a: number, b: number) => [number, number];
    readonly manifold_sigmaLayers: (a: number) => [number, number];
    readonly melatoninwire_actionControls: (a: number) => [number, number];
    readonly melatoninwire_actionLast: (a: number) => [number, number];
    readonly melatoninwire_buffers: (a: number) => any;
    readonly melatoninwire_controlActions: (a: number) => [number, number, number];
    readonly melatoninwire_json: (a: number) => [number, number];
    readonly melatoninwire_mask: (a: number, b: number, c: number) => [number, number, number, number];
    readonly melatoninwire_numActions: (a: number) => number;
    readonly melatoninwire_reads: (a: number) => [number, number, number];
    readonly melatoninwire_state: (a: number) => [number, number, number];
    readonly mergeTerms: (a: number, b: number) => [number, number, number];
    readonly packHeadGram: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly parseExpr: (a: number, b: number, c: number) => [number, number, number];
    readonly parseGateRef: (a: number, b: number) => [number, number, number];
    readonly parseLayerSelector: (a: number, b: number, c: number) => [number, number, number];
    readonly parseUnitRef: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly program_controls: (a: number) => [number, number, number];
    readonly program_dModel: (a: number) => number;
    readonly program_format: (a: number) => number;
    readonly program_frame: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number, number];
    readonly program_fromJson: (a: number, b: number) => [number, number, number];
    readonly program_gateKeys: (a: number) => [number, number];
    readonly program_gateSources: (a: number) => [number, number, number];
    readonly program_isEmpty: (a: number) => number;
    readonly program_layers: (a: number) => [number, number];
    readonly program_melatoninDownNeeded: (a: number) => [number, number, number];
    readonly program_nLayers: (a: number) => number;
    readonly program_packCurved: (a: number, b: number, c: number) => [number, number, number];
    readonly program_reads: (a: number) => [number, number, number];
    readonly program_stateLens: (a: number) => [number, number];
    readonly program_toActivityWire: (a: number, b: any, c: any, d: number) => [number, number, number];
    readonly program_toJson: (a: number) => [number, number, number, number];
    readonly program_toMelatoninWire: (a: number, b: any, c: number) => [number, number, number];
    readonly raiseReads: (a: number, b: number, c: number, d: any) => [number, number, number];
    readonly referencedSelectors: (a: number, b: number) => [number, number, number];
    readonly renderMarkers: (a: any) => [number, number, number];
    readonly renderPrompt: (a: any, b: any) => [number, number, number];
    readonly renderRoleLabel: (a: number, b: number, c: number, d: number) => [number, number];
    readonly resolveBareAtom: (a: number, b: number, c: number) => [number, number, number];
    readonly resolveLayerSelector: (a: any, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly resolveModelLayers: (a: any, b: number) => [number, number, number];
    readonly resolveScopeRole: (a: any) => [number, number, number];
    readonly seatStopStrings: (a: any, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly selectTermLayers: (a: number, b: number, c: any, d: any, e: number) => [number, number, number];
    readonly slug: (a: number, b: number) => [number, number];
    readonly softScale: (a: number, b: number, c: number) => [number, number];
    readonly splitLayerClause: (a: number, b: number) => [number, number, number];
    readonly termLayers: (a: number, b: number, c: any, d: any, e: number, f: any, g: number) => [number, number, number];
    readonly termParts: (a: any) => [number, number, number];
    readonly triggerFires: (a: any, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly typicalScale: (a: number, b: number) => number;
    readonly unitReadingScales: (a: any, b: number) => [number, number, number];
    readonly unitgate_kind: (a: number) => [number, number];
    readonly unitgate_new: (a: number, b: number, c: any, d: number, e: number) => [number, number, number];
    readonly unitgate_scale: (a: number) => [number, number];
    readonly unitgate_value: (a: number, b: any, c: number) => [number, number, number];
    readonly validateGateChannel: (a: number, b: number, c: number, d: number) => [number, number];
    readonly validateRole: (a: number, b: number) => [number, number];
    readonly whitener___share: (a: number) => number;
    readonly whitener_apply: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly whitener_applyInv: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly whitener_dim: (a: number, b: number) => [number, number, number];
    readonly whitener_layers: (a: number) => [number, number];
    readonly whitener_mahalanobisCosine: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number];
    readonly whitener_mean: (a: number, b: number) => [number, number, number, number];
    readonly whitener_ridge: (a: number, b: number) => [number, number, number];
    readonly whitener_whiten: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly whitenerfactors_addLayer: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => void;
    readonly whitenerfactors_finish: (a: number) => [number, number, number];
    readonly whitenerfactors_new: () => number;
    readonly whitenerfit_addLayer: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number];
    readonly whitenerfit_finish: (a: number, b: number, c: number) => [number, number, number];
    readonly whitenerfit_new: () => number;
    readonly workspaceLayerIndices: (a: number, b: number, c: number) => [number, number, number];
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __externref_drop_slice: (a: number, b: number) => void;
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
