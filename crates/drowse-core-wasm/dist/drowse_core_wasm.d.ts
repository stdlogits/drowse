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



export class AffineFisherFit {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    basis(): Float64Array;
    centroidMean(): Float64Array;
    mean(): Float64Array;
    muCoordinates(): Float64Array;
    neutralCrossGram(): Float64Array;
    nodeCoordinates(): Float64Array;
    read(): Float64Array;
    whitenedGram(): Float64Array;
    readonly columns: number;
    readonly components: number;
    readonly explainedVariance: number;
    readonly mahalanobisShare: number;
    readonly nodeCount: number;
}

export class CenteringResult {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    centered(): Float64Array;
    mean(): Float64Array;
    readonly columns: number;
    readonly rows: number;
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

export class GroupedReducedCovarianceAccumulator {
    free(): void;
    [Symbol.dispose](): void;
    append(values: Float32Array | number[], start_row: number, rows: number): void;
    finalize(): Float64Array;
    constructor(columns: number, center: Float64Array | number[], basis: Float64Array | number[], components: number, offsets: Uint32Array | number[]);
    readonly components: number;
    readonly nodeCount: number;
}

export class KnnGraph {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    mask(): Uint8Array;
    neighborDistances(): Float64Array;
    readonly componentCount: number;
    readonly kNn: number;
    readonly nodeCount: number;
}

export class MahalanobisWhitener {
    free(): void;
    [Symbol.dispose](): void;
    basis(): Float64Array;
    eigenvalues(): Float64Array;
    inverseScales(): Float64Array;
    mean(): Float64Array;
    constructor(columns: number, rank: number, mean: Float64Array | number[], basis: Float64Array | number[], eigenvalues: Float64Array | number[], inverse_scales: Float64Array | number[], ridge: number);
    transform(values: Float64Array | number[], rows: number): Float64Array;
    readonly columns: number;
    readonly rank: number;
    readonly ridge: number;
}

/**
 * A fitted manifold, held in wasm memory, with the σ-field stage a curved
 * fit leaves pending when `fitGeometry` had no rows.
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
     * `topology_candidates`, `diagnostics`, `spectral_knobs`.
     */
    readonly provenance: object;
}

export class NormalizedLaplacian {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    degrees(): Float64Array;
    laplacian(): Float64Array;
    mask(): Uint8Array;
    nontrivialEigenvalues(): Float64Array;
    nontrivialEigenvectors(): Float64Array;
    weights(): Float64Array;
    readonly bandwidth: number;
    readonly kNn: number;
    readonly nodeCount: number;
}

export class PcaResult {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    basis(): Float64Array;
    cumulativeVariance(): Float64Array;
    eigenvalues(): Float64Array;
    explainedVariance(): Float64Array;
    mean(): Float64Array;
    scores(): Float64Array;
    readonly columns: number;
    readonly components: number;
    readonly rows: number;
}

export class PeriodicTopology {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    angles(): Float64Array;
    readonly dimensions: number;
    readonly nodeCount: number;
    readonly persistentLoops: number;
    readonly usedFaintCycle: boolean;
}

export class RbfFitPlan {
    free(): void;
    [Symbol.dispose](): void;
    coordinateOffset(): Float64Array;
    coordinateScale(): Float64Array;
    fitAutoSmoothed(values: Float64Array | number[], output_dimensions: number): RbfModel;
    fitSmoothed(values: Float64Array | number[], output_dimensions: number, smoothing: number): RbfModel;
    kernel(): Float64Array;
    lambdas(): Float64Array;
    constructor(input_dimensions: number, node_count: number, nodes: Float64Array | number[], coordinate_offset: Float64Array | number[], coordinate_scale: Float64Array | number[], kernel: Float64Array | number[], kernel_scale: number, lambdas: Float64Array | number[], spectral_basis: Float64Array | number[], residual_ratios: Float64Array | number[], residual_traces: Float64Array | number[]);
    nodes(): Float64Array;
    residualRatios(): Float64Array;
    residualTraces(): Float64Array;
    spectralBasis(): Float64Array;
    readonly inputDimensions: number;
    readonly kernelScale: number;
    readonly nodeCount: number;
}

export class RbfModel {
    free(): void;
    [Symbol.dispose](): void;
    coordinateOffset(): Float64Array;
    coordinateScale(): Float64Array;
    evaluate(queries: Float64Array | number[], rows: number): Float64Array;
    constructor(input_dimensions: number, output_dimensions: number, node_count: number, nodes: Float64Array | number[], coordinate_offset: Float64Array | number[], coordinate_scale: Float64Array | number[], weights: Float64Array | number[], polynomial: Float64Array | number[], lambda: number, effective_degrees_of_freedom: number, gcv: number);
    nodes(): Float64Array;
    polynomial(): Float64Array;
    weights(): Float64Array;
    readonly effectiveDegreesOfFreedom: number;
    readonly gcv: number;
    readonly inputDimensions: number;
    readonly lambda: number;
    readonly nodeCount: number;
    readonly outputDimensions: number;
}

export class RbfOriginFit {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    coordinates(): Float64Array;
    readonly distance: number;
}

export class SigmaFieldFit {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    model(): RbfModel;
    readonly sigmaMax: number;
    readonly sigmaMean: number;
    readonly sigmaMin: number;
}

export class SpectralEmbedding {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    coordinates(): Float64Array;
    eigenvalues(): Float64Array;
    readonly bandwidth: number;
    readonly dimensions: number;
    readonly gapMagnitude: number;
    readonly heuristicDimensions: number;
    readonly kNn: number;
    readonly minDimensions: number | undefined;
    readonly nodeCount: number;
    readonly pinned: boolean;
}

export class TemplateScoreProbabilities {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    meanLogProbabilities(): Float64Array;
    meanProbabilities(): Float64Array;
    sumProbabilities(): Float64Array;
}

export class TopologySelection {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    candidateDimensions(index: number): number | undefined;
    candidateFitMode(index: number): string | undefined;
    candidateName(index: number): string | undefined;
    candidateReason(index: number): string | undefined;
    candidateScore(index: number): number | undefined;
    candidateViable(index: number): boolean | undefined;
    coordinates(): Float64Array;
    diagnosticsCumulativeVariance(): Float64Array;
    diagnosticsEigenvalues(): Float64Array;
    diagnosticsPerComponentVariance(): Float64Array;
    embeddedCoordinates(): Float64Array;
    fitWinnerAutoSmoothed(values: Float64Array | number[], output_dimensions: number): RbfModel;
    winnerPlan(): RbfFitPlan | undefined;
    readonly candidateCount: number;
    readonly diagnosticsBandwidth: number | undefined;
    readonly diagnosticsGapMagnitude: number | undefined;
    readonly diagnosticsHeuristicDimensions: number | undefined;
    readonly diagnosticsKNn: number | undefined;
    readonly diagnosticsKind: string;
    readonly diagnosticsMinDimensions: number | undefined;
    readonly diagnosticsPickedDimensions: number;
    readonly diagnosticsPinned: boolean | undefined;
    readonly diagnosticsThreshold: number | undefined;
    readonly fitMode: string;
    readonly hasWinnerPlan: boolean;
    readonly intrinsicDimensions: number;
    readonly periodicDimensions: number;
    readonly persistentLoops: number;
    readonly usedFaintCycle: boolean;
    readonly winnerName: string;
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

export function applyCentering(values: Float64Array | number[], rows: number, columns: number, mean: Float64Array | number[]): Float64Array;

export function buildKnnGraph(distances: Float64Array | number[], node_count: number, k_nn: number): KnnGraph;

export function buildNormalizedLaplacian(gram: Float64Array | number[], node_count: number, k_nn?: number | null, bandwidth?: number | null): NormalizedLaplacian;

export function canonicalConceptName(concept: string, baseline?: string | null): string;

/**
 * `[canonical, variant]` of a concept reference.
 */
export function canonicalizeAtom(raw: string): [string, string];

/**
 * The grammar's constants, by their Python names.
 */
export function constants(): Constants;

export function deriveSpectralEmbedding(gram: Float64Array | number[], node_count: number, max_dimensions: number, min_dimensions?: number | null, k_nn?: number | null, bandwidth?: number | null): SpectralEmbedding;

export function detectPeriodicTopology(gram: Float64Array | number[], node_count: number, max_dimensions: number, k_nn: number | null | undefined, bandwidth: number | null | undefined, persistence_fraction: number): PeriodicTopology | undefined;

export function euclideanAblateRows(values: Float64Array | number[], rows: number, mean: Float64Array | number[], basis: Float64Array | number[], components: number, coefficients: Float64Array | number[]): Float64Array;

export function euclideanPairwiseDistances(values: Float64Array | number[], rows: number, columns: number): Float64Array;

export function euclideanPearsonCorrelations(values: Float64Array | number[], rows: number, columns: number): Float64Array;

export function euclideanProjectRows(values: Float64Array | number[], rows: number, mean: Float64Array | number[], basis: Float64Array | number[], components: number): Float64Array;

export function fitAffineFisher(centroids: Float64Array | number[], node_count: number, columns: number, whitener: MahalanobisWhitener, max_components: number, orient_to: number): AffineFisherFit;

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

export function fitNeutralCentering(values: Float64Array | number[], rows: number, columns: number): CenteringResult;

export function fitPca(values: Float64Array | number[], rows: number, columns: number, max_components: number, variance_threshold: number): PcaResult;

export function fitRbfAutoSmoothed(nodes: Float64Array | number[], node_count: number, input_dimensions: number, values: Float64Array | number[], output_dimensions: number): RbfModel;

export function fitRbfSmoothed(nodes: Float64Array | number[], node_count: number, input_dimensions: number, values: Float64Array | number[], output_dimensions: number, smoothing: number): RbfModel;

export function fitSigmaFieldAutoSmoothed(surface: RbfModel, covariances: Float64Array | number[], coordinates: Float64Array | number[], embedded_coordinates: Float64Array | number[], intrinsic_dimensions: number, periodic_dimensions: number, floor_fraction: number, plan?: RbfFitPlan | null): SigmaFieldFit;

export function fitSigmaFieldSmoothed(surface: RbfModel, covariances: Float64Array | number[], coordinates: Float64Array | number[], embedded_coordinates: Float64Array | number[], intrinsic_dimensions: number, periodic_dimensions: number, smoothing: number, floor_fraction: number, plan?: RbfFitPlan | null): SigmaFieldFit;

/**
 * The canonical text of a steering IR.
 */
export function formatExpr(steering: Steering): string;

/**
 * The canonical `{…}` clause of a scope (`""` for `null`).
 */
export function formatLayerClause(scope: LayerScope): string;

export function formatLayerIndices(indices: Float64Array | number[]): string;

export function groupRowMeans(values: Float64Array | number[], rows: number, columns: number, offsets: Uint32Array | number[]): Float64Array;

export function invertRbfOrigin(surface: RbfModel, coordinates: Float64Array | number[], embedded_coordinates: Float64Array | number[], intrinsic_dimensions: number, periodic_dimensions: number, max_iterations: number, restart_count: number, damping: number): RbfOriginFit;

export function manifoldPosition(mean: Float64Array | number[], basis: Float64Array | number[], components: number, coordinates: Float64Array | number[]): Float64Array;

/**
 * The offline merge subset: `{namespace, name, variant, coeff}` per term.
 */
export function mergeTerms(expression: string): MergeTerm[];

export function normalizeTemplateScores(sum_log_probabilities: Float64Array | number[], token_counts: Uint32Array | number[]): TemplateScoreProbabilities;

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

export function prepareRbfFitPlan(nodes: Float64Array | number[], node_count: number, input_dimensions: number): RbfFitPlan;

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

export function selectTopologyFromTargets(consensus_gram: Float64Array | number[], node_count: number, targets: Float64Array | number[], target_offsets: Uint32Array | number[], max_dimensions: number, variance_threshold: number, requested_fit_mode: string, min_dimensions: number | null | undefined, k_nn: number | null | undefined, bandwidth: number | null | undefined, persistence_fraction: number, smoothing?: number | null): TopologySelection;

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
    readonly __wbg_affinefisherfit_free: (a: number, b: number) => void;
    readonly __wbg_centeringresult_free: (a: number, b: number) => void;
    readonly __wbg_fitinputs_free: (a: number, b: number) => void;
    readonly __wbg_groupedreducedcovarianceaccumulator_free: (a: number, b: number) => void;
    readonly __wbg_knngraph_free: (a: number, b: number) => void;
    readonly __wbg_mahalanobiswhitener_free: (a: number, b: number) => void;
    readonly __wbg_manifold_free: (a: number, b: number) => void;
    readonly __wbg_normalizedlaplacian_free: (a: number, b: number) => void;
    readonly __wbg_pcaresult_free: (a: number, b: number) => void;
    readonly __wbg_periodictopology_free: (a: number, b: number) => void;
    readonly __wbg_rbffitplan_free: (a: number, b: number) => void;
    readonly __wbg_rbfmodel_free: (a: number, b: number) => void;
    readonly __wbg_rbforiginfit_free: (a: number, b: number) => void;
    readonly __wbg_sigmafieldfit_free: (a: number, b: number) => void;
    readonly __wbg_spectralembedding_free: (a: number, b: number) => void;
    readonly __wbg_templatescoreprobabilities_free: (a: number, b: number) => void;
    readonly __wbg_topologyselection_free: (a: number, b: number) => void;
    readonly __wbg_whitener_free: (a: number, b: number) => void;
    readonly __wbg_whitenerfactors_free: (a: number, b: number) => void;
    readonly __wbg_whitenerfit_free: (a: number, b: number) => void;
    readonly affinefisherfit_basis: (a: number) => [number, number];
    readonly affinefisherfit_centroidMean: (a: number) => [number, number];
    readonly affinefisherfit_columns: (a: number) => number;
    readonly affinefisherfit_components: (a: number) => number;
    readonly affinefisherfit_explainedVariance: (a: number) => number;
    readonly affinefisherfit_mahalanobisShare: (a: number) => number;
    readonly affinefisherfit_mean: (a: number) => [number, number];
    readonly affinefisherfit_muCoordinates: (a: number) => [number, number];
    readonly affinefisherfit_neutralCrossGram: (a: number) => [number, number];
    readonly affinefisherfit_nodeCoordinates: (a: number) => [number, number];
    readonly affinefisherfit_nodeCount: (a: number) => number;
    readonly affinefisherfit_read: (a: number) => [number, number];
    readonly affinefisherfit_whitenedGram: (a: number) => [number, number];
    readonly applyCentering: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number, number];
    readonly buildKnnGraph: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly buildNormalizedLaplacian: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number];
    readonly canonicalConceptName: (a: number, b: number, c: number, d: number) => [number, number];
    readonly canonicalizeAtom: (a: number, b: number) => [number, number, number];
    readonly centeringresult_centered: (a: number) => [number, number];
    readonly centeringresult_columns: (a: number) => number;
    readonly centeringresult_mean: (a: number) => [number, number];
    readonly centeringresult_rows: (a: number) => number;
    readonly constants: () => [number, number, number];
    readonly deriveSpectralEmbedding: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number];
    readonly detectPeriodicTopology: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number];
    readonly euclideanAblateRows: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => [number, number, number, number];
    readonly euclideanPairwiseDistances: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly euclideanPearsonCorrelations: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly euclideanProjectRows: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number, number];
    readonly fitAffineFisher: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number];
    readonly fitFixtureHash: () => [number, number, number, number];
    readonly fitGeometry: (a: any, b: number, c: number, d: number) => [number, number, number];
    readonly fitMahalanobisWhitener: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly fitNeutralCentering: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly fitPca: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number];
    readonly fitRbfAutoSmoothed: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number];
    readonly fitRbfSmoothed: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number];
    readonly fitSigmaFieldAutoSmoothed: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number, number];
    readonly fitSigmaFieldSmoothed: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => [number, number, number];
    readonly fitinputs_new: () => number;
    readonly fitinputs_setLayerMean: (a: number, b: number, c: number, d: number) => void;
    readonly fitinputs_setNodeSizes: (a: number, b: number, c: number) => void;
    readonly fitinputs_setRows: (a: number, b: number, c: number, d: number) => void;
    readonly fitinputs_setStack: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly formatExpr: (a: any) => [number, number, number, number];
    readonly formatLayerClause: (a: number) => [number, number, number, number];
    readonly formatLayerIndices: (a: number, b: number) => [number, number, number, number];
    readonly groupRowMeans: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number, number];
    readonly groupedreducedcovarianceaccumulator_append: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly groupedreducedcovarianceaccumulator_components: (a: number) => number;
    readonly groupedreducedcovarianceaccumulator_finalize: (a: number) => [number, number, number, number];
    readonly groupedreducedcovarianceaccumulator_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number];
    readonly groupedreducedcovarianceaccumulator_nodeCount: (a: number) => number;
    readonly invertRbfOrigin: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => [number, number, number];
    readonly knngraph_componentCount: (a: number) => number;
    readonly knngraph_kNn: (a: number) => number;
    readonly knngraph_mask: (a: number) => [number, number];
    readonly knngraph_neighborDistances: (a: number) => [number, number];
    readonly knngraph_nodeCount: (a: number) => number;
    readonly mahalanobiswhitener_basis: (a: number) => [number, number];
    readonly mahalanobiswhitener_columns: (a: number) => number;
    readonly mahalanobiswhitener_eigenvalues: (a: number) => [number, number];
    readonly mahalanobiswhitener_inverseScales: (a: number) => [number, number];
    readonly mahalanobiswhitener_mean: (a: number) => [number, number];
    readonly mahalanobiswhitener_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => number;
    readonly mahalanobiswhitener_rank: (a: number) => number;
    readonly mahalanobiswhitener_ridge: (a: number) => number;
    readonly mahalanobiswhitener_transform: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly manifoldPosition: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number, number];
    readonly manifold_coordDim: (a: number) => number;
    readonly manifold_covarianceAccumulator: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly manifold_domain: (a: number) => any;
    readonly manifold_featureSpace: (a: number) => [number, number];
    readonly manifold_fitSigmaField: (a: number, b: any) => [number, number];
    readonly manifold_layer: (a: number, b: number) => [number, number, number];
    readonly manifold_layers: (a: number) => [number, number];
    readonly manifold_name: (a: number) => [number, number];
    readonly manifold_nodeCoords: (a: number) => any;
    readonly manifold_nodeLabels: (a: number) => [number, number];
    readonly manifold_origin: (a: number, b: number) => [number, number];
    readonly manifold_provenance: (a: number) => [number, number, number];
    readonly manifold_share: (a: number, b: number) => [number, number];
    readonly manifold_sigmaLayers: (a: number) => [number, number];
    readonly mergeTerms: (a: number, b: number) => [number, number, number];
    readonly normalizeTemplateScores: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly normalizedlaplacian_bandwidth: (a: number) => number;
    readonly normalizedlaplacian_degrees: (a: number) => [number, number];
    readonly normalizedlaplacian_kNn: (a: number) => number;
    readonly normalizedlaplacian_laplacian: (a: number) => [number, number];
    readonly normalizedlaplacian_mask: (a: number) => [number, number];
    readonly normalizedlaplacian_nodeCount: (a: number) => number;
    readonly normalizedlaplacian_nontrivialEigenvalues: (a: number) => [number, number];
    readonly normalizedlaplacian_nontrivialEigenvectors: (a: number) => [number, number];
    readonly normalizedlaplacian_weights: (a: number) => [number, number];
    readonly parseExpr: (a: number, b: number, c: number) => [number, number, number];
    readonly parseLayerSelector: (a: number, b: number, c: number) => [number, number, number];
    readonly parseUnitRef: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly pcaresult_basis: (a: number) => [number, number];
    readonly pcaresult_columns: (a: number) => number;
    readonly pcaresult_components: (a: number) => number;
    readonly pcaresult_cumulativeVariance: (a: number) => [number, number];
    readonly pcaresult_eigenvalues: (a: number) => [number, number];
    readonly pcaresult_explainedVariance: (a: number) => [number, number];
    readonly pcaresult_mean: (a: number) => [number, number];
    readonly pcaresult_rows: (a: number) => number;
    readonly pcaresult_scores: (a: number) => [number, number];
    readonly periodictopology_angles: (a: number) => [number, number];
    readonly periodictopology_dimensions: (a: number) => number;
    readonly periodictopology_nodeCount: (a: number) => number;
    readonly periodictopology_persistentLoops: (a: number) => number;
    readonly periodictopology_usedFaintCycle: (a: number) => number;
    readonly prepareRbfFitPlan: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly rbffitplan_coordinateOffset: (a: number) => [number, number];
    readonly rbffitplan_coordinateScale: (a: number) => [number, number];
    readonly rbffitplan_fitAutoSmoothed: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly rbffitplan_fitSmoothed: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly rbffitplan_inputDimensions: (a: number) => number;
    readonly rbffitplan_kernel: (a: number) => [number, number];
    readonly rbffitplan_kernelScale: (a: number) => number;
    readonly rbffitplan_lambdas: (a: number) => [number, number];
    readonly rbffitplan_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number, p: number, q: number, r: number, s: number) => [number, number, number];
    readonly rbffitplan_nodeCount: (a: number) => number;
    readonly rbffitplan_nodes: (a: number) => [number, number];
    readonly rbffitplan_residualRatios: (a: number) => [number, number];
    readonly rbffitplan_residualTraces: (a: number) => [number, number];
    readonly rbffitplan_spectralBasis: (a: number) => [number, number];
    readonly rbfmodel_coordinateOffset: (a: number) => [number, number];
    readonly rbfmodel_coordinateScale: (a: number) => [number, number];
    readonly rbfmodel_effectiveDegreesOfFreedom: (a: number) => number;
    readonly rbfmodel_evaluate: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly rbfmodel_gcv: (a: number) => number;
    readonly rbfmodel_inputDimensions: (a: number) => number;
    readonly rbfmodel_lambda: (a: number) => number;
    readonly rbfmodel_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number, p: number) => [number, number, number];
    readonly rbfmodel_nodeCount: (a: number) => number;
    readonly rbfmodel_nodes: (a: number) => [number, number];
    readonly rbfmodel_outputDimensions: (a: number) => number;
    readonly rbfmodel_polynomial: (a: number) => [number, number];
    readonly rbfmodel_weights: (a: number) => [number, number];
    readonly rbforiginfit_coordinates: (a: number) => [number, number];
    readonly rbforiginfit_distance: (a: number) => number;
    readonly referencedSelectors: (a: number, b: number) => [number, number, number];
    readonly resolveBareAtom: (a: number, b: number, c: number) => [number, number, number];
    readonly resolveLayerSelector: (a: any, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly resolveModelLayers: (a: any, b: number) => [number, number, number];
    readonly selectTopologyFromTargets: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number, p: number, q: number, r: number) => [number, number, number];
    readonly sigmafieldfit_model: (a: number) => number;
    readonly sigmafieldfit_sigmaMax: (a: number) => number;
    readonly sigmafieldfit_sigmaMean: (a: number) => number;
    readonly sigmafieldfit_sigmaMin: (a: number) => number;
    readonly slug: (a: number, b: number) => [number, number];
    readonly spectralembedding_bandwidth: (a: number) => number;
    readonly spectralembedding_coordinates: (a: number) => [number, number];
    readonly spectralembedding_dimensions: (a: number) => number;
    readonly spectralembedding_eigenvalues: (a: number) => [number, number];
    readonly spectralembedding_gapMagnitude: (a: number) => number;
    readonly spectralembedding_heuristicDimensions: (a: number) => number;
    readonly spectralembedding_kNn: (a: number) => number;
    readonly spectralembedding_minDimensions: (a: number) => number;
    readonly spectralembedding_nodeCount: (a: number) => number;
    readonly spectralembedding_pinned: (a: number) => number;
    readonly splitLayerClause: (a: number, b: number) => [number, number, number];
    readonly templatescoreprobabilities_meanLogProbabilities: (a: number) => [number, number];
    readonly templatescoreprobabilities_meanProbabilities: (a: number) => [number, number];
    readonly templatescoreprobabilities_sumProbabilities: (a: number) => [number, number];
    readonly termParts: (a: any) => [number, number, number];
    readonly topologyselection_candidateCount: (a: number) => number;
    readonly topologyselection_candidateDimensions: (a: number, b: number) => number;
    readonly topologyselection_candidateFitMode: (a: number, b: number) => [number, number];
    readonly topologyselection_candidateName: (a: number, b: number) => [number, number];
    readonly topologyselection_candidateReason: (a: number, b: number) => [number, number];
    readonly topologyselection_candidateScore: (a: number, b: number) => [number, number];
    readonly topologyselection_candidateViable: (a: number, b: number) => number;
    readonly topologyselection_coordinates: (a: number) => [number, number];
    readonly topologyselection_diagnosticsBandwidth: (a: number) => [number, number];
    readonly topologyselection_diagnosticsCumulativeVariance: (a: number) => [number, number];
    readonly topologyselection_diagnosticsEigenvalues: (a: number) => [number, number];
    readonly topologyselection_diagnosticsGapMagnitude: (a: number) => [number, number];
    readonly topologyselection_diagnosticsHeuristicDimensions: (a: number) => number;
    readonly topologyselection_diagnosticsKNn: (a: number) => number;
    readonly topologyselection_diagnosticsKind: (a: number) => [number, number];
    readonly topologyselection_diagnosticsMinDimensions: (a: number) => number;
    readonly topologyselection_diagnosticsPerComponentVariance: (a: number) => [number, number];
    readonly topologyselection_diagnosticsPickedDimensions: (a: number) => number;
    readonly topologyselection_diagnosticsPinned: (a: number) => number;
    readonly topologyselection_diagnosticsThreshold: (a: number) => [number, number];
    readonly topologyselection_embeddedCoordinates: (a: number) => [number, number];
    readonly topologyselection_fitMode: (a: number) => [number, number];
    readonly topologyselection_fitWinnerAutoSmoothed: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly topologyselection_hasWinnerPlan: (a: number) => number;
    readonly topologyselection_intrinsicDimensions: (a: number) => number;
    readonly topologyselection_periodicDimensions: (a: number) => number;
    readonly topologyselection_persistentLoops: (a: number) => number;
    readonly topologyselection_usedFaintCycle: (a: number) => number;
    readonly topologyselection_winnerName: (a: number) => [number, number];
    readonly topologyselection_winnerPlan: (a: number) => number;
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
