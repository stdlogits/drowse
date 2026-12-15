/* @ts-self-types="./drowse_core_wasm.d.ts" */

export class AffineFisherFit {
    static __wrap(ptr) {
        const obj = Object.create(AffineFisherFit.prototype);
        obj.__wbg_ptr = ptr;
        AffineFisherFitFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        AffineFisherFitFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_affinefisherfit_free(ptr, 0);
    }
    /**
     * @returns {Float64Array}
     */
    basis() {
        const ret = wasm.affinefisherfit_basis(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    centroidMean() {
        const ret = wasm.affinefisherfit_centroidMean(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get columns() {
        const ret = wasm.affinefisherfit_columns(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get components() {
        const ret = wasm.affinefisherfit_components(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get explainedVariance() {
        const ret = wasm.affinefisherfit_explainedVariance(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get mahalanobisShare() {
        const ret = wasm.affinefisherfit_mahalanobisShare(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {Float64Array}
     */
    mean() {
        const ret = wasm.affinefisherfit_mean(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    muCoordinates() {
        const ret = wasm.affinefisherfit_muCoordinates(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    neutralCrossGram() {
        const ret = wasm.affinefisherfit_neutralCrossGram(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    nodeCoordinates() {
        const ret = wasm.affinefisherfit_nodeCoordinates(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get nodeCount() {
        const ret = wasm.affinefisherfit_nodeCount(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Float64Array}
     */
    read() {
        const ret = wasm.affinefisherfit_read(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    whitenedGram() {
        const ret = wasm.affinefisherfit_whitenedGram(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
}
if (Symbol.dispose) AffineFisherFit.prototype[Symbol.dispose] = AffineFisherFit.prototype.free;

export class CenteringResult {
    static __wrap(ptr) {
        const obj = Object.create(CenteringResult.prototype);
        obj.__wbg_ptr = ptr;
        CenteringResultFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        CenteringResultFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_centeringresult_free(ptr, 0);
    }
    /**
     * @returns {Float64Array}
     */
    centered() {
        const ret = wasm.centeringresult_centered(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get columns() {
        const ret = wasm.centeringresult_columns(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Float64Array}
     */
    mean() {
        const ret = wasm.centeringresult_mean(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get rows() {
        const ret = wasm.centeringresult_rows(this.__wbg_ptr);
        return ret >>> 0;
    }
}
if (Symbol.dispose) CenteringResult.prototype[Symbol.dispose] = CenteringResult.prototype.free;

/**
 * The arrays a geometry fit reads, gathered before `fitGeometry` consumes them.
 */
export class FitInputs {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        FitInputsFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_fitinputs_free(ptr, 0);
    }
    constructor() {
        const ret = wasm.fitinputs_new();
        this.__wbg_ptr = ret;
        FitInputsFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * One layer's neutral mean (DLS reads it; curved fits anchor on it).
     * @param {number} layer
     * @param {Float32Array | number[]} mean
     */
    setLayerMean(layer, mean) {
        const val2 = +layer;
        const ptr0 = passArrayF32ToWasm0(mean, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.fitinputs_setLayerMean(this.__wbg_ptr, val2, ptr0, len0);
    }
    /**
     * Rows per node for the σ-field, in node order.
     * @param {Uint32Array | number[]} sizes
     */
    setNodeSizes(sizes) {
        const ptr0 = passArray32ToWasm0(sizes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.fitinputs_setNodeSizes(this.__wbg_ptr, ptr0, len0);
    }
    /**
     * One layer's σ-field rows: every node's rows stacked in node order
     * (`Σ nodeSizes × D`). A curved fit without rows has no σ-field.
     * @param {number} layer
     * @param {Float32Array | number[]} rows
     */
    setRows(layer, rows) {
        const val2 = +layer;
        const ptr0 = passArrayF32ToWasm0(rows, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.fitinputs_setRows(this.__wbg_ptr, val2, ptr0, len0);
    }
    /**
     * One layer's node centroids (`nodes × D`, row-major, node order).
     * @param {number} layer
     * @param {Float32Array | number[]} centroids
     * @param {number} nodes
     */
    setStack(layer, centroids, nodes) {
        const val2 = +layer;
        const val3 = +nodes;
        const ptr0 = passArrayF32ToWasm0(centroids, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.fitinputs_setStack(this.__wbg_ptr, val2, ptr0, len0, val3);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
}
if (Symbol.dispose) FitInputs.prototype[Symbol.dispose] = FitInputs.prototype.free;

export class GroupedReducedCovarianceAccumulator {
    static __wrap(ptr) {
        const obj = Object.create(GroupedReducedCovarianceAccumulator.prototype);
        obj.__wbg_ptr = ptr;
        GroupedReducedCovarianceAccumulatorFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        GroupedReducedCovarianceAccumulatorFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_groupedreducedcovarianceaccumulator_free(ptr, 0);
    }
    /**
     * @param {Float32Array | number[]} values
     * @param {number} start_row
     * @param {number} rows
     */
    append(values, start_row, rows) {
        const val2 = +start_row;
        const val3 = +rows;
        const ptr0 = passArrayF32ToWasm0(values, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.groupedreducedcovarianceaccumulator_append(this.__wbg_ptr, ptr0, len0, val2, val3);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * @returns {number}
     */
    get components() {
        const ret = wasm.groupedreducedcovarianceaccumulator_components(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Float64Array}
     */
    finalize() {
        const ret = wasm.groupedreducedcovarianceaccumulator_finalize(this.__wbg_ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @param {number} columns
     * @param {Float64Array | number[]} center
     * @param {Float64Array | number[]} basis
     * @param {number} components
     * @param {Uint32Array | number[]} offsets
     */
    constructor(columns, center, basis, components, offsets) {
        const val4 = +columns;
        const val5 = +components;
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passArrayF64ToWasm0(center, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF64ToWasm0(basis, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray32ToWasm0(offsets, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
            throw e;
        }
        const ret = wasm.groupedreducedcovarianceaccumulator_new(val4, ptr0, len0, ptr1, len1, val5, ptr2, len2);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        GroupedReducedCovarianceAccumulatorFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @returns {number}
     */
    get nodeCount() {
        const ret = wasm.groupedreducedcovarianceaccumulator_nodeCount(this.__wbg_ptr);
        return ret >>> 0;
    }
}
if (Symbol.dispose) GroupedReducedCovarianceAccumulator.prototype[Symbol.dispose] = GroupedReducedCovarianceAccumulator.prototype.free;

export class KnnGraph {
    static __wrap(ptr) {
        const obj = Object.create(KnnGraph.prototype);
        obj.__wbg_ptr = ptr;
        KnnGraphFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        KnnGraphFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_knngraph_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    get componentCount() {
        const ret = wasm.knngraph_componentCount(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get kNn() {
        const ret = wasm.knngraph_kNn(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Uint8Array}
     */
    mask() {
        const ret = wasm.knngraph_mask(this.__wbg_ptr);
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    neighborDistances() {
        const ret = wasm.knngraph_neighborDistances(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get nodeCount() {
        const ret = wasm.knngraph_nodeCount(this.__wbg_ptr);
        return ret >>> 0;
    }
}
if (Symbol.dispose) KnnGraph.prototype[Symbol.dispose] = KnnGraph.prototype.free;

export class MahalanobisWhitener {
    static __wrap(ptr) {
        const obj = Object.create(MahalanobisWhitener.prototype);
        obj.__wbg_ptr = ptr;
        MahalanobisWhitenerFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        MahalanobisWhitenerFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_mahalanobiswhitener_free(ptr, 0);
    }
    /**
     * @returns {Float64Array}
     */
    basis() {
        const ret = wasm.mahalanobiswhitener_basis(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get columns() {
        const ret = wasm.mahalanobiswhitener_columns(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Float64Array}
     */
    eigenvalues() {
        const ret = wasm.mahalanobiswhitener_eigenvalues(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    inverseScales() {
        const ret = wasm.mahalanobiswhitener_inverseScales(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    mean() {
        const ret = wasm.mahalanobiswhitener_mean(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @param {number} columns
     * @param {number} rank
     * @param {Float64Array | number[]} mean
     * @param {Float64Array | number[]} basis
     * @param {Float64Array | number[]} eigenvalues
     * @param {Float64Array | number[]} inverse_scales
     * @param {number} ridge
     */
    constructor(columns, rank, mean, basis, eigenvalues, inverse_scales, ridge) {
        const val5 = +columns;
        const val6 = +rank;
        const val7 = +ridge;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3;
        try {
            ptr0 = passArrayF64ToWasm0(mean, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF64ToWasm0(basis, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArrayF64ToWasm0(eigenvalues, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArrayF64ToWasm0(inverse_scales, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 8, 8); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 8, 8); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
            throw e;
        }
        const ret = wasm.mahalanobiswhitener_new(val5, val6, ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, val7);
        this.__wbg_ptr = ret;
        MahalanobisWhitenerFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @returns {number}
     */
    get rank() {
        const ret = wasm.mahalanobiswhitener_rank(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get ridge() {
        const ret = wasm.mahalanobiswhitener_ridge(this.__wbg_ptr);
        return ret;
    }
    /**
     * @param {Float64Array | number[]} values
     * @param {number} rows
     * @returns {Float64Array}
     */
    transform(values, rows) {
        const val2 = +rows;
        const ptr0 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.mahalanobiswhitener_transform(this.__wbg_ptr, ptr0, len0, val2);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v3 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v3;
    }
}
if (Symbol.dispose) MahalanobisWhitener.prototype[Symbol.dispose] = MahalanobisWhitener.prototype.free;

/**
 * A fitted manifold, held in wasm memory, with the σ-field stage a curved
 * fit leaves pending when `fitGeometry` had no rows.
 */
export class Manifold {
    static __wrap(ptr) {
        const obj = Object.create(Manifold.prototype);
        obj.__wbg_ptr = ptr;
        ManifoldFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ManifoldFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_manifold_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    get coordDim() {
        const ret = wasm.manifold_coordDim(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * The accumulator of one fitted layer's per-node reduced covariances,
     * for its rows grouped node by node (`nodeSizes`, in node order): append
     * the layer's rows in order (`append(rows, startRow, count)`), then pass
     * its `finalize()` to `fitSigmaField`. The rows path in drowse-core
     * builds the same one.
     * @param {number} layer
     * @param {Uint32Array | number[]} node_sizes
     * @returns {GroupedReducedCovarianceAccumulator}
     */
    covarianceAccumulator(layer, node_sizes) {
        const val2 = +layer;
        const ptr0 = passArray32ToWasm0(node_sizes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.manifold_covarianceAccumulator(this.__wbg_ptr, val2, ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return GroupedReducedCovarianceAccumulator.__wrap(ret[0]);
    }
    /**
     * The domain spec, as `manifold.json` stores it.
     * @returns {object}
     */
    get domain() {
        const ret = wasm.manifold_domain(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {string}
     */
    get featureSpace() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.manifold_featureSpace(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * The σ-field stage from every pending layer's finalized covariances
     * (`Map<layer, Float64Array>`, `nodes × R × R`). Runs once.
     * @param {Map<number, Float64Array>} covariances
     */
    fitSigmaField(covariances) {
        const ret = wasm.manifold_fitSigmaField(this.__wbg_ptr, covariances);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * One layer's stored arrays.
     * @param {number} layer
     * @returns {ManifoldLayer}
     */
    layer(layer) {
        const ret = wasm.manifold_layer(this.__wbg_ptr, layer);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * The fitted layers, ascending.
     * @returns {Uint32Array}
     */
    layers() {
        const ret = wasm.manifold_layers(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * @returns {string}
     */
    get name() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.manifold_name(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Authoring coordinates, `nodeCount × coordDim`.
     * @returns {Float32Array}
     */
    nodeCoords() {
        const ret = wasm.manifold_nodeCoords(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {string[]}
     */
    get nodeLabels() {
        const ret = wasm.manifold_nodeLabels(this.__wbg_ptr);
        var v1 = getArrayJsValueFromWasm0(ret[0], ret[1]);
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * A curved layer's neutral foot in authoring coordinates.
     * @param {number} layer
     * @returns {Float32Array | undefined}
     */
    origin(layer) {
        const ret = wasm.manifold_origin(this.__wbg_ptr, layer);
        let v1;
        if (ret[0] !== 0) {
            v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
            wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        }
        return v1;
    }
    /**
     * The fit's provenance: `effective_fit_mode`, `node_spread`,
     * `rbf_smoothing`, `sigma_field`, `topology_winner`,
     * `topology_candidates`, `diagnostics`, `spectral_knobs`.
     * @returns {object}
     */
    get provenance() {
        const ret = wasm.manifold_provenance(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * The layer's Mahalanobis share of node variance.
     * @param {number} layer
     * @returns {number | undefined}
     */
    share(layer) {
        const ret = wasm.manifold_share(this.__wbg_ptr, layer);
        return ret[0] === 0 ? undefined : ret[1];
    }
    /**
     * The layers whose σ-field is pending, ascending: a curved fit run
     * without rows. Empty once [`fitSigmaField`](Self::fit_sigma_field)
     * has run, and for flat and monopolar fits.
     * @returns {Uint32Array}
     */
    sigmaLayers() {
        const ret = wasm.manifold_sigmaLayers(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
}
if (Symbol.dispose) Manifold.prototype[Symbol.dispose] = Manifold.prototype.free;

export class NormalizedLaplacian {
    static __wrap(ptr) {
        const obj = Object.create(NormalizedLaplacian.prototype);
        obj.__wbg_ptr = ptr;
        NormalizedLaplacianFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        NormalizedLaplacianFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_normalizedlaplacian_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    get bandwidth() {
        const ret = wasm.normalizedlaplacian_bandwidth(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {Float64Array}
     */
    degrees() {
        const ret = wasm.normalizedlaplacian_degrees(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get kNn() {
        const ret = wasm.normalizedlaplacian_kNn(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Float64Array}
     */
    laplacian() {
        const ret = wasm.normalizedlaplacian_laplacian(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Uint8Array}
     */
    mask() {
        const ret = wasm.normalizedlaplacian_mask(this.__wbg_ptr);
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * @returns {number}
     */
    get nodeCount() {
        const ret = wasm.normalizedlaplacian_nodeCount(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Float64Array}
     */
    nontrivialEigenvalues() {
        const ret = wasm.normalizedlaplacian_nontrivialEigenvalues(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    nontrivialEigenvectors() {
        const ret = wasm.normalizedlaplacian_nontrivialEigenvectors(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    weights() {
        const ret = wasm.normalizedlaplacian_weights(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
}
if (Symbol.dispose) NormalizedLaplacian.prototype[Symbol.dispose] = NormalizedLaplacian.prototype.free;

export class PcaResult {
    static __wrap(ptr) {
        const obj = Object.create(PcaResult.prototype);
        obj.__wbg_ptr = ptr;
        PcaResultFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        PcaResultFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_pcaresult_free(ptr, 0);
    }
    /**
     * @returns {Float64Array}
     */
    basis() {
        const ret = wasm.pcaresult_basis(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get columns() {
        const ret = wasm.pcaresult_columns(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get components() {
        const ret = wasm.pcaresult_components(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Float64Array}
     */
    cumulativeVariance() {
        const ret = wasm.pcaresult_cumulativeVariance(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    eigenvalues() {
        const ret = wasm.pcaresult_eigenvalues(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    explainedVariance() {
        const ret = wasm.pcaresult_explainedVariance(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    mean() {
        const ret = wasm.pcaresult_mean(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get rows() {
        const ret = wasm.pcaresult_rows(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Float64Array}
     */
    scores() {
        const ret = wasm.pcaresult_scores(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
}
if (Symbol.dispose) PcaResult.prototype[Symbol.dispose] = PcaResult.prototype.free;

export class PeriodicTopology {
    static __wrap(ptr) {
        const obj = Object.create(PeriodicTopology.prototype);
        obj.__wbg_ptr = ptr;
        PeriodicTopologyFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        PeriodicTopologyFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_periodictopology_free(ptr, 0);
    }
    /**
     * @returns {Float64Array}
     */
    angles() {
        const ret = wasm.periodictopology_angles(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get dimensions() {
        const ret = wasm.periodictopology_dimensions(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get nodeCount() {
        const ret = wasm.periodictopology_nodeCount(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get persistentLoops() {
        const ret = wasm.periodictopology_persistentLoops(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {boolean}
     */
    get usedFaintCycle() {
        const ret = wasm.periodictopology_usedFaintCycle(this.__wbg_ptr);
        return ret !== 0;
    }
}
if (Symbol.dispose) PeriodicTopology.prototype[Symbol.dispose] = PeriodicTopology.prototype.free;

export class RbfFitPlan {
    static __wrap(ptr) {
        const obj = Object.create(RbfFitPlan.prototype);
        obj.__wbg_ptr = ptr;
        RbfFitPlanFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        RbfFitPlanFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_rbffitplan_free(ptr, 0);
    }
    /**
     * @returns {Float64Array}
     */
    coordinateOffset() {
        const ret = wasm.rbffitplan_coordinateOffset(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    coordinateScale() {
        const ret = wasm.rbffitplan_coordinateScale(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @param {Float64Array | number[]} values
     * @param {number} output_dimensions
     * @returns {RbfModel}
     */
    fitAutoSmoothed(values, output_dimensions) {
        const val2 = +output_dimensions;
        const ptr0 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.rbffitplan_fitAutoSmoothed(this.__wbg_ptr, ptr0, len0, val2);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return RbfModel.__wrap(ret[0]);
    }
    /**
     * @param {Float64Array | number[]} values
     * @param {number} output_dimensions
     * @param {number} smoothing
     * @returns {RbfModel}
     */
    fitSmoothed(values, output_dimensions, smoothing) {
        const val2 = +output_dimensions;
        const val3 = +smoothing;
        const ptr0 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.rbffitplan_fitSmoothed(this.__wbg_ptr, ptr0, len0, val2, val3);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return RbfModel.__wrap(ret[0]);
    }
    /**
     * @returns {number}
     */
    get inputDimensions() {
        const ret = wasm.rbffitplan_inputDimensions(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get kernelScale() {
        const ret = wasm.rbffitplan_kernelScale(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {Float64Array}
     */
    kernel() {
        const ret = wasm.rbffitplan_kernel(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    lambdas() {
        const ret = wasm.rbffitplan_lambdas(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @param {number} input_dimensions
     * @param {number} node_count
     * @param {Float64Array | number[]} nodes
     * @param {Float64Array | number[]} coordinate_offset
     * @param {Float64Array | number[]} coordinate_scale
     * @param {Float64Array | number[]} kernel
     * @param {number} kernel_scale
     * @param {Float64Array | number[]} lambdas
     * @param {Float64Array | number[]} spectral_basis
     * @param {Float64Array | number[]} residual_ratios
     * @param {Float64Array | number[]} residual_traces
     */
    constructor(input_dimensions, node_count, nodes, coordinate_offset, coordinate_scale, kernel, kernel_scale, lambdas, spectral_basis, residual_ratios, residual_traces) {
        const val9 = +input_dimensions;
        const val10 = +node_count;
        const val11 = +kernel_scale;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6, ptr7, len7;
        try {
            ptr0 = passArrayF64ToWasm0(nodes, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF64ToWasm0(coordinate_offset, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArrayF64ToWasm0(coordinate_scale, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArrayF64ToWasm0(kernel, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
            ptr4 = passArrayF64ToWasm0(lambdas, wasm.__wbindgen_malloc);
            len4 = WASM_VECTOR_LEN;
            ptr5 = passArrayF64ToWasm0(spectral_basis, wasm.__wbindgen_malloc);
            len5 = WASM_VECTOR_LEN;
            ptr6 = passArrayF64ToWasm0(residual_ratios, wasm.__wbindgen_malloc);
            len6 = WASM_VECTOR_LEN;
            ptr7 = passArrayF64ToWasm0(residual_traces, wasm.__wbindgen_malloc);
            len7 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr7) { wasm.__wbindgen_free(ptr7, len7 * 8, 8); }
            if (ptr6) { wasm.__wbindgen_free(ptr6, len6 * 8, 8); }
            if (ptr5) { wasm.__wbindgen_free(ptr5, len5 * 8, 8); }
            if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 8, 8); }
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 8, 8); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 8, 8); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
            throw e;
        }
        const ret = wasm.rbffitplan_new(val9, val10, ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, val11, ptr4, len4, ptr5, len5, ptr6, len6, ptr7, len7);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        RbfFitPlanFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @returns {number}
     */
    get nodeCount() {
        const ret = wasm.rbffitplan_nodeCount(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Float64Array}
     */
    nodes() {
        const ret = wasm.rbffitplan_nodes(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    residualRatios() {
        const ret = wasm.rbffitplan_residualRatios(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    residualTraces() {
        const ret = wasm.rbffitplan_residualTraces(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    spectralBasis() {
        const ret = wasm.rbffitplan_spectralBasis(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
}
if (Symbol.dispose) RbfFitPlan.prototype[Symbol.dispose] = RbfFitPlan.prototype.free;

export class RbfModel {
    static __wrap(ptr) {
        const obj = Object.create(RbfModel.prototype);
        obj.__wbg_ptr = ptr;
        RbfModelFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        RbfModelFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_rbfmodel_free(ptr, 0);
    }
    /**
     * @returns {Float64Array}
     */
    coordinateOffset() {
        const ret = wasm.rbfmodel_coordinateOffset(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    coordinateScale() {
        const ret = wasm.rbfmodel_coordinateScale(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get effectiveDegreesOfFreedom() {
        const ret = wasm.rbfmodel_effectiveDegreesOfFreedom(this.__wbg_ptr);
        return ret;
    }
    /**
     * @param {Float64Array | number[]} queries
     * @param {number} rows
     * @returns {Float64Array}
     */
    evaluate(queries, rows) {
        const val2 = +rows;
        const ptr0 = passArrayF64ToWasm0(queries, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.rbfmodel_evaluate(this.__wbg_ptr, ptr0, len0, val2);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v3 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v3;
    }
    /**
     * @returns {number}
     */
    get gcv() {
        const ret = wasm.rbfmodel_gcv(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get inputDimensions() {
        const ret = wasm.rbfmodel_inputDimensions(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get lambda() {
        const ret = wasm.rbfmodel_lambda(this.__wbg_ptr);
        return ret;
    }
    /**
     * @param {number} input_dimensions
     * @param {number} output_dimensions
     * @param {number} node_count
     * @param {Float64Array | number[]} nodes
     * @param {Float64Array | number[]} coordinate_offset
     * @param {Float64Array | number[]} coordinate_scale
     * @param {Float64Array | number[]} weights
     * @param {Float64Array | number[]} polynomial
     * @param {number} lambda
     * @param {number} effective_degrees_of_freedom
     * @param {number} gcv
     */
    constructor(input_dimensions, output_dimensions, node_count, nodes, coordinate_offset, coordinate_scale, weights, polynomial, lambda, effective_degrees_of_freedom, gcv) {
        const val6 = +input_dimensions;
        const val7 = +output_dimensions;
        const val8 = +node_count;
        const val9 = +lambda;
        const val10 = +effective_degrees_of_freedom;
        const val11 = +gcv;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4;
        try {
            ptr0 = passArrayF64ToWasm0(nodes, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF64ToWasm0(coordinate_offset, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArrayF64ToWasm0(coordinate_scale, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArrayF64ToWasm0(weights, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
            ptr4 = passArrayF64ToWasm0(polynomial, wasm.__wbindgen_malloc);
            len4 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 8, 8); }
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 8, 8); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 8, 8); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
            throw e;
        }
        const ret = wasm.rbfmodel_new(val6, val7, val8, ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, val9, val10, val11);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        RbfModelFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @returns {number}
     */
    get nodeCount() {
        const ret = wasm.rbfmodel_nodeCount(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Float64Array}
     */
    nodes() {
        const ret = wasm.rbfmodel_nodes(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get outputDimensions() {
        const ret = wasm.rbfmodel_outputDimensions(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Float64Array}
     */
    polynomial() {
        const ret = wasm.rbfmodel_polynomial(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    weights() {
        const ret = wasm.rbfmodel_weights(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
}
if (Symbol.dispose) RbfModel.prototype[Symbol.dispose] = RbfModel.prototype.free;

export class RbfOriginFit {
    static __wrap(ptr) {
        const obj = Object.create(RbfOriginFit.prototype);
        obj.__wbg_ptr = ptr;
        RbfOriginFitFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        RbfOriginFitFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_rbforiginfit_free(ptr, 0);
    }
    /**
     * @returns {Float64Array}
     */
    coordinates() {
        const ret = wasm.rbforiginfit_coordinates(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get distance() {
        const ret = wasm.rbforiginfit_distance(this.__wbg_ptr);
        return ret;
    }
}
if (Symbol.dispose) RbfOriginFit.prototype[Symbol.dispose] = RbfOriginFit.prototype.free;

export class SigmaFieldFit {
    static __wrap(ptr) {
        const obj = Object.create(SigmaFieldFit.prototype);
        obj.__wbg_ptr = ptr;
        SigmaFieldFitFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        SigmaFieldFitFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_sigmafieldfit_free(ptr, 0);
    }
    /**
     * @returns {RbfModel}
     */
    model() {
        const ret = wasm.sigmafieldfit_model(this.__wbg_ptr);
        return RbfModel.__wrap(ret);
    }
    /**
     * @returns {number}
     */
    get sigmaMax() {
        const ret = wasm.sigmafieldfit_sigmaMax(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get sigmaMean() {
        const ret = wasm.sigmafieldfit_sigmaMean(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get sigmaMin() {
        const ret = wasm.sigmafieldfit_sigmaMin(this.__wbg_ptr);
        return ret;
    }
}
if (Symbol.dispose) SigmaFieldFit.prototype[Symbol.dispose] = SigmaFieldFit.prototype.free;

export class SpectralEmbedding {
    static __wrap(ptr) {
        const obj = Object.create(SpectralEmbedding.prototype);
        obj.__wbg_ptr = ptr;
        SpectralEmbeddingFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        SpectralEmbeddingFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_spectralembedding_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    get bandwidth() {
        const ret = wasm.spectralembedding_bandwidth(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {Float64Array}
     */
    coordinates() {
        const ret = wasm.spectralembedding_coordinates(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get dimensions() {
        const ret = wasm.spectralembedding_dimensions(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Float64Array}
     */
    eigenvalues() {
        const ret = wasm.spectralembedding_eigenvalues(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get gapMagnitude() {
        const ret = wasm.spectralembedding_gapMagnitude(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get heuristicDimensions() {
        const ret = wasm.spectralembedding_heuristicDimensions(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get kNn() {
        const ret = wasm.spectralembedding_kNn(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number | undefined}
     */
    get minDimensions() {
        const ret = wasm.spectralembedding_minDimensions(this.__wbg_ptr);
        return ret === Number.MAX_SAFE_INTEGER ? undefined : ret;
    }
    /**
     * @returns {number}
     */
    get nodeCount() {
        const ret = wasm.spectralembedding_nodeCount(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {boolean}
     */
    get pinned() {
        const ret = wasm.spectralembedding_pinned(this.__wbg_ptr);
        return ret !== 0;
    }
}
if (Symbol.dispose) SpectralEmbedding.prototype[Symbol.dispose] = SpectralEmbedding.prototype.free;

export class TemplateScoreProbabilities {
    static __wrap(ptr) {
        const obj = Object.create(TemplateScoreProbabilities.prototype);
        obj.__wbg_ptr = ptr;
        TemplateScoreProbabilitiesFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        TemplateScoreProbabilitiesFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_templatescoreprobabilities_free(ptr, 0);
    }
    /**
     * @returns {Float64Array}
     */
    meanLogProbabilities() {
        const ret = wasm.templatescoreprobabilities_meanLogProbabilities(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    meanProbabilities() {
        const ret = wasm.templatescoreprobabilities_meanProbabilities(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    sumProbabilities() {
        const ret = wasm.templatescoreprobabilities_sumProbabilities(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
}
if (Symbol.dispose) TemplateScoreProbabilities.prototype[Symbol.dispose] = TemplateScoreProbabilities.prototype.free;

export class TopologySelection {
    static __wrap(ptr) {
        const obj = Object.create(TopologySelection.prototype);
        obj.__wbg_ptr = ptr;
        TopologySelectionFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        TopologySelectionFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_topologyselection_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    get candidateCount() {
        const ret = wasm.topologyselection_candidateCount(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {number} index
     * @returns {number | undefined}
     */
    candidateDimensions(index) {
        const ret = wasm.topologyselection_candidateDimensions(this.__wbg_ptr, index);
        return ret === Number.MAX_SAFE_INTEGER ? undefined : ret;
    }
    /**
     * @param {number} index
     * @returns {string | undefined}
     */
    candidateFitMode(index) {
        const ret = wasm.topologyselection_candidateFitMode(this.__wbg_ptr, index);
        let v1;
        if (ret[0] !== 0) {
            v1 = getStringFromWasm0(ret[0], ret[1]);
            wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        }
        return v1;
    }
    /**
     * @param {number} index
     * @returns {string | undefined}
     */
    candidateName(index) {
        const ret = wasm.topologyselection_candidateName(this.__wbg_ptr, index);
        let v1;
        if (ret[0] !== 0) {
            v1 = getStringFromWasm0(ret[0], ret[1]);
            wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        }
        return v1;
    }
    /**
     * @param {number} index
     * @returns {string | undefined}
     */
    candidateReason(index) {
        const ret = wasm.topologyselection_candidateReason(this.__wbg_ptr, index);
        let v1;
        if (ret[0] !== 0) {
            v1 = getStringFromWasm0(ret[0], ret[1]);
            wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        }
        return v1;
    }
    /**
     * @param {number} index
     * @returns {number | undefined}
     */
    candidateScore(index) {
        const ret = wasm.topologyselection_candidateScore(this.__wbg_ptr, index);
        return ret[0] === 0 ? undefined : ret[1];
    }
    /**
     * @param {number} index
     * @returns {boolean | undefined}
     */
    candidateViable(index) {
        const ret = wasm.topologyselection_candidateViable(this.__wbg_ptr, index);
        return ret === 0xFFFFFF ? undefined : ret !== 0;
    }
    /**
     * @returns {Float64Array}
     */
    coordinates() {
        const ret = wasm.topologyselection_coordinates(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number | undefined}
     */
    get diagnosticsBandwidth() {
        const ret = wasm.topologyselection_diagnosticsBandwidth(this.__wbg_ptr);
        return ret[0] === 0 ? undefined : ret[1];
    }
    /**
     * @returns {Float64Array}
     */
    diagnosticsCumulativeVariance() {
        const ret = wasm.topologyselection_diagnosticsCumulativeVariance(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {Float64Array}
     */
    diagnosticsEigenvalues() {
        const ret = wasm.topologyselection_diagnosticsEigenvalues(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number | undefined}
     */
    get diagnosticsGapMagnitude() {
        const ret = wasm.topologyselection_diagnosticsGapMagnitude(this.__wbg_ptr);
        return ret[0] === 0 ? undefined : ret[1];
    }
    /**
     * @returns {number | undefined}
     */
    get diagnosticsHeuristicDimensions() {
        const ret = wasm.topologyselection_diagnosticsHeuristicDimensions(this.__wbg_ptr);
        return ret === Number.MAX_SAFE_INTEGER ? undefined : ret;
    }
    /**
     * @returns {number | undefined}
     */
    get diagnosticsKNn() {
        const ret = wasm.topologyselection_diagnosticsKNn(this.__wbg_ptr);
        return ret === Number.MAX_SAFE_INTEGER ? undefined : ret;
    }
    /**
     * @returns {string}
     */
    get diagnosticsKind() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.topologyselection_diagnosticsKind(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * @returns {number | undefined}
     */
    get diagnosticsMinDimensions() {
        const ret = wasm.topologyselection_diagnosticsMinDimensions(this.__wbg_ptr);
        return ret === Number.MAX_SAFE_INTEGER ? undefined : ret;
    }
    /**
     * @returns {Float64Array}
     */
    diagnosticsPerComponentVariance() {
        const ret = wasm.topologyselection_diagnosticsPerComponentVariance(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    get diagnosticsPickedDimensions() {
        const ret = wasm.topologyselection_diagnosticsPickedDimensions(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {boolean | undefined}
     */
    get diagnosticsPinned() {
        const ret = wasm.topologyselection_diagnosticsPinned(this.__wbg_ptr);
        return ret === 0xFFFFFF ? undefined : ret !== 0;
    }
    /**
     * @returns {number | undefined}
     */
    get diagnosticsThreshold() {
        const ret = wasm.topologyselection_diagnosticsThreshold(this.__wbg_ptr);
        return ret[0] === 0 ? undefined : ret[1];
    }
    /**
     * @returns {Float64Array}
     */
    embeddedCoordinates() {
        const ret = wasm.topologyselection_embeddedCoordinates(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {string}
     */
    get fitMode() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.topologyselection_fitMode(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * @param {Float64Array | number[]} values
     * @param {number} output_dimensions
     * @returns {RbfModel}
     */
    fitWinnerAutoSmoothed(values, output_dimensions) {
        const val2 = +output_dimensions;
        const ptr0 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.topologyselection_fitWinnerAutoSmoothed(this.__wbg_ptr, ptr0, len0, val2);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return RbfModel.__wrap(ret[0]);
    }
    /**
     * @returns {boolean}
     */
    get hasWinnerPlan() {
        const ret = wasm.topologyselection_hasWinnerPlan(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {number}
     */
    get intrinsicDimensions() {
        const ret = wasm.topologyselection_intrinsicDimensions(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get periodicDimensions() {
        const ret = wasm.topologyselection_periodicDimensions(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get persistentLoops() {
        const ret = wasm.topologyselection_persistentLoops(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {boolean}
     */
    get usedFaintCycle() {
        const ret = wasm.topologyselection_usedFaintCycle(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {string}
     */
    get winnerName() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.topologyselection_winnerName(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * @returns {RbfFitPlan | undefined}
     */
    winnerPlan() {
        const ret = wasm.topologyselection_winnerPlan(this.__wbg_ptr);
        return ret === 0 ? undefined : RbfFitPlan.__wrap(ret);
    }
}
if (Symbol.dispose) TopologySelection.prototype[Symbol.dispose] = TopologySelection.prototype.free;

/**
 * The Mahalanobis whitener `Σ = XᵀX/N + λI` per layer.
 */
export class Whitener {
    static __wrap(ptr) {
        const obj = Object.create(Whitener.prototype);
        obj.__wbg_ptr = ptr;
        WhitenerFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WhitenerFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_whitener_free(ptr, 0);
    }
    /**
     * `Σ⁻¹ v` for each `dim`-wide row of `rows`.
     * @param {number} layer
     * @param {Float64Array | number[]} rows
     * @returns {Float64Array}
     */
    applyInv(layer, rows) {
        const val2 = +layer;
        const ptr0 = passArrayF64ToWasm0(rows, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.whitener_applyInv(this.__wbg_ptr, val2, ptr0, len0);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v3 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v3;
    }
    /**
     * `Σ v` for each row.
     * @param {number} layer
     * @param {Float64Array | number[]} rows
     * @returns {Float64Array}
     */
    apply(layer, rows) {
        const val2 = +layer;
        const ptr0 = passArrayF64ToWasm0(rows, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.whitener_apply(this.__wbg_ptr, val2, ptr0, len0);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v3 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v3;
    }
    /**
     * @param {number} layer
     * @returns {number}
     */
    dim(layer) {
        const ret = wasm.whitener_dim(this.__wbg_ptr, layer);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * The covered layers, ascending.
     * @returns {Uint32Array}
     */
    layers() {
        const ret = wasm.whitener_layers(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * `⟨u, v⟩_M / (‖u‖_M ‖v‖_M)`, `0` when either norm is near zero.
     * @param {number} layer
     * @param {Float64Array | number[]} u
     * @param {Float64Array | number[]} v
     * @returns {number}
     */
    mahalanobisCosine(layer, u, v) {
        const val3 = +layer;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArrayF64ToWasm0(u, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF64ToWasm0(v, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
            throw e;
        }
        const ret = wasm.whitener_mahalanobisCosine(this.__wbg_ptr, val3, ptr0, len0, ptr1, len1);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0];
    }
    /**
     * The neutral mean the rows were centered by.
     * @param {number} layer
     * @returns {Float32Array}
     */
    mean(layer) {
        const ret = wasm.whitener_mean(this.__wbg_ptr, layer);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * @param {number} layer
     * @returns {number}
     */
    ridge(layer) {
        const ret = wasm.whitener_ridge(this.__wbg_ptr, layer);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0];
    }
    /**
     * `Σ^{-1/2} v` for each row.
     * @param {number} layer
     * @param {Float64Array | number[]} rows
     * @returns {Float64Array}
     */
    whiten(layer, rows) {
        const val2 = +layer;
        const ptr0 = passArrayF64ToWasm0(rows, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.whitener_whiten(this.__wbg_ptr, val2, ptr0, len0);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v3 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v3;
    }
}
if (Symbol.dispose) Whitener.prototype[Symbol.dispose] = Whitener.prototype.free;

/**
 * Low-rank factors gathered layer by layer, then built into a
 * [`JsWhitener`]: the form a hosted core pack stores, `Σ = Σᵢ λᵢ·bᵢbᵢᵀ +
 * ridge·I` (drowse-core's `Whitener::from_low_rank`).
 */
export class WhitenerFactors {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WhitenerFactorsFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_whitenerfactors_free(ptr, 0);
    }
    /**
     * One layer's neutral mean (`D`), basis (`R × D`, row-major), its `R`
     * eigenvalues and the ridge.
     * @param {number} layer
     * @param {Float32Array | number[]} mean
     * @param {Float64Array | number[]} basis
     * @param {Float64Array | number[]} eigenvalues
     * @param {number} ridge
     */
    addLayer(layer, mean, basis, eigenvalues, ridge) {
        const val4 = +layer;
        const val5 = +ridge;
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passArrayF32ToWasm0(mean, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF64ToWasm0(basis, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArrayF64ToWasm0(eigenvalues, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 8, 8); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        wasm.whitenerfactors_addLayer(this.__wbg_ptr, val4, ptr0, len0, ptr1, len1, ptr2, len2, val5);
    }
    /**
     * The whitener; throws `WhitenerError` on a malformed layer.
     * @returns {Whitener}
     */
    finish() {
        const ret = wasm.whitenerfactors_finish(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Whitener.__wrap(ret[0]);
    }
    constructor() {
        const ret = wasm.whitenerfactors_new();
        this.__wbg_ptr = ret;
        WhitenerFactorsFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
}
if (Symbol.dispose) WhitenerFactors.prototype[Symbol.dispose] = WhitenerFactors.prototype.free;

/**
 * Neutral activations gathered layer by layer, then fitted into a [`JsWhitener`].
 */
export class WhitenerFit {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WhitenerFitFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_whitenerfit_free(ptr, 0);
    }
    /**
     * One layer's neutral activations (`rows × mean.length`, row-major)
     * and the mean that centers them.
     * @param {number} layer
     * @param {Float32Array | number[]} activations
     * @param {Float32Array | number[]} mean
     */
    addLayer(layer, activations, mean) {
        const val3 = +layer;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArrayF32ToWasm0(activations, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(mean, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.whitenerfit_addLayer(this.__wbg_ptr, val3, ptr0, len0, ptr1, len1);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * The whitener (`ridgeScale` defaults to 1); throws `WhitenerError`.
     * @param {number | null} [ridge_scale]
     * @returns {Whitener}
     */
    finish(ridge_scale) {
        const ret = wasm.whitenerfit_finish(this.__wbg_ptr, !isLikeNone(ridge_scale), isLikeNone(ridge_scale) ? 0 : ridge_scale);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Whitener.__wrap(ret[0]);
    }
    constructor() {
        const ret = wasm.whitenerfit_new();
        this.__wbg_ptr = ret;
        WhitenerFitFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
}
if (Symbol.dispose) WhitenerFit.prototype[Symbol.dispose] = WhitenerFit.prototype.free;

/**
 * @param {Float64Array | number[]} values
 * @param {number} rows
 * @param {number} columns
 * @param {Float64Array | number[]} mean
 * @returns {Float64Array}
 */
export function applyCentering(values, rows, columns, mean) {
    const val3 = +rows;
    const val4 = +columns;
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArrayF64ToWasm0(mean, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.applyCentering(ptr0, len0, val3, val4, ptr1, len1);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v5 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
    return v5;
}

/**
 * @param {Float64Array | number[]} distances
 * @param {number} node_count
 * @param {number} k_nn
 * @returns {KnnGraph}
 */
export function buildKnnGraph(distances, node_count, k_nn) {
    const val2 = +node_count;
    const val3 = +k_nn;
    const ptr0 = passArrayF64ToWasm0(distances, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.buildKnnGraph(ptr0, len0, val2, val3);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return KnnGraph.__wrap(ret[0]);
}

/**
 * @param {Float64Array | number[]} gram
 * @param {number} node_count
 * @param {number | null} [k_nn]
 * @param {number | null} [bandwidth]
 * @returns {NormalizedLaplacian}
 */
export function buildNormalizedLaplacian(gram, node_count, k_nn, bandwidth) {
    const val2 = +node_count;
    const val3 = +(isLikeNone(k_nn) ? Number.MAX_SAFE_INTEGER : (k_nn) >>> 0);
    const val4 = +(isLikeNone(bandwidth) ? 0 : bandwidth);
    const ptr0 = passArrayF64ToWasm0(gram, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.buildNormalizedLaplacian(ptr0, len0, val2, val3, !isLikeNone(bandwidth), val4);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return NormalizedLaplacian.__wrap(ret[0]);
}

/**
 * @param {string} concept
 * @param {string | null} [baseline]
 * @returns {string}
 */
export function canonicalConceptName(concept, baseline) {
    let deferred3_0;
    let deferred3_1;
    try {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(concept, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(baseline) ? 0 : passStringToWasm0(baseline, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.canonicalConceptName(ptr0, len0, ptr1, len1);
        deferred3_0 = ret[0];
        deferred3_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}

/**
 * `[canonical, variant]` of a concept reference.
 * @param {string} raw
 * @returns {[string, string]}
 */
export function canonicalizeAtom(raw) {
    const ptr0 = passStringToWasm0(raw, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.canonicalizeAtom(ptr0, len0);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * The grammar's constants, by their Python names.
 * @returns {Constants}
 */
export function constants() {
    const ret = wasm.constants();
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * @param {Float64Array | number[]} gram
 * @param {number} node_count
 * @param {number} max_dimensions
 * @param {number | null} [min_dimensions]
 * @param {number | null} [k_nn]
 * @param {number | null} [bandwidth]
 * @returns {SpectralEmbedding}
 */
export function deriveSpectralEmbedding(gram, node_count, max_dimensions, min_dimensions, k_nn, bandwidth) {
    const val2 = +node_count;
    const val3 = +max_dimensions;
    const val4 = +(isLikeNone(min_dimensions) ? Number.MAX_SAFE_INTEGER : (min_dimensions) >>> 0);
    const val5 = +(isLikeNone(k_nn) ? Number.MAX_SAFE_INTEGER : (k_nn) >>> 0);
    const val6 = +(isLikeNone(bandwidth) ? 0 : bandwidth);
    const ptr0 = passArrayF64ToWasm0(gram, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.deriveSpectralEmbedding(ptr0, len0, val2, val3, val4, val5, !isLikeNone(bandwidth), val6);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return SpectralEmbedding.__wrap(ret[0]);
}

/**
 * @param {Float64Array | number[]} gram
 * @param {number} node_count
 * @param {number} max_dimensions
 * @param {number | null | undefined} k_nn
 * @param {number | null | undefined} bandwidth
 * @param {number} persistence_fraction
 * @returns {PeriodicTopology | undefined}
 */
export function detectPeriodicTopology(gram, node_count, max_dimensions, k_nn, bandwidth, persistence_fraction) {
    const val2 = +node_count;
    const val3 = +max_dimensions;
    const val4 = +(isLikeNone(k_nn) ? Number.MAX_SAFE_INTEGER : (k_nn) >>> 0);
    const val5 = +(isLikeNone(bandwidth) ? 0 : bandwidth);
    const val6 = +persistence_fraction;
    const ptr0 = passArrayF64ToWasm0(gram, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.detectPeriodicTopology(ptr0, len0, val2, val3, val4, !isLikeNone(bandwidth), val5, val6);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return ret[0] === 0 ? undefined : PeriodicTopology.__wrap(ret[0]);
}

/**
 * @param {Float64Array | number[]} values
 * @param {number} rows
 * @param {Float64Array | number[]} mean
 * @param {Float64Array | number[]} basis
 * @param {number} components
 * @param {Float64Array | number[]} coefficients
 * @returns {Float64Array}
 */
export function euclideanAblateRows(values, rows, mean, basis, components, coefficients) {
    const val5 = +rows;
    const val6 = +components;
    let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3;
    try {
        ptr0 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArrayF64ToWasm0(mean, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passArrayF64ToWasm0(basis, wasm.__wbindgen_malloc);
        len2 = WASM_VECTOR_LEN;
        ptr3 = passArrayF64ToWasm0(coefficients, wasm.__wbindgen_malloc);
        len3 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 8, 8); }
        if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 8, 8); }
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.euclideanAblateRows(ptr0, len0, val5, ptr1, len1, ptr2, len2, val6, ptr3, len3);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v7 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
    return v7;
}

/**
 * @param {Float64Array | number[]} values
 * @param {number} rows
 * @param {number} columns
 * @returns {Float64Array}
 */
export function euclideanPairwiseDistances(values, rows, columns) {
    const val2 = +rows;
    const val3 = +columns;
    const ptr0 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.euclideanPairwiseDistances(ptr0, len0, val2, val3);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v4 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
    return v4;
}

/**
 * @param {Float64Array | number[]} values
 * @param {number} rows
 * @param {number} columns
 * @returns {Float64Array}
 */
export function euclideanPearsonCorrelations(values, rows, columns) {
    const val2 = +rows;
    const val3 = +columns;
    const ptr0 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.euclideanPearsonCorrelations(ptr0, len0, val2, val3);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v4 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
    return v4;
}

/**
 * @param {Float64Array | number[]} values
 * @param {number} rows
 * @param {Float64Array | number[]} mean
 * @param {Float64Array | number[]} basis
 * @param {number} components
 * @returns {Float64Array}
 */
export function euclideanProjectRows(values, rows, mean, basis, components) {
    const val4 = +rows;
    const val5 = +components;
    let ptr0, len0, ptr1, len1, ptr2, len2;
    try {
        ptr0 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArrayF64ToWasm0(mean, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passArrayF64ToWasm0(basis, wasm.__wbindgen_malloc);
        len2 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 8, 8); }
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.euclideanProjectRows(ptr0, len0, val4, ptr1, len1, ptr2, len2, val5);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v6 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
    return v6;
}

/**
 * @param {Float64Array | number[]} centroids
 * @param {number} node_count
 * @param {number} columns
 * @param {MahalanobisWhitener} whitener
 * @param {number} max_components
 * @param {number} orient_to
 * @returns {AffineFisherFit}
 */
export function fitAffineFisher(centroids, node_count, columns, whitener, max_components, orient_to) {
    _assertClass(whitener, MahalanobisWhitener);
    const val2 = +node_count;
    const val3 = +columns;
    const val4 = +max_components;
    const val5 = +orient_to;
    const ptr0 = passArrayF64ToWasm0(centroids, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.fitAffineFisher(ptr0, len0, val2, val3, whitener.__wbg_ptr, val4, val5);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return AffineFisherFit.__wrap(ret[0]);
}

/**
 * The fixture set's hash (`crates/drowse-core/tests/fit_hash.txt`): CI
 * compares it with the native build's to prove the fit math is bit-identical.
 * @returns {string}
 */
export function fitFixtureHash() {
    let deferred2_0;
    let deferred2_1;
    try {
        const ret = wasm.fitFixtureHash();
        var ptr1 = ret[0];
        var len1 = ret[1];
        if (ret[3]) {
            ptr1 = 0; len1 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred2_0 = ptr1;
        deferred2_1 = len1;
        return getStringFromWasm0(ptr1, len1);
    } finally {
        wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
    }
}

/**
 * Run the geometry stage. `inputs` is consumed; `progress` gets each
 * status line. Throws the typed fit errors (`ManifoldSpecError`,
 * `PoisednessError`, `WhitenerError`, ...).
 * @param {GeometryRequest} request
 * @param {FitInputs} inputs
 * @param {Whitener} whitener
 * @param {Function | null} [progress]
 * @returns {Manifold}
 */
export function fitGeometry(request, inputs, whitener, progress) {
    _assertClass(whitener, Whitener);
    _assertClass(inputs, FitInputs);
    var ptr0 = inputs.__destroy_into_raw();
    const ret = wasm.fitGeometry(request, ptr0, whitener.__wbg_ptr, isLikeNone(progress) ? 0 : addToExternrefTable0(progress));
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return Manifold.__wrap(ret[0]);
}

/**
 * @param {Float64Array | number[]} values
 * @param {number} rows
 * @param {number} columns
 * @param {number} ridge_scale
 * @returns {MahalanobisWhitener}
 */
export function fitMahalanobisWhitener(values, rows, columns, ridge_scale) {
    const val2 = +rows;
    const val3 = +columns;
    const val4 = +ridge_scale;
    const ptr0 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.fitMahalanobisWhitener(ptr0, len0, val2, val3, val4);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return MahalanobisWhitener.__wrap(ret[0]);
}

/**
 * @param {Float64Array | number[]} values
 * @param {number} rows
 * @param {number} columns
 * @returns {CenteringResult}
 */
export function fitNeutralCentering(values, rows, columns) {
    const val2 = +rows;
    const val3 = +columns;
    const ptr0 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.fitNeutralCentering(ptr0, len0, val2, val3);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return CenteringResult.__wrap(ret[0]);
}

/**
 * @param {Float64Array | number[]} values
 * @param {number} rows
 * @param {number} columns
 * @param {number} max_components
 * @param {number} variance_threshold
 * @returns {PcaResult}
 */
export function fitPca(values, rows, columns, max_components, variance_threshold) {
    const val2 = +rows;
    const val3 = +columns;
    const val4 = +max_components;
    const val5 = +variance_threshold;
    const ptr0 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.fitPca(ptr0, len0, val2, val3, val4, val5);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return PcaResult.__wrap(ret[0]);
}

/**
 * @param {Float64Array | number[]} nodes
 * @param {number} node_count
 * @param {number} input_dimensions
 * @param {Float64Array | number[]} values
 * @param {number} output_dimensions
 * @returns {RbfModel}
 */
export function fitRbfAutoSmoothed(nodes, node_count, input_dimensions, values, output_dimensions) {
    const val3 = +node_count;
    const val4 = +input_dimensions;
    const val5 = +output_dimensions;
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passArrayF64ToWasm0(nodes, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.fitRbfAutoSmoothed(ptr0, len0, val3, val4, ptr1, len1, val5);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return RbfModel.__wrap(ret[0]);
}

/**
 * @param {Float64Array | number[]} nodes
 * @param {number} node_count
 * @param {number} input_dimensions
 * @param {Float64Array | number[]} values
 * @param {number} output_dimensions
 * @param {number} smoothing
 * @returns {RbfModel}
 */
export function fitRbfSmoothed(nodes, node_count, input_dimensions, values, output_dimensions, smoothing) {
    const val3 = +node_count;
    const val4 = +input_dimensions;
    const val5 = +output_dimensions;
    const val6 = +smoothing;
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passArrayF64ToWasm0(nodes, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.fitRbfSmoothed(ptr0, len0, val3, val4, ptr1, len1, val5, val6);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return RbfModel.__wrap(ret[0]);
}

/**
 * @param {RbfModel} surface
 * @param {Float64Array | number[]} covariances
 * @param {Float64Array | number[]} coordinates
 * @param {Float64Array | number[]} embedded_coordinates
 * @param {number} intrinsic_dimensions
 * @param {number} periodic_dimensions
 * @param {number} floor_fraction
 * @param {RbfFitPlan | null} [plan]
 * @returns {SigmaFieldFit}
 */
export function fitSigmaFieldAutoSmoothed(surface, covariances, coordinates, embedded_coordinates, intrinsic_dimensions, periodic_dimensions, floor_fraction, plan) {
    _assertClass(surface, RbfModel);
    const val5 = +intrinsic_dimensions;
    const val6 = +periodic_dimensions;
    const val7 = +floor_fraction;
    let ptr0, len0, ptr1, len1, ptr2, len2, ptr3 = 0;
    try {
        ptr0 = passArrayF64ToWasm0(covariances, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArrayF64ToWasm0(coordinates, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passArrayF64ToWasm0(embedded_coordinates, wasm.__wbindgen_malloc);
        len2 = WASM_VECTOR_LEN;
        if (!isLikeNone(plan)) {
            _assertClass(plan, RbfFitPlan);
            ptr3 = plan.__destroy_into_raw();
        }
    } catch (e) {
        if (ptr3) wasm.__wbg_rbffitplan_free(ptr3, 1);
        if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 8, 8); }
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.fitSigmaFieldAutoSmoothed(surface.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2, val5, val6, val7, ptr3);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return SigmaFieldFit.__wrap(ret[0]);
}

/**
 * @param {RbfModel} surface
 * @param {Float64Array | number[]} covariances
 * @param {Float64Array | number[]} coordinates
 * @param {Float64Array | number[]} embedded_coordinates
 * @param {number} intrinsic_dimensions
 * @param {number} periodic_dimensions
 * @param {number} smoothing
 * @param {number} floor_fraction
 * @param {RbfFitPlan | null} [plan]
 * @returns {SigmaFieldFit}
 */
export function fitSigmaFieldSmoothed(surface, covariances, coordinates, embedded_coordinates, intrinsic_dimensions, periodic_dimensions, smoothing, floor_fraction, plan) {
    _assertClass(surface, RbfModel);
    const val5 = +intrinsic_dimensions;
    const val6 = +periodic_dimensions;
    const val7 = +smoothing;
    const val8 = +floor_fraction;
    let ptr0, len0, ptr1, len1, ptr2, len2, ptr3 = 0;
    try {
        ptr0 = passArrayF64ToWasm0(covariances, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArrayF64ToWasm0(coordinates, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passArrayF64ToWasm0(embedded_coordinates, wasm.__wbindgen_malloc);
        len2 = WASM_VECTOR_LEN;
        if (!isLikeNone(plan)) {
            _assertClass(plan, RbfFitPlan);
            ptr3 = plan.__destroy_into_raw();
        }
    } catch (e) {
        if (ptr3) wasm.__wbg_rbffitplan_free(ptr3, 1);
        if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 8, 8); }
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.fitSigmaFieldSmoothed(surface.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2, val5, val6, val7, val8, ptr3);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return SigmaFieldFit.__wrap(ret[0]);
}

/**
 * The canonical text of a steering IR.
 * @param {Steering} steering
 * @returns {string}
 */
export function formatExpr(steering) {
    let deferred2_0;
    let deferred2_1;
    try {
        const ret = wasm.formatExpr(steering);
        var ptr1 = ret[0];
        var len1 = ret[1];
        if (ret[3]) {
            ptr1 = 0; len1 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred2_0 = ptr1;
        deferred2_1 = len1;
        return getStringFromWasm0(ptr1, len1);
    } finally {
        wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
    }
}

/**
 * The canonical `{…}` clause of a scope (`""` for `null`).
 * @param {LayerScope} scope
 * @returns {string}
 */
export function formatLayerClause(scope) {
    let deferred2_0;
    let deferred2_1;
    try {
        const ret = wasm.formatLayerClause(isLikeNone(scope) ? 0 : addToExternrefTable0(scope));
        var ptr1 = ret[0];
        var len1 = ret[1];
        if (ret[3]) {
            ptr1 = 0; len1 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred2_0 = ptr1;
        deferred2_1 = len1;
        return getStringFromWasm0(ptr1, len1);
    } finally {
        wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
    }
}

/**
 * @param {Float64Array | number[]} indices
 * @returns {string}
 */
export function formatLayerIndices(indices) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passArrayF64ToWasm0(indices, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.formatLayerIndices(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}

/**
 * @param {Float64Array | number[]} values
 * @param {number} rows
 * @param {number} columns
 * @param {Uint32Array | number[]} offsets
 * @returns {Float64Array}
 */
export function groupRowMeans(values, rows, columns, offsets) {
    const val3 = +rows;
    const val4 = +columns;
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArray32ToWasm0(offsets, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.groupRowMeans(ptr0, len0, val3, val4, ptr1, len1);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v5 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
    return v5;
}

/**
 * @param {RbfModel} surface
 * @param {Float64Array | number[]} coordinates
 * @param {Float64Array | number[]} embedded_coordinates
 * @param {number} intrinsic_dimensions
 * @param {number} periodic_dimensions
 * @param {number} max_iterations
 * @param {number} restart_count
 * @param {number} damping
 * @returns {RbfOriginFit}
 */
export function invertRbfOrigin(surface, coordinates, embedded_coordinates, intrinsic_dimensions, periodic_dimensions, max_iterations, restart_count, damping) {
    _assertClass(surface, RbfModel);
    const val3 = +intrinsic_dimensions;
    const val4 = +periodic_dimensions;
    const val5 = +max_iterations;
    const val6 = +restart_count;
    const val7 = +damping;
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passArrayF64ToWasm0(coordinates, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArrayF64ToWasm0(embedded_coordinates, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.invertRbfOrigin(surface.__wbg_ptr, ptr0, len0, ptr1, len1, val3, val4, val5, val6, val7);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return RbfOriginFit.__wrap(ret[0]);
}

/**
 * @param {Float64Array | number[]} mean
 * @param {Float64Array | number[]} basis
 * @param {number} components
 * @param {Float64Array | number[]} coordinates
 * @returns {Float64Array}
 */
export function manifoldPosition(mean, basis, components, coordinates) {
    const val4 = +components;
    let ptr0, len0, ptr1, len1, ptr2, len2;
    try {
        ptr0 = passArrayF64ToWasm0(mean, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArrayF64ToWasm0(basis, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passArrayF64ToWasm0(coordinates, wasm.__wbindgen_malloc);
        len2 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 8, 8); }
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.manifoldPosition(ptr0, len0, ptr1, len1, val4, ptr2, len2);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v5 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
    return v5;
}

/**
 * The offline merge subset: `{namespace, name, variant, coeff}` per term.
 * @param {string} expression
 * @returns {MergeTerm[]}
 */
export function mergeTerms(expression) {
    const ptr0 = passStringToWasm0(expression, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.mergeTerms(ptr0, len0);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * @param {Float64Array | number[]} sum_log_probabilities
 * @param {Uint32Array | number[]} token_counts
 * @returns {TemplateScoreProbabilities}
 */
export function normalizeTemplateScores(sum_log_probabilities, token_counts) {
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passArrayF64ToWasm0(sum_log_probabilities, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArray32ToWasm0(token_counts, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.normalizeTemplateScores(ptr0, len0, ptr1, len1);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return TemplateScoreProbabilities.__wrap(ret[0]);
}

/**
 * Parse an expression into its steering IR.
 * @param {string} text
 * @param {Resolution | null} resolution
 * @returns {Steering}
 */
export function parseExpr(text, resolution) {
    const ptr0 = passStringToWasm0(text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.parseExpr(ptr0, len0, isLikeNone(resolution) ? 0 : addToExternrefTable0(resolution));
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * A layer-selector text as an index list, `"all"`, `"workspace"`,
 * `"sample"` or `null` (blank).
 * @param {string | null} [text]
 * @param {boolean | null} [allow_sample]
 * @returns {number[] | "all" | "workspace" | "sample" | null}
 */
export function parseLayerSelector(text, allow_sample) {
    var ptr0 = isLikeNone(text) ? 0 : passStringToWasm0(text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    var len0 = WASM_VECTOR_LEN;
    const ret = wasm.parseLayerSelector(ptr0, len0, isLikeNone(allow_sample) ? 0xFFFFFF : allow_sample ? 1 : 0);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * `{namespace, layer, index, name, qualified}` of a unit name
 * (`neuron`, `l8N0344` is `neuron/L8n344`).
 * @param {string} namespace
 * @param {string} text
 * @returns {UnitRef}
 */
export function parseUnitRef(namespace, text) {
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passStringToWasm0(namespace, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passStringToWasm0(text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
        throw e;
    }
    const ret = wasm.parseUnitRef(ptr0, len0, ptr1, len1);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * @param {Float64Array | number[]} nodes
 * @param {number} node_count
 * @param {number} input_dimensions
 * @returns {RbfFitPlan}
 */
export function prepareRbfFitPlan(nodes, node_count, input_dimensions) {
    const val2 = +node_count;
    const val3 = +input_dimensions;
    const ptr0 = passArrayF64ToWasm0(nodes, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.prepareRbfFitPlan(ptr0, len0, val2, val3);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return RbfFitPlan.__wrap(ret[0]);
}

/**
 * `[namespace | null, concept, variant]` of every concept atom, as typed.
 * @param {string} text
 * @returns {[string | null, string, string][]}
 */
export function referencedSelectors(text) {
    const ptr0 = passStringToWasm0(text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.referencedSelectors(ptr0, len0);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * The bare-atom ladder: `{kind: "label", namespace, manifold_name, label}`,
 * `{kind: "name", namespace, manifold_name, pole_label}` or
 * `{kind: "pole", canonical, variant}`. The resolution may also carry
 * `typedNamespace` and `variant` (default `"raw"`).
 * @param {string} concept
 * @param {Resolution | null} resolution
 * @returns {BareAtom}
 */
export function resolveBareAtom(concept, resolution) {
    const ptr0 = passStringToWasm0(concept, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.resolveBareAtom(ptr0, len0, isLikeNone(resolution) ? 0 : addToExternrefTable0(resolution));
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * @param {LayerSelector} selector
 * @param {Float64Array | number[]} available
 * @param {number} n_layers
 * @param {boolean | null} [allow_sample]
 * @returns {number[]}
 */
export function resolveLayerSelector(selector, available, n_layers, allow_sample) {
    const val2 = +n_layers;
    const ptr0 = passArrayF64ToWasm0(available, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.resolveLayerSelector(selector, ptr0, len0, val2, isLikeNone(allow_sample) ? 0xFFFFFF : allow_sample ? 1 : 0);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * @param {LayerSelector} selector
 * @param {number} n_layers
 * @returns {number[]}
 */
export function resolveModelLayers(selector, n_layers) {
    const ret = wasm.resolveModelLayers(selector, n_layers);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * @param {Float64Array | number[]} consensus_gram
 * @param {number} node_count
 * @param {Float64Array | number[]} targets
 * @param {Uint32Array | number[]} target_offsets
 * @param {number} max_dimensions
 * @param {number} variance_threshold
 * @param {string} requested_fit_mode
 * @param {number | null | undefined} min_dimensions
 * @param {number | null | undefined} k_nn
 * @param {number | null | undefined} bandwidth
 * @param {number} persistence_fraction
 * @param {number | null} [smoothing]
 * @returns {TopologySelection}
 */
export function selectTopologyFromTargets(consensus_gram, node_count, targets, target_offsets, max_dimensions, variance_threshold, requested_fit_mode, min_dimensions, k_nn, bandwidth, persistence_fraction, smoothing) {
    const val5 = +node_count;
    const val6 = +max_dimensions;
    const val7 = +variance_threshold;
    const val8 = +(isLikeNone(min_dimensions) ? Number.MAX_SAFE_INTEGER : (min_dimensions) >>> 0);
    const val9 = +(isLikeNone(k_nn) ? Number.MAX_SAFE_INTEGER : (k_nn) >>> 0);
    const val10 = +(isLikeNone(bandwidth) ? 0 : bandwidth);
    const val11 = +persistence_fraction;
    const val12 = +(isLikeNone(smoothing) ? 0 : smoothing);
    let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3;
    try {
        ptr0 = passArrayF64ToWasm0(consensus_gram, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArrayF64ToWasm0(targets, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passArray32ToWasm0(target_offsets, wasm.__wbindgen_malloc);
        len2 = WASM_VECTOR_LEN;
        ptr3 = passStringToWasm0(requested_fit_mode, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        len3 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 1, 1); }
        if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 8, 8); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.selectTopologyFromTargets(ptr0, len0, val5, ptr1, len1, ptr2, len2, val6, val7, ptr3, len3, val8, val9, !isLikeNone(bandwidth), val10, val11, !isLikeNone(smoothing), val12);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return TopologySelection.__wrap(ret[0]);
}

/**
 * @param {string} text
 * @returns {string}
 */
export function slug(text) {
    let deferred2_0;
    let deferred2_1;
    try {
        const ptr0 = passStringToWasm0(text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.slug(ptr0, len0);
        deferred2_0 = ret[0];
        deferred2_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
    }
}

/**
 * `[bareKey, scope]` of a registry key; a scope is `null`, `"workspace"`
 * or a sorted index list.
 * @param {string} key
 * @returns {[string, LayerScope]}
 */
export function splitLayerClause(key) {
    const ptr0 = passStringToWasm0(key, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.splitLayerClause(ptr0, len0);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * Every term of a steering IR as its validate part, in order.
 * @param {Steering} steering
 * @returns {TermPart[]}
 */
export function termParts(steering) {
    const ret = wasm.termParts(steering);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * @param {Float64Array | number[]} candidates
 * @param {number} n_layers
 * @returns {number[]}
 */
export function workspaceLayerIndices(candidates, n_layers) {
    const val2 = +n_layers;
    const ptr0 = passArrayF64ToWasm0(candidates, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.workspaceLayerIndices(ptr0, len0, val2);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg_Error_208446807d0d1e30: function(arg0, arg1) {
            const ret = Error(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_Number_ff192a72a0dcdf6d: function(arg0) {
            const ret = Number(arg0);
            return ret;
        },
        __wbg_String_8564e559799eccda: function(arg0, arg1) {
            const ret = String(arg1);
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg___wbindgen_bigint_get_as_i64_11da4b52cd0aedef: function(arg0, arg1) {
            const v = arg1;
            const ret = typeof(v) === 'bigint' ? v : undefined;
            getDataViewMemory0().setBigInt64((arg0 >>> 0) + 8 * 1, isLikeNone(ret) ? BigInt(0) : ret, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, !isLikeNone(ret), true);
        },
        __wbg___wbindgen_boolean_get_4f1baf9a00be3c74: function(arg0) {
            const v = arg0;
            const ret = typeof(v) === 'boolean' ? v : undefined;
            return isLikeNone(ret) ? 0xFFFFFF : ret ? 1 : 0;
        },
        __wbg___wbindgen_debug_string_f249a2a76caa9a55: function(arg0, arg1) {
            const ret = debugString(arg1);
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg___wbindgen_in_3f58a9d3b3a7eed2: function(arg0, arg1) {
            const ret = arg0 in arg1;
            return ret;
        },
        __wbg___wbindgen_is_bigint_5fa10641e039d3ef: function(arg0) {
            const ret = typeof(arg0) === 'bigint';
            return ret;
        },
        __wbg___wbindgen_is_function_741ff2bb612836f5: function(arg0) {
            const ret = typeof(arg0) === 'function';
            return ret;
        },
        __wbg___wbindgen_is_null_c22311b1cc228e3a: function(arg0) {
            const ret = arg0 === null;
            return ret;
        },
        __wbg___wbindgen_is_object_8b968c3ab8e96595: function(arg0) {
            const val = arg0;
            const ret = typeof(val) === 'object' && val !== null;
            return ret;
        },
        __wbg___wbindgen_is_string_fc456fee5d3317de: function(arg0) {
            const ret = typeof(arg0) === 'string';
            return ret;
        },
        __wbg___wbindgen_is_undefined_be5b34249ff1fc15: function(arg0) {
            const ret = arg0 === undefined;
            return ret;
        },
        __wbg___wbindgen_jsval_eq_38d7bfbe4cc84039: function(arg0, arg1) {
            const ret = arg0 === arg1;
            return ret;
        },
        __wbg___wbindgen_jsval_loose_eq_b2f214e2e4b30e36: function(arg0, arg1) {
            const ret = arg0 == arg1;
            return ret;
        },
        __wbg___wbindgen_number_get_934b640d0889af78: function(arg0, arg1) {
            const obj = arg1;
            const ret = typeof(obj) === 'number' ? obj : undefined;
            getDataViewMemory0().setFloat64((arg0 >>> 0) + 8 * 1, isLikeNone(ret) ? 0 : ret, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, !isLikeNone(ret), true);
        },
        __wbg___wbindgen_string_get_7ce8eee7fd327545: function(arg0, arg1) {
            const obj = arg1;
            const ret = typeof(obj) === 'string' ? obj : undefined;
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg___wbindgen_throw_4c88d8bf264fd984: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbg_call_40b008ba32f73991: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.call(arg1);
            return ret;
        }, arguments); },
        __wbg_call_a410eb4b59ed5965: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.call(arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_done_57e08d0be6e30c02: function(arg0) {
            const ret = arg0.done;
            return ret;
        },
        __wbg_entries_54196278ac45dd71: function(arg0) {
            const ret = arg0.entries();
            return ret;
        },
        __wbg_entries_7bb1459bd9b5c2b9: function(arg0) {
            const ret = Object.entries(arg0);
            return ret;
        },
        __wbg_from_eac91875c8a5ffa4: function(arg0) {
            const ret = Array.from(arg0);
            return ret;
        },
        __wbg_get_2080c49015e35254: function() { return handleError(function (arg0, arg1) {
            const ret = Reflect.get(arg0, arg1);
            return ret;
        }, arguments); },
        __wbg_get_635eea311fa1a291: function() { return handleError(function (arg0, arg1) {
            const ret = Reflect.get(arg0, arg1);
            return ret;
        }, arguments); },
        __wbg_get_d7176cfb76d71114: function(arg0, arg1) {
            const ret = arg0[arg1 >>> 0];
            return ret;
        },
        __wbg_get_unchecked_e6325ad374eff861: function(arg0, arg1) {
            const ret = arg0[arg1 >>> 0];
            return ret;
        },
        __wbg_get_with_ref_key_fc601247060b7204: function(arg0, arg1) {
            const ret = arg0[arg1];
            return ret;
        },
        __wbg_instanceof_ArrayBuffer_12cdaa4161423e6b: function(arg0) {
            let result;
            try {
                result = arg0 instanceof ArrayBuffer;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_Float64Array_4acace5b49aaf791: function(arg0) {
            let result;
            try {
                result = arg0 instanceof Float64Array;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_Map_0b4fc8b62e73f163: function(arg0) {
            let result;
            try {
                result = arg0 instanceof Map;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_Uint8Array_d7aeb0dcb3108fea: function(arg0) {
            let result;
            try {
                result = arg0 instanceof Uint8Array;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_isArray_bcf1376d0d732d08: function(arg0) {
            const ret = Array.isArray(arg0);
            return ret;
        },
        __wbg_isSafeInteger_1a35ba4d31e71d38: function(arg0) {
            const ret = Number.isSafeInteger(arg0);
            return ret;
        },
        __wbg_iterator_e4c5e8f68ada7b58: function() {
            const ret = Symbol.iterator;
            return ret;
        },
        __wbg_length_186163212ffe79c3: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_length_5a8bb8abe1e54e15: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_length_b03a0fabb109b1e9: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_new_13de428334042d26: function(arg0) {
            const ret = new Uint8Array(arg0);
            return ret;
        },
        __wbg_new_37eb45aaf5eeb820: function() {
            const ret = new Array();
            return ret;
        },
        __wbg_new_4416a2fe2fac9c65: function(arg0, arg1) {
            const ret = new TypeError(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_new_7075786089b89c5e: function() {
            const ret = new Map();
            return ret;
        },
        __wbg_new_787b9fb330d55d78: function(arg0, arg1) {
            const ret = new Error(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_new_cd4348290afae586: function() {
            const ret = new Object();
            return ret;
        },
        __wbg_new_from_slice_355c10c5d8f2addb: function(arg0, arg1) {
            const ret = new Float32Array(getArrayF32FromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_next_178c1651c11432b3: function(arg0) {
            const ret = arg0.next;
            return ret;
        },
        __wbg_next_af5ac6a08bb0a717: function() { return handleError(function (arg0) {
            const ret = arg0.next();
            return ret;
        }, arguments); },
        __wbg_prototypesetcall_13162965d1fe7aa3: function(arg0, arg1, arg2) {
            Uint8Array.prototype.set.call(getArrayU8FromWasm0(arg0, arg1), arg2);
        },
        __wbg_prototypesetcall_a366c038a3918afa: function(arg0, arg1, arg2) {
            Float64Array.prototype.set.call(getArrayF64FromWasm0(arg0, arg1), arg2);
        },
        __wbg_push_c9f4893fc209f768: function(arg0, arg1) {
            const ret = arg0.push(arg1);
            return ret;
        },
        __wbg_set_2793479888329cb6: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = Reflect.set(arg0, arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_set_8282f7e0d2d01336: function(arg0, arg1, arg2) {
            const ret = arg0.set(arg1, arg2);
            return ret;
        },
        __wbg_set_d2d33b52458e984a: function(arg0, arg1, arg2) {
            arg0[arg1 >>> 0] = arg2;
        },
        __wbg_set_e4b9a833d288759a: function(arg0, arg1, arg2) {
            arg0[arg1] = arg2;
        },
        __wbg_set_name_822e3903f3184979: function(arg0, arg1, arg2) {
            arg0.name = getStringFromWasm0(arg1, arg2);
        },
        __wbg_value_e0f328965e184931: function(arg0) {
            const ret = arg0.value;
            return ret;
        },
        __wbindgen_generic_0000000000000001: function(arg0) {
            // Cast intrinsic for `F64 -> Externref`.
            const ret = arg0;
            return ret;
        },
        __wbindgen_generic_0000000000000002: function(arg0) {
            // Cast intrinsic for `I64 -> Externref`.
            const ret = arg0;
            return ret;
        },
        __wbindgen_generic_0000000000000003: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_0000000000000004: function(arg0) {
            // Cast intrinsic for `U64 -> Externref`.
            const ret = BigInt.asUintN(64, arg0);
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            table.set(0, undefined);
            table.set(1024, undefined);
            table.set(1025, null);
            table.set(1026, true);
            table.set(1027, false);
        },
    };
    return {
        __proto__: null,
        "./drowse_core_wasm_bg.js": import0,
    };
}

const AffineFisherFitFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_affinefisherfit_free(ptr, 1));
const CenteringResultFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_centeringresult_free(ptr, 1));
const FitInputsFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_fitinputs_free(ptr, 1));
const GroupedReducedCovarianceAccumulatorFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_groupedreducedcovarianceaccumulator_free(ptr, 1));
const KnnGraphFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_knngraph_free(ptr, 1));
const MahalanobisWhitenerFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_mahalanobiswhitener_free(ptr, 1));
const ManifoldFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_manifold_free(ptr, 1));
const NormalizedLaplacianFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_normalizedlaplacian_free(ptr, 1));
const PcaResultFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_pcaresult_free(ptr, 1));
const PeriodicTopologyFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_periodictopology_free(ptr, 1));
const RbfFitPlanFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_rbffitplan_free(ptr, 1));
const RbfModelFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_rbfmodel_free(ptr, 1));
const RbfOriginFitFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_rbforiginfit_free(ptr, 1));
const SigmaFieldFitFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_sigmafieldfit_free(ptr, 1));
const SpectralEmbeddingFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_spectralembedding_free(ptr, 1));
const TemplateScoreProbabilitiesFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_templatescoreprobabilities_free(ptr, 1));
const TopologySelectionFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_topologyselection_free(ptr, 1));
const WhitenerFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_whitener_free(ptr, 1));
const WhitenerFactorsFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_whitenerfactors_free(ptr, 1));
const WhitenerFitFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_whitenerfit_free(ptr, 1));

function addToExternrefTable0(obj) {
    const idx = wasm.__externref_table_alloc();
    wasm.__wbindgen_externrefs.set(idx, obj);
    return idx;
}

function _assertClass(instance, klass) {
    if (!(instance instanceof klass)) {
        throw new Error(`expected instance of ${klass.name}`);
    }
}

function debugString(val) {
    switch (typeof val) {
        // primitive types
        case 'number':
        case 'boolean':
        case 'undefined':
        return `${val}`;
        case 'string':
        return JSON.stringify(val);
        case 'bigint':
        return `${val}n`;
        case 'symbol':
        return val.description !== undefined
            ? `Symbol(${val.description})`
            : 'Symbol';
        case 'function':
        return typeof val.name === 'string' && val.name !== ''
            ? `Function(${val.name})`
            : 'Function';
        case 'object': {
            if (val === null) {
                return 'null';
            }
            // objects
            if (Array.isArray(val)) {
                return '[' + Array.from(val, debugString).join(', ') + ']';
            }
            // errors
            if (val instanceof Error) {
                return `${val.name}: ${val.message}\n${val.stack}`;
            }

            const toStringOutput = toString.call(val);
            // Test for built-in
            const className = /\[object ([^\]]+)\]/.exec(toStringOutput)?.[1];

            // Failed to match the standard '[object ClassName]'
            if (className === undefined) {
                return toStringOutput;
            }
            if (className === 'Object') {
                // we're a user defined class or Object
                // JSON.stringify avoids problems with cycles, and is generally much
                // easier than looping through ownProperties of `val`.
                try {
                    return 'Object(' + JSON.stringify(val) + ')';
                } catch (_) {
                    return 'Object';
                }
            }
            // TODO we could test for more things here, like `Set`s and `Map`s.
            return className;
        }
        // Per MDN: 'This list of values is exhaustive.'
        // https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Operators/typeof#description
    }
}

function getArrayF32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayF64FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat64ArrayMemory0().subarray(ptr / 8, ptr / 8 + len);
}

function getArrayJsValueFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    const mem = getDataViewMemory0();
    const result = [];
    for (let i = ptr; i < ptr + 4 * len; i += 4) {
        result.push(wasm.__wbindgen_externrefs.get(mem.getUint32(i, true)));
    }
    wasm.__externref_drop_slice(ptr, len);
    return result;
}

function getArrayU32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

let cachedDataViewMemory0 = null;
function getDataViewMemory0() {
    if (cachedDataViewMemory0 === null || cachedDataViewMemory0.buffer.detached === true || (cachedDataViewMemory0.buffer.detached === undefined && cachedDataViewMemory0.buffer !== wasm.memory.buffer)) {
        cachedDataViewMemory0 = new DataView(wasm.memory.buffer);
    }
    return cachedDataViewMemory0;
}

let cachedFloat32ArrayMemory0 = null;
function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.byteLength === 0) {
        cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
}

let cachedFloat64ArrayMemory0 = null;
function getFloat64ArrayMemory0() {
    if (cachedFloat64ArrayMemory0 === null || cachedFloat64ArrayMemory0.byteLength === 0) {
        cachedFloat64ArrayMemory0 = new Float64Array(wasm.memory.buffer);
    }
    return cachedFloat64ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function handleError(f, args) {
    try {
        return f.apply(this, args);
    } catch (e) {
        const idx = addToExternrefTable0(e);
        wasm.__wbindgen_exn_store(idx);
    }
}

function isLikeNone(x) {
    return x === undefined || x === null;
}

function passArray32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getUint32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getFloat32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF64ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 8, 8) >>> 0;
    getFloat64ArrayMemory0().set(arg, ptr / 8);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passStringToWasm0(arg, malloc, realloc) {
    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8ArrayMemory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }
    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = cachedTextEncoder.encodeInto(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(bytes) {
    numBytesDecoded += bytes.length;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
        cachedTextDecoder.decode();
        numBytesDecoded = bytes.length;
    }
    return cachedTextDecoder.decode(bytes);
}

const cachedTextEncoder = new TextEncoder();

if (!('encodeInto' in cachedTextEncoder)) {
    cachedTextEncoder.encodeInto = function (arg, view) {
        const buf = cachedTextEncoder.encode(arg);
        view.set(buf);
        return {
            read: arg.length,
            written: buf.length
        };
    };
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedDataViewMemory0 = null;
    cachedFloat32ArrayMemory0 = null;
    cachedFloat64ArrayMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

let __wbg_init_promise;
async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;
    if (__wbg_init_promise === undefined) {
        __wbg_init_promise = __wbg_init_once(module_or_path);
        __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
    }
    return __wbg_init_promise;
}

async function __wbg_init_once(module_or_path) {

    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('drowse_core_wasm_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
