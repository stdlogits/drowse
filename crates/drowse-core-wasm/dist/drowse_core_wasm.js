/* @ts-self-types="./drowse_core_wasm.d.ts" */

/**
 * A compiled unit-activity replay wire (unsteered or composed with a steering
 * `Program`) and its state-buffer decoder.
 */
export class ActivityWire {
    static __wrap(ptr) {
        const obj = Object.create(ActivityWire.prototype);
        obj.__wbg_ptr = ptr;
        ActivityWireFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ActivityWireFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_activitywire_free(ptr, 0);
    }
    /**
     * @returns {Float32Array[]}
     */
    get buffers() {
        const ret = wasm.activitywire_buffers(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number[][]}
     */
    get controlActions() {
        const ret = wasm.activitywire_controlActions(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Decode the read-back `"drowse.activity"` state buffer into ranked top
     * units, traces and optional population.
     * @param {Float32Array | ArrayLike<number>} state
     * @param {number | null} [top]
     * @returns {ActivityResult}
     */
    decode(state, top) {
        const ret = wasm.activitywire_decode(this.__wbg_ptr, state, isLikeNone(top) ? Number.MAX_SAFE_INTEGER : (top) >>> 0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @returns {string}
     */
    get json() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.activitywire_json(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Melatonin active mask (`1` active) for one replay forward; replay
     * reducers and gate reads remain `1` unconditionally. Omit or pass `[]`
     * when unsteered.
     * @param {Uint8Array | boolean[] | null} [frame]
     * @returns {Uint8Array}
     */
    mask(frame) {
        var ptr0 = isLikeNone(frame) ? 0 : passArray8ToWasm0(frame, wasm.__wbindgen_malloc);
        var len0 = WASM_VECTOR_LEN;
        const ret = wasm.activitywire_mask(this.__wbg_ptr, ptr0, len0);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v2 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v2;
    }
    /**
     * @returns {number}
     */
    get numActions() {
        const ret = wasm.activitywire_numActions(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {WireRead[]}
     */
    reads() {
        const ret = wasm.activitywire_reads(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @returns {number}
     */
    get replayActions() {
        const ret = wasm.activitywire_replayActions(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get stateLen() {
        const ret = wasm.activitywire_stateLen(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {string}
     */
    get stateSlot() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.activitywire_stateSlot(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * @returns {WireState[]}
     */
    get state() {
        const ret = wasm.activitywire_state(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
}
if (Symbol.dispose) ActivityWire.prototype[Symbol.dispose] = ActivityWire.prototype.free;

/**
 * Builds one `Program` from a resolved steering stack head, term by term.
 */
export class Composer {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ComposerFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_composer_free(ptr, 0);
    }
    /**
     * A raw ablation fragment: per layer the directions to remove (a
     * vector, or `R` rows), by `coeff`.
     * @param {LayerRows} directions
     * @param {number} coeff
     * @param {ControlOptions | null} [options]
     */
    addAblate(directions, coeff, options) {
        const val1 = +coeff;
        const ret = wasm.composer_addAblate(this.__wbg_ptr, directions, val1, isLikeNone(options) ? 0 : addToExternrefTable0(options));
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * A `!` ablation of a profile `{layer: D values}` by `coeff`.
     * @param {string} name
     * @param {LayerVectors} directions
     * @param {number} coeff
     * @param {TermOptions | null} [options]
     */
    addAblation(name, directions, coeff, options) {
        const val2 = +coeff;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.composer_addAblation(this.__wbg_ptr, ptr0, len0, directions, val2, isLikeNone(options) ? 0 : addToExternrefTable0(options));
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * A `%` term at `position` (a node label or coordinates). `name` is
     * the manifold's registry key.
     * @param {string} name
     * @param {Manifold} manifold
     * @param {Position} position
     * @param {number} along
     * @param {ManifoldTermOptions | null} [options]
     */
    addManifold(name, manifold, position, along, options) {
        _assertClass(manifold, Manifold);
        const val2 = +along;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.composer_addManifold(this.__wbg_ptr, ptr0, len0, manifold.__wbg_ptr, position, val2, isLikeNone(options) ? 0 : addToExternrefTable0(options));
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * A raw push fragment: per layer an `R × D` basis (a vector is one
     * row) and its `R` target coordinates, pushed by `coeff`.
     * @param {LayerRows} basis
     * @param {LayerVectors} coords
     * @param {number} coeff
     * @param {ControlOptions | null} [options]
     */
    addPush(basis, coords, coeff, options) {
        const val1 = +coeff;
        const ret = wasm.composer_addPush(this.__wbg_ptr, basis, coords, val1, isLikeNone(options) ? 0 : addToExternrefTable0(options));
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * A unit mean-ablation blended by `coeff`.
     * @param {string} name
     * @param {UnitSpec} unit
     * @param {number} coeff
     * @param {ControlOptions | null} [options]
     */
    addUnit(name, unit, coeff, options) {
        const val2 = +coeff;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.composer_addUnit(this.__wbg_ptr, ptr0, len0, unit, val2, isLikeNone(options) ? 0 : addToExternrefTable0(options));
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * A vector or projected profile `{layer: D values}` pushed by `alpha`.
     * @param {string} name
     * @param {LayerVectors} directions
     * @param {number} alpha
     * @param {TermOptions | null} [options]
     */
    addVector(name, directions, alpha, options) {
        const val2 = +alpha;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.composer_addVector(this.__wbg_ptr, ptr0, len0, directions, val2, isLikeNone(options) ? 0 : addToExternrefTable0(options));
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Synthesize, lower and assemble; the composer is spent.
     * @returns {Program}
     */
    finish() {
        const ret = wasm.composer_finish(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Program.__wrap(ret[0]);
    }
    /**
     * A composer for an `nLayers` model against the neutral `means`
     * (`{layer: D values}`) and the neutral whitener (needed by affine
     * terms; a composer with only curved or unit terms needs neither).
     * @param {number} nLayers
     * @param {LayerVectors} means
     * @param {Whitener | null} [whitener]
     */
    constructor(nLayers, means, whitener) {
        const val1 = +nLayers;
        const ret = wasm.composer_new(val1, means, isLikeNone(whitener) ? 0 : addToExternrefTable0(whitener));
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        ComposerFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
}
if (Symbol.dispose) Composer.prototype[Symbol.dispose] = Composer.prototype.free;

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

export class GeometryProbe {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        GeometryProbeFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_geometryprobe_free(ptr, 0);
    }
    /**
     * @returns {string[]}
     */
    get candidateLabels() {
        const ret = wasm.geometryprobe_candidateLabels(this.__wbg_ptr);
        var v1 = getArrayJsValueFromWasm0(ret[0], ret[1]);
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * The candidate a label names (a duplicated label names its last node).
     * @param {string} label
     * @returns {number | undefined}
     */
    candidate(label) {
        const ptr0 = passStringToWasm0(label, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.geometryprobe_candidate(this.__wbg_ptr, ptr0, len0);
        return ret === Number.MAX_SAFE_INTEGER ? undefined : ret;
    }
    /**
     * The gate scalar `key` reads from the probe's host reading of one
     * state (`hidden`: `{layer: D values}`, the last `resid_post` row at
     * each probe layer), or `undefined` when the reading does not carry it.
     * @param {LayerVectors} hidden
     * @param {string} key
     * @returns {number | undefined}
     */
    gateValue(hidden, key) {
        const ptr0 = passStringToWasm0(key, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.geometryprobe_gateValue(this.__wbg_ptr, hidden, ptr0, len0);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        return ret[0] === 0 ? undefined : ret[1];
    }
    /**
     * @returns {boolean}
     */
    get hasSigma() {
        const ret = wasm.geometryprobe_hasSigma(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {boolean}
     */
    get injectNeutral() {
        const ret = wasm.geometryprobe_injectNeutral(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {boolean}
     */
    get isAffine() {
        const ret = wasm.geometryprobe_isAffine(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {number}
     */
    get labelScale() {
        const ret = wasm.geometryprobe_labelScale(this.__wbg_ptr);
        return ret;
    }
    /**
     * The probed layers, ascending.
     * @returns {Uint32Array}
     */
    get layers() {
        const ret = wasm.geometryprobe_layers(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * How many candidates a reading lists.
     * @returns {number}
     */
    get listed() {
        const ret = wasm.geometryprobe_listed(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * `−R·log τ` per candidate, if any.
     * @returns {Float32Array | undefined}
     */
    get logvolBias() {
        const ret = wasm.geometryprobe_logvolBias(this.__wbg_ptr);
        let v1;
        if (ret[0] !== 0) {
            v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
            wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        }
        return v1;
    }
    /**
     * @returns {string}
     */
    get name() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.geometryprobe_name(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Attach `manifold` as the probe `name` under `whitener`, which must
     * cover every fitted layer (`WhitenerError` otherwise). `topN` is the
     * nearest count (default 3; negative counts back from the candidates).
     * @param {string} name
     * @param {Manifold} manifold
     * @param {Whitener} whitener
     * @param {number | null} [topN]
     */
    constructor(name, manifold, whitener, topN) {
        _assertClass(manifold, Manifold);
        _assertClass(whitener, Whitener);
        const val2 = +(isLikeNone(topN) ? Number.MAX_SAFE_INTEGER : (topN) >> 0);
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.geometryprobe_new(ptr0, len0, manifold.__wbg_ptr, whitener.__wbg_ptr, val2);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        GeometryProbeFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * The probe's host reading of one state (`hidden`: `{layer: D values}`;
     * the read sees the probe layers among them), as the Python binding's
     * `read` returns it. `warm` carries a curved probe's feet from the
     * previous sequential read (its `feet`, aligned with the layers this
     * read sees); without it the foot solve starts cold.
     * @param {LayerVectors} hidden
     * @param {GeometryReadOptions | null} [options]
     * @param {ArrayLike<number>[] | null} [warm]
     * @returns {GeometryReading}
     */
    read(hidden, options, warm) {
        const ret = wasm.geometryprobe_read(this.__wbg_ptr, hidden, isLikeNone(options) ? 0 : addToExternrefTable0(options), isLikeNone(warm) ? 0 : addToExternrefTable0(warm));
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Each candidate's soft-assignment bandwidth `τ`, if any.
     * @returns {Float32Array | undefined}
     */
    get tau() {
        const ret = wasm.geometryprobe_tau(this.__wbg_ptr);
        let v1;
        if (ret[0] !== 0) {
            v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
            wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        }
        return v1;
    }
    /**
     * The requested nearest count.
     * @returns {number}
     */
    get topN() {
        const ret = wasm.geometryprobe_topN(this.__wbg_ptr);
        return ret;
    }
}
if (Symbol.dispose) GeometryProbe.prototype[Symbol.dispose] = GeometryProbe.prototype.free;

/**
 * One fitted layer's per-node reduced covariances, streamed: what
 * `Manifold.covarianceAccumulator` returns. Append the layer's rows in node
 * order, then hand `finalize()` to `Manifold.fitSigmaField`.
 */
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
}
if (Symbol.dispose) GroupedReducedCovarianceAccumulator.prototype[Symbol.dispose] = GroupedReducedCovarianceAccumulator.prototype.free;

/**
 * Packed head write Gram kernel ready for melatonin's standalone `runCustomWgsl`.
 */
export class HeadGramKernel {
    static __wrap(ptr) {
        const obj = Object.create(HeadGramKernel.prototype);
        obj.__wbg_ptr = ptr;
        HeadGramKernelFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        HeadGramKernelFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_headgramkernel_free(ptr, 0);
    }
    /**
     * @returns {string}
     */
    get entryPoint() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.headgramkernel_entryPoint(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * @returns {Float32Array}
     */
    get params() {
        const ret = wasm.headgramkernel_params(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {string}
     */
    get source() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.headgramkernel_source(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * @returns {number}
     */
    get stateLen() {
        const ret = wasm.headgramkernel_stateLen(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Uint32Array}
     */
    get uniforms() {
        const ret = wasm.headgramkernel_uniforms(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {Uint32Array}
     */
    get workgroups() {
        const ret = wasm.headgramkernel_workgroups(this.__wbg_ptr);
        return ret;
    }
}
if (Symbol.dispose) HeadGramKernel.prototype[Symbol.dispose] = HeadGramKernel.prototype.free;

/**
 * A per-layer neutral whitener: the eigenbasis of the rows' covariance,
 * its eigenvalues and inverse scales, and the ridge drowse's rule picks.
 */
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
}
if (Symbol.dispose) MahalanobisWhitener.prototype[Symbol.dispose] = MahalanobisWhitener.prototype.free;

/**
 * A manifold held in wasm memory: fitted here (with its provenance, and
 * the σ-field stage a curved fit leaves pending when `fitGeometry` had no
 * rows) or built from a store's parts.
 */
export class Manifold {
    static __wrap(ptr) {
        const obj = Object.create(Manifold.prototype);
        obj.__wbg_ptr = ptr;
        ManifoldFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    static __unwrap(jsValue) {
        if (!(jsValue instanceof Manifold)) {
            return 0;
        }
        return jsValue.__destroy_into_raw();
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
     * A second handle on the same manifold ([`crate::share`]).
     * @returns {Manifold}
     */
    __share() {
        const ret = wasm.manifold___share(this.__wbg_ptr);
        return Manifold.__wrap(ret);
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
     * A stored manifold from its parts (`drowse._core.Manifold(...)`'s
     * arguments); its `provenance` is `null`.
     * @param {ManifoldParts} parts
     * @returns {Manifold}
     */
    static fromParts(parts) {
        const ret = wasm.manifold_fromParts(parts);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Manifold.__wrap(ret[0]);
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
     * `topology_candidates`, `diagnostics`, `spectral_knobs`; `null` for a
     * manifold built from parts.
     * @returns {object | null}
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

/**
 * A program as melatonin hook-program wire v1: `json` and `buffers` for
 * `prepareHooksFromWire`, and how to drive the prepared program.
 */
export class MelatoninWire {
    static __wrap(ptr) {
        const obj = Object.create(MelatoninWire.prototype);
        obj.__wbg_ptr = ptr;
        MelatoninWireFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        MelatoninWireFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_melatoninwire_free(ptr, 0);
    }
    /**
     * Each action's control (reads are control 0, always on).
     * @returns {Uint32Array}
     */
    get actionControls() {
        const ret = wasm.melatoninwire_actionControls(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Whether each action (`1`) is a write's last-row form, active when its
     * control fires on the last row alone.
     * @returns {Uint8Array}
     */
    get actionLast() {
        const ret = wasm.melatoninwire_actionLast(this.__wbg_ptr);
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * The `f32` payloads the JSON's `*_buf_idx` fields index.
     * @returns {Float32Array[]}
     */
    get buffers() {
        const ret = wasm.melatoninwire_buffers(this.__wbg_ptr);
        return ret;
    }
    /**
     * The action ids each control gates, by control.
     * @returns {number[][]}
     */
    get controlActions() {
        const ret = wasm.melatoninwire_controlActions(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * The wire JSON, `{"format": 1, "actions": [...]}`.
     * @returns {string}
     */
    get json() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.melatoninwire_json(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * melatonin's active mask (`1` active) for a forward whose controls
     * fire as `frame` (`Program.frame`'s fire codes).
     * @param {Uint8Array | boolean[]} frame
     * @returns {Uint8Array}
     */
    mask(frame) {
        const ptr0 = passArray8ToWasm0(frame, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.melatoninwire_mask(this.__wbg_ptr, ptr0, len0);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v2 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v2;
    }
    /**
     * The number of actions (melatonin action ids `0..numActions`).
     * @returns {number}
     */
    get numActions() {
        const ret = wasm.melatoninwire_numActions(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Where each program read lands, parallel to `Program.reads()`.
     * @returns {WireRead[]}
     */
    reads() {
        const ret = wasm.melatoninwire_reads(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * The state slots the wire declares in its JSON's `state_slots`.
     * @returns {WireState[]}
     */
    get state() {
        const ret = wasm.melatoninwire_state(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
}
if (Symbol.dispose) MelatoninWire.prototype[Symbol.dispose] = MelatoninWire.prototype.free;

/**
 * A lowered steering program.
 */
export class Program {
    static __wrap(ptr) {
        const obj = Object.create(Program.prototype);
        obj.__wbg_ptr = ptr;
        ProgramFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ProgramFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_program_free(ptr, 0);
    }
    /**
     * The controls, `controls[0]` always-on.
     * @returns {Control[]}
     */
    get controls() {
        const ret = wasm.program_controls(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @returns {number}
     */
    get dModel() {
        const ret = wasm.program_dModel(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get format() {
        const ret = wasm.program_format(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Where each control fires in one forward, as fire codes (`0` off, `1`
     * every row, `2` the last row alone), from the prefill flag, the
     * thinking phase, `genStep` (the index of the generated token the
     * forward produces: 0 for the prefill, whose last row samples the first
     * token, 1 for the first decode step), the last forward's gate scores (a
     * missing one leaves its gate shut), `endsPrompt` (a prefill whose last
     * row is the prompt's last position, generated position 0) and `rows`
     * (the forward's row count; 0 when unknown).
     * @param {boolean} prefill
     * @param {boolean} thinking
     * @param {number} genStep
     * @param {GateScores | null} [scores]
     * @param {boolean} [endsPrompt]
     * @param {number} [rows]
     * @returns {Uint8Array}
     */
    frame(prefill, thinking, genStep, scores, endsPrompt, rows) {
        const val1 = +prefill;
        const val2 = +thinking;
        const val3 = +genStep;
        const val4 = +(isLikeNone(rows) ? Number.MAX_SAFE_INTEGER : (rows) >>> 0);
        const ret = wasm.program_frame(this.__wbg_ptr, val1, val2, val3, isLikeNone(scores) ? 0 : addToExternrefTable0(scores), isLikeNone(endsPrompt) ? 0xFFFFFF : endsPrompt ? 1 : 0, val4);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v5 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v5;
    }
    /**
     * The program `toJson` wrote, checked so it executes as safely as a
     * composed one (a `RequestError` otherwise).
     * @param {string} text
     * @returns {Program}
     */
    static fromJson(text) {
        const ptr0 = passStringToWasm0(text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.program_fromJson(ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Program.__wrap(ret[0]);
    }
    /**
     * The probe keys the gated controls read, in first-use order.
     * @returns {string[]}
     */
    get gateKeys() {
        const ret = wasm.program_gateKeys(this.__wbg_ptr);
        var v1 = getArrayJsValueFromWasm0(ret[0], ret[1]);
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Each gate key's source, in `gateKeys` order.
     * @returns {GateSource[]}
     */
    gateSources() {
        const ret = wasm.program_gateSources(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * No writes at all.
     * @returns {boolean}
     */
    get isEmpty() {
        const ret = wasm.program_isEmpty(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * The steered layers, ascending.
     * @returns {Uint32Array}
     */
    layers() {
        const ret = wasm.program_layers(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * The sparse neurons whose down columns `toMelatoninWire` needs, by
     * layer: `{layer: [neuron, ...]}`.
     * @returns {Record<number, number[]>}
     */
    melatoninDownNeeded() {
        const ret = wasm.program_melatoninDownNeeded(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @returns {number}
     */
    get nLayers() {
        const ret = wasm.program_nLayers(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Pack the `index`-th residual write at `layer` (default 0; it must be
     * curved) for melatonin's WGSL kernel.
     * @param {number} layer
     * @param {number | null} [index]
     * @returns {CurvedKernel}
     */
    packCurved(layer, index) {
        const ret = wasm.program_packCurved(this.__wbg_ptr, layer, isLikeNone(index) ? Number.MAX_SAFE_INTEGER : (index) >>> 0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * What the program reads back, one read per gated probe in first-use
     * order.
     * @returns {ReadOp[]}
     */
    reads() {
        const ret = wasm.program_reads(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * One foot length per curved write's state.
     * @returns {Uint32Array}
     */
    get stateLens() {
        const ret = wasm.program_stateLens(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Emit a combined melatonin hook-program wire v1 running unit-activity
     * replay reducers ahead of this steering program's writes.
     * @param {ActivityPlan} plan
     * @param {MelatoninSites} sites
     * @param {SparseDown | null} [sparseDown]
     * @returns {ActivityWire}
     */
    toActivityWire(plan, sites, sparseDown) {
        const ret = wasm.program_toActivityWire(this.__wbg_ptr, plan, sites, isLikeNone(sparseDown) ? 0 : addToExternrefTable0(sparseDown));
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ActivityWire.__wrap(ret[0]);
    }
    /**
     * The program as versioned, byte-stable JSON
     * (`constants().PROGRAM_JSON_VERSION`): the same text from every
     * binding on every platform.
     * @returns {string}
     */
    toJson() {
        let deferred2_0;
        let deferred2_1;
        try {
            const ret = wasm.program_toJson(this.__wbg_ptr);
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
     * The program as melatonin hook-program wire v1 on the model `sites`
     * describes; `sparseDown` holds the columns `melatoninDownNeeded`
     * lists (`{layer: {neuron: D values}}`).
     * @param {MelatoninSites} sites
     * @param {SparseDown | null} [sparseDown]
     * @returns {MelatoninWire}
     */
    toMelatoninWire(sites, sparseDown) {
        const ret = wasm.program_toMelatoninWire(this.__wbg_ptr, sites, isLikeNone(sparseDown) ? 0 : addToExternrefTable0(sparseDown));
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return MelatoninWire.__wrap(ret[0]);
    }
}
if (Symbol.dispose) Program.prototype[Symbol.dispose] = Program.prototype.free;

/**
 * How a unit tap's last-row readback becomes its gate value, as drowse's
 * torch tap reads it (drowse-core's `reads::unit_gate`).
 */
export class UnitGate {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        UnitGateFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_unitgate_free(ptr, 0);
    }
    /**
     * @returns {string}
     */
    get kind() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.unitgate_kind(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * `kind` a unit namespace; `scale` `[plus, minus]` for a neuron or an
     * attention neuron, `[scale]` for an expert or a head; a head's square
     * `gram` (row-major, or its rows) and its normed mixer output's
     * `[dim, eps]`.
     * @param {string} kind
     * @param {ArrayLike<number>} scale
     * @param {ArrayLike<number> | ArrayLike<number>[] | null} [gram]
     * @param {[number, number] | null} [norm]
     */
    constructor(kind, scale, gram, norm) {
        const ptr0 = passStringToWasm0(kind, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.unitgate_new(ptr0, len0, scale, isLikeNone(gram) ? 0 : addToExternrefTable0(gram), isLikeNone(norm) ? 0 : addToExternrefTable0(norm));
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        UnitGateFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @returns {Float64Array}
     */
    get scale() {
        const ret = wasm.unitgate_scale(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * The gate value of the unit's readback `act` (a neuron's one value, a
     * head's row); `proj` is the last row of `attn.proj` for a head behind a
     * normed mixer output.
     * @param {ArrayLike<number>} act
     * @param {ArrayLike<number> | null} [proj]
     * @returns {number}
     */
    value(act, proj) {
        const ret = wasm.unitgate_value(this.__wbg_ptr, act, isLikeNone(proj) ? 0 : addToExternrefTable0(proj));
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0];
    }
}
if (Symbol.dispose) UnitGate.prototype[Symbol.dispose] = UnitGate.prototype.free;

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
    static __unwrap(jsValue) {
        if (!(jsValue instanceof Whitener)) {
            return 0;
        }
        return jsValue.__destroy_into_raw();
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
     * A second handle on the same whitener ([`crate::share`]).
     * @returns {Whitener}
     */
    __share() {
        const ret = wasm.whitener___share(this.__wbg_ptr);
        return Whitener.__wrap(ret);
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
 * An affine `%` term's push: `{basis: {layer: rows}, coords: {layer:
 * coordinates}}`, which `addPush` takes back.
 * @param {Manifold} manifold
 * @param {Position} position
 * @returns {{ basis: Record<number, Float64Array[]>; coords: Record<number, Float64Array> }}
 */
export function affineManifoldPush(manifold, position) {
    _assertClass(manifold, Manifold);
    const ret = wasm.affineManifoldPush(manifold.__wbg_ptr, position);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * The digest of the elicitation prompts, in order
 * (`baseline_prompts_sha256`).
 * @param {ElicitationPrompt[]} prompts
 * @returns {string}
 */
export function baselinePromptsSha256(prompts) {
    let deferred2_0;
    let deferred2_1;
    try {
        const ret = wasm.baselinePromptsSha256(prompts);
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
 * Build an unsteered unit-activity replay wire.
 * @param {ActivityPlan} plan
 * @returns {ActivityWire}
 */
export function buildActivityWire(plan) {
    const ret = wasm.buildActivityWire(plan);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return ActivityWire.__wrap(ret[0]);
}

/**
 * The built-in grammar called `name` (`gemma2`, `gemma3`, `qwen3`,
 * `qwen3_5`, `smollm2`), or `null`.
 * @param {string} name
 * @returns {TurnGrammar | null}
 */
export function builtinGrammar(name) {
    const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.builtinGrammar(ptr0, len0);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * The built-in grammars' names, sorted.
 * @returns {string[]}
 */
export function builtinGrammarNames() {
    const ret = wasm.builtinGrammarNames();
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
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
 * The digest of a fit's rendered rows (`capture_render_sha256`):
 * `nodeSizes[i]` rows belong to node `i`, in order. Throws `ValueError`
 * when the rows do not fill the partition, a row is empty or a position
 * falls outside its row.
 * @param {ArrayLike<number>} node_sizes
 * @param {PreparedCaptureRow[]} rows
 * @returns {string}
 */
export function captureRenderSha256(node_sizes, rows) {
    let deferred2_0;
    let deferred2_1;
    try {
        const ret = wasm.captureRenderSha256(node_sizes, rows);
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
 * The whole capture identity (`capture_sha256`): the render digest bound
 * to `modelFingerprint`, exactly the string the fit's sidecar records as
 * `model_fingerprint`.
 * @param {string} capture_render_sha256
 * @param {string} model_fingerprint
 * @returns {string}
 */
export function captureSha256(capture_render_sha256, model_fingerprint) {
    let deferred4_0;
    let deferred4_1;
    try {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(capture_render_sha256, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(model_fingerprint, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.captureSha256(ptr0, len0, ptr1, len1);
        var ptr3 = ret[0];
        var len3 = ret[1];
        if (ret[3]) {
            ptr3 = 0; len3 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred4_0 = ptr3;
        deferred4_1 = len3;
        return getStringFromWasm0(ptr3, len3);
    } finally {
        wasm.__wbindgen_free(deferred4_0, deferred4_1, 1);
    }
}

/**
 * The capture identity's version: what a fitted sidecar's
 * `capture_version` records beside the digests below.
 * @returns {number}
 */
export function captureVersion() {
    const ret = wasm.captureVersion();
    return ret >>> 0;
}

/**
 * The grammar's, composition's and the read side's constants, by their
 * Python names.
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
 * Row means per node: `offsets` (length nodes + 1) splits the `rows`
 * row-major rows of width `columns` into consecutive groups.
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
 * `layer / (nLayers − 1)`, 0 for a one-layer model.
 * @param {number} layer
 * @param {number} nLayers
 * @returns {number}
 */
export function layerDepth(layer, nLayers) {
    const ret = wasm.layerDepth(layer, nLayers);
    return ret;
}

/**
 * `[w_S, w_R]` for every layer of an `nLayers` model under the S→R band
 * (default `[0.15, 0.35]`).
 * @param {number} nLayers
 * @param {number | null} [lo]
 * @param {number | null} [hi]
 * @returns {[number, number][]}
 */
export function lensKindWeights(nLayers, lo, hi) {
    const ret = wasm.lensKindWeights(nLayers, !isLikeNone(lo), isLikeNone(lo) ? 0 : lo, !isLikeNone(hi), isLikeNone(hi) ? 0 : hi);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * `w_S` at each of `layers`, normalized over them (all zeros when none
 * has S weight).
 * @param {ArrayLike<number>} layers
 * @param {number} nLayers
 * @param {number | null} [lo]
 * @param {number | null} [hi]
 * @returns {Float64Array}
 */
export function lensSWeights(layers, nLayers, lo, hi) {
    const ret = wasm.lensSWeights(layers, nLayers, !isLikeNone(lo), isLikeNone(lo) ? 0 : lo, !isLikeNone(hi), isLikeNone(hi) ? 0 : hi);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
    return v1;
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
 * Pack one layer's head write Gram kernel for melatonin's `runCustomWgsl`.
 * @param {number} nHeads
 * @param {number} headDim
 * @param {number} dModel
 * @param {HeadGramOptions | null} [options]
 * @returns {HeadGramKernel}
 */
export function packHeadGram(nHeads, headDim, dModel, options) {
    const val1 = +nHeads;
    const val2 = +headDim;
    const val3 = +dModel;
    const ret = wasm.packHeadGram(val1, val2, val3, isLikeNone(options) ? 0 : addToExternrefTable0(options));
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return HeadGramKernel.__wrap(ret[0]);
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
 * A verbatim gate key as `{probe, channel}`.
 * @param {string} key
 * @returns {GateRef}
 */
export function parseGateRef(key) {
    const ptr0 = passStringToWasm0(key, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.parseGateRef(ptr0, len0);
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
 * A lens atom's read covectors `{layer: D values}` raised to its steering
 * profile `{layer: Σu}` under `whitener` (`WhitenerError` unless it covers
 * every layer).
 * @param {string} name
 * @param {Whitener} whitener
 * @param {LayerVectors} reads
 * @returns {Record<number, Float64Array>}
 */
export function raiseReads(name, whitener, reads) {
    _assertClass(whitener, Whitener);
    const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.raiseReads(ptr0, len0, whitener.__wbg_ptr, reads);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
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
 * A template-less base model's `Label: text` render (`genThinking` is
 * ignored: a marker render has no thinking section).
 * @param {Scene} scene
 * @returns {Prompt}
 */
export function renderMarkers(scene) {
    const ret = wasm.renderMarkers(scene);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * Stitch `scene` through `grammar`. Throws `SceneRenderError`,
 * `SceneThinkingUnsupportedError` or `InvalidRoleError` as Python raises
 * them.
 * @param {TurnGrammar} grammar
 * @param {Scene} scene
 * @returns {Prompt}
 */
export function renderPrompt(grammar, scene) {
    const ret = wasm.renderPrompt(grammar, scene);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * The header text for a role slug: `_` as a space, cased like `caseFrom`.
 * @param {string} case_from
 * @param {string} role
 * @returns {string}
 */
export function renderRoleLabel(case_from, role) {
    let deferred3_0;
    let deferred3_1;
    try {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(case_from, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(role, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.renderRoleLabel(ptr0, len0, ptr1, len1);
        deferred3_0 = ret[0];
        deferred3_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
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
 * The assistant role a scope's entries imply, and the notes to warn with.
 * @param {ScopeEntry[]} entries
 * @returns {{ role: string | null; notes: string[] }}
 */
export function resolveScopeRole(entries) {
    const ret = wasm.resolveScopeRole(entries);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * What generating into `genSeat` stops on: `stop` plus that seat's close
 * when it differs from the assistant's.
 * @param {TurnGrammar} grammar
 * @param {string[] | null | undefined} stop
 * @param {string} gen_seat
 * @returns {string[] | null}
 */
export function seatStopStrings(grammar, stop, gen_seat) {
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = isLikeNone(stop) ? 0 : passArrayJsValueToWasm0(stop, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passStringToWasm0(gen_seat, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__externref_drop_slice(ptr0, len0); wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
        throw e;
    }
    const ret = wasm.seatStopStrings(grammar, ptr0, len0, ptr1, len1);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * The layers a term's `{…}` clause selects, or `null` for all it is
 * fitted at.
 * @param {string} term
 * @param {ArrayLike<number>} fitted
 * @param {LayerScope} layers
 * @param {number} nLayers
 * @returns {number[] | null}
 */
export function selectTermLayers(term, fitted, layers, nLayers) {
    const val2 = +nLayers;
    const ptr0 = passStringToWasm0(term, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.selectTermLayers(ptr0, len0, fitted, layers, val2);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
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
 * `sqrt(s² + (0.25·base)²)` per entry.
 * @param {Float32Array | number[]} table
 * @param {number} base
 * @returns {Float32Array}
 */
export function softScale(table, base) {
    const val2 = +base;
    const ptr0 = passArrayF32ToWasm0(table, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.softScale(ptr0, len0, val2);
    var v3 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
    return v3;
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
 * Where a term acts, weighed alone (the term editor's depth strip).
 * @param {string} name
 * @param {TermSource} source
 * @param {LayerScope} layers
 * @param {number} nLayers
 * @param {LayerVectors} means
 * @param {Whitener | null} [whitener]
 * @returns {TermLayers}
 */
export function termLayers(name, source, layers, nLayers, means, whitener) {
    const val2 = +nLayers;
    const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.termLayers(ptr0, len0, source, layers, val2, means, isLikeNone(whitener) ? 0 : addToExternrefTable0(whitener));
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
 * Whether `control` fires at one position (`scores` by probe key): a
 * prompt position (`prefill`) or generated position `genStep` (0 is the
 * prompt's last position, which samples the first generated token).
 * @param {Control} control
 * @param {boolean} prefill
 * @param {boolean} thinking
 * @param {number} genStep
 * @param {Map<string, number> | Record<string, number> | null} [scores]
 * @returns {boolean}
 */
export function triggerFires(control, prefill, thinking, genStep, scores) {
    const val1 = +prefill;
    const val2 = +thinking;
    const val3 = +genStep;
    const ret = wasm.triggerFires(control, val1, val2, val3, isLikeNone(scores) ? 0 : addToExternrefTable0(scores));
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return ret[0] !== 0;
}

/**
 * A table's typical scale: the median of its positive entries (0 if none).
 * @param {Float32Array | number[]} table
 * @returns {number}
 */
export function typicalScale(table) {
    const ptr0 = passArrayF32ToWasm0(table, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.typicalScale(ptr0, len0);
    return ret;
}

/**
 * One unit kind's reading scales over a model's layers: each layer's
 * `act_top` table to its soft scales. `neutral` floors a layer's base at
 * the model's typical scale.
 * @param {Float32Array[]} tables
 * @param {boolean} neutral
 * @returns {Float32Array[]}
 */
export function unitReadingScales(tables, neutral) {
    const ret = wasm.unitReadingScales(tables, neutral);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * Throw `UnsupportedProbeChannelError` when a `family` (`geometry`,
 * `lens`, `sae`, `units`) probe never produces the channel `key` reads.
 * @param {string} key
 * @param {string} family
 */
export function validateGateChannel(key, family) {
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passStringToWasm0(key, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passStringToWasm0(family, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
        throw e;
    }
    const ret = wasm.validateGateChannel(ptr0, len0, ptr1, len1);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

/**
 * Throw `InvalidRoleError` unless `role` is a role slug, `[a-z0-9._-]+`.
 * @param {string} role
 */
export function validateRole(role) {
    const ptr0 = passStringToWasm0(role, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.validateRole(ptr0, len0);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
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
        __wbg_instanceof_DataView_c848a927e99fc10e: function(arg0) {
            let result;
            try {
                result = arg0 instanceof DataView;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_Float32Array_94718abab7dc1d7f: function(arg0) {
            let result;
            try {
                result = arg0 instanceof Float32Array;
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
        __wbg_isView_7c4f5a7c257b3a84: function(arg0) {
            const ret = ArrayBuffer.isView(arg0);
            return ret;
        },
        __wbg_iterator_e4c5e8f68ada7b58: function() {
            const ret = Symbol.iterator;
            return ret;
        },
        __wbg_keys_105f5c0857898f84: function(arg0) {
            const ret = Object.keys(arg0);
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
        __wbg_length_6e9d2869242cabf3: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_length_b03a0fabb109b1e9: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_manifold_unwrap: function(arg0) {
            const ret = Manifold.__unwrap(arg0);
            return ret;
        },
        __wbg_new_13de428334042d26: function(arg0) {
            const ret = new Uint8Array(arg0);
            return ret;
        },
        __wbg_new_22589e9be6cca455: function(arg0) {
            const ret = new Float64Array(arg0);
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
        __wbg_new_787c6ba65fdb1b00: function(arg0) {
            const ret = new Float32Array(arg0);
            return ret;
        },
        __wbg_new_cd4348290afae586: function() {
            const ret = new Object();
            return ret;
        },
        __wbg_new_from_slice_3512352010266e02: function(arg0, arg1) {
            const ret = new Uint32Array(getArrayU32FromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_new_from_slice_355c10c5d8f2addb: function(arg0, arg1) {
            const ret = new Float32Array(getArrayF32FromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_new_from_slice_aaf85a9746711968: function(arg0, arg1) {
            const ret = new Float64Array(getArrayF64FromWasm0(arg0, arg1));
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
        __wbg_of_e7ea0fcd535c1444: function(arg0, arg1) {
            const ret = Array.of(arg0, arg1);
            return ret;
        },
        __wbg_prototypesetcall_13162965d1fe7aa3: function(arg0, arg1, arg2) {
            Uint8Array.prototype.set.call(getArrayU8FromWasm0(arg0, arg1), arg2);
        },
        __wbg_prototypesetcall_22b1bb88c4ec5c5a: function(arg0, arg1, arg2) {
            Float32Array.prototype.set.call(getArrayF32FromWasm0(arg0, arg1), arg2);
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
        __wbg_whitener_unwrap: function(arg0) {
            const ret = Whitener.__unwrap(arg0);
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

const ActivityWireFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_activitywire_free(ptr, 1));
const ComposerFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_composer_free(ptr, 1));
const FitInputsFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_fitinputs_free(ptr, 1));
const GeometryProbeFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_geometryprobe_free(ptr, 1));
const GroupedReducedCovarianceAccumulatorFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_groupedreducedcovarianceaccumulator_free(ptr, 1));
const HeadGramKernelFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_headgramkernel_free(ptr, 1));
const MahalanobisWhitenerFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_mahalanobiswhitener_free(ptr, 1));
const ManifoldFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_manifold_free(ptr, 1));
const MelatoninWireFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_melatoninwire_free(ptr, 1));
const ProgramFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_program_free(ptr, 1));
const UnitGateFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_unitgate_free(ptr, 1));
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

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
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

function passArrayJsValueToWasm0(array, malloc) {
    const ptr = malloc(array.length * 4, 4) >>> 0;
    for (let i = 0; i < array.length; i++) {
        const add = addToExternrefTable0(array[i]);
        getDataViewMemory0().setUint32(ptr + 4 * i, add, true);
    }
    WASM_VECTOR_LEN = array.length;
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
