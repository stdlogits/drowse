// On-device per-layer head activity reducers for melatonin CustomWgsl hooks.
//
// Three entry points sharing the fixed `@group(0)` CustomHook ABI and one
// shared `"drowse.activity"` state slot:
//
// 1. `head_norms` (`blocks.{L}.attn.z`, `Workgroups::PerRow`, wg_size 128):
//    Computes `sqrt(max(0, z_h^T G_h z_h))` per head for every active node row
//    (dividing by `head_scale[h]` directly when `u4 != 0`, non-sandwich) and
//    writes the per-row values into `state[scratch_off + row * H + h]`.
//
// 2. `head_sandwich_scale` (`blocks.{L}.attn.proj`, `Workgroups::PerRow`,
//    wg_size 128, sandwich layers only):
//    Computes `r_ao = inverseSqrt(mean(attn_o[t]^2) + eps)` per active node
//    row and updates `state[scratch_off + row * H + h] *= r_ao / head_scale[h]`.
//
// 3. `head_peak_reduce` (`blocks.{L}.attn.z` non-sandwich or `attn.proj`
//    sandwich, `Explicit([ceil(H / 64), 1, 1])`, wg_size 64):
//    One thread per head walks active forward positions in ascending order,
//    updating running peaks (`strict >`, first row wins), requested traces,
//    and an optional population row from `state[scratch_off + row * H + h]`.

struct HookContext {
    batch: u32,
    seq_len: u32,
    dim: u32,
    pos_offset: u32,
    phase: u32,
    step: u32,
    pos_start: u32,
    pos_end: u32,
    n_pos: u32,
    n_rows: u32,
    grid_x: u32,
    flags: u32,
    u0: u32,
    u1: u32,
    u2: u32,
    u3: u32,
    u4: u32,
    u5: u32,
    u6: u32,
    u7: u32,
};

@group(0) @binding(0) var<storage, read_write> site_data: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookContext;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read> positions: array<u32>;

const NO_POP: u32 = 0xFFFFFFFFu;
const MAX_HEAD_DIM: u32 = 512u;

var<workgroup> sh_z: array<f32, 512>;
var<workgroup> sh_red: array<f32, 128>;

fn match_span_at(offset: u32, abs_pos: i32, n_spans: u32) -> i32 {
    if (abs_pos < 1) {
        return -1;
    }
    for (var s: u32 = 0u; s < n_spans; s = s + 1u) {
        let base = offset + s * 3u;
        let first_row = i32(params[base]);
        let rows = i32(params[base + 1u]);
        let first_pos = i32(params[base + 2u]);
        if (abs_pos >= first_pos && abs_pos < first_pos + rows) {
            return first_row + (abs_pos - first_pos);
        }
    }
    return -1;
}

fn any_span_overlaps_at(offset: u32, n_spans: u32) -> bool {
    let fwd_lo = max(i32(ctx.pos_offset), 1);
    let fwd_hi = i32(ctx.pos_offset + ctx.seq_len);
    if (fwd_lo >= fwd_hi) {
        return false;
    }
    for (var s: u32 = 0u; s < n_spans; s = s + 1u) {
        let base = offset + s * 3u;
        let rows = i32(params[base + 1u]);
        let first_pos = i32(params[base + 2u]);
        let span_lo = max(first_pos, 1);
        let span_hi = first_pos + rows;
        if (max(fwd_lo, span_lo) < min(fwd_hi, span_hi)) {
            return true;
        }
    }
    return false;
}

fn reduce_128(tid: u32, val: f32) -> f32 {
    sh_red[tid] = val;
    workgroupBarrier();
    if (tid < 64u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 64u]; }
    workgroupBarrier();
    if (tid < 32u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 2u]; }
    workgroupBarrier();
    if (tid == 0u) { sh_red[0] = sh_red[0] + sh_red[1]; }
    workgroupBarrier();
    return sh_red[0];
}

// Uniforms:
//   u0: n_heads (H)
//   u1: head_dim (hd <= 512)
//   u2: scratch_off
//   u3: n_spans
//   u4: apply_scale (1 = divide by head_scale[h]; 0 = raw norm for sandwich)
// Params:
//   [0 .. 3*n_spans):                 spans (first_row, rows, first_pos)
//   [3*n_spans .. +H):                head_scale[0..H] (pre-clamped >= 1e-6)
//   [3*n_spans + H .. +H*hd*hd):      grams[H, hd, hd] row-major
@compute @workgroup_size(128, 1, 1)
fn head_norms(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row_idx = wg.y * ctx.grid_x + wg.x;
    if (row_idx >= ctx.n_rows) {
        return;
    }
    let tid = lid.x;
    let n_heads = ctx.u0;
    let hd = ctx.u1;
    let scratch_off = ctx.u2;
    let n_spans = ctx.u3;
    let apply_scale = ctx.u4;

    let t = positions[row_idx];
    let abs_pos = i32(ctx.pos_offset + t);
    let row = match_span_at(0u, abs_pos, n_spans);
    let in_span = row >= 0;

    let z_base = t * ctx.dim;
    let scale_base = 3u * n_spans;
    let gram_base = scale_base + n_heads;

    for (var h: u32 = 0u; h < n_heads; h = h + 1u) {
        if (in_span) {
            let zh_off = z_base + h * hd;
            for (var i: u32 = tid; i < hd; i = i + 128u) {
                sh_z[i] = site_data[zh_off + i];
            }
        }
        workgroupBarrier();

        var partial: f32 = 0.0f;
        if (in_span) {
            let g_off = gram_base + h * hd * hd;
            for (var i: u32 = tid; i < hd; i = i + 128u) {
                var acc: f32 = 0.0f;
                let row_off = g_off + i * hd;
                for (var j: u32 = 0u; j < hd; j = j + 1u) {
                    acc = acc + params[row_off + j] * sh_z[j];
                }
                partial = partial + sh_z[i] * acc;
            }
        }
        let quad = reduce_128(tid, partial);

        if (in_span && tid == 0u) {
            var val = sqrt(max(0.0f, quad));
            if (apply_scale != 0u) {
                val = val / params[scale_base + h];
            }
            state[scratch_off + u32(row) * n_heads + h] = val;
        }
        workgroupBarrier();
    }
}

// Uniforms:
//   u0: n_heads (H)
//   u1: scratch_off
//   u2: n_spans
// Params:
//   [0]:                              eps (attn_out_norm.eps)
//   [1 .. 1 + 3*n_spans):             spans (first_row, rows, first_pos)
//   [1 + 3*n_spans .. +H):            head_scale[0..H] (pre-clamped >= 1e-6)
@compute @workgroup_size(128, 1, 1)
fn head_sandwich_scale(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row_idx = wg.y * ctx.grid_x + wg.x;
    if (row_idx >= ctx.n_rows) {
        return;
    }
    let tid = lid.x;
    let n_heads = ctx.u0;
    let scratch_off = ctx.u1;
    let n_spans = ctx.u2;

    let t = positions[row_idx];
    let abs_pos = i32(ctx.pos_offset + t);
    let row = match_span_at(1u, abs_pos, n_spans);
    let in_span = row >= 0;

    var partial: f32 = 0.0f;
    if (in_span) {
        let base = t * ctx.dim;
        for (var c: u32 = tid; c < ctx.dim; c = c + 128u) {
            let v = site_data[base + c];
            partial = partial + v * v;
        }
    }
    let sum_sq = reduce_128(tid, partial);

    if (in_span) {
        let r_ao = inverseSqrt(sum_sq / f32(ctx.dim) + params[0]);
        let scale_base = 1u + 3u * n_spans;
        let dst = scratch_off + u32(row) * n_heads;
        for (var h: u32 = tid; h < n_heads; h = h + 128u) {
            state[dst + h] = (state[dst + h] * r_ao) / params[scale_base + h];
        }
    }
}

// Uniforms:
//   u0: n_heads (H)
//   u1: n_node_rows
//   u2: peak_off    (offset in `state` to head `peak_val[H]`; `peak_row_p1[H]` at `peak_off + H`)
//   u3: traces_off
//   u4: pop_off     (0xFFFFFFFF if none)
//   u5: pop_row     (0xFFFFFFFF if none)
//   u6: scratch_off
//   u7: (n_spans & 0xFFFFu) | ((n_layer_traces & 0xFFFFu) << 16u)
// Params:
//   [0 .. 3*n_spans):                 spans (first_row, rows, first_pos)
//   [3*n_spans .. +2*n_layer_traces): layer head traces (head_idx, global_trace_slot)
@compute @workgroup_size(64, 1, 1)
fn head_peak_reduce(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n_heads = ctx.u0;
    let h = gid.x;
    if (h >= n_heads) {
        return;
    }
    let n_spans = ctx.u7 & 0xFFFFu;
    if (!any_span_overlaps_at(0u, n_spans)) {
        return;
    }
    // Keep binding 0 statically referenced under explicit CustomHook pipeline layout.
    let _site_len = arrayLength(&site_data);

    let n_node_rows = ctx.u1;
    let peak_off = ctx.u2;
    let traces_off = ctx.u3;
    let pop_off = ctx.u4;
    let pop_row = ctx.u5;
    let scratch_off = ctx.u6;
    let n_layer_traces = (ctx.u7 >> 16u) & 0xFFFFu;

    let trace_base = 3u * n_spans;
    var my_trace_slot: i32 = -1;
    for (var k: u32 = 0u; k < n_layer_traces; k = k + 1u) {
        let head_idx = u32(params[trace_base + 2u * k]);
        if (head_idx == h) {
            my_trace_slot = i32(params[trace_base + 2u * k + 1u]);
            break;
        }
    }

    var best_val = state[peak_off + h];
    var best_row_p1 = state[peak_off + n_heads + h];
    var best_rk = select(-1.0f, abs(best_val), best_row_p1 > 0.0f);
    var changed = false;

    for (var p_idx: u32 = 0u; p_idx < ctx.n_pos; p_idx = p_idx + 1u) {
        let t = positions[p_idx];
        let abs_pos = i32(ctx.pos_offset + t);
        let row = match_span_at(0u, abs_pos, n_spans);
        if (row < 0) {
            continue;
        }
        let val = state[scratch_off + u32(row) * n_heads + h];
        let rk = abs(val);
        if (rk > best_rk) {
            best_val = val;
            best_row_p1 = f32(u32(row) + 1u);
            best_rk = rk;
            changed = true;
        }
        if (my_trace_slot >= 0) {
            state[traces_off + u32(my_trace_slot) * n_node_rows + u32(row)] = val;
        }
        if (pop_off != NO_POP && u32(row) == pop_row) {
            state[pop_off + h] = val;
        }
    }

    if (changed) {
        state[peak_off + h] = best_val;
        state[peak_off + n_heads + h] = best_row_p1;
    }
}
