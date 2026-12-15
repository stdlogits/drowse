// On-device per-layer neuron activity reducer for melatonin CustomWgsl hooks.
//
// Reads `blocks.{L}.mlp.act` (`site_data`: `[1, seq_len, d_ff]`) without
// modifying it, scales each coordinate by its signed-pole reading scale, and
// updates running per-neuron peaks (`strict >`, first row wins), requested
// per-token traces, and an optional population row in the shared `state` slot.
//
// Dispatch: `Explicit([ceil(d_ff / 256), 1, 1])`, `@workgroup_size(256, 1, 1)`.
//
// Uniforms (`HookContext.u0..u7`):
//   u0: d_ff
//   u1: n_node_rows
//   u2: peak_off    (offset in `state` to `peak_val[d_ff]`; `peak_row_p1[d_ff]` at `peak_off + d_ff`)
//   u3: traces_off  (offset in `state` to global trace table `[n_traces, n_node_rows]`)
//   u4: pop_off     (offset in `state` to neuron population `[d_ff]`, or 0xFFFFFFFF if none)
//   u5: pop_row     (node row index for population, or 0xFFFFFFFF if none)
//   u6: n_spans
//   u7: n_layer_traces
//
// Params (`@binding(2)`, flat `f32`):
//   [0 .. 3*n_spans):                       spans (first_row, rows, first_pos)
//   [3*n_spans .. +2*n_layer_traces):       layer traces (unit_idx, global_trace_slot)
//   [off_scales .. +d_ff):                  scale_plus[0..d_ff]  (pre-clamped >= 1e-6)
//   [off_scales + d_ff .. +2*d_ff):         scale_minus[0..d_ff] (pre-clamped >= 1e-6)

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

fn match_span(abs_pos: i32, n_spans: u32) -> i32 {
    if (abs_pos < 1) {
        return -1;
    }
    for (var s: u32 = 0u; s < n_spans; s = s + 1u) {
        let base = s * 3u;
        let first_row = i32(params[base]);
        let rows = i32(params[base + 1u]);
        let first_pos = i32(params[base + 2u]);
        if (abs_pos >= first_pos && abs_pos < first_pos + rows) {
            return first_row + (abs_pos - first_pos);
        }
    }
    return -1;
}

fn any_span_overlaps(n_spans: u32) -> bool {
    let fwd_lo = max(i32(ctx.pos_offset), 1);
    let fwd_hi = i32(ctx.pos_offset + ctx.seq_len);
    if (fwd_lo >= fwd_hi) {
        return false;
    }
    for (var s: u32 = 0u; s < n_spans; s = s + 1u) {
        let base = s * 3u;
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

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d_ff = ctx.u0;
    let u = gid.x;
    if (u >= d_ff) {
        return;
    }
    let n_spans = ctx.u6;
    if (!any_span_overlaps(n_spans)) {
        return;
    }

    let n_node_rows = ctx.u1;
    let peak_off = ctx.u2;
    let traces_off = ctx.u3;
    let pop_off = ctx.u4;
    let pop_row = ctx.u5;
    let n_layer_traces = ctx.u7;

    let trace_base = 3u * n_spans;
    var my_trace_slot: i32 = -1;
    for (var k: u32 = 0u; k < n_layer_traces; k = k + 1u) {
        let unit_idx = u32(params[trace_base + 2u * k]);
        if (unit_idx == u) {
            my_trace_slot = i32(params[trace_base + 2u * k + 1u]);
            break;
        }
    }

    let scale_base = trace_base + 2u * n_layer_traces;
    let s_pos = params[scale_base + u];
    let s_neg = params[scale_base + d_ff + u];

    var best_val = state[peak_off + u];
    var best_row_p1 = state[peak_off + d_ff + u];
    var best_rk = select(-1.0f, abs(best_val), best_row_p1 > 0.0f);
    var changed = false;

    for (var p_idx: u32 = 0u; p_idx < ctx.n_pos; p_idx = p_idx + 1u) {
        let t = positions[p_idx];
        let abs_pos = i32(ctx.pos_offset + t);
        let row = match_span(abs_pos, n_spans);
        if (row < 0) {
            continue;
        }
        let act = site_data[t * ctx.dim + u];
        let sc = select(s_neg, s_pos, act >= 0.0f);
        let val = act / sc;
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
            state[pop_off + u] = val;
        }
    }

    if (changed) {
        state[peak_off + u] = best_val;
        state[peak_off + d_ff + u] = best_row_p1;
    }
}
