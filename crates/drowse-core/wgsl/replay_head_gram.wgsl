// On-device per-layer head write Gram matrix builder for standalone
// `melatonin.run_custom_wgsl`.
//
// Given `site_data` holding one layer's output-projection head slices `o` of
// shape `[n_heads * head_dim, d_model]` (`o[h, a, k] = W_O[k, h * hd + a]`,
// as returned by `model.head_weights(L, 0..H)["o"]`), optional post-attention
// sandwich norm gain `params = gamma[0..d_model]`, and optional LayerNorm
// centring (`centred` flag: subtracts each column's mean over `d_model` before
// multiplying by `gamma`, matching `drowse.model.units.head_write_matrix`),
// computes symmetric Gram matrices:
//
//   G[h, a, b] = sum_{k=0..d_model-1} M[h, a, k] * M[h, b, k]
//   M[h, r, k] = (o[h, r, k] - mean(o[h, r, :])) * gamma[k]
//
// written into `state[0 .. n_heads * head_dim * head_dim]`.
//
// Dispatch: `Explicit([ceil(hd / 16), ceil(hd / 16), n_heads])`,
//           `@workgroup_size(16, 16, 1)`.
//
// Uniforms (`HookContext.u0..u4`):
//   u0: n_heads (H)
//   u1: head_dim (hd)
//   u2: d_model (D)
//   u3: flags (bit 0 = has_gamma, bit 1 = centred)
//   u4: n_k_tiles = ceil(d_model / 16)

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

var<workgroup> sh_a: array<f32, 256>;
var<workgroup> sh_b: array<f32, 256>;
var<workgroup> sh_mean_a: array<f32, 16>;
var<workgroup> sh_mean_b: array<f32, 16>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n_heads = ctx.u0;
    let hd = ctx.u1;
    let d_model = ctx.u2;
    let flags = ctx.u3;
    let n_k_tiles = ctx.u4;

    let h = wg.z;
    if (h >= n_heads) {
        return;
    }
    let _pos_len = arrayLength(&positions);

    let tile_a = wg.y * 16u;
    let tile_b = wg.x * 16u;
    let ly = lid.y;
    let lx = lid.x;
    let row_a = tile_a + ly;
    let row_b_load = tile_b + ly;
    let col_b = tile_b + lx;
    let head_row_base = h * hd;

    let has_gamma = (flags & 1u) != 0u;
    let centred = (flags & 2u) != 0u;

    if (centred) {
        var sa: f32 = 0.0f;
        if (row_a < hd) {
            let base_a = (head_row_base + row_a) * d_model;
            for (var k: u32 = lx; k < d_model; k = k + 16u) {
                sa = sa + site_data[base_a + k];
            }
        }
        sh_a[ly * 16u + lx] = sa;

        var sb: f32 = 0.0f;
        if (row_b_load < hd) {
            let base_b = (head_row_base + row_b_load) * d_model;
            for (var k: u32 = lx; k < d_model; k = k + 16u) {
                sb = sb + site_data[base_b + k];
            }
        }
        sh_b[ly * 16u + lx] = sb;
        workgroupBarrier();

        if (lx == 0u) {
            var tot_a: f32 = 0.0f;
            var tot_b: f32 = 0.0f;
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                tot_a = tot_a + sh_a[ly * 16u + i];
                tot_b = tot_b + sh_b[ly * 16u + i];
            }
            sh_mean_a[ly] = tot_a / f32(d_model);
            sh_mean_b[ly] = tot_b / f32(d_model);
        }
        workgroupBarrier();
    } else {
        if (lx == 0u) {
            sh_mean_a[ly] = 0.0f;
            sh_mean_b[ly] = 0.0f;
        }
        workgroupBarrier();
    }

    let mean_a = sh_mean_a[ly];
    let mean_b_load = sh_mean_b[ly];
    var acc: f32 = 0.0f;

    for (var kt: u32 = 0u; kt < n_k_tiles; kt = kt + 1u) {
        let k = kt * 16u + lx;
        var g: f32 = 1.0f;
        if (has_gamma && k < d_model) {
            g = params[k];
        }

        var va: f32 = 0.0f;
        if (row_a < hd && k < d_model) {
            va = (site_data[(head_row_base + row_a) * d_model + k] - mean_a) * g;
        }
        sh_a[ly * 16u + lx] = va;

        var vb: f32 = 0.0f;
        if (row_b_load < hd && k < d_model) {
            vb = (site_data[(head_row_base + row_b_load) * d_model + k] - mean_b_load) * g;
        }
        sh_b[ly * 16u + lx] = vb;
        workgroupBarrier();

        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            acc = acc + sh_a[ly * 16u + i] * sh_b[lx * 16u + i];
        }
        workgroupBarrier();
    }

    if (row_a < hd && col_b < hd) {
        state[h * hd * hd + row_a * hd + col_b] = acc;
    }
}
