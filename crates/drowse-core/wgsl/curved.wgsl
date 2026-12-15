// Curved manifold steering kernel for melatonin (`CustomWgsl`, `PerRow`).
//
// One workgroup (WORKGROUP_SIZE = 128 threads) processes one selected
// `(batch, pos)` row of `resid_post`:
//   1. Cooperative reductions across `dim`: `||h||^2`, `q = h * P^T - mp`,
//      and `h_basis = h * B^T` (works for any `dim`, including `dim < 256`).
//   2. Thread 0 runs the curved steering kernel: cold/warm Gauss-Newton (LM)
//      foot solve, domain translate, fused RBF jets, principal-angle residual
//      transport (closed form for n <= 2, one-sided Jacobi SVD for n = 3..4),
//      optional sigma-tube collapse, reduced-space soft norm cap, and stores
//      the pre-slide foot + warm flag when this workgroup is the last row.
//   3. Cooperative write: `h' = (h + delta * B) * cap`.
//
// Parameter buffer (`params`, f32) layout is defined and verified by
// `crates/drowse-core/src/curved_wgsl.rs`.

const WORKGROUP_SIZE: u32 = 128u;
const MAX_RANK: u32 = 128u;
const RANK_TILES: u32 = 32u; // MAX_RANK / 4, the most tiles `ctx.u0` may ask for
const HOOK_FLAG_COLD: u32 = 1u; // `ctx.flags` bit 0: this forward starts a sequence

const PI: f32 = 3.14159265358979323846;
const TAU: f32 = 6.28318530717958647692;
const SQRT2: f32 = 1.41421356237309504880;
const SQRT6: f32 = 2.44948974278317809820;

const DIAG_FLOOR: f32 = 1e-9;
const ROTATE_EPS: f32 = 1e-6;
const SPHERE_POLE_EPS: f32 = 1e-6;

// Domain tags matching `curved_wgsl.rs`.
const DOMAIN_CUSTOM: u32 = 0u;
const DOMAIN_BOX: u32 = 1u;
const DOMAIN_SPHERE: u32 = 2u;
const DOMAIN_KLEIN: u32 = 3u;
const DOMAIN_PROJECTIVE: u32 = 4u;

// Fixed header indices in `params` (64 floats total).
const H_DOMAIN_KIND: u32 = 0u;
const H_N: u32 = 1u;
const H_M: u32 = 2u;
const H_RANK: u32 = 3u;
const H_K_NODES: u32 = 4u;
const H_D_MODEL: u32 = 5u;
const H_COLD_STEPS: u32 = 6u;
const H_WARM_STEPS: u32 = 7u;
const H_HAS_SIGMA: u32 = 8u;
const H_ALONG: u32 = 9u;
const H_ONTO: u32 = 10u;
const H_NORM_CAP: u32 = 11u;
const H_DAMPING: u32 = 12u;
const H_OFF_MEAN_PROJ: u32 = 13u;
const H_OFF_BASIS_GRAM: u32 = 14u;
const H_OFF_NODE_PARAMS: u32 = 15u;
const H_OFF_RBF_WEIGHTS: u32 = 16u;
const H_OFF_POLY_COEFFS: u32 = 17u;
const H_OFF_SIGMA_RBF: u32 = 18u;
const H_OFF_SIGMA_POLY: u32 = 19u;
const H_OFF_READ: u32 = 20u;
const H_OFF_BASIS: u32 = 21u;
// Indices 22..24 reserved (0.0).
const H_TARGET: u32 = 24u;       // 4 floats
const H_ORIGIN: u32 = 28u;       // 4 floats
const H_COORD_OFFSET: u32 = 32u; // 8 floats
const H_COORD_SCALE: u32 = 40u;  // 8 floats
const H_BOX_AXES: u32 = 48u;     // 4 * 4 floats: [periodic, period, lo, hi]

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
    // The action's uniform scalars (bytes 48..80): u0 = ceil(rank / 4), the
    // reduction's tile count; u1..u7 unused.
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

// Workgroup scratch (~10.5 KiB total, well inside WebGPU's 16 KiB floor).
var<workgroup> sh_scratch: array<f32, 1024>; // 8 slots * 128 threads
var<workgroup> sh_q: array<f32, 128>;
var<workgroup> sh_h_basis: array<f32, 128>;
var<workgroup> sh_delta: array<f32, 128>;
var<workgroup> sh_val: array<f32, 128>;
var<workgroup> sh_hn: array<f32, 128>;
var<workgroup> sh_j_old: array<f32, 512>; // MAX_RANK * 4
var<workgroup> sh_j_new: array<f32, 512>; // MAX_RANK * 4
var<workgroup> sh_norm_pre_sq: f32;
var<workgroup> sh_cap: f32;

// ---------------------------------------------------------------- helpers ---

fn wgsl_remainder(a: f32, b: f32) -> f32 {
    return a - b * floor(a / b);
}

fn dot_arr8(a: array<f32, 8>, b: array<f32, 8>, len: u32) -> f32 {
    var acc: f32 = 0.0;
    for (var i: u32 = 0u; i < len; i = i + 1u) {
        acc = acc + a[i] * b[i];
    }
    return acc;
}

// ----------------------------------------------------------- sphere math ---

fn sphere_embed(p: vec4<f32>, n: u32) -> array<f32, 8> {
    var out = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var running: f32 = 1.0;
    for (var k: u32 = 0u; k < n; k = k + 1u) {
        out[k] = running * cos(p[k]);
        running = running * sin(p[k]);
    }
    out[n] = running;
    return out;
}

fn sphere_clamp(p: vec4<f32>, n: u32) -> vec4<f32> {
    var out = p;
    for (var i: u32 = 0u; i + 1u < n; i = i + 1u) {
        out[i] = clamp(p[i], 0.0, PI);
    }
    out[n - 1u] = wgsl_remainder(p[n - 1u], TAU);
    return out;
}

fn sphere_unembed(e: array<f32, 8>, n: u32) -> vec4<f32> {
    var out = vec4<f32>(0.0);
    for (var k: u32 = 0u; k < n; k = k + 1u) {
        if (k + 1u < n) {
            var tail_sq: f32 = 0.0;
            for (var j: u32 = k + 1u; j <= n; j = j + 1u) {
                tail_sq = tail_sq + e[j] * e[j];
            }
            out[k] = atan2(sqrt(max(tail_sq, 0.0)), e[k]);
        } else {
            out[k] = atan2(e[n], e[n - 1u]);
        }
    }
    return out;
}

fn sphere_log(ea: array<f32, 8>, eb: array<f32, 8>, dim: u32) -> array<f32, 8> {
    var out = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let c = clamp(dot_arr8(ea, eb, dim), -1.0, 1.0);
    let omega = acos(c);
    var u = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var un_sq: f32 = 0.0;
    for (var i: u32 = 0u; i < dim; i = i + 1u) {
        let ui = eb[i] - c * ea[i];
        u[i] = ui;
        un_sq = un_sq + ui * ui;
    }
    let un = sqrt(max(un_sq, 0.0));
    if (un < 1e-9) {
        return out;
    }
    let scale = omega / un;
    for (var i: u32 = 0u; i < dim; i = i + 1u) {
        out[i] = scale * u[i];
    }
    return out;
}

fn sphere_transport(
    v: array<f32, 8>,
    ea: array<f32, 8>,
    eb: array<f32, 8>,
    dim: u32,
) -> array<f32, 8> {
    var out = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let c = dot_arr8(ea, eb, dim);
    let coeff = dot_arr8(v, eb, dim) / max(1.0 + c, 1e-9);
    for (var i: u32 = 0u; i < dim; i = i + 1u) {
        out[i] = v[i] - coeff * (ea[i] + eb[i]);
    }
    return out;
}

fn sphere_exp(ea: array<f32, 8>, v: array<f32, 8>, dim: u32) -> array<f32, 8> {
    let theta = sqrt(max(dot_arr8(v, v, dim), 0.0));
    if (theta < 1e-9) {
        return ea;
    }
    let cs = cos(theta);
    let sn_over_t = sin(theta) / theta;
    var out = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var i: u32 = 0u; i < dim; i = i + 1u) {
        out[i] = cs * ea[i] + sn_over_t * v[i];
    }
    return out;
}

fn sphere_jacobian(p: vec4<f32>, n: u32) -> array<f32, 32> {
    var jac: array<f32, 32>;
    for (var idx: u32 = 0u; idx < 32u; idx = idx + 1u) {
        jac[idx] = 0.0;
    }
    var sins = vec4<f32>(0.0);
    var coss = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        var si = sin(p[i]);
        // At the clamped south pole (theta_k = pi), sin(f32::PI) is ~-8.74e-8
        // in fp32 vs ~1.22e-16 in f64; the 1e-9 LM diagonal floor then amplifies
        // that representation residual into an O(100) spurious azimuth step.
        // Snapping polar |sin(theta_k)| < 1e-6 to 0 matches the f64 reference.
        if (i + 1u < n && abs(si) < SPHERE_POLE_EPS) {
            si = 0.0;
        }
        sins[i] = si;
        coss[i] = cos(p[i]);
    }
    for (var k: u32 = 0u; k <= n; k = k + 1u) {
        for (var l: u32 = 0u; l < n; l = l + 1u) {
            var val: f32 = 0.0;
            if (k < n) {
                if (l > k) {
                    continue;
                }
                if (l == k) {
                    var prefix: f32 = 1.0;
                    for (var i: u32 = 0u; i < k; i = i + 1u) {
                        prefix = prefix * sins[i];
                    }
                    val = -prefix * sins[k];
                } else {
                    var term: f32 = 1.0;
                    for (var i: u32 = 0u; i < k; i = i + 1u) {
                        term = term * select(sins[i], coss[l], i == l);
                    }
                    val = term * coss[k];
                }
            } else {
                var term: f32 = 1.0;
                for (var i: u32 = 0u; i < n; i = i + 1u) {
                    term = term * select(sins[i], coss[l], i == l);
                }
                val = term;
            }
            jac[k * n + l] = val;
        }
    }
    return jac;
}

// ------------------------------------------------------------ klein math ---

fn klein_clamp(p: vec4<f32>) -> vec4<f32> {
    let u = p.x;
    let v = p.y;
    let turns = floor(u / TAU);
    let sign = 1.0 - 2.0 * wgsl_remainder(turns, 2.0);
    return vec4<f32>(wgsl_remainder(u, TAU), wgsl_remainder(sign * v, TAU), 0.0, 0.0);
}

// Returns vec3(du, dv, sign) for the shortest lift from clamped `a` to `b`.
fn klein_lift(a: vec4<f32>, b: vec4<f32>) -> vec3<f32> {
    let turns_arr = array<f32, 3>(0.0, -1.0, 1.0);
    var best = vec3<f32>(0.0, 0.0, 1.0);
    var best_d2: f32 = 1e38;
    for (var i: u32 = 0u; i < 3u; i = i + 1u) {
        let turns = turns_arr[i];
        let sign = 1.0 - 2.0 * wgsl_remainder(turns, 2.0);
        let du = b.x + TAU * turns - a.x;
        let dv = wgsl_remainder(sign * b.y - a.y + PI, TAU) - PI;
        let d2 = du * du + dv * dv;
        if (d2 < best_d2) {
            best_d2 = d2;
            best = vec3<f32>(du, dv, sign);
        }
    }
    return best;
}

// ------------------------------------------------------- projective math ---

fn canonical_vec3(v: vec3<f32>) -> vec3<f32> {
    let ax = abs(v.x);
    let ay = abs(v.y);
    let az = abs(v.z);
    var max_a = ax;
    var pv = v.x;
    if (ay > max_a) {
        max_a = ay;
        pv = v.y;
    }
    if (az > max_a) {
        pv = v.z;
    }
    return select(v, -v, pv < 0.0);
}

struct CoverFrame {
    v: vec3<f32>,
    f0: vec3<f32>,
    f1: vec3<f32>,
};

fn projective_cover_frame(p: vec4<f32>) -> CoverFrame {
    let e = sphere_embed(p, 2u);
    let v = canonical_vec3(vec3<f32>(e[0], e[1], e[2]));
    var axis = vec3<f32>(1.0, 0.0, 0.0);
    var min_a = abs(v.x);
    if (abs(v.y) < min_a) {
        min_a = abs(v.y);
        axis = vec3<f32>(0.0, 1.0, 0.0);
    }
    if (abs(v.z) < min_a) {
        axis = vec3<f32>(0.0, 0.0, 1.0);
    }
    let raw_f0 = cross(v, axis);
    let f0 = raw_f0 / max(length(raw_f0), 1e-12);
    let f1 = cross(v, f0);
    return CoverFrame(v, f0, f1);
}

fn veronese(v: vec3<f32>) -> array<f32, 8> {
    let x = v.x;
    let y = v.y;
    let z = v.z;
    return array<f32, 8>(
        (x * x - y * y) / SQRT2,
        (x * x + y * y - 2.0 * z * z) / SQRT6,
        SQRT2 * x * y,
        SQRT2 * x * z,
        SQRT2 * y * z,
        0.0,
        0.0,
        0.0,
    );
}

fn projective_clamp_vec3(v: vec3<f32>) -> vec4<f32> {
    let c = canonical_vec3(v);
    let e = array<f32, 8>(c.x, c.y, c.z, 0.0, 0.0, 0.0, 0.0, 0.0);
    return sphere_clamp(sphere_unembed(e, 2u), 2u);
}

// ------------------------------------------------------ domain dispatch ---

fn domain_embed(domain_kind: u32, n: u32, p: vec4<f32>) -> array<f32, 8> {
    var out = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    if (domain_kind == DOMAIN_CUSTOM) {
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            out[i] = p[i];
        }
        return out;
    }
    if (domain_kind == DOMAIN_BOX) {
        var o: u32 = 0u;
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            let base = H_BOX_AXES + i * 4u;
            let periodic = params[base] != 0.0;
            if (periodic) {
                let w = TAU / params[base + 1u];
                out[o] = cos(w * p[i]);
                out[o + 1u] = sin(w * p[i]);
                o = o + 2u;
            } else {
                out[o] = p[i];
                o = o + 1u;
            }
        }
        return out;
    }
    if (domain_kind == DOMAIN_SPHERE) {
        return sphere_embed(p, n);
    }
    if (domain_kind == DOMAIN_KLEIN) {
        let u = p.x;
        let v = p.y;
        let radius = 2.0 + cos(v);
        out[0] = radius * cos(u);
        out[1] = radius * sin(u);
        out[2] = sin(v) * cos(0.5 * u);
        out[3] = sin(v) * sin(0.5 * u);
        return out;
    }
    // DOMAIN_PROJECTIVE
    let s = sphere_embed(p, 2u);
    return veronese(vec3<f32>(s[0], s[1], s[2]));
}

fn domain_normalized(domain_kind: u32, n: u32, m: u32, p: vec4<f32>) -> array<f32, 8> {
    var e = domain_embed(domain_kind, n, p);
    for (var j: u32 = 0u; j < m; j = j + 1u) {
        e[j] = (e[j] - params[H_COORD_OFFSET + j]) / params[H_COORD_SCALE + j];
    }
    return e;
}

// `diag(1 / coord_scale) * tangent_jacobian(p)` as row-major `m x n` in 32 floats.
fn domain_scaled_tangent_jac(domain_kind: u32, n: u32, m: u32, p: vec4<f32>) -> array<f32, 32> {
    var jac: array<f32, 32>;
    for (var idx: u32 = 0u; idx < 32u; idx = idx + 1u) {
        jac[idx] = 0.0;
    }
    if (domain_kind == DOMAIN_CUSTOM) {
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            jac[i * n + i] = 1.0;
        }
    } else if (domain_kind == DOMAIN_BOX) {
        var o: u32 = 0u;
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            let base = H_BOX_AXES + i * 4u;
            let periodic = params[base] != 0.0;
            if (periodic) {
                let w = TAU / params[base + 1u];
                jac[o * n + i] = -w * sin(w * p[i]);
                jac[(o + 1u) * n + i] = w * cos(w * p[i]);
                o = o + 2u;
            } else {
                jac[o * n + i] = 1.0;
                o = o + 1u;
            }
        }
    } else if (domain_kind == DOMAIN_SPHERE) {
        jac = sphere_jacobian(p, n);
    } else if (domain_kind == DOMAIN_KLEIN) {
        let u = p.x;
        let v = p.y;
        let radius = 2.0 + cos(v);
        let su = sin(u);
        let cu = cos(u);
        let sv = sin(v);
        let cv = cos(v);
        let su2 = sin(0.5 * u);
        let cu2 = cos(0.5 * u);
        jac[0] = -radius * su;
        jac[1] = -sv * cu;
        jac[2] = radius * cu;
        jac[3] = -sv * su;
        jac[4] = -0.5 * sv * su2;
        jac[5] = cv * cu2;
        jac[6] = 0.5 * sv * cu2;
        jac[7] = cv * su2;
    } else {
        // DOMAIN_PROJECTIVE: veronese_jacobian(v) [5x3] * [f0, f1] [3x2]
        let cf = projective_cover_frame(p);
        let x = cf.v.x;
        let y = cf.v.y;
        let z = cf.v.z;
        let f0 = cf.f0;
        let f1 = cf.f1;
        let r0 = vec3<f32>(SQRT2 * x, -SQRT2 * y, 0.0);
        let r1 = vec3<f32>(2.0 * x / SQRT6, 2.0 * y / SQRT6, -4.0 * z / SQRT6);
        let r2 = vec3<f32>(SQRT2 * y, SQRT2 * x, 0.0);
        let r3 = vec3<f32>(SQRT2 * z, 0.0, SQRT2 * x);
        let r4 = vec3<f32>(0.0, SQRT2 * z, SQRT2 * y);
        jac[0] = dot(r0, f0);
        jac[1] = dot(r0, f1);
        jac[2] = dot(r1, f0);
        jac[3] = dot(r1, f1);
        jac[4] = dot(r2, f0);
        jac[5] = dot(r2, f1);
        jac[6] = dot(r3, f0);
        jac[7] = dot(r3, f1);
        jac[8] = dot(r4, f0);
        jac[9] = dot(r4, f1);
    }
    for (var j: u32 = 0u; j < m; j = j + 1u) {
        let sc = params[H_COORD_SCALE + j];
        for (var l: u32 = 0u; l < n; l = l + 1u) {
            jac[j * n + l] = jac[j * n + l] / sc;
        }
    }
    return jac;
}

fn domain_clamp(domain_kind: u32, n: u32, p: vec4<f32>) -> vec4<f32> {
    if (domain_kind == DOMAIN_CUSTOM) {
        return p;
    }
    if (domain_kind == DOMAIN_BOX) {
        var out = p;
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            let base = H_BOX_AXES + i * 4u;
            if (params[base] != 0.0) {
                out[i] = wgsl_remainder(p[i], params[base + 1u]);
            } else {
                out[i] = clamp(p[i], params[base + 2u], params[base + 3u]);
            }
        }
        return out;
    }
    if (domain_kind == DOMAIN_SPHERE) {
        return sphere_clamp(p, n);
    }
    if (domain_kind == DOMAIN_KLEIN) {
        return klein_clamp(p);
    }
    // DOMAIN_PROJECTIVE
    let s = sphere_embed(p, 2u);
    return projective_clamp_vec3(vec3<f32>(s[0], s[1], s[2]));
}

fn domain_retract(domain_kind: u32, n: u32, p: vec4<f32>, step: vec4<f32>) -> vec4<f32> {
    if (domain_kind == DOMAIN_PROJECTIVE) {
        let cf = projective_cover_frame(p);
        let tangent = step.x * cf.f0 + step.y * cf.f1;
        let ea = array<f32, 8>(cf.v.x, cf.v.y, cf.v.z, 0.0, 0.0, 0.0, 0.0, 0.0);
        let tv = array<f32, 8>(tangent.x, tangent.y, tangent.z, 0.0, 0.0, 0.0, 0.0, 0.0);
        let moved = sphere_exp(ea, tv, 3u);
        return projective_clamp_vec3(vec3<f32>(moved[0], moved[1], moved[2]));
    }
    return domain_clamp(domain_kind, n, p + step);
}

fn domain_translate_foot(
    domain_kind: u32,
    n: u32,
    p: vec4<f32>,
    origin: vec4<f32>,
    tgt: vec4<f32>,
    frac: f32,
) -> vec4<f32> {
    if (domain_kind == DOMAIN_CUSTOM) {
        return p + frac * (tgt - origin);
    }
    if (domain_kind == DOMAIN_BOX) {
        var moved = p;
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            let base = H_BOX_AXES + i * 4u;
            var delta = tgt[i] - origin[i];
            if (params[base] != 0.0) {
                let period = params[base + 1u];
                let half = 0.5 * period;
                delta = wgsl_remainder(delta + half, period) - half;
            }
            moved[i] = p[i] + frac * delta;
        }
        return domain_clamp(DOMAIN_BOX, n, moved);
    }
    if (domain_kind == DOMAIN_SPHERE) {
        let dim = n + 1u;
        let ep = sphere_embed(p, n);
        let eo = sphere_embed(origin, n);
        let et = sphere_embed(tgt, n);
        let offset = sphere_transport(sphere_log(eo, et, dim), eo, ep, dim);
        var scaled = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for (var i: u32 = 0u; i < dim; i = i + 1u) {
            scaled[i] = frac * offset[i];
        }
        let moved = sphere_exp(ep, scaled, dim);
        return sphere_clamp(sphere_unembed(moved, n), n);
    }
    if (domain_kind == DOMAIN_KLEIN) {
        let co = klein_clamp(origin);
        let ct = klein_clamp(tgt);
        let cp = klein_clamp(p);
        let lift_ot = klein_lift(co, ct);
        let lift_op = klein_lift(co, cp);
        let moved = vec4<f32>(
            cp.x + frac * lift_ot.x,
            cp.y + frac * lift_ot.y * lift_op.z,
            0.0,
            0.0,
        );
        return klein_clamp(moved);
    }
    // DOMAIN_PROJECTIVE
    let so = sphere_embed(origin, 2u);
    let eo_v = canonical_vec3(vec3<f32>(so[0], so[1], so[2]));
    let sp = sphere_embed(p, 2u);
    var ep_v = canonical_vec3(vec3<f32>(sp[0], sp[1], sp[2]));
    if (dot(eo_v, ep_v) < 0.0) {
        ep_v = -ep_v;
    }
    let st = sphere_embed(tgt, 2u);
    var et_v = canonical_vec3(vec3<f32>(st[0], st[1], st[2]));
    if (dot(eo_v, et_v) < 0.0) {
        et_v = -et_v;
    }
    let eo = array<f32, 8>(eo_v.x, eo_v.y, eo_v.z, 0.0, 0.0, 0.0, 0.0, 0.0);
    let ep = array<f32, 8>(ep_v.x, ep_v.y, ep_v.z, 0.0, 0.0, 0.0, 0.0, 0.0);
    let et = array<f32, 8>(et_v.x, et_v.y, et_v.z, 0.0, 0.0, 0.0, 0.0, 0.0);
    let offset = sphere_transport(sphere_log(eo, et, 3u), eo, ep, 3u);
    let scaled = array<f32, 8>(
        frac * offset[0],
        frac * offset[1],
        frac * offset[2],
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    );
    let moved = sphere_exp(ep, scaled, 3u);
    return projective_clamp_vec3(vec3<f32>(moved[0], moved[1], moved[2]));
}

// ------------------------------------------------------------ RBF evals ---

// Value-only RBF into `sh_val[0..rank]`.
fn eval_rbf_value(emb: array<f32, 8>, m: u32, rank: u32, k_nodes: u32) {
    let off_np = u32(params[H_OFF_NODE_PARAMS]);
    let off_rw = u32(params[H_OFF_RBF_WEIGHTS]);
    let off_pc = u32(params[H_OFF_POLY_COEFFS]);

    for (var r: u32 = 0u; r < rank; r = r + 1u) {
        var acc = params[off_pc + r];
        for (var j: u32 = 0u; j < m; j = j + 1u) {
            acc = acc + emb[j] * params[off_pc + (j + 1u) * rank + r];
        }
        sh_val[r] = acc;
    }
    for (var k: u32 = 0u; k < k_nodes; k = k + 1u) {
        let np_base = off_np + k * m;
        var d2: f32 = 0.0;
        for (var j: u32 = 0u; j < m; j = j + 1u) {
            let diff = emb[j] - params[np_base + j];
            d2 = d2 + diff * diff;
        }
        let dist = sqrt(max(d2, 0.0));
        let phi = dist * dist * dist;
        let rw_base = off_rw + k * rank;
        for (var r: u32 = 0u; r < rank; r = r + 1u) {
            sh_val[r] = sh_val[r] + phi * params[rw_base + r];
        }
    }
}

// Scalar RBF for `log(sigma)` at `emb`.
fn eval_rbf_sigma(emb: array<f32, 8>, m: u32, k_nodes: u32) -> f32 {
    let off_np = u32(params[H_OFF_NODE_PARAMS]);
    let off_sr = u32(params[H_OFF_SIGMA_RBF]);
    let off_sp = u32(params[H_OFF_SIGMA_POLY]);

    var acc = params[off_sp];
    for (var j: u32 = 0u; j < m; j = j + 1u) {
        acc = acc + emb[j] * params[off_sp + j + 1u];
    }
    for (var k: u32 = 0u; k < k_nodes; k = k + 1u) {
        let np_base = off_np + k * m;
        var d2: f32 = 0.0;
        for (var j: u32 = 0u; j < m; j = j + 1u) {
            let diff = emb[j] - params[np_base + j];
            d2 = d2 + diff * diff;
        }
        let dist = sqrt(max(d2, 0.0));
        let phi = dist * dist * dist;
        acc = acc + phi * params[off_sr + k];
    }
    return acc;
}

// Fused RBF value (`sh_val[0..rank]`) and authoring Jacobian
// `j_auth = (jac / coord_scale) * tangent_jacobian(p)` (`rank x n`)
// written to `sh_j_new` if `write_new` else `sh_j_old`.
fn eval_rbf_jet_auth(
    emb: array<f32, 8>,
    t_mat: array<f32, 32>,
    n: u32,
    m: u32,
    rank: u32,
    k_nodes: u32,
    write_new: bool,
) {
    let off_np = u32(params[H_OFF_NODE_PARAMS]);
    let off_rw = u32(params[H_OFF_RBF_WEIGHTS]);
    let off_pc = u32(params[H_OFF_POLY_COEFFS]);

    for (var r: u32 = 0u; r < rank; r = r + 1u) {
        var v_acc = params[off_pc + r];
        var j_acc = vec4<f32>(0.0);
        for (var j: u32 = 0u; j < m; j = j + 1u) {
            let pc = params[off_pc + (j + 1u) * rank + r];
            v_acc = v_acc + emb[j] * pc;
            for (var l: u32 = 0u; l < n; l = l + 1u) {
                j_acc[l] = j_acc[l] + pc * t_mat[j * n + l];
            }
        }
        sh_val[r] = v_acc;
        let row_off = r * n;
        if (write_new) {
            for (var l: u32 = 0u; l < n; l = l + 1u) {
                sh_j_new[row_off + l] = j_acc[l];
            }
        } else {
            for (var l: u32 = 0u; l < n; l = l + 1u) {
                sh_j_old[row_off + l] = j_acc[l];
            }
        }
    }

    for (var k: u32 = 0u; k < k_nodes; k = k + 1u) {
        let np_base = off_np + k * m;
        var diff = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        var d2: f32 = 0.0;
        for (var j: u32 = 0u; j < m; j = j + 1u) {
            let dj = emb[j] - params[np_base + j];
            diff[j] = dj;
            d2 = d2 + dj * dj;
        }
        let dist = sqrt(max(d2, 0.0));
        let phi = dist * dist * dist;
        let c3d = 3.0 * dist;
        var g_auth = vec4<f32>(0.0);
        for (var l: u32 = 0u; l < n; l = l + 1u) {
            var s: f32 = 0.0;
            for (var j: u32 = 0u; j < m; j = j + 1u) {
                s = s + diff[j] * t_mat[j * n + l];
            }
            g_auth[l] = c3d * s;
        }
        let rw_base = off_rw + k * rank;
        if (write_new) {
            for (var r: u32 = 0u; r < rank; r = r + 1u) {
                let w = params[rw_base + r];
                sh_val[r] = sh_val[r] + phi * w;
                let row_off = r * n;
                for (var l: u32 = 0u; l < n; l = l + 1u) {
                    sh_j_new[row_off + l] = sh_j_new[row_off + l] + w * g_auth[l];
                }
            }
        } else {
            for (var r: u32 = 0u; r < rank; r = r + 1u) {
                let w = params[rw_base + r];
                sh_val[r] = sh_val[r] + phi * w;
                let row_off = r * n;
                for (var l: u32 = 0u; l < n; l = l + 1u) {
                    sh_j_old[row_off + l] = sh_j_old[row_off + l] + w * g_auth[l];
                }
            }
        }
    }
}

// ------------------------------------------------ small linear solve (<=4) ---

fn solve_small(a_in: array<f32, 16>, b_in: vec4<f32>, n: u32) -> vec4<f32> {
    var x = vec4<f32>(0.0);
    if (n == 1u) {
        x.x = b_in.x / a_in[0];
        return x;
    }
    if (n == 2u) {
        let a00 = a_in[0];
        let a01 = a_in[1];
        let a10 = a_in[2];
        let a11 = a_in[3];
        let det = a00 * a11 - a01 * a10;
        x.x = (a11 * b_in.x - a01 * b_in.y) / det;
        x.y = (a00 * b_in.y - a10 * b_in.x) / det;
        return x;
    }
    // Gaussian elimination with partial pivoting for n = 3..4.
    var a = a_in;
    var b = b_in;
    for (var col: u32 = 0u; col < n; col = col + 1u) {
        var pivot_row = col;
        var pivot_val = abs(a[col * n + col]);
        for (var row: u32 = col + 1u; row < n; row = row + 1u) {
            let candidate = abs(a[row * n + col]);
            if (candidate > pivot_val) {
                pivot_val = candidate;
                pivot_row = row;
            }
        }
        if (pivot_row != col) {
            for (var k: u32 = col; k < n; k = k + 1u) {
                let tmp = a[col * n + k];
                a[col * n + k] = a[pivot_row * n + k];
                a[pivot_row * n + k] = tmp;
            }
            let tb = b[col];
            b[col] = b[pivot_row];
            b[pivot_row] = tb;
        }
        let diag = a[col * n + col];
        if (abs(diag) < 1e-30) {
            continue;
        }
        for (var row: u32 = col + 1u; row < n; row = row + 1u) {
            let factor = a[row * n + col] / diag;
            for (var k: u32 = col + 1u; k < n; k = k + 1u) {
                a[row * n + k] = a[row * n + k] - factor * a[col * n + k];
            }
            b[row] = b[row] - factor * b[col];
        }
    }
    for (var rev: u32 = 0u; rev < n; rev = rev + 1u) {
        let row = n - 1u - rev;
        var sum = b[row];
        for (var k: u32 = row + 1u; k < n; k = k + 1u) {
            sum = sum - a[row * n + k] * x[k];
        }
        let diag = a[row * n + row];
        x[row] = select(0.0, sum / diag, abs(diag) >= 1e-30);
    }
    return x;
}

// -------------------------------------------------- LM / Gauss-Newton step ---

fn gn_step(
    domain_kind: u32,
    n: u32,
    m: u32,
    rank: u32,
    k_nodes: u32,
    p: vec4<f32>,
    damping: f32,
) -> vec4<f32> {
    let emb = domain_normalized(domain_kind, n, m, p);
    let t_mat = domain_scaled_tangent_jac(domain_kind, n, m, p);
    eval_rbf_jet_auth(emb, t_mat, n, m, rank, k_nodes, false);

    var jtj: array<f32, 16>;
    for (var idx: u32 = 0u; idx < 16u; idx = idx + 1u) {
        jtj[idx] = 0.0;
    }
    var jtr = vec4<f32>(0.0);

    for (var r: u32 = 0u; r < rank; r = r + 1u) {
        let resid = sh_val[r] - sh_q[r];
        let row_off = r * n;
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            let ji = sh_j_old[row_off + i];
            jtr[i] = jtr[i] + ji * resid;
            for (var j: u32 = i; j < n; j = j + 1u) {
                jtj[i * n + j] = jtj[i * n + j] + ji * sh_j_old[row_off + j];
            }
        }
    }
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        for (var j: u32 = 0u; j < i; j = j + 1u) {
            jtj[i * n + j] = jtj[j * n + i];
        }
        let diag = jtj[i * n + i];
        let reg = damping * max(diag, DIAG_FLOOR) + DIAG_FLOOR;
        jtj[i * n + i] = diag + reg;
    }

    let step = solve_small(jtj, jtr, n);
    return domain_retract(domain_kind, n, p, -step);
}

// ------------------------------------------------ principal-angle transport ---

fn orthonormalize_old(rank: u32, n: u32) {
    for (var col: u32 = 0u; col < n; col = col + 1u) {
        for (var prev: u32 = 0u; prev < col; prev = prev + 1u) {
            var c: f32 = 0.0;
            for (var r: u32 = 0u; r < rank; r = r + 1u) {
                c = c + sh_j_old[r * n + prev] * sh_j_old[r * n + col];
            }
            for (var r: u32 = 0u; r < rank; r = r + 1u) {
                sh_j_old[r * n + col] = sh_j_old[r * n + col] - c * sh_j_old[r * n + prev];
            }
        }
        var norm_sq: f32 = 0.0;
        for (var r: u32 = 0u; r < rank; r = r + 1u) {
            let v = sh_j_old[r * n + col];
            norm_sq = norm_sq + v * v;
        }
        let norm = sqrt(max(norm_sq, 0.0));
        if (norm > ROTATE_EPS) {
            let inv = 1.0 / norm;
            for (var r: u32 = 0u; r < rank; r = r + 1u) {
                sh_j_old[r * n + col] = sh_j_old[r * n + col] * inv;
            }
        } else {
            for (var r: u32 = 0u; r < rank; r = r + 1u) {
                sh_j_old[r * n + col] = 0.0;
            }
        }
    }
}

fn orthonormalize_new(rank: u32, n: u32) {
    for (var col: u32 = 0u; col < n; col = col + 1u) {
        for (var prev: u32 = 0u; prev < col; prev = prev + 1u) {
            var c: f32 = 0.0;
            for (var r: u32 = 0u; r < rank; r = r + 1u) {
                c = c + sh_j_new[r * n + prev] * sh_j_new[r * n + col];
            }
            for (var r: u32 = 0u; r < rank; r = r + 1u) {
                sh_j_new[r * n + col] = sh_j_new[r * n + col] - c * sh_j_new[r * n + prev];
            }
        }
        var norm_sq: f32 = 0.0;
        for (var r: u32 = 0u; r < rank; r = r + 1u) {
            let v = sh_j_new[r * n + col];
            norm_sq = norm_sq + v * v;
        }
        let norm = sqrt(max(norm_sq, 0.0));
        if (norm > ROTATE_EPS) {
            let inv = 1.0 / norm;
            for (var r: u32 = 0u; r < rank; r = r + 1u) {
                sh_j_new[r * n + col] = sh_j_new[r * n + col] * inv;
            }
        } else {
            for (var r: u32 = 0u; r < rank; r = r + 1u) {
                sh_j_new[r * n + col] = 0.0;
            }
        }
    }
}

fn transport_residual(rank: u32, n: u32) {
    orthonormalize_old(rank, n);
    orthonormalize_new(rank, n);

    // Overlap M = qa^T * qb (n x n).
    var m_mat: array<f32, 16>;
    var u_mat: array<f32, 16>;
    var v_mat: array<f32, 16>;
    for (var idx: u32 = 0u; idx < 16u; idx = idx + 1u) {
        m_mat[idx] = 0.0;
        u_mat[idx] = 0.0;
        v_mat[idx] = 0.0;
    }
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        for (var j: u32 = 0u; j < n; j = j + 1u) {
            var s: f32 = 0.0;
            for (var r: u32 = 0u; r < rank; r = r + 1u) {
                s = s + sh_j_old[r * n + i] * sh_j_new[r * n + j];
            }
            m_mat[i * n + j] = s;
        }
    }

    var sigma = vec4<f32>(0.0);

    if (n == 1u) {
        let c0 = m_mat[0];
        u_mat[0] = 1.0;
        v_mat[0] = select(-1.0, 1.0, c0 >= 0.0);
        sigma.x = clamp(abs(c0), 0.0, 1.0);
    } else if (n == 2u) {
        // Closed-form 2x2 SVD matching `inject.py::_principal_pairs_2d`.
        let g00 = m_mat[0] * m_mat[0] + m_mat[2] * m_mat[2];
        let g01 = m_mat[0] * m_mat[1] + m_mat[2] * m_mat[3];
        let g11 = m_mat[1] * m_mat[1] + m_mat[3] * m_mat[3];
        let theta = 0.5 * atan2(2.0 * g01, g00 - g11);
        let cs = cos(theta);
        let sn = sin(theta);
        // V columns: v0 = (cs, sn), v1 = (-sn, cs)
        v_mat[0] = cs;
        v_mat[1] = -sn;
        v_mat[2] = sn;
        v_mat[3] = cs;
        let mv0 = vec2<f32>(
            m_mat[0] * cs + m_mat[1] * sn,
            m_mat[2] * cs + m_mat[3] * sn,
        );
        let mv1 = vec2<f32>(
            -m_mat[0] * sn + m_mat[1] * cs,
            -m_mat[2] * sn + m_mat[3] * cs,
        );
        let s1 = length(mv0);
        let u0 = select(vec2<f32>(1.0, 0.0), mv0 / max(s1, ROTATE_EPS), s1 > ROTATE_EPS);
        let u0_perp = vec2<f32>(-u0.y, u0.x);
        let d2 = dot(u0_perp, mv1);
        let u1 = u0_perp * select(-1.0, 1.0, d2 >= 0.0);
        u_mat[0] = u0.x;
        u_mat[1] = u1.x;
        u_mat[2] = u0.y;
        u_mat[3] = u1.y;
        sigma.x = clamp(s1, 0.0, 1.0);
        sigma.y = clamp(abs(d2), 0.0, 1.0);
    } else {
        // One-sided Hestenes-Jacobi SVD for n = 3..4 (avoids M^T M squaring).
        var w_mat = m_mat;
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            v_mat[i * n + i] = 1.0;
        }
        for (var sweep: u32 = 0u; sweep < 10u; sweep = sweep + 1u) {
            for (var p: u32 = 0u; p < n; p = p + 1u) {
                for (var q: u32 = p + 1u; q < n; q = q + 1u) {
                    var alpha: f32 = 0.0;
                    var beta: f32 = 0.0;
                    var gamma: f32 = 0.0;
                    for (var k: u32 = 0u; k < n; k = k + 1u) {
                        let wp = w_mat[k * n + p];
                        let wq = w_mat[k * n + q];
                        alpha = alpha + wp * wp;
                        beta = beta + wq * wq;
                        gamma = gamma + wp * wq;
                    }
                    let thresh = 1e-12 * sqrt(max(alpha * beta, 0.0));
                    if (abs(gamma) <= max(thresh, 1e-20)) {
                        continue;
                    }
                    let zeta = (beta - alpha) / (2.0 * gamma);
                    let t = select(-1.0, 1.0, zeta >= 0.0) / (abs(zeta) + sqrt(1.0 + zeta * zeta));
                    let c = 1.0 / sqrt(1.0 + t * t);
                    let s = c * t;
                    for (var k: u32 = 0u; k < n; k = k + 1u) {
                        let wp = w_mat[k * n + p];
                        let wq = w_mat[k * n + q];
                        w_mat[k * n + p] = c * wp - s * wq;
                        w_mat[k * n + q] = s * wp + c * wq;
                        let vp = v_mat[k * n + p];
                        let vq = v_mat[k * n + q];
                        v_mat[k * n + p] = c * vp - s * vq;
                        v_mat[k * n + q] = s * vp + c * vq;
                    }
                }
            }
        }
        var valid = array<bool, 4>(false, false, false, false);
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            var s_sq: f32 = 0.0;
            for (var k: u32 = 0u; k < n; k = k + 1u) {
                let wk = w_mat[k * n + i];
                s_sq = s_sq + wk * wk;
            }
            let si = sqrt(max(s_sq, 0.0));
            sigma[i] = clamp(si, 0.0, 1.0);
            if (si > ROTATE_EPS) {
                let inv = 1.0 / si;
                for (var k: u32 = 0u; k < n; k = k + 1u) {
                    u_mat[k * n + i] = w_mat[k * n + i] * inv;
                }
                valid[i] = true;
            }
        }
        // Complete any zero-singular-value U columns to an orthonormal basis.
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            if (valid[i]) {
                continue;
            }
            var found = false;
            for (var cand: u32 = 0u; cand < n; cand = cand + 1u) {
                if (found) {
                    break;
                }
                var e = vec4<f32>(0.0);
                e[cand] = 1.0;
                for (var prev: u32 = 0u; prev < n; prev = prev + 1u) {
                    if (!valid[prev]) {
                        continue;
                    }
                    var proj: f32 = 0.0;
                    for (var k: u32 = 0u; k < n; k = k + 1u) {
                        proj = proj + u_mat[k * n + prev] * e[k];
                    }
                    for (var k: u32 = 0u; k < n; k = k + 1u) {
                        e[k] = e[k] - proj * u_mat[k * n + prev];
                    }
                }
                var e_sq: f32 = 0.0;
                for (var k: u32 = 0u; k < n; k = k + 1u) {
                    e_sq = e_sq + e[k] * e[k];
                }
                let e_norm = sqrt(max(e_sq, 0.0));
                if (e_norm > 1e-3) {
                    let inv = 1.0 / e_norm;
                    for (var k: u32 = 0u; k < n; k = k + 1u) {
                        u_mat[k * n + i] = e[k] * inv;
                    }
                    valid[i] = true;
                    found = true;
                }
            }
        }
    }

    // Lift principal vectors in place: a = qa * U (in sh_j_old), b = qb * V (in sh_j_new).
    for (var r: u32 = 0u; r < rank; r = r + 1u) {
        let row_off = r * n;
        var row_a = vec4<f32>(0.0);
        var row_b = vec4<f32>(0.0);
        for (var k: u32 = 0u; k < n; k = k + 1u) {
            row_a[k] = sh_j_old[row_off + k];
            row_b[k] = sh_j_new[row_off + k];
        }
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            var sa: f32 = 0.0;
            var sb: f32 = 0.0;
            for (var k: u32 = 0u; k < n; k = k + 1u) {
                sa = sa + row_a[k] * u_mat[k * n + i];
                sb = sb + row_b[k] * v_mat[k * n + i];
            }
            sh_j_old[row_off + i] = sa;
            sh_j_new[row_off + i] = sb;
        }
    }

    // Planar rotations accumulated in `sh_delta` (free during transport), then added to `sh_hn`.
    for (var r: u32 = 0u; r < rank; r = r + 1u) {
        sh_delta[r] = 0.0;
    }
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        let c = sigma[i];
        var norm_a_sq: f32 = 0.0;
        var norm_b_sq: f32 = 0.0;
        var perp_sq: f32 = 0.0;
        for (var r: u32 = 0u; r < rank; r = r + 1u) {
            let ai = sh_j_old[r * n + i];
            let bi = sh_j_new[r * n + i];
            let pi = bi - c * ai;
            norm_a_sq = norm_a_sq + ai * ai;
            norm_b_sq = norm_b_sq + bi * bi;
            perp_sq = perp_sq + pi * pi;
        }
        let perp_norm = sqrt(max(perp_sq, 0.0));
        let non_degen = (norm_a_sq > 0.25) && (norm_b_sq > 0.25);
        // For unit principal pairs, ||b - c*a|| == sin(theta) without the
        // sqrt(1 - c^2) fp32 cancellation near c = 1 (eliminates ~1e-4 identity noise).
        let s_trig = sqrt(max(1.0 - c * c, 0.0));
        let s = select(s_trig, min(perp_norm, 1.0), non_degen);
        if (s <= ROTATE_EPS) {
            continue;
        }
        let inv_pn = 1.0 / max(perp_norm, ROTATE_EPS);
        var alpha: f32 = 0.0;
        var beta: f32 = 0.0;
        for (var r: u32 = 0u; r < rank; r = r + 1u) {
            let ai = sh_j_old[r * n + i];
            let ni = (sh_j_new[r * n + i] - c * ai) * inv_pn;
            let hr = sh_hn[r];
            alpha = alpha + ai * hr;
            beta = beta + ni * hr;
        }
        let cm1 = select(c - 1.0, -(s * s) / (1.0 + c), non_degen);
        let d_a = cm1 * alpha - s * beta;
        let d_n = s * alpha + cm1 * beta;
        for (var r: u32 = 0u; r < rank; r = r + 1u) {
            let ai = sh_j_old[r * n + i];
            let ni = (sh_j_new[r * n + i] - c * ai) * inv_pn;
            sh_delta[r] = sh_delta[r] + d_a * ai + d_n * ni;
        }
    }
    for (var r: u32 = 0u; r < rank; r = r + 1u) {
        sh_hn[r] = sh_hn[r] + sh_delta[r];
    }
}

// ------------------------------------------------ single-thread row solve ---

fn solve_curved_row(row: u32) {
    let domain_kind = u32(params[H_DOMAIN_KIND]);
    let n = u32(params[H_N]);
    let m = u32(params[H_M]);
    let rank = u32(params[H_RANK]);
    let k_nodes = u32(params[H_K_NODES]);
    let cold_steps = u32(params[H_COLD_STEPS]);
    let warm_steps = u32(params[H_WARM_STEPS]);
    let has_sigma = params[H_HAS_SIGMA] != 0.0;
    let along = params[H_ALONG];
    let onto = params[H_ONTO];
    let norm_cap = params[H_NORM_CAP];
    let damping = params[H_DAMPING];
    let off_gram = u32(params[H_OFF_BASIS_GRAM]);

    let tgt = vec4<f32>(
        params[H_TARGET],
        params[H_TARGET + 1u],
        params[H_TARGET + 2u],
        params[H_TARGET + 3u],
    );
    let origin = vec4<f32>(
        params[H_ORIGIN],
        params[H_ORIGIN + 1u],
        params[H_ORIGIN + 2u],
        params[H_ORIGIN + 3u],
    );

    // Cold vs warm seed: warm only on a 1-row forward that continues a sequence
    // (melatonin clears HOOK_FLAG_COLD) when the warm flag is set. On multi-row
    // forwards (`seq_len > 1` or `n_rows > 1`), no workgroup reads `state` and
    // only the last row writes it, avoiding any cross-workgroup race.
    let is_warm = ((ctx.flags & HOOK_FLAG_COLD) == 0u) && (ctx.seq_len == 1u)
        && (ctx.n_rows == 1u) && (state[n] != 0.0);
    var p = origin;
    var steps = cold_steps;
    if (is_warm) {
        p = vec4<f32>(0.0);
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            p[i] = state[i];
        }
        steps = warm_steps;
    }

    for (var s: u32 = 0u; s < steps; s = s + 1u) {
        p = gn_step(domain_kind, n, m, rank, k_nodes, p, damping);
    }

    let emb_old = domain_normalized(domain_kind, n, m, p);
    var emb_new = emb_old;

    if (along == 0.0) {
        eval_rbf_value(emb_old, m, rank, k_nodes);
        for (var r: u32 = 0u; r < rank; r = r + 1u) {
            sh_hn[r] = sh_q[r] - sh_val[r];
        }
    } else {
        let t_old = domain_scaled_tangent_jac(domain_kind, n, m, p);
        eval_rbf_jet_auth(emb_old, t_old, n, m, rank, k_nodes, false);
        for (var r: u32 = 0u; r < rank; r = r + 1u) {
            sh_hn[r] = sh_q[r] - sh_val[r];
        }
        let p_new = domain_translate_foot(domain_kind, n, p, origin, tgt, along);
        emb_new = domain_normalized(domain_kind, n, m, p_new);
        let t_new = domain_scaled_tangent_jac(domain_kind, n, m, p_new);
        eval_rbf_jet_auth(emb_new, t_new, n, m, rank, k_nodes, true);
        transport_residual(rank, n);
    }

    if (onto != 0.0) {
        var sigma_val: f32 = 0.0;
        if (has_sigma) {
            sigma_val = exp(eval_rbf_sigma(emb_new, m, k_nodes));
        }
        var hn_sq: f32 = 0.0;
        for (var r: u32 = 0u; r < rank; r = r + 1u) {
            hn_sq = hn_sq + sh_hn[r] * sh_hn[r];
        }
        let hn_norm = sqrt(max(hn_sq, 0.0));
        let shrink = max(1.0 - sigma_val / max(hn_norm, 1e-6), 0.0);
        let factor = 1.0 - onto * shrink;
        for (var r: u32 = 0u; r < rank; r = r + 1u) {
            sh_hn[r] = factor * sh_hn[r];
        }
    }

    for (var r: u32 = 0u; r < rank; r = r + 1u) {
        sh_delta[r] = sh_val[r] + sh_hn[r] - sh_q[r];
    }

    // Soft norm cap in reduced space:
    //   ||h + delta * B||^2 = ||h||^2 + 2 * (h * B^T) . delta + delta^T (B B^T) delta.
    let norm_pre_sq = sh_norm_pre_sq;
    let norm_pre = sqrt(max(norm_pre_sq, 0.0));
    var cross_term: f32 = 0.0;
    var quad_term: f32 = 0.0;
    for (var i: u32 = 0u; i < rank; i = i + 1u) {
        let di = sh_delta[i];
        cross_term = cross_term + sh_h_basis[i] * di;
        var g_dot: f32 = 0.0;
        let g_row = off_gram + i * rank;
        for (var j: u32 = 0u; j < rank; j = j + 1u) {
            g_dot = g_dot + params[g_row + j] * sh_delta[j];
        }
        quad_term = quad_term + di * g_dot;
    }
    let norm_post_sq = norm_pre_sq + 2.0 * cross_term + quad_term;
    let norm_post = sqrt(max(norm_post_sq, 0.0));
    sh_cap = min(norm_cap * norm_pre / max(norm_post, 1e-6), 1.0);

    // Carry the pre-slide foot from the last selected row.
    if (row == ctx.n_rows - 1u) {
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            state[i] = p[i];
        }
        state[n] = 1.0;
    }
}

// ------------------------------------------------------------- entry point ---

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * ctx.grid_x + wg.x;
    if (row >= ctx.n_rows) {
        return;
    }
    let tid = lid.x;
    let b = row / ctx.n_pos;
    let pos = positions[row % ctx.n_pos];
    let base = (b * ctx.seq_len + pos) * ctx.dim;

    let rank = min(u32(params[H_RANK]), MAX_RANK);
    let dim = min(ctx.dim, u32(params[H_D_MODEL]));
    let off_mp = u32(params[H_OFF_MEAN_PROJ]);
    let off_read = u32(params[H_OFF_READ]);
    let off_basis = u32(params[H_OFF_BASIS]);

    // Phase 1a: ||h||^2 reduction.
    var h2_acc: f32 = 0.0;
    for (var j: u32 = tid; j < dim; j = j + WORKGROUP_SIZE) {
        let hj = site_data[base + j];
        h2_acc = h2_acc + hj * hj;
    }
    sh_scratch[tid] = h2_acc;
    workgroupBarrier();
    if (tid == 0u) {
        var total: f32 = 0.0;
        for (var t: u32 = 0u; t < WORKGROUP_SIZE; t = t + 1u) {
            total = total + sh_scratch[t];
        }
        sh_norm_pre_sq = total;
    }
    workgroupBarrier();

    // Phase 1b: tiled cooperative reductions for q[0..rank] and h_basis[0..rank].
    // The bound is a uniform (`ctx.u0`, capped at RANK_TILES), so every
    // workgroupBarrier() stays in uniform control flow and a rank-R write runs
    // ceil(R / 4) tiles rather than all RANK_TILES.
    let tiles = min(ctx.u0, RANK_TILES);
    for (var tile: u32 = 0u; tile < tiles; tile = tile + 1u) {
        let r_base = tile * 4u;
        if (r_base < rank) {
            let count = min(4u, rank - r_base);
            var aq0: f32 = 0.0;
            var aq1: f32 = 0.0;
            var aq2: f32 = 0.0;
            var aq3: f32 = 0.0;
            var ab0: f32 = 0.0;
            var ab1: f32 = 0.0;
            var ab2: f32 = 0.0;
            var ab3: f32 = 0.0;
            for (var j: u32 = tid; j < dim; j = j + WORKGROUP_SIZE) {
                let hj = site_data[base + j];
                let r0 = r_base;
                aq0 = aq0 + hj * params[off_read + r0 * dim + j];
                ab0 = ab0 + hj * params[off_basis + r0 * dim + j];
                if (count > 1u) {
                    let r1 = r_base + 1u;
                    aq1 = aq1 + hj * params[off_read + r1 * dim + j];
                    ab1 = ab1 + hj * params[off_basis + r1 * dim + j];
                }
                if (count > 2u) {
                    let r2 = r_base + 2u;
                    aq2 = aq2 + hj * params[off_read + r2 * dim + j];
                    ab2 = ab2 + hj * params[off_basis + r2 * dim + j];
                }
                if (count > 3u) {
                    let r3 = r_base + 3u;
                    aq3 = aq3 + hj * params[off_read + r3 * dim + j];
                    ab3 = ab3 + hj * params[off_basis + r3 * dim + j];
                }
            }
            sh_scratch[0u * WORKGROUP_SIZE + tid] = aq0;
            sh_scratch[1u * WORKGROUP_SIZE + tid] = aq1;
            sh_scratch[2u * WORKGROUP_SIZE + tid] = aq2;
            sh_scratch[3u * WORKGROUP_SIZE + tid] = aq3;
            sh_scratch[4u * WORKGROUP_SIZE + tid] = ab0;
            sh_scratch[5u * WORKGROUP_SIZE + tid] = ab1;
            sh_scratch[6u * WORKGROUP_SIZE + tid] = ab2;
            sh_scratch[7u * WORKGROUP_SIZE + tid] = ab3;
        }
        workgroupBarrier();
        if (r_base < rank && tid < 8u) {
            let k = tid & 3u;
            let r = r_base + k;
            if (r < rank) {
                var sum: f32 = 0.0;
                let s_base = tid * WORKGROUP_SIZE;
                for (var t: u32 = 0u; t < WORKGROUP_SIZE; t = t + 1u) {
                    sum = sum + sh_scratch[s_base + t];
                }
                if (tid < 4u) {
                    sh_q[r] = sum - params[off_mp + r];
                } else {
                    sh_h_basis[r] = sum;
                }
            }
        }
        workgroupBarrier();
    }

    // Phase 2: single-thread curved foot solve, translate, transport, sigma, cap, state.
    if (tid == 0u) {
        solve_curved_row(row);
    }
    workgroupBarrier();

    // Phase 3: cooperative write `h' = (h + delta * B) * cap`.
    let cap = sh_cap;
    for (var j: u32 = tid; j < dim; j = j + WORKGROUP_SIZE) {
        var acc = site_data[base + j];
        for (var r: u32 = 0u; r < rank; r = r + 1u) {
            acc = acc + sh_delta[r] * params[off_basis + r * dim + j];
        }
        site_data[base + j] = acc * cap;
    }
}
