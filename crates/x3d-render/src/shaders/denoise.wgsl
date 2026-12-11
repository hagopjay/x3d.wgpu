// denoise.wgsl: the truth-mode denoiser (see pathtrace.rs), loaded after pt_display.wgsl.
//
// 🎨 An edge-avoiding à-trous wavelet filter (Dammertz et al. 2010, with SVGF's variance-steered
// luminance weight). The running mean is first divided by the first hit's albedo, so textures stay sharp
// and only the lighting is blurred; five passes of a 5×5 B3-spline kernel with holes (steps 1, 2, 4, 8, 16)
// then average each pixel with neighbours that share its normal, its depth and, within a few standard
// deviations of its own noise, its brightness. As samples pile up the variance falls, the brightness
// weight narrows, and the filter lets the converged image through untouched.

struct D {
    dims: vec4u,   // width, height, step, samples
    look: vec4f,   // exposure, tone map
}

@group(0) @binding(0) var<uniform> U: D;
@group(0) @binding(1) var<storage, read> accum: array<vec4f>;
@group(0) @binding(2) var<storage, read> guide: array<vec4f>;
@group(0) @binding(3) var<storage, read> src: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> dst: array<vec4f>;
@group(0) @binding(5) var out_tex: texture_storage_2d<rgba8unorm, write>;

fn samples(p: u32) -> f32 { return max(accum[p].w, 1.0); }
fn albedo(p: u32) -> vec3f { return max(guide[p * 2u].rgb / samples(p), vec3f(0.02)); }
fn normal(p: u32) -> vec3f { return guide[p * 2u + 1u].xyz / samples(p); }
fn depth(p: u32) -> f32 { return guide[p * 2u + 1u].w / samples(p); }

// Lighting alone (colour / albedo), and the variance of its mean.
@compute @workgroup_size(8, 8)
fn demodulate(@builtin(global_invocation_id) gid: vec3u) {
    if any(gid.xy >= U.dims.xy) { return; }
    let p = gid.y * U.dims.x + gid.x;
    let n = samples(p);
    let mean = accum[p].rgb / n;
    let l = lum(mean);
    let var_mean = max(guide[p * 2u].w / n - l * l, 0.0) / n;
    let a = albedo(p);
    let la = max(lum(a), 0.02);
    dst[p] = vec4f(mean / a, var_mean / (la * la));
}

const KERNEL = array<f32, 3>(0.375, 0.25, 0.0625);

@compute @workgroup_size(8, 8)
fn atrous(@builtin(global_invocation_id) gid: vec3u) {
    let size = vec2i(U.dims.xy);
    if any(vec2i(gid.xy) >= size) { return; }
    let p = gid.y * U.dims.x + gid.x;
    let c = src[p];
    let np = normal(p);
    let zp = depth(p);
    let lp = lum(c.rgb);
    // The variance estimate is itself noisy: smooth it over 3×3 first (as SVGF does).
    var v = 0.0;
    var vw = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q2 = clamp(vec2i(gid.xy) + vec2i(x, y), vec2i(0), size - 1);
            let k = select(0.5, 1.0, x == 0) * select(0.5, 1.0, y == 0);
            v += k * src[u32(q2.y) * U.dims.x + u32(q2.x)].w;
            vw += k;
        }
    }
    let sigma_l = 4.0 * sqrt(max(v / vw, 0.0)) + 1e-4;
    let step = i32(U.dims.z);
    var sum = vec3f(0.0);
    var wsum = 0.0;
    var vsum = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let q2 = vec2i(gid.xy) + vec2i(dx, dy) * step;
            if any(q2 < vec2i(0)) || any(q2 >= size) { continue; }
            let q = u32(q2.y) * U.dims.x + u32(q2.x);
            let s = src[q];
            let nq = normal(q);
            let zq = depth(q);
            // Sky meets only sky; surfaces only surfaces facing the same way.
            let sky_p = dot(np, np) < 1e-6;
            let sky_q = dot(nq, nq) < 1e-6;
            var wn = 1.0;
            if sky_p != sky_q { wn = 0.0; } else if !sky_p { wn = pow(max(dot(normalize(np), normalize(nq)), 0.0), 32.0); }
            let wz = exp(-abs(zp - zq) / (0.03 * max(zp, zq) * f32(step) + 1e-3));
            let wl = exp(-abs(lp - lum(s.rgb)) / sigma_l);
            let w = KERNEL[abs(dx)] * KERNEL[abs(dy)] * wn * wz * wl;
            sum += s.rgb * w;
            wsum += w;
            vsum += w * w * s.w;
        }
    }
    if wsum <= 1e-12 { dst[p] = c; return; }
    dst[p] = vec4f(sum / wsum, vsum / (wsum * wsum));
}

// Lighting × albedo, tone mapped into the output.
@compute @workgroup_size(8, 8)
fn remodulate(@builtin(global_invocation_id) gid: vec3u) {
    if any(gid.xy >= U.dims.xy) { return; }
    let p = gid.y * U.dims.x + gid.x;
    textureStore(out_tex, vec2i(gid.xy), display(src[p].rgb * albedo(p), U.look.x, u32(U.look.y)));
}

// The plain running mean, tone mapped (what the tracer itself writes): to show it again without tracing.
@compute @workgroup_size(8, 8)
fn show_mean(@builtin(global_invocation_id) gid: vec3u) {
    if any(gid.xy >= U.dims.xy) { return; }
    let p = gid.y * U.dims.x + gid.x;
    textureStore(out_tex, vec2i(gid.xy), display(accum[p].rgb / samples(p), U.look.x, u32(U.look.y)));
}
