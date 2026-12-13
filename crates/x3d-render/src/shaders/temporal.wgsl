// Temporal anti-aliasing and ground-truth-based ambient occlusion (GTAO).
// See temporal.rs. Both are compute passes over the resolved HDR scene and its depth.
//
// DEPTH_TYPE is replaced before compiling: texture_depth_2d, or texture_depth_multisampled_2d
// when the scene pass uses MSAA (then sample 0 is read). `textureLoad(d, p, 0)` means mip 0 for
// the first and sample 0 for the second, so the code is the same.

struct T {
    inv_view_proj: mat4x4<f32>,  // current camera, without jitter
    prev_view_proj: mat4x4<f32>, // last frame's camera, without jitter
    proj: mat4x4<f32>,           // current projection, without jitter
    inv_proj: mat4x4<f32>,
    jitter: vec4<f32>,           // xy: this frame's jitter in NDC; zw: target size in pixels
    ao: vec4<f32>,               // x: strength (0 = off), y: radius (view units), z: frame index, w: max radius px
    taa: vec4<f32>,              // x: on, y: history valid, z: blend weight of the new frame, w: -
};

@group(0) @binding(0) var<uniform> u: T;
@group(0) @binding(1) var depth_tex: DEPTH_TYPE;

const PI: f32 = 3.14159265;

fn size_i() -> vec2<i32> { return vec2<i32>(u.jitter.zw); }

fn depth_at(p: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, clamp(p, vec2<i32>(0), size_i() - 1), 0);
}

// NDC (x right, y up) of a pixel centre, with this frame's jitter taken out.
fn ndc_of(p: vec2<f32>) -> vec2<f32> {
    let uv = (p + 0.5) / u.jitter.zw;
    return vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) - u.jitter.xy;
}

fn view_pos(p: vec2<i32>) -> vec3<f32> {
    let v = u.inv_proj * vec4<f32>(ndc_of(vec2<f32>(p)), depth_at(p), 1.0);
    return v.xyz / v.w;
}

fn ign(p: vec2<f32>) -> f32 { // interleaved gradient noise
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// ---------------------------------------------------------------- GTAO --------
// Jimenez et al. 2016, "Practical Real-Time Strategies for Accurate Indirect Occlusion":
// per pixel, a few screen-space slices; in each, the highest horizon on both sides bounds
// the visible arc, integrated against the cosine-weighted normal projected into the slice.

@group(0) @binding(2) var ao_out: texture_storage_2d<r32float, write>;

const SLICES: i32 = 3;
const STEPS: i32 = 6;

@compute @workgroup_size(8, 8)
fn gtao(@builtin(global_invocation_id) id: vec3<u32>) {
    let px = vec2<i32>(id.xy);
    if (any(px >= size_i())) { return; }
    let d = depth_at(px);
    if (d >= 1.0) { textureStore(ao_out, px, vec4<f32>(1.0)); return; }
    let p = view_pos(px);
    // Normal from depth: the smaller of the two one-sided differences on each axis (keeps edges sharp).
    let pl = view_pos(px + vec2<i32>(-1, 0));
    let pr = view_pos(px + vec2<i32>(1, 0));
    let pu = view_pos(px + vec2<i32>(0, -1));
    let pd = view_pos(px + vec2<i32>(0, 1));
    let dx = select(p - pl, pr - p, abs(pr.z - p.z) < abs(p.z - pl.z));
    let dy = select(p - pu, pd - p, abs(pd.z - p.z) < abs(p.z - pu.z));
    var n = normalize(cross(dx, dy));
    let v = normalize(-p);
    if (dot(n, v) < 0.0) { n = -n; }

    let radius = u.ao.y;
    // Pixels covered by `radius` at this depth.
    let r_px = min(radius * abs(u.proj[1][1]) * 0.5 * u.jitter.w / max(length(p), 1e-4), u.ao.w);
    if (r_px < 1.0) { textureStore(ao_out, px, vec4<f32>(1.0)); return; }

    let noise = ign(vec2<f32>(px) + 5.588238 * u.ao.z);
    let noise2 = fract(noise * 1.618034 + 0.5 * fract(u.ao.z * 0.618034));
    var vis = 0.0;
    for (var s = 0; s < SLICES; s++) {
        let phi = (f32(s) + noise) * PI / f32(SLICES);
        let dir = vec3<f32>(cos(phi), sin(phi), 0.0);
        let screen_dir = vec2<f32>(dir.x, -dir.y); // screen y runs down
        let ortho = dir - dot(dir, v) * v;
        let axis = normalize(cross(dir, v));
        let pn = n - axis * dot(n, axis);
        let pn_len = length(pn);
        if (pn_len < 1e-4) { vis += 1.0; continue; }
        let cos_n = clamp(dot(pn, v) / pn_len, -1.0, 1.0);
        let ang_n = sign(dot(ortho, pn)) * acos(cos_n);
        var h = vec2<f32>(-1.0, -1.0); // horizon cosines, -dir side then +dir side
        for (var k = 0; k < STEPS; k++) {
            var t = (f32(k) + noise2) / f32(STEPS);
            t = t * t;
            let off = screen_dir * max(1.0, t * r_px);
            for (var side = 0; side < 2; side++) {
                let sgn = select(-1.0, 1.0, side == 1);
                let q = vec2<i32>(round(vec2<f32>(px) + sgn * off));
                if (any(q < vec2<i32>(0)) || any(q >= size_i())) { continue; }
                let delta = view_pos(q) - p;
                let dist = length(delta);
                if (dist < 1e-5) { continue; }
                let falloff = saturate(1.0 - dist * dist / (radius * radius));
                let shc = mix(-1.0, dot(delta / dist, v), falloff);
                h[side] = max(h[side], shc);
            }
        }
        let h0 = ang_n + max(-acos(h.x) - ang_n, -PI * 0.5);
        let h1 = ang_n + min(acos(h.y) - ang_n, PI * 0.5);
        let sin_n = sin(ang_n);
        let a0 = (cos_n + 2.0 * h0 * sin_n - cos(2.0 * h0 - ang_n)) * 0.25;
        let a1 = (cos_n + 2.0 * h1 * sin_n - cos(2.0 * h1 - ang_n)) * 0.25;
        vis += pn_len * (a0 + a1);
    }
    textureStore(ao_out, px, vec4<f32>(saturate(vis / f32(SLICES))));
}

// ------------------------------------------------------------- resolve --------
// Applies the (blurred) AO, then blends this frame into the reprojected history,
// clipping history to the colour range of the current 3×3 neighbourhood.

@group(0) @binding(3) var scene_tex: texture_2d<f32>;
@group(0) @binding(4) var history_tex: texture_2d<f32>;
@group(0) @binding(5) var lin: sampler;
@group(0) @binding(6) var ao_tex: texture_2d<f32>;
@group(0) @binding(7) var out_tex: texture_storage_2d<rgba16float, write>;

fn scene_at(p: vec2<i32>) -> vec3<f32> {
    return textureLoad(scene_tex, clamp(p, vec2<i32>(0), size_i() - 1), 0).rgb;
}

fn ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(c, vec3<f32>(0.25, 0.5, 0.25)), dot(c, vec3<f32>(0.5, 0.0, -0.5)), dot(c, vec3<f32>(-0.25, 0.5, -0.25)));
}
fn rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}
// Blend in a compressed space so one very bright pixel does not dominate (Karis 2014).
fn squash(c: vec3<f32>) -> vec3<f32> { return c / (1.0 + max(c.r, max(c.g, c.b))); }
fn unsquash(c: vec3<f32>) -> vec3<f32> { return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-4); }

fn ao_blurred(px: vec2<i32>, d: f32) -> f32 {
    if (u.ao.x <= 0.0) { return 1.0; }
    var sum = 0.0;
    var wsum = 0.0;
    let z = abs(view_pos(px).z);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = clamp(px + vec2<i32>(x, y), vec2<i32>(0), size_i() - 1);
            let zq = abs(view_pos(q).z);
            let w = select(0.0, 1.0, abs(zq - z) < 0.05 * z);
            sum += w * textureLoad(ao_tex, q, 0).r;
            wsum += w;
        }
    }
    let ao = sum / max(wsum, 1.0);
    return mix(1.0, ao, saturate(u.ao.x));
}

@compute @workgroup_size(8, 8)
fn resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let px = vec2<i32>(id.xy);
    if (any(px >= size_i())) { return; }
    let alpha = textureLoad(scene_tex, px, 0).a;
    let d = depth_at(px);
    let occ = select(ao_blurred(px, d), 1.0, d >= 1.0);
    let cur = scene_at(px) * occ;
    if (u.taa.x < 0.5) {
        textureStore(out_tex, px, vec4<f32>(cur, alpha));
        return;
    }
    // Neighbourhood statistics, and the nearest depth (reprojects edges with their foreground).
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var lo = vec3<f32>(1e9);
    var hi = vec3<f32>(-1e9);
    var nearest = d;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = px + vec2<i32>(x, y);
            let c = ycocg(squash(scene_at(q) * occ));
            m1 += c;
            m2 += c * c;
            lo = min(lo, c);
            hi = max(hi, c);
            nearest = min(nearest, depth_at(q));
        }
    }
    let mean = m1 / 9.0;
    let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));
    let box_lo = max(lo, mean - 1.25 * sigma);
    let box_hi = min(hi, mean + 1.25 * sigma);

    let world = u.inv_view_proj * vec4<f32>(ndc_of(vec2<f32>(px)), min(nearest, 0.999999), 1.0);
    let prev = u.prev_view_proj * vec4<f32>(world.xyz / world.w, 1.0);
    let prev_ndc = prev.xy / prev.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    let inside = all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0)) && prev.w > 0.0;

    let c = ycocg(squash(cur));
    var out = c;
    if (inside && u.taa.y > 0.5) {
        let hist = ycocg(squash(textureSampleLevel(history_tex, lin, prev_uv, 0.0).rgb));
        let clipped = clamp(hist, box_lo, box_hi);
        out = mix(clipped, c, u.taa.z);
    }
    textureStore(out_tex, px, vec4<f32>(unsquash(max(rgb(out), vec3<f32>(0.0))), alpha));
}
