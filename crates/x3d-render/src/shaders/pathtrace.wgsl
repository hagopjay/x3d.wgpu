// pathtrace.wgsl: truth mode (see pathtrace.rs). One path per pixel per dispatch, accumulated.

struct Tri { v0: vec4f, v1: vec4f, v2: vec4f, n0: vec4f, n1: vec4f, n2: vec4f }
struct Node { lo: vec3f, index: u32, hi: vec3f, count: u32 }
struct Mat { base: vec4f, emissive: vec4f }      // base rgb + metallic, emissive rgb + roughness
struct Light { color: vec4f, position: vec4f, direction: vec4f, atten: vec4f }
struct Params {
    inv_view_proj: mat4x4f,
    eye: vec4f,
    forward: vec4f,      // w = headlight on
    dims: vec4u,         // width, height, frame, light count
    sky: vec4f,          // rgb, w = exposure
    opts: vec4u,         // max bounces, sRGB encode, env on, triangle count
    env_sh: array<vec4f, 9>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> tris: array<Tri>;
@group(0) @binding(2) var<storage, read> nodes: array<Node>;
@group(0) @binding(3) var<storage, read> mats: array<Mat>;
@group(0) @binding(4) var<storage, read> lights: array<Light>;
@group(0) @binding(5) var<storage, read_write> accum: array<vec4f>;
@group(0) @binding(6) var out_tex: texture_storage_2d<rgba8unorm, write>;

const PI = 3.14159265;
const BIG = 1e30;

// --- random numbers (PCG) ------------------------------------------------------
var<private> rng: u32;
fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
fn rand() -> f32 {
    rng = pcg(rng);
    return f32(rng >> 8u) / 16777216.0;
}

// --- intersection ----------------------------------------------------------------
struct Hit { t: f32, tri: u32, u: f32, v: f32 }

fn hit_tri(o: vec3f, d: vec3f, tr: Tri, tmax: f32) -> vec3f {   // (t, u, v); t < 0 = miss
    let e1 = tr.v1.xyz - tr.v0.xyz;
    let e2 = tr.v2.xyz - tr.v0.xyz;
    let p = cross(d, e2);
    let det = dot(e1, p);
    if abs(det) < 1e-12 { return vec3f(-1.0); }
    let inv = 1.0 / det;
    let s = o - tr.v0.xyz;
    let u = dot(s, p) * inv;
    if u < 0.0 || u > 1.0 { return vec3f(-1.0); }
    let q = cross(s, e1);
    let v = dot(d, q) * inv;
    if v < 0.0 || u + v > 1.0 { return vec3f(-1.0); }
    let t = dot(e2, q) * inv;
    if t <= 1e-5 || t >= tmax { return vec3f(-1.0); }
    return vec3f(t, u, v);
}

fn hit_box(o: vec3f, inv_d: vec3f, lo: vec3f, hi: vec3f, tmax: f32) -> f32 {
    let t0 = (lo - o) * inv_d;
    let t1 = (hi - o) * inv_d;
    let near = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let far = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    if far >= max(near, 0.0) && near < tmax { return max(near, 0.0); }
    return BIG;
}

// Nearest hit (any = false), or whether anything is hit before tmax (any = true).
fn shoot(o: vec3f, d: vec3f, tmax_in: f32, any: bool) -> Hit {
    var best = Hit(tmax_in, 0xffffffffu, 0.0, 0.0);
    if P.opts.w == 0u { return best; }
    let inv_d = 1.0 / select(d, vec3f(1e-12), abs(d) < vec3f(1e-12));
    var stack: array<u32, 48>;
    var sp = 1u;
    stack[0] = 0u;
    while sp > 0u {
        sp--;
        let at = stack[sp];
        let n = nodes[at];
        if hit_box(o, inv_d, n.lo, n.hi, best.t) >= BIG { continue; }
        if n.count > 0u {
            for (var i = n.index; i < n.index + n.count; i++) {
                let h = hit_tri(o, d, tris[i], best.t);
                if h.x > 0.0 {
                    best = Hit(h.x, i, h.y, h.z);
                    if any { return best; }
                }
            }
        } else if sp + 2u <= 48u {
            stack[sp] = n.index;     // right child
            stack[sp + 1u] = at + 1u; // left child: right after its parent
            sp += 2u;
        }
    }
    return best;
}

// --- materials ---------------------------------------------------------------------
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

fn brdf(n: vec3f, v: vec3f, l: vec3f, diffuse: vec3f, f0: vec3f, a2: f32) -> vec3f {
    let n_dot_l = dot(n, l);
    let n_dot_v = max(dot(n, v), 1e-4);
    if n_dot_l <= 0.0 { return vec3f(0.0); }
    let h = normalize(l + v);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);
    let dd = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * dd * dd);
    let vis = 0.5 / (n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2) + n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2));
    let f = f0 + (1.0 - f0) * pow(1.0 - v_dot_h, 5.0);
    return (1.0 - f) * diffuse / PI + d * vis * f;
}

fn basis(n: vec3f) -> mat3x3f {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n);
}

// X3D light reach at p: direction to the light, its distance, and the attenuated colour.
struct LightSample { l: vec3f, dist: f32, c: vec3f }
fn sample_light(li: Light, p: vec3f) -> LightSample {
    let kind = u32(li.color.w);
    if kind == 0u { return LightSample(-li.direction.xyz, BIG, li.color.rgb); }
    let to = li.position.xyz - p;
    let d = length(to);
    let l = to / max(d, 1e-6);
    if d > li.position.w { return LightSample(l, d, vec3f(0.0)); }
    let a = li.atten.xyz;
    var reach = 1.0 / max(a.x + a.y * d + a.z * d * d, 1.0);
    if kind == 2u {
        let angle = acos(clamp(dot(-l, li.direction.xyz), -1.0, 1.0));
        let cut = li.atten.w;
        let beam = min(li.direction.w, cut);
        if angle >= cut { reach = 0.0; } else if angle > beam { reach *= (angle - cut) / (beam - cut); }
    }
    return LightSample(l, d, li.color.rgb * reach);
}

fn env_radiance(d: vec3f) -> vec3f {
    let c = P.env_sh;
    let e = c[0].rgb * 0.282095
        + c[1].rgb * (0.488603 * d.y) + c[2].rgb * (0.488603 * d.z) + c[3].rgb * (0.488603 * d.x)
        + c[4].rgb * (1.092548 * d.x * d.y) + c[5].rgb * (1.092548 * d.y * d.z)
        + c[6].rgb * (0.315392 * (3.0 * d.z * d.z - 1.0)) + c[7].rgb * (1.092548 * d.x * d.z)
        + c[8].rgb * (0.546274 * (d.x * d.x - d.y * d.y));
    return max(e, vec3f(0.0)) / PI;
}

fn unoccluded(p: vec3f, l: vec3f, dist: f32) -> bool {
    return shoot(p, l, dist * 0.999, true).tri == 0xffffffffu;
}

@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) gid: vec3u) {
    let size = P.dims.xy;
    if any(gid.xy >= size) { return; }
    let pix = gid.y * size.x + gid.x;
    rng = pcg(pix ^ pcg(P.dims.z * 9781u + 1u));
    // A jittered ray through the pixel (box filter: the accumulation anti-aliases).
    let uv = (vec2f(gid.xy) + vec2f(rand(), rand())) / vec2f(size);
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let far = P.inv_view_proj * vec4f(ndc, 1.0, 1.0);
    var o = P.eye.xyz;
    var d = normalize(far.xyz / far.w - o);

    var radiance = vec3f(0.0);
    var through = vec3f(1.0);
    for (var bounce = 0u; bounce < P.opts.x; bounce++) {
        let h = shoot(o, d, BIG, false);
        if h.tri == 0xffffffffu {
            if bounce == 0u {
                radiance += through * P.sky.rgb;
            } else if P.opts.z == 1u {
                radiance += through * env_radiance(d);
            }
            break;
        }
        let tr = tris[h.tri];
        let m = mats[bitcast<u32>(tr.v0.w)];
        let p = o + d * h.t;
        var ng = normalize(cross(tr.v1.xyz - tr.v0.xyz, tr.v2.xyz - tr.v0.xyz));
        var n = normalize(tr.n0.xyz * (1.0 - h.u - h.v) + tr.n1.xyz * h.u + tr.n2.xyz * h.v);
        if dot(n, n) < 0.5 || any(n != n) { n = ng; }
        // Two-sided: face the ray.
        if dot(ng, d) > 0.0 { ng = -ng; }
        if dot(n, ng) < 0.0 { n = -n; }
        let v = -d;
        radiance += through * m.emissive.rgb;

        let base = m.base.rgb;
        let metallic = m.base.w;
        let rough = m.emissive.w;
        let a = max(rough * rough, 0.002);
        let a2 = a * a;
        let f0 = mix(vec3f(0.04), base, metallic);
        let diffuse = base * (1.0 - metallic);
        let lift = p + ng * 1e-4 * max(1.0, length(p));

        // Next-event estimation: every light, with a shadow ray.
        for (var i = 0u; i < P.dims.w; i++) {
            let s = sample_light(lights[i], p);
            if all(s.c <= vec3f(0.0)) || dot(n, s.l) <= 0.0 || dot(ng, s.l) <= 0.0 { continue; }
            if unoccluded(lift, s.l, s.dist) {
                radiance += through * brdf(n, v, s.l, diffuse, f0, a2) * s.c * dot(n, s.l);
            }
        }
        if P.forward.w > 0.5 {
            let l = -P.forward.xyz;
            if dot(n, l) > 0.0 && dot(ng, l) > 0.0 && unoccluded(lift, l, BIG) {
                radiance += through * brdf(n, v, l, diffuse, f0, a2) * dot(n, l);
            }
        }

        // The next direction: GGX half vector or cosine hemisphere, picked by their expected weight.
        let n_dot_v = max(dot(n, v), 1e-4);
        let fv = f0 + (1.0 - f0) * pow(1.0 - n_dot_v, 5.0);
        let ws = lum(fv);
        let wd = lum(diffuse) * (1.0 - ws);
        let p_spec = clamp(ws / max(ws + wd, 1e-6), 0.05, 0.95);
        let tbn = basis(n);
        var l: vec3f;
        let r1 = rand();
        let r2 = rand();
        if rand() < p_spec {
            let cos_h = sqrt((1.0 - r1) / (1.0 + (a2 - 1.0) * r1));
            let sin_h = sqrt(max(1.0 - cos_h * cos_h, 0.0));
            let hdir = tbn * vec3f(sin_h * cos(2.0 * PI * r2), sin_h * sin(2.0 * PI * r2), cos_h);
            l = reflect(-v, hdir);
        } else {
            let r = sqrt(r1);
            l = tbn * vec3f(r * cos(2.0 * PI * r2), r * sin(2.0 * PI * r2), sqrt(max(1.0 - r1, 0.0)));
        }
        let n_dot_l = dot(n, l);
        if n_dot_l <= 0.0 || dot(ng, l) <= 0.0 { break; }
        let hh = normalize(l + v);
        let n_dot_h = max(dot(n, hh), 0.0);
        let dd = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
        let pdf_spec = a2 / (PI * dd * dd) * n_dot_h / (4.0 * max(dot(v, hh), 1e-4));
        let pdf = p_spec * pdf_spec + (1.0 - p_spec) * n_dot_l / PI;
        if pdf <= 1e-8 { break; }
        through *= brdf(n, v, l, diffuse, f0, a2) * n_dot_l / pdf;
        // Russian roulette after the third bounce.
        if bounce >= 2u {
            let q = clamp(max(through.x, max(through.y, through.z)), 0.05, 1.0);
            if rand() > q { break; }
            through /= q;
        }
        o = lift;
        d = l;
    }
    if any(radiance != radiance) || any(abs(radiance) > vec3f(1e6)) { radiance = vec3f(0.0); }

    var acc = accum[pix];
    if P.dims.z == 0u { acc = vec4f(0.0); }
    acc += vec4f(radiance, 1.0);
    accum[pix] = acc;
    var c = acc.rgb / acc.w * P.sky.w;
    if P.opts.y == 1u {
        c = clamp(c, vec3f(0.0), vec3f(1.0));
        c = select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));
    }
    textureStore(out_tex, vec2i(gid.xy), vec4f(c, 1.0));
}
