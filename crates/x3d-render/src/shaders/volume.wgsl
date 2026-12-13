// X3D volume rendering: one box per volume, ray-marched through its 3D texture in the box's own space.
// Output is premultiplied (blend One, OneMinusSrcAlpha), composited front to back.

struct Op {
    // x: kind (1 opacity map, 2 boundary, 3 edge, 4 silhouette, 5 tone, 6 cartoon, 7 shaded, 8 blended)
    // y, z: blend weight functions; w: cartoon steps, or the transfer flag of an opacity map
    k: vec4u,
    p: vec4f,
    c1: vec4f,
    c2: vec4f,
    c3: vec4f,
};

struct U {
    view_proj: mat4x4f,
    model: mat4x4f,
    // The camera in the box's space; w: the step length there.
    eye: vec4f,
    // The box's size; w: the step that opacities are given for (one voxel).
    dims: vec4f,
    // Towards the light, in the box's space; w: light intensity.
    light: vec4f,
    // 1 / texels per axis (for gradients).
    voxel: vec4f,
    // kind (0 plain, 1 segmented, 2 iso, 3 projection), components, runs, flags
    // (bit 0: a transfer function, bit 1: segment ids, bit 3: nearest voxels).
    mode: vec4u,
    // x: projection threshold or iso tolerance, y: projection mode (0 max, 1 min, 2 average), z: iso values.
    extra: vec4f,
    iso: array<vec4f, 2>,
    // x first op, y op count, z enabled.
    runs: array<vec4u, 8>,
    ops: array<Op, 16>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var voxels: texture_3d<f32>;
@group(0) @binding(2) var ids: texture_3d<f32>;
@group(0) @binding(3) var blend: texture_3d<f32>;
@group(0) @binding(4) var transfer: texture_2d<f32>;
@group(0) @binding(5) var smooth_s: sampler;
@group(0) @binding(6) var nearest_s: sampler;

struct VOut {
    @builtin(position) clip: vec4f,
    @location(0) local: vec3f,
};

const CUBE = array<u32, 36>(1u, 3u, 7u, 1u, 7u, 5u, 4u, 6u, 2u, 4u, 2u, 0u, 6u, 7u, 3u, 6u, 3u, 2u, 0u, 1u, 5u, 0u, 5u, 4u,
    4u, 5u, 7u, 4u, 7u, 6u, 2u, 3u, 1u, 2u, 1u, 0u);

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
    let c = CUBE[i];
    let corner = vec3f(select(-1.0, 1.0, (c & 1u) != 0u), select(-1.0, 1.0, (c & 2u) != 0u), select(-1.0, 1.0, (c & 4u) != 0u));
    let local = corner * 0.5 * u.dims.xyz;
    var out: VOut;
    out.clip = u.view_proj * u.model * vec4f(local, 1.0);
    out.local = local;
    return out;
}

// A voxel as straight RGBA: grey voxels are their own opacity.
fn voxel_of(v: vec4f, comps: u32) -> vec4f {
    switch comps {
        case 1u: { return vec4f(v.rrr, v.r); }
        case 2u: { return vec4f(v.rrr, v.a); }
        case 3u: { return vec4f(v.rgb, dot(v.rgb, vec3f(0.2126, 0.7152, 0.0722))); }
        default: { return v; }
    }
}

fn sample_voxel(tc: vec3f) -> vec4f {
    var v: vec4f;
    // Iso surfaces need a continuous field: always filtered there.
    if (u.mode.w & 8u) != 0u && u.mode.x != 2u {
        v = textureSampleLevel(voxels, nearest_s, tc, 0.0);
    } else {
        v = textureSampleLevel(voxels, smooth_s, tc, 0.0);
    }
    return voxel_of(v, u.mode.y);
}

fn intensity(tc: vec3f) -> f32 {
    return sample_voxel(tc).a;
}

// The intensity gradient in texture space, per unit of texture coordinate.
fn gradient(tc: vec3f) -> vec3f {
    let h = u.voxel.xyz;
    let gx = intensity(tc + vec3f(h.x, 0.0, 0.0)) - intensity(tc - vec3f(h.x, 0.0, 0.0));
    let gy = intensity(tc + vec3f(0.0, h.y, 0.0)) - intensity(tc - vec3f(0.0, h.y, 0.0));
    let gz = intensity(tc + vec3f(0.0, 0.0, h.z)) - intensity(tc - vec3f(0.0, 0.0, h.z));
    return vec3f(gx, gy, gz) * 0.5;
}

fn weight(f: u32, k: f32, a0: f32, a1: f32) -> f32 {
    switch f {
        case 1u: { return a0; }
        case 2u: { return a1; }
        case 3u: { return 1.0 - a0; }
        case 4u: { return 1.0 - a1; }
        default: { return k; }
    }
}

const HALF_PI: f32 = 1.5707964;

// Shade one sample with run `r`: `base` is the voxel, `g` its gradient (texture space), `v` towards the eye.
fn shade(r: u32, base: vec4f, s: f32, g: vec3f, tc: vec3f, v: vec3f) -> vec4f {
    var c = base;
    // Gradient magnitude in "intensity per voxel" units, roughly 0..1.
    let gm = clamp(length(g) * 2.0, 0.0, 1.0);
    // Surface normal (towards lower intensity), in the box's space.
    let n = normalize(-g / max(u.dims.xyz, vec3f(1e-6)) + vec3f(1e-9));
    // How much to trust that normal. In nearly flat regions the gradient is 8-bit rounding noise, and its
    // direction would flip with any filtering difference between GPUs: styles that read the normal fade
    // in with the gradient instead of switching on at a threshold.
    let nw = smoothstep(0.02, 0.08, gm);
    let l = u.light.xyz;
    let run = u.runs[r];
    for (var k = run.x; k < run.x + run.y; k++) {
        let op = u.ops[k];
        switch op.k.x {
            case 1u: {
                if op.k.w != 0u {
                    c = textureSampleLevel(transfer, smooth_s, vec2f(s, gm), 0.0);
                } else {
                    c = base;
                }
            }
            case 2u: {
                c.a *= op.p.x + op.p.y * pow(gm, op.p.z);
            }
            case 3u: {
                let cs = abs(dot(n, v));
                // Past 90° − threshold from the view; the step is eased over 0.3 rad so no pixel sits on an edge.
                let on = smoothstep(-0.15, 0.15, acos(clamp(cs, 0.0, 1.0)) - (HALF_PI - op.p.x)) * nw;
                c = vec4f(mix(c.rgb, mix(op.c1.rgb, c.rgb, cs), on), c.a);
            }
            case 4u: {
                let cs = mix(1.0, abs(dot(n, v)), nw);
                c.a *= op.p.x + op.p.y * pow(1.0 - cs, op.p.z);
            }
            case 5u: {
                let f = (1.0 + dot(n, l)) * 0.5;
                c = vec4f(mix(c.rgb, mix(op.c1.rgb, op.c2.rgb, f), nw), c.a);
            }
            case 6u: {
                let steps = f32(max(op.k.w, 1u));
                let x = acos(clamp(abs(dot(n, v)), 0.0, 1.0)) / HALF_PI * steps;
                // Bands with eased edges (a quarter of a band wide), so a pixel on a boundary does not flip.
                let band = min(floor(x) + smoothstep(0.75, 1.0, fract(x)), steps - 1.0);
                let toon = mix(op.c2.rgb, op.c1.rgb, band / max(steps - 1.0, 1.0));
                c = vec4f(mix(c.rgb, toon, nw), c.a);
            }
            case 7u: {
                // p: shininess, alpha, lighting, material; c1 diffuse, c2 specular, c3 emissive.
                let diffuse = select(c.rgb, op.c1.rgb, op.p.w > 0.5);
                if op.p.z > 0.5 {
                    let ndl = max(dot(n, l), 0.0);
                    let h = normalize(l + v);
                    let spec = pow(max(dot(n, h), 0.0), max(op.p.x * 128.0, 1.0));
                    let lit = op.c3.rgb + diffuse * (0.2 + 0.8 * ndl) * u.light.w + op.c2.rgb * spec * u.light.w;
                    // Where there is no surface to light, the material's own colour.
                    c = vec4f(mix(op.c3.rgb + diffuse, lit, nw), c.a);
                } else if op.p.w > 0.5 {
                    c = vec4f(op.c3.rgb + diffuse, c.a);
                }
                if op.p.w > 0.5 {
                    c.a *= op.p.y;
                }
            }
            case 8u: {
                let other = voxel_of(textureSampleLevel(blend, smooth_s, tc, 0.0), 1u);
                let w1 = weight(op.k.y, op.p.x, c.a, other.a);
                let w2 = weight(op.k.z, op.p.y, c.a, other.a);
                c = clamp(c * w1 + other * w2, vec4f(0.0), vec4f(1.0));
            }
            default: {}
        }
    }
    return c;
}

fn over(acc: vec4f, c: vec4f) -> vec4f {
    let a = clamp(c.a, 0.0, 1.0);
    return vec4f(acc.rgb + (1.0 - acc.a) * a * c.rgb, acc.a + (1.0 - acc.a) * a);
}

@fragment
fn fs(in: VOut) -> @location(0) vec4f {
    let half = u.dims.xyz * 0.5;
    let ro = u.eye.xyz;
    let rd = normalize(in.local - ro);
    // Where the ray is inside the box.
    let inv = 1.0 / select(rd, vec3f(1e-9), abs(rd) < vec3f(1e-9));
    let ta = (-half - ro) * inv;
    let tb = (half - ro) * inv;
    let t0 = max(max(max(min(ta.x, tb.x), min(ta.y, tb.y)), min(ta.z, tb.z)), 0.0);
    let t1 = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z));
    if t1 <= t0 {
        discard;
    }
    let step = u.eye.w;
    // Start each pixel's ray a different fraction of a step in (interleaved gradient noise), so the
    // samples' layers do not show as rings.
    let jitter = fract(52.982918 * fract(dot(in.clip.xy, vec2f(0.06711056, 0.00583715))));
    let count = min(u32(ceil((t1 - t0) / step)), 1024u);
    // Opacities are given per voxel; correct them for the step actually taken.
    let correct = step / u.dims.w;
    let v = -rd;
    let kind = u.mode.x;
    var acc = vec4f(0.0);
    var proj = select(0.0, 1.0, u.extra.y == 1.0);
    var sum = 0.0;
    var seen = 0.0;
    var prev_s = -1.0;
    var prev_tc = vec3f(0.0);
    for (var i = 0u; i < count; i++) {
        let t = t0 + (f32(i) + jitter) * step;
        let p = ro + rd * t;
        let tc = p / u.dims.xyz + 0.5;
        let base = sample_voxel(tc);
        let s = base.a;
        if kind == 3u {
            if u.extra.y == 0.0 {
                if s < proj && proj >= u.extra.x && u.extra.x > 0.0 {
                    break; // the first local maximum above the threshold
                }
                proj = max(proj, s);
            } else if u.extra.y == 1.0 {
                if s > 0.0 { proj = min(proj, s); seen = 1.0; }
            } else {
                sum += s;
                seen += 1.0;
            }
            continue;
        }
        if kind == 2u {
            // Iso surfaces: where the intensity crosses a value.
            if prev_s >= 0.0 {
                let nv = u32(u.extra.z);
                for (var j = 0u; j < nv; j++) {
                    let iv = u.iso[j / 4u][j % 4u];
                    let crossed = (prev_s - iv) * (s - iv) <= 0.0 && prev_s != s;
                    if crossed || (u.extra.x > 0.0 && abs(s - iv) <= u.extra.x && abs(prev_s - iv) > u.extra.x) {
                        let f = select(1.0, clamp((iv - prev_s) / (s - prev_s), 0.0, 1.0), prev_s != s);
                        let hit = mix(prev_tc, tc, f);
                        let g = gradient(hit);
                        let r = min(j, max(u.mode.z, 1u) - 1u);
                        var c = vec4f(sample_voxel(hit).rgb, 1.0);
                        if u.runs[r].y == 0u {
                            // No style: lit by the volume's light, both sides.
                            let n = normalize(-g / max(u.dims.xyz, vec3f(1e-6)) + vec3f(1e-9));
                            c = vec4f(c.rgb * (0.25 + 0.75 * abs(dot(n, u.light.xyz)) * u.light.w), 1.0);
                        } else {
                            c = shade(r, c, iv, g, hit, v);
                        }
                        acc = over(acc, c);
                    }
                }
            }
            prev_s = s;
            prev_tc = tc;
        } else {
            var r = 0u;
            if kind == 1u {
                if (u.mode.w & 2u) != 0u {
                    r = u32(round(textureSampleLevel(ids, nearest_s, tc, 0.0).r * 255.0));
                }
                if r >= u.mode.z || u.runs[r].z == 0u {
                    continue;
                }
            }
            if s <= 0.0 && u.runs[r].y == 0u {
                continue;
            }
            let g = gradient(tc);
            var c = shade(r, base, s, g, tc, v);
            c.a = 1.0 - pow(1.0 - clamp(c.a, 0.0, 0.9999), correct);
            acc = over(acc, c);
        }
        if acc.a > 0.99 {
            break;
        }
    }
    if kind == 3u {
        if u.extra.y == 2.0 {
            proj = sum / max(seen, 1.0);
        } else if u.extra.y == 1.0 && seen == 0.0 {
            proj = 0.0;
        }
        return vec4f(vec3f(proj), proj);
    }
    return acc;
}
