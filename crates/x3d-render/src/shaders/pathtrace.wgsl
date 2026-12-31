// pathtrace.wgsl: truth mode (see pathtrace.rs). One path per pixel per dispatch, accumulated.
// Loaded after pt_display.wgsl (colour helpers and tone maps, shared with denoise.wgsl).

struct Tri {
    v0: vec4f, v1: vec4f, v2: vec4f,   // positions; v0.w = material, v1.w = flags (bits)
    n0: vec4f, n1: vec4f, n2: vec4f,
    t0: vec4f, t1: vec4f, t2: vec4f,   // uv, z = RGBA8 vertex colour (bits)
}
struct Node { lo: vec3f, index: u32, hi: vec3f, count: u32 }
struct Params {
    inv_view_proj: mat4x4f,
    eye: vec4f,          // w = 1 parallel projection
    forward: vec4f,      // w = headlight on
    dims: vec4u,         // width, height, frame, light count
    opts: vec4u,         // max bounces, tone map, triangle count, seed
    offsets: vec4u,      // table offsets: lights, texture infos; sky count, ground count
    pano: array<vec4u, 2>,
    env: array<vec4u, 2>, // env[1].z = 1 on
    env_color: vec4f,
    env_rot: mat4x4f,
    look: vec4f,         // exposure, fog range (0 off), fog exponential, -
    fog_color: vec4f,
    sky: array<vec4f, 8>,
    ground: array<vec4f, 8>,
    clips: array<vec4f, 8>,
    grid_lo: vec4f,      // w = cells per axis (0: one global light list)
    grid_hi: vec4f,
    offsets2: vec4u,     // table offsets: extras, grid cells, grid entries
    local_fogs: array<vec4f, 8>, // two rows each: (range, exponential), colour
}

// The table: materials (10 rows each), extras (MultiTexture blocks), lights (5 rows), the light grid's cells
// (first entry, count; the last cell is the global list) and entries (light, cumulative power), then texture
// infos (1 row).
//   material: 0 base rgb + metallic | 1 emissive rgb + roughness | 2 specular colour + specular factor
//             (classic: shininess exponent) | 3 ior, clearcoat, clearcoat roughness, alpha | 4 sheen rgb +
//             sheen roughness | 5 textures (base, normal, metallic-roughness, emissive: index + 1) |
//             6 flags, back material, light mask, clip mask | 7 normal scale, MultiTexture block (extras
//             offset + 1), LocalFog + 1 | 8, 9 reflection cube faces (texture + 1), mode, add
//   MultiTexture block: factor | stage count | per stage: rgb mode, alpha mode, flags, texture; s row; t row
//   light:    0 colour + kind (0 dir, 1 point, 2 spot) | 1 position + radius | 2 direction + beamWidth |
//             3 attenuation + cutOffAngle | 4 scope bit, -, intensity
//   texture:  offset, width, height, flags (1 repeat s, 2 repeat t, 4 nearest, 8 mirror s, 16 mirror t)

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> tris: array<Tri>;
@group(0) @binding(2) var<storage, read> nodes: array<Node>;
@group(0) @binding(3) var<storage, read> table: array<vec4f>;
@group(0) @binding(4) var<storage, read> texels: array<u32>;
@group(0) @binding(5) var<storage, read_write> accum: array<vec4f>;  // radiance sum, samples
@group(0) @binding(6) var<storage, read_write> guide: array<vec4f>;  // 2 per pixel: albedo + lum², normal + depth
@group(0) @binding(7) var out_tex: texture_storage_2d<rgba8unorm, write>;

const PI = 3.14159265;
const BIG = 1e30;
const NONE = 0xffffffffu;

const TRI_TEST = 1u;
const TRI_SOLID = 2u;
const MAT_PHYSICAL = 1u;
const MAT_UNLIT = 2u;
const MAT_VERTEX_COLORS = 4u;
const MAT_ALPHA = 8u;
const MAT_BACK = 16u;
const MAT_CLIPPED = 32u;
const MAT_ROWS = 10u;
const LIGHT_ROWS = 5u;
const ALL_LIGHTS_UP_TO = 8u;
const LIGHT_SAMPLES = 2u;
const REFLECT_FACES = 1u;
const REFLECT_BACKGROUND = 2u;
const REFLECT_MIRROR = 3u;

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

fn pow5(x: f32) -> f32 { let x2 = x * x; return x2 * x2 * x; }

// --- textures --------------------------------------------------------------------
fn texel(off: u32, w: u32, x: u32, y: u32) -> vec4f {
    return unpack4x8unorm(texels[off + y * w + x]);
}

fn wrap(i: i32, n: i32, repeat: bool, mirror: bool) -> u32 {
    if mirror {
        let k = ((i % (2 * n)) + 2 * n) % (2 * n);
        return u32(select(k, 2 * n - 1 - k, k >= n));
    }
    if repeat { return u32(((i % n) + n) % n); }
    return u32(clamp(i, 0, n - 1));
}

// Texture `id` (index + 1) at image coordinates `uv` (0..1, v down the image): bilinear, or nearest.
fn tex(id: u32, uv: vec2f) -> vec4f {
    let info = bitcast<vec4u>(table[P.offsets.y + id - 1u]);
    let size = vec2i(i32(info.y), i32(info.z));
    let rs = (info.w & 1u) != 0u;
    let rt = (info.w & 2u) != 0u;
    let ms = (info.w & 8u) != 0u;
    let mt = (info.w & 16u) != 0u;
    let st = uv * vec2f(size);
    if (info.w & 4u) != 0u {
        let i = vec2i(floor(st));
        return texel(info.x, info.y, wrap(i.x, size.x, rs, ms), wrap(i.y, size.y, rt, mt));
    }
    let f = st - 0.5;
    let i = vec2i(floor(f));
    let fr = f - floor(f);
    let x0 = wrap(i.x, size.x, rs, ms);
    let x1 = wrap(i.x + 1, size.x, rs, ms);
    let y0 = wrap(i.y, size.y, rt, mt);
    let y1 = wrap(i.y + 1, size.y, rt, mt);
    let a = mix(texel(info.x, info.y, x0, y0), texel(info.x, info.y, x1, y0), fr.x);
    let b = mix(texel(info.x, info.y, x0, y1), texel(info.x, info.y, x1, y1), fr.x);
    return mix(a, b, fr.y);
}

// The cube face a direction falls on and where (GPU face order +X −X +Y −Y +Z −Z; see environment.rs).
fn cube_face(d: vec3f) -> vec3f {
    let a = abs(d);
    var f: f32; var sc: f32; var tc: f32; var ma: f32;
    if a.x >= a.y && a.x >= a.z {
        ma = a.x;
        if d.x > 0.0 { f = 0.0; sc = -d.z; tc = -d.y; } else { f = 1.0; sc = d.z; tc = -d.y; }
    } else if a.y >= a.z {
        ma = a.y;
        if d.y > 0.0 { f = 2.0; sc = d.x; tc = d.z; } else { f = 3.0; sc = d.x; tc = -d.z; }
    } else {
        ma = a.z;
        if d.z > 0.0 { f = 4.0; sc = d.x; tc = -d.y; } else { f = 5.0; sc = -d.x; tc = -d.y; }
    }
    return vec3f(f, 0.5 * (sc / ma + 1.0), 0.5 * (tc / ma + 1.0));
}

fn face_id(faces: array<vec4u, 2>, f: u32) -> u32 {
    if f < 4u { return faces[0][f]; }
    return faces[1][f - 4u];
}

// --- background and environment ----------------------------------------------------
// A colour ramp: colours[0] at angle 0, colours[i] at colours[i].w, the last one held past its angle.
fn ramp(c: array<vec4f, 8>, count: u32, angle: f32) -> vec3f {
    var out = c[0].rgb;
    for (var i = 1u; i < count; i++) {
        let a0 = c[i - 1u].w;
        let a1 = c[i].w;
        if angle >= a1 { out = c[i].rgb; continue; }
        if angle > a0 { out = mix(c[i - 1u].rgb, c[i].rgb, (angle - a0) / max(a1 - a0, 1e-6)); }
        break;
    }
    return out;
}

fn gradient(d: vec3f) -> vec3f {
    let up = clamp(d.y, -1.0, 1.0);
    // The ground covers the sky up to its last angle, measured from the nadir (one colour: the lower half).
    let ng = P.offsets.w;
    if ng > 0u {
        let from_nadir = acos(-up);
        let reach = select(P.ground[ng - 1u].w, PI * 0.5, ng == 1u);
        if from_nadir <= reach { return srgb_to_linear(ramp(P.ground, ng, from_nadir)); }
    }
    return srgb_to_linear(ramp(P.sky, max(P.offsets.z, 1u), acos(up)));
}

// What a ray leaving the scene shows when the camera sees along it: the panorama over the gradient.
fn background(d: vec3f) -> vec3f {
    var c = gradient(d);
    let cf = cube_face(d);
    let id = face_id(P.pano, u32(cf.x));
    if id > 0u {
        let t = tex(id, cf.yz);
        c = mix(c, srgb_to_linear(t.rgb), t.a);
    }
    return c;
}

// The EnvironmentLight's radiance along d (what a bounce that escapes receives).
fn environment(d: vec3f) -> vec3f {
    if P.env[1].z == 0u { return vec3f(0.0); }
    let r = (P.env_rot * vec4f(d, 0.0)).xyz;
    let cf = cube_face(r);
    return srgb_to_linear(tex(face_id(P.env, u32(cf.x)), cf.yz).rgb) * P.env_color.rgb;
}

// --- materials ---------------------------------------------------------------------
fn mat_row(m: u32, row: u32) -> vec4f { return table[m * MAT_ROWS + row]; }

fn bary(h: vec2f) -> vec3f { return vec3f(1.0 - h.x - h.y, h.x, h.y); }

fn tri_uv(tr: Tri, b: vec3f) -> vec2f { return tr.t0.xy * b.x + tr.t1.xy * b.y + tr.t2.xy * b.z; }
// X3D's t runs up the image; texel rows run down.
fn image_uv(st: vec2f) -> vec2f { return vec2f(st.x, 1.0 - st.y); }

fn tri_color(tr: Tri, b: vec3f) -> vec4f {
    return unpack4x8unorm(bitcast<u32>(tr.t0.z)) * b.x + unpack4x8unorm(bitcast<u32>(tr.t1.z)) * b.y
         + unpack4x8unorm(bitcast<u32>(tr.t2.z)) * b.z;
}

// Which material a hit uses: the back one for a TwoSidedMaterial seen from behind.
fn material_of(tr: Tri, d: vec3f) -> u32 {
    let m = bitcast<u32>(tr.v0.w);
    let flags = bitcast<u32>(mat_row(m, 6u).x);
    if (flags & MAT_BACK) != 0u {
        let ng = cross(tr.v1.xyz - tr.v0.xyz, tr.v2.xyz - tr.v0.xyz);
        if dot(ng, d) > 0.0 { return bitcast<u32>(mat_row(m, 6u).y); }
    }
    return m;
}

// One MultiTexture stage's arithmetic (as scene.wgsl): a1 its texture, a2 what came before.
fn combine(mode: u32, a1: vec4f, a2: vec4f, factor: vec4f, diffuse_alpha: f32) -> vec4f {
    switch mode {
        case 0u: { return a1 * a2; }
        case 1u: { return a1 * a2 * 2.0; }
        case 2u: { return a1 * a2 * 4.0; }
        case 3u: { return a1; }
        case 4u: { return a2; }
        case 5u: { return a1 + a2; }
        case 6u: { return a1 + a2 - 0.5; }
        case 7u: { return (a1 + a2 - 0.5) * 2.0; }
        case 8u: { return a1 + a2 - a1 * a2; }
        case 9u: { return a1 - a2; }
        case 10u: { return mix(a2, a1, diffuse_alpha); }
        case 11u: { return mix(a2, a1, a1.a); }
        case 12u: { return mix(a2, a1, factor.a); }
        case 13u: { return mix(a2, a1, a2.a); }
        case 14u: { return a1 + a2 * a1.a; }
        case 15u: { return a1 + a2 * (1.0 - a1.a); }
        case 16u: { return (1.0 - a1) * a2 + a1.a; }
        case 17u: { return vec4f(dot((a1.rgb - 0.5) * 2.0, (a2.rgb - 0.5) * 2.0)); }
        default: { return a2; }
    }
}

// The MultiTexture block at `at` (extras offset + 1) over `diffuse` (display values), as scene.wgsl's
// multi_texture. Every stage reads the first texture coordinate set.
fn multi_texture(at: u32, uv: vec2f, diffuse: vec4f, specular: vec3f) -> vec4f {
    let base = P.offsets2.x + at - 1u;
    let factor = table[base];
    let count = min(bitcast<u32>(table[base + 1u].x), 8u);
    var current = diffuse;
    for (var i = 0u; i < count; i++) {
        let r = base + 2u + i * 3u;
        let info = bitcast<vec4u>(table[r]);
        if info.x == 18u || info.w == 0u { continue; }
        let c = vec4f(uv, 0.0, 1.0);
        var st = vec2f(dot(table[r + 1u], c), dot(table[r + 2u], c));
        if (info.z & 32u) == 0u { st.x = clamp(st.x, 0.0, 1.0); }
        if (info.z & 64u) == 0u { st.y = clamp(st.y, 0.0, 1.0); }
        var a1 = tex(info.w, image_uv(st));
        if (info.z & 4u) != 0u { a1 = vec4f(a1.a); }
        if (info.z & 2u) != 0u { a1 = vec4f(1.0 - a1.rgb, a1.a); }
        var a2 = current;
        if (info.z & 1u) != 0u { a2 = factor; }
        if (info.z & 8u) != 0u { a2 = diffuse; }
        if (info.z & 16u) != 0u { a2 = vec4f(specular, 1.0); }
        let rgb = combine(info.x, a1, a2, factor, diffuse.a);
        var alpha = combine(info.y, a1, a2, factor, diffuse.a).a;
        if info.x == 17u { alpha = a2.a; }
        current = clamp(vec4f(rgb.rgb, alpha), vec4f(0.0), vec4f(1.0));
    }
    return current;
}

// How opaque the surface is at a hit: material alpha × texture alpha × vertex alpha.
fn alpha_at(tr: Tri, m: u32, b: vec3f) -> f32 {
    let flags = bitcast<u32>(mat_row(m, 6u).x);
    if (flags & MAT_ALPHA) == 0u { return 1.0; }
    var a = mat_row(m, 3u).w;
    let t = bitcast<u32>(mat_row(m, 5u).x);
    let uv = tri_uv(tr, b);
    if t > 0u { a *= tex(t, image_uv(uv)).a; }
    if (flags & MAT_VERTEX_COLORS) != 0u { a *= tri_color(tr, b).a; }
    let multi = bitcast<u32>(mat_row(m, 7u).y);
    if multi > 0u { a = multi_texture(multi, uv, vec4f(1.0, 1.0, 1.0, a), vec3f(0.0)).a; }
    return a;
}

// Is a hit at p cut away by one of the material's clip planes?
fn clipped(m: u32, p: vec3f) -> bool {
    let mask = bitcast<u32>(mat_row(m, 6u).w);
    for (var i = 0u; i < 8u; i++) {
        if (mask & (1u << i)) != 0u && dot(P.clips[i].xyz, p) + P.clips[i].w < 0.0 { return true; }
    }
    return false;
}

// --- intersection ----------------------------------------------------------------
struct Hit { t: f32, tri: u32, u: f32, v: f32 }

fn hit_tri(o: vec3f, d: vec3f, tr: Tri, tmax: f32) -> vec3f {   // (t, u, v); t < 0 = miss
    let e1 = tr.v1.xyz - tr.v0.xyz;
    let e2 = tr.v2.xyz - tr.v0.xyz;
    let p = cross(d, e2);
    let det = dot(e1, p);
    if abs(det) < 1e-12 { return vec3f(-1.0); }
    // det > 0: the ray meets the front (counter-clockwise) side. Solid geometry has no back.
    if det < 0.0 && (bitcast<u32>(tr.v1.w) & TRI_SOLID) != 0u { return vec3f(-1.0); }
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

// Does the ray stop at this candidate? Clip planes cut it away; alpha lets it through with probability 1 − α.
fn accepts(o: vec3f, d: vec3f, tr: Tri, h: vec3f) -> bool {
    if (bitcast<u32>(tr.v1.w) & TRI_TEST) == 0u { return true; }
    let m = material_of(tr, d);
    let flags = bitcast<u32>(mat_row(m, 6u).x);
    if (flags & MAT_CLIPPED) != 0u && clipped(m, o + d * h.x) { return false; }
    if (flags & MAT_ALPHA) != 0u {
        let a = alpha_at(tr, m, bary(h.yz));
        if a < 1.0 && rand() >= a { return false; }
    }
    return true;
}

// Nearest hit (any = false), or whether anything is hit before tmax (any = true).
fn shoot(o: vec3f, d: vec3f, tmax_in: f32, any: bool) -> Hit {
    var best = Hit(tmax_in, NONE, 0.0, 0.0);
    if P.opts.z == 0u { return best; }
    let inv_d = 1.0 / select(d, vec3f(1e-12), abs(d) < vec3f(1e-12));
    var stack: array<u32, 64>;
    var sp = 1u;
    stack[0] = 0u;
    while sp > 0u {
        sp--;
        let at = stack[sp];
        let n = nodes[at];
        if hit_box(o, inv_d, n.lo, n.hi, best.t) >= BIG { continue; }
        if n.count > 0u {
            for (var i = n.index; i < n.index + n.count; i++) {
                let tr = tris[i];
                let h = hit_tri(o, d, tr, best.t);
                if h.x > 0.0 && accepts(o, d, tr, h) {
                    best = Hit(h.x, i, h.y, h.z);
                    if any { return best; }
                }
            }
        } else if sp + 2u <= 64u {
            stack[sp] = n.index;     // right child
            stack[sp + 1u] = at + 1u; // left child: right after its parent
            sp += 2u;
        }
    }
    return best;
}

fn unoccluded(p: vec3f, l: vec3f, dist: f32) -> bool {
    return shoot(p, l, dist * 0.999, true).tri == NONE;
}

// --- surfaces ----------------------------------------------------------------------
struct Surface {
    n: vec3f,
    physical: bool,
    unlit: bool,
    emissive: vec3f,
    // physical
    diffuse: vec3f,
    f0: vec3f,
    f90: f32,
    a2: f32,
    coat: f32,
    coat_a2: f32,
    sheen: vec3f,
    sheen_rough: f32,
    // GeneratedCubeMapTexture: a mirror tinted by `mirror`
    is_mirror: bool,
    mirror: vec3f,
    // classic
    base: vec3f,
    spec: vec3f,
    shininess: f32,
    light_mask: u32,
}

fn basis(n: vec3f) -> mat3x3f {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n);
}

// A cube map texture's colour (display values) along the view ray reflected off n.
fn reflection_of(m: u32, d: vec3f, n: vec3f) -> vec3f {
    let r = reflect(d, n);
    let mode = bitcast<u32>(mat_row(m, 9u).z);
    if mode == REFLECT_BACKGROUND { return linear_to_srgb(background(r)); }
    let cf = cube_face(r);
    let f = u32(cf.x);
    let faces = array<vec4u, 2>(bitcast<vec4u>(mat_row(m, 8u)), bitcast<vec4u>(mat_row(m, 9u)));
    return tex(face_id(faces, f), cf.yz).rgb;
}

fn surface_at(tr: Tri, m: u32, b: vec3f, n_in: vec3f, d: vec3f) -> Surface {
    var s: Surface;
    let flags = bitcast<u32>(mat_row(m, 6u).x);
    let texs = bitcast<vec4u>(mat_row(m, 5u));
    let st = tri_uv(tr, b);
    let uv = image_uv(st);
    let multi = bitcast<u32>(mat_row(m, 7u).y);
    let reflect_mode = bitcast<u32>(mat_row(m, 9u).z);
    let reflect_add = bitcast<u32>(mat_row(m, 9u).w) == 1u;
    var n = n_in;
    s.physical = (flags & MAT_PHYSICAL) != 0u;
    s.unlit = (flags & MAT_UNLIT) != 0u;
    s.light_mask = bitcast<u32>(mat_row(m, 6u).z);
    let vc = (flags & MAT_VERTEX_COLORS) != 0u;
    let color = tri_color(tr, b).rgb;

    // Normal map, in the frame the texture coordinates span.
    if texs.y > 0u && !s.unlit {
        let e1 = tr.v1.xyz - tr.v0.xyz;
        let e2 = tr.v2.xyz - tr.v0.xyz;
        let d1 = tr.t1.xy - tr.t0.xy;
        let d2 = tr.t2.xy - tr.t0.xy;
        let det = d1.x * d2.y - d2.x * d1.y;
        if abs(det) > 1e-12 {
            let t = (e1 * d2.y - e2 * d1.y) / det;
            let bt = (e2 * d1.x - e1 * d2.x) / det;
            let tn = t - n * dot(n, t);
            if dot(tn, tn) > 1e-12 {
                let tu = normalize(tn);
                let bv = cross(n, tu) * select(-1.0, 1.0, dot(cross(n, tu), bt) >= 0.0);
                let scale = mat_row(m, 7u).x;
                // The map's green points along +t (the bitangent), as in the rasterizer.
                let mapped = (tex(texs.y, uv).rgb * 2.0 - 1.0) * vec3f(scale, scale, 1.0);
                n = normalize(tu * mapped.x + bv * mapped.y + n * mapped.z);
            }
        }
    }
    s.n = n;

    let r0 = mat_row(m, 0u);
    let r1 = mat_row(m, 1u);
    if s.unlit {
        var e = linear_to_srgb(r1.rgb);
        if vc { e = color; }
        if texs.x > 0u { e *= tex(texs.x, uv).rgb; }
        if multi > 0u { e = multi_texture(multi, st, vec4f(e, 1.0), vec3f(0.0)).rgb; }
        if reflect_mode != 0u && reflect_mode != REFLECT_MIRROR {
            let rc = reflection_of(m, d, n);
            e = min(select(e * rc, e + rc, reflect_add), vec3f(1.0));
        }
        s.emissive = srgb_to_linear(e);
        return s;
    }
    if s.physical {
        var base = r0.rgb;
        if vc { base *= color; }
        if texs.x > 0u { base *= srgb_to_linear(tex(texs.x, uv).rgb); }
        if multi > 0u {
            base = srgb_to_linear(multi_texture(multi, st, vec4f(linear_to_srgb(base), 1.0),
                                                linear_to_srgb(mat_row(m, 2u).rgb)).rgb);
        }
        if reflect_mode == REFLECT_MIRROR {
            s.is_mirror = true;
            s.mirror = base;
        } else if reflect_mode != 0u {
            let rc = srgb_to_linear(reflection_of(m, d, n));
            base = select(base * rc, base + rc, reflect_add);
        }
        var metallic = r0.w;
        var rough = r1.w;
        if texs.z > 0u {
            let mr = tex(texs.z, uv);
            rough *= mr.g;
            metallic *= mr.b;
        }
        var e = r1.rgb;
        if texs.w > 0u { e *= srgb_to_linear(tex(texs.w, uv).rgb); }
        let r2 = mat_row(m, 2u);
        let r3 = mat_row(m, 3u);
        let r4 = mat_row(m, 4u);
        let ior = r3.x;
        let k = (ior - 1.0) / (ior + 1.0);
        let dielectric_f0 = min(vec3f(k * k) * r2.rgb, vec3f(1.0)) * r2.w;
        s.f0 = mix(dielectric_f0, base, metallic);
        s.f90 = mix(r2.w, 1.0, metallic);
        s.diffuse = base * (1.0 - metallic);
        let a = max(rough * rough, 0.002);
        s.a2 = a * a;
        s.coat = r3.y;
        let ca = max(r3.z * r3.z, 0.002);
        s.coat_a2 = ca * ca;
        s.sheen = r4.rgb;
        s.sheen_rough = r4.w;
        s.emissive = e;
        return s;
    }
    // Classic: a Color node replaces the diffuse colour; textures multiply it (display values).
    var base = linear_to_srgb(r0.rgb);
    if vc { base = color; }
    if texs.x > 0u { base *= tex(texs.x, uv).rgb; }
    if multi > 0u { base = multi_texture(multi, st, vec4f(base, 1.0), linear_to_srgb(mat_row(m, 2u).rgb)).rgb; }
    if reflect_mode == REFLECT_MIRROR {
        s.is_mirror = true;
        s.mirror = srgb_to_linear(base);
    } else if reflect_mode != 0u {
        let rc = reflection_of(m, d, n);
        base = min(select(base * rc, base + rc, reflect_add), vec3f(1.0));
    }
    var e = r1.rgb;
    if texs.w > 0u { e *= srgb_to_linear(tex(texs.w, uv).rgb); }
    s.base = srgb_to_linear(base);
    s.spec = mat_row(m, 2u).rgb;
    s.shininess = mat_row(m, 2u).w;
    s.emissive = e;
    return s;
}

// GGX D × height-correlated Smith V.
fn ggx_dv(a2: f32, n_dot_h: f32, n_dot_l: f32, n_dot_v: f32) -> f32 {
    let dd = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * dd * dd);
    let vis = 0.5 / (n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2)
                   + n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2));
    return d * vis;
}

// Charlie sheen distribution (Estevez & Kulla 2017) with Neubelt's visibility.
fn sheen_dv(roughness: f32, n_dot_h: f32, n_dot_l: f32, n_dot_v: f32) -> f32 {
    let inv = 1.0 / max(roughness * roughness, 0.005);
    let sin2 = max(1.0 - n_dot_h * n_dot_h, 0.0);
    let d = (2.0 + inv) * pow(sin2, inv * 0.5) / (2.0 * PI);
    return d / (4.0 * (n_dot_l + n_dot_v - n_dot_l * n_dot_v));
}

// Directional albedo of the white sheen lobe (the rasterizer's table: rows roughness, columns N·V).
const SHEEN_E = array<f32, 64>(
    1.000, 0.316, 0.014, 0.000, 0.000, 0.000, 0.000, 0.000,
    1.000, 0.646, 0.170, 0.037, 0.006, 0.001, 0.000, 0.000,
    1.000, 0.667, 0.353, 0.182, 0.086, 0.035, 0.010, 0.001,
    0.929, 0.597, 0.392, 0.257, 0.163, 0.095, 0.048, 0.016,
    0.770, 0.542, 0.394, 0.289, 0.209, 0.144, 0.092, 0.049,
    0.681, 0.504, 0.388, 0.303, 0.236, 0.179, 0.129, 0.085,
    0.625, 0.478, 0.381, 0.310, 0.252, 0.202, 0.158, 0.116,
    0.588, 0.460, 0.376, 0.314, 0.263, 0.219, 0.179, 0.141,
);

fn sheen_albedo(n_dot_v: f32, roughness: f32) -> f32 {
    let x = clamp(n_dot_v, 0.0, 1.0) * 7.0;
    let y = clamp(roughness, 0.0, 1.0) * 7.0;
    let x0 = min(u32(x), 6u);
    let y0 = min(u32(y), 6u);
    let fx = x - f32(x0);
    let fy = y - f32(y0);
    let a = mix(SHEEN_E[y0 * 8u + x0], SHEEN_E[y0 * 8u + x0 + 1u], fx);
    let b = mix(SHEEN_E[(y0 + 1u) * 8u + x0], SHEEN_E[(y0 + 1u) * 8u + x0 + 1u], fx);
    return mix(a, b, fy);
}

// The physical BRDF: coat ∘ (sheen ∘ base), as the rasterizer's pbr_light.
fn brdf_physical(s: Surface, v: vec3f, l: vec3f) -> vec3f {
    let n_dot_l = dot(s.n, l);
    if n_dot_l <= 0.0 { return vec3f(0.0); }
    let n_dot_v = max(dot(s.n, v), 1e-4);
    let h = normalize(l + v);
    let n_dot_h = max(dot(s.n, h), 0.0);
    let fw = pow5(1.0 - max(dot(v, h), 0.0));
    let f = s.f0 + (vec3f(s.f90) - s.f0) * fw;
    var brdf = (1.0 - f) * s.diffuse / PI + ggx_dv(s.a2, n_dot_h, n_dot_l, n_dot_v) * f;
    if any(s.sheen > vec3f(0.0)) {
        let scale = 1.0 - max(max(s.sheen.r, s.sheen.g), s.sheen.b) * sheen_albedo(n_dot_v, s.sheen_rough);
        brdf = brdf * scale + s.sheen * sheen_dv(s.sheen_rough, n_dot_h, n_dot_l, n_dot_v);
    }
    if s.coat > 0.0 {
        let fc = s.coat * (0.04 + 0.96 * fw);
        brdf = brdf * (1.0 - fc) + fc * ggx_dv(s.coat_a2, n_dot_h, n_dot_l, n_dot_v);
    }
    return brdf;
}

// What a light of colour c (linear, × intensity × reach) arriving along l adds at the surface toward v.
fn direct(s: Surface, v: vec3f, l: vec3f, c: vec3f) -> vec3f {
    let n_dot_l = dot(s.n, l);
    if n_dot_l <= 0.0 { return vec3f(0.0); }
    if s.physical { return brdf_physical(s, v, l) * c * n_dot_l; }
    // X3D's classic equation, in linear light (the light colour is a display value there).
    let h = normalize(l + v);
    let spec = s.spec * pow(max(dot(s.n, h), 0.0), s.shininess);
    return (s.base * n_dot_l + spec) * c;
}

// X3D light reach at p: direction to the light, its distance, and the attenuated colour.
struct LightSample { l: vec3f, dist: f32, c: vec3f }
fn sample_light(i: u32, p: vec3f, physical: bool) -> LightSample {
    let at = P.offsets.x + i * LIGHT_ROWS;
    let r0 = table[at];
    let r1 = table[at + 1u];
    let r2 = table[at + 2u];
    let r3 = table[at + 3u];
    let intensity = table[at + 4u].z;
    let kind = u32(r0.w);
    let color = select(srgb_to_linear(r0.rgb), r0.rgb, physical) * intensity;
    if kind == 0u { return LightSample(-r2.xyz, BIG, color); }
    let to = r1.xyz - p;
    let d = length(to);
    let l = to / max(d, 1e-6);
    if d > r1.w { return LightSample(l, d, vec3f(0.0)); }
    let a = r3.xyz;
    var reach = 1.0 / max(a.x + a.y * d + a.z * d * d, 1.0);
    if kind == 2u {
        let angle = acos(clamp(dot(-l, r2.xyz), -1.0, 1.0));
        let cut = r3.w;
        let beam = min(r2.w, cut);
        if angle >= cut { reach = 0.0; } else if angle > beam { reach *= (angle - cut) / (beam - cut); }
    }
    return LightSample(l, d, color * reach);
}

fn light_bit(i: u32) -> u32 { return bitcast<u32>(table[P.offsets.x + i * LIGHT_ROWS + 4u].x); }

// One light's shadowed contribution.
fn light_term(i: u32, s: Surface, p: vec3f, lift: vec3f, ng: vec3f, v: vec3f) -> vec3f {
    if (light_bit(i) & s.light_mask) == 0u { return vec3f(0.0); }
    let ls = sample_light(i, p, s.physical);
    if all(ls.c <= vec3f(0.0)) || dot(s.n, ls.l) <= 0.0 || dot(ng, ls.l) <= 0.0 { return vec3f(0.0); }
    if !unoccluded(lift, ls.l, ls.dist) { return vec3f(0.0); }
    return direct(s, v, ls.l, ls.c);
}

// A light list of the grid (first entry, count): all of it when short, else a few lights picked by power.
fn light_list(cell: u32, s: Surface, p: vec3f, lift: vec3f, ng: vec3f, v: vec3f) -> vec3f {
    let c = bitcast<vec2u>(table[P.offsets2.y + cell].xy);
    let first = P.offsets2.z + c.x;
    var sum = vec3f(0.0);
    if c.y <= ALL_LIGHTS_UP_TO {
        for (var k = 0u; k < c.y; k++) {
            sum += light_term(bitcast<u32>(table[first + k].x), s, p, lift, ng, v);
        }
        return sum;
    }
    for (var k = 0u; k < LIGHT_SAMPLES; k++) {
        let r = rand();
        var lo = 0u;
        var hi = c.y - 1u;
        while lo < hi {
            let mid = (lo + hi) / 2u;
            if table[first + mid].y < r { lo = mid + 1u; } else { hi = mid; }
        }
        let prev = select(0.0, table[first + lo - 1u].y, lo > 0u);
        let pmf = max(table[first + lo].y - prev, 1e-8);
        sum += light_term(bitcast<u32>(table[first + lo].x), s, p, lift, ng, v) / (pmf * f32(LIGHT_SAMPLES));
    }
    return sum;
}

// Every light that can reach p: the global list, plus p's grid cell.
fn lights_at(s: Surface, p: vec3f, lift: vec3f, ng: vec3f, v: vec3f) -> vec3f {
    let n = u32(P.grid_lo.w);
    var sum = light_list(n * n * n, s, p, lift, ng, v);
    if n > 0u {
        let size = (P.grid_hi.xyz - P.grid_lo.xyz) / f32(n);
        let c = vec3u(clamp(floor((p - P.grid_lo.xyz) / size), vec3f(0.0), vec3f(f32(n - 1u))));
        sum += light_list((c.z * n + c.y) * n + c.x, s, p, lift, ng, v);
    }
    return sum;
}

// --- the next direction ------------------------------------------------------------
struct Bounce { l: vec3f, weight: vec3f, ok: bool }

fn ggx_half(tbn: mat3x3f, a2: f32, r1: f32, r2: f32) -> vec3f {
    let cos_h = sqrt((1.0 - r1) / (1.0 + (a2 - 1.0) * r1));
    let sin_h = sqrt(max(1.0 - cos_h * cos_h, 0.0));
    return tbn * vec3f(sin_h * cos(2.0 * PI * r2), sin_h * sin(2.0 * PI * r2), cos_h);
}

fn ggx_pdf(n: vec3f, v: vec3f, l: vec3f, a2: f32) -> f32 {
    let h = normalize(l + v);
    let n_dot_h = max(dot(n, h), 0.0);
    let dd = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * dd * dd) * n_dot_h / (4.0 * max(dot(v, h), 1e-4));
}

fn cosine_dir(tbn: mat3x3f, r1: f32, r2: f32) -> vec3f {
    let r = sqrt(r1);
    return tbn * vec3f(r * cos(2.0 * PI * r2), r * sin(2.0 * PI * r2), sqrt(max(1.0 - r1, 0.0)));
}

// Physical: diffuse, specular and coat lobes, one picked by its expected weight; the weight divides by
// the mixture's pdf, so every lobe stays unbiased whichever one sampled the direction.
fn bounce_physical(s: Surface, v: vec3f, ng: vec3f) -> Bounce {
    let n_dot_v = max(dot(s.n, v), 1e-4);
    let fv = s.f0 + (vec3f(s.f90) - s.f0) * pow5(1.0 - n_dot_v);
    let wc = s.coat * (0.04 + 0.96 * pow5(1.0 - n_dot_v));
    let ws = lum(fv) * (1.0 - wc);
    let wd = (lum(s.diffuse) + lum(s.sheen)) * (1.0 - lum(fv)) * (1.0 - wc);
    let total = max(wc + ws + wd, 1e-6);
    let pc = wc / total;
    let ps = max(ws / total, 0.02);
    let pd = max(1.0 - pc - ps, 0.0);
    let tbn = basis(s.n);
    let r0 = rand();
    let r1 = rand();
    let r2 = rand();
    var l: vec3f;
    if r0 < pc {
        l = reflect(-v, ggx_half(tbn, s.coat_a2, r1, r2));
    } else if r0 < pc + ps {
        l = reflect(-v, ggx_half(tbn, s.a2, r1, r2));
    } else {
        l = cosine_dir(tbn, r1, r2);
    }
    let n_dot_l = dot(s.n, l);
    if n_dot_l <= 0.0 || dot(ng, l) <= 0.0 { return Bounce(l, vec3f(0.0), false); }
    var pdf = ps * ggx_pdf(s.n, v, l, s.a2) + pd * n_dot_l / PI;
    if pc > 0.0 { pdf += pc * ggx_pdf(s.n, v, l, s.coat_a2); }
    if pdf <= 1e-8 { return Bounce(l, vec3f(0.0), false); }
    return Bounce(l, brdf_physical(s, v, l) * n_dot_l / pdf, true);
}

// Classic: Lambert with albedo `base`, plus a normalized Blinn-Phong lobe with albedo `spec`.
fn bounce_classic(s: Surface, v: vec3f, ng: vec3f) -> Bounce {
    let wd = lum(s.base);
    let ws = lum(s.spec);
    let ps = ws / max(wd + ws, 1e-6);
    let tbn = basis(s.n);
    let r1 = rand();
    let r2 = rand();
    var l: vec3f;
    var w: vec3f;
    if rand() < ps {
        // Half vectors from (N·H)^shininess, reflected: the lobe's energy is the specular colour.
        let cos_h = pow(r1, 1.0 / (s.shininess + 1.0));
        let sin_h = sqrt(max(1.0 - cos_h * cos_h, 0.0));
        l = reflect(-v, tbn * vec3f(sin_h * cos(2.0 * PI * r2), sin_h * sin(2.0 * PI * r2), cos_h));
        w = s.spec / ps;
    } else {
        l = cosine_dir(tbn, r1, r2);
        w = s.base / max(1.0 - ps, 1e-6);
    }
    if dot(s.n, l) <= 0.0 || dot(ng, l) <= 0.0 { return Bounce(l, vec3f(0.0), false); }
    return Bounce(l, w, true);
}

// --- the path ------------------------------------------------------------------------
@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) gid: vec3u) {
    let size = P.dims.xy;
    if any(gid.xy >= size) { return; }
    let pix = gid.y * size.x + gid.x;
    rng = pcg(pix ^ pcg(P.dims.z * 9781u + 1u + P.opts.w));
    // A jittered ray through the pixel (box filter: the accumulation anti-aliases).
    let uv = (vec2f(gid.xy) + vec2f(rand(), rand())) / vec2f(size);
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let near4 = P.inv_view_proj * vec4f(ndc, 0.0, 1.0);
    let far4 = P.inv_view_proj * vec4f(ndc, 1.0, 1.0);
    let near = near4.xyz / near4.w;
    let far = far4.xyz / far4.w;
    // Parallel rays start on the near plane; perspective ones at the eye.
    var o = select(P.eye.xyz, near, P.eye.w > 0.5);
    var d = normalize(far - near);

    var radiance = vec3f(0.0);
    var through = vec3f(1.0);
    // Guides for the denoiser: what the camera ray first meets.
    var g_albedo = vec3f(1.0);
    var g_normal = vec3f(0.0);
    var g_depth = 0.0;
    var first_t = -1.0;
    var fog = P.look.yz;
    var fog_color = P.fog_color.rgb;
    // Only mirrors (and transparent surfaces) so far: what is seen along the path is still the Background.
    var sees_background = true;
    for (var bounce = 0u; bounce < P.opts.x; bounce++) {
        let h = shoot(o, d, BIG, false);
        if h.tri == NONE {
            // The camera (through transparent surfaces and mirrors) sees the Background; a bounce that
            // escapes gathers the EnvironmentLight.
            if sees_background { radiance += through * background(d); } else { radiance += through * environment(d); }
            break;
        }
        let tr = tris[h.tri];
        let m = material_of(tr, d);
        let b = bary(vec2f(h.u, h.v));
        let p = o + d * h.t;
        var ng = normalize(cross(tr.v1.xyz - tr.v0.xyz, tr.v2.xyz - tr.v0.xyz));
        var n = normalize(tr.n0.xyz * b.x + tr.n1.xyz * b.y + tr.n2.xyz * b.z);
        if dot(n, n) < 0.5 || not_finite(n) { n = ng; }
        // Seen from behind: light the side the ray is on (as the rasterizer's two-sided lighting).
        if dot(ng, d) > 0.0 { ng = -ng; }
        if dot(n, ng) < 0.0 { n = -n; }
        let s = surface_at(tr, m, b, n, d);
        let v = -d;
        if bounce == 0u {
            first_t = h.t;
            let local = bitcast<u32>(mat_row(m, 7u).z);
            if local > 0u {
                fog = P.local_fogs[2u * local - 2u].xy;
                fog_color = P.local_fogs[2u * local - 1u].rgb;
            }
            g_normal = s.n;
            g_depth = h.t;
            if s.unlit { g_albedo = vec3f(1.0); }
            else if s.physical { g_albedo = s.diffuse + s.f0; }
            else { g_albedo = s.base + s.spec; }
            g_albedo = max(g_albedo, vec3f(0.02));
        }
        radiance += through * s.emissive;
        if s.unlit { break; }  // unlit surfaces show their colour and reflect nothing
        let lift = p + ng * 1e-4 * max(1.0, length(p));

        // A mirror (GeneratedCubeMapTexture): the scene along the reflected ray is what the cube would hold.
        if s.is_mirror {
            through *= s.mirror;
            o = lift;
            d = reflect(d, s.n);
            if dot(d, ng) <= 0.0 { break; }
            continue;
        }

        // Next-event estimation: the lights that can reach p (or a few, picked by power), with shadow rays.
        radiance += through * lights_at(s, p, lift, ng, v);
        if P.forward.w > 0.5 {
            let l = -P.forward.xyz;
            if dot(s.n, l) > 0.0 && dot(ng, l) > 0.0 && unoccluded(lift, l, BIG) {
                radiance += through * direct(s, v, l, vec3f(1.0));
            }
        }

        sees_background = false;
        var next: Bounce;
        if s.physical { next = bounce_physical(s, v, ng); } else { next = bounce_classic(s, v, ng); }
        if !next.ok { break; }
        through *= next.weight;
        // Russian roulette after the third bounce.
        if bounce >= 2u {
            let q = clamp(max(through.x, max(through.y, through.z)), 0.05, 1.0);
            if rand() > q { break; }
            through /= q;
        }
        o = lift;
        d = next.l;
    }
    // X3D Fog: what the camera ray first hits fades toward the fog colour with its distance (a blend of
    // display colours, as in the rasterizer).
    if fog.x > 0.0 && first_t > 0.0 {
        let range = fog.x;
        var f = clamp((range - first_t) / range, 0.0, 1.0);
        if fog.y > 0.5 { f = select(0.0, exp(-first_t / max(range - first_t, 1e-6)), first_t < range); }
        radiance = srgb_to_linear(mix(fog_color, linear_to_srgb(radiance), f));
    }
    if not_finite(radiance) || any(abs(radiance) > vec3f(1e6)) { radiance = vec3f(0.0); }

    // A new run (frame 0) overwrites the sums.
    let fresh = P.dims.z == 0u;
    var acc = select(accum[pix], vec4f(0.0), fresh);
    var g0 = select(guide[pix * 2u], vec4f(0.0), fresh);
    var g1 = select(guide[pix * 2u + 1u], vec4f(0.0), fresh);
    let l = lum(radiance);
    acc += vec4f(radiance, 1.0);
    g0 += vec4f(g_albedo, l * l);
    g1 += vec4f(g_normal, g_depth);
    accum[pix] = acc;
    guide[pix * 2u] = g0;
    guide[pix * 2u + 1u] = g1;
    textureStore(out_tex, vec2i(gid.xy), display(acc.rgb / acc.w, P.look.x, P.opts.y));
}

// NaN or ±Inf in any lane, read from the bits. WGSL does not promise IEEE comparisons (`x != x`
// may be folded to false by an optimizing compiler), so the bit pattern is the reliable test:
// an exponent of all ones.
fn not_finite(v: vec3f) -> bool {
    return any((bitcast<vec3u>(v) & vec3u(0x7fffffffu)) >= vec3u(0x7f800000u));
}
