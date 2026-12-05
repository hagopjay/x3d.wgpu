// gpre.wgsl: the per-splat preprocess of the 3DGS draw, once per splat per frame (not once per quad
// corner): view-frustum cull, projected 2D covariance (Kerbl et al. 2023, with the reference's 1.3x
// frustum clamp and 0.3 px² low-pass), the colour with SH degrees 1-3 for this eye, and the sort key.
// Writes `proj` (3 vec4 a splat) for gauss.wgsl and (key, index) pairs for the radix sort.
struct G {
    mv: mat4x4f,
    proj: mat4x4f,
    vp: vec4f,      // viewport width, height (px); focal x, y (px per unit at distance 1)
    flags: vec4f,   // x: 1 = output linear; y: SH degree (0-3); z: u32 words of SH a splat; w: splat count
    cam: vec4f,     // the eye in the cloud's model space
    range: vec4f,   // x: nearest depth, y: 65535 / depth range, z: 1 = 16-bit buckets + histogram, 0 = 32-bit keys
}
@group(0) @binding(0) var<uniform> g: G;
@group(0) @binding(1) var<storage, read> s: array<vec4f>;          // 4 a splat: xyz + opacity, quat, scale, rgb
@group(0) @binding(2) var<storage, read> sh: array<u32>;           // K x 3 SH coefficients as f16 pairs
@group(0) @binding(3) var<storage, read_write> proj: array<vec4f>; // 3 a splat, see below
@group(0) @binding(4) var<storage, read_write> keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> vals: array<u32>;
@group(0) @binding(6) var<storage, read_write> hist: array<atomic<u32>>; // 65,536 depth buckets (fast sort)
@group(0) @binding(7) var<uniform> du: array<vec4f, 16>; // a deform Script's numeric fields (deform.rs)

// DEFORM BEGIN: replaced by a deform Script's WGSL (`fn deform(p: vec3f, i: u32) -> vec4f`, deform.rs).
fn deform(p: vec3f, i: u32) -> vec4f { return vec4f(p, 1.0 + 0.0 * du[0].x); }
// DEFORM END

fn srgb_to_linear(c: vec3f) -> vec3f {
    return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

fn coef(base: u32, c: u32) -> vec3f {
    let f = 3u * c;
    let a = unpack2x16float(sh[base + f / 2u]);
    let b = unpack2x16float(sh[base + (f + 2u) / 2u]);
    return select(vec3f(a.y, b.x, b.y), vec3f(a.x, a.y, b.x), (f & 1u) == 0u);
}

// Real SH, the 3DGS convention (`computeColorFromSH`): degrees 1-3 above the base colour.
fn sh_color(i: u32, p: vec3f) -> vec3f {
    let deg = u32(g.flags.y);
    let base = i * u32(g.flags.z);
    let d = normalize(p - g.cam.xyz);
    let x = d.x; let y = d.y; let z = d.z;
    var r = -0.4886025 * y * coef(base, 0u) + 0.4886025 * z * coef(base, 1u) - 0.4886025 * x * coef(base, 2u);
    if deg >= 2u {
        let xx = x * x; let yy = y * y; let zz = z * z;
        r += 1.0925484 * x * y * coef(base, 3u) - 1.0925484 * y * z * coef(base, 4u)
           + 0.3153916 * (2.0 * zz - xx - yy) * coef(base, 5u) - 1.0925484 * x * z * coef(base, 6u)
           + 0.5462742 * (xx - yy) * coef(base, 7u);
        if deg >= 3u {
            r += -0.5900436 * y * (3.0 * xx - yy) * coef(base, 8u) + 2.8906114 * x * y * z * coef(base, 9u)
               - 0.4570458 * y * (4.0 * zz - xx - yy) * coef(base, 10u)
               + 0.3731763 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * coef(base, 11u)
               - 0.4570458 * x * (4.0 * zz - xx - yy) * coef(base, 12u)
               + 1.4453057 * z * (xx - yy) * coef(base, 13u) - 0.5900436 * x * (xx - 3.0 * yy) * coef(base, 14u);
        }
    }
    return r;
}

fn sortable(z: f32) -> u32 {
    let u = bitcast<u32>(z);
    return select(u | 0x80000000u, ~u, (u & 0x80000000u) != 0u);
}

// proj[3i]   = (ndc x, ndc y, ndc z, half width px)  -- w < 0: culled
// proj[3i+1] = (conic a, b, c, half height px)
// proj[3i+2] = colour rgb (output space), opacity
@compute @workgroup_size(256)
fn pre(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    let n = u32(g.flags.w);
    if i >= n { return; }
    vals[i] = i;
    keys[i] = 0xFFFFFFFFu;               // culled splats sort last
    proj[3u * i] = vec4f(0.0, 0.0, 0.0, -1.0);
    let p0 = s[4u * i];
    let dp = deform(p0.xyz, i);
    let p = vec4f(dp.xyz, p0.w * clamp(dp.w, 0.0, 1.0));
    let c = g.mv * vec4f(p.xyz, 1.0);
    let tz = -c.z;
    if tz < 0.02 { return; }
    let centre = g.proj * c;
    let ndc = centre.xyz / centre.w;
    // generous frustum cull: a splat's 3-sigma extent can reach in from outside
    if any(abs(ndc.xy) > vec2f(1.3)) || ndc.z < 0.0 || ndc.z > 1.0 { return; }
    let q = s[4u * i + 1u];
    let sc = s[4u * i + 2u].xyz;
    let x = q.x; let y = q.y; let z = q.z; let w = q.w;
    let R = mat3x3f(
        vec3f(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
        vec3f(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
        vec3f(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)));
    let M = R * mat3x3f(vec3f(sc.x, 0.0, 0.0), vec3f(0.0, sc.y, 0.0), vec3f(0.0, 0.0, sc.z));
    let sigma = M * transpose(M);
    let W = mat3x3f(g.mv[0].xyz, g.mv[1].xyz, g.mv[2].xyz);
    let fx = g.vp.z; let fy = g.vp.w;
    let lim = 1.3 * 0.5 * g.vp.xy / vec2f(fx, fy);
    let txy = clamp(c.xy / tz, -lim, lim) * tz;
    let J = mat3x3f(vec3f(fx / tz, 0.0, 0.0), vec3f(0.0, fy / tz, 0.0),
                    vec3f(fx * txy.x / (tz * tz), fy * txy.y / (tz * tz), 0.0));
    let T = J * W;
    let cov = T * sigma * transpose(T);
    let a = cov[0][0] + 0.3;
    let b = cov[0][1];
    let cc = cov[1][1] + 0.3;
    let det = a * cc - b * b;
    if det <= 0.0 { return; }
    // Opacity-aware extent: alpha = op exp(-r^2/2) falls below 1/255 at r = sqrt(2 ln(255 op)) sigma,
    // so a faint splat gets a smaller quad (at most the classic 3 sigma), and one that can never reach
    // 1/255 is culled. Same pixels as 3 sigma, less fill.
    let op = p.w;
    if op * 255.0 <= 1.0 { return; }
    let r = min(3.0, sqrt(2.0 * log(255.0 * op)));
    let half = r * sqrt(vec2f(a, cc));
    var rgb = s[4u * i + 3u].rgb;
    if g.flags.y > 0.5 { rgb = clamp(rgb + sh_color(i, p.xyz), vec3f(0.0), vec3f(1.0)); }
    rgb = select(rgb, srgb_to_linear(rgb), g.flags.x > 0.5);
    proj[3u * i] = vec4f(ndc, half.x);
    proj[3u * i + 1u] = vec4f(vec3f(cc, -b, a) / det, half.y);
    proj[3u * i + 2u] = vec4f(rgb, p.w);
    if g.range.z > 0.5 {
        let b = 65535u - u32(clamp((tz - g.range.x) * g.range.y, 0.0, 65535.0)); // 0 = farthest
        keys[i] = b;
        atomicAdd(&hist[b], 1u);
    } else {
        keys[i] = sortable(c.z);
    }
}
