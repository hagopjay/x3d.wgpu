// Spatial Glass on x3d.wgpu: the same shading as the WebGL2 page, in WGSL.
// Blur pyramid (dual Kawase), instanced rounded-box SDF panels sampling the
// blurred scene behind them, and atlas text.

struct U {
    vp: mat4x4<f32>,
    eye: vec4<f32>,
    res: vec4<f32>,   // width, height, time, 0
    rim: vec4<f32>,
    glow: vec4<f32>,
    f0: vec4<f32>,    // fingertips: xyz, strength
    f1: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var samp: sampler;

// ---- blur: one fullscreen triangle, source texture in group 1 ----
@group(1) @binding(0) var src: texture_2d<f32>;

struct Tri { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn tri(@builtin(vertex_index) i: u32) -> Tri {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: Tri; o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0); o.uv = vec2<f32>(p.x, 1.0 - p.y); return o;
}
@fragment fn down(in: Tri) -> @location(0) vec4<f32> {
    let h = 0.5 / vec2<f32>(textureDimensions(src)); let uv = in.uv;
    var s = textureSample(src, samp, uv) * 4.0;
    s += textureSample(src, samp, uv - h); s += textureSample(src, samp, uv + h);
    s += textureSample(src, samp, uv + vec2<f32>(h.x, -h.y)); s += textureSample(src, samp, uv - vec2<f32>(h.x, -h.y));
    return s / 8.0;
}
@fragment fn up(in: Tri) -> @location(0) vec4<f32> {
    let h = 0.5 / vec2<f32>(textureDimensions(src)); let uv = in.uv;
    var s = textureSample(src, samp, uv + vec2<f32>(-h.x * 2.0, 0.0));
    s += textureSample(src, samp, uv + vec2<f32>(-h.x, h.y)) * 2.0; s += textureSample(src, samp, uv + vec2<f32>(0.0, h.y * 2.0));
    s += textureSample(src, samp, uv + vec2<f32>(h.x, h.y)) * 2.0; s += textureSample(src, samp, uv + vec2<f32>(h.x * 2.0, 0.0));
    s += textureSample(src, samp, uv + vec2<f32>(h.x, -h.y)) * 2.0; s += textureSample(src, samp, uv + vec2<f32>(0.0, -h.y * 2.0));
    s += textureSample(src, samp, uv + vec2<f32>(-h.x, -h.y)) * 2.0;
    return s / 12.0;
}

// ---- panels ----
@group(1) @binding(0) var tS: texture_2d<f32>;
@group(1) @binding(1) var tB1: texture_2d<f32>;
@group(1) @binding(2) var tB2: texture_2d<f32>;
@group(1) @binding(3) var tB3: texture_2d<f32>;
@group(1) @binding(4) var tB4: texture_2d<f32>;

const E: f32 = 1.18;
// x3d.wgpu's HDR scene buffer holds display-encoded values (its composite decodes them): read through lin, write through enc.
fn lin(c: vec3<f32>) -> vec3<f32> { let x = max(c, vec3<f32>(0.0)); return select(pow((x + 0.055) / 1.055, vec3<f32>(2.4)), x / 12.92, x <= vec3<f32>(0.04045)); }
fn enc(c: vec3<f32>) -> vec3<f32> { let x = max(c, vec3<f32>(0.0)); return select(1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - 0.055, x * 12.92, x <= vec3<f32>(0.0031308)); }
struct PV {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) w: vec3<f32>,
    @location(2) n: vec3<f32>,
    @location(3) @interpolate(flat) p1: vec4<f32>,
    @location(4) @interpolate(flat) tint: vec4<f32>,
    @location(5) @interpolate(flat) p2: vec4<f32>,
    @location(6) @interpolate(flat) p3: vec4<f32>,
}
@vertex fn panel_vs(@location(0) q: vec2<f32>, @location(1) c: vec4<f32>, @location(2) x: vec4<f32>, @location(3) y: vec4<f32>,
    @location(4) p1: vec4<f32>, @location(5) t: vec4<f32>, @location(6) p2: vec4<f32>, @location(7) p3: vec4<f32>) -> PV {
    let s = (q - 0.5) * E; let w = c.xyz + x.xyz * s.x + y.xyz * s.y;
    var o: PV; o.pos = u.vp * vec4<f32>(w, 1.0); o.uv = q; o.w = w; o.n = normalize(cross(x.xyz, y.xyz));
    o.p1 = p1; o.tint = t; o.p2 = p2; o.p3 = p3; return o;
}
fn sd_rb(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 { let q = abs(p) - b + r; return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r; }
fn frosted(uv: vec2<f32>, f0: f32) -> vec3<f32> {
    let f = clamp(f0, 0.0, 1.0) * 4.0;
    let a = lin(textureSampleLevel(tS, samp, uv, 0.0).rgb); let b = lin(textureSampleLevel(tB1, samp, uv, 0.0).rgb); let c = lin(textureSampleLevel(tB2, samp, uv, 0.0).rgb);
    let d = lin(textureSampleLevel(tB3, samp, uv, 0.0).rgb); let e = lin(textureSampleLevel(tB4, samp, uv, 0.0).rgb);
    if f < 1.0 { return mix(a, b, f); } if f < 2.0 { return mix(b, c, f - 1.0); } if f < 3.0 { return mix(c, d, f - 2.0); } return mix(d, e, f - 3.0);
}
@fragment fn panel_fs(in: PV) -> @location(0) vec4<f32> {
    let size = in.p1.xy; let r = min(in.p1.z, min(size.x, size.y) * 0.5); let kind = i32(in.p2.x + 0.5);
    let p = (in.uv - 0.5) * size * E; let d = sd_rb(p, size * 0.5, r); let aa = max(fwidth(d), 1e-3);
    // the derivatives are taken before any branch, as WGSL's uniformity rules ask
    var g = vec2<f32>(dpdx(d), dpdy(d)); g = g / max(length(g), 1e-6);
    if kind == 4 {
        let bl = in.p3.y; let a = (1.0 - smoothstep(-bl, bl * 1.6, d)) * in.p3.z;
        if a < 0.003 { discard; } return vec4<f32>(0.0, 0.0, 0.0, a);
    }
    let inside = 1.0 - smoothstep(-aa, aa, d); if inside <= 0.002 { discard; }
    var suv = in.pos.xy / u.res.xy;
    let edge = smoothstep(-7.0, 0.0, d);
    suv -= g * edge * edge * 0.010 * in.p1.w;
    let bg = frosted(clamp(suv, vec2<f32>(0.001), vec2<f32>(0.999)), in.p1.w);
    let tint = in.tint; var c = mix(bg, tint.rgb, tint.a);
    if kind == 1 { c = tint.rgb * (1.02 - 0.10 * in.uv.y) + bg * 0.04; }
    if kind == 2 { let fill = step(in.uv.x, in.p2.w); c = mix(mix(bg, tint.rgb, 0.18), tint.rgb, fill); }
    if kind == 3 { c = mix(bg, tint.rgb, tint.a * 0.35); }
    c += vec3<f32>(0.05) * in.uv.y * f32(kind == 0);
    let rim = (1.0 - smoothstep(0.0, aa, d)) * smoothstep(-2.2 - aa * 1.5, -0.2, d);
    let side = clamp(dot(normalize(p + 1e-4), normalize(vec2<f32>(-0.55, 0.85))) * 0.5 + 0.5, 0.0, 1.0);
    c += u.rim.rgb * rim * (0.22 + 0.78 * side) * in.p2.z;
    if kind == 3 { c += tint.rgb * rim * 1.6; }
    let vdir = normalize(u.eye.xyz - in.w); let fr = pow(1.0 - abs(dot(vdir, in.n)), 3.0);
    c += fr * 0.10 * f32(kind == 0);
    c += tint.rgb * in.p2.y * smoothstep(-9.0, 0.0, d) * 0.9;
    c *= 1.0 + in.p3.x * 0.22;
    c *= 1.0 - clamp(in.p3.w, 0.0, 1.0) * 0.18;
    for (var i = 0; i < 2; i++) {
        let f = select(u.f1, u.f0, i == 0); let fd = distance(in.w, f.xyz);
        c += u.glow.rgb * f.w * exp(-fd * fd / (0.035 * 0.035)) * 0.55;
        c += u.glow.rgb * f.w * rim * exp(-fd * fd / (0.09 * 0.09)) * 1.4;
    }
    return vec4<f32>(enc(c) * inside, inside);
}

// ---- text ----
@group(1) @binding(0) var atlas: texture_2d<f32>;
struct TV { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) @interpolate(flat) k: vec4<f32> }
@vertex fn text_vs(@location(0) q: vec2<f32>, @location(1) c: vec4<f32>, @location(2) x: vec4<f32>, @location(3) y: vec4<f32>, @location(4) r: vec4<f32>, @location(5) k: vec4<f32>) -> TV {
    let w = c.xyz + x.xyz * (q.x - 0.5) + y.xyz * (q.y - 0.5);
    var o: TV; o.pos = u.vp * vec4<f32>(w, 1.0); o.uv = mix(r.xy, r.zw, vec2<f32>(q.x, 1.0 - q.y)); o.k = k; return o;
}
@fragment fn text_fs(in: TV) -> @location(0) vec4<f32> {
    let t = textureSample(atlas, samp, in.uv);        // straight alpha, sRGB, from the page's canvas: already display values
    return vec4<f32>(t.rgb * t.a, t.a) * in.k.w;
}
