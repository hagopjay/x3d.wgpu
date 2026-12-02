// gauss.wgsl: X3D GaussianSplats as 3D Gaussian splats (Kerbl et al. 2023), the way 3DGS renderers draw them:
// each Gaussian's 3D covariance R S S^T R^T is projected to the screen (J W Sigma W^T J^T, plus 0.3 px² of
// low-pass), drawn as a 3-sigma quad, alpha = min(0.99, opacity exp(-d^T Sigma'^-1 d / 2)), discarded below
// 1/255, and blended premultiplied "over" back to front (the CPU sorts `order` by view depth each frame).
struct G {
    mv: mat4x4f,    // model-view
    proj: mat4x4f,
    vp: vec4f,      // viewport width, height (px); focal x, y (px per unit at distance 1)
    flags: vec4f,   // x: 1 = output linear (HDR or sRGB target), 0 = blend display values as they are
}
@group(0) @binding(0) var<uniform> g: G;
@group(0) @binding(1) var<storage, read> s: array<vec4f>;   // 4 per splat: xyz + opacity, quat xyzw, scale xyz, rgb display
@group(0) @binding(2) var<storage, read> order: array<u32>; // back to front

struct V {
    @builtin(position) clip: vec4f,
    @location(0) d: vec2f,       // offset from the centre in pixels, y up
    @location(1) conic: vec3f,   // inverse 2D covariance (a, b, c)
    @location(2) color: vec4f,
}

fn srgb_to_linear(c: vec3f) -> vec3f {
    return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

@vertex
fn vs(@builtin(vertex_index) k: u32, @builtin(instance_index) n: u32) -> V {
    var out: V;
    out.clip = vec4f(2.0, 2.0, 2.0, 1.0); // culled unless set below
    let i = order[n];
    let p = s[4u * i];
    let q = s[4u * i + 1u];
    let sc = s[4u * i + 2u].xyz;
    let col = s[4u * i + 3u];
    let c = g.mv * vec4f(p.xyz, 1.0);
    let tz = -c.z;
    if tz < 1e-4 { return out; }
    // R from the unit quaternion (x y z w), columns
    let x = q.x; let y = q.y; let z = q.z; let w = q.w;
    let R = mat3x3f(
        vec3f(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
        vec3f(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
        vec3f(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)));
    let M = R * mat3x3f(vec3f(sc.x, 0.0, 0.0), vec3f(0.0, sc.y, 0.0), vec3f(0.0, 0.0, sc.z));
    let sigma = M * transpose(M);
    let W = mat3x3f(g.mv[0].xyz, g.mv[1].xyz, g.mv[2].xyz);
    let fx = g.vp.z; let fy = g.vp.w;
    // pixel u = fx x / -z, v = fy y / -z (v up); J = d(u, v) / d(x, y, z), as columns, third row zero
    let J = mat3x3f(vec3f(fx / tz, 0.0, 0.0), vec3f(0.0, fy / tz, 0.0),
                    vec3f(fx * c.x / (tz * tz), fy * c.y / (tz * tz), 0.0));
    let T = J * W;
    let cov = T * sigma * transpose(T);
    let a = cov[0][0] + 0.3;
    let b = cov[0][1];
    let cc = cov[1][1] + 0.3;
    let det = a * cc - b * b;
    if det <= 0.0 { return out; }
    out.conic = vec3f(cc, -b, a) / det;
    let half = 3.0 * sqrt(vec2f(a, cc));
    let corner = vec2f(f32((k == 1u) || (k == 2u) || (k == 4u)), f32((k == 2u) || (k == 4u) || (k == 5u))) * 2.0 - 1.0;
    out.d = corner * half;
    let centre = g.proj * c;
    out.clip = centre + vec4f(out.d / (0.5 * g.vp.xy) * centre.w, 0.0, 0.0);
    let rgb = select(col.rgb, srgb_to_linear(col.rgb), g.flags.x > 0.5);
    out.color = vec4f(rgb, p.w);
    return out;
}

@fragment
fn fs(v: V) -> @location(0) vec4f {
    let e = -0.5 * (v.conic.x * v.d.x * v.d.x + v.conic.z * v.d.y * v.d.y) - v.conic.y * v.d.x * v.d.y;
    if e > 0.0 { discard; }
    let alpha = min(0.99, exp(e) * v.color.a);
    if alpha < 1.0 / 255.0 { discard; }
    return vec4f(v.color.rgb * alpha, alpha);
}
