// gauss.wgsl: X3D GaussianSplats as 3D Gaussian splats (Kerbl et al. 2023), the way 3DGS renderers draw them.
// gpre.wgsl has already projected each splat once (2D conic, extent, colour with SH, culled or not) and the
// radix sort (gradix.wgsl) has put `order` back to front. Here each splat is a 3-sigma quad;
// alpha = min(0.99, opacity exp(-d^T Sigma'^-1 d / 2)), discarded below 1/255, blended premultiplied "over".
struct G {
    mv: mat4x4f,
    proj: mat4x4f,
    vp: vec4f,      // viewport width, height (px); focal x, y
    flags: vec4f,
    cam: vec4f,
    range: vec4f,
}
@group(0) @binding(0) var<uniform> g: G;
@group(0) @binding(1) var<storage, read> proj: array<vec4f>; // 3 a splat (gpre.wgsl)
@group(0) @binding(2) var<storage, read> order: array<u32>;  // back to front
// g.range.w > 0: the ObjectId view (S7 perception): write label g.range.w where the splat is at least half
// opaque, so the front-most such splat owns the pixel (they are drawn back to front).

struct V {
    @builtin(position) clip: vec4f,
    @location(0) d: vec2f,       // offset from the centre in pixels, y up
    @location(1) conic: vec3f,   // inverse 2D covariance (a, b, c)
    @location(2) color: vec4f,
}

@vertex
fn vs(@builtin(vertex_index) k: u32, @builtin(instance_index) n: u32) -> V {
    var out: V;
    out.clip = vec4f(2.0, 2.0, 2.0, 1.0); // culled unless set below
    let i = order[n];
    let a = proj[3u * i];
    if a.w < 0.0 { return out; }
    let b = proj[3u * i + 1u];
    out.conic = b.xyz;
    let corner = vec2f(f32((k == 1u) || (k == 2u) || (k == 4u)), f32((k == 2u) || (k == 4u) || (k == 5u))) * 2.0 - 1.0;
    out.d = corner * vec2f(a.w, b.w);
    out.clip = vec4f(a.xy + out.d / (0.5 * g.vp.xy), a.z, 1.0);
    out.color = proj[3u * i + 2u];
    return out;
}

@fragment
fn fs(v: V) -> @location(0) vec4f {
    let e = -0.5 * (v.conic.x * v.d.x * v.d.x + v.conic.z * v.d.y * v.d.y) - v.conic.y * v.d.x * v.d.y;
    if e > 0.0 { discard; }
    let alpha = min(0.99, exp(e) * v.color.a);
    if g.range.w > 0.5 {
        if alpha < 0.5 { discard; }
        let id = u32(g.range.w);
        return vec4f(f32(id & 255u), f32((id >> 8u) & 255u), f32((id >> 16u) & 255u), 255.0) / 255.0;
    }
    if alpha < 1.0 / 255.0 { discard; }
    return vec4f(v.color.rgb * alpha, alpha);
}
