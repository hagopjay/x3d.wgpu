// (points_common.wgsl comes first.)
@group(0) @binding(0) var<uniform> dc: Cloud;
@group(0) @binding(1) var<storage, read> dpoints: array<vec4f>;
@group(0) @binding(2) var<storage, read> dvisible: array<u32>;

struct VOut {
    @builtin(position) clip: vec4f,
    @location(0) color: vec4f,
    @location(1) uv: vec2f,
};

const CORNERS = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));

@vertex
fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) n: u32) -> VOut {
    let p = dpoints[dvisible[n]];
    let world = dc.model * vec4f(p.xyz, 1.0);
    var clip = dc.view_proj * world;
    let d = distance(world.xyz, dc.eye.xyz);
    // Kept points sit 1 / √keep times further apart than all points did: grow each to that spacing.
    let spacing_px = dc.eye.w * dc.lod.x / max(d, 1e-6) * dc.style.w;
    let size = max(base_size(dc, d), spacing_px * inverseSqrt(keep(dc, d)));
    let corner = CORNERS[v];
    clip = vec4f(clip.xy + corner * size * dc.viewport.zw * clip.w, clip.zw);
    var out: VOut;
    out.clip = clip;
    out.uv = corner;
    if dc.color.w > 0.5 {
        out.color = unpack4x8unorm(bitcast<u32>(p.w));
    } else {
        out.color = vec4f(dc.color.rgb, 1.0);
    }
    return out;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4f {
    // Round points.
    if dot(in.uv, in.uv) > 1.0 {
        discard;
    }
    return vec4f(in.color.rgb, 1.0);
}
