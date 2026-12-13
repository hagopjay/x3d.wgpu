// GPU point clouds: a compute pass keeps the points inside the view (and, far away, a stable random
// share of them), appending their indices for one indirect draw; the vertex stage grows each kept
// point by what it stands in for, so the cloud keeps its look with fewer points.

struct Cloud {
    view_proj: mat4x4f,
    model: mat4x4f,
    // The eye in world space; w: the cloud's point spacing in world units.
    eye: vec4f,
    // x: focal length in pixels, y: the smallest share kept, z: point count, w: LOD on (1) or off (0).
    lod: vec4f,
    // PointProperties: scale, min, max; w: pixel scale (line_scale setting).
    style: vec4f,
    // attenuation a0 a1 a2; w: unused.
    att: vec4f,
    // Viewport width, height, 1/width, 1/height.
    viewport: vec4f,
    // The material's colour; w: 1 when the points carry their own colours.
    color: vec4f,
};

struct Args {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};


fn hash(x: u32) -> f32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return f32(h) / 4294967295.0;
}

fn base_size(u: Cloud, d: f32) -> f32 {
    let k = max(u.att.x + u.att.y * d + u.att.z * d * d, 1e-6);
    return clamp(u.style.x / k, min(u.style.y, u.style.z), max(u.style.y, u.style.z)) * u.style.w;
}

// The share of points kept at distance `d`: enough that kept points sit about one point-size apart.
fn keep(u: Cloud, d: f32) -> f32 {
    if u.lod.w == 0.0 {
        return 1.0;
    }
    let spacing_px = u.eye.w * u.lod.x / max(d, 1e-6);
    let s = spacing_px / max(base_size(u, d), 1.0);
    return clamp(s * s, u.lod.y, 1.0);
}
