// cluster.wgsl: assign the extra point and spot lights (past the 16 in the frame uniform) to the
// froxels of a 16 × 9 × 24 grid: screen tiles × depth slices spaced evenly in log depth.
// One invocation per cluster tests every extra light's sphere against the cluster's view-space box.
// Layout must match cluster.rs and the #cluster block of scene.wgsl.

struct Light {
    color_intensity: vec4f,
    position_kind: vec4f,
    direction_ambient: vec4f,
    attenuation_radius: vec4f,
    spot: vec4f,
}

struct Params {
    view: mat4x4f,
    inv_proj: mat4x4f,
    dims: vec4u,   // x, y, z cluster counts, w = extra light count
    z: vec4f,      // near, far, ln(far / near), -
}

const CLUSTER_MAX: u32 = 96u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> lights: array<Light>;
// Per cluster: a count, then up to CLUSTER_MAX light indices.
@group(0) @binding(2) var<storage, read_write> clusters: array<u32>;

fn corner(ndc: vec2f, depth: f32) -> vec3f {
    let r = params.inv_proj * vec4f(ndc, 1.0, 1.0);
    let p = r.xyz / r.w;
    return p * (depth / max(abs(p.z), 1e-6));
}

@compute @workgroup_size(64)
fn build(@builtin(global_invocation_id) id: vec3u) {
    let d = params.dims;
    let total = d.x * d.y * d.z;
    let c = id.x;
    if c >= total { return; }
    let cx = c % d.x;
    let cy = (c / d.x) % d.y;
    let cz = c / (d.x * d.y);
    let x0 = f32(cx) / f32(d.x) * 2.0 - 1.0;
    let x1 = f32(cx + 1u) / f32(d.x) * 2.0 - 1.0;
    let y0 = 1.0 - f32(cy + 1u) / f32(d.y) * 2.0;
    let y1 = 1.0 - f32(cy) / f32(d.y) * 2.0;
    let near = params.z.x * exp(params.z.z * f32(cz) / f32(d.z));
    let far = params.z.x * exp(params.z.z * f32(cz + 1u) / f32(d.z));
    var lo = vec3f(1e30);
    var hi = vec3f(-1e30);
    for (var k = 0u; k < 8u; k++) {
        let ndc = vec2f(select(x0, x1, (k & 1u) == 1u), select(y0, y1, (k & 2u) == 2u));
        let p = corner(ndc, select(near, far, (k & 4u) == 4u));
        lo = min(lo, p);
        hi = max(hi, p);
    }
    let base = c * (CLUSTER_MAX + 1u);
    var n = 0u;
    for (var i = 0u; i < d.w; i++) {
        let l = lights[i];
        let v = (params.view * vec4f(l.position_kind.xyz, 1.0)).xyz;
        let r = l.attenuation_radius.w * 1.01;
        let q = clamp(v, lo, hi);
        if dot(q - v, q - v) <= r * r {
            if n < CLUSTER_MAX {
                clusters[base + 1u + n] = i;
                n++;
            }
        }
    }
    clusters[base] = n;
}
