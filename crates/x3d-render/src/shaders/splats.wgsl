// splats.wgsl: X3D GaussianSplats as additive Gaussians, and an all-pairs gravity kernel over the same buffers, so
// bodies that move on the GPU are drawn from where they moved. Nothing comes back to the CPU unless it is asked for.
struct U {
    view: mat4x4f,
    proj: mat4x4f,
    sim: vec4f,   // dt, softening squared, G, min size in pixels
    look: vec4f,  // brightness, stretch a, stretch b, stretch max (a = 0: use the file's own axes)
    px: vec4f,    // pixels per unit at distance 1, world scale, 0, 0
    n: vec4u,     // count
}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> x: array<vec4f>; // xyz, mass
@group(0) @binding(2) var<storage, read_write> v: array<vec4f>; // xyz, spare
@group(0) @binding(3) var<storage, read_write> a: array<vec4f>;
@group(0) @binding(4) var<storage, read> rx: array<vec4f>; // the same positions, read only

// Gravity from one tile of bodies, added to what the earlier tiles gave. A uniform array of fixed size needs no bounds
// check per body, and a tile per dispatch keeps each dispatch short. Padding bodies have no mass.
const TILE = 4096u;
@group(1) @binding(0) var<uniform> tile: array<vec4f, 4096>;
struct First { base: u32, p0: u32, p1: u32, p2: u32 }
@group(1) @binding(1) var<uniform> first: First;
@compute @workgroup_size(64)
fn force(@builtin(global_invocation_id) g: vec3u) {
    let i = g.x;
    if i >= u.n.x { return; }
    let p = rx[i].xyz;
    let e = u.sim.y;
    var s = vec3f(0.0);
    for (var j = 0u; j < TILE; j += 4u) {
        s += pull(p, tile[j], e) + pull(p, tile[j + 1u], e) + pull(p, tile[j + 2u], e) + pull(p, tile[j + 3u], e);
    }
    s *= u.sim.z;
    if first.base > 0u { s += a[i].xyz; }
    a[i] = vec4f(s, 0.0);
}
fn pull(p: vec3f, q: vec4f, e: f32) -> vec3f {
    let d = q.xyz - p;
    let k = inverseSqrt(dot(d, d) + e);
    return d * (q.w * k * k * k);
}
@compute @workgroup_size(64)
fn kick_drift(@builtin(global_invocation_id) g: vec3u) {
    let i = g.x;
    if i >= u.n.x { return; }
    let w = v[i].xyz + 0.5 * u.sim.x * a[i].xyz;
    v[i] = vec4f(w, 0.0);
    x[i] = vec4f(x[i].xyz + u.sim.x * w, x[i].w);
}
@compute @workgroup_size(64)
fn kick(@builtin(global_invocation_id) g: vec3u) {
    let i = g.x;
    if i >= u.n.x { return; }
    v[i] = vec4f(v[i].xyz + 0.5 * u.sim.x * a[i].xyz, 0.0);
}

@group(0) @binding(5) var<storage, read> rv: array<vec4f>;
@group(0) @binding(6) var<storage, read> l: array<vec4f>; // 2 per splat: rgb + opacity, long axis (in widths) + width

struct V { @builtin(position) clip: vec4f, @location(0) q: vec2f, @location(1) color: vec4f }

@vertex
fn vs(@builtin(vertex_index) k: u32, @builtin(instance_index) i: u32) -> V {
    let q = vec2f(f32((k == 1u) || (k == 2u) || (k == 4u)), f32((k == 2u) || (k == 4u) || (k == 5u))) * 2.0 - 1.0;
    let c = l[2u * i];
    let e = l[2u * i + 1u];
    let o = (u.view * vec4f(rx[i].xyz, 1.0)).xyz;
    var axis = e.xyz;
    if u.look.y > 0.0 {
        let s = length(rv[i].xyz);
        axis = rv[i].xyz / max(s, 1e-9) * min(u.look.w, u.look.y + u.look.z * s);
    }
    let d = (u.view * vec4f(axis, 0.0)).xyz;
    let w = e.w * u.px.y;
    let z = max(-o.z, 1e-6);
    let px = w * u.px.x / z;
    let grow = max(px, u.sim.w) / max(px, 1e-9);
    let len = length(d.xy);
    var t = vec2f(1.0, 0.0);
    if len > 1e-5 { t = d.xy / len; }
    let sx = max(len, 1.0);
    let p = (t * (q.x * sx) + vec2f(-t.y, t.x) * q.y) * (w * grow * 3.0);
    var r: V;
    r.clip = u.proj * vec4f(o.xy + p, o.z, 1.0);
    if o.z > -1e-4 { r.clip = vec4f(2.0, 2.0, 2.0, 1.0); }
    r.q = q * 3.0;
    r.color = vec4f(c.rgb, c.a / (grow * grow));
    return r;
}

@fragment
fn fs(v: V) -> @location(0) vec4f {
    let g = exp(-0.5 * dot(v.q, v.q));
    if g < 0.012 { discard; }
    return vec4f(v.color.rgb * (v.color.a * g * u.look.x), 0.0);
}
