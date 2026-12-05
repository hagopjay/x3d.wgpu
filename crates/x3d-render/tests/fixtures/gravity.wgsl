// A compute ROUTE kernel (ABI v0, see src/compute.rs): leapfrog gravity, G = 1,
// all pairs from storage. Entries per trigger: kick, drift, kick.
//   u[0].x = bodies, u[1].x = dt, u[2].x = softening
@group(0) @binding(0) var<uniform> u: array<vec4f, 16>;
@group(0) @binding(1) var<storage, read_write> x: array<f32>; // positions, xyz per body
@group(0) @binding(2) var<storage, read_write> v: array<f32>; // velocities
@group(0) @binding(3) var<storage, read> m: array<f32>;       // masses

fn pos(i: u32) -> vec3f { return vec3f(x[3u * i], x[3u * i + 1u], x[3u * i + 2u]); }

fn accel(i: u32, n: u32) -> vec3f {
    let p = pos(i);
    let e2 = u[2].x * u[2].x;
    var s = vec3f(0.0);
    for (var j = 0u; j < n; j++) {
        let d = pos(j) - p;
        let k = inverseSqrt(dot(d, d) + e2);
        s += d * (m[j] * k * k * k);
    }
    return s;
}

@compute @workgroup_size(64)
fn kick(@builtin(global_invocation_id) g: vec3u) {
    let n = u32(u[0].x);
    let i = g.x;
    if i >= n { return; }
    let dv = 0.5 * u[1].x * accel(i, n);
    v[3u * i] += dv.x;
    v[3u * i + 1u] += dv.y;
    v[3u * i + 2u] += dv.z;
}

@compute @workgroup_size(64)
fn drift(@builtin(global_invocation_id) g: vec3u) {
    let n = u32(u[0].x);
    let i = g.x;
    if i >= n { return; }
    let dt = u[1].x;
    x[3u * i] += dt * v[3u * i];
    x[3u * i + 1u] += dt * v[3u * i + 1u];
    x[3u * i + 2u] += dt * v[3u * i + 2u];
}
