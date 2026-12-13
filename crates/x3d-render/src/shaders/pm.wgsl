// Particle-mesh gravity on a periodic n^3 grid: cloud-in-cell deposit, a 3-D FFT,
// the Poisson kernel in Fourier space, a centred-difference force, and a
// kick-drift-kick step. The same arithmetic as the JavaScript reference in
// scivis/src/cosmos-core.js (Universe.step), in f32.

struct P {
    n: u32,        // cells per side, a power of two, at most 256
    np: u32,       // particles
    box_len: f32,  // box side
    drift: f32,    // dx = p * drift
    coef0: f32,    // first kick:  -1.5 Om / a0 * w0
    coef1: f32,    // second kick: -1.5 Om / a1 * w1
    _a: f32,
    _b: f32,
}

@group(0) @binding(0) var<uniform> u: P;
@group(0) @binding(1) var<storage, read_write> xs: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ps: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> rho: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> grid: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> force: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> tw: array<vec2<f32>>; // exp(-2 pi i k / n), k < n/2, made in f64

// Mass in fixed point: integer atomics add in any order to the same sum, so the deposit is exact and repeatable.
const FIX: f32 = 65536.0;

fn cell(i: i32, j: i32, k: i32) -> u32 {
    let n = i32(u.n);
    return u32(((k % n) * n + (j % n)) * n + (i % n));
}

// Lower corner and fractions of the 8 cells around a particle; the + n keeps the indices positive.
struct Cic { c: vec3<i32>, f: vec3<f32> }
fn cic(x: vec3<f32>) -> Cic {
    let a = x * (f32(u.n) / u.box_len) - 0.5 + f32(u.n);
    let c = floor(a);
    return Cic(vec3<i32>(c), a - c);
}

fn weight(f: vec3<f32>, o: vec3<u32>) -> f32 {
    let w = select(1.0 - f, f, vec3<bool>(o == vec3<u32>(1u)));
    return w.x * w.y * w.z;
}

@compute @workgroup_size(64)
fn deposit(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= u.np { return; }
    let q = cic(xs[g.x].xyz);
    for (var o = 0u; o < 8u; o++) {
        let d = vec3<u32>(o & 1u, (o >> 1u) & 1u, o >> 2u);
        let w = weight(q.f, d);
        atomicAdd(&rho[cell(q.c.x + i32(d.x), q.c.y + i32(d.y), q.c.z + i32(d.z))], i32(round(w * FIX)));
    }
}

// Density contrast, mean one particle per cell (np = n^3).
@compute @workgroup_size(64)
fn contrast(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x + g.y * 65535u * 64u;
    if c >= u.n * u.n * u.n { return; }
    grid[c] = vec2<f32>(f32(atomicLoad(&rho[c])) / FIX - 1.0, 0.0);
}

// One line of the grid per workgroup, transformed in workgroup memory.
var<workgroup> sh: array<vec2<f32>, 256>;

fn fft_line(line: u32, t: u32, axis: u32, inv: bool) {
    let n = u.n;
    let a = line % n;
    let b = line / n;
    var base: u32;
    var st: u32;
    if axis == 0u { st = 1u; base = line * n; }
    else if axis == 1u { st = n; base = b * n * n + a; }
    else { st = n * n; base = line; }
    let bits = countTrailingZeros(n);
    for (var i = t; i < n; i += 64u) {
        sh[reverseBits(i) >> (32u - bits)] = grid[base + i * st];
    }
    workgroupBarrier();
    for (var len = 2u; len <= n; len <<= 1u) {
        let h = len >> 1u;
        for (var q = t; q < n / 2u; q += 64u) {
            let j = q % h;
            let i0 = (q / h) * len + j;
            let i1 = i0 + h;
            var w = tw[j * (n / len)];
            if inv { w.y = -w.y; }
            let x = sh[i1];
            let r = vec2<f32>(x.x * w.x - x.y * w.y, x.x * w.y + x.y * w.x);
            let y = sh[i0];
            sh[i0] = y + r;
            sh[i1] = y - r;
        }
        workgroupBarrier();
    }
    let f = select(1.0, 1.0 / f32(n), inv);
    for (var i = t; i < n; i += 64u) {
        grid[base + i * st] = sh[i] * f;
    }
}

fn line_of(w: vec3<u32>) -> u32 { return w.x + w.y * 65535u; }

@compute @workgroup_size(64) fn fft_x(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) { fft_line(line_of(w), t, 0u, false); }
@compute @workgroup_size(64) fn fft_y(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) { fft_line(line_of(w), t, 1u, false); }
@compute @workgroup_size(64) fn fft_z(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) { fft_line(line_of(w), t, 2u, false); }
@compute @workgroup_size(64) fn ifft_x(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) { fft_line(line_of(w), t, 0u, true); }
@compute @workgroup_size(64) fn ifft_y(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) { fft_line(line_of(w), t, 1u, true); }
@compute @workgroup_size(64) fn ifft_z(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) { fft_line(line_of(w), t, 2u, true); }

// Poisson in Fourier space with the finite-difference Laplacian: phi_k = coef / k^2 * delta_k.
fn green(c: u32, coef: f32) {
    let n = u.n;
    if c >= n * n * n { return; }
    let v = vec3<f32>(f32(c % n), f32((c / n) % n), f32(c / (n * n)));
    let s = sin(3.14159265358979 * v / f32(n));
    let k2 = 4.0 * (f32(n) / u.box_len) * (f32(n) / u.box_len) * dot(s, s);
    grid[c] = select(grid[c] * (coef / k2), vec2<f32>(0.0), k2 == 0.0);
}
@compute @workgroup_size(64) fn green0(@builtin(global_invocation_id) g: vec3<u32>) { green(g.x + g.y * 65535u * 64u, u.coef0); }
@compute @workgroup_size(64) fn green1(@builtin(global_invocation_id) g: vec3<u32>) { green(g.x + g.y * 65535u * 64u, u.coef1); }

// Force on the grid: minus the centred difference of phi.
@compute @workgroup_size(64)
fn gradient(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = u.n;
    let c = g.x + g.y * 65535u * 64u;
    if c >= n * n * n { return; }
    let i = i32(c % n) + i32(n);
    let j = i32((c / n) % n) + i32(n);
    let k = i32(c / (n * n)) + i32(n);
    let f = f32(n) / u.box_len * 0.5;
    force[c] = vec4<f32>(
        -(grid[cell(i + 1, j, k)].x - grid[cell(i - 1, j, k)].x) * f,
        -(grid[cell(i, j + 1, k)].x - grid[cell(i, j - 1, k)].x) * f,
        -(grid[cell(i, j, k + 1)].x - grid[cell(i, j, k - 1)].x) * f,
        0.0,
    );
}

// Kick: the force read back to each particle with the same cloud-in-cell weights.
@compute @workgroup_size(64)
fn kick(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= u.np { return; }
    let q = cic(xs[g.x].xyz);
    var acc = vec3<f32>(0.0);
    for (var o = 0u; o < 8u; o++) {
        let d = vec3<u32>(o & 1u, (o >> 1u) & 1u, o >> 2u);
        acc += force[cell(q.c.x + i32(d.x), q.c.y + i32(d.y), q.c.z + i32(d.z))].xyz * weight(q.f, d);
    }
    ps[g.x] = vec4<f32>(ps[g.x].xyz + acc, 0.0);
}

@compute @workgroup_size(64)
fn drift(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= u.np { return; }
    let l = u.box_len;
    xs[g.x] = vec4<f32>(((xs[g.x].xyz + ps[g.x].xyz * u.drift) % l + l) % l, 0.0);
}
