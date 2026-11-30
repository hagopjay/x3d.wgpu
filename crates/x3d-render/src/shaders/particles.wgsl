// particles.wgsl: X3D ParticleSystem (ISO/IEC 19775-1 clause 40). The integrator is x3d.compute's particles.wgsl, plus
// emitter mass (folded into `acc`), lifetimeVariation and any emitter direction. One thread = one particle; the same
// storage buffer is then read by the vertex shader as camera-facing quads, so nothing comes back to the CPU.
struct U {
    view_proj: mat4x4f,
    model: mat4x4f,
    right: vec4f,     // world xyz, w = particleSize.x
    up: vec4f,        // world xyz, w = particleSize.y
    emit: vec4f,      // local position, w = speed
    dir: vec4f,       // local axis, w = cos(cone angle)
    acc: vec4f,       // force / mass, w = particleLifetime
    wind: vec4f,      // direction * speed, w = drag (1/s)
    sim: vec4f,       // dt, floor y (-1e30 = none), speed variation, lifetimeVariation
    ids: vec4u,       // count, frame, seed, ramp keys in use
    color: vec4f,     // emissive rgb, 1 - transparency
    ramp: array<vec4f, 8>, // rgb, key
}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> s: array<vec4f>; // 2 per particle: pos + age, vel + life
@group(0) @binding(2) var<storage, read> r: array<vec4f>;

fn pcg(v: u32) -> u32 {
    let a = v * 747796405u + 2891336453u;
    let w = ((a >> ((a >> 28u) + 4u)) ^ a) * 277803737u;
    return (w >> 22u) ^ w;
}
fn rnd(i: u32, frame: u32, k: u32) -> f32 {
    return f32(pcg(i * 9781u + frame * 6271u + k * 26699u + u.ids.z) >> 8u) / 16777216.0;
}

fn respawn(i: u32, frame: u32, age: f32) {
    let z = mix(u.dir.w, 1.0, rnd(i, frame, 1u));
    let phi = 6.283185307179586 * rnd(i, frame, 2u);
    let sn = sqrt(max(0.0, 1.0 - z * z));
    let sp = u.emit.w * (1.0 + u.sim.z * (2.0 * rnd(i, frame, 3u) - 1.0));
    let d = u.dir.xyz;
    let h = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(d.y) > 0.9);
    let a = normalize(cross(h, d));
    let b = cross(d, a);
    let life = u.acc.w * (1.0 + u.sim.w * (2.0 * rnd(i, frame, 5u) - 1.0));
    s[2u * i] = vec4f(u.emit.xyz, age);
    s[2u * i + 1u] = vec4f((a * cos(phi) * sn + b * sin(phi) * sn + d * z) * sp, max(life, 0.02));
}

@compute @workgroup_size(64)
fn seed(@builtin(global_invocation_id) g: vec3u) {
    if g.x >= u.ids.x { return; }
    // Not born yet: ages run from minus one lifetime to 0, so emission is a stream, not one wave.
    respawn(g.x, 0xFFFFu, -rnd(g.x, 0xFFFFu, 4u) * u.acc.w);
}

@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) g: vec3u) {
    let i = g.x;
    if i >= u.ids.x { return; }
    let dt = u.sim.x;
    var p = s[2u * i];
    var v = s[2u * i + 1u];
    p.w += dt;
    if p.w >= v.w { respawn(i, u.ids.y, 0.0); return; }
    if p.w >= 0.0 {
        let vel = v.xyz + (u.acc.xyz + (u.wind.xyz - v.xyz) * u.wind.w) * dt;
        var pos = p.xyz + vel * dt;
        var out = vel;
        if pos.y < u.sim.y { pos.y = 2.0 * u.sim.y - pos.y; out.y = -out.y * 0.5; }
        if pos.y > -u.sim.y { pos.y = -2.0 * u.sim.y - pos.y; out.y = -out.y * 0.5; } // the box is centred: its ceiling
        p = vec4f(pos, p.w);
        v = vec4f(out, v.w);
    }
    s[2u * i] = p;
    s[2u * i + 1u] = v;
}

struct V { @builtin(position) clip: vec4f, @location(0) uv: vec2f, @location(1) color: vec4f }

@vertex
fn vs(@builtin(vertex_index) k: u32, @builtin(instance_index) i: u32) -> V {
    let p = r[2u * i];
    let life = r[2u * i + 1u].w;
    let f = clamp(p.w / life, 0.0, 1.0);
    let q = vec2f(f32((k == 1u) || (k == 2u) || (k == 4u)), f32((k == 2u) || (k == 4u) || (k == 5u))) * 2.0 - 1.0;
    var c = u.color.rgb;
    if u.ids.w > 0u {
        c = u.ramp[0].rgb;
        for (var n = 1u; n < u.ids.w; n++) {
            let a = u.ramp[n - 1u];
            let b = u.ramp[n];
            c = mix(c, b.rgb, clamp((f - a.w) / max(b.w - a.w, 1e-6), 0.0, 1.0));
        }
    }
    var o: V;
    let w = (u.model * vec4f(p.xyz, 1.0)).xyz + 0.5 * (u.right.xyz * (q.x * u.right.w) + u.up.xyz * (q.y * u.up.w));
    o.clip = u.view_proj * vec4f(w, 1.0);
    if p.w < 0.0 { o.clip = vec4f(2.0, 2.0, 2.0, 1.0); } // not born
    o.uv = q;
    o.color = vec4f(c, u.color.a * (1.0 - smoothstep(0.75, 1.0, f)));
    return o;
}

@fragment
fn fs(v: V) -> @location(0) vec4f {
    let a = v.color.a * (1.0 - smoothstep(0.55, 1.0, length(v.uv)));
    if a <= 0.003 { discard; }
    return vec4f(v.color.rgb * a, a); // premultiplied
}
