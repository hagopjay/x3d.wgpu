// Field Study's browser implementation. Uniforms are four aligned vec4s.
struct Particle { pos: vec2f, vel: vec2f, seed: f32, pad0: f32, pad1: f32, pad2: f32 }
struct Params { a: vec4f, b: vec4f, c: vec4f, d: vec4f }
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) gid: vec3u) {
 let i = gid.x;
 if (i >= u32(u.a.x)) { return; }
 var p = particles[i];
 let dt = u.a.y;
 let x = p.pos.x; let y = p.pos.y; let t = u.a.z;
 // A smooth, time-varying, divergence-like field + a gentle central orbit.
 let wave = vec2f(sin(y * 3.2 + t * 0.35) + cos(y * 1.4 - t * 0.2), cos(x * 3.0 - t * 0.3) - sin(x * 1.5 + t * 0.25));
 let orbit = vec2f(-y, x) / (0.35 + length(p.pos));
 var force = wave * u.b.x * 0.23 + orbit * 0.48 - p.pos * u.b.y * 0.35;
 if (u.c.z > 0.5) {
   let delta = p.pos - u.c.xy; let d2 = dot(delta, delta) + 0.035;
   force += delta * (0.14 / d2) * exp(-d2 * 3.0);
 }
 p.vel = (p.vel + force * dt) * exp(-1.15 * dt);
 p.pos += p.vel * dt;
 // A soft boundary avoids numerical runaway and keeps agents in view.
 if (length(p.pos) > 2.0) { p.vel -= normalize(p.pos) * (length(p.pos) - 2.0) * dt * 4.0; }
 particles[i] = p;
}
