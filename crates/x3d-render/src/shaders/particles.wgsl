// particles.wgsl: X3D ParticleSystem (ISO/IEC 19775-1 clause 40). The integrator is x3d.compute's particles.wgsl, plus
// emitter mass (folded into `acc`), lifetimeVariation, any emitter direction, polyline / surface / volume emitters and
// bounding geometry. One thread = one particle; the same storage buffer is then read by the vertex shader, so nothing
// comes back to the CPU.
struct U {
    view_proj: mat4x4f,
    model: mat4x4f,
    right: vec4f,     // world xyz, w = particleSize.x
    up: vec4f,        // world xyz, w = particleSize.y
    emit: vec4f,      // local position, w = speed
    dir: vec4f,       // local axis, w = cos(cone angle)
    acc: vec4f,       // force / mass, w = particleLifetime
    wind: vec4f,      // direction * speed, w = drag (1/s)
    sim: vec4f,       // dt, unused, speed variation, lifetimeVariation
    ids: vec4u,       // count, frame, seed, ramp keys in use
    color: vec4f,     // emissive rgb, 1 - transparency
    ramp: array<vec4f, 8>, // rgb, key
    // emitter kind (0 point, 1 polyline, 2 surface, 3 volume), emitter pieces, bound triangles, geometry type
    // (0 quad, 1 triangle, 2 line, 3 point)
    shape: vec4u,
    // textured (0/1), texture ramp keys, unused, unused
    tex: vec4u,
    // viewport width, height, 1/width, 1/height
    viewport: vec4f,
    tex_keys: array<vec4f, 2>,
    tex_rects: array<vec4f, 8>,
}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> s: array<vec4f>; // 2 per particle: pos + age, vel + life
@group(0) @binding(2) var<storage, read> r: array<vec4f>;
// The emitter's pieces (2 or 3 points each; the first point's w is the running share of length or area),
// then the bounding triangles.
@group(0) @binding(3) var<storage, read> shapes: array<vec4f>;
@group(0) @binding(4) var tex: texture_2d<f32>;
@group(0) @binding(5) var tex_s: sampler;

fn pcg(v: u32) -> u32 {
    let a = v * 747796405u + 2891336453u;
    let w = ((a >> ((a >> 28u) + 4u)) ^ a) * 277803737u;
    return (w >> 22u) ^ w;
}
fn rnd(i: u32, frame: u32, k: u32) -> f32 {
    return f32(pcg(i * 9781u + frame * 6271u + k * 26699u + u.ids.z) >> 8u) / 16777216.0;
}

// The emitter piece a uniform `x` lands on, weighted by length or area (binary search on the running shares).
fn piece(x: f32, per: u32) -> u32 {
    var lo = 0u;
    var hi = u.shape.y - 1u;
    while lo < hi {
        let mid = (lo + hi) / 2u;
        if shapes[mid * per].w < x { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}

// Does the ray from `o` along +X cross the triangle (a, b, c)?
fn crosses_x(o: vec3f, a: vec3f, b: vec3f, c: vec3f) -> bool {
    let e1 = b - a;
    let e2 = c - a;
    let pv = cross(vec3f(1.0, 0.0, 0.0), e2);
    let det = dot(e1, pv);
    if abs(det) < 1e-12 { return false; }
    let t0 = o - a;
    let uu = dot(t0, pv) / det;
    if uu < 0.0 || uu > 1.0 { return false; }
    let q = cross(t0, e1);
    let vv = q.x / det;
    if vv < 0.0 || uu + vv > 1.0 { return false; }
    return dot(e2, q) / det > 0.0;
}

fn respawn(i: u32, frame: u32, age: f32) {
    var origin = u.emit.xyz;
    var d = u.dir.xyz;
    let kind = u.shape.x;
    if kind == 1u && u.shape.y > 0u {
        let k = piece(rnd(i, frame, 6u), 2u);
        origin = mix(shapes[2u * k].xyz, shapes[2u * k + 1u].xyz, rnd(i, frame, 7u));
    } else if kind == 2u && u.shape.y > 0u {
        let k = piece(rnd(i, frame, 6u), 3u);
        let a = shapes[3u * k].xyz;
        let b = shapes[3u * k + 1u].xyz;
        let c = shapes[3u * k + 2u].xyz;
        var x = rnd(i, frame, 7u);
        var y = rnd(i, frame, 8u);
        if x + y > 1.0 { x = 1.0 - x; y = 1.0 - y; }
        origin = a + (b - a) * x + (c - a) * y;
        d = normalize(cross(b - a, c - a) + vec3f(1e-12));
    } else if kind == 3u && u.shape.y > 0u {
        // Rejection sampling in the box around the surface: inside where a ray crosses it an odd number of times.
        var lo = shapes[0].xyz;
        var hi = lo;
        for (var t = 1u; t < 3u * u.shape.y; t++) {
            lo = min(lo, shapes[t].xyz);
            hi = max(hi, shapes[t].xyz);
        }
        origin = (lo + hi) * 0.5;
        for (var tries = 0u; tries < 8u; tries++) {
            let p = mix(lo, hi, vec3f(rnd(i, frame, 10u + tries * 3u), rnd(i, frame, 11u + tries * 3u), rnd(i, frame, 12u + tries * 3u)));
            var n = 0u;
            for (var t = 0u; t < u.shape.y; t++) {
                if crosses_x(p, shapes[3u * t].xyz, shapes[3u * t + 1u].xyz, shapes[3u * t + 2u].xyz) { n++; }
            }
            if (n & 1u) == 1u { origin = p; break; }
        }
    }
    let z = mix(u.dir.w, 1.0, rnd(i, frame, 1u));
    let phi = 6.283185307179586 * rnd(i, frame, 2u);
    let sn = sqrt(max(0.0, 1.0 - z * z));
    let sp = u.emit.w * (1.0 + u.sim.z * (2.0 * rnd(i, frame, 3u) - 1.0));
    let h = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(d.y) > 0.9);
    let a = normalize(cross(h, d));
    let b = cross(d, a);
    let life = u.acc.w * (1.0 + u.sim.w * (2.0 * rnd(i, frame, 5u) - 1.0));
    s[2u * i] = vec4f(origin, age);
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
        var vel = v.xyz + (u.acc.xyz + (u.wind.xyz - v.xyz) * u.wind.w) * dt;
        var pos = p.xyz + vel * dt;
        // Bounce off the first bounding triangle the step goes through.
        let base = u.shape.y * select(3u, 2u, u.shape.x == 1u) * u32(u.shape.x != 0u);
        let seg = pos - p.xyz;
        var best = 1.0;
        var n = vec3f(0.0);
        for (var t = 0u; t < u.shape.z; t++) {
            let a = shapes[base + 3u * t].xyz;
            let e1 = shapes[base + 3u * t + 1u].xyz - a;
            let e2 = shapes[base + 3u * t + 2u].xyz - a;
            let pv = cross(seg, e2);
            let det = dot(e1, pv);
            if abs(det) < 1e-12 { continue; }
            let t0 = p.xyz - a;
            let uu = dot(t0, pv) / det;
            if uu < 0.0 || uu > 1.0 { continue; }
            let q = cross(t0, e1);
            let vv = dot(seg, q) / det;
            if vv < 0.0 || uu + vv > 1.0 { continue; }
            let f = dot(e2, q) / det;
            if f > 1e-5 && f < best { best = f; n = normalize(cross(e1, e2)); }
        }
        if best < 1.0 {
            // Stop just short of the surface, on the side the particle came from, and turn the velocity back.
            let side = select(1.0, -1.0, dot(seg, n) > 0.0);
            pos = p.xyz + seg * best + n * side * 1e-4;
            vel = reflect(vel, n);
        }
        p = vec4f(pos, p.w);
        v = vec4f(vel, v.w);
    }
    s[2u * i] = p;
    s[2u * i + 1u] = v;
}

struct V { @builtin(position) clip: vec4f, @location(0) uv: vec2f, @location(1) color: vec4f, @location(2) tc: vec2f }

@vertex
fn vs(@builtin(vertex_index) k: u32, @builtin(instance_index) i: u32) -> V {
    let p = r[2u * i];
    let vel = r[2u * i + 1u].xyz;
    let life = r[2u * i + 1u].w;
    let f = clamp(p.w / life, 0.0, 1.0);
    var q = vec2f(f32((k == 1u) || (k == 2u) || (k == 4u)), f32((k == 2u) || (k == 4u) || (k == 5u))) * 2.0 - 1.0;
    var c = u.color.rgb;
    if u.ids.w > 0u {
        c = u.ramp[0].rgb;
        for (var n = 1u; n < u.ids.w; n++) {
            let a = u.ramp[n - 1u];
            let b = u.ramp[n];
            c = mix(c, b.rgb, clamp((f - a.w) / max(b.w - a.w, 1e-6), 0.0, 1.0));
        }
    }
    let centre = (u.model * vec4f(p.xyz, 1.0)).xyz;
    var o: V;
    let geometry = u.shape.w;
    if geometry == 2u {
        // A line along the velocity, particleSize.y long, 1.5 px wide.
        let dir = (u.model * vec4f(normalize(vel + vec3f(0.0, 1e-9, 0.0)), 0.0)).xyz;
        let a = u.view_proj * vec4f(centre - dir * 0.5 * u.up.w, 1.0);
        let b = u.view_proj * vec4f(centre + dir * 0.5 * u.up.w, 1.0);
        let end = select(a, b, q.y > 0.0);
        let sa = a.xy / a.w;
        let sb = b.xy / b.w;
        let along = normalize((sb - sa) * u.viewport.xy + vec2f(1e-6, 0.0));
        let across = vec2f(-along.y, along.x) * 1.5 * u.viewport.zw;
        o.clip = vec4f(end.xy + across * q.x * end.w, end.zw);
    } else if geometry == 3u {
        let clip = u.view_proj * vec4f(centre, 1.0);
        o.clip = vec4f(clip.xy + q * 2.0 * u.viewport.zw * clip.w, clip.zw);
    } else {
        if geometry == 1u && k >= 3u {
            q = vec2f(0.0); // the triangle is the first half of the quad's corners
        } else if geometry == 1u && k == 2u {
            q = vec2f(0.0, 1.0);
        }
        let w = centre + 0.5 * (u.right.xyz * (q.x * u.right.w) + u.up.xyz * (q.y * u.up.w));
        o.clip = u.view_proj * vec4f(w, 1.0);
    }
    if p.w < 0.0 { o.clip = vec4f(2.0, 2.0, 2.0, 1.0); } // not born
    o.uv = q;
    // The texture's rectangle for this age (texCoordKey), else all of it.
    var rect = vec4f(0.0, 0.0, 1.0, 1.0);
    if u.tex.y > 0u {
        rect = u.tex_rects[0];
        for (var n = 1u; n < u.tex.y; n++) {
            if f >= u.tex_keys[n / 4u][n % 4u] { rect = u.tex_rects[n]; }
        }
    }
    let st = q * 0.5 + 0.5;
    o.tc = vec2f(mix(rect.x, rect.z, st.x), 1.0 - mix(rect.y, rect.w, st.y));
    o.color = vec4f(c, u.color.a * (1.0 - smoothstep(0.75, 1.0, f)));
    return o;
}

@fragment
fn fs(v: V) -> @location(0) vec4f {
    var c = v.color;
    if u.tex.x != 0u {
        // Textured: the picture decides the shape.
        c *= textureSample(tex, tex_s, v.tc);
    } else if u.shape.w == 0u {
        c.a *= 1.0 - smoothstep(0.55, 1.0, length(v.uv));
    }
    if c.a <= 0.003 { discard; }
    return vec4f(c.rgb * c.a, c.a); // premultiplied
}
