// X3D Background / TextureBackground: the sky and ground colour spheres, and the panorama cube in front of them.
//
// 🎨 One full-screen triangle drawn first in the scene pass (no depth test, no depth write). Each pixel turns into
// a world direction; its angle from the zenith picks the sky colour (skyColor[0] at the zenith, skyColor[i] at
// skyAngle[i-1], the last one held below), its angle from the nadir the ground colour (groundColor[0] at the
// nadir, up to the last groundAngle; above that the sky shows). Colours blend linearly in angle, as X3D browsers
// do by Gouraud-shading their spheres. The panorama's colours sit over that, by their alpha.
// Colours stay in display (sRGB-encoded) space, like the clear colour, and are decoded for an sRGB target.

struct Sky {
    inv_view_proj: mat4x4f,     // clip → world direction (the view without its translation)
    // x = sky colour count, y = ground colour count, z = 1: decode to linear (sRGB target), w = alpha (1 − transparency)
    params: vec4f,
    // w = 1: a panorama cube is bound
    flags: vec4f,
    sky: array<vec4f, 16>,      // rgb, w = angle from the zenith (radians)
    ground: array<vec4f, 16>,   // rgb, w = angle from the nadir
}

@group(0) @binding(0) var<uniform> u: Sky;
@group(0) @binding(1) var panorama: texture_cube<f32>;
@group(0) @binding(2) var panorama_sampler: sampler;

struct Out {
    @builtin(position) position: vec4f,
    @location(0) ndc: vec2f,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Out {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    var o: Out;
    o.position = vec4f(p, 1.0, 1.0);
    o.ndc = p;
    return o;
}

const PI = 3.14159265;

// Colour stops (rgb, angle) in increasing angle: blend between the two around `angle`, hold the ends.
fn stop(c: vec3f, a: vec4f, b: vec4f, angle: f32) -> vec3f {
    let t = clamp((angle - a.w) / max(b.w - a.w, 1e-6), 0.0, 1.0);
    return mix(a.rgb, b.rgb, t);
}

fn sky_ramp(count: u32, angle: f32) -> vec3f {
    var c = u.sky[0].rgb;
    for (var i = 1u; i < count; i++) {
        if angle <= u.sky[i].w { return stop(c, u.sky[i - 1u], u.sky[i], angle); }
        c = u.sky[i].rgb;
    }
    return c;
}

fn ground_ramp(count: u32, angle: f32) -> vec3f {
    var c = u.ground[0].rgb;
    for (var i = 1u; i < count; i++) {
        if angle <= u.ground[i].w { return stop(c, u.ground[i - 1u], u.ground[i], angle); }
        c = u.ground[i].rgb;
    }
    return c;
}

fn decode(c: vec3f) -> vec3f {
    return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

@fragment
fn fs(in: Out) -> @location(0) vec4f {
    let far = u.inv_view_proj * vec4f(in.ndc, 1.0, 1.0);
    let d = normalize(far.xyz / far.w);
    let from_zenith = acos(clamp(d.y, -1.0, 1.0));
    let from_nadir = PI - from_zenith;
    var c = sky_ramp(u32(u.params.x), from_zenith);
    let grounds = u32(u.params.y);
    if grounds > 0u && from_nadir <= u.ground[grounds - 1u].w {
        c = ground_ramp(grounds, from_nadir);
    }
    if u.flags.w > 0.5 {
        let p = textureSample(panorama, panorama_sampler, d);
        c = mix(c, p.rgb, p.a);
    }
    if u.params.z > 0.5 {
        c = decode(c);
    }
    return vec4f(c, u.params.w);
}
