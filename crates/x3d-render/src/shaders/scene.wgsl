// scene.wgsl — the one shader every X3D shape is drawn with.
//
// 🎨 Try this: run `x3d-view view scenes/05_still_life.x3d --shader crates/x3d-render/src/shaders/scene.wgsl`
// and edit this file while the window is open. Save → it hot-reloads.
// A typo is reported in the terminal and the old shader keeps running.
//
// Layout of the data (must match src/uniforms.rs byte for byte):
//   group 0 = per-frame (camera, lights)       — bound once per frame
//   group 1 = per-draw  (matrices, material)   — one slice of a big buffer,
//                                                 picked with a dynamic offset
//   group 2 = the material's five textures + one sampler

const PI: f32 = 3.14159265;

struct Light {
    color_intensity: vec4f,     // rgb colour, w = intensity
    position_kind: vec4f,       // xyz world location, w = kind (0 dir, 1 point, 2 spot)
    direction_ambient: vec4f,   // xyz world direction, w = ambientIntensity
    attenuation_radius: vec4f,  // xyz = (constant, linear, quadratic), w = radius
    spot: vec4f,                // x = beamWidth, y = cutOffAngle (radians),
                                // z = first shadow matrix (−1 = no shadow), w = shadowIntensity
}

struct Frame {
    view_proj: mat4x4f,
    view: mat4x4f,
    camera_pos: vec4f,          // xyz, w = exposure (linear multiplier for PBR)
    // x = light count, y = debug view, z = colour mode (0 display, 1 linear),
    // w = bit 0: the render target is an *sRGB* format (hardware encodes on write)
    //     bit 1: lights[0] is the headlight (it reaches every draw)
    params: vec4u,
    near_far: vec4f,            // near, far planes; z..w = depth range shown by the Depth view
    viewport: vec4f,            // width, height (pixels), line/point size multiplier
    shadow: vec4f,              // sun light index (−1 = none), cascade count, depth bias, sun shadowIntensity
    cascade_far: vec4f,         // view-space distance where cascade i ends
    cascade_texel: vec4f,       // one texel of cascade i, in world units (for the normal offset)
    shadow_maps: vec4f,         // 1 / sun map size, 1 / local map size
    shadow_mats: array<mat4x4f, 20>, // 0–3 sun cascades, 4–19 spot/point layers (world → light clip)
    env: vec4f,                 // EnvironmentLight: on, specular mips, model (0 single, 1 split, 2 multi-scatter), —
    env_color: vec4f,           // color × intensity
    env_rotation: mat4x4f,      // world → environment
    env_sh: array<vec4f, 9>,    // irradiance SH (cosine-convolved)
    fog: vec4f,                 // x = 0 none, 1 linear, 2 exponential; y = visibilityRange
    fog_color: vec4f,
    lights: array<Light, 16>,
    clusters: vec4u,            // clustered lights: grid x, y, z, w = extra light count (0 = none)
    cluster_z: vec4f,           // near, far, ln(far / near) of the depth slices
    clip_planes: array<vec4f, 8>, // X3D ClipPlanes, world space: keep a·x + b·y + c·z + d ≥ 0
    layers: array<LayerCam, 8>,   // X3D layers; a draw's light_mask.z says which
    projectors: array<ProjectorGpu, 4>, // TextureProjector(Parallel); a draw's light_mask.w bits 0–3 say which reach it
    projector_count: vec4u,     // x = how many are in use
    local_fogs: array<vec4f, 8>, // LocalFogs, two rows each: (type as `fog`, visibilityRange) and colour
}

// A TextureProjector or TextureProjectorParallel, placed in the world (projectors.rs).
struct ProjectorGpu {
    view_proj: mat4x4f,         // world → projector clip space
    color: vec4f,               // colour × intensity, w = 1 when on
    origin: vec4f,              // where it stands, w = 0 perspective / 1 parallel
    direction: vec4f,           // which way it shines, w = shadowIntensity
    params: vec4f,              // x = its shadow matrix (−1 = none), y = its layer in projector_maps
}

// One X3D layer: its own camera into its viewport, and its slice of the depth range.
struct LayerCam {
    view_proj: mat4x4f,         // world → window clip space (layer 0 uses frame.view_proj)
    eye: vec4f,                 // its camera's position
    depth: vec4f,               // z' = x·z + y
    rect: vec4f,                // its viewport in window NDC: min x, min y, max x, max y
    fog: vec4f,                 // its Fog: x = 0 none, 1 linear, 2 exponential; y = visibilityRange
    fog_color: vec4f,
}

struct Draw {
    model: mat4x4f,
    normal_matrix: mat4x4f,     // inverse-transpose of model (handles non-uniform scale)
    texture_matrix: mat4x4f,    // X3D TextureTransform(3D/Matrix3D)
    diffuse: vec4f,             // rgb (diffuseColor or baseColor), a = 1 − transparency
    emissive: vec4f,            // rgb, w = material ambientIntensity
    specular: vec4f,            // rgb, w = shininess (0..1); PhysicalMaterial: specularColor, specularFactor
    pbr: vec4f,                 // metallic, roughness, occlusionStrength, normalScale
    flags: vec4u,               // x = unlit, y = 1 vertex colours | 2 FogCoordinate depths, z = 1 for PhysicalMaterial (2: TwoSidedMaterial with its own back), w = texture bits
    light_mask: vec4u,          // x: bit i = scene light i reaches this draw (X3D light scoping)
                                // y: bit i = clip plane i cuts it
                                // z: its X3D layer (0 outside a LayerSet)
                                // w: bits 0–3 = TextureProjector i reaches it
    line: vec4f,                // x: line width / point size in pixels
    khr: vec4f,                 // PhysicalMaterial: ior, clearcoat, clearcoat roughness; w: LocalFog + 1 (0 = none)
    sheen: vec4f,               // KHR_materials_sheen: colour, roughness
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var sun_shadows: texture_depth_2d_array;
// A *comparison* sampler: it answers "is the stored depth ≥ mine?" and,
// with linear filtering, blends the answers of 4 texels (free 2×2 PCF).
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
// Spot lights take one layer, point lights six (one per cube face).
@group(0) @binding(3) var local_shadows: texture_depth_2d_array;
// EnvironmentLight: the GGX-prefiltered cube (mip = roughness) and its sampler.
@group(0) @binding(4) var env_cube: texture_cube<f32>;
@group(0) @binding(5) var env_sampler: sampler;
// TextureProjector pictures, one layer each (a white 1×1 array when the scene has none).
@group(0) @binding(8) var projector_maps: texture_2d_array<f32>;
// Clustered lighting (cluster.rs): every light past the 16 in `frame.lights`, and per froxel of a
// 16 × 9 × 24 view grid a count and the indices of the ones that reach it. Needs storage buffers
// in the fragment stage, so the WebGL2 build drops these `#cluster` blocks.
// #cluster
@group(0) @binding(6) var<storage, read> extra_lights: array<Light>;
@group(0) @binding(7) var<storage, read> light_grid: array<u32>;
const CLUSTER_MAX = 96u;

// Where this point's froxel list starts in `light_grid`.
fn cluster_start(p: vec3f) -> u32 {
    let d = frame.clusters;
    let clip = frame.view_proj * vec4f(p, 1.0);
    let ndc = clip.xy / max(clip.w, 1e-6);
    let cx = min(u32(clamp(ndc.x * 0.5 + 0.5, 0.0, 1.0) * f32(d.x)), d.x - 1u);
    let cy = min(u32(clamp(0.5 - ndc.y * 0.5, 0.0, 1.0) * f32(d.y)), d.y - 1u);
    let depth = max(-(frame.view * vec4f(p, 1.0)).z, frame.cluster_z.x);
    let slice = log(depth / frame.cluster_z.x) / frame.cluster_z.z * f32(d.z);
    let cz = min(u32(max(slice, 0.0)), d.z - 1u);
    return ((cz * d.y + cy) * d.x + cx) * (CLUSTER_MAX + 1u);
}
// #end
// Up to BATCH draws that share a mesh sit side by side: one draw call, told apart by instance_index.
const BATCH = 48u;
@group(1) @binding(0) var<uniform> draws: array<Draw, 48>;
var<private> draw: Draw;   // this invocation's own entry, set first in every entry point
@group(2) @binding(0) var t_base: texture_2d<f32>;
@group(2) @binding(1) var t_normal: texture_2d<f32>;
@group(2) @binding(2) var t_metal_rough: texture_2d<f32>;
@group(2) @binding(3) var t_occlusion: texture_2d<f32>;
@group(2) @binding(4) var t_emissive: texture_2d<f32>;
@group(2) @binding(5) var s_material: sampler;
// A cube map texture the surface reflects (see TEX_REFLECTION); a white cube when there is none.
@group(2) @binding(6) var t_reflection: texture_cube<f32>;
// A 3D texture (PixelTexture3D, ComposedTexture3D, ImageTexture3D) in Appearance.texture; white 1³ when none.
@group(2) @binding(7) var t_volume: texture_3d<f32>;
// MultiTexture (19775-1 18.4.3): the stages' pictures, one layer each, and how each combines.
@group(2) @binding(8) var t_multi: texture_2d_array<f32>;
struct Stages {
    factor: vec4f,
    count: vec4u,
    info: array<vec4u, 8>,      // colour mode, alpha mode, flags, –
    matrix: array<mat4x4f, 8>,  // the stage's texture transform
}
@group(2) @binding(9) var<uniform> stages: Stages;
const TEX_MULTI: u32 = 256u;

// Which texture slots are really in use (the rest are bound to a 1×1 white).
const TEX_BASE: u32 = 1u;
const TEX_NORMAL: u32 = 2u;
const TEX_METAL_ROUGH: u32 = 4u;
const TEX_OCCLUSION: u32 = 8u;
const TEX_EMISSIVE: u32 = 16u;
const TEX_REFLECTION: u32 = 32u;  // multiplied into the base colour…
const TEX_REFLECT_ADD: u32 = 64u; // …or added to it
const TEX_VOLUME: u32 = 128u;     // a 3D texture stands in for t_base, at (s, t, r)

// This draw's layer, its camera's clip space (depth slice included) and its eye.
fn layer_cam() -> LayerCam { return frame.layers[min(draw.light_mask.z, 7u)]; }
fn to_clip(world: vec4f) -> vec4f {
    if draw.light_mask.z == 0u { return frame.view_proj * world; }
    return layer_cam().view_proj * world;
}
fn sliced(c: vec4f) -> vec4f {
    let d = layer_cam().depth;
    return vec4f(c.xy, c.z * d.x + d.y * c.w, c.w);
}
fn eye_pos() -> vec3f { return layer_cam().eye.xyz; }

struct VsIn {
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) color: vec4f,
    @location(3) texcoord: vec3f,
}

struct VsOut {
    @builtin(position) clip: vec4f,   // where on screen (the rasterizer uses this)
    @location(0) world_pos: vec3f,    // everything else is *interpolated* across the triangle
    @location(1) normal: vec3f,
    @location(2) color: vec4f,
    @location(3) view_depth: f32,
    @location(4) uv: vec2f,
    @location(5) @interpolate(flat) inst: u32,
    @location(6) uv_r: f32,           // the texture matrix's r, for 3D textures
    @location(7) fog_depth: f32,      // a FogCoordinate depth (texcoord r before the texture matrix)
    @location(8) tangent: vec4f,      // world-space X3D 4.1 Tangent (w = handedness); zero when none
    @location(9) uv1: vec3f,          // MultiTextureCoordinate sets 2–4, before any texture matrix
    @location(10) uv2: vec3f,
    @location(11) uv3: vec3f,
}

// The second vertex stream (vertex buffer 1), for meshes that carry it.
struct ExtraIn {
    @location(4) tangent: vec4f,
    @location(5) set1: vec3f,
    @location(6) set2: vec3f,
    @location(7) set3: vec3f,
}

// --- TextureCoordinateGenerator (19775-1 18.4.8) ----------------------------------------------------------
// Each vertex's texture coordinate from its position and normal, before the texture matrix. Parameters ride in
// pbr.xyz and khr.xyz (flags.y bit 8: they are absent, use the defaults).

fn fade3(t: vec3f) -> vec3f { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }

fn hash3(p: vec3i) -> u32 {
    var h = (u32(p.x) * 73856093u) ^ (u32(p.y) * 19349663u) ^ (u32(p.z) * 83492791u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

fn grad3(h: u32, d: vec3f) -> f32 {
    // Perlin's twelve edge gradients.
    switch h % 12u {
        case 0u: { return d.x + d.y; }    case 1u: { return -d.x + d.y; }
        case 2u: { return d.x - d.y; }    case 3u: { return -d.x - d.y; }
        case 4u: { return d.x + d.z; }    case 5u: { return -d.x + d.z; }
        case 6u: { return d.x - d.z; }    case 7u: { return -d.x - d.z; }
        case 8u: { return d.y + d.z; }    case 9u: { return -d.y + d.z; }
        case 10u: { return d.y - d.z; }   default: { return -d.y - d.z; }
    }
}

// Perlin gradient noise, about −1..1.
fn perlin(p: vec3f) -> f32 {
    let i = vec3i(floor(p));
    let f = p - floor(p);
    let u = fade3(f);
    var n: array<f32, 8>;
    for (var c = 0u; c < 8u; c++) {
        let o = vec3i(i32(c & 1u), i32((c >> 1u) & 1u), i32(c >> 2u));
        n[c] = grad3(hash3(i + o), f - vec3f(o));
    }
    let x0 = mix(mix(n[0], n[1], u.x), mix(n[2], n[3], u.x), u.y);
    let x1 = mix(mix(n[4], n[5], u.x), mix(n[6], n[7], u.x), u.y);
    return mix(x0, x1, u.z);
}

fn texgen(mode: u32, local: vec3f, local_normal: vec3f, world: vec3f) -> vec3f {
    let defaults = (draw.flags.y & 256u) != 0u;
    let eye = (frame.view * vec4f(world, 1.0)).xyz;
    let world_n = (draw.normal_matrix * vec4f(local_normal, 0.0)).xyz;
    var n_eye = (frame.view * vec4f(world_n, 0.0)).xyz;
    n_eye = select(vec3f(0.0, 0.0, 1.0), normalize(n_eye), dot(n_eye, n_eye) > 1e-12);
    let n_local = select(vec3f(0.0, 0.0, 1.0), normalize(local_normal), dot(local_normal, local_normal) > 1e-12);
    let scale = select(draw.pbr.xyz, vec3f(1.0), defaults);
    let shift = select(draw.khr.xyz, vec3f(0.0), defaults);
    let eta = select(draw.pbr.x, 1.0, defaults);
    switch mode {
        case 1u: { return vec3f(n_eye.xy * 0.5 + 0.5, 0.0); }
        case 2u: { return n_eye; }
        case 3u, 7u: { return eye; }
        case 4u: { return reflect(normalize(eye), n_eye); }
        case 5u: { return vec3f(n_local.xy * 0.5 + 0.5, 0.0); }
        case 8u, 9u: {
            let p = select(local, eye, mode == 9u) * scale + shift;
            return vec3f(perlin(p), perlin(p + vec3f(31.4, 17.3, 5.9)), perlin(p + vec3f(7.7, 43.1, 23.3))) * 0.5 + 0.5;
        }
        case 10u: { return refract(normalize(eye), n_eye, eta); }
        case 11u: {
            let origin = select(vec3f(draw.pbr.yz, draw.khr.x), vec3f(0.0, 0.0, 10.0), defaults);
            return refract(normalize(local - origin), n_local, eta);
        }
        default: { return local; }
    }
}

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) inst: u32) -> VsOut {
    return vertex_common(in, inst);
}

@vertex
fn vs_extra(in: VsIn, x: ExtraIn, @builtin(instance_index) inst: u32) -> VsOut {
    var out = vertex_common(in, inst);
    out.tangent = vec4f((draw.model * vec4f(x.tangent.xyz, 0.0)).xyz, x.tangent.w);
    let world = (draw.model * vec4f(in.position, 1.0)).xyz;
    let sets = array(x.set1, x.set2, x.set3);
    var made: array<vec3f, 3>;
    for (var i = 0u; i < 3u; i++) {
        let mode = (draw.flags.y >> (12u + 4u * i)) & 15u;
        made[i] = select(sets[i], texgen(mode, in.position, in.normal, world), mode != 0u);
    }
    out.uv1 = made[0];
    out.uv2 = made[1];
    out.uv3 = made[2];
    return out;
}

fn vertex_common(in: VsIn, inst: u32) -> VsOut {
    draw = draws[inst];
    let world = draw.model * vec4f(in.position, 1.0);
    var out: VsOut;
    out.clip = sliced(to_clip(world));
    out.world_pos = world.xyz;
    out.normal = (draw.normal_matrix * vec4f(in.normal, 0.0)).xyz;
    out.color = in.color;
    out.view_depth = -(frame.view * world).z;
    var coord = vec4f(in.texcoord, 1.0);
    let gen = (draw.flags.y >> 4u) & 15u;
    if gen != 0u { coord = vec4f(texgen(gen, in.position, in.normal, world.xyz), 1.0); }
    let tc = draw.texture_matrix * coord;
    out.uv = tc.xy;
    out.uv_r = tc.z;
    out.fog_depth = in.texcoord.z;
    out.inst = inst;
    return out;
}

// --- lines and points as screen-space quads --------------------------------
//
// 🎨 GPUs draw `LineList` and `PointList` exactly 1 pixel wide (WebGPU has
// no line width), and some drivers clip such lines badly when an end is
// behind the camera. So each segment becomes an *instance* of a 6-vertex
// quad: both ends go to clip space, the segment is cut where it crosses the
// near plane, and the quad is pushed sideways by half the width *in pixels*.
// A point is a segment whose two ends are the same: it becomes a square.

struct SegmentIn {
    @location(0) a: vec3f,
    @location(1) b: vec3f,
    @location(2) color_a: vec4f,
    @location(3) color_b: vec4f,
}

@vertex
fn vs_wide(@builtin(vertex_index) vi: u32, in: SegmentIn) -> VsOut {
    draw = draws[0];   // instances are segments here, and wide meshes are never batched
    // Two triangles: (x = which end, −1 a / +1 b; y = which side).
    var corners = array(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
                        vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
    let corner = corners[vi];
    let world_a = draw.model * vec4f(in.a, 1.0);
    let world_b = draw.model * vec4f(in.b, 1.0);
    var ca = to_clip(world_a);
    var cb = to_clip(world_b);
    var out: VsOut;
    // wgpu's clip space keeps 0 ≤ z ≤ w: cut what lies in front of z = 0.
    if ca.z < 0.0 && cb.z < 0.0 {
        out.clip = vec4f(0.0, 0.0, -1.0, 1.0);  // all behind us: clipped away
        return out;
    }
    if ca.z < 0.0 { ca = mix(ca, cb, ca.z / (ca.z - cb.z)); }
    if cb.z < 0.0 { cb = mix(cb, ca, cb.z / (cb.z - ca.z)); }

    let half = frame.viewport.xy * 0.5;
    let pa = ca.xy / ca.w * half;   // ends in pixels from the screen centre
    let pb = cb.xy / cb.w * half;
    let width = max(draw.line.x * frame.viewport.z, 1.0);
    let is_point = all(in.a == in.b);
    var dir = pb - pa;
    dir = select(vec2f(1.0, 0.0), normalize(dir), dot(dir, dir) > 1e-8);
    let side = vec2f(-dir.y, dir.x);
    // Points: a square. Lines: sideways by half the width, and each end
    // pushed out by half the width too (square caps, so joints close).
    var offset = (corner.x * dir + corner.y * side) * width * 0.5;
    if is_point { offset = corner * width * 0.5; }

    let at_b = corner.x > 0.0;
    let c = select(ca, cb, at_b);
    out.clip = sliced(c + vec4f(offset / half * c.w, 0.0, 0.0));
    out.world_pos = select(world_a, world_b, at_b).xyz;
    out.normal = vec3f(0.0);
    out.color = select(in.color_a, in.color_b, at_b);
    out.view_depth = -(frame.view * select(world_a, world_b, at_b)).z;
    out.uv = vec2f(0.0);
    return out;
}

// --- colour space helpers -------------------------------------------------

fn srgb_to_linear(c: vec3f) -> vec3f {
    return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

fn linear_to_srgb(c: vec3f) -> vec3f {
    // In HDR mode (params.w bit 2) keep values above 1: the tone mapper
    // decides what to do with them. Otherwise clip, as an 8-bit screen would.
    let top = select(1.0, 1e4, (frame.params.w & 4u) != 0u);
    let x = clamp(c, vec3f(0.0), vec3f(top));
    // Bit 3: X_ITE's encode, a plain 2.2 power (x_ite.js 16.7.1 line 67921),
    // instead of the piecewise sRGB curve.
    if (frame.params.w & 8u) != 0u { return pow(x, vec3f(1.0 / 2.2)); }
    return select(1.055 * pow(x, vec3f(1.0 / 2.4)) - 0.055, x * 12.92, x <= vec3f(0.0031308));
}

// --- lights ---------------------------------------------------------------

// X3D light scoping: a `global='false'` light lights only its own group.
// The headlight (if on) is lights[0] and reaches everything.
fn light_reaches(i: u32) -> bool {
    let headlights = (frame.params.w >> 1u) & 1u;
    if i < headlights { return true; }
    let j = i - headlights;
    return j < 32u && ((draw.light_mask.x >> j) & 1u) == 1u;
}

// Direction towards the light, and how much of it reaches `p`
// (X3D attenuation 1 / max(c + l·d + q·d², 1), the radius, the spot cone).
struct LightSample {
    l: vec3f,
    reach: f32,
}

fn sample_light(light: Light, p: vec3f) -> LightSample {
    let kind = u32(light.position_kind.w);
    if kind == 0u {
        return LightSample(-light.direction_ambient.xyz, 1.0);
    }
    let to_light = light.position_kind.xyz - p;
    let d = length(to_light);
    let l = to_light / max(d, 1e-6);
    if d > light.attenuation_radius.w { return LightSample(l, 0.0); }
    let a = light.attenuation_radius.xyz;
    var reach = 1.0 / max(a.x + a.y * d + a.z * d * d, 1.0);
    if kind == 2u {
        let angle = acos(clamp(dot(-l, light.direction_ambient.xyz), -1.0, 1.0));
        let beam = min(light.spot.x, light.spot.y);
        let cut = light.spot.y;
        if angle >= cut {
            reach = 0.0;
        } else if angle > beam {
            reach *= (angle - cut) / (beam - cut);
        }
    }
    return LightSample(l, reach);
}

// --- shadows -----------------------------------------------------------------
//
// 🎨 A shadow map is a depth picture taken *from the light*. To shade a
// point we move it into that picture and compare: if something nearer to
// the light was recorded there, the point is in shadow.

// 3×3 PCF (each tap is already a bilinear 2×2 compare): soft-ish edges.
fn pcf(map: texture_depth_2d_array, layer: i32, uv: vec2f, depth: f32, texel: f32) -> f32 {
    var lit = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let o = vec2f(f32(x), f32(y)) * texel;
            lit += textureSampleCompareLevel(map, shadow_sampler, uv + o, layer, depth);
        }
    }
    return lit / 9.0;
}

// Project `p` with shadow matrix `m`: (uv, depth, inside?).
fn to_shadow(m: mat4x4f, p: vec3f) -> vec4f {
    let q = m * vec4f(p, 1.0);
    let ndc = q.xyz / q.w;
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let inside = all(uv >= vec2f(0.0)) && all(uv <= vec2f(1.0)) && ndc.z <= 1.0 && q.w > 0.0;
    return vec4f(uv, ndc.z, select(0.0, 1.0, inside));
}

// 🎨 Cascades: the sun gets 1–4 maps, each covering a farther slice of the
// view, so texels near the camera are small and far ones big. Pick the
// first cascade whose slice contains this pixel's view depth.
fn sun_shadow(p: vec3f, n: vec3f) -> f32 {
    let depth = -(frame.view * vec4f(p, 1.0)).z;
    let count = i32(frame.shadow.y);
    var c = -1;
    for (var i = 0; i < count; i++) {
        if depth <= frame.cascade_far[i] { c = i; break; }
    }
    if c < 0 { return 1.0; }
    // Nudge along the normal by ~1.5 texels: fights "shadow acne".
    let s = to_shadow(frame.shadow_mats[c], p + n * frame.cascade_texel[c] * 1.5);
    if s.w == 0.0 { return 1.0; }
    return pcf(sun_shadows, c, s.xy, s.z - frame.shadow.z, frame.shadow_maps.x);
}

// Spot: one perspective map. Point: six 90° maps; the face is the major
// axis of (p − light), in the order +X −X +Y −Y +Z −Z.
fn local_shadow(light: Light, p: vec3f, n: vec3f) -> f32 {
    var m = i32(light.spot.z);
    let to_p = p - light.position_kind.xyz;
    if u32(light.position_kind.w) == 1u {
        let a = abs(to_p);
        if a.x >= a.y && a.x >= a.z {
            m += select(1, 0, to_p.x > 0.0);
        } else if a.y >= a.z {
            m += select(3, 2, to_p.y > 0.0);
        } else {
            m += select(5, 4, to_p.z > 0.0);
        }
    }
    // The normal offset grows with distance: perspective texels do too.
    let offset = length(to_p) * frame.shadow_maps.y * 2.0;
    let s = to_shadow(frame.shadow_mats[m], p + n * offset);
    if s.w == 0.0 { return 1.0; }
    return pcf(local_shadows, m - 4, s.xy, s.z - frame.shadow.z * 0.1, frame.shadow_maps.y);
}

// How much of light `i` is unblocked at `p` (X3D shadowIntensity scales it).
fn unshadowed(i: u32, p: vec3f, n: vec3f) -> f32 {
    if i32(i) == i32(frame.shadow.x) {
        return mix(1.0, sun_shadow(p, n), frame.shadow.w);
    }
    let light = frame.lights[i];
    if light.spot.z < 0.0 { return 1.0; }
    return mix(1.0, local_shadow(light, p, n), light.spot.w);
}

// Shadow pass: only depth, seen from the light.
// Which shadow matrix this pass renders (a dynamic-offset uniform).
struct ShadowPass { index: vec4u }
@group(3) @binding(0) var<uniform> shadow_pass: ShadowPass;

@vertex
fn vs_shadow(@location(0) position: vec3f, @builtin(instance_index) inst: u32) -> @builtin(position) vec4f {
    draw = draws[inst];
    return frame.shadow_mats[shadow_pass.index.x] * draw.model * vec4f(position, 1.0);
}

// --- TextureProjector (X3D 4, component 43) ---------------------------------
//
// 🎨 Each projector is a camera that shines its picture: a surface inside its volume and facing it
// takes the picture's colour there (× color × intensity), multiplied into what it already shows
// (X_ITE's reading). With shadows, the projector's own depth map stops the picture at the first
// surface it meets — the spot-light shadow path, with the projector's matrix.
fn projected(p: vec3f, n: vec3f) -> vec3f {
    var tint = vec3f(1.0);
    let mask = draw.light_mask.w & 15u;
    if mask == 0u { return tint; }
    for (var i = 0u; i < min(frame.projector_count.x, 4u); i++) {
        if ((mask >> i) & 1u) == 0u { continue; }
        let pr = frame.projectors[i];
        if pr.color.w < 0.5 { continue; }
        let s = to_shadow(pr.view_proj, p);
        if s.w == 0.0 || s.z < 0.0 { continue; }
        // Only faces turned toward the projector take the picture.
        let toward = select(normalize(pr.origin.xyz - p), -pr.direction.xyz, pr.origin.w > 0.5);
        if dot(n, toward) <= 0.0 { continue; }
        var lit = 1.0;
        let m = i32(pr.params.x);
        if m >= 4 {
            let q = to_shadow(frame.shadow_mats[m], p + n * length(pr.origin.xyz - p) * frame.shadow_maps.y * 2.0);
            if q.w > 0.0 {
                lit = mix(1.0, pcf(local_shadows, m - 4, q.xy, q.z - frame.shadow.z * 0.1, frame.shadow_maps.y),
                          pr.direction.w);
            }
        }
        let picture = textureSampleLevel(projector_maps, env_sampler, s.xy, i32(pr.params.y), 0.0);
        tint *= mix(vec3f(1.0), picture.rgb * pr.color.rgb, picture.a * lit);
    }
    return tint;
}

// --- X3D classic lighting (ISO/IEC 19775-1, 17.2.2.4 "Lighting equations") --
//
//   colour = emissive + Σ_lights  on · attenuation · spot · lightColour ·
//            ( ambient + diffuse + specular )
//   ambient  = light.ambientIntensity · base · material.ambientIntensity
//   diffuse  = light.intensity · base · max(N·L, 0)
//   specular = light.intensity · specularColour · max(N·H, 0)^(shininess·128)

// One light's share of the classic equation; `shadow` is how much of it is unblocked.
fn classic_light(light: Light, p: vec3f, n: vec3f, v: vec3f, base: vec3f, specular: vec3f, shininess: f32,
                 linear_mode: bool, shadow: f32) -> vec3f {
    let s = sample_light(light, p);
    if s.reach <= 0.0 { return vec3f(0.0); }
    var color = light.color_intensity.rgb;
    if linear_mode { color = srgb_to_linear(color); }
    let intensity = light.color_intensity.w;
    let ambient = light.direction_ambient.w * base * draw.emissive.w;
    let n_dot_l = max(dot(n, s.l), 0.0);
    let diffuse = intensity * base * n_dot_l;
    var spec = vec3f(0.0);
    if n_dot_l > 0.0 {
        let h = normalize(s.l + v);  // Blinn's half vector
        spec = intensity * specular * pow(max(dot(n, h), 0.0), shininess);
    }
    return s.reach * color * (ambient + shadow * (diffuse + spec));
}

fn shade_classic(p: vec3f, n: vec3f, base: vec3f, emissive: vec3f, specular: vec3f, linear_mode: bool) -> vec3f {
    let v = normalize(eye_pos() - p);
    let shininess = max(draw.specular.w * 128.0, 1.0);
    var sum = vec3f(0.0);
    for (var i = 0u; i < frame.params.x; i++) {
        if !light_reaches(i) { continue; }
        sum += classic_light(frame.lights[i], p, n, v, base, specular, shininess, linear_mode, unshadowed(i, p, n));
    }
    // #cluster
    if frame.clusters.w > 0u && draw.light_mask.z == 0u {
        let start = cluster_start(p);
        let count = min(light_grid[start], CLUSTER_MAX);
        for (var k = 0u; k < count; k++) {
            let light = extra_lights[light_grid[start + 1u + k]];
            sum += classic_light(light, p, n, v, base, specular, shininess, linear_mode, 1.0);
        }
    }
    // #end
    return clamp(emissive + sum, vec3f(0.0), vec3f(1.0));
}

// --- PhysicalMaterial: metallic-roughness PBR, in linear space ---------------
//
// The glTF BRDF: Lambert diffuse (base/π) + GGX microfacets (D), the
// height-correlated Smith visibility (V) and Schlick's Fresnel (F).
// A light of intensity i gives irradiance i·N·L — that is what X_ITE does
// (measured: baseColor 0.8 under a DirectionalLight of 0.3 → 78/255).

// 🎨 glTF material extensions layer on the base like this (glTF 2.0 + KHR_materials_*):
//   coat ∘ (sheen ∘ base): base = diffuse + GGX specular, with F0 from `ior` and KHR_materials_specular;
//   sheen adds a Charlie-distribution rim and dims the base by its albedo; a clearcoat adds a second GGX
//   lobe (ior 1.5) on the geometric normal and dims everything under it by its Fresnel.
// With the defaults (ior 1.5, specular 1, no coat, no sheen) this is plain metallic-roughness.
struct Surface {
    n: vec3f,
    v: vec3f,
    n_dot_v: f32,
    roughness: f32,
    f0: vec3f,
    f90: f32,
    diffuse_color: vec3f,
    a2: f32,
    coat: f32,
    coat_roughness: f32,
    coat_a2: f32,
    sheen: vec3f,
    sheen_roughness: f32,
    // 1 − max(sheen colour) × directional albedo of the sheen lobe.
    sheen_scale: f32,
}

fn pow5(x: f32) -> f32 { let x2 = x * x; return x2 * x2 * x; }

// GGX D × height-correlated Smith V.
fn ggx_dv(a2: f32, n_dot_h: f32, n_dot_l: f32, n_dot_v: f32) -> f32 {
    let dd = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * dd * dd);
    let vis = 0.5 / (n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2)
                   + n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2));
    return d * vis;
}

// Charlie sheen distribution (Estevez & Kulla 2017) with Neubelt's visibility.
fn sheen_dv(roughness: f32, n_dot_h: f32, n_dot_l: f32, n_dot_v: f32) -> f32 {
    let inv = 1.0 / max(roughness * roughness, 0.005);
    let sin2 = max(1.0 - n_dot_h * n_dot_h, 0.0);
    let d = (2.0 + inv) * pow(sin2, inv * 0.5) / (2.0 * PI);
    return d / (4.0 * (n_dot_l + n_dot_v - n_dot_l * n_dot_v));
}

// Directional albedo of the sheen lobe (white sheen), integrated numerically: rows roughness 0..1,
// columns N·V 0..1, 8 steps each (tools: see the KHR materials PR).
const SHEEN_E = array<f32, 64>(
    1.000, 0.316, 0.014, 0.000, 0.000, 0.000, 0.000, 0.000,
    1.000, 0.646, 0.170, 0.037, 0.006, 0.001, 0.000, 0.000,
    1.000, 0.667, 0.353, 0.182, 0.086, 0.035, 0.010, 0.001,
    0.929, 0.597, 0.392, 0.257, 0.163, 0.095, 0.048, 0.016,
    0.770, 0.542, 0.394, 0.289, 0.209, 0.144, 0.092, 0.049,
    0.681, 0.504, 0.388, 0.303, 0.236, 0.179, 0.129, 0.085,
    0.625, 0.478, 0.381, 0.310, 0.252, 0.202, 0.158, 0.116,
    0.588, 0.460, 0.376, 0.314, 0.263, 0.219, 0.179, 0.141,
);

fn sheen_albedo(n_dot_v: f32, roughness: f32) -> f32 {
    let x = clamp(n_dot_v, 0.0, 1.0) * 7.0;
    let y = clamp(roughness, 0.0, 1.0) * 7.0;
    let x0 = min(u32(x), 6u);
    let y0 = min(u32(y), 6u);
    let fx = x - f32(x0);
    let fy = y - f32(y0);
    let a = mix(SHEEN_E[y0 * 8u + x0], SHEEN_E[y0 * 8u + x0 + 1u], fx);
    let b = mix(SHEEN_E[(y0 + 1u) * 8u + x0], SHEEN_E[(y0 + 1u) * 8u + x0 + 1u], fx);
    return mix(a, b, fy);
}

// One light through the BRDF (plus its X3D ambient term); `shadow` is how much of it is unblocked.
fn pbr_light(light: Light, p: vec3f, s: Surface, ao: f32, shadow: f32) -> vec3f {
    let sl = sample_light(light, p);
    if sl.reach <= 0.0 { return vec3f(0.0); }
    let radiance = light.color_intensity.rgb * light.color_intensity.w * sl.reach * shadow;
    let coat_v = s.coat * (0.04 + 0.96 * pow5(1.0 - s.n_dot_v));
    let ambient = light.direction_ambient.w * light.color_intensity.rgb * s.diffuse_color * ao * sl.reach
                * s.sheen_scale * (1.0 - coat_v);
    let n_dot_l = max(dot(s.n, sl.l), 0.0);
    if n_dot_l <= 0.0 { return ambient; }
    let h = normalize(sl.l + s.v);
    let n_dot_h = max(dot(s.n, h), 0.0);
    let v_dot_h = max(dot(s.v, h), 0.0);
    let fw = pow5(1.0 - v_dot_h);
    let f = s.f0 + (vec3f(s.f90) - s.f0) * fw;
    var brdf = (1.0 - f) * s.diffuse_color / PI + ggx_dv(s.a2, n_dot_h, n_dot_l, s.n_dot_v) * f;
    if s.sheen_scale < 1.0 || any(s.sheen > vec3f(0.0)) {
        brdf = brdf * s.sheen_scale + s.sheen * sheen_dv(s.sheen_roughness, n_dot_h, n_dot_l, s.n_dot_v);
    }
    if s.coat > 0.0 {
        let fc = s.coat * (0.04 + 0.96 * fw);
        brdf = brdf * (1.0 - fc) + fc * ggx_dv(s.coat_a2, n_dot_h, n_dot_l, s.n_dot_v);
    }
    return ambient + brdf * radiance * n_dot_l;
}

fn shade_pbr(p: vec3f, n: vec3f, base: vec3f, metallic: f32, roughness: f32, ao: f32, emissive: vec3f) -> vec3f {
    var s: Surface;
    s.n = n;
    s.v = normalize(eye_pos() - p);
    s.n_dot_v = max(dot(n, s.v), 1e-4);
    s.roughness = roughness;
    // KHR_materials_ior and _specular: the dielectric F0 and F90; metals keep their colour.
    let ior = draw.khr.x;
    let r0 = (ior - 1.0) / (ior + 1.0);
    let spec = draw.specular.w;
    let dielectric_f0 = min(vec3f(r0 * r0) * draw.specular.rgb, vec3f(1.0)) * spec;
    s.f0 = mix(dielectric_f0, base, metallic);
    s.f90 = mix(spec, 1.0, metallic);
    s.diffuse_color = base * (1.0 - metallic);
    let a = max(roughness * roughness, 0.002);
    s.a2 = a * a;
    s.coat = draw.khr.y;
    s.coat_roughness = draw.khr.z;
    let ca = max(s.coat_roughness * s.coat_roughness, 0.002);
    s.coat_a2 = ca * ca;
    s.sheen = draw.sheen.rgb;
    s.sheen_roughness = draw.sheen.w;
    s.sheen_scale = 1.0 - max(max(s.sheen.r, s.sheen.g), s.sheen.b) * sheen_albedo(s.n_dot_v, s.sheen_roughness);

    var sum = vec3f(0.0);
    for (var i = 0u; i < frame.params.x; i++) {
        if !light_reaches(i) { continue; }
        sum += pbr_light(frame.lights[i], p, s, ao, unshadowed(i, p, n));
    }
    // #cluster
    if frame.clusters.w > 0u && draw.light_mask.z == 0u {
        let start = cluster_start(p);
        let count = min(light_grid[start], CLUSTER_MAX);
        for (var k = 0u; k < count; k++) {
            let light = extra_lights[light_grid[start + 1u + k]];
            sum += pbr_light(light, p, s, ao, 1.0);
        }
    }
    // #end
    if frame.env.x > 0.0 {
        sum += environment(s, ao);
    }
    // The coat dims the emission under it too (glTF: emission is part of the base layer).
    let coat_v = s.coat * (0.04 + 0.96 * pow5(1.0 - s.n_dot_v));
    return emissive * (1.0 - coat_v) + sum;
}

// --- EnvironmentLight (image-based lighting, see environment.rs) ------------

fn sh_irradiance(n: vec3f) -> vec3f {
    let c = frame.env_sh;
    return c[0].rgb * 0.282095
        + c[1].rgb * (0.488603 * n.y) + c[2].rgb * (0.488603 * n.z) + c[3].rgb * (0.488603 * n.x)
        + c[4].rgb * (1.092548 * n.x * n.y) + c[5].rgb * (1.092548 * n.y * n.z)
        + c[6].rgb * (0.315392 * (3.0 * n.z * n.z - 1.0)) + c[7].rgb * (1.092548 * n.x * n.z)
        + c[8].rgb * (0.546274 * (n.x * n.x - n.y * n.y));
}

// Karis's analytic fit of the split-sum DFG term ("Physically Based Shading
// on Mobile", 2014): (scale, bias) so that specular = F0 · scale + bias.
fn env_brdf(roughness: f32, n_dot_v: f32) -> vec2f {
    let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * n_dot_v)) * r.x + r.y;
    return vec2f(-1.04, 1.04) * a004 + r.zw;
}

fn environment(s: Surface, ao: f32) -> vec3f {
    let to_env = mat3x3f(frame.env_rotation[0].xyz, frame.env_rotation[1].xyz, frame.env_rotation[2].xyz);
    let irradiance = max(sh_irradiance(to_env * s.n), vec3f(0.0));
    let r = to_env * reflect(-s.v, s.n);
    let lod = s.roughness * (frame.env.y - 1.0);
    let prefiltered = textureSampleLevel(env_cube, env_sampler, r, lod).rgb;
    let ab = env_brdf(s.roughness, s.n_dot_v);
    let fss_ess = s.f0 * ab.x + s.f90 * ab.y; // single-scattering specular
    let e = irradiance / PI;        // cosine-weighted mean radiance
    let model = u32(frame.env.z);
    var base: vec3f;
    if model == 2u {
        // 🎨 Multiple scattering (Fdez-Agüera 2019): light a single GGX bounce
        // loses (1 − Ess) reappears, tinted by the average Fresnel. A white
        // metal in a white furnace then stays white at every roughness.
        let ess = ab.x + ab.y;
        let ems = 1.0 - ess;
        let f_avg = s.f0 + (vec3f(1.0) - s.f0) / 21.0;
        let fms_ems = fss_ess * f_avg / (vec3f(1.0) - ems * f_avg) * ems;
        let kd = s.diffuse_color * (vec3f(1.0) - fss_ess - fms_ems);
        base = fss_ess * prefiltered + (fms_ems + kd) * e;
    } else {
        // 1: energy split (diffuse gets what specular didn't); 0: plain sum.
        let kd = select(vec3f(1.0), vec3f(1.0) - fss_ess, model == 1u);
        base = s.diffuse_color * kd * e + prefiltered * fss_ess;
    }
    // Sheen: the lobe's albedo times the incoming light (a rough, wide lobe: irradiance stands in for it).
    base = base * s.sheen_scale + s.sheen * sheen_albedo(s.n_dot_v, s.sheen_roughness) * e;
    if s.coat > 0.0 {
        let coat_ab = env_brdf(s.coat_roughness, s.n_dot_v);
        let coat_f = 0.04 * coat_ab.x + coat_ab.y;
        let coat_pre = textureSampleLevel(env_cube, env_sampler, r, s.coat_roughness * (frame.env.y - 1.0)).rgb;
        let coat_v = s.coat * (0.04 + 0.96 * pow5(1.0 - s.n_dot_v));
        base = base * (1.0 - coat_v) + s.coat * coat_f * coat_pre;
    }
    return frame.env_color.rgb * ao * base;
}

// 🎨 Normal mapping *without* precomputed tangents: rebuild the tangent
// frame per pixel from how position and uv change across the screen
// (screen-space derivatives). Christian Schüler, "Normal Mapping Without
// Precomputed Tangents" (2013).
// One MultiTexture stage's arithmetic (Mode order as in multitex.rs): a1 its texture, a2 what came before.
fn combine(mode: u32, a1: vec4f, a2: vec4f, factor: vec4f, diffuse_alpha: f32) -> vec4f {
    switch mode {
        case 0u: { return a1 * a2; }                       // MODULATE
        case 1u: { return a1 * a2 * 2.0; }                 // MODULATE2X
        case 2u: { return a1 * a2 * 4.0; }                 // MODULATE4X
        case 3u: { return a1; }                            // REPLACE, SELECTARG1
        case 4u: { return a2; }                            // SELECTARG2
        case 5u: { return a1 + a2; }                       // ADD
        case 6u: { return a1 + a2 - 0.5; }                 // ADDSIGNED
        case 7u: { return (a1 + a2 - 0.5) * 2.0; }         // ADDSIGNED2X
        case 8u: { return a1 + a2 - a1 * a2; }             // ADDSMOOTH
        case 9u: { return a1 - a2; }                       // SUBTRACT
        case 10u: { return mix(a2, a1, diffuse_alpha); }   // BLENDDIFFUSEALPHA
        case 11u: { return mix(a2, a1, a1.a); }            // BLENDTEXTUREALPHA
        case 12u: { return mix(a2, a1, factor.a); }        // BLENDFACTORALPHA
        case 13u: { return mix(a2, a1, a2.a); }            // BLENDCURRENTALPHA
        case 14u: { return a1 + a2 * a1.a; }               // MODULATEALPHA_ADDCOLOR
        case 15u: { return a1 + a2 * (1.0 - a1.a); }       // MODULATEINVALPHA_ADDCOLOR
        case 16u: { return (1.0 - a1) * a2 + a1.a; }       // MODULATEINVCOLOR_ADDALPHA
        case 17u: {                                        // DOTPRODUCT3
            return vec4f(dot((a1.rgb - 0.5) * 2.0, (a2.rgb - 0.5) * 2.0));
        }
        default: { return a2; }                            // OFF
    }
}

// The MultiTexture's stages in order, each sampled through its own coordinate set and transform. `diffuse` is
// the material's colour (with vertex colours), Arg2 of the first stage; the result takes its place.
// Gradients come from the caller (uniform control flow), so the samples may sit in this loop.
fn multi_texture(sets: array<vec3f, 4>, dsx: array<vec3f, 4>, dsy: array<vec3f, 4>, set_count: u32,
                 diffuse: vec4f, specular: vec3f) -> vec4f {
    var current = diffuse;
    let factor = stages.factor;
    for (var i = 0u; i < min(stages.count.x, 8u); i++) {
        let info = stages.info[i];
        if info.x == 18u { continue; }  // OFF
        let k = min(i, set_count - 1u);
        let m = stages.matrix[i];
        var st = (m * vec4f(sets[k], 1.0)).xy;
        let gx = (m * vec4f(dsx[k], 0.0)).xy;
        let gy = (m * vec4f(dsy[k], 0.0)).xy;
        if (info.z & 32u) == 0u { st.x = clamp(st.x, 0.0, 1.0); }
        if (info.z & 64u) == 0u { st.y = clamp(st.y, 0.0, 1.0); }
        // Mirrored every other time: 0..2 runs up the picture and down again.
        if (info.z & 256u) != 0u { st.x = 1.0 - abs(st.x - 2.0 * floor(st.x * 0.5) - 1.0); }
        if (info.z & 512u) != 0u { st.y = 1.0 - abs(st.y - 2.0 * floor(st.y * 0.5) - 1.0); }
        if (info.z & 128u) != 0u {
            // Sharp texels: sample each texel's centre (the stages share one smooth sampler).
            let size = vec2f(textureDimensions(t_multi));
            st = (floor(st * size) + 0.5) / size;
        }
        // X3D's t runs up the image.
        var a1 = textureSampleGrad(t_multi, s_material, vec2f(st.x, 1.0 - st.y), i32(i),
                                   vec2f(gx.x, -gx.y), vec2f(gy.x, -gy.y));
        if (info.z & 4u) != 0u { a1 = vec4f(a1.a); }
        if (info.z & 2u) != 0u { a1 = vec4f(1.0 - a1.rgb, a1.a); }
        var a2 = current;
        if (info.z & 1u) != 0u { a2 = factor; }
        if (info.z & 8u) != 0u { a2 = diffuse; }
        if (info.z & 16u) != 0u { a2 = vec4f(specular, 1.0); }
        let rgb = combine(info.x, a1, a2, factor, diffuse.a);
        var alpha = combine(info.y, a1, a2, factor, diffuse.a).a;
        if info.x == 17u { alpha = a2.a; }
        current = clamp(vec4f(rgb.rgb, alpha), vec4f(0.0), vec4f(1.0));
    }
    return current;
}

fn perturb_normal(n: vec3f, dp_dx: vec3f, dp_dy: vec3f, duv_dx: vec2f, duv_dy: vec2f, sampled: vec3f, scale: f32) -> vec3f {
    let dp2perp = cross(dp_dy, n);
    let dp1perp = cross(n, dp_dx);
    let t = dp2perp * duv_dx.x + dp1perp * duv_dy.x;
    let b = dp2perp * duv_dx.y + dp1perp * duv_dy.y;
    let len = max(dot(t, t), dot(b, b));
    if len < 1e-20 { return n; }  // degenerate uv: keep the geometric normal
    let inv = inverseSqrt(len);
    let m = (sampled * 2.0 - 1.0) * vec3f(scale, scale, 1.0);
    return normalize(mat3x3f(t * inv, b * inv, n) * m);
}

// Debug views (keys 1–7 in the viewer, `--view` on the command line).
const VIEW_LIT: u32 = 0u;
const VIEW_NORMALS: u32 = 1u;
const VIEW_DEPTH: u32 = 2u;
const VIEW_BASE_COLOR: u32 = 3u;
const VIEW_LIGHTING_ONLY: u32 = 4u;
const VIEW_FACING: u32 = 5u;
const VIEW_UV: u32 = 6u;
const VIEW_OBJECT_ID: u32 = 7u;
const VIEW_DEPTH_METRIC: u32 = 8u;
const VIEW_NORMAL_PACKED: u32 = 9u;

// AOVs: a 24-bit value as opaque RGB bytes (untouched by blending at alpha 1, by sRGB or by post).
fn rgb24(q: u32) -> vec4f {
    return vec4f(f32(q & 255u), f32((q >> 8u) & 255u), f32((q >> 16u) & 255u), 255.0) / 255.0;
}

// Octahedral unit-vector encoding to [0, 1]^2 (Cigolle et al. 2014).
fn oct_encode(n: vec3f) -> vec2f {
    var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if n.z < 0.0 {
        p = (vec2f(1.0) - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
    }
    return p * 0.5 + 0.5;
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    return shade(in, front);
}

// Weighted-blended order-independent transparency (oit.rs): instead of blending over what is
// behind, add colour × coverage × weight into one target and multiply (1 − coverage) into another;
// a full-screen pass then lays the weighted average over the opaque picture.
struct OitOut {
    @location(0) accum: vec4f,
    @location(1) reveal: vec4f,
}

@fragment
fn fs_oit(in: VsOut, @builtin(front_facing) front: bool) -> OitOut {
    let c = shade(in, front);
    let a = clamp(c.a, 0.0, 1.0);
    // McGuire & Bavoil 2013, equation 7: nearer layers count for more.
    let z = max(in.view_depth, 0.0);
    let w = a * clamp(10.0 / (1e-5 + pow(z / 5.0, 2.0) + pow(z / 200.0, 6.0)), 1e-2, 3e3);
    var out: OitOut;
    out.accum = vec4f(c.rgb * a, a) * w;
    out.reveal = vec4f(a);
    return out;
}

// Everything a fragment of a shape shows: textures, lighting, projectors, clipping, fog, debug views.
// Two values in 0..1 packed by DrawUniform::new as q(a) + 1024·q(b), q(x) = round(1023·x).
fn unpack10(v: f32) -> vec2f {
    let q = u32(v + 0.5);
    return vec2f(f32(q & 1023u), f32(q >> 10u)) / 1023.0;
}

fn shade(in: VsOut, front: bool) -> vec4f {
    draw = draws[in.inst];
    // TwoSidedMaterial with separateBackColor: a face seen from behind is lit with the back fields.
    if draw.flags.z == 2u && !front {
        let d0 = unpack10(draw.sheen.x);
        let d1 = unpack10(draw.sheen.y);
        let e0 = unpack10(draw.sheen.z);
        let e1 = unpack10(draw.sheen.w);
        let s0 = unpack10(draw.line.z);
        let s1 = unpack10(draw.line.w);
        draw.diffuse = vec4f(d0, d1.x, d1.y);
        draw.emissive = vec4f(e0, e1.x, e1.y);
        draw.specular = vec4f(s0, s1.x, s1.y);
    }
    // Texture sampling and derivatives must happen in *uniform control flow*
    // (every pixel of a 2×2 quad together), so do them all first, before
    // any branch that depends on per-pixel values.
    let uv = vec2f(in.uv.x, 1.0 - in.uv.y);  // X3D's t runs up the image; texel rows run down
    // A 3D texture's texels go bottom-up like X3D's t, so (s, t, r) samples it unflipped.
    let tex_volume = textureSample(t_volume, s_material, vec3f(in.uv, in.uv_r));
    let tex_base = select(textureSample(t_base, s_material, uv), tex_volume, (draw.flags.w & TEX_VOLUME) != 0u);
    let tex_normal = textureSample(t_normal, s_material, uv).rgb;
    let tex_mr = textureSample(t_metal_rough, s_material, uv);
    let tex_occlusion = textureSample(t_occlusion, s_material, uv).r;
    let tex_emissive = textureSample(t_emissive, s_material, uv).rgb;
    let dp_dx = dpdx(in.world_pos);
    let dp_dy = dpdy(in.world_pos);
    let duv_dx = dpdx(in.uv);
    let duv_dy = dpdy(in.uv);
    // MultiTexture: every coordinate set and its screen gradients (taken here, in uniform control flow).
    let sets = array(vec3f(in.uv, in.uv_r), in.uv1, in.uv2, in.uv3);
    let dsx = array(dpdx(sets[0]), dpdx(in.uv1), dpdx(in.uv2), dpdx(in.uv3));
    let dsy = array(dpdy(sets[0]), dpdy(in.uv1), dpdy(in.uv2), dpdy(in.uv3));
    let set_count = ((draw.flags.y >> 24u) & 3u) + 1u;
    // The cube map along the view ray bounced off the surface (the geometric normal, facing the eye).
    let n_geo = select(vec3f(0.0, 0.0, 1.0), normalize(in.normal), dot(in.normal, in.normal) > 1e-12);
    let r_dir = reflect(normalize(in.world_pos - eye_pos()), select(-n_geo, n_geo, front));
    let tex_reflect = textureSample(t_reflection, s_material, r_dir).rgb;

    let linear_mode = frame.params.z == 1u;
    let unlit = (draw.flags.x & 1u) == 1u;
    let vertex_colors = (draw.flags.y & 1u) == 1u;
    let physical = draw.flags.z == 1u;
    let bits = draw.flags.w;

    // Two-sided lighting: a back face uses the flipped normal.
    var n = in.normal;
    if dot(n, n) < 1e-12 { n = vec3f(0.0, 0.0, 1.0); }  // lines and points have none
    n = normalize(n);
    if !front { n = -n; }
    if (bits & TEX_NORMAL) != 0u && !unlit {
        let scale = select(1.0, draw.pbr.w, physical);
        let t = in.tangent.xyz - n * dot(n, in.tangent.xyz);
        if dot(t, t) > 1e-12 {
            // X3D 4.1 Tangent: the frame the normal map was made in (b = n × t, signed by w).
            let tn = normalize(t);
            let b = cross(n, tn) * select(1.0, -1.0, in.tangent.w < 0.0) * select(-1.0, 1.0, front);
            let m = (tex_normal * 2.0 - 1.0) * vec3f(scale, scale, 1.0);
            n = normalize(mat3x3f(tn, b, n) * m);
        } else {
            n = perturb_normal(n, dp_dx, dp_dy, duv_dx, duv_dy, tex_normal, scale);
        }
    }

    var alpha = draw.diffuse.a;
    var rgb: vec3f;
    var base_shown: vec3f;
    if physical && !unlit {
        // PhysicalMaterial colours are linear (X3D 4: LINEAR_WHEN_PHYSICAL_MATERIAL);
        // its textures are ordinary sRGB images.
        var base = draw.diffuse.rgb;
        if vertex_colors { base *= in.color.rgb; alpha *= in.color.a; }
        if (bits & TEX_BASE) != 0u { base *= srgb_to_linear(tex_base.rgb); alpha *= tex_base.a; }
        if (bits & TEX_MULTI) != 0u {
            let r = multi_texture(sets, dsx, dsy, set_count, vec4f(linear_to_srgb(base), alpha),
                                  linear_to_srgb(draw.specular.rgb));
            base = srgb_to_linear(r.rgb);
            alpha = r.a;
        }
        if (bits & TEX_REFLECTION) != 0u {
            let r = srgb_to_linear(tex_reflect);
            base = select(base * r, base + r, (bits & TEX_REFLECT_ADD) != 0u);
        }
        var metallic = draw.pbr.x;
        var roughness = draw.pbr.y;
        if (bits & TEX_METAL_ROUGH) != 0u { roughness *= tex_mr.g; metallic *= tex_mr.b; }
        var ao = 1.0;
        if (bits & TEX_OCCLUSION) != 0u { ao = mix(1.0, tex_occlusion, draw.pbr.z); }
        var emissive = draw.emissive.rgb;
        if (bits & TEX_EMISSIVE) != 0u { emissive *= srgb_to_linear(tex_emissive); }
        let exposure = frame.camera_pos.w;
        rgb = linear_to_srgb(shade_pbr(in.world_pos, n, base, metallic, roughness, ao, emissive) * exposure);
        base_shown = linear_to_srgb(base);
    } else {
        // X3D: a Color node *replaces* the diffuse colour (or the emissive one when unlit).
        var base = draw.diffuse.rgb;
        var emissive = draw.emissive.rgb;
        if vertex_colors {
            base = in.color.rgb;
            if unlit { emissive = in.color.rgb; }
            alpha *= in.color.a;
        }
        if (bits & TEX_BASE) != 0u {
            base *= tex_base.rgb;
            if unlit { emissive *= tex_base.rgb; }
            alpha *= tex_base.a;
        }
        if (bits & TEX_MULTI) != 0u {
            let r = multi_texture(sets, dsx, dsy, set_count, vec4f(select(base, emissive, unlit), alpha),
                                  draw.specular.rgb);
            base = r.rgb;
            if unlit { emissive = r.rgb; }
            alpha = r.a;
        }
        if (bits & TEX_REFLECTION) != 0u {
            let add = (bits & TEX_REFLECT_ADD) != 0u;
            base = min(select(base * tex_reflect, base + tex_reflect, add), vec3f(1.0));
            if unlit { emissive = min(select(emissive * tex_reflect, emissive + tex_reflect, add), vec3f(1.0)); }
        }
        if (bits & TEX_EMISSIVE) != 0u { emissive *= tex_emissive; }
        var specular = draw.specular.rgb;
        if unlit {
            rgb = emissive;
        } else if linear_mode {
            rgb = linear_to_srgb(shade_classic(in.world_pos, n, srgb_to_linear(base), srgb_to_linear(emissive),
                                               srgb_to_linear(specular), true));
        } else {
            rgb = shade_classic(in.world_pos, n, base, emissive, specular, false);
        }
        base_shown = select(base, emissive, unlit);
    }

    // TextureProjectors tint what they reach (display values, as `rgb` is here).
    rgb *= projected(in.world_pos, n);

    // FillProperties (19775-1 12.4.3): hatch lines in screen space, over the fill or instead of it.
    // light_mask.w bits 8–10: the style (0 none), bit 11: not filled, bits 12–29: the hatch colour (6-6-6).
    let fill = draw.light_mask.w >> 8u;
    if fill != 0u {
        let style = fill & 7u;
        let gap = 8.0 * max(frame.viewport.z, 1.0);
        let p = in.clip.xy / gap;
        // Distance (in gaps) to the nearest line of a family, for each family a style can use.
        let near = vec4f(
            abs(fract(p.y + 0.5) - 0.5),               // horizontal
            abs(fract(p.x + 0.5) - 0.5),               // vertical
            abs(fract((p.x + p.y) * 0.7071 + 0.5) - 0.5), // positive slope (y runs down the screen)
            abs(fract((p.x - p.y) * 0.7071 + 0.5) - 0.5), // negative slope
        );
        let w = 0.75 / gap;  // a line 1.5 px wide
        var on = false;
        switch style {
            case 1u: { on = near.x < w; }
            case 2u: { on = near.y < w; }
            case 3u: { on = near.z < w; }
            case 4u: { on = near.w < w; }
            case 5u: { on = near.x < w || near.y < w; }
            case 6u: { on = near.z < w || near.w < w; }
            default: {}
        }
        if on {
            let c = fill >> 4u;
            rgb = vec3f(f32(c & 63u), f32((c >> 6u) & 63u), f32((c >> 12u) & 63u)) / 63.0;
        } else if (fill & 8u) != 0u {
            discard;
        }
    }

    // A layer is drawn only inside its Viewport.
    if draw.light_mask.z != 0u {
        let r = layer_cam().rect;
        let ndc = vec2f(in.clip.x / frame.viewport.x * 2.0 - 1.0, 1.0 - in.clip.y / frame.viewport.y * 2.0);
        if any(ndc < r.xy) || any(ndc > r.zw) { discard; }
    }

    // ClipPlanes (19775-1 11.4.1): what lies on a plane's negative side is not drawn.
    let clips = draw.light_mask.y;
    if clips != 0u {
        for (var i = 0u; i < 8u; i++) {
            if ((clips >> i) & 1u) == 1u && dot(frame.clip_planes[i], vec4f(in.world_pos, 1.0)) < 0.0 { discard; }
        }
    }

    // Fog (19775-1 24.2.1): toward the fog colour with the distance from the eye.
    // Each layer has its own (layer 0's is the scene's); a LocalFog replaces it for what it holds.
    var fog = layer_cam().fog;
    var fog_color = layer_cam().fog_color.rgb;
    let local_fog = u32(draw.khr.w + 0.5);
    if local_fog > 0u && local_fog <= 4u {
        fog = frame.local_fogs[2u * local_fog - 2u];
        fog_color = frame.local_fogs[2u * local_fog - 1u].rgb;
    }
    if fog.x > 0.5 {
        let d = length(in.world_pos - eye_pos());
        var f = clamp((fog.y - d) / fog.y, 0.0, 1.0);
        if fog.x > 1.5 { f = select(exp(-d / (fog.y - d)), 0.0, d >= fog.y); }
        // FogCoordinate: the vertex's own depth (0 clear … 1 all fog) in place of the distance.
        if (draw.flags.y & 2u) != 0u { f = clamp(1.0 - in.fog_depth, 0.0, 1.0); }
        rgb = mix(fog_color, rgb, f);
    }

    // X3D 4 Appearance.alphaMode: OPAQUE ignores alpha; MASK keeps the fragment, opaque, only where
    // alpha reaches alphaCutoff (glTF's alpha test); AUTO and BLEND keep it as it is.
    let alpha_mode = (draw.flags.x >> 8u) & 3u;
    if alpha_mode == 1u {
        alpha = 1.0;
    } else if alpha_mode == 2u {
        if alpha < f32((draw.flags.x >> 16u) & 255u) / 255.0 { discard; }
        alpha = 1.0;
    }

    switch frame.params.y {
        case VIEW_NORMALS: { rgb = n * 0.5 + 0.5; }
        case VIEW_DEPTH: {
            let t = (in.view_depth - frame.near_far.z) / (frame.near_far.w - frame.near_far.z);
            rgb = vec3f(1.0 - clamp(t, 0.0, 1.0));
        }
        case VIEW_BASE_COLOR: { rgb = base_shown; }
        case VIEW_LIGHTING_ONLY: {
            rgb = select(shade_classic(in.world_pos, n, vec3f(0.8), vec3f(0.0), vec3f(0.0), false), vec3f(1.0), unlit);
        }
        case VIEW_FACING: { rgb = select(vec3f(0.9, 0.2, 0.2), vec3f(0.2, 0.8, 0.3), front); }
        case VIEW_UV: { rgb = vec3f(fract(in.uv), 0.0); }
        case VIEW_OBJECT_ID: {
            // S7 perception: the label as 24-bit RGB, opaque, untouched by sRGB or post. Mostly-clear
            // pixels (a transparency-1 proxy, an alpha cut-out) are nobody's.
            if alpha < 0.5 { discard; }
            let id = u32(draw.line.y);
            return vec4f(f32(id & 255u), f32((id >> 8u) & 255u), f32((id >> 16u) & 255u), 255.0) / 255.0;
        }
        case VIEW_DEPTH_METRIC: {
            // Planar view depth, the same value the depth test used, as depth / far in 24-bit fixed point.
            if alpha < 0.5 { discard; }
            let t = clamp(in.view_depth / frame.near_far.y, 0.0, 1.0);
            return rgb24(max(u32(round(t * 16777215.0)), 1u));
        }
        case VIEW_NORMAL_PACKED: {
            if alpha < 0.5 { discard; }
            let e = oct_encode(normalize(n));
            let q = vec2u(round(clamp(e, vec2f(0.0), vec2f(1.0)) * 4095.0));
            return rgb24(q.x | (q.y << 12u));
        }
        default: {}
    }

    // An sRGB target encodes on write, so hand it linear values.
    if (frame.params.w & 1u) != 0u { rgb = srgb_to_linear(rgb); }
    return vec4f(rgb, alpha);
}
