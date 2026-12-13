// occlusion.wgsl: two-phase Hi-Z occlusion culling (see occlusion.rs).
//
//   split   after the frustum pass: phase 1 draws what is in view *and* was visible last frame.
//   seed    phase 1's depth → Hi-Z mip 0 (the farthest sample of each pixel).
//   reduce  mip L−1 → mip L: each texel keeps the farthest depth of the texels under it.
//   occlude every draw in view against the Hi-Z: phase 2 draws the visible ones phase 1 did not,
//           and the result is next frame's "visible last frame".
//
// DEPTH_TYPE and SAMPLES are replaced before compiling (texture_depth_2d / 1, or
// texture_depth_multisampled_2d / the MSAA sample count).

struct Params {
    view_proj: mat4x4f,
    hiz: vec4u,      // width, height, mip count, draw count
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> spheres: array<vec4f>;          // xyz centre, w radius (world)
@group(0) @binding(2) var<storage, read_write> args1: array<u32>;        // phase 1 DrawIndexedIndirectArgs
@group(0) @binding(3) var<storage, read_write> args2: array<u32>;        // phase 2
// Per draw: bit 0 = visible last frame, bit 1 = inside the frustum this frame.
@group(0) @binding(4) var<storage, read_write> state: array<u32>;
// Per draw, from the CPU: 1 = an opaque draw that phase 1 issues from args1.
@group(0) @binding(5) var<storage, read> phase1: array<u32>;
@group(0) @binding(6) var<storage, read_write> visible: atomic<u32>;
@group(0) @binding(7) var hiz_all: texture_2d<f32>;

@group(0) @binding(8) var depth: DEPTH_TYPE;
@group(0) @binding(9) var hiz_out: texture_storage_2d<r32float, write>;
@group(0) @binding(10) var hiz_in: texture_2d<f32>;

@compute @workgroup_size(64)
fn split(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= params.hiz.w { return; }
    let in_view = args1[i * 5u + 1u];
    let s = (state[i] & 1u) | (in_view << 1u);
    state[i] = s;
    args1[i * 5u + 1u] = in_view & s;
}

@compute @workgroup_size(8, 8)
fn seed(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(hiz_out);
    if any(id.xy >= size) { return; }
    var far = 0.0;
    for (var s = 0; s < SAMPLES; s++) {
        far = max(far, textureLoad(depth, vec2i(id.xy), s));
    }
    textureStore(hiz_out, vec2i(id.xy), vec4f(far));
}

@compute @workgroup_size(8, 8)
fn reduce(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(hiz_out);
    if any(id.xy >= size) { return; }
    let src = vec2i(textureDimensions(hiz_in)) - 1;
    // 3 × 3, not 2 × 2: an odd row or column of the level below is still covered.
    var far = 0.0;
    for (var y = 0; y < 3; y++) {
        for (var x = 0; x < 3; x++) {
            let p = min(vec2i(id.xy) * 2 + vec2i(x, y), src);
            far = max(far, textureLoad(hiz_in, p, 0).r);
        }
    }
    textureStore(hiz_out, vec2i(id.xy), vec4f(far));
}

// Is the sphere certainly behind what phase 1 drew? Its bounding box is projected; a box that
// reaches the camera plane, or anything we cannot bound, counts as visible.
fn occluded(sphere: vec4f) -> bool {
    if sphere.w <= 0.0 { return false; }
    var lo = vec3f(1e30);
    var hi = vec3f(-1e30);
    for (var k = 0u; k < 8u; k++) {
        let o = vec3f(select(-1.0, 1.0, (k & 1u) != 0u), select(-1.0, 1.0, (k & 2u) != 0u), select(-1.0, 1.0, (k & 4u) != 0u));
        let clip = params.view_proj * vec4f(sphere.xyz + o * sphere.w, 1.0);
        if clip.w <= 1e-5 { return false; }
        let ndc = clip.xyz / clip.w;
        lo = min(lo, ndc);
        hi = max(hi, ndc);
    }
    if lo.z <= 0.0 { return false; }
    let size = vec2f(params.hiz.xy);
    let a = clamp(vec2f(lo.x * 0.5 + 0.5, 0.5 - hi.y * 0.5) * size, vec2f(0.0), size - 1.0);
    let b = clamp(vec2f(hi.x * 0.5 + 0.5, 0.5 - lo.y * 0.5) * size, vec2f(0.0), size - 1.0);
    var p0 = vec2u(a);
    var p1 = vec2u(b);
    // The level where the box spans at most 4 × 4 texels.
    var level = 0u;
    let top = params.hiz.z - 1u;
    while level < top && any((p1 >> vec2u(level)) - (p0 >> vec2u(level)) > vec2u(3u)) {
        level++;
    }
    // The mip's size from the pyramid's own (not textureDimensions(t, level): `level` differs
    // between invocations, and llvmpipe answers with one invocation's level for all of them).
    let dims = max(params.hiz.xy >> vec2u(level), vec2u(1u)) - 1u;
    let q0 = min(p0 >> vec2u(level), dims);
    let q1 = min(p1 >> vec2u(level), dims);
    var far = 0.0;
    for (var y = q0.y; y <= q1.y; y++) {
        for (var x = q0.x; x <= q1.x; x++) {
            far = max(far, textureLoad(hiz_all, vec2u(x, y), level).r);
        }
    }
    return lo.z > far;
}

@compute @workgroup_size(64)
fn occlude(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= params.hiz.w { return; }
    let s = state[i];
    let in_view = (s >> 1u) & 1u;
    var vis = 0u;
    if in_view == 1u {
        if occluded(spheres[i]) {
            atomicSub(&visible, 1u);
        } else {
            vis = 1u;
        }
    }
    state[i] = vis;
    let drawn = phase1[i] & args1[i * 5u + 1u];
    args2[i * 5u + 1u] = vis & (1u - drawn);
}
