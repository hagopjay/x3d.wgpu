// (points_common.wgsl comes first.)
@group(0) @binding(0) var<uniform> c: Cloud;
// xyz: the point; w: its colour, RGBA8 bits.
@group(0) @binding(1) var<storage, read> points: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> visible: array<u32>;
@group(0) @binding(3) var<storage, read_write> args: Args;

@compute @workgroup_size(256)
fn cull(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
    let i = id.x + id.y * groups.x * 256u;
    if i >= u32(c.lod.z) {
        return;
    }
    let world = c.model * vec4f(points[i].xyz, 1.0);
    let clip = c.view_proj * world;
    // A little slack so points whose centre is just outside still draw their edge.
    let slack = clip.w * 1.02 + 0.01;
    if clip.w <= 0.0 || abs(clip.x) > slack || abs(clip.y) > slack || clip.z < 0.0 || clip.z > clip.w {
        return;
    }
    let d = distance(world.xyz, c.eye.xyz);
    if hash(i) > keep(c, d) {
        return;
    }
    visible[atomicAdd(&args.instance_count, 1u)] = i;
}

