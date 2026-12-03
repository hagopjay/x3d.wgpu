// gcount.wgsl: the fast splat order: a counting sort over 65,536 depth buckets (what production web
// 3DGS viewers do). gpre.wgsl has written each visible splat's bucket (0 = farthest) to `keys` and counted
// it in `hist`; culled splats have key 0xFFFFFFFF and are left out entirely. `scan` turns the counts into
// first slots and writes the indirect draw (6 vertices x visible splats); `scatter` places each splat.
// Within one bucket (1/65,536 of the depth range) the order is not stable: a stated approximation.
@group(0) @binding(0) var<storage, read> keys: array<u32>;
@group(0) @binding(1) var<storage, read_write> order: array<u32>;
@group(0) @binding(2) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> args: array<u32>; // draw indirect: vertices, instances, 0, 0
@group(0) @binding(4) var<uniform> n: vec4u;

var<workgroup> part: array<u32, 256>;

@compute @workgroup_size(256)
fn scan(@builtin(local_invocation_id) l: vec3u) {
    let t = l.x;
    var sum = 0u;
    for (var j = 0u; j < 256u; j++) { sum += atomicLoad(&hist[t * 256u + j]); }
    part[t] = sum;
    workgroupBarrier();
    for (var off = 1u; off < 256u; off = off * 2u) {
        var v = 0u;
        if t >= off { v = part[t - off]; }
        workgroupBarrier();
        part[t] += v;
        workgroupBarrier();
    }
    var run = part[t] - sum;
    for (var j = 0u; j < 256u; j++) {
        let h = atomicLoad(&hist[t * 256u + j]);
        atomicStore(&hist[t * 256u + j], run);
        run += h;
    }
    if t == 255u {
        args[0] = 6u; args[1] = part[255]; args[2] = 0u; args[3] = 0u;
    }
}

@compute @workgroup_size(256)
fn scatter(@builtin(global_invocation_id) g: vec3u) {
    let i = g.x;
    if i >= n.x { return; }
    let k = keys[i];
    if k == 0xFFFFFFFFu { return; }
    order[atomicAdd(&hist[k], 1u)] = i;
}
