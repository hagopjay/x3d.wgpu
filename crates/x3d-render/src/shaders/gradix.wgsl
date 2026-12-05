// gradix.wgsl: a stable LSD radix sort of (key, value) u32 pairs on the GPU: 4-bit digits, 8 passes.
// Per pass: `count` (each workgroup's digit histogram over its block of 4096 keys), `scan` (one workgroup:
// exclusive prefix over the digit-major histogram, giving every (digit, block) its first output slot),
// `scatter` (each thread owns 16 consecutive keys; per-thread digit counts are scanned across the
// workgroup, so equal digits keep their order: the sort is stable, which LSD radix needs).
struct P { shift: u32, n: u32, blocks: u32, _a: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> kin: array<u32>;
@group(0) @binding(2) var<storage, read> vin: array<u32>;
@group(0) @binding(3) var<storage, read_write> kout: array<u32>;
@group(0) @binding(4) var<storage, read_write> vout: array<u32>;
@group(0) @binding(5) var<storage, read_write> hist: array<u32>;

const ITEMS: u32 = 16u;
const BLOCK: u32 = 4096u; // 256 threads x 16
var<workgroup> cnt: array<u32, 4096>; // [digit * 256 + thread]

fn digit(k: u32) -> u32 { return (k >> p.shift) & 15u; }

fn local_counts(t: u32, block: u32) {
    var c: array<u32, 16>;
    let first = block * BLOCK + t * ITEMS;
    for (var j = 0u; j < ITEMS; j++) {
        let i = first + j;
        if i < p.n { c[digit(kin[i])] += 1u; }
    }
    for (var d = 0u; d < 16u; d++) { cnt[d * 256u + t] = c[d]; }
}

@compute @workgroup_size(256)
fn count(@builtin(local_invocation_id) l: vec3u, @builtin(workgroup_id) w: vec3u) {
    let t = l.x;
    local_counts(t, w.x);
    workgroupBarrier();
    if t < 16u {
        var sum = 0u;
        for (var j = 0u; j < 256u; j++) { sum += cnt[t * 256u + j]; }
        hist[t * p.blocks + w.x] = sum;
    }
}

var<workgroup> part: array<u32, 256>;

@compute @workgroup_size(256)
fn scan(@builtin(local_invocation_id) l: vec3u) {
    let t = l.x;
    let total = 16u * p.blocks;
    let per = (total + 255u) / 256u;
    let lo = min(t * per, total);
    let hi = min(lo + per, total);
    var sum = 0u;
    for (var i = lo; i < hi; i++) { sum += hist[i]; }
    part[t] = sum;
    workgroupBarrier();
    // Hillis-Steele inclusive scan of the 256 partial sums
    for (var off = 1u; off < 256u; off = off * 2u) {
        var v = 0u;
        if t >= off { v = part[t - off]; }
        workgroupBarrier();
        part[t] += v;
        workgroupBarrier();
    }
    var run = part[t] - sum; // exclusive
    for (var i = lo; i < hi; i++) {
        let h = hist[i];
        hist[i] = run;
        run += h;
    }
}

@compute @workgroup_size(256)
fn scatter(@builtin(local_invocation_id) l: vec3u, @builtin(workgroup_id) w: vec3u) {
    let t = l.x;
    local_counts(t, w.x);
    workgroupBarrier();
    // exclusive scan across threads, all 16 digits at once (each thread owns column t)
    var mine: array<u32, 16>;
    for (var d = 0u; d < 16u; d++) { mine[d] = cnt[d * 256u + t]; }
    for (var off = 1u; off < 256u; off = off * 2u) {
        var add: array<u32, 16>;
        for (var d = 0u; d < 16u; d++) {
            if t >= off { add[d] = cnt[d * 256u + t - off]; }
        }
        workgroupBarrier();
        for (var d = 0u; d < 16u; d++) { cnt[d * 256u + t] += add[d]; }
        workgroupBarrier();
    }
    var at: array<u32, 16>;
    for (var d = 0u; d < 16u; d++) {
        at[d] = hist[d * p.blocks + w.x] + cnt[d * 256u + t] - mine[d];
    }
    let first = w.x * BLOCK + t * ITEMS;
    for (var j = 0u; j < ITEMS; j++) {
        let i = first + j;
        if i < p.n {
            let k = kin[i];
            let d = digit(k);
            kout[at[d]] = k;
            vout[at[d]] = vin[i];
            at[d] += 1u;
        }
    }
}
