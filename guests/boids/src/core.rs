// Boids, shared word for word by the Wasm guest (src/lib.rs) and the native
// reference in crates/x3d-scene/tests/wasm_script.rs, so the witness compares
// the same arithmetic compiled two ways. f32 only, fixed order, no FMA.

pub const MAX: usize = 1024;
/// Obstacles a flock can avoid (ABI v1, a second, read-only binding).
#[allow(dead_code)] // used by the guest; the native references include this file too
pub const MAX_OBST: usize = 64;

pub struct Flock {
    pub n: usize,
    pub vel: [f32; 3 * MAX],
    pub cohesion: f32,
    pub predator: [f32; 3],
    pub alarmed: bool,
}

impl Flock {
    pub const fn new() -> Self {
        Flock { n: 0, vel: [0.0; 3 * MAX], cohesion: 0.8, predator: [1.0e6, 1.0e6, 1.0e6], alarmed: false }
    }

    /// Deterministic start velocities from a seed (xorshift).
    pub fn init(&mut self, n: usize, seed: u64) {
        self.n = if n > MAX { MAX } else { n };
        let mut s = seed | 1;
        for v in self.vel.iter_mut().take(3 * self.n) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *v = ((s >> 40) as f32 / 16777216.0 - 0.5) * 0.4;
        }
    }

    /// One step over `pos` (3 floats per boid). Returns Some(new alarm state) when it changes.
    #[allow(dead_code)] // the v1 guest calls step_with; the native reference and older callers call this
    pub fn step(&mut self, pos: &mut [f32], dt: f32) -> Option<bool> {
        self.step_with(pos, &[], dt)
    }

    /// As [`Flock::step`], pushed away from `obst` (3 floats per obstacle) within 1 m.
    /// With no obstacles it does exactly what `step` did before obstacles existed.
    pub fn step_with(&mut self, pos: &mut [f32], obst: &[f32], dt: f32) -> Option<bool> {
        let n = self.n;
        let (radius2, sep2, max_speed) = (1.5f32 * 1.5, 0.35f32 * 0.35, 1.2f32);
        let mut acc = [0.0f32; 3 * MAX];
        let mut nearest = f32::MAX;
        for i in 0..n {
            let (xi, yi, zi) = (pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
            let mut c = [0.0f32; 3];
            let mut a = [0.0f32; 3];
            let mut s = [0.0f32; 3];
            let mut k = 0u32;
            for j in 0..n {
                if j == i {
                    continue;
                }
                let d = [pos[3 * j] - xi, pos[3 * j + 1] - yi, pos[3 * j + 2] - zi];
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if r2 < radius2 {
                    k += 1;
                    for q in 0..3 {
                        c[q] += d[q];
                        a[q] += self.vel[3 * j + q];
                        if r2 < sep2 {
                            s[q] -= d[q] / (r2 + 1.0e-3);
                        }
                    }
                }
            }
            let p = [self.predator[0] - xi, self.predator[1] - yi, self.predator[2] - zi];
            let pr2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
            if pr2 < nearest {
                nearest = pr2;
            }
            let mut ob = [0.0f32; 3];
            let mut o = 0;
            while o + 3 <= obst.len() {
                let e = [xi - obst[o], yi - obst[o + 1], zi - obst[o + 2]];
                let r2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
                if r2 < 1.0 {
                    for q in 0..3 {
                        ob[q] += 2.0 * e[q] / (r2 + 0.05);
                    }
                }
                o += 3;
            }
            for q in 0..3 {
                let mut f = 0.0f32;
                if k > 0 {
                    let kf = k as f32;
                    f += self.cohesion * c[q] / kf + 0.3 * (a[q] / kf - self.vel[3 * i + q]);
                }
                f += 0.05 * s[q];
                f -= 0.02 * pos[3 * i + q]; // a soft pull home keeps the flock in view
                if pr2 < 2.5 * 2.5 {
                    f -= 3.0 * p[q] / (pr2 + 0.05);
                }
                if !obst.is_empty() {
                    f += ob[q];
                }
                acc[3 * i + q] = f;
            }
        }
        for i in 0..n {
            let mut v = [0.0f32; 3];
            for q in 0..3 {
                v[q] = self.vel[3 * i + q] + acc[3 * i + q] * dt;
            }
            // A smooth speed limit without a square root (sqrt is not in core).
            let sp2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            let over = sp2 - max_speed * max_speed;
            let lim = if over > 0.0 { 1.0 / (1.0 + over) } else { 1.0 };
            for q in 0..3 {
                self.vel[3 * i + q] = v[q] * lim;
                pos[3 * i + q] += self.vel[3 * i + q] * dt;
            }
        }
        let alarm = nearest < 1.0; // within 1 m (squared)
        if alarm != self.alarmed {
            self.alarmed = alarm;
            return Some(alarm);
        }
        None
    }
}
