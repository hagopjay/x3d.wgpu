//! The interpolators that blend smoothly instead of linearly: SplinePositionInterpolator(2D),
//! SplineScalarInterpolator (Hermite splines), SquadOrientationInterpolator (spherical quadrangles), and the
//! EaseInEaseOut fraction shaper (19775-1 19.4).
//!
//! 🎨 **Hermite splines.** Between two keys the value follows a cubic that leaves key *i* with velocity
//! `T0ᵢ` and arrives at key *i+1* with velocity `T1ᵢ₊₁`. By default the velocity at a key is half the
//! difference of its neighbours (Catmull-Rom), stretched for uneven key spacing; the ends of an open spline
//! stop (velocity 0), a `closed` one wraps. `keyVelocity` sets the velocities instead (two values: only the
//! ends), and `normalizeVelocity` scales each to the length of the whole path.

use glam::{Quat, Vec3, Vec4};

use crate::runtime::bracket;

/// The values of a spline interpolator, up to 3 components (scalar and 2D use the first ones).
#[derive(Debug, Clone, PartialEq)]
pub struct Spline {
    pub key: Vec<f32>,
    pub values: Vec<Vec4>,
    /// Per key: the outgoing and incoming tangent, already scaled for the key spacing.
    out: Vec<Vec4>,
    inc: Vec<Vec4>,
    /// How many components the output has (1, 2 or 3).
    pub dims: u8,
    /// The fields it was built from (key, keyValue, keyVelocity, closed, normalizeVelocity), so an
    /// event to one of them rebuilds it (19.4.x: they are inputOutput).
    source: (Vec<f32>, Vec<Vec4>, Vec<Vec4>, bool, bool),
}

impl Spline {
    /// Take an event to `key`, `keyValue` or `keyVelocity` (values as 4-vectors) and rebuild.
    pub fn edit(&mut self, field: &str, key: Option<Vec<f32>>, values: Option<Vec<Vec4>>) -> bool {
        let (mut k, mut v, mut vel, closed, normalize) = self.source.clone();
        match (field, key, values) {
            ("key", Some(x), _) => k = x,
            ("keyValue", _, Some(x)) => v = x,
            ("keyVelocity", _, Some(x)) => vel = x,
            _ => return false,
        }
        *self = Spline::new(&k, &v, &vel, closed, normalize, self.dims);
        true
    }

    /// Whether it has no keys (it then sends nothing, 19.3.1).
    pub fn is_empty(&self) -> bool {
        self.key.is_empty()
    }

    pub fn new(key: &[f32], values: &[Vec4], velocity: &[Vec4], closed: bool, normalize: bool, dims: u8) -> Self {
        let source = (key.to_vec(), values.to_vec(), velocity.to_vec(), closed, normalize);
        let n = key.len().min(values.len());
        let (key, values) = (key[..n].to_vec(), values[..n].to_vec());
        // X3D: `closed` only counts when the first and last values agree.
        let closed = closed && n > 2 && (values[0] - values[n - 1]).length() < 1e-6;
        let mut t: Vec<Vec4> = (0..n)
            .map(|i| {
                if n < 2 {
                    Vec4::ZERO
                } else if i > 0 && i < n - 1 {
                    (values[i + 1] - values[i - 1]) * 0.5
                } else if closed {
                    (values[1] - values[n - 2]) * 0.5
                } else {
                    Vec4::ZERO
                }
            })
            .collect();
        if velocity.len() == n {
            t = velocity.to_vec();
        } else if velocity.len() == 2 && n >= 2 && !closed {
            (t[0], t[n - 1]) = (velocity[0], velocity[1]);
        }
        if normalize && !velocity.is_empty() {
            let d: f32 = values.windows(2).map(|w| (w[1] - w[0]).length()).sum();
            for v in &mut t {
                let len = v.length();
                if len > 0.0 {
                    *v *= d / len;
                }
            }
        }
        // Spacing factors: the velocity at key i, per unit of segment parameter, for the segment after it
        // (out) and the one before it (inc).
        let interval = |a: usize, b: usize| key[b] - key[a];
        let span = |i: usize| -> Option<(f32, f32)> {
            match (i.checked_sub(1), (i + 1 < n).then_some(i + 1)) {
                (Some(p), Some(q)) => Some((interval(i, q), interval(p, q))),
                (None, Some(q)) if closed => Some((interval(i, q), interval(i, q) + interval(n - 2, n - 1))),
                (Some(p), None) if closed => Some((interval(0, 1), interval(0, 1) + interval(p, i))),
                _ => None,
            }
        };
        let mut out = t.clone();
        let mut inc = t.clone();
        for i in 0..n {
            if let Some((after, total)) = span(i) {
                if total > 0.0 {
                    let before = total - after;
                    out[i] = t[i] * (2.0 * after / total);
                    inc[i] = t[i] * (2.0 * before / total);
                }
            }
        }
        Self { key, values, out, inc, dims, source }
    }

    pub fn at(&self, f: f32) -> Option<Vec4> {
        let (lo, hi, s) = bracket(&self.key, f);
        let (a, b) = (*self.values.get(lo)?, *self.values.get(hi)?);
        if lo == hi {
            return Some(a);
        }
        let (s2, s3) = (s * s, s * s * s);
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = s3 - 2.0 * s2 + s;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = s3 - s2;
        Some(a * h00 + self.out[lo] * h10 + b * h01 + self.inc[hi] * h11)
    }
}

fn log(q: Quat) -> Vec3 {
    let q = if q.w < 0.0 { -q } else { q };
    let v = Vec3::new(q.x, q.y, q.z);
    let s = v.length();
    if s < 1e-7 { Vec3::ZERO } else { v * (s.atan2(q.w) / s) }
}

fn exp(v: Vec3) -> Quat {
    let a = v.length();
    if a < 1e-7 {
        return Quat::IDENTITY;
    }
    let (s, c) = a.sin_cos();
    let u = v * (s / a);
    Quat::from_xyzw(u.x, u.y, u.z, c)
}

/// SquadOrientationInterpolator: the quadrangle points between keys, then nested slerps.
#[derive(Debug, Clone, PartialEq)]
pub struct Squad {
    pub key: Vec<f32>,
    pub values: Vec<Quat>,
    inner: Vec<Quat>,
}

impl Squad {
    pub fn new(key: &[f32], values: &[Quat]) -> Self {
        let n = key.len().min(values.len());
        let mut values = values[..n].iter().map(|q| q.normalize()).collect::<Vec<_>>();
        // Keep neighbours on the same side of the 4D sphere, so each step takes the short way.
        for i in 1..n {
            if values[i].dot(values[i - 1]) < 0.0 {
                values[i] = -values[i];
            }
        }
        let inner = (0..n)
            .map(|i| {
                if i == 0 || i + 1 >= n {
                    return values[i];
                }
                let q = values[i];
                let inv = q.inverse();
                let l = log(inv * values[i + 1]) + log(inv * values[i - 1]);
                (q * exp(-l * 0.25)).normalize()
            })
            .collect();
        Self { key: key[..n].to_vec(), values, inner }
    }

    pub fn at(&self, f: f32) -> Option<Quat> {
        let (lo, hi, h) = bracket(&self.key, f);
        let (a, b) = (*self.values.get(lo)?, *self.values.get(hi)?);
        let (sa, sb) = (self.inner[lo], self.inner[hi]);
        Some(a.slerp(b, h).slerp(sa.slerp(sb, h), 2.0 * h * (1.0 - h)).normalize())
    }
}

/// EaseInEaseOut: reshape a fraction so it starts and stops gently. `ease[i]` = (easeIn, easeOut) at key i.
pub fn ease(key: &[f32], ease: &[glam::Vec2], f: f32) -> f32 {
    let (lo, hi, u) = bracket(key, f);
    if key.is_empty() {
        return f;
    }
    if lo == hi {
        return key[lo];
    }
    let mut eo = ease.get(lo).map_or(0.0, |e| e.y).max(0.0);
    let mut ei = ease.get(hi).map_or(0.0, |e| e.x).max(0.0);
    let sum = eo + ei;
    if sum > 1.0 {
        (eo, ei) = (eo / sum, ei / sum);
    }
    let t = 1.0 / (2.0 - eo - ei);
    let eased = if u < eo {
        t / eo * u * u
    } else if u <= 1.0 - ei {
        t * (2.0 * u - eo)
    } else {
        1.0 - t * (1.0 - u) * (1.0 - u) / ei
    };
    key[lo] + (key[hi] - key[lo]) * eased
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;

    fn v(x: f32) -> Vec4 {
        Vec4::new(x, 0.0, 0.0, 0.0)
    }

    #[test]
    fn a_spline_passes_through_its_keys_smoothly() {
        let s = Spline::new(&[0.0, 0.5, 1.0], &[v(0.0), v(1.0), v(0.0)], &[], false, false, 1);
        for (f, want) in [(0.0, 0.0), (0.5, 1.0), (1.0, 0.0)] {
            assert!((s.at(f).unwrap().x - want).abs() < 1e-6);
        }
        // Open ends stop: the slope near 0 is flat; it overshoots nothing in the middle.
        assert!(s.at(0.01).unwrap().x < 0.002);
        let peak = (0..=100).map(|k| s.at(k as f32 / 100.0).unwrap().x).fold(0.0, f32::max);
        assert!((peak - 1.0).abs() < 1e-6);
    }

    #[test]
    fn evenly_spaced_lines_stay_lines() {
        let s = Spline::new(&[0.0, 1.0, 2.0, 3.0], &[v(0.0), v(1.0), v(2.0), v(3.0)], &[], false, false, 1);
        // Inner keys keep the line's slope (Catmull-Rom); halfway between 1 and 2 is 1.5.
        assert!((s.at(1.5).unwrap().x - 1.5).abs() < 1e-6);
    }

    #[test]
    fn closed_splines_wrap_and_velocities_override() {
        let pts = [v(0.0), v(1.0), v(0.0), v(-1.0), v(0.0)];
        let key = vec![0.0, 0.25, 0.5, 0.75, 1.0];
        let s = Spline::new(&key, &pts, &[], true, false, 1);
        assert!(s.at(0.02).unwrap().x > 0.05, "a closed spline does not stop at the seam");
        let fast = Spline::new(&key, &pts, &[v(10.0), v(10.0)], false, false, 1);
        assert!(fast.at(0.02).unwrap().x > s.at(0.02).unwrap().x, "end velocity 10");
    }

    #[test]
    fn squad_hits_its_keys_and_stays_unit() {
        let qs =
            vec![Quat::IDENTITY, Quat::from_rotation_y(1.0), Quat::from_rotation_x(1.0), Quat::from_rotation_z(0.5)];
        let s = Squad::new(&[0.0, 0.3, 0.6, 1.0], &qs);
        for (f, q) in [0.0, 0.3, 0.6, 1.0].into_iter().zip(&qs) {
            assert!(s.at(f).unwrap().dot(*q).abs() > 1.0 - 1e-5);
        }
        for k in 0..=20 {
            assert!((s.at(k as f32 / 20.0).unwrap().length() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn ease_in_ease_out() {
        let key = [0.0, 1.0];
        let e = [Vec2::new(0.0, 0.5), Vec2::new(0.5, 0.0)];
        assert_eq!(ease(&key, &e, 0.0), 0.0);
        assert!((ease(&key, &e, 1.0) - 1.0).abs() < 1e-6);
        assert!((ease(&key, &e, 0.5) - 0.5).abs() < 1e-6, "symmetric");
        assert!(ease(&key, &e, 0.1) < 0.1, "starts slow");
        assert!(ease(&key, &e, 0.9) > 0.9, "ends slow");
        assert_eq!(ease(&key, &[], 0.3), 0.3, "no easing: unchanged");
    }
}
