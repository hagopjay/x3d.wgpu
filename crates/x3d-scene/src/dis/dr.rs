//! The nine dead-reckoning algorithms of IEEE 1278.1 (Annex E), in closed form.
//!
//! 🎨 Between Entity State PDUs (often a second or more apart) every receiver *extrapolates* each entity
//! from its last state with the algorithm the sender named, so the picture moves smoothly and the sender
//! only speaks when its own extrapolation drifts too far from the truth. The names say what is assumed:
//! orientation **F**ixed or **R**otating, rate of **P**osition only or of **V**elocity too (acceleration),
//! velocities in **W**orld or **B**ody axes.
//!
//! ```text
//!   1 Static  P = P0
//!   2 FPW     P = P0 + V t
//!   3 RPW     P = P0 + V t                         R = DR(t) R0
//!   4 RVW     P = P0 + V t + A t²/2                R = DR(t) R0
//!   5 FVW     P = P0 + V t + A t²/2
//!   6 FPB     P = P0 + R0ᵀ R1(t) Vb
//!   7 RPB     P = P0 + R0ᵀ R1(t) Vb                R = DR(t) R0
//!   8 RVB     P = P0 + R0ᵀ (R1(t) Vb + R2(t) Ab)   R = DR(t) R0
//!   9 FVB     P = P0 + R0ᵀ (R1(t) Vb + R2(t) Ab)
//! ```
//! with W the skew matrix of the body angular velocity ω and, writing x = |ω| t,
//! DR = I − sin x/|ω| W + (1 − cos x)/|ω|² W², R1 = I t + (1 − cos x)/|ω|² W + (x − sin x)/|ω|³ W² and
//! R2 = I t²/2 + (sin x − x cos x)/|ω|³ W + (x²/2 − cos x − x sin x + 1)/|ω|⁴ W². Near x = 0 the closed forms
//! lose digits to cancellation, so their power series are used instead.
//!
//! World axes are geocentric; body axes are x forward, y right, z down; R takes world coordinates to body
//! coordinates. Ported from the live DIS demo's `dis-dr.js`, which was checked against RK4 to 4e-11 m.

use glam::{DMat3, DVec3};

/// Algorithm numbers.
pub mod drm {
    pub const STATIC: u8 = 1;
    pub const FPW: u8 = 2;
    pub const RPW: u8 = 3;
    pub const RVW: u8 = 4;
    pub const FVW: u8 = 5;
    pub const FPB: u8 = 6;
    pub const RPB: u8 = 7;
    pub const RVB: u8 = 8;
    pub const FVB: u8 = 9;
}

pub fn uses_body(a: u8) -> bool {
    (6..=9).contains(&a)
}
pub fn rotates(a: u8) -> bool {
    matches!(a, 3 | 4 | 7 | 8)
}
pub fn uses_acceleration(a: u8) -> bool {
    matches!(a, 4 | 5 | 8 | 9)
}

/// A matrix from nine values in row order.
pub fn rows(a: [f64; 9]) -> DMat3 {
    DMat3::from_cols_array(&a).transpose()
}

fn skew(w: DVec3) -> DMat3 {
    rows([0.0, -w.z, w.y, w.z, 0.0, -w.x, -w.y, w.x, 0.0])
}

/// The world-to-body matrix of DIS Euler angles.
pub fn euler_to_matrix(psi: f64, theta: f64, phi: f64) -> DMat3 {
    let (sp, cp) = psi.sin_cos();
    let (st, ct) = theta.sin_cos();
    let (sf, cf) = phi.sin_cos();
    rows([
        ct * cp,
        ct * sp,
        -st,
        sf * st * cp - cf * sp,
        sf * st * sp + cf * cp,
        sf * ct,
        cf * st * cp + sf * sp,
        cf * st * sp - sf * cp,
        cf * ct,
    ])
}

/// DIS Euler angles (ψ, θ, φ) of a world-to-body matrix; at θ = ±π/2, φ is 0.
pub fn matrix_to_euler(r: DMat3) -> (f64, f64, f64) {
    let m = |i: usize, j: usize| r.col(j)[i];
    let st = (-m(0, 2)).clamp(-1.0, 1.0);
    let theta = st.asin();
    if st.abs() > 1.0 - 1e-12 {
        return (f64::atan2(-m(1, 0), m(1, 1)), theta, 0.0);
    }
    (f64::atan2(m(0, 1), m(0, 0)), theta, f64::atan2(m(1, 2), m(2, 2)))
}

const SERIES_BELOW: f64 = 1e-3;

/// DR(t) = exp(−W t).
pub fn dr_matrix(w: DVec3, t: f64) -> DMat3 {
    let (k, k2) = (skew(w), skew(w) * skew(w));
    let n = w.length();
    let x = n * t;
    let (a, b) = if x.abs() < SERIES_BELOW {
        (t * (1.0 - x * x / 6.0), t * t * (0.5 - x * x / 24.0))
    } else {
        (x.sin() / n, (1.0 - x.cos()) / (n * n))
    };
    DMat3::IDENTITY - k * a + k2 * b
}

/// R1(t) = ∫₀ᵗ exp(W s) ds.
pub fn r1_matrix(w: DVec3, t: f64) -> DMat3 {
    let (k, k2) = (skew(w), skew(w) * skew(w));
    let n = w.length();
    let x = n * t;
    let (b, c) = if x.abs() < SERIES_BELOW {
        (t * t * (0.5 - x * x / 24.0), t * t * t * (1.0 / 6.0 - x * x / 120.0))
    } else {
        ((1.0 - x.cos()) / (n * n), (x - x.sin()) / (n * n * n))
    };
    DMat3::IDENTITY * t + k * b + k2 * c
}

/// R2(t) = ∫₀ᵗ s exp(W s) ds.
pub fn r2_matrix(w: DVec3, t: f64) -> DMat3 {
    let (k, k2) = (skew(w), skew(w) * skew(w));
    let n = w.length();
    let x = n * t;
    let (b, c) = if x.abs() < 2e-2 {
        (
            t.powi(3) * (1.0 / 3.0 - x * x / 30.0 + x.powi(4) / 840.0),
            t.powi(4) * (1.0 / 8.0 - x * x / 144.0 + x.powi(4) / 5760.0),
        )
    } else {
        ((x.sin() - x * x.cos()) / n.powi(3), (0.5 * x * x - x.cos() - x * x.sin() + 1.0) / n.powi(4))
    };
    DMat3::IDENTITY * (0.5 * t * t) + k * b + k2 * c
}

/// The state an Entity State PDU carries for dead reckoning.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct State {
    pub algorithm: u8,
    /// Geocentric metres.
    pub location: DVec3,
    /// World axes for algorithms 2–5, body axes for 6–9.
    pub velocity: DVec3,
    pub acceleration: DVec3,
    /// Body axes, radians per second.
    pub angular_velocity: DVec3,
    /// World to body.
    pub orientation: DMat3,
}

/// Where the state is `dt` seconds on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    pub location: DVec3,
    /// World to body.
    pub orientation: DMat3,
    /// World axes.
    pub velocity: DVec3,
}

/// Extrapolate `s` by `dt` seconds. Unknown algorithms (0 "other", 10 and up) hold the entity still.
pub fn extrapolate(s: &State, dt: f64) -> Pose {
    let a = s.algorithm;
    if !(drm::FPW..=drm::FVB).contains(&a) {
        return Pose { location: s.location, orientation: s.orientation, velocity: DVec3::ZERO };
    }
    let acc = uses_acceleration(a);
    let (location, velocity) = if !uses_body(a) {
        let k = if acc { 1.0 } else { 0.0 };
        (s.location + s.velocity * dt + s.acceleration * (0.5 * dt * dt * k), s.velocity + s.acceleration * (dt * k))
    } else {
        let mut d = r1_matrix(s.angular_velocity, dt) * s.velocity;
        if acc {
            d += r2_matrix(s.angular_velocity, dt) * s.acceleration;
        }
        let vb = s.velocity + if acc { s.acceleration * dt } else { DVec3::ZERO };
        let now = dr_matrix(s.angular_velocity, dt) * s.orientation;
        (s.location + s.orientation.transpose() * d, now.transpose() * vb)
    };
    let orientation = if rotates(a) { dr_matrix(s.angular_velocity, dt) * s.orientation } else { s.orientation };
    Pose { location, orientation, velocity }
}

/// The angle between two rotation matrices, from the Frobenius norm of their difference (2√2 sin(θ/2)),
/// which keeps its digits near zero where acos of the trace does not.
pub fn angle_between(a: DMat3, b: DMat3) -> f64 {
    let d = a - b;
    let s: f64 = d.to_cols_array().iter().map(|x| x * x).sum();
    2.0 * (s.sqrt() / (2.0 * std::f64::consts::SQRT_2)).min(1.0).asin()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Integrate the same motion with RK4 in 1 ms steps: the closed forms must agree.
    fn rk4(s: &State, t: f64) -> (DVec3, DMat3) {
        // state: position (world), body-to-world matrix C, body velocity / world velocity
        let h = 1e-3;
        let steps = (t / h).round() as usize;
        let body = uses_body(s.algorithm);
        let spin = rotates(s.algorithm) || body;
        let (mut p, mut c) = (s.location, s.orientation.transpose());
        let mut v = s.velocity;
        let acc = if uses_acceleration(s.algorithm) { s.acceleration } else { DVec3::ZERO };
        // For 6 and 9 the orientation is held, yet the position path turns as if it rotated (the standard's R1, R2).
        let mut path_c = c;
        for _ in 0..steps {
            let f = |c: DMat3, v: DVec3| if body { c * v } else { v };
            let k1 = f(path_c, v);
            let c2 = path_c * dr_matrix(s.angular_velocity, h / 2.0).transpose();
            let k2 = f(c2, v + acc * (h / 2.0));
            let k3 = f(c2, v + acc * (h / 2.0));
            let c4 = path_c * dr_matrix(s.angular_velocity, h).transpose();
            let k4 = f(c4, v + acc * h);
            p += (k1 + 2.0 * k2 + 2.0 * k3 + k4) * (h / 6.0);
            v += acc * h;
            if spin {
                // exact step of the rotation, so the reference is limited only by the position integration
                path_c *= dr_matrix(s.angular_velocity, h).transpose();
            }
        }
        if rotates(s.algorithm) {
            c = path_c;
        }
        (p, c.transpose())
    }

    #[test]
    fn closed_forms_match_rk4_for_every_algorithm() {
        let base = State {
            location: DVec3::new(-2_707_000.0, -4_353_000.0, 3_781_000.0),
            velocity: DVec3::new(120.0, 5.0, -3.0),
            acceleration: DVec3::new(2.0, -1.0, 0.5),
            angular_velocity: DVec3::new(0.05, -0.02, 0.2),
            orientation: euler_to_matrix(0.7, -0.2, 0.1),
            algorithm: 0,
        };
        for a in 1..=9u8 {
            let s = State { algorithm: a, ..base };
            let pose = extrapolate(&s, 5.0);
            let (p, r) = if a == drm::STATIC { (s.location, s.orientation) } else { rk4(&s, 5.0) };
            assert!(pose.location.distance(p) < 1e-6, "algorithm {a}: {} m", pose.location.distance(p));
            assert!(angle_between(pose.orientation, r) < 1e-9, "algorithm {a}");
        }
    }

    #[test]
    fn euler_angles_round_trip_and_series_agree_with_closed_forms() {
        for (psi, theta, phi) in [(0.3, -0.4, 1.2), (-2.9, 1.1, -0.2), (1.0, 0.0, 0.0)] {
            let (a, b, c) = matrix_to_euler(euler_to_matrix(psi, theta, phi));
            assert!((a - psi).abs() < 1e-12 && (b - theta).abs() < 1e-12 && (c - phi).abs() < 1e-12);
        }
        // Either side of the switch to the series, against exact values for a spin about z (DR = Rz(−t)).
        let w = DVec3::Z;
        for t in [0.999e-3, 1.001e-3, 1.999e-2, 2.001e-2, 0.5] {
            assert!(angle_between(dr_matrix(w, t), euler_to_matrix(t, 0.0, 0.0)) < 1e-14, "DR {t}");
            let x: f64 = t;
            let b = x.sin() - x * x.cos();
            let c = 0.5 * x * x - x.cos() - x * x.sin() + 1.0;
            let exact = DMat3::IDENTITY * (0.5 * t * t) + skew(w) * b + skew(w) * skew(w) * c;
            // The closed form itself loses digits at small t: compare to 1e-12 there.
            let tol = if t < 0.1 { 1e-12 } else { 1e-15 };
            assert!((r2_matrix(w, t) - exact).to_cols_array().iter().all(|d| d.abs() < tol), "R2 {t}");
        }
        assert_eq!(
            extrapolate(&State { algorithm: 0, location: DVec3::ONE, ..Default::default() }, 9.0).location,
            DVec3::ONE
        );
    }
}
