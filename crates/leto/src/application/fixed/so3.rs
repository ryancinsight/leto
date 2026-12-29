//! Generic `SO(3)` and `SE(3)` Lie-group exponential and logarithm maps over
//! `T: RealField`, plus generalized 3×3 matrix primitives on [`FixedMatrix`].

use super::FixedMatrix;
use crate::geometry::Vector3;
use eunomia::RealField;

#[inline]
fn mat3_identity<T: RealField>() -> FixedMatrix<T, 3, 3> {
    let (z, o) = (T::ZERO, T::ONE);
    FixedMatrix::from_rows([[o, z, z], [z, o, z], [z, z, o]])
}

impl<T: RealField> FixedMatrix<T, 3, 3> {
    /// Determinant of a 3×3 matrix.
    #[inline]
    pub fn determinant(&self) -> T {
        let a = self[(0, 0)];
        let b = self[(0, 1)];
        let c = self[(0, 2)];
        let d = self[(1, 0)];
        let e = self[(1, 1)];
        let f = self[(1, 2)];
        let g = self[(2, 0)];
        let h = self[(2, 1)];
        let i = self[(2, 2)];
        a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    }

    /// Sum of the main diagonal entries.
    #[inline]
    pub fn trace(&self) -> T {
        self[(0, 0)] + self[(1, 1)] + self[(2, 2)]
    }

    /// Outer product `a * bᵀ` of two 3-vectors.
    #[inline]
    pub fn outer_product(a: Vector3<T>, b: Vector3<T>) -> Self {
        Self::from_rows([
            [a.x * b.x, a.x * b.y, a.x * b.z],
            [a.y * b.x, a.y * b.y, a.y * b.z],
            [a.z * b.x, a.z * b.y, a.z * b.z],
        ])
    }

    /// Skew-symmetric cross-product matrix `[v]ₓ` such that `[v]ₓ u = v × u`.
    #[inline]
    pub fn cross_matrix(v: Vector3<T>) -> Self {
        let z = T::ZERO;
        Self::from_rows([[z, -v.z, v.y], [v.z, z, -v.x], [-v.y, v.x, z]])
    }

    /// Exponential map `so(3) → SO(3)` using Rodrigues' formula with a 3-term
    /// small-angle Taylor series and cancellation-free `2 sin²(θ/2) / θ²`.
    #[inline]
    #[must_use]
    pub fn so3_exp(omega: Vector3<T>) -> Self {
        so3_exp(omega)
    }

    /// Logarithm map `SO(3) → so(3)` returning the axis-angle vector.
    ///
    /// Uses `atan2(‖v‖, tr - 1)`, a 2nd-order Taylor series near `0`, and
    /// dominant-column extraction of symmetric `R + Rᵀ + (1 - tr(R)) I` near `π`.
    #[must_use]
    pub fn so3_log(&self) -> Vector3<T> {
        so3_log(self)
    }
}

/// Exponential map `so(3) → SO(3)` using Rodrigues' formula with small-angle
/// Taylor series and cancellation-free `2 sin²(θ/2) / θ²`.
#[inline]
#[must_use]
pub fn so3_exp<T: RealField>(omega: Vector3<T>) -> FixedMatrix<T, 3, 3> {
    let theta2 = omega.norm_squared();
    let k = FixedMatrix::cross_matrix(omega);
    let k2 = k * k;
    let half = T::from_f64(0.5);
    if theta2 < T::EPSILON.sqrt() {
        let theta4 = theta2 * theta2;
        let a = T::ONE - theta2 / T::from_f64(6.0) + theta4 / T::from_f64(120.0);
        let b = half - theta2 / T::from_f64(24.0) + theta4 / T::from_f64(720.0);
        return mat3_identity() + k * a + k2 * b;
    }
    let theta = theta2.sqrt();
    let s = theta.sin() / theta;
    let s2 = (theta * half).sin();
    let c = (s2 + s2) * s2 / theta2;
    mat3_identity() + k * s + k2 * c
}

/// Logarithm map `SO(3) → so(3)` returning the axis-angle rotation vector.
///
/// Uses `atan2(‖v‖, tr - 1)` for precision near both `0` and `π`.
#[must_use]
pub fn so3_log<T: RealField>(r: &FixedMatrix<T, 3, 3>) -> Vector3<T> {
    let trace = r.trace();
    let v = Vector3::new(
        r[(2, 1)] - r[(1, 2)],
        r[(0, 2)] - r[(2, 0)],
        r[(1, 0)] - r[(0, 1)],
    );
    let v_norm = v.norm();
    let theta = v_norm.atan2(trace - T::ONE);
    let half = T::from_f64(0.5);
    let small = T::EPSILON.sqrt() * T::from_f64(10.0);
    if theta < small {
        let scale = half * (T::ONE + theta * theta / T::from_f64(6.0));
        return v * scale;
    }
    if v_norm > small {
        return v * (theta / v_norm);
    }
    // Near pi: extract dominant column of symmetric M = R + Rᵀ + (1 - tr(R)) I.
    let one_minus_tr = T::ONE - trace;
    let mut best_axis = Vector3::new(T::ONE, T::ZERO, T::ZERO);
    let mut best_norm = T::ZERO;
    for i in 0..3 {
        let c0 = r[(0, i)] + r[(i, 0)] + if i == 0 { one_minus_tr } else { T::ZERO };
        let c1 = r[(1, i)] + r[(i, 1)] + if i == 1 { one_minus_tr } else { T::ZERO };
        let c2 = r[(2, i)] + r[(i, 2)] + if i == 2 { one_minus_tr } else { T::ZERO };
        let n = (c0 * c0 + c1 * c1 + c2 * c2).sqrt();
        if n > best_norm {
            best_norm = n;
            best_axis = Vector3::new(c0 / n, c1 / n, c2 / n);
        }
    }
    if v_norm > T::ZERO && best_axis.dot(v) < T::ZERO {
        best_axis = -best_axis;
    }
    best_axis * theta
}

/// Left Jacobian `J_l(ω)` of `SO(3)` used by [`se3_exp`].
#[inline]
fn so3_left_jacobian<T: RealField>(omega: Vector3<T>) -> FixedMatrix<T, 3, 3> {
    let theta2 = omega.norm_squared();
    let k = FixedMatrix::cross_matrix(omega);
    let k2 = k * k;
    let half = T::from_f64(0.5);
    if theta2 < T::EPSILON.sqrt() {
        let theta4 = theta2 * theta2;
        let b = half - theta2 / T::from_f64(24.0) + theta4 / T::from_f64(720.0);
        let c = T::from_f64(1.0 / 6.0) - theta2 / T::from_f64(120.0) + theta4 / T::from_f64(5040.0);
        return mat3_identity() + k * b + k2 * c;
    }
    let theta = theta2.sqrt();
    let s2 = (theta * half).sin();
    let b = (s2 + s2) * s2 / theta2;
    let c = (theta - theta.sin()) / (theta2 * theta);
    mat3_identity() + k * b + k2 * c
}

/// Inverse left Jacobian `J_l(ω)⁻¹` of `SO(3)` used by [`se3_log`].
#[inline]
fn so3_left_jacobian_inv<T: RealField>(omega: Vector3<T>) -> FixedMatrix<T, 3, 3> {
    let theta2 = omega.norm_squared();
    let k = FixedMatrix::cross_matrix(omega);
    let k2 = k * k;
    let half = T::from_f64(0.5);
    if theta2 < T::EPSILON.sqrt() {
        let c = T::from_f64(1.0 / 12.0) + theta2 / T::from_f64(720.0);
        return mat3_identity() - k * half + k2 * c;
    }
    let theta = theta2.sqrt();
    let half_theta = theta * half;
    let cot_half = half_theta.cos() / half_theta.sin();
    let c = (T::ONE - half_theta * cot_half) / theta2;
    mat3_identity() - k * half + k2 * c
}

/// Exponential map `se(3) → SE(3)` mapping twist `(ω, v)` to `(R, t)`.
///
/// Computes `R = exp([ω]ₓ)` and `t = J_l(ω) v`.
#[must_use]
pub fn se3_exp<T: RealField>(
    omega: Vector3<T>,
    v: Vector3<T>,
) -> (FixedMatrix<T, 3, 3>, Vector3<T>) {
    let r = so3_exp(omega);
    let t = so3_left_jacobian(omega) * v;
    (r, t)
}

/// Logarithm map `SE(3) → se(3)` mapping `(R, t)` to twist `(ω, v)`.
///
/// Computes `ω = log(R)` and `v = J_l(ω)⁻¹ t`.
#[must_use]
pub fn se3_log<T: RealField>(r: &FixedMatrix<T, 3, 3>, t: Vector3<T>) -> (Vector3<T>, Vector3<T>) {
    let omega = so3_log(r);
    let v = so3_left_jacobian_inv(omega) * t;
    (omega, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn so3_exp_log_roundtrip_f64_and_f32() {
        let axis64 = Vector3::new(0.4, -0.7, 0.5).normalize();
        for angle in [
            0.0_f64,
            1e-9,
            1e-8,
            1e-4,
            0.8,
            core::f64::consts::PI - 1e-4,
            core::f64::consts::PI,
        ] {
            let w = axis64 * angle;
            let r = so3_exp(w);
            let w2 = so3_log(&r);
            let r2 = so3_exp(w2);
            let diff = (r - r2).iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!(diff < 1e-11, "f64 angle={angle} diff={diff}");
        }

        let axis32 = Vector3::new(1.0_f32, -2.0_f32, 3.0_f32).normalize();
        for angle in [
            0.0_f32,
            1e-5,
            1e-3,
            0.6,
            core::f32::consts::PI - 1e-3,
            core::f32::consts::PI - 1e-5,
            core::f32::consts::PI,
        ] {
            let w = axis32 * angle;
            let r = so3_exp(w);
            let w2 = so3_log(&r);
            let r2 = so3_exp(w2);
            let diff = (r - r2).iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(diff < 1e-4_f32, "f32 angle={angle} diff={diff}");
        }
    }

    #[test]
    fn se3_exp_log_roundtrip() {
        for (w, v) in [
            (Vector3::new(0.0, 0.0, 0.0), Vector3::new(1.0, -2.0, 3.0)),
            (
                Vector3::new(1e-9, -2e-9, 3e-9),
                Vector3::new(-0.5, 0.25, 1.5),
            ),
            (Vector3::new(0.3, -0.5, 0.8), Vector3::new(2.0, -1.5, 0.7)),
        ] {
            let (r, t) = se3_exp(w, v);
            let (w2, v2) = se3_log(&r, t);
            assert!((w - w2).norm() < 1e-12, "w_err={}", (w - w2).norm());
            assert!((v - v2).norm() < 1e-12, "v_err={}", (v - v2).norm());
        }
    }
}
