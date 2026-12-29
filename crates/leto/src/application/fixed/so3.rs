//! Generic `SO(3)` and `SE(3)` Lie-group exponential and logarithm maps over
//! `T: RealField`, plus generalized 3×3 matrix primitives on [`FixedMatrix`].

use super::FixedMatrix;
use crate::geometry::Vector3;
use eunomia::RealField;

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

    /// Exponential map using a half-angle quaternion.
    #[inline]
    #[must_use]
    pub fn so3_exp(omega: Vector3<T>) -> Self {
        so3_exp(omega)
    }

    /// Principal axis-angle vector. See [`so3_log`].
    #[must_use]
    pub fn so3_log(&self) -> Vector3<T> {
        so3_log(self)
    }
}

/// Rotation matrix of a finite axis-angle vector in radians.
#[inline]
#[must_use]
pub fn so3_exp<T: RealField>(omega: Vector3<T>) -> FixedMatrix<T, 3, 3> {
    crate::geometry::so3_exp(omega)
}

fn invalid<T: RealField>() -> Vector3<T> {
    Vector3::from_array([T::from_f64(f64::NAN); 3])
}

/// Principal rotation vector, or NaNs for invalid bases.
/// Use [`crate::geometry::so3_log`] for explicit validation errors.
#[must_use]
pub fn so3_log<T: RealField>(r: &FixedMatrix<T, 3, 3>) -> Vector3<T> {
    crate::geometry::so3_log(*r).unwrap_or_else(|_| invalid())
}

/// Exponential map from an angular and linear twist to rotation and translation.
/// Non-representable poses produce a NaN translation.
#[must_use]
pub fn se3_exp<T: RealField>(
    omega: Vector3<T>,
    v: Vector3<T>,
) -> (FixedMatrix<T, 3, 3>, Vector3<T>) {
    let [x, y, z] = omega.into_array();
    let [a, b, c] = v.into_array();
    match crate::geometry::se3_exp([x, y, z, a, b, c]) {
        Some(pose) => (
            pose.rotation.into_inner().to_rotation_matrix3(),
            pose.translation,
        ),
        None => (so3_exp(omega), invalid()),
    }
}

/// Principal logarithm as angular and linear twist components.
/// Invalid poses produce NaNs. Use [`crate::geometry::se3_log_columns`]
/// for an explicit failure result.
#[must_use]
pub fn se3_log<T: RealField>(r: &FixedMatrix<T, 3, 3>, t: Vector3<T>) -> (Vector3<T>, Vector3<T>) {
    let col = |j: usize| Vector3::new(r[(0, j)], r[(1, j)], r[(2, j)]);
    match crate::geometry::se3_log_columns(col(0), col(1), col(2), t) {
        Some([x, y, z, a, b, c]) => (Vector3::new(x, y, z), Vector3::new(a, b, c)),
        None => (invalid(), invalid()),
    }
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
