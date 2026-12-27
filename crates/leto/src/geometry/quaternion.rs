//! [`Quaternion`] and the rotation type [`UnitQuaternion`].

use super::frame::{CoordinateFrame, Unframed};
use super::{Unit, Vector3};
use aequitas::systems::si::dimensions::Dimensionless;
use aequitas::systems::si::quantities::Angle;
use core::fmt;
use core::marker::PhantomData;
use core::ops::{Add, Div, Mul, Neg, Sub};
use eunomia::{NumericElement, RealField};

/// A quaternion `w + xi + yj + zk`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)]
pub struct Quaternion<T> {
    /// Scalar (real) component.
    pub w: T,
    /// `i` component.
    pub x: T,
    /// `j` component.
    pub y: T,
    /// `k` component.
    pub z: T,
}

impl<T> Quaternion<T> {
    /// Construct from components `w + xi + yj + zk`.
    #[inline(always)]
    pub const fn new(w: T, x: T, y: T, z: T) -> Self {
        Self { w, x, y, z }
    }
}

impl<T: RealField> Quaternion<T> {
    /// The multiplicative identity `1 + 0i + 0j + 0k`.
    #[inline]
    pub fn identity() -> Self {
        let zero = <T as NumericElement>::ZERO;
        Self::new(<T as NumericElement>::ONE, zero, zero, zero)
    }

    /// Conjugate `w − xi − yj − zk`.
    #[inline]
    pub fn conjugate(self) -> Self {
        Self::new(self.w, -self.x, -self.y, -self.z)
    }

    /// Squared norm `w² + x² + y² + z²`.
    #[inline]
    pub fn norm_squared(self) -> T {
        self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z
    }

    /// Norm `√(w² + x² + y² + z²)`.
    #[inline]
    pub fn norm(self) -> T {
        self.norm_squared().sqrt()
    }

    /// Unit-norm quaternion in the same direction.
    #[inline]
    pub fn normalize(self) -> Self {
        let s = self.norm().recip();
        Self::new(self.w * s, self.x * s, self.y * s, self.z * s)
    }
}

/// Hamilton product.
impl<T: RealField> Mul for Quaternion<T> {
    type Output = Self;
    #[inline]
    fn mul(self, r: Self) -> Self {
        Self::new(
            self.w * r.w - self.x * r.x - self.y * r.y - self.z * r.z,
            self.w * r.x + self.x * r.w + self.y * r.z - self.z * r.y,
            self.w * r.y - self.x * r.z + self.y * r.w + self.z * r.x,
            self.w * r.z + self.x * r.y - self.y * r.x + self.z * r.w,
        )
    }
}

impl<T: RealField> Add for Quaternion<T> {
    type Output = Self;
    #[inline]
    fn add(self, r: Self) -> Self {
        Self::new(self.w + r.w, self.x + r.x, self.y + r.y, self.z + r.z)
    }
}

impl<T: RealField> Sub for Quaternion<T> {
    type Output = Self;
    #[inline]
    fn sub(self, r: Self) -> Self {
        Self::new(self.w - r.w, self.x - r.x, self.y - r.y, self.z - r.z)
    }
}

impl<T: RealField> Neg for Quaternion<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.w, -self.x, -self.y, -self.z)
    }
}

impl<T: RealField> Mul<T> for Quaternion<T> {
    type Output = Self;
    #[inline]
    fn mul(self, s: T) -> Self {
        Self::new(self.w * s, self.x * s, self.y * s, self.z * s)
    }
}

impl<T: RealField> Div<T> for Quaternion<T> {
    type Output = Self;
    #[inline]
    fn div(self, s: T) -> Self {
        Self::new(self.w / s, self.x / s, self.y / s, self.z / s)
    }
}

impl<T: RealField> Quaternion<T> {
    /// Inverse `q⁻¹ = conj(q) / |q|²`.
    ///
    /// Returns `None` when the quaternion is zero (cannot be inverted).
    #[inline]
    pub fn try_inverse(self) -> Option<Self> {
        let n2 = self.norm_squared();
        if n2 == T::ZERO {
            return None;
        }
        Some(self.conjugate() / n2)
    }

    /// Convert to a 4×4 row-major rotation matrix.
    ///
    /// The matrix is the rotation part of a 4×4 homogeneous transform,
    /// suitable for use with column vectors: `v' = M·v`.
    #[inline]
    pub fn to_rotation_matrix(&self) -> crate::FixedMatrix<T, 4, 4> {
        let (x2, y2, z2) = (self.x * self.x, self.y * self.y, self.z * self.z);
        let (xy, xz, yz) = (self.x * self.y, self.x * self.z, self.y * self.z);
        let (wx, wy, wz) = (self.w * self.x, self.w * self.y, self.w * self.z);
        let one = T::ONE;
        let two = one + one;
        crate::FixedMatrix::from_rows([
            [
                one - two * (y2 + z2),
                two * (xy - wz),
                two * (xz + wy),
                T::ZERO,
            ],
            [
                two * (xy + wz),
                one - two * (x2 + z2),
                two * (yz - wx),
                T::ZERO,
            ],
            [
                two * (xz - wy),
                two * (yz + wx),
                one - two * (x2 + y2),
                T::ZERO,
            ],
            [T::ZERO, T::ZERO, T::ZERO, T::ONE],
        ])
    }

    /// Convert to a 3×3 row-major rotation matrix.
    ///
    /// Suitable for use with column vectors: `v' = R·v`.
    #[inline]
    pub fn to_rotation_matrix3(&self) -> crate::FixedMatrix<T, 3, 3> {
        let (x2, y2, z2) = (self.x * self.x, self.y * self.y, self.z * self.z);
        let (xy, xz, yz) = (self.x * self.y, self.x * self.z, self.y * self.z);
        let (wx, wy, wz) = (self.w * self.x, self.w * self.y, self.w * self.z);
        let one = T::ONE;
        let two = one + one;
        crate::FixedMatrix::from_rows([
            [one - two * (y2 + z2), two * (xy - wz), two * (xz + wy)],
            [two * (xy + wz), one - two * (x2 + z2), two * (yz - wx)],
            [two * (xz - wy), two * (yz + wx), one - two * (x2 + y2)],
        ])
    }
}

/// A unit quaternion — a rotation in 3-space.
///
/// `F` is the frame the rotation was built in. It does not rotate a vector
/// from another frame. The quaternion components themselves are dimensionless.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: serde::Serialize",
        deserialize = "T: serde::Deserialize<'de> + Copy + Default"
    ))
)]
#[repr(transparent)]
pub struct UnitQuaternion<T, F = Unframed> {
    q: Quaternion<T>,
    marker: PhantomData<F>,
}

impl<T: Copy, F> Copy for UnitQuaternion<T, F> {}

impl<T: Clone, F> Clone for UnitQuaternion<T, F> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            q: self.q.clone(),
            marker: PhantomData,
        }
    }
}

impl<T: PartialEq, F> PartialEq for UnitQuaternion<T, F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.q == other.q
    }
}

impl<T: Eq, F> Eq for UnitQuaternion<T, F> {}

impl<T: fmt::Debug, F> fmt::Debug for UnitQuaternion<T, F> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("UnitQuaternion")
            .field("q", &self.q)
            .finish()
    }
}

impl<T, F> UnitQuaternion<T, F> {
    /// Wrap a quaternion asserted by the caller to be unit-norm.
    #[inline(always)]
    pub const fn new_unchecked(q: Quaternion<T>) -> Self {
        Self {
            q,
            marker: PhantomData,
        }
    }
}

impl<T: RealField, F: CoordinateFrame> UnitQuaternion<T, F> {
    /// The identity rotation.
    #[inline]
    pub fn identity() -> Self {
        Self::new_unchecked(Quaternion::identity())
    }

    /// Rotation by `angle` about a unit `axis` in frame `F`.
    ///
    /// `angle` is an aequitas [`Angle`]. The base unit is the radian, so a
    /// value built with `Angle::from_base` is the angle previously passed as
    /// a raw radian. A degree measurement uses `Angle::from_unit::<Degree>`
    /// and is reduced here, once.
    ///
    /// `q = cos(θ/2) + sin(θ/2)·(axis)`.
    #[inline]
    pub fn from_axis_angle(axis: Unit<T, 3, F>, angle: Angle<T>) -> Self {
        let half = angle.into_base() * T::from_f64(0.5);
        let s = half.sin();
        let a = axis.as_vector();
        Self::new_unchecked(Quaternion::new(
            half.cos(),
            a.data[0] * s,
            a.data[1] * s,
            a.data[2] * s,
        ))
    }

    /// The underlying quaternion.
    #[inline(always)]
    pub fn into_inner(self) -> Quaternion<T> {
        self.q
    }

    /// Inverse rotation (the conjugate, since the quaternion is unit-norm).
    #[inline]
    pub fn inverse(self) -> Self {
        Self::new_unchecked(self.q.conjugate())
    }

    /// Rotate a vector, `v' = q·v·q⁻¹`.
    ///
    /// Evaluated in the Rodrigues form `t = 2·(q.xyz × v); v + q.w·t + q.xyz × t`
    /// rather than the literal two-quaternion sandwich: ~30 flops vs ~56, on a
    /// per-vertex-transform hot path. Differentially verified against the
    /// sandwich in tests. The vector's dimension is preserved and its frame
    /// must be `F`.
    #[inline]
    pub fn transform_vector<D>(self, v: Vector3<T, D, F>) -> Vector3<T, D, F> {
        // `u` is a pure number, so every term has the dimension of `v`.
        let v = v.with_dimension::<Dimensionless>();
        let u = Vector3::from_array([self.q.x, self.q.y, self.q.z]);
        let t = u.cross(v) * T::from_f64(2.0);
        (v + t * self.q.w + u.cross(t)).with_dimension()
    }

    /// Compose two rotations (`self` applied after `rhs`).
    #[inline]
    pub fn mul_unit(self, rhs: Self) -> Self {
        Self::new_unchecked(self.q * rhs.q)
    }

    /// Interpolate rotations along the shortest spherical path.
    ///
    /// The interpolation is Shoemake's spherical linear interpolation:
    /// `sin((1-t)θ) / sin(θ) * q₀ + sin(tθ) / sin(θ) * q₁`, where `θ` is the
    /// angle between the unit quaternions. Nearly parallel endpoints use the
    /// normalized linear limit to avoid division by a small sine.
    #[inline]
    pub fn slerp(self, rhs: Self, t: T) -> Self {
        let mut end = rhs.q;
        let mut dot = self.q.w * end.w + self.q.x * end.x + self.q.y * end.y + self.q.z * end.z;
        if dot < T::ZERO {
            end = -end;
            dot = -dot;
        }
        dot = dot.clamp(-T::ONE, T::ONE);

        // The angular separation is below the square-root machine-epsilon
        // scale, so normalized linear interpolation is the stable limit of
        // the spherical formula for the active precision.
        if T::ONE - dot <= T::EPSILON.sqrt() {
            return Self::new_unchecked((self.q * (T::ONE - t) + end * t).normalize());
        }

        let theta = dot.acos();
        let sin_theta = theta.sin();
        let start_weight = ((T::ONE - t) * theta).sin() / sin_theta;
        let end_weight = (t * theta).sin() / sin_theta;
        Self::new_unchecked((self.q * start_weight + end * end_weight).normalize())
    }

    /// Convert to a 4×4 rotation matrix.
    #[inline]
    pub fn to_rotation_matrix(&self) -> crate::FixedMatrix<T, 4, 4> {
        self.q.to_rotation_matrix()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{RotationBasisError, Vector};
    use aequitas::systems::si::quantities::Angle;
    use aequitas::systems::si::units::Degree;

    #[test]
    fn quaternion_product_and_conjugate() {
        let i = Quaternion::new(0.0_f64, 1.0, 0.0, 0.0);
        let j = Quaternion::new(0.0_f64, 0.0, 1.0, 0.0);
        // i·j = k
        assert_eq!(i * j, Quaternion::new(0.0, 0.0, 0.0, 1.0));
        // i·i = -1
        assert_eq!(i * i, Quaternion::new(-1.0, 0.0, 0.0, 0.0));
        let q = Quaternion::new(1.0_f64, 2.0, 3.0, 4.0);
        assert_eq!(q.norm_squared(), 30.0);
    }

    #[test]
    fn degree_quarter_turn_matches_radian_base() {
        let z = Unit::new_normalize(Vector::from_array([0.0_f64, 0.0, 1.0]));
        let from_radians =
            UnitQuaternion::from_axis_angle(z, Angle::from_base(core::f64::consts::FRAC_PI_2));
        let from_degrees = UnitQuaternion::from_axis_angle(z, Angle::from_unit::<Degree>(90.0));
        let radians = from_radians.transform_vector(Vector3::new(1.0, 0.0, 0.0));
        let degrees = from_degrees.transform_vector(Vector3::new(1.0, 0.0, 0.0));
        for axis in 0..3 {
            assert!((radians[axis] - degrees[axis]).abs() < 1e-12);
        }
    }

    #[test]
    fn rotation_90_about_z_maps_x_to_y() {
        let z = Unit::new_normalize(Vector::from_array([0.0_f64, 0.0, 1.0]));
        let r = UnitQuaternion::from_axis_angle(z, Angle::from_base(core::f64::consts::FRAC_PI_2));
        let rotated = r.transform_vector(Vector3::new(1.0_f64, 0.0, 0.0));
        assert!((rotated.data[0]).abs() < 1e-12);
        assert!((rotated.data[1] - 1.0).abs() < 1e-12);
        assert!((rotated.data[2]).abs() < 1e-12);
        // inverse rotates back
        let back = r.inverse().transform_vector(rotated);
        assert!((back.data[0] - 1.0).abs() < 1e-12 && back.data[1].abs() < 1e-12);
    }

    #[test]
    fn transform_vector_matches_qvq_sandwich() {
        // The optimized Rodrigues form must equal the literal q·v·q⁻¹ sandwich
        // for an arbitrary rotation and vector.
        let axis = Unit::new_normalize(Vector::from_array([1.0_f64, 2.0, -3.0]));
        let q = UnitQuaternion::from_axis_angle(axis, Angle::from_base(0.7));
        let v = Vector3::new(4.0_f64, -1.0, 2.0);
        let opt = q.transform_vector(v);
        let qq = q.into_inner();
        let pure = Quaternion::new(0.0, v.data[0], v.data[1], v.data[2]);
        let r = qq * pure * qq.conjugate();
        let sandwich = [r.x, r.y, r.z];
        for (k, &s) in sandwich.iter().enumerate() {
            assert!((opt.data[k] - s).abs() < 1e-12, "component {k}");
        }
    }

    #[test]
    fn slerp_midpoint_follows_shortest_rotation_path() {
        let axis = Unit::new_normalize(Vector::from_array([0.0_f64, 0.0, 1.0]));
        let start = UnitQuaternion::<f64>::identity();
        let end =
            UnitQuaternion::from_axis_angle(axis, Angle::from_base(core::f64::consts::FRAC_PI_2));

        let midpoint = start.slerp(end, 0.5);
        let rotated = midpoint.transform_vector(Vector3::new(1.0_f64, 0.0, 0.0));
        let expected = 2.0_f64.sqrt() / 2.0;
        assert!((rotated.data[0] - expected).abs() < 1e-12);
        assert!((rotated.data[1] - expected).abs() < 1e-12);
        assert!(rotated.data[2].abs() < 1e-12);
    }

    #[test]
    fn slerp_handles_antipodal_representation_without_long_path() {
        let start = UnitQuaternion::<f64>::identity();
        let end = UnitQuaternion::new_unchecked(-start.into_inner());

        let midpoint = start.slerp(end, 0.5);
        assert_eq!(
            midpoint.transform_vector(Vector3::new(1.0_f64, 0.0, 0.0)),
            Vector3::new(1.0_f64, 0.0, 0.0)
        );
    }

    fn rotation_columns_map_local_axes<T: RealField>(tolerance: T) {
        let zero = T::ZERO;
        let one = T::ONE;
        let rotation = UnitQuaternion::try_from_rotation_columns(
            Vector3::new(zero, one, zero),
            Vector3::new(-one, zero, zero),
            Vector3::new(zero, zero, one),
            tolerance,
        )
        .expect("a right-handed quarter-turn basis is a rotation");

        let rotated_x = rotation.transform_vector(Vector3::new(one, zero, zero));
        let rotated_y = rotation.transform_vector(Vector3::new(zero, one, zero));
        let rotated_z = rotation.transform_vector(Vector3::new(zero, zero, one));
        assert!((rotated_x.data[0] - zero).abs() <= tolerance);
        assert!((rotated_x.data[1] - one).abs() <= tolerance);
        assert!((rotated_x.data[2] - zero).abs() <= tolerance);
        assert!((rotated_y.data[0] + one).abs() <= tolerance);
        assert!((rotated_y.data[1] - zero).abs() <= tolerance);
        assert!((rotated_y.data[2] - zero).abs() <= tolerance);
        assert!((rotated_z.data[0] - zero).abs() <= tolerance);
        assert!((rotated_z.data[1] - zero).abs() <= tolerance);
        assert!((rotated_z.data[2] - one).abs() <= tolerance);
    }

    #[test]
    fn rotation_columns_preserve_f32_basis_semantics() {
        rotation_columns_map_local_axes(1.0e-5_f32);
    }

    #[test]
    fn rotation_columns_preserve_f64_basis_semantics() {
        rotation_columns_map_local_axes(1.0e-12_f64);
    }

    fn half_turn_rotation_columns_cover_negative_trace_branches<T: RealField>(tolerance: T) {
        let zero = T::ZERO;
        let one = T::ONE;
        let cases = [
            (
                Vector3::new(one, zero, zero),
                Vector3::new(zero, -one, zero),
                Vector3::new(zero, zero, -one),
                Vector3::new(zero, one, zero),
                Vector3::new(zero, -one, zero),
            ),
            (
                Vector3::new(-one, zero, zero),
                Vector3::new(zero, one, zero),
                Vector3::new(zero, zero, -one),
                Vector3::new(one, zero, zero),
                Vector3::new(-one, zero, zero),
            ),
            (
                Vector3::new(-one, zero, zero),
                Vector3::new(zero, -one, zero),
                Vector3::new(zero, zero, one),
                Vector3::new(one, zero, zero),
                Vector3::new(-one, zero, zero),
            ),
        ];

        for (x_axis, y_axis, z_axis, local, expected) in cases {
            let rotation =
                UnitQuaternion::try_from_rotation_columns(x_axis, y_axis, z_axis, tolerance)
                    .expect("a right-handed half-turn basis is a rotation");
            let actual = rotation.transform_vector(local);
            for axis in 0..3 {
                assert!((actual.data[axis] - expected.data[axis]).abs() <= tolerance);
            }
        }
    }

    #[test]
    fn half_turn_rotation_columns_cover_f32_matrix_branches() {
        half_turn_rotation_columns_cover_negative_trace_branches(1.0e-5_f32);
    }

    #[test]
    fn half_turn_rotation_columns_cover_f64_matrix_branches() {
        half_turn_rotation_columns_cover_negative_trace_branches(1.0e-12_f64);
    }

    #[test]
    fn rotation_columns_reject_non_orthogonal_basis() {
        let error = UnitQuaternion::try_from_rotation_columns(
            Vector3::new(1.0_f64, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
            1.0e-12,
        )
        .expect_err("parallel columns cannot represent a rotation");
        assert_eq!(
            error,
            RotationBasisError::NonOrthogonal {
                first: "x",
                second: "y",
            }
        );
    }

    #[test]
    fn rotation_columns_reject_left_handed_basis() {
        let error = UnitQuaternion::try_from_rotation_columns(
            Vector3::new(1.0_f64, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.0, 0.0, -1.0),
            1.0e-12,
        )
        .expect_err("a reflection cannot represent a rotation");
        assert_eq!(error, RotationBasisError::NotRightHanded);
    }

    #[test]
    fn rotation_columns_reject_non_finite_axis_and_invalid_tolerance() {
        let non_finite = UnitQuaternion::try_from_rotation_columns(
            Vector3::new(f64::NAN, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
            1.0e-12,
        )
        .expect_err("non-finite components cannot define a rotation");
        assert_eq!(non_finite, RotationBasisError::NonFiniteAxis { axis: "x" });

        let invalid_tolerance = UnitQuaternion::try_from_rotation_columns(
            Vector3::new(1.0_f64, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
            0.0,
        )
        .expect_err("zero tolerance is not an acceptance region");
        assert_eq!(invalid_tolerance, RotationBasisError::InvalidTolerance);
    }

    #[test]
    fn rotation_matrix_matches_column_vector_convention() {
        let axis = Unit::new_normalize(Vector::from_array([0.0_f64, 0.0, 1.0]));
        let rotation =
            UnitQuaternion::from_axis_angle(axis, Angle::from_base(core::f64::consts::FRAC_PI_2));
        let matrix = rotation.to_rotation_matrix();
        let rotated = matrix * crate::FixedVector::new([1.0_f64, 0.0, 0.0, 1.0]);

        assert!(rotated[0].abs() < 1e-12);
        assert!((rotated[1] - 1.0).abs() < 1e-12);
        assert!(rotated[2].abs() < 1e-12);
        assert!((rotated[3] - 1.0).abs() < 1e-12);
    }
}
