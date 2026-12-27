//! Euclidean geometry on [`Vector`] over a real scalar field: inner product,
//! norms, normalization, distance, the zero vector, the 3-vector cross product,
//! and the canonical axes.
//!
//! The metric methods here are those of an untyped vector. For any other
//! dimension they are in [`metric`](crate::geometry::metric), which calls these
//! and states the dimension of the result.

use super::Vector;
use crate::geometry::frame::CoordinateFrame;
use crate::geometry::Unit;
use aequitas::systems::si::dimensions::Dimensionless;
use eunomia::{NumericElement, RealField};

impl<T: RealField, const N: usize, D, F: CoordinateFrame> Vector<T, N, D, F> {
    /// The zero vector.
    #[inline]
    pub fn zeros() -> Self {
        Self::splat(<T as NumericElement>::ZERO)
    }

    /// Direction of `self` in frame `F`, with dimensionless components.
    ///
    /// A zero-length input yields a non-finite unit vector, as
    /// [`Vector::normalize`] does.
    #[inline]
    pub fn into_unit(self) -> Unit<T, N, F> {
        Unit::new_unchecked(self.with_dimension::<Dimensionless>().normalize())
    }
}

/// Metric methods of an untyped vector. For any other dimension they are in
/// [`VectorMetric`](crate::geometry::VectorMetric) and return quantities.
impl<T: RealField, const N: usize, F: CoordinateFrame> Vector<T, N, Dimensionless, F> {
    /// Inner product `Σ aᵢ·bᵢ`. Requires `N ≥ 1`.
    #[inline]
    pub fn dot(self, rhs: Self) -> T {
        let mut acc = self.data[0] * rhs.data[0];
        let mut i = 1;
        while i < N {
            acc += self.data[i] * rhs.data[i];
            i += 1;
        }
        acc
    }

    /// Squared Euclidean norm `‖self‖²`.
    #[inline]
    pub fn norm_squared(self) -> T {
        self.dot(self)
    }

    /// Euclidean norm (length) `‖self‖`.
    ///
    /// Components are scaled by their largest magnitude before squaring. This
    /// preserves finite representable lengths when the unscaled sum of squares
    /// would overflow or underflow, while all arithmetic remains in `T`.
    /// A NaN component produces NaN, including when another component is
    /// infinite; otherwise any infinite component produces positive infinity.
    #[inline]
    pub fn norm(self) -> T {
        let mut scale = <T as NumericElement>::ZERO;
        for value in self.data {
            let magnitude = value.abs();
            if magnitude.is_nan() {
                return <T as NumericElement>::NAN;
            }
            if magnitude > scale {
                scale = magnitude;
            }
        }

        if scale == <T as NumericElement>::ZERO || scale == <T as NumericElement>::INFINITY {
            return scale;
        }

        let mut scaled_sum = <T as NumericElement>::ZERO;
        for value in self.data {
            let normalized = value / scale;
            scaled_sum = normalized.scalar_fmadd(normalized, scaled_sum);
        }
        scale * scaled_sum.sqrt()
    }

    /// Unit vector in the same direction, `self / ‖self‖`.
    ///
    /// Matches `leto::normalize`: a zero-length input yields a non-finite
    /// result rather than panicking.
    #[inline]
    pub fn normalize(self) -> Self {
        self / self.norm()
    }

    /// Unit vector in the same direction if `self.norm()` is finite and
    /// strictly greater than `min_norm`.
    #[inline]
    pub fn try_normalize(self, min_norm: T) -> Option<Self> {
        let n = self.norm();
        if n.is_finite() && n > min_norm {
            Some(self / n)
        } else {
            None
        }
    }

    /// Return `self` scaled down to have Euclidean norm at most `max_norm`.
    ///
    /// Vectors with norm at most `max_norm` (or non-finite norm) are returned
    /// unchanged.
    #[inline]
    pub fn cap_magnitude(self, max_norm: T) -> Self {
        let n = self.norm();
        if max_norm >= <T as NumericElement>::ZERO && n.is_finite() && n > max_norm {
            self * (max_norm / n)
        } else {
            self
        }
    }

    /// Unsigned angle in radians between `self` and `rhs`.
    ///
    /// Returns zero if either vector has zero or non-finite length. Uses
    /// Kahan's `2 * atan2(‖a - b‖, ‖a + b‖)` formulation for accuracy near
    /// `0` and `π` and to avoid norm-product overflow.
    #[inline]
    pub fn angle(self, rhs: Self) -> T {
        let na = self.norm();
        let nb = rhs.norm();
        let zero = <T as NumericElement>::ZERO;
        if !na.is_finite() || !nb.is_finite() || na <= zero || nb <= zero {
            return zero;
        }
        let a = self / na;
        let b = rhs / nb;
        let two = <T as NumericElement>::ONE + <T as NumericElement>::ONE;
        two * (a - b).norm().atan2((a + b).norm())
    }

    /// Distance to `other`.
    #[inline]
    pub fn distance(self, other: Self) -> T {
        (self - other).norm()
    }

    /// Squared distance to `other`.
    #[inline]
    pub fn distance_squared(self, other: Self) -> T {
        (self - other).norm_squared()
    }
}

/// Cross product of untyped 3-vectors. For any other dimension it is in
/// [`CrossProduct`](crate::geometry::CrossProduct).
impl<T: RealField, F: CoordinateFrame> Vector<T, 3, Dimensionless, F> {
    /// Cross product `self × rhs`.
    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        let [ax, ay, az] = self.data;
        let [bx, by, bz] = rhs.data;
        Self::from_array([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx])
    }
}

/// Canonical axes.
impl<T: RealField, D, F: CoordinateFrame> Vector<T, 3, D, F> {
    /// The `+x` unit axis `(1, 0, 0)`.
    ///
    /// The result is dimensionless: a direction in frame `F`, not a displacement
    /// of dimension `D`.
    #[inline]
    pub fn x_axis() -> Unit<T, 3, F> {
        Unit::new_unchecked(Vector::<T, 3, Dimensionless, F>::from_array([
            <T as NumericElement>::ONE,
            <T as NumericElement>::ZERO,
            <T as NumericElement>::ZERO,
        ]))
    }

    /// The `+y` unit axis `(0, 1, 0)`.
    #[inline]
    pub fn y_axis() -> Unit<T, 3, F> {
        Unit::new_unchecked(Vector::<T, 3, Dimensionless, F>::from_array([
            <T as NumericElement>::ZERO,
            <T as NumericElement>::ONE,
            <T as NumericElement>::ZERO,
        ]))
    }

    /// The `+z` unit axis `(0, 0, 1)`.
    #[inline]
    pub fn z_axis() -> Unit<T, 3, F> {
        Unit::new_unchecked(Vector::<T, 3, Dimensionless, F>::from_array([
            <T as NumericElement>::ZERO,
            <T as NumericElement>::ZERO,
            <T as NumericElement>::ONE,
        ]))
    }

    /// The basis vector `(1, 0, 0)` (the [`x_axis`](Self::x_axis) direction as a
    /// plain `Vector`, not wrapped in [`Unit`]).
    #[inline]
    pub fn x() -> Self {
        Self::from_array([
            <T as NumericElement>::ONE,
            <T as NumericElement>::ZERO,
            <T as NumericElement>::ZERO,
        ])
    }

    /// The basis vector `(0, 1, 0)`.
    #[inline]
    pub fn y() -> Self {
        Self::from_array([
            <T as NumericElement>::ZERO,
            <T as NumericElement>::ONE,
            <T as NumericElement>::ZERO,
        ])
    }

    /// The basis vector `(0, 0, 1)`.
    #[inline]
    pub fn z() -> Self {
        Self::from_array([
            <T as NumericElement>::ZERO,
            <T as NumericElement>::ZERO,
            <T as NumericElement>::ONE,
        ])
    }
}

#[cfg(test)]
mod tests {
    use crate::geometry::Vector3;
    use eunomia::{NumericElement, RealField};

    fn assert_relative_eq<T: RealField>(actual: T, expected: T) {
        let relative_error = (actual - expected).abs() / expected.abs();
        // Scaling, two squared terms, one addition, sqrt, and rescaling each
        // contribute at most a small multiple of epsilon for this conditioned
        // reference. Eight epsilons bounds those six rounded operations.
        let bound = T::EPSILON * T::from_f64(8.0);
        assert!(
            relative_error <= bound,
            "relative error {relative_error:?} exceeds {bound:?}: actual={actual:?}, expected={expected:?}"
        );
    }

    fn assert_range_stable<T: RealField>(large: T, small: T) {
        let zero = <T as NumericElement>::ZERO;
        let root_two = T::SQRT_2;

        let large_vector = Vector3::new(large, large, zero);
        assert_relative_eq(large_vector.norm(), large * root_two);
        assert_relative_eq(Vector3::zeros().distance(large_vector), large * root_two);

        let small_vector = Vector3::new(small, small, zero);
        assert_relative_eq(small_vector.norm(), small * root_two);
        assert_relative_eq(Vector3::zeros().distance(small_vector), small * root_two);
    }

    fn assert_boundary_norms<T: RealField>(smallest_subnormal: T, maximum_finite: T) {
        let zero = <T as NumericElement>::ZERO;

        assert_eq!(
            Vector3::new(smallest_subnormal, zero, zero).norm(),
            smallest_subnormal
        );
        assert_eq!(
            Vector3::new(maximum_finite, zero, zero).norm(),
            maximum_finite
        );

        let half_maximum = maximum_finite / T::from_f64(2.0);
        assert_relative_eq(
            Vector3::new(half_maximum, half_maximum, zero).norm(),
            half_maximum * T::SQRT_2,
        );
    }

    fn assert_ieee_behavior<T: RealField>() {
        let zero = <T as NumericElement>::ZERO;
        let one = <T as NumericElement>::ONE;
        let infinity = <T as NumericElement>::INFINITY;
        let nan = <T as NumericElement>::NAN;
        let origin = Vector3::new(zero, zero, zero);

        assert_eq!(origin.norm(), zero);
        assert_eq!(Vector3::new(infinity, one, zero).norm(), infinity);
        assert!(Vector3::new(nan, infinity, zero).norm().is_nan());
        assert!(origin.distance(Vector3::new(nan, one, zero)).is_nan());
        assert_eq!(origin.distance(Vector3::new(infinity, one, zero)), infinity);
    }

    #[test]
    fn dot_norm_normalize() {
        let v = Vector3::new(3.0_f64, 4.0, 0.0);
        assert_eq!(v.norm_squared(), 25.0);
        assert_eq!(v.norm(), 5.0);
        assert!((v.normalize().norm() - 1.0).abs() < 1e-12);
        let a = Vector3::new(1.0_f64, 2.0, 3.0);
        let b = Vector3::new(4.0_f64, 5.0, 6.0);
        assert_eq!(a.dot(b), 32.0);
    }

    #[test]
    fn cross_is_right_handed() {
        let x = Vector3::new(1.0_f64, 0.0, 0.0);
        let y = Vector3::new(0.0_f64, 1.0, 0.0);
        assert_eq!(x.cross(y).data, [0.0, 0.0, 1.0]);
        assert_eq!(y.cross(x).data, [0.0, 0.0, -1.0]);
    }

    #[test]
    fn basis_vectors_are_the_axes() {
        assert_eq!(Vector3::<f64>::x().data, [1.0, 0.0, 0.0]);
        assert_eq!(Vector3::<f64>::y().data, [0.0, 1.0, 0.0]);
        assert_eq!(Vector3::<f64>::z().data, [0.0, 0.0, 1.0]);
        // basis `k()` equals the corresponding `k_axis()` direction
        assert_eq!(
            Vector3::<f64>::z().data,
            Vector3::<f64>::z_axis().into_inner().data
        );
    }

    #[test]
    fn distance_and_arithmetic() {
        let a = Vector3::new(0.0_f64, 0.0, 0.0);
        let b = Vector3::new(1.0_f64, 2.0, 2.0);
        assert_eq!(a.distance(b), 3.0);
        assert_eq!((b * 2.0).data, [2.0, 4.0, 4.0]);
        assert_eq!((a - b).data, [-1.0, -2.0, -2.0]);
    }

    #[test]
    fn norm_is_range_stable_for_supported_fields() {
        assert_range_stable(1.0e20_f32, 1.0e-30_f32);
        assert_range_stable(1.0e200_f64, 1.0e-200_f64);
        assert_boundary_norms(f32::from_bits(1), f32::MAX);
        assert_boundary_norms(f64::from_bits(1), f64::MAX);
    }

    #[test]
    fn norm_preserves_ieee_non_finite_behavior() {
        assert_ieee_behavior::<f32>();
        assert_ieee_behavior::<f64>();
    }

    #[test]
    fn try_normalize_cap_and_angle() {
        let v = Vector3::new(3.0_f64, 4.0, 0.0);
        let u = v.try_normalize(1e-6).expect("non-zero vector");
        assert!((u.norm() - 1.0).abs() < 1e-12);
        assert!(Vector3::new(1e-9_f64, 0.0, 0.0)
            .try_normalize(1e-6)
            .is_none());

        let capped = v.cap_magnitude(2.5);
        assert!((capped.norm() - 2.5).abs() < 1e-12);
        assert_eq!(v.cap_magnitude(10.0), v);

        let x = Vector3::<f64>::x();
        let y = Vector3::<f64>::y();
        assert!((x.angle(y) - core::f64::consts::FRAC_PI_2).abs() < 1e-12);
        assert_eq!(Vector3::<f64>::zeros().angle(x), 0.0);

        // Axis-aligned normalize must be exact (no recip rounding drift).
        assert_eq!(
            Vector3::new(0.0_f64, 0.0, 49.0).normalize(),
            Vector3::new(0.0, 0.0, 1.0)
        );
        // Tiny angle accuracy & large-magnitude overflow safety.
        let eps = 1.0e-10_f64;
        let near_x = Vector3::new(1.0_f64, eps, 0.0);
        assert!((x.angle(near_x) - eps).abs() < 1e-18);
        let big_x = Vector3::new(1.0e200_f64, 0.0, 0.0);
        let big_y = Vector3::new(0.0_f64, 1.0e200, 0.0);
        assert!((big_x.angle(big_y) - core::f64::consts::FRAC_PI_2).abs() < 1e-12);
    }
}
