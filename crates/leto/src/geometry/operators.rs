//! leto-compatible operator surface.
//!
//! `leto` provides by-reference affine-point operators (`&p - &q`) and
//! applies rigid transforms through `*` (`isometry * point`, `rotation *
//! vector`). The leto geometry types are `Copy`, so their canonical operators
//! are by-value (in [`point`](super::point) etc.); these impls add the
//! reference and `Mul`-application forms so generic code ported from leto
//! compiles unchanged. Every impl forwards to the existing by-value operator or
//! transform method and is `#[inline(always)]`, so it is identical machine code
//! to the value form — no allocation, no copy beyond the `Copy` the value form
//! already performs.

use super::frame::CoordinateFrame;
use super::{Isometry3, Point, Point3, UnitQuaternion, Vector, Vector3};
use core::ops::{Add, Mul, Sub};
use eunomia::RealField;

// ---- Point − Point = Vector (reference forms; value form in `point`) --------

impl<T: Sub<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> Sub<&Point<T, N, D, F>>
    for &Point<T, N, D, F>
{
    type Output = Vector<T, N, D, F>;
    #[inline(always)]
    fn sub(self, rhs: &Point<T, N, D, F>) -> Vector<T, N, D, F> {
        *self - *rhs
    }
}

impl<T: Sub<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> Sub<Point<T, N, D, F>>
    for &Point<T, N, D, F>
{
    type Output = Vector<T, N, D, F>;
    #[inline(always)]
    fn sub(self, rhs: Point<T, N, D, F>) -> Vector<T, N, D, F> {
        *self - rhs
    }
}

impl<T: Sub<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> Sub<&Point<T, N, D, F>>
    for Point<T, N, D, F>
{
    type Output = Vector<T, N, D, F>;
    #[inline(always)]
    fn sub(self, rhs: &Point<T, N, D, F>) -> Vector<T, N, D, F> {
        self - *rhs
    }
}

// ---- Point ± Vector with a reference left operand ---------------------------

impl<T: Add<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> Add<Vector<T, N, D, F>>
    for &Point<T, N, D, F>
{
    type Output = Point<T, N, D, F>;
    #[inline(always)]
    fn add(self, rhs: Vector<T, N, D, F>) -> Point<T, N, D, F> {
        *self + rhs
    }
}

impl<T: Sub<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> Sub<Vector<T, N, D, F>>
    for &Point<T, N, D, F>
{
    type Output = Point<T, N, D, F>;
    #[inline(always)]
    fn sub(self, rhs: Vector<T, N, D, F>) -> Point<T, N, D, F> {
        *self - rhs
    }
}

// ---- Rigid-transform application via `*` (leto ergonomics) --------------

/// Rotate a vector: `rotation * v`.
impl<T: RealField, D, F: CoordinateFrame> Mul<Vector3<T, D, F>> for UnitQuaternion<T, F> {
    type Output = Vector3<T, D, F>;
    #[inline(always)]
    fn mul(self, v: Vector3<T, D, F>) -> Vector3<T, D, F> {
        self.transform_vector(v)
    }
}

/// Apply an isometry to a point: `iso * p = R·p + t`.
impl<T: RealField, D, F: CoordinateFrame> Mul<Point3<T, D, F>> for Isometry3<T, D, F> {
    type Output = Point3<T, D, F>;
    #[inline(always)]
    fn mul(self, p: Point3<T, D, F>) -> Point3<T, D, F> {
        self.transform_point(p)
    }
}

impl<T: RealField, D, F: CoordinateFrame> Mul<Point3<T, D, F>> for &Isometry3<T, D, F> {
    type Output = Point3<T, D, F>;
    #[inline(always)]
    fn mul(self, p: Point3<T, D, F>) -> Point3<T, D, F> {
        self.transform_point(p)
    }
}

/// Apply an isometry to a vector (rotation only): `iso * v = R·v`.
impl<T: RealField, D, F: CoordinateFrame> Mul<Vector3<T, D, F>> for Isometry3<T, D, F> {
    type Output = Vector3<T, D, F>;
    #[inline(always)]
    fn mul(self, v: Vector3<T, D, F>) -> Vector3<T, D, F> {
        self.transform_vector(v)
    }
}

#[cfg(test)]
// These tests deliberately use the by-reference operator forms (`&a - &b`,
// `&p + v`) that this module adds; `op_ref` would flag them as needless on
// `Copy` types, which is exactly the form under test.
#[allow(clippy::op_ref)]
mod tests {
    use crate::geometry::{Isometry3, Point3, Translation3, Unit, UnitQuaternion, Vector, Vector3};

    #[test]
    fn point_reference_subtraction_matches_value() {
        let a = Point3::new(3.0_f64, 5.0, -2.0);
        let b = Point3::new(1.0, 2.0, 4.0);
        let by_val: Vector3<f64> = a - b;
        let by_ref: Vector3<f64> = &a - &b;
        assert_eq!(by_val.data, by_ref.data);
        assert_eq!((&a - b).data, by_val.data);
        assert_eq!((a - &b).data, by_val.data);
    }

    #[test]
    fn reference_point_plus_vector() {
        let p = Point3::new(1.0_f64, 2.0, 3.0);
        let v = Vector3::from_array([10.0, 20.0, 30.0]);
        assert_eq!((&p + v).coords.data, (p + v).coords.data);
        assert_eq!((&p - v).coords.data, (p - v).coords.data);
    }

    #[test]
    fn mul_applies_transforms() {
        let z = Unit::new_normalize(Vector::from_array([0.0_f64, 0.0, 1.0]));
        let rot = UnitQuaternion::from_axis_angle(
            z,
            aequitas::systems::si::quantities::Angle::from_base(core::f64::consts::FRAC_PI_2),
        );
        // rotation * vector == transform_vector
        let v = Vector3::new(1.0_f64, 0.0, 0.0);
        assert_eq!((rot * v).data, rot.transform_vector(v).data);
        // isometry * point == transform_point
        let iso = Isometry3::from_parts(Translation3::new(10.0, 0.0, 0.0), rot);
        let p = Point3::new(1.0_f64, 0.0, 0.0);
        assert_eq!((iso * p).coords.data, iso.transform_point(p).coords.data);
        assert_eq!((&iso * p).coords.data, iso.transform_point(p).coords.data);
    }
}
