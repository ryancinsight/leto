//! Affine [`Point`] — a position, distinct from a [`Vector`] (displacement).
//!
//! The affine algebra is type-enforced: `Point − Point = Vector`,
//! `Point ± Vector = Point`. There is intentionally no `Point + Point`, and
//! there is no `From<Vector> for Point`. A displacement becomes a position
//! only through [`Point::from_displacement_from_origin`].
//!
//! `D` is the aequitas dimension and `F` the coordinate frame. Both are
//! zero-sized, and the coordinates stay an `[T; N]` in the base unit of `D`.
//! [`Dimensionless`] and [`Unframed`] are the defaults, so `Point<T, N>` is
//! the previous raw point.
//!
//! Mixing dimensions or frames is not a subtraction:
//!
//! ```compile_fail,E0308
//! use aequitas::systems::si::dimensions::{Dimensionless, Length};
//! use leto::geometry::{Kji, Lps, Point};
//! let index = Point::<f64, 3, Dimensionless, Kji>::new(10.0, 32.0, 64.0);
//! let world = Point::<f64, 3, Length, Lps>::new(-90.0, 126.0, -72.0);
//! let _distance = world.distance(index);
//! ```
//!
//! A displacement is not a position, including through `.into()`:
//!
//! ```compile_fail,E0277
//! use leto::geometry::{Point3, Vector3};
//! let spacing_mm = Vector3::new(3.0_f64, 1.0, 1.0);
//! let _origin: Point3<f64> = spacing_mm.into();
//! ```
//!
//! Two positions do not add:
//!
//! ```compile_fail,E0369
//! use leto::geometry::Point3;
//! let a = Point3::new(0.0_f64, 0.0, 0.0);
//! let b = Point3::new(1.0, 0.0, 0.0);
//! let _sum = a + b;
//! ```

use super::frame::{CoordinateFrame, Unframed};
use super::Vector;
use aequitas::systems::si::dimensions::Dimensionless;
use aequitas::Quantity;
use core::fmt;
use core::ops::{Add, AddAssign, Index, Sub, SubAssign};
use eunomia::{NumericElement, RealField};

/// A point in `N`-dimensional affine space.
///
/// TODO(aequitas#212): the dimension marker `D` is the same marker a
/// displacement of that dimension carries. aequitas 0.11.0 has no affine
/// position type distinct from the displacement, so `Point<T, N, Length, F>`
/// and `Vector<T, N, Length, F>` share `Length`. Their affine roles stay
/// distinct: only this type is a position, and only [`Vector`] is a
/// displacement. `Point − Point` yields the vector.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: serde::Serialize",
        deserialize = "T: serde::Deserialize<'de> + Copy + Default"
    ))
)]
#[repr(transparent)]
pub struct Point<T, const N: usize, D = Dimensionless, F = Unframed> {
    /// Position vector from the origin, in the base unit of `D`.
    pub(in crate::geometry) coords: Vector<T, N, D, F>,
}

impl<T: Copy, const N: usize, D, F> Copy for Point<T, N, D, F> {}

impl<T: Clone, const N: usize, D, F> Clone for Point<T, N, D, F> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            coords: self.coords.clone(),
        }
    }
}

impl<T: PartialEq, const N: usize, D, F> PartialEq for Point<T, N, D, F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.coords == other.coords
    }
}

impl<T: Eq, const N: usize, D, F> Eq for Point<T, N, D, F> {}

impl<T: fmt::Debug, const N: usize, D, F> fmt::Debug for Point<T, N, D, F> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Point")
            .field("coords", &self.coords)
            .finish()
    }
}

/// A 1-dimensional point.
pub type Point1<T, D = Dimensionless, F = Unframed> = Point<T, 1, D, F>;
/// A 2-dimensional point.
pub type Point2<T, D = Dimensionless, F = Unframed> = Point<T, 2, D, F>;
/// A 3-dimensional point.
pub type Point3<T, D = Dimensionless, F = Unframed> = Point<T, 3, D, F>;

impl<T, const N: usize, D, F> Point<T, N, D, F> {
    /// Position reached by walking `displacement` from the origin.
    ///
    /// This is the explicit conversion from a displacement to a position.
    /// It used to be `From<Vector> for Point`, which made `.into()` accept a
    /// spacing or an index where a position was required.
    #[inline(always)]
    pub const fn from_displacement_from_origin(displacement: Vector<T, N, D, F>) -> Self {
        Self {
            coords: displacement,
        }
    }

    /// Position whose origin-relative displacement is `coords`.
    ///
    /// Same value as [`Self::from_displacement_from_origin`].
    #[inline(always)]
    pub const fn from_coords(coords: Vector<T, N, D, F>) -> Self {
        Self::from_displacement_from_origin(coords)
    }

    /// Construct from coordinates already expressed in the base unit of `D`.
    #[inline(always)]
    pub const fn from_array(data: [T; N]) -> Self {
        Self::from_displacement_from_origin(Vector::from_array(data))
    }

    /// Borrow the origin-relative displacement.
    #[inline(always)]
    pub const fn coords(&self) -> &Vector<T, N, D, F> {
        &self.coords
    }

    /// Borrow the base-unit coordinates.
    #[inline(always)]
    pub const fn as_array(&self) -> &[T; N] {
        self.coords.as_array()
    }

    /// Borrow the base-unit coordinates mutably.
    ///
    /// Each write must already be in the base unit of `D`.
    #[inline(always)]
    pub fn as_array_mut(&mut self) -> &mut [T; N] {
        self.coords.as_array_mut()
    }
}

impl<T: Copy, const N: usize, D, F: CoordinateFrame> Point<T, N, D, F> {
    /// Construct from one quantity per axis.
    ///
    /// Each quantity is reduced to the base unit of `D` once, here.
    #[inline]
    pub fn from_quantities(components: [Quantity<T, D>; N]) -> Self {
        Self::from_array(components.map(Quantity::into_base))
    }

    /// Coordinates as aequitas quantities in dimension `D`.
    #[inline]
    pub fn quantities(&self) -> [Quantity<T, D>; N] {
        self.coords.quantities()
    }
}

impl<T> Point<T, 1> {
    /// Construct an unframed dimensionless point from `x`.
    ///
    /// A dimensioned or framed point uses [`Self::from_array`] or
    /// [`Self::from_quantities`] on `Point<T, 1, D, F>`.
    #[inline(always)]
    pub const fn new(x: T) -> Self {
        Self::from_array([x])
    }
}

impl<T> Point<T, 2> {
    /// Construct an unframed dimensionless point from `x`, `y`.
    #[inline(always)]
    pub const fn new(x: T, y: T) -> Self {
        Self::from_array([x, y])
    }
}

impl<T> Point<T, 3> {
    /// Construct an unframed dimensionless point from `x`, `y`, `z`.
    #[inline(always)]
    pub const fn new(x: T, y: T, z: T) -> Self {
        Self::from_array([x, y, z])
    }
}

impl<T, const N: usize, D, F: CoordinateFrame> From<[T; N]> for Point<T, N, D, F> {
    #[inline(always)]
    fn from(data: [T; N]) -> Self {
        Self::from_array(data)
    }
}

impl<T: RealField, const N: usize, D, F: CoordinateFrame> Point<T, N, D, F> {
    /// The origin (all-zero coordinates).
    #[inline]
    pub fn origin() -> Self {
        Self::from_displacement_from_origin(Vector::zeros())
    }
}

/// Distances of untyped points. For any other dimension they are in
/// [`PointMetric`](super::metric::PointMetric) and return quantities.
impl<T: RealField, const N: usize, F: CoordinateFrame> Point<T, N, Dimensionless, F> {
    /// Euclidean distance to `other`.
    #[inline]
    pub fn distance(self, other: Self) -> T {
        (self - other).norm()
    }

    /// Squared Euclidean distance to `other`.
    #[inline]
    pub fn distance_squared(self, other: Self) -> T {
        (self - other).norm_squared()
    }
}

/// Displacement between two points: `Point − Point = Vector`.
///
/// TODO(aequitas#212): the vector's dimension is `D`, the same marker as the
/// points. An affine position quantity would make this subtraction change the
/// quantity kind. Until that exists, the change of kind is the change from
/// `Point` to `Vector`.
impl<T: Sub<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> Sub for Point<T, N, D, F> {
    type Output = Vector<T, N, D, F>;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Vector<T, N, D, F> {
        self.coords - rhs.coords
    }
}

/// Translate a point by a vector: `Point + Vector = Point`.
impl<T: Add<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> Add<Vector<T, N, D, F>>
    for Point<T, N, D, F>
{
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Vector<T, N, D, F>) -> Self {
        Self {
            coords: self.coords + rhs,
        }
    }
}

/// Translate a point by `−vector`: `Point − Vector = Point`.
impl<T: Sub<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> Sub<Vector<T, N, D, F>>
    for Point<T, N, D, F>
{
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Vector<T, N, D, F>) -> Self {
        Self {
            coords: self.coords - rhs,
        }
    }
}

/// Translate in place by a vector: `Point += Vector`.
impl<T: Add<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> AddAssign<Vector<T, N, D, F>>
    for Point<T, N, D, F>
{
    #[inline(always)]
    fn add_assign(&mut self, rhs: Vector<T, N, D, F>) {
        self.coords += rhs;
    }
}

/// Translate in place by `−vector`: `Point −= Vector`.
impl<T: Sub<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> SubAssign<Vector<T, N, D, F>>
    for Point<T, N, D, F>
{
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Vector<T, N, D, F>) {
        self.coords -= rhs;
    }
}

/// The origin (all coordinates zero), matching leto's `Point: Default`.
impl<T: NumericElement, const N: usize, D, F: CoordinateFrame> Default for Point<T, N, D, F> {
    #[inline]
    fn default() -> Self {
        Self::from_coords(Vector::splat(<T as NumericElement>::ZERO))
    }
}

impl<T, const N: usize, D, F> Index<usize> for Point<T, N, D, F> {
    type Output = T;
    #[inline(always)]
    fn index(&self, i: usize) -> &T {
        &self.coords.data[i]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{PointMetric, Vector, Vector3};
    use aequitas::systems::si::{
        dimensions::Length, quantities::Length as LengthQuantity, units::Millimeter,
    };

    #[test]
    fn assign_ops_translate_in_place() {
        let mut p = Point3::new(1.0_f64, 2.0, 3.0);
        p += Vector3::from_array([10.0, 20.0, 30.0]);
        assert_eq!(p.coords.data, [11.0, 22.0, 33.0]);
        p -= Vector3::from_array([1.0, 2.0, 3.0]);
        assert_eq!(p.coords.data, [10.0, 20.0, 30.0]);
    }

    #[test]
    fn default_is_origin() {
        assert_eq!(Point3::<f64>::default().coords.data, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn affine_algebra() {
        let a = Point3::new(1.0_f64, 2.0, 3.0);
        let b = Point3::new(4.0_f64, 6.0, 3.0);
        // Point − Point = Vector
        let d = b - a;
        assert_eq!(d.data, [3.0, 4.0, 0.0]);
        assert_eq!(a.distance(b), 5.0);
        // Point + Vector = Point
        assert_eq!((a + d), b);
        // Point − Vector = Point
        assert_eq!((b - d), a);
        assert_eq!(Point3::<f64>::origin().coords.data, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn typed_length_matches_base_unit_components() {
        let raw_a = Point3::new(1.0_f64, 2.0, 3.0);
        let raw_b = Point3::new(4.0_f64, 6.0, 3.0);
        let typed_a = Point::<f64, 3, Length, crate::geometry::Lps>::from_array([1.0, 2.0, 3.0]);
        let typed_b = Point::<f64, 3, Length, crate::geometry::Lps>::from_array([4.0, 6.0, 3.0]);
        assert_eq!(
            LengthQuantity::from_base(raw_a.distance(raw_b)),
            typed_a.distance(typed_b)
        );
        assert_eq!((raw_b - raw_a).data, (typed_b - typed_a).data);

        let from_millimetres = Point::<f64, 3, Length, crate::geometry::Lps>::from_quantities([
            LengthQuantity::from_unit::<Millimeter>(1000.0),
            LengthQuantity::from_unit::<Millimeter>(0.0),
            LengthQuantity::from_unit::<Millimeter>(0.0),
        ]);
        let origin = Point::<f64, 3, Length, crate::geometry::Lps>::origin();
        assert_eq!(
            from_millimetres.distance(origin),
            LengthQuantity::from_unit::<Millimeter>(1000.0)
        );
        assert_eq!(from_millimetres.as_array(), &[1.0, 0.0, 0.0]);
    }

    #[test]
    fn layout_matches_bare_array() {
        assert_eq!(
            core::mem::size_of::<Point<f64, 3, Length, crate::geometry::Lps>>(),
            core::mem::size_of::<[f64; 3]>()
        );
        assert_eq!(
            core::mem::align_of::<Point<f64, 3, Length, crate::geometry::Lps>>(),
            core::mem::align_of::<[f64; 3]>()
        );
        assert_eq!(
            core::mem::size_of::<Vector<f64, 3, Length, crate::geometry::Kji>>(),
            core::mem::size_of::<[f64; 3]>()
        );
    }
}
