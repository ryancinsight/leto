//! Norms, products and distances of vectors and points that have a dimension.
//!
//! A norm has the dimension of the components, a dot or cross product has the
//! product of the two dimensions, and an angle is an angle. The traits here
//! return aequitas quantities that say so, for an SI dimension such as a length
//! and for a [`Local`](aequitas::dimension::Local) one, whose unit is stated at
//! run time:
//!
//! ```
//! use aequitas::{dimension::Local, Quantity};
//! use aequitas::systems::si::{dimensions, quantities::{Area, Length, Volume}};
//! use leto::geometry::{metric::*, Point3, Vector3};
//!
//! // Metres in, square and cubic metres out.
//! let [u, v, w] = [[3.0, 0.0, 0.0], [1.0, 2.0, 0.0], [5.0, 1.0, 4.0]]
//!     .map(Vector3::<f64, dimensions::Length>::from_array);
//! let length: Length = u.norm();
//! let area: Area = u.cross(v).norm();
//! let volume: Volume = u.cross(v).dot(w);
//! assert_eq!((length, area), (Length::from_base(3.0), Area::from_base(6.0)));
//! assert_eq!(volume, Volume::from_base(24.0));
//!
//! // The unit of a mesh is a value of the mesh, and its powers stay apart all the same.
//! type MeshPoint = Point3<f64, Local<dimensions::Length>>;
//! let (a, b) = (MeshPoint::from_array([0.0; 3]), MeshPoint::from_array([0.0, 0.0, 2.0]));
//! let height: Quantity<f64, Local<dimensions::Length>> = a.distance(b);
//! assert_eq!(height.into_base(), 2.0);
//! ```
//!
//! # Untyped geometry needs no import
//!
//! A vector without a dimension has methods of the same names that return bare
//! numbers. They are inherent, so they win over the traits, and importing the
//! traits changes nothing for untyped code:
//!
//! ```
//! use leto::geometry::{metric::*, Vector3};
//! let length: f64 = Vector3::new(3.0, 4.0, 0.0).norm();
//! assert_eq!(length, 5.0);
//! ```
//!
//! Code that is generic over the dimension always gets quantities. A `norm` needs
//! no bound on `D`, a `dot` or `cross` needs `D: MultiplyDimension<E>`:
//!
//! ```
//! use aequitas::Quantity;
//! use leto::geometry::{metric::*, CoordinateFrame, Vector3};
//! fn longer<D, F: CoordinateFrame>(a: Vector3<f64, D, F>, b: Vector3<f64, D, F>) -> Quantity<f64, D> {
//!     let (a, b) = (a.norm(), b.norm());
//!     if a < b { b } else { a }
//! }
//! ```
//!
//! # Mixed operands
//!
//! The operands of a product may differ in dimension. The one with a dimension
//! goes first, because an untyped vector multiplies only its like:
//!
//! ```
//! use aequitas::systems::si::{dimensions, quantities::Length};
//! use leto::geometry::{metric::*, Vector3};
//! let normal = Vector3::new(0.0, 0.0, 1.0);
//! let offset = Vector3::<f64, dimensions::Length>::from_array([5.0, 1.0, 4.0]);
//! let height: Length = offset.dot(normal);
//! assert_eq!(height, Length::from_base(4.0));
//!
//! // Where the order matters, call the trait.
//! let in_plane: Vector3<f64, dimensions::Length> = CrossProduct::cross(normal, offset);
//! assert_eq!(in_plane.as_array(), &[-1.0, 5.0, 0.0]);
//! ```
//!
//! # Affine dimensions
//!
//! Give a point the dimension of its distances, such as a length. The difference
//! of two `Point<T, N, Position>` still has the dimension `Position`, and so has
//! their distance (<https://github.com/ryancinsight/leto/issues/626>).
//!
//! # What does not compile
//!
//! An area is not a length, in metres or in the unit of a mesh:
//!
//! ```compile_fail,E0308
//! use aequitas::systems::si::dimensions::Length;
//! use leto::geometry::{metric::*, Vector3};
//! let edge = Vector3::<f64, Length>::from_array([3.0, 4.0, 0.0]);
//! let _ = edge.norm_squared() < edge.norm();
//! ```
//!
//! ```compile_fail,E0308
//! use aequitas::{dimension::Local, systems::si::dimensions::Length};
//! use leto::geometry::{metric::*, Vector3};
//! let edge = Vector3::<f64, Local<Length>>::from_array([3.0, 4.0, 0.0]);
//! let _ = edge.dot(edge) < edge.norm();
//! ```
//!
//! Nor is the cross product of two lengths:
//!
//! ```compile_fail,E0308
//! use aequitas::systems::si::dimensions::Length;
//! use leto::geometry::{metric::*, Vector3};
//! let (u, v) = (Vector3::<f64, Length>::x(), Vector3::<f64, Length>::y());
//! let _normal: Vector3<f64, Length> = u.cross(v);
//! ```
//!
//! ```compile_fail,E0308
//! use aequitas::{dimension::Local, systems::si::dimensions::Length};
//! use leto::geometry::{metric::*, Vector3};
//! type Edge = Vector3<f64, Local<Length>>;
//! let (u, v) = (Edge::x(), Edge::y());
//! let _ = u.cross(v).norm() < u.norm();
//! ```
//!
//! A distance in the unit of a mesh is not one in metres:
//!
//! ```compile_fail,E0308
//! use aequitas::{dimension::Local, systems::si::{dimensions, quantities::Length}};
//! use leto::geometry::{metric::*, Point3};
//! let a = Point3::<f64, Local<dimensions::Length>>::from_array([0.0; 3]);
//! let _metres: Length = a.distance(a);
//! ```
//!
//! And a distance is not a bare number:
//!
//! ```compile_fail,E0308
//! use aequitas::systems::si::dimensions::Length;
//! use leto::geometry::{metric::*, Point3};
//! let a = Point3::<f64, Length>::from_array([0.0; 3]);
//! let _ = a.distance(a) < 1e-9;
//! ```

use super::frame::CoordinateFrame;
use super::{Point, Vector};
use aequitas::dimension::MultiplyDimension;
use aequitas::systems::si::{dimensions::Dimensionless, quantities::Angle};
use aequitas::Quantity;
use eunomia::RealField;

/// The dimension of the product of a `D` and an `E`.
pub type ProductDimension<D, E> = <D as MultiplyDimension<E>>::Output;

mod sealed {
    pub trait Sealed {}
    impl<T, const N: usize, D, F> Sealed for super::Vector<T, N, D, F> {}
    impl<T, const N: usize, D, F> Sealed for super::Point<T, N, D, F> {}
}

/// Metric methods of a [`Vector`] of dimension `D`.
///
/// Each computes what the method of the same name of an untyped vector computes,
/// to the bit.
pub trait VectorMetric<T: RealField, const N: usize, D, F: CoordinateFrame>:
    sealed::Sealed + Sized
{
    /// Euclidean norm `‖self‖`, of dimension `D`. See [`Vector::norm`].
    fn norm(self) -> Quantity<T, D>;

    /// Squared Euclidean norm `‖self‖²`, of dimension `D·D`.
    fn norm_squared(self) -> Quantity<T, ProductDimension<D, D>>
    where
        D: MultiplyDimension<D>;

    /// Inner product `Σ aᵢ·bᵢ`, of dimension `D·E`. Requires `N ≥ 1`.
    fn dot<E>(self, rhs: Vector<T, N, E, F>) -> Quantity<T, ProductDimension<D, E>>
    where
        D: MultiplyDimension<E>;

    /// Distance to `other`, of dimension `D`.
    fn distance(self, other: Self) -> Quantity<T, D>;

    /// Squared distance to `other`, of dimension `D·D`.
    fn distance_squared(self, other: Self) -> Quantity<T, ProductDimension<D, D>>
    where
        D: MultiplyDimension<D>;

    /// Unit vector in the same direction, without a dimension. See
    /// [`Vector::normalize`].
    fn normalize(self) -> Vector<T, N, Dimensionless, F>;

    /// Unit vector in the same direction if the norm is finite and strictly
    /// greater than `min_norm`.
    fn try_normalize(self, min_norm: Quantity<T, D>) -> Option<Vector<T, N, Dimensionless, F>>;

    /// `self` scaled down to a norm of at most `max_norm`. See
    /// [`Vector::cap_magnitude`].
    fn cap_magnitude(self, max_norm: Quantity<T, D>) -> Self;

    /// Unsigned angle between `self` and `rhs`. See [`Vector::angle`].
    fn angle(self, rhs: Self) -> Angle<T>;
}

/// Cross product of a 3-[`Vector`] of dimension `D`.
pub trait CrossProduct<T: RealField, D, F: CoordinateFrame>: sealed::Sealed + Sized {
    /// Cross product `self × rhs`, of dimension `D·E`: two lengths span an area.
    fn cross<E>(self, rhs: Vector<T, 3, E, F>) -> Vector<T, 3, ProductDimension<D, E>, F>
    where
        D: MultiplyDimension<E>;
}

/// Distances of a [`Point`] of dimension `D`.
pub trait PointMetric<T: RealField, D>: sealed::Sealed + Sized {
    /// Euclidean distance to `other`, of dimension `D`.
    fn distance(self, other: Self) -> Quantity<T, D>;

    /// Squared Euclidean distance to `other`, of dimension `D·D`.
    fn distance_squared(self, other: Self) -> Quantity<T, ProductDimension<D, D>>
    where
        D: MultiplyDimension<D>;
}

impl<T: RealField, const N: usize, D, F: CoordinateFrame> VectorMetric<T, N, D, F>
    for Vector<T, N, D, F>
{
    #[inline]
    fn norm(self) -> Quantity<T, D> {
        Quantity::from_base(untyped(self).norm())
    }

    #[inline]
    fn norm_squared(self) -> Quantity<T, ProductDimension<D, D>>
    where
        D: MultiplyDimension<D>,
    {
        Quantity::from_base(untyped(self).norm_squared())
    }

    #[inline]
    fn dot<E>(self, rhs: Vector<T, N, E, F>) -> Quantity<T, ProductDimension<D, E>>
    where
        D: MultiplyDimension<E>,
    {
        Quantity::from_base(untyped(self).dot(untyped(rhs)))
    }

    #[inline]
    fn distance(self, other: Self) -> Quantity<T, D> {
        VectorMetric::norm(self - other)
    }

    #[inline]
    fn distance_squared(self, other: Self) -> Quantity<T, ProductDimension<D, D>>
    where
        D: MultiplyDimension<D>,
    {
        VectorMetric::norm_squared(self - other)
    }

    #[inline]
    fn normalize(self) -> Vector<T, N, Dimensionless, F> {
        untyped(self).normalize()
    }

    #[inline]
    fn try_normalize(self, min_norm: Quantity<T, D>) -> Option<Vector<T, N, Dimensionless, F>> {
        untyped(self).try_normalize(min_norm.into_base())
    }

    #[inline]
    fn cap_magnitude(self, max_norm: Quantity<T, D>) -> Self {
        untyped(self)
            .cap_magnitude(max_norm.into_base())
            .with_dimension()
    }

    #[inline]
    fn angle(self, rhs: Self) -> Angle<T> {
        Angle::from_base(untyped(self).angle(untyped(rhs)))
    }
}

impl<T: RealField, D, F: CoordinateFrame> CrossProduct<T, D, F> for Vector<T, 3, D, F> {
    #[inline]
    fn cross<E>(self, rhs: Vector<T, 3, E, F>) -> Vector<T, 3, ProductDimension<D, E>, F>
    where
        D: MultiplyDimension<E>,
    {
        untyped(self).cross(untyped(rhs)).with_dimension()
    }
}

impl<T: RealField, const N: usize, D, F: CoordinateFrame> PointMetric<T, D> for Point<T, N, D, F> {
    #[inline]
    fn distance(self, other: Self) -> Quantity<T, D> {
        VectorMetric::norm(self - other)
    }

    #[inline]
    fn distance_squared(self, other: Self) -> Quantity<T, ProductDimension<D, D>>
    where
        D: MultiplyDimension<D>,
    {
        VectorMetric::norm_squared(self - other)
    }
}

/// The same numbers for a kernel, which knows no dimension.
#[inline(always)]
fn untyped<T: Copy, const N: usize, D, F>(
    vector: Vector<T, N, D, F>,
) -> Vector<T, N, Dimensionless, F> {
    vector.with_dimension()
}
