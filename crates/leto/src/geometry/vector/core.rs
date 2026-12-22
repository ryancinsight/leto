//! Fixed-dimension geometric [`Vector`] type, constructors, and indexing.

use crate::geometry::frame::{CoordinateFrame, Unframed};
use aequitas::systems::si::dimensions::Dimensionless;
use aequitas::Quantity;
use core::fmt;
use core::marker::PhantomData;
use core::ops::{Index, IndexMut};

/// A fixed-dimension column vector in Euclidean space.
///
/// `T` is the scalar, `N` the dimension, `D` the aequitas dimension of every
/// component, and `F` the coordinate frame. `D` and `F` are zero-sized.
/// Components are stored in the canonical base unit of `D` (metres when `D`
/// is length), in the same `[T; N]` layout as an untyped vector.
///
/// [`Dimensionless`] and [`Unframed`] are the defaults, so `Vector<T, N>` is
/// the previous raw vector.
///
/// # Affine position
///
/// A vector is a displacement, not a position. Building a [`Point`](crate::geometry::Point)
/// from one is [`Point::from_displacement_from_origin`](crate::geometry::Point::from_displacement_from_origin).
/// There is no `From<Vector> for Point`.
///
/// TODO(aequitas#212): `D` is shared with `Point` because aequitas has no
/// affine length that would make a position and a displacement different
/// quantity types. The point/vector split above is the affine distinction
/// available in aequitas 0.11.0.
#[repr(transparent)]
pub struct Vector<T, const N: usize, D = Dimensionless, F = Unframed> {
    /// Components in the base unit of `D`, axis 0 first in frame `F`.
    pub(in crate::geometry) data: [T; N],
    marker: PhantomData<(D, F)>,
}

// Manual auto-trait impls. `derive` would require `D: Copy` and `F: Copy`,
// but the markers are `PhantomData` and must not constrain the dimension or
// the frame. `Copy` is exactly `T: Copy`, matching the previous raw vector.
impl<T: Copy, const N: usize, D, F> Copy for Vector<T, N, D, F> {}

impl<T: Clone, const N: usize, D, F> Clone for Vector<T, N, D, F> {
    #[inline]
    fn clone(&self) -> Self {
        Self::from_array(self.data.clone())
    }
}

impl<T: PartialEq, const N: usize, D, F> PartialEq for Vector<T, N, D, F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data
    }
}

impl<T: Eq, const N: usize, D, F> Eq for Vector<T, N, D, F> {}

impl<T: fmt::Debug, const N: usize, D, F> fmt::Debug for Vector<T, N, D, F> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Vector")
            .field("data", &self.data)
            .finish()
    }
}

/// A 2-dimensional vector.
pub type Vector2<T, D = Dimensionless, F = Unframed> = Vector<T, 2, D, F>;
/// A 3-dimensional vector.
pub type Vector3<T, D = Dimensionless, F = Unframed> = Vector<T, 3, D, F>;

impl<T, const N: usize, D, F> Vector<T, N, D, F> {
    /// Construct from components already expressed in the base unit of `D`.
    #[inline(always)]
    pub const fn from_array(data: [T; N]) -> Self {
        Self {
            data,
            marker: PhantomData,
        }
    }

    /// Borrow the base-unit components.
    ///
    /// This is the numerical boundary. The frame and dimension stay on `self`
    /// and are not recovered from the array.
    #[inline(always)]
    pub const fn as_array(&self) -> &[T; N] {
        &self.data
    }

    /// Borrow the base-unit components mutably.
    ///
    /// Each write must already be in the base unit of `D`.
    #[inline(always)]
    pub fn as_array_mut(&mut self) -> &mut [T; N] {
        &mut self.data
    }

    /// Iterate over components in axis order.
    #[inline(always)]
    pub fn iter(&self) -> core::slice::Iter<'_, T> {
        self.data.iter()
    }
}

impl<T: Copy, const N: usize, D, F> Vector<T, N, D, F> {
    /// Move out the base-unit components.
    #[inline(always)]
    pub const fn into_array(self) -> [T; N] {
        self.data
    }

    /// Keep these bits and replace the dimension marker.
    ///
    /// No unit conversion is applied. Callers that need one construct a
    /// [`Quantity`] and pass it to [`Self::from_quantities`].
    #[inline(always)]
    pub const fn with_dimension<D2>(self) -> Vector<T, N, D2, F> {
        Vector::from_array(self.data)
    }

    /// Keep these bits and replace the frame marker.
    ///
    /// This does not reorder axes. A k-j-i triple re-tagged as x-y-z is still
    /// a k-j-i triple.
    #[inline(always)]
    pub const fn with_frame<F2>(self) -> Vector<T, N, D, F2> {
        Vector::from_array(self.data)
    }
}

impl<T: Copy, const N: usize, D, F> Vector<T, N, D, F> {
    /// A vector with every component equal to `value` in the base unit of `D`.
    #[inline(always)]
    pub const fn splat(value: T) -> Self {
        Self::from_array([value; N])
    }

    /// Components as aequitas quantities in dimension `D`.
    #[inline]
    pub fn quantities(&self) -> [Quantity<T, D>; N] {
        self.data.map(Quantity::from_base)
    }
}

impl<T: Copy, const N: usize, D, F: CoordinateFrame> Vector<T, N, D, F> {
    /// Construct from one quantity per axis.
    ///
    /// Each quantity is reduced to the base unit of `D` once, here.
    #[inline]
    pub fn from_quantities(components: [Quantity<T, D>; N]) -> Self {
        Self::from_array(components.map(Quantity::into_base))
    }
}

impl<T> Vector<T, 2> {
    /// Construct an unframed dimensionless vector from `x`, `y`.
    ///
    /// A dimensioned or framed vector uses [`Self::from_array`] on
    /// `Vector<T, 2, D, F>`.
    #[inline(always)]
    pub const fn new(x: T, y: T) -> Self {
        Self::from_array([x, y])
    }
}

impl<T> Vector<T, 3> {
    /// Construct an unframed dimensionless vector from `x`, `y`, `z`.
    ///
    /// A dimensioned or framed vector uses [`Self::from_array`] on
    /// `Vector<T, 3, D, F>`.
    #[inline(always)]
    pub const fn new(x: T, y: T, z: T) -> Self {
        Self::from_array([x, y, z])
    }
}

impl<T> Vector<T, 4> {
    /// Construct an unframed dimensionless vector from `x`, `y`, `z`, `w`.
    #[inline(always)]
    pub const fn new(x: T, y: T, z: T, w: T) -> Self {
        Self::from_array([x, y, z, w])
    }
}

impl<T: Default + Copy, const N: usize, D, F: CoordinateFrame> Default for Vector<T, N, D, F> {
    #[inline(always)]
    fn default() -> Self {
        Self::splat(T::default())
    }
}

impl<T, const N: usize, D, F: CoordinateFrame> From<[T; N]> for Vector<T, N, D, F> {
    #[inline(always)]
    fn from(data: [T; N]) -> Self {
        Self::from_array(data)
    }
}

impl<T, const N: usize, D, F: CoordinateFrame> From<Vector<T, N, D, F>> for [T; N] {
    #[inline(always)]
    fn from(v: Vector<T, N, D, F>) -> Self {
        v.data
    }
}

impl<T, const N: usize, D, F> Index<usize> for Vector<T, N, D, F> {
    type Output = T;
    #[inline(always)]
    fn index(&self, i: usize) -> &T {
        &self.data[i]
    }
}

impl<T, const N: usize, D, F> IndexMut<usize> for Vector<T, N, D, F> {
    #[inline(always)]
    fn index_mut(&mut self, i: usize) -> &mut T {
        &mut self.data[i]
    }
}
