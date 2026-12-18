//! [`Unit`] — a vector carrying the type-level invariant that its norm is 1.

use super::frame::Unframed;
use super::Vector;
use aequitas::systems::si::dimensions::Dimensionless;
use core::fmt;
use eunomia::RealField;

/// A wrapper guaranteeing its inner [`Vector`] has unit length.
///
/// The stored components are dimensionless. The frame `F` is the frame of the
/// vector that was normalized. Construct through [`Unit::new_normalize`]
/// (normalizes) or [`Unit::try_new`] (rejects near-zero input);
/// [`Unit::new_unchecked`] trusts the caller.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: serde::Serialize",
        deserialize = "T: serde::Deserialize<'de> + Copy + Default"
    ))
)]
#[repr(transparent)]
pub struct Unit<T, const N: usize, F = Unframed> {
    value: Vector<T, N, Dimensionless, F>,
}

impl<T: Copy, const N: usize, F> Copy for Unit<T, N, F> {}

impl<T: Clone, const N: usize, F> Clone for Unit<T, N, F> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            value: self.value.clone(),
        }
    }
}

impl<T: PartialEq, const N: usize, F> PartialEq for Unit<T, N, F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<T: Eq, const N: usize, F> Eq for Unit<T, N, F> {}

impl<T: fmt::Debug, const N: usize, F> fmt::Debug for Unit<T, N, F> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Unit")
            .field("value", &self.value)
            .finish()
    }
}

/// A 2-dimensional unit vector.
pub type UnitVector2<T, F = Unframed> = Unit<T, 2, F>;
/// A 3-dimensional unit vector.
pub type UnitVector3<T, F = Unframed> = Unit<T, 3, F>;

impl<T, const N: usize, F> Unit<T, N, F> {
    /// Wrap a dimensionless vector asserted by the caller to already be unit length.
    #[inline(always)]
    pub const fn new_unchecked(value: Vector<T, N, Dimensionless, F>) -> Self {
        Self { value }
    }

    /// The inner vector (guaranteed unit length).
    #[inline(always)]
    pub fn into_inner(self) -> Vector<T, N, Dimensionless, F> {
        self.value
    }

    /// Borrow the inner unit vector.
    #[inline(always)]
    pub fn as_vector(&self) -> &Vector<T, N, Dimensionless, F> {
        &self.value
    }
}

impl<T: RealField, const N: usize> Unit<T, N> {
    /// Normalize an unframed dimensionless `v` to unit length.
    ///
    /// As with [`Vector::normalize`], a zero-length input yields a non-finite
    /// result; use [`Unit::try_new`] to reject it. A framed or dimensioned
    /// vector uses [`Vector::into_unit`](crate::geometry::Vector::into_unit).
    #[inline]
    pub fn new_normalize(v: Vector<T, N>) -> Self {
        v.into_unit()
    }

    /// Normalize `v`, returning `None` if `‖v‖ ≤ min_norm`.
    #[inline]
    pub fn try_new(v: Vector<T, N>, min_norm: T) -> Option<Self> {
        if v.norm() > min_norm {
            Some(v.into_unit())
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_and_invariant() {
        let u = Unit::new_normalize(Vector::from_array([3.0_f64, 4.0, 0.0]));
        assert!((u.as_vector().norm() - 1.0).abs() < 1e-12);
        assert!((u.as_vector().data[0] - 0.6).abs() < 1e-12);
        assert!((u.as_vector().data[1] - 0.8).abs() < 1e-12);
        // try_new rejects near-zero
        assert!(Unit::try_new(Vector::from_array([0.0_f64, 0.0, 0.0]), 1e-9).is_none());
        assert!(Unit::try_new(Vector::from_array([1.0_f64, 0.0, 0.0]), 1e-9).is_some());
    }
}
