//! Grid spacing as an aequitas length.
//!
//! Constructors take [`Length`] (and, in 3-D, a struct with named `x`, `y` and
//! `z` fields) and reduce it to metres once. Stencil kernels keep the raw
//! base-unit scalar they already used.

use aequitas::systems::si::quantities::{Length, ReciprocalLength};
use eunomia::{NumericElement, RealField};

/// A physical spacing or inverse must be ordered, positive and finite.
/// Comparing with zero alone admits positive infinity, and a rejection
/// test using only `<=` also admits NaN. Preserve supplied bits by
/// validating directly in the operator's scalar precision.
#[inline]
pub(super) fn finite_positive<T: RealField>(values: &[T; 3]) -> bool {
    values
        .iter()
        .all(|&v| v.is_finite() && v > <T as NumericElement>::ZERO)
}

/// Per-axis spacing of a 3-D Cartesian grid, in frame order x, y, z.
///
/// The fields have distinct names, so a call site cannot pass a z spacing as
/// the x spacing without writing that name. Axis 0 of a leto volume is x.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spacing3<T> {
    /// Spacing along x (axis 0).
    pub x: Length<T>,
    /// Spacing along y (axis 1).
    pub y: Length<T>,
    /// Spacing along z (axis 2).
    pub z: Length<T>,
}

impl<T> Spacing3<T> {
    /// Spacing whose components are already [`Length`] values.
    #[inline]
    #[must_use]
    pub const fn new(x: Length<T>, y: Length<T>, z: Length<T>) -> Self {
        Self { x, y, z }
    }

    /// Spacing from components already expressed in metres.
    ///
    /// `x`, `y` and `z` are the axis names. This is the boundary used by tests
    /// and by callers whose numbers are already in the SI base unit.
    #[inline]
    #[must_use]
    pub const fn from_metres(x: T, y: T, z: T) -> Self {
        Self::new(
            Length::from_base(x),
            Length::from_base(y),
            Length::from_base(z),
        )
    }

    /// `[x, y, z]` in metres. Index 0 is x, not a k-j-i tensor axis.
    #[inline]
    #[must_use]
    pub fn from_metres_array([x, y, z]: [T; 3]) -> Self {
        Self::from_metres(x, y, z)
    }
}

impl<T: Copy> Spacing3<T> {
    /// Metres on x, y, z, the values a stencil multiplies by.
    #[inline]
    #[must_use]
    pub fn metres(self) -> [T; 3] {
        [self.x.into_base(), self.y.into_base(), self.z.into_base()]
    }
}

/// Per-axis reciprocal spacing, in x, y, z order.
///
/// This is the value an accelerator parameter block stores as `1/Δ`. It is
/// not recomputed from [`Spacing3`] on the way in, so a block rebuilt from
/// the stored reciprocals keeps those bits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InverseSpacing3<T> {
    /// `1/Δx`.
    pub x: ReciprocalLength<T>,
    /// `1/Δy`.
    pub y: ReciprocalLength<T>,
    /// `1/Δz`.
    pub z: ReciprocalLength<T>,
}

impl<T> InverseSpacing3<T> {
    /// Reciprocal spacing from components already expressed in inverse metres.
    #[inline]
    #[must_use]
    pub const fn from_per_metre(x: T, y: T, z: T) -> Self {
        Self {
            x: ReciprocalLength::from_base(x),
            y: ReciprocalLength::from_base(y),
            z: ReciprocalLength::from_base(z),
        }
    }

    /// `[1/Δx, 1/Δy, 1/Δz]` in inverse metres.
    #[inline]
    #[must_use]
    pub fn from_per_metre_array([x, y, z]: [T; 3]) -> Self {
        Self::from_per_metre(x, y, z)
    }
}

impl<T: Copy> InverseSpacing3<T> {
    /// Inverse metres on x, y, z.
    #[inline]
    #[must_use]
    pub fn per_metre(self) -> [T; 3] {
        [self.x.into_base(), self.y.into_base(), self.z.into_base()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::units::Millimeter;

    #[test]
    fn millimetre_spacing_is_the_metre_base() {
        let spacing = Spacing3::new(
            Length::from_unit::<Millimeter>(1000.0_f64),
            Length::from_unit::<Millimeter>(500.0),
            Length::from_base(0.25),
        );
        assert_eq!(spacing.metres(), [1.0, 0.5, 0.25]);
        assert_eq!(
            Spacing3::from_metres(1.0, 0.5, 0.25).metres(),
            spacing.metres()
        );
    }

    #[test]
    fn inverse_spacing_round_trips_the_base_scalar() {
        let inverse = InverseSpacing3::from_per_metre(2.0_f64, 4.0, 8.0);
        assert_eq!(inverse.per_metre(), [2.0, 4.0, 8.0]);
    }
}
