//! Rigid-body transforms: [`Translation3`] and [`Isometry3`].

use super::frame::{CoordinateFrame, Unframed};
use super::{Point3, UnitQuaternion, Vector, Vector3};
use aequitas::systems::si::dimensions::Dimensionless;
use core::fmt;
use eunomia::RealField;

/// A pure translation in 3-space.
///
/// `D` and `F` match the displacement being applied. A translation in one
/// frame does not apply to a point in another.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: serde::Serialize",
        deserialize = "T: serde::Deserialize<'de> + Copy + Default"
    ))
)]
#[repr(transparent)]
pub struct Translation3<T, D = Dimensionless, F = Unframed> {
    /// Translation vector.
    pub vector: Vector3<T, D, F>,
}

impl<T: Copy, D, F> Copy for Translation3<T, D, F> {}

impl<T: Clone, D, F> Clone for Translation3<T, D, F> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            vector: self.vector.clone(),
        }
    }
}

impl<T: PartialEq, D, F> PartialEq for Translation3<T, D, F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.vector == other.vector
    }
}

impl<T: Eq, D, F> Eq for Translation3<T, D, F> {}

impl<T: fmt::Debug, D, F> fmt::Debug for Translation3<T, D, F> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Translation3")
            .field("vector", &self.vector)
            .finish()
    }
}

impl<T> Translation3<T> {
    /// Construct an unframed dimensionless translation from base-unit components.
    ///
    /// A dimensioned translation uses [`Self::from_vector`] on
    /// `Translation3<T, D, F>`.
    #[inline(always)]
    pub const fn new(x: T, y: T, z: T) -> Self {
        Self::from_vector(Vector3::from_array([x, y, z]))
    }
}

impl<T, D, F: CoordinateFrame> Translation3<T, D, F> {
    /// Wrap a translation vector.
    #[inline(always)]
    pub const fn from_vector(vector: Vector3<T, D, F>) -> Self {
        Self { vector }
    }
}

/// A direct (orientation-preserving) rigid-body transform: a rotation followed
/// by a translation, `p ↦ R·p + t`.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: serde::Serialize",
        deserialize = "T: serde::Deserialize<'de> + Copy + Default"
    ))
)]
#[repr(C)]
pub struct Isometry3<T, D = Dimensionless, F = Unframed> {
    /// Rotation component, in frame `F`.
    pub rotation: UnitQuaternion<T, F>,
    /// Translation component, in dimension `D` and frame `F`.
    pub translation: Vector3<T, D, F>,
}

impl<T: Copy, D, F> Copy for Isometry3<T, D, F> {}

impl<T: Clone, D, F> Clone for Isometry3<T, D, F> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            rotation: self.rotation.clone(),
            translation: self.translation.clone(),
        }
    }
}

impl<T: PartialEq, D, F> PartialEq for Isometry3<T, D, F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.rotation == other.rotation && self.translation == other.translation
    }
}

impl<T: Eq, D, F> Eq for Isometry3<T, D, F> {}

impl<T: fmt::Debug, D, F> fmt::Debug for Isometry3<T, D, F> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Isometry3")
            .field("rotation", &self.rotation)
            .field("translation", &self.translation)
            .finish()
    }
}

impl<T: RealField, D, F: CoordinateFrame> Isometry3<T, D, F> {
    /// The identity transform.
    #[inline]
    pub fn identity() -> Self {
        Self {
            rotation: UnitQuaternion::identity(),
            translation: Vector::zeros(),
        }
    }

    /// Construct from a translation and a rotation (rotation applied first).
    #[inline]
    pub fn from_parts(translation: Translation3<T, D, F>, rotation: UnitQuaternion<T, F>) -> Self {
        Self {
            rotation,
            translation: translation.vector,
        }
    }

    /// Apply to a point: `R·p + t`.
    ///
    /// The point must carry the same dimension and frame as the translation.
    #[inline]
    pub fn transform_point(self, p: Point3<T, D, F>) -> Point3<T, D, F> {
        Point3::from_coords(self.rotation.transform_vector(p.coords) + self.translation)
    }

    /// Apply to a vector: rotation only (vectors are translation-invariant).
    #[inline]
    pub fn transform_vector(self, v: Vector3<T, D, F>) -> Vector3<T, D, F> {
        self.rotation.transform_vector(v)
    }

    /// The inverse transform, `p ↦ Rᵀ·(p − t)`.
    #[inline]
    pub fn inverse(self) -> Self {
        let inv_rot = self.rotation.inverse();
        Self {
            rotation: inv_rot,
            translation: -inv_rot.transform_vector(self.translation),
        }
    }
}

impl<T: RealField, D, F: CoordinateFrame> Default for Isometry3<T, D, F> {
    #[inline]
    fn default() -> Self {
        Self::identity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Unit, Vector};
    use aequitas::systems::si::quantities::Angle;

    #[test]
    fn transform_point_rotates_then_translates() {
        let z = Unit::new_normalize(Vector::from_array([0.0_f64, 0.0, 1.0]));
        let rot =
            UnitQuaternion::from_axis_angle(z, Angle::from_base(core::f64::consts::FRAC_PI_2));
        let iso = Isometry3::from_parts(Translation3::new(10.0, 0.0, 0.0), rot);
        // x=(1,0,0) rotates to (0,1,0), then +translation (10,0,0) → (10,1,0)
        let p = iso.transform_point(Point3::from_array([1.0, 0.0, 0.0]));
        assert!((p.coords.data[0] - 10.0).abs() < 1e-12);
        assert!((p.coords.data[1] - 1.0).abs() < 1e-12);
        assert!(p.coords.data[2].abs() < 1e-12);
    }

    #[test]
    fn inverse_round_trips() {
        let axis = Unit::new_normalize(Vector::from_array([1.0_f64, 1.0, 1.0]));
        let iso = Isometry3::from_parts(
            Translation3::new(3.0, -2.0, 5.0),
            UnitQuaternion::from_axis_angle(axis, Angle::from_base(0.9)),
        );
        let p = Point3::from_array([2.0_f64, -1.0, 4.0]);
        let round = iso.inverse().transform_point(iso.transform_point(p));
        for k in 0..3 {
            assert!((round.coords.data[k] - p.coords.data[k]).abs() < 1e-10);
        }
    }
}
