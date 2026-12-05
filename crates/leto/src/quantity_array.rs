//! Dimension-typed arrays with scalar storage and explicit numerical boundaries.

use aequitas::Quantity;
use core::marker::PhantomData;

use crate::{Array, Storage, StorageMut, VecStorage};

/// A strided array whose elements share one Aequitas dimension.
///
/// The dimension occupies no storage. Scalar views are exposed only through
/// explicitly named base-unit methods; typed reads and writes use the
/// underlying array's indexing and storage validation.
///
/// ```compile_fail
/// use aequitas::systems::si::{dimensions, quantities::Velocity};
/// use leto::{Array3, QuantityArray};
/// let mut density = QuantityArray::<f64, dimensions::MassDensity, _, 3>::from_base(
///     Array3::zeros([1, 1, 1]),
/// );
/// density.set([0, 0, 0], Velocity::from_base(1500.0));
/// ```
#[repr(transparent)]
#[derive(Debug, Clone)]
pub struct QuantityArray<T, D, S, const N: usize> {
    values: Array<T, S, N>,
    dimension: PhantomData<D>,
}

/// Owned, rank-three quantity array.
pub type QuantityField<D, T = f64> = QuantityArray<T, D, VecStorage<T>, 3>;

impl<T, D, S, const N: usize> QuantityArray<T, D, S, N> {
    /// Adopt an array whose readings are already in the dimension's canonical units.
    #[must_use]
    pub const fn from_base(values: Array<T, S, N>) -> Self {
        Self {
            values,
            dimension: PhantomData,
        }
    }

    /// Borrow the unchanged scalar array for a numerical execution boundary.
    #[must_use]
    pub const fn as_base_array(&self) -> &Array<T, S, N> {
        &self.values
    }

    /// Borrow the scalar array mutably at an explicit numerical execution boundary.
    pub fn as_base_array_mut(&mut self) -> &mut Array<T, S, N> {
        &mut self.values
    }

    /// Recover the underlying array without allocation or copying.
    #[must_use]
    pub fn into_base_array(self) -> Array<T, S, N> {
        self.values
    }
}

impl<T: Copy, D, S: Storage<T>, const N: usize> QuantityArray<T, D, S, N> {
    /// Read a typed sample, returning `None` outside the logical shape.
    #[must_use]
    pub fn try_get(&self, index: [usize; N]) -> Option<Quantity<T, D>> {
        self.values
            .get(index)
            .ok()
            .copied()
            .map(Quantity::from_base)
    }

    /// Read a typed sample.
    ///
    /// # Panics
    /// Panics when the index is outside the logical array shape.
    #[must_use]
    pub fn get(&self, index: [usize; N]) -> Quantity<T, D> {
        Quantity::from_base(self.values[index])
    }
}

impl<T: Copy, D, S: StorageMut<T>, const N: usize> QuantityArray<T, D, S, N> {
    /// Write a typed sample.
    ///
    /// # Panics
    /// Panics when the index is outside the logical array shape.
    pub fn set(&mut self, index: [usize; N], value: Quantity<T, D>) {
        self.values[index] = value.into_base();
    }

    /// Fill every physical storage slot with one typed reading, matching
    /// `Array::fill` (not a logical-view fill for arbitrary strided storage).
    pub fn fill(&mut self, value: Quantity<T, D>) {
        self.values.fill(value.into_base());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Array2, Array3};
    use aequitas::systems::si::{
        dimensions,
        quantities::{MassDensity, Velocity},
    };

    #[test]
    fn typed_point_reads_and_writes_share_scalar_storage() {
        let raw = Array3::from_elem([2, 2, 2], 1000.0_f64);
        let pointer = raw.as_slice().expect("dense").as_ptr();
        let mut field = QuantityField::<dimensions::MassDensity>::from_base(raw);
        field.set([1, 0, 1], MassDensity::from_base(1.204));
        assert_eq!(field.get([1, 0, 1]), MassDensity::from_base(1.204));
        assert!(field.try_get([2, 0, 0]).is_none());
        assert_eq!(
            field.as_base_array().as_slice().expect("dense").as_ptr(),
            pointer
        );
        field.fill(MassDensity::from_base(900.0));
        assert_eq!(field.get([0, 0, 0]), MassDensity::from_base(900.0));
        assert_eq!(
            field.into_base_array().as_slice().expect("dense").as_ptr(),
            pointer
        );
    }

    #[test]
    fn generic_rank_and_scalar() {
        let mut field = QuantityArray::<f32, dimensions::Velocity, _, 2>::from_base(
            Array2::from_elem([2, 3], 1500.0),
        );
        field.set([1, 2], Velocity::from_base(343.0));
        assert_eq!(field.get([1, 2]), Velocity::from_base(343.0));
        assert_eq!(
            core::mem::size_of_val(&field),
            core::mem::size_of::<Array2<f32>>()
        );
    }
}
