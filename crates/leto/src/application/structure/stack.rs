use crate::application::array::Array;
use crate::application::view::{ArrayView, ArrayViewMut};
use crate::domain::error::{LetoError, Result};
use crate::domain::insert_axis::InsertAxis;
use crate::domain::remove_axis::RankMarker;
use crate::infrastructure::storage::VecStorage;

/// Stack equal-shaped rank-`N` views along a new `axis`, producing rank `M = N + 1`.
///
/// All inputs must share the same shape. The new axis has length equal to the
/// number of inputs and is inserted at position `axis` (valid range `0..=N`).
/// Output is C-contiguous, written in logical row-major order. The output rank
/// `M` is resolved at compile time through [`InsertAxis`]; call as
/// `stack::<T, N, M>(..)` where `M == N + 1`.
///
/// # Errors
/// Invalid shapes, axes or source spans are rejected. An unrepresentable
/// output byte count returns [`LetoError::Overflow`] before allocation.
pub fn stack<T, const N: usize, const M: usize>(
    inputs: &[ArrayView<'_, T, N>],
    axis: usize,
) -> Result<Array<T, VecStorage<T>, M>>
where
    T: Clone,
    RankMarker<N>: InsertAxis<N, LargerShape = [usize; M]>,
{
    super::assemble::owned(inputs, axis, validated_shape(inputs, axis)?)
}

/// Stack equal-shaped rank-`N` views along a new `axis` into caller-owned
/// rank-`M` `output`, where `M = N + 1`.
///
/// The direct-output dual of [`stack`]: elements flow from the inputs into
/// `output` without an intermediate owned element array. The traversal
/// uses fixed-rank state. Every input must share
/// the same shape; `axis` ranges over `0..=N`; `output`'s `axis` extent must
/// equal the input count and every other output dimension must match the
/// inputs' shared shape with the `axis` lane skipped. `output`'s layout must
/// be injective, since every output element is written exactly once.
///
/// C-dense inputs with C-dense output copy lane-wise; every other layout
/// copies in logical row-major order. `output` must not alias any input.
///
/// Invalid source storage is rejected before writing any element.
///
/// # Errors
///
/// Returns [`LetoError::StorageError`] when no input is given,
/// [`LetoError::ShapeMismatch`] when the inputs disagree or `output`'s shape
/// misses the stacked shape, and whatever
/// [`ArrayViewMut::try_iter_mut`] reports when `output`'s layout aliases.
pub fn stack_into<T, const N: usize, const M: usize>(
    inputs: &[ArrayView<'_, T, N>],
    axis: usize,
    output: &mut ArrayViewMut<'_, T, M>,
) -> Result<()>
where
    T: Clone,
    RankMarker<N>: InsertAxis<N, LargerShape = [usize; M]>,
{
    super::assemble::into(inputs, axis, validated_shape(inputs, axis)?, output)
}

fn validated_shape<T, const N: usize, const M: usize>(
    inputs: &[ArrayView<'_, T, N>],
    axis: usize,
) -> Result<[usize; M]>
where
    RankMarker<N>: InsertAxis<N, LargerShape = [usize; M]>,
{
    let Some((first, rest)) = inputs.split_first() else {
        return Err(LetoError::StorageError {
            reason: "stack requires at least one input".to_string(),
        });
    };

    let base_shape = first.shape();
    for view in rest {
        if view.shape() != base_shape {
            return Err(LetoError::ShapeMismatch {
                lhs: base_shape.to_vec(),
                rhs: view.shape().to_vec(),
            });
        }
    }

    let out_shape = RankMarker::<N>.insert_shape(base_shape, axis, inputs.len())?;
    Ok(out_shape)
}
