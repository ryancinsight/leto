use crate::application::array::Array;
use crate::application::view::{ArrayView, ArrayViewMut};
use crate::domain::error::{LetoError, Result};
use crate::infrastructure::storage::VecStorage;

/// Concatenate views along an existing `axis`, allocating C-contiguous output.
///
/// Every input must share the same shape on all axes except `axis`. The output
/// axis length is the sum of the inputs' lengths along `axis`. Output values
/// are written exactly once in row-major order.
///
/// # Errors
/// Invalid shapes, axes or source spans are rejected. An unrepresentable
/// output byte count returns [`LetoError::Overflow`] before allocation.
pub fn concat<T: Clone, const N: usize>(
    inputs: &[ArrayView<'_, T, N>],
    axis: usize,
) -> Result<Array<T, VecStorage<T>, N>> {
    super::assemble::owned(inputs, axis, validated_shape(inputs, axis)?)
}

/// Concatenate views along an existing `axis` into caller-owned `output`.
///
/// The direct-output dual of [`concat()`]: elements flow from the inputs into
/// `output` without an intermediate owned element array. The traversal
/// uses fixed-rank state. `output`'s shape must
/// equal the concatenated shape (inputs agreeing on every axis but `axis`,
/// `axis` extent equal to the sum of the inputs' extents there); its layout
/// must be injective, since every output element is written exactly once.
///
/// C-dense inputs with C-dense output copy block-wise; every other layout
/// (transposed, sliced, or offset views on either side) copies in logical
/// row-major order. `output` must not alias any input.
///
/// Invalid source storage is rejected before writing any element.
///
/// # Errors
///
/// Returns [`LetoError::StorageError`] when `axis` is out of bounds or no
/// input is given, [`LetoError::ShapeMismatch`] when the inputs disagree off
/// `axis` or `output`'s shape misses the concatenated shape, [`LetoError::Overflow`]
/// when the concatenated extent is unrepresentable, and whatever
/// [`ArrayViewMut::try_iter_mut`] reports when `output`'s layout aliases.
pub fn concat_into<T: Clone, const N: usize>(
    inputs: &[ArrayView<'_, T, N>],
    axis: usize,
    output: &mut ArrayViewMut<'_, T, N>,
) -> Result<()> {
    super::assemble::into(inputs, axis, validated_shape(inputs, axis)?, output)
}

fn validated_shape<T, const N: usize>(
    inputs: &[ArrayView<'_, T, N>],
    axis: usize,
) -> Result<[usize; N]> {
    if axis >= N {
        return Err(LetoError::StorageError {
            reason: format!("concat axis {axis} is out of bounds for rank {N}"),
        });
    }
    let Some((first, rest)) = inputs.split_first() else {
        return Err(LetoError::StorageError {
            reason: "concat requires at least one input".to_string(),
        });
    };

    let mut out_shape = first.shape();
    let mut axis_total = first.shape()[axis];
    for view in rest {
        let shape = view.shape();
        for (d, (&a, &b)) in out_shape.iter().zip(shape.iter()).enumerate() {
            if d != axis && a != b {
                return Err(LetoError::ShapeMismatch {
                    lhs: out_shape.to_vec(),
                    rhs: shape.to_vec(),
                });
            }
        }
        axis_total = axis_total
            .checked_add(shape[axis])
            .ok_or(LetoError::Overflow {
                reason: "concatenated axis extent",
            })?;
    }
    out_shape[axis] = axis_total;

    Ok(out_shape)
}
