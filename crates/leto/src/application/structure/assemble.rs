//! Owned joins share a single row-major traversal. The public storage type
//! requires one Vec. Its length tracks the initialized prefix through unwind,
//! so no parallel drop guard or per-input cursor allocation is necessary.
use crate::application::array::Array;
use crate::application::constructors::increment_index;
use crate::application::iter::element::odometer_step;
use crate::application::view::{ArrayView, ArrayViewMut};
use crate::domain::error::{LetoError, Result};
use crate::domain::layout::Layout;
use crate::infrastructure::storage::VecStorage;

fn validate_sources<T, const N: usize>(inputs: &[ArrayView<'_, T, N>]) -> Result<bool> {
    let mut dense = true;
    for input in inputs {
        let layout = input.layout();
        layout.validate_storage_len(input.data().len())?;
        dense &= layout.is_c_dense();
    }
    Ok(dense)
}

pub(super) fn owned<T: Clone, const N: usize, const M: usize>(
    inputs: &[ArrayView<'_, T, N>],
    axis: usize,
    shape: [usize; M],
) -> Result<Array<T, VecStorage<T>, M>> {
    let layout = Layout::c_contiguous(shape)?;
    if layout.size() == 0 {
        return Array::new(layout, VecStorage::new(Vec::new()));
    }
    let dense = validate_sources(inputs)?;
    // A single broadcast element can describe a valid input even when
    // materializing the output would exceed the isize byte limit.
    std::alloc::Layout::array::<T>(layout.size()).map_err(|_| LetoError::Overflow {
        reason: "structural join output byte count",
    })?;
    let mut values = Vec::with_capacity(layout.size());
    visit(inputs, axis, shape, dense, |block| match block {
        [only] => values.push(only.clone()),
        _ => values.extend_from_slice(block),
    });
    Array::new(layout, VecStorage::new(values))
}

pub(super) fn into<T: Clone, const N: usize, const M: usize>(
    inputs: &[ArrayView<'_, T, N>],
    axis: usize,
    shape: [usize; M],
    output: &mut ArrayViewMut<'_, T, M>,
) -> Result<()> {
    if output.shape() != shape {
        return Err(LetoError::ShapeMismatch {
            lhs: shape.to_vec(),
            rhs: output.shape().to_vec(),
        });
    }
    if shape.contains(&0) {
        return Ok(());
    }
    let dense = validate_sources(inputs)?;
    if let Some(dst) = output.as_mut_slice() {
        let mut start = 0;
        visit(inputs, axis, shape, dense, |block| {
            let end = start + block.len();
            dst[start..end].clone_from_slice(block);
            start = end;
        });
        return Ok(());
    }
    // Prove destination bounds and injectivity before writing the first slot.
    let mut slots = output.reborrow().try_iter_mut()?;
    visit(inputs, axis, shape, dense, |block| {
        for value in block {
            *slots.next().expect("validated join covers the destination") = value.clone();
        }
    });
    Ok(())
}

/// For each common prefix, concat consumes each input's full axis width,
/// stack one inserted lane. Summing these widths gives the output extent,
/// so each prefix contributes exactly extent times suffix elements in order.
/// The two operations differ only in the compile-time relation between ranks.
fn visit<T, const N: usize, const M: usize>(
    inputs: &[ArrayView<'_, T, N>],
    axis: usize,
    shape: [usize; M],
    dense: bool,
    mut emit: impl FnMut(&[T]),
) {
    let outer = shape[..axis].iter().product::<usize>();
    let inner = shape[axis + 1..].iter().product::<usize>();
    let mut prefix = [0; N];
    let mut limits = [1; N];
    limits[..axis].copy_from_slice(&shape[..axis]);
    // A trailing stack axis interleaves one element from each input.
    // Keep the block length statically one, without per-element slice copies.
    if axis == N {
        // Binary stacks can retain both input cursors inline. For a dynamic
        // input count keep only the shared logical prefix.
        if let Some(pair) = inputs.as_array::<2>() {
            interleave(pair.each_ref().map(ArrayView::iter), outer, emit);
            return;
        }
    }
    for row in 0..outer {
        for input in inputs {
            let width = if N == M { input.shape()[axis] } else { 1 };
            let count = width * inner;
            if count == 0 {
                continue;
            }
            let source = input.layout();
            if count == 1 {
                let offset = if dense {
                    source.offset() + row
                } else {
                    source.validated_offset(prefix)
                };
                emit(std::slice::from_ref(&input.data()[offset]));
            } else if dense || source.is_c_dense() {
                let start = source.offset() + row * count;
                emit(&input.data()[start..start + count]);
            } else {
                let mut index = prefix;
                let mut offset = source.validated_offset(index);
                for _ in 0..count {
                    emit(std::slice::from_ref(&input.data()[offset]));
                    odometer_step(&mut index, &source.shape(), &source.strides(), &mut offset);
                }
            }
        }
        if !dense {
            increment_index(&mut prefix, &limits);
        }
    }
}

#[inline]
fn interleave<'a, T: 'a, const K: usize>(
    mut cursors: [impl Iterator<Item = &'a T>; K],
    outer: usize,
    mut emit: impl FnMut(&[T]),
) {
    for _ in 0..outer {
        for cursor in &mut cursors {
            emit(std::slice::from_ref(
                cursor.next().expect("validated input length"),
            ));
        }
    }
}
