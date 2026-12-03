//! Build CSR and CSC buffers from a dense view in logical index order.

use super::compressed::{counts_to_starts, ends_to_offsets};
use crate::domain::scalar::Scalar;
use leto::ArrayView2;

/// On large opposite-order inputs, stream through physical runs instead of
/// rereading cache lines for each compressed run.
const MIN_STREAMING_ELEMENTS: usize = 512 * 1024;
const MIN_STREAMING_AXIS: usize = 128;

pub(super) fn compress_dense<T: Scalar, const MAJOR: usize>(
    matrix: &ArrayView2<'_, T>,
) -> (Vec<T>, Vec<usize>, Vec<usize>) {
    let [major_len, minor_len] = axes::<MAJOR, _>(matrix.shape());
    let [major_stride, minor_stride] = axes::<MAJOR, _>(matrix.strides());
    if major_len == 0 || minor_len == 0 {
        return (Vec::new(), Vec::new(), vec![0; major_len + 1]);
    }

    let matching_order = if MAJOR == 0 {
        matrix.as_slice()
    } else if matrix.is_f_dense() {
        matrix.as_slice_memory_order()
    } else {
        None
    };
    if major_stride == 1
        && major_len >= MIN_STREAMING_AXIS
        && minor_len >= MIN_STREAMING_AXIS
        && major_len.saturating_mul(minor_len) >= MIN_STREAMING_ELEMENTS
    {
        if let Some(dense) = matrix.as_slice_memory_order() {
            return compress_opposite_order(dense, major_len);
        }
    }

    let mut values = Vec::new();
    let mut indices = Vec::new();
    let mut offsets = Vec::with_capacity(major_len + 1);
    offsets.push(0);
    if let Some(dense) = matching_order {
        for major in 0..major_len {
            let base = major * minor_len;
            append_nonzeros(
                dense[base..base + minor_len].iter().copied(),
                &mut values,
                &mut indices,
            );
            offsets.push(values.len());
        }
        return (values, indices, offsets);
    }

    let data = matrix.data();
    let mut start = matrix.offset();
    for _ in 0..major_len {
        let mut position = start;
        let run = (0..minor_len).map(|_| {
            let value = data[position];
            // A final stride can go beyond the storage and is never read.
            position = position.wrapping_add_signed(minor_stride);
            value
        });
        append_nonzeros(run, &mut values, &mut indices);
        offsets.push(values.len());
        start = start.wrapping_add_signed(major_stride);
    }
    (values, indices, offsets)
}

#[inline]
fn axes<const MAJOR: usize, T: Copy>(axes: [T; 2]) -> [T; 2] {
    [axes[MAJOR], axes[1 - MAJOR]]
}

#[inline]
fn append_nonzeros<T: Scalar>(
    run: impl Iterator<Item = T>,
    values: &mut Vec<T>,
    indices: &mut Vec<usize>,
) {
    for (index, value) in run.enumerate() {
        if value != T::ZERO {
            values.push(value);
            indices.push(index);
        }
    }
}

/// The fast axis of the dense input is the major axis of the output. Count
/// in physical order to allocate exactly once per output buffer. Then walk
/// the same order, appending ascending logical minor indices to each run.
fn compress_opposite_order<T: Scalar>(
    dense: &[T],
    major_len: usize,
) -> (Vec<T>, Vec<usize>, Vec<usize>) {
    let mut offsets = vec![0; major_len + 1];
    for run in dense.chunks_exact(major_len) {
        for (count, &value) in offsets.iter_mut().zip(run) {
            *count += usize::from(value != T::ZERO);
        }
    }
    let nnz = counts_to_starts(&mut offsets);
    if nnz > dense.len() / 4 {
        // With many nonzeros, keeping output writes sequential is cheaper
        // than scattering to every run on each input row or column.
        let mut values = Vec::with_capacity(nnz);
        let mut indices = Vec::with_capacity(nnz);
        for major in 0..major_len {
            append_nonzeros(
                dense[major..].iter().step_by(major_len).copied(),
                &mut values,
                &mut indices,
            );
        }
        return (values, indices, offsets);
    }

    let mut values = vec![T::ZERO; nnz];
    let mut indices = vec![0; nnz];
    if nnz > 0 {
        for (minor, run) in dense.chunks_exact(major_len).enumerate() {
            for (slot, &value) in offsets.iter_mut().zip(run) {
                if value != T::ZERO {
                    values[*slot] = value;
                    indices[*slot] = minor;
                    *slot += 1;
                }
            }
        }
        ends_to_offsets(&mut offsets);
    }
    (values, indices, offsets)
}
