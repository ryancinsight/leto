//! Min, max, argmin, and argmax reductions over N-dimensional strided arrays.

use crate::application::array::Array;
use crate::application::index::index_from_flat;
mod axis;
use crate::application::reduction::iter_elements;
use crate::domain::error::{LetoError, Result};
use crate::domain::layout::Layout;
use crate::domain::remove_axis::{RankMarker, RemoveAxis};
use crate::infrastructure::storage::{Storage, VecStorage};

// ── All-reduce ────────────────────────────────────────────────────────────────

/// Minimum element of `arr`.
///
/// Uses `PartialOrd`; the first element that compares less replaces the
/// running minimum. NaN behaviour depends on the concrete type's `PartialOrd`.
///
/// # Errors
/// Returns `Err` if `arr` is empty.
pub fn min_all<T, S, const N: usize>(arr: &Array<T, S, N>) -> Result<T>
where
    T: PartialOrd + Copy,
    S: Storage<T>,
{
    if arr.size() == 0 {
        return Err(LetoError::StorageError {
            reason: "reduction over empty array is undefined".to_string(),
        });
    }
    let view = arr.view();
    let mut it = iter_elements(&view);
    let mut acc = *it.next().expect("non-empty array has at least one element");
    for elem in it {
        if *elem < acc {
            acc = *elem;
        }
    }
    Ok(acc)
}

/// Maximum element of `arr`.
///
/// # Errors
/// Returns `Err` if `arr` is empty.
pub fn max_all<T, S, const N: usize>(arr: &Array<T, S, N>) -> Result<T>
where
    T: PartialOrd + Copy,
    S: Storage<T>,
{
    if arr.size() == 0 {
        return Err(LetoError::StorageError {
            reason: "reduction over empty array is undefined".to_string(),
        });
    }
    let view = arr.view();
    let mut it = iter_elements(&view);
    let mut acc = *it.next().expect("non-empty array has at least one element");
    for elem in it {
        if *elem > acc {
            acc = *elem;
        }
    }
    Ok(acc)
}

/// Multi-index of the minimum element of the whole array (leto-stats
/// `argmin` parity).
///
/// Returns the N-dimensional index `[usize; N]` of the smallest element in
/// logical row-major order. On ties the **first** (lowest row-major index)
/// occurrence wins, matching leto-stats. The companion [`min_all`] returns
/// the value at this index.
///
/// # Errors
/// [`LetoError`] if `arr` is empty.
pub fn argmin_all<T, S, const N: usize>(arr: &Array<T, S, N>) -> Result<[usize; N]>
where
    T: PartialOrd + Copy,
    S: Storage<T>,
{
    arg_reduce_all(arr, |best, candidate| candidate < best)
}

/// Multi-index of the maximum element of the whole array (leto-stats
/// `argmax` parity).
///
/// Returns the N-dimensional index `[usize; N]` of the largest element in
/// logical row-major order. On ties the **first** occurrence wins. The
/// companion [`max_all`] returns the value at this index.
///
/// # Errors
/// [`LetoError`] if `arr` is empty.
pub fn argmax_all<T, S, const N: usize>(arr: &Array<T, S, N>) -> Result<[usize; N]>
where
    T: PartialOrd + Copy,
    S: Storage<T>,
{
    arg_reduce_all(arr, |best, candidate| candidate > best)
}

// ── Axis-reduce ───────────────────────────────────────────────────────────────

/// Minimum along `axis`, reducing rank by one.
///
/// # Errors
/// Returns `Err` for an invalid or empty axis or unrepresentable output storage.
pub fn min_axis<T, S, const N: usize, const M: usize>(
    arr: &Array<T, S, N>,
    axis: usize,
) -> Result<Array<T, VecStorage<T>, M>>
where
    T: PartialOrd + Copy,
    S: Storage<T>,
    RankMarker<N>: RemoveAxis<N, SmallerShape = [usize; M], SmallerStrides = [isize; M]>,
{
    axis::reduce(arr, axis, |a, b| b < a, |_, value| value, axis::values)
}

/// Maximum along `axis`, reducing rank by one.
///
/// # Errors
/// Returns `Err` for an invalid or empty axis or unrepresentable output storage.
pub fn max_axis<T, S, const N: usize, const M: usize>(
    arr: &Array<T, S, N>,
    axis: usize,
) -> Result<Array<T, VecStorage<T>, M>>
where
    T: PartialOrd + Copy,
    S: Storage<T>,
    RankMarker<N>: RemoveAxis<N, SmallerShape = [usize; M], SmallerStrides = [isize; M]>,
{
    axis::reduce(arr, axis, |a, b| b > a, |_, value| value, axis::values)
}

// ── argmin / argmax ───────────────────────────────────────────────────────────

/// Index of the minimum element along `axis`.
///
/// Returns `Array<usize, VecStorage<usize>, M>` where each element holds the
/// position along `axis` of the minimum value in that lane.
///
/// # Errors
/// Returns `Err` for an invalid or empty axis or unrepresentable output storage.
pub fn argmin<T, S, const N: usize, const M: usize>(
    arr: &Array<T, S, N>,
    axis: usize,
) -> Result<Array<usize, VecStorage<usize>, M>>
where
    T: PartialOrd + Copy,
    S: Storage<T>,
    RankMarker<N>: RemoveAxis<N, SmallerShape = [usize; M], SmallerStrides = [isize; M]>,
{
    axis::reduce(arr, axis, |a, b| b < a, |index, _| index, axis::positions)
}

/// Index of the maximum element along `axis`.
///
/// Returns `Array<usize, VecStorage<usize>, M>` where each element holds the
/// position along `axis` of the maximum value in that lane.
///
/// # Errors
/// Returns `Err` for an invalid or empty axis or unrepresentable output storage.
pub fn argmax<T, S, const N: usize, const M: usize>(
    arr: &Array<T, S, N>,
    axis: usize,
) -> Result<Array<usize, VecStorage<usize>, M>>
where
    T: PartialOrd + Copy,
    S: Storage<T>,
    RankMarker<N>: RemoveAxis<N, SmallerShape = [usize; M], SmallerStrides = [isize; M]>,
{
    axis::reduce(arr, axis, |a, b| b > a, |index, _| index, axis::positions)
}

// ── Internal kernels ──────────────────────────────────────────────────────────

/// Whole-array argreduce: scan every logical element in row-major order,
/// tracking the running best value and its flat index, then convert the winning
/// flat index to a multi-index.
///
/// `is_better(current_best, candidate) -> bool` is strict, so the first
/// occurrence wins on ties (logical row-major order).
fn arg_reduce_all<T, S, const N: usize>(
    arr: &Array<T, S, N>,
    is_better: impl Fn(T, T) -> bool,
) -> Result<[usize; N]>
where
    T: Copy,
    S: Storage<T>,
{
    if arr.size() == 0 {
        return Err(LetoError::StorageError {
            reason: "argreduce over empty array is undefined".to_string(),
        });
    }
    let view = arr.view();
    let shape = view.layout().shape();
    let mut it = iter_elements(&view).enumerate();
    let (_, first) = it.next().expect("non-empty array has at least one element");
    let mut best_val = *first;
    let mut best_flat = 0usize;
    for (flat, elem) in it {
        if is_better(best_val, *elem) {
            best_val = *elem;
            best_flat = flat;
        }
    }
    Ok(index_from_flat(best_flat, &shape))
}
