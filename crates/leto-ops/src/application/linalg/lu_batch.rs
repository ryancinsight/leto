//! Batched LU decomposition for a stack of independent square matrices.
//!
//! Each matrix in the batch is decomposed independently with partial pivoting,
//! enabling coarse-grained parallelism across the batch dimension.  The
//! per-matrix kernel is the same `O(n³)` elimination as
//! [`lu_decompose`](super::lu_decompose).

#![cfg_attr(test, allow(clippy::unwrap_used, reason = "test scope"))]

use crate::domain::real::RealScalar;
use leto::{ArrayView3, LetoError, Result};

use super::lu::{lu_decompose, LuDecomposition};

/// Decompose a batch of square matrices `A_i` into `P_i · A_i = L_i · U_i`,
/// returning one [`LuDecomposition`] per matrix.
///
/// `matrices` has shape `[batch, n, n]`.  Each slice `matrices[i, :, :]` is an
/// `n × n` matrix decomposed independently.
///
/// # Errors
/// [`LetoError::ShapeMismatch`] if any matrix is non-square.  Singular matrices
/// return [`LetoError::SingularMatrix`] from the first singular index.
pub fn lu_batch<T: RealScalar>(matrices: &ArrayView3<'_, T>) -> Result<Vec<LuDecomposition<T>>> {
    let [batch, nrows, ncols] = matrices.shape();
    if nrows != ncols {
        return Err(LetoError::ShapeMismatch {
            lhs: vec![nrows, ncols],
            rhs: vec![nrows, nrows],
        });
    }
    matrices
        .layout()
        .validate_storage_len(matrices.data().len())?;

    if batch == 0 {
        return Ok(Vec::new());
    }

    let [_, n, _] = matrices.shape();
    let strides = matrices.strides();
    let offset = matrices.offset();

    #[cfg(feature = "parallel")]
    {
        use crate::infrastructure::parallel::SendConstPtr;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex, OnceLock};

        struct LuBatchState<U> {
            results: Box<[OnceLock<LuDecomposition<U>>]>,
            had_error: AtomicBool,
            error_slot: Mutex<Option<LetoError>>,
        }

        // Gate on total O(batch * n^3) work so tiny batches do not pay
        // runtime scheduling overhead, and store each result in a dedicated
        // OnceLock slot inside one Arc allocation to eliminate the global
        // results mutex and extra Arcs.
        let total_work = batch
            .saturating_mul(nrows)
            .saturating_mul(nrows)
            .saturating_mul(nrows);
        if batch > 1 && total_work >= 32_768 {
            let state = Arc::new(LuBatchState {
                results: (0..batch).map(|_| OnceLock::new()).collect(),
                had_error: AtomicBool::new(false),
                error_slot: Mutex::new(None),
            });
            // SAFETY: `matrices` stays alive and immutable across the
            // synchronous `for_each_index_with` join.
            let data_ptr = unsafe { SendConstPtr::new(matrices.data().as_ptr()) };
            let data_len = matrices.data().len();

            let state_worker = Arc::clone(&state);
            moirai::for_each_index_with::<moirai::AdaptiveWithThreshold<2>, _>(batch, move |b| {
                if state_worker.had_error.load(Ordering::Relaxed) {
                    return;
                }

                let layout = batch_submatrix_layout(n, strides, offset, b);
                // SAFETY: `data_ptr` originated from `matrices.data()` of length
                // `data_len`, which remains live and immutable for this call,
                // and `matrices.layout().validate_storage_len` passed above.
                let view = unsafe {
                    leto::ArrayView2::<T>::new(
                        layout,
                        core::slice::from_raw_parts(data_ptr.as_ptr(), data_len),
                    )
                };
                match lu_decompose(&view) {
                    Ok(lu) => {
                        let _ = state_worker.results[b].set(lu);
                    }
                    Err(e) => {
                        state_worker.had_error.store(true, Ordering::Relaxed);
                        let mut guard = state_worker.error_slot.lock().expect("lock");
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                    }
                }
            });

            if let Some(e) = state.error_slot.lock().expect("lock").take() {
                return Err(e);
            }

            let state = Arc::try_unwrap(state)
                .unwrap_or_else(|_| panic!("all worker handles dropped after join"));
            return Ok(Vec::from(state.results)
                .into_iter()
                .map(|cell| cell.into_inner().expect("each slot filled"))
                .collect());
        }
    }

    let mut results = Vec::with_capacity(batch);
    for b in 0..batch {
        let layout = batch_submatrix_layout(n, strides, offset, b);
        let mat = leto::ArrayView2::<T>::new(layout, matrices.data());
        results.push(lu_decompose(&mat)?);
    }
    Ok(results)
}

fn batch_submatrix_layout(
    n: usize,
    strides: [isize; 3],
    offset: usize,
    b: usize,
) -> leto::Layout<2> {
    let base = isize::try_from(offset).expect("invariant: batch base offset fits isize");
    let batch_idx = isize::try_from(b).expect("invariant: batch index fits isize");
    let sub_offset = batch_idx
        .checked_mul(strides[0])
        .and_then(|delta| base.checked_add(delta))
        .and_then(|value| usize::try_from(value).ok())
        .expect("invariant: batch submatrix offset derives from a validated parent");
    leto::Layout::try_new([n, n], [strides[1], strides[2]], sub_offset)
        .expect("invariant: batch submatrix layout derives from a validated parent")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lu_batch_single_matrix() {
        let a = leto::Array3::from_shape_vec([1, 2, 2], vec![4.0f64, 3.0, 6.0, 3.0]).unwrap();
        let results = lu_batch(&a.view()).unwrap();
        assert_eq!(results.len(), 1);
        assert!((results[0].det() - (-6.0f64)).abs() < 1e-10);
    }

    #[test]
    fn lu_batch_two_matrices() {
        let a = leto::Array3::from_shape_vec(
            [2, 2, 2],
            vec![1.0f64, 0.0, 0.0, 1.0, 4.0, 3.0, 6.0, 3.0],
        )
        .unwrap();
        let results = lu_batch(&a.view()).unwrap();
        assert_eq!(results.len(), 2);
        assert!((results[0].det() - 1.0f64).abs() < 1e-10);
        assert!((results[1].det() - (-6.0f64)).abs() < 1e-10);
    }

    #[test]
    fn lu_batch_three_by_three() {
        // det = 2*(2*2 - 3*1) - 1*(4*2 - 3*(-2)) + 1*(4*1 - 2*(-2)) = -4
        let data: Vec<f64> = vec![2.0, 1.0, 1.0, 4.0, 2.0, 3.0, -2.0, 1.0, 2.0];
        let a = leto::Array3::from_shape_vec([1, 3, 3], data).unwrap();
        let results = lu_batch(&a.view()).unwrap();
        assert_eq!(results.len(), 1);
        assert!((results[0].det() - (-4.0f64)).abs() < 1e-10);
    }

    #[test]
    fn lu_batch_non_square_error() {
        let a = leto::Array3::<f64>::from_shape_vec([1, 2, 3], vec![1.0; 6]).unwrap();
        assert!(lu_batch(&a.view()).is_err());
    }

    #[test]
    fn lu_batch_empty() {
        let a = leto::Array3::<f64>::from_shape_vec([0, 2, 2], vec![]).unwrap();
        let results = lu_batch(&a.view()).unwrap();
        assert!(results.is_empty());
    }

    #[test]
    fn lu_batch_rejects_short_view_serial_and_parallel() {
        let short_parallel = [0.0_f64; 10];
        let view_parallel = ArrayView3::new(
            leto::Layout::c_contiguous([2, 32, 32]).unwrap(),
            &short_parallel,
        );
        assert!(matches!(
            lu_batch(&view_parallel),
            Err(LetoError::StorageError { .. })
        ));

        let short_serial = [0.0_f64; 2];
        let view_serial = ArrayView3::new(
            leto::Layout::c_contiguous([1, 2, 2]).unwrap(),
            &short_serial,
        );
        assert!(matches!(
            lu_batch(&view_serial),
            Err(LetoError::StorageError { .. })
        ));
    }

    #[test]
    fn lu_batch_negative_batch_stride_and_singular() {
        let backing = vec![1.0_f64, 0.0, 0.0, 1.0, 4.0, 3.0, 6.0, 3.0];
        let layout = leto::Layout::try_new([2, 2, 2], [-4, 2, 1], 4).unwrap();
        let view = ArrayView3::new(layout, &backing);
        let results = lu_batch(&view).unwrap();
        assert_eq!(results.len(), 2);
        assert!((results[0].det() - (-6.0_f64)).abs() < 1e-10);
        assert!((results[1].det() - 1.0_f64).abs() < 1e-10);

        let n = 32;
        let mut singular_batch = vec![0.0_f64; 2 * n * n];
        for i in 0..n {
            singular_batch[i * n + i] = 1.0;
        }
        // Matrix 1 is all zeros (singular); [2, 32, 32] exceeds parallel threshold.
        let arr = leto::Array3::from_shape_vec([2, n, n], singular_batch).unwrap();
        assert!(matches!(
            lu_batch(&arr.view()),
            Err(LetoError::SingularMatrix { .. })
        ));
    }
}
