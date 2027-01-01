//! Sparse–dense matrix product `C = A · B` (CSR `A`, dense `B`) in `O(nnz·k)`.

use super::{CsrMatrix, CsrView};
use crate::domain::scalar::Scalar;
use leto::{Array2, ArrayView2, LetoError, Result, Storage};

/// Compute `C = A · B` into the caller-owned row-major slice `c`
/// (`nrows × bcols`), overwriting it. `A` is `nrows × ncols` (CSR), `B` is
/// `ncols × bcols` (dense). Borrowed-CSR SSOT: [`spmm_into`] delegates here
/// through [`CsrMatrix::as_view`], so owned and borrowed matrices share one
/// kernel with zero copies either way.
///
/// # Theorem (correctness and complexity)
/// `C[i, :] = Σ_j A[i,j] · B[j, :] = Σ_{p ∈ row i} values[p] · B[col_indices[p], :]`
/// by the CSR identity (module theorem). The loop accumulates exactly that:
/// for each stored nonzero it scales one row of `B` into one row of `C` (a fused
/// `axpy`), so each nonzero contributes `O(bcols)` work — `Θ(nnz·bcols + m·bcols)`
/// total, versus dense `Θ(m·n·bcols)`. The per-`C[i,t]` accumulation order is the
/// nonzero order within row `i`. ∎
///
/// The row-scale-accumulate is dispatched through [`Scalar::axpy_slice`], so it
/// inherits the SIMD path on contiguous rows (SSOT with the dense matmul kernel).
///
/// # Errors
/// [`LetoError::ShapeMismatch`] if `B`'s row count `≠ ncols`, or `c.len() ≠
/// nrows·bcols`.
pub fn spmm_view_into<T: Scalar>(a: &CsrView<T>, b: &ArrayView2<'_, T>, c: &mut [T]) -> Result<()> {
    let (nrows, ncols) = a.shape();
    let [b_rows, bcols] = b.shape();
    if b_rows != ncols {
        return Err(LetoError::ShapeMismatch {
            lhs: b.shape().to_vec(),
            rhs: vec![ncols, bcols],
        });
    }
    let output_len = nrows
        .checked_mul(bcols)
        .ok_or_else(|| LetoError::StorageError {
            reason: "SpMM output length overflows usize".to_string(),
        })?;
    if c.len() != output_len {
        return Err(LetoError::ShapeMismatch {
            lhs: vec![c.len()],
            rhs: vec![output_len],
        });
    }

    if let Some(bs) = b.as_slice() {
        return spmm_slice_into(a, bcols, bs, c);
    }

    // Materialize non-contiguous B once: each B-row `B[col, :]` is then a plain
    // contiguous slice the SIMD axpy can stream.
    let b_contiguous = b.to_contiguous();
    spmm_slice_into(a, bcols, b_contiguous.storage().as_slice(), c)
}

/// Compute `C = A · B` over an owned matrix. Thin wrapper over
/// [`spmm_view_into`] (SSOT) through [`CsrMatrix::as_view`] (zero-copy).
///
/// # Errors
/// [`LetoError::ShapeMismatch`] if `B`'s row count `≠ ncols`, or `c.len() ≠
/// nrows·bcols`.
pub fn spmm_into<T: Scalar>(a: &CsrMatrix<T>, b: &ArrayView2<'_, T>, c: &mut [T]) -> Result<()> {
    spmm_view_into(&a.as_view(), b, c)
}

fn spmm_slice_into<T: Scalar>(a: &CsrView<T>, bcols: usize, bs: &[T], c: &mut [T]) -> Result<()> {
    let (nrows, _) = a.shape();
    let (values, col_indices, row_ptr) = a.as_parts();

    c.fill(T::ZERO);
    #[cfg(feature = "parallel")]
    {
        const PARALLEL_MIN_SPMM_WORK: usize = 65_536;
        let total_work = values.len().saturating_mul(bcols);
        if total_work >= PARALLEL_MIN_SPMM_WORK && nrows >= 2 && bcols > 0 {
            let avg_nnz = values.len().saturating_div(nrows).max(1);
            let unit_bytes = avg_nnz
                .saturating_mul(bcols)
                .saturating_mul(core::mem::size_of::<T>())
                .max(1);
            moirai::for_each_unit_task_mut_with::<moirai::Parallel, _, _, _, _>(
                c,
                bcols,
                unit_bytes,
                || (),
                |(), first_row, out_chunk| {
                    for (offset, c_row) in out_chunk.chunks_exact_mut(bcols).enumerate() {
                        let i = first_row + offset;
                        for p in row_ptr[i]..row_ptr[i + 1] {
                            let col = col_indices[p];
                            let b_row = &bs[col * bcols..col * bcols + bcols];
                            // c_row += values[p] · b_row  (fused, SIMD-dispatched).
                            T::axpy_slice(values[p], b_row, c_row);
                        }
                    }
                },
            );
            return Ok(());
        }
    }

    for i in 0..nrows {
        let c_row = &mut c[i * bcols..i * bcols + bcols];
        for p in row_ptr[i]..row_ptr[i + 1] {
            let col = col_indices[p];
            let b_row = &bs[col * bcols..col * bcols + bcols];
            // c_row += values[p] · b_row  (fused, SIMD-dispatched).
            T::axpy_slice(values[p], b_row, c_row);
        }
    }
    Ok(())
}

/// Compute `C = A · B`, allocating the `nrows × bcols` result. Thin wrapper over
/// [`spmm_into`] (SSOT).
///
/// # Errors
/// [`LetoError::ShapeMismatch`] if `B`'s row count `≠ ncols`.
pub fn spmm<T: Scalar>(a: &CsrMatrix<T>, b: &ArrayView2<'_, T>) -> Result<Array2<T>> {
    let (nrows, _) = a.shape();
    let [_, bcols] = b.shape();
    let output_len = nrows
        .checked_mul(bcols)
        .ok_or_else(|| LetoError::StorageError {
            reason: "SpMM output length overflows usize".to_string(),
        })?;
    let mut c = vec![T::ZERO; output_len];
    spmm_into(a, b, &mut c)?;
    Array2::from_shape_vec([nrows, bcols], c)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test scope")]
mod bidi_tests {
    use super::*;

    #[test]
    fn spmm_large_matches_serial_row_loop() {
        let nrows = 128usize;
        let ncols = 128usize;
        let bcols = 64usize;
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for i in 0..nrows {
            for d in 0..16 {
                col_indices.push(d * 8 + (i % 8));
                values.push(((i + d + 1) as f64) * 0.25);
            }
            row_ptr.push(values.len());
        }
        let a = CsrMatrix::from_parts(
            values.clone(),
            col_indices.clone(),
            row_ptr.clone(),
            nrows,
            ncols,
        )
        .unwrap();
        let b_data: Vec<f64> = (0..ncols * bcols).map(|x| (x as f64) * 0.01).collect();
        let b = Array2::from_shape_vec([ncols, bcols], b_data.clone()).unwrap();

        let mut actual = vec![0.0_f64; nrows * bcols];
        spmm_into(&a, &b.view(), &mut actual).unwrap();

        let mut expected = vec![0.0_f64; nrows * bcols];
        for i in 0..nrows {
            let c_row = &mut expected[i * bcols..(i + 1) * bcols];
            for p in row_ptr[i]..row_ptr[i + 1] {
                let col = col_indices[p];
                let b_row = &b_data[col * bcols..(col + 1) * bcols];
                f64::axpy_slice(values[p], b_row, c_row);
            }
        }
        assert_eq!(actual, expected);
    }
}
