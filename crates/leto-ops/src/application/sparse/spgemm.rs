//! Sparse matrix-matrix product `C = A · B` for CSR inputs.

use super::{CsrMatrix, CsrRow};
use crate::domain::scalar::Scalar;
use leto::{LetoError, Result};
use std::collections::BTreeMap;

/// A bit per slot tracks the occupied elements in a fixed, reusable window.
const WINDOW: usize = u32::BITS as usize;

/// Compute `C = A · B` for two CSR matrices, returning CSR output.
///
/// Each output row accumulates contributions in their traversal order and
/// writes nonzero results in ascending column order. Rows whose reachable
/// columns fit in a small window reuse fixed scratch storage. Wider rows use
/// a sparse map, with workspace independent of the declared output width.
/// # Errors
/// [`LetoError::ShapeMismatch`] if `A.ncols() != B.nrows()`, or
/// [`LetoError::StorageError`] if the constructed CSR structure is invalid.
#[must_use = "spgemm computes a sparse matrix product"]
pub fn spgemm<T: Scalar>(a: &CsrMatrix<T>, b: &CsrMatrix<T>) -> Result<CsrMatrix<T>> {
    let (a_rows, a_cols) = a.shape();
    let (b_rows, b_cols) = b.shape();
    if a_cols != b_rows {
        return Err(LetoError::ShapeMismatch {
            lhs: vec![a_rows, a_cols],
            rhs: vec![b_rows, b_cols],
        });
    }

    let mut values = Vec::new();
    let mut col_indices = Vec::new();
    let mut row_ptr = Vec::with_capacity(a_rows + 1);
    row_ptr.push(0);
    let mut window = [T::ZERO; WINDOW];
    let mut sparse = BTreeMap::<usize, T>::new();

    for row in 0..a_rows {
        let left = a.row(row);
        let terms = row_terms(left, b);
        let mut emit = |col, value| {
            if value != T::ZERO {
                col_indices.push(col);
                values.push(value);
            }
        };
        if let Some(start) = window_start(left.col_indices(), b) {
            accumulate_window(terms, start, &mut window, &mut emit);
        } else {
            for (col, product) in terms {
                sparse
                    .entry(col)
                    .and_modify(|value| *value += product)
                    .or_insert(product);
            }
            for (&col, &value) in &sparse {
                emit(col, value);
            }
            sparse.clear();
        }
        row_ptr.push(values.len());
    }

    CsrMatrix::from_parts(values, col_indices, row_ptr, a_rows, b_cols)
}

fn row_terms<'a, T: Scalar>(
    left: CsrRow<'a, T>,
    right: &'a CsrMatrix<T>,
) -> impl Iterator<Item = (usize, T)> + 'a {
    left.col_indices()
        .iter()
        .zip(left.values())
        .flat_map(move |(&inner, &coefficient)| {
            let row = right.row(inner);
            row.col_indices()
                .iter()
                .zip(row.values())
                .map(move |(&col, &value)| (col, coefficient * value))
        })
        .filter(|&(_, product)| product != T::ZERO)
}

/// The right-hand CSR runs are sorted, so only their endpoints matter.
fn window_start<T: Scalar>(inner_indices: &[usize], b: &CsrMatrix<T>) -> Option<usize> {
    let mut first = usize::MAX;
    let mut last = 0;
    for &inner in inner_indices {
        let columns = b.row(inner).col_indices();
        if let Some((&lo, _)) = columns.split_first() {
            first = first.min(lo);
            last = last.max(columns[columns.len() - 1]);
            if last - first >= WINDOW {
                return None;
            }
        }
    }
    Some(first)
}

fn accumulate_window<T: Scalar>(
    terms: impl Iterator<Item = (usize, T)>,
    start: usize,
    scratch: &mut [T; WINDOW],
    mut emit: impl FnMut(usize, T),
) {
    let mut active = 0_u32;
    for (col, product) in terms {
        let slot = col - start;
        let bit = 1 << slot;
        if active & bit == 0 {
            scratch[slot] = product;
            active |= bit;
        } else {
            scratch[slot] += product;
        }
    }
    while active != 0 {
        let slot = active.trailing_zeros() as usize;
        emit(start + slot, scratch[slot]);
        active &= active - 1;
    }
}
