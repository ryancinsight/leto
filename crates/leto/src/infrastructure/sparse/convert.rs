//! Owned sparse format conversions and duplicate handling.

use crate::infrastructure::sparse::coo::CooArray;
use crate::infrastructure::sparse::csc::CscArray;
use crate::infrastructure::sparse::csr::CsrArray;
use crate::infrastructure::sparse::traits::{SparseStorage, SparseStorageMut};
use eunomia::NumericElement;

/// Converts a CSR matrix to CSC format (transpose operation).
///
/// This is a true transpose operation, not just a format conversion.
pub fn csr_to_csc_transpose<T: NumericElement>(csr: &CsrArray<T>) -> CscArray<T> {
    let mut coo = CooArray::with_capacity(csr.ncols(), csr.nrows(), csr.nnz());

    for row in 0..csr.nrows() {
        for (col, value) in csr.row_entries(row) {
            coo.add(col, row, *value);
        }
    }

    CscArray::from_coo(coo)
}

/// Converts a CSC matrix to CSR format (transpose operation).
///
/// This is a true transpose operation, not just a format conversion.
pub fn csc_to_csr_transpose<T: NumericElement>(csc: &CscArray<T>) -> CsrArray<T> {
    let mut coo = CooArray::with_capacity(csc.ncols(), csc.nrows(), csc.nnz());

    for col in 0..csc.ncols() {
        for (row, value) in csc.col_entries(col) {
            coo.add(col, row, *value);
        }
    }

    coo.sort_by_row_column();
    CsrArray::from_coo(coo)
}

/// Converts COO to CSR, combining entries with the same coordinate.
///
/// If `sum_duplicates` is true, each group's values are added in insertion
/// order. Otherwise the last value wins. Either mode omits an exact zero
/// result, including when the last value is zero.
///
/// Sorting is stable. Equal coordinates are then compacted in a single pass
/// before the final CSR buffers are built.
pub fn coo_to_csr_with_duplicates<T: NumericElement>(
    coo: CooArray<T>,
    sum_duplicates: bool,
) -> CsrArray<T> {
    let (nrows, ncols) = (coo.nrows(), coo.ncols());
    let mut entries = coo.sorted_row_entries();
    drop(coo);

    if sum_duplicates {
        coalesce(&mut entries, |retained, next| retained + next);
    } else {
        coalesce(&mut entries, |_, next| next);
    }

    entries.retain(|&(_, _, value)| value != T::ZERO);
    CsrArray::from_row_entries(nrows, ncols, entries)
}

fn coalesce<T: NumericElement>(entries: &mut Vec<(usize, usize, T)>, combine: impl Fn(T, T) -> T) {
    // The first argument to dedup_by is the later entry, which is removed
    // when this callback returns true.
    entries.dedup_by(|entry, retained| {
        if (entry.0, entry.1) == (retained.0, retained.1) {
            retained.2 = combine(retained.2, entry.2);
            true
        } else {
            false
        }
    });
}

#[cfg(test)]
mod duplicate_contract {
    use super::*;

    #[test]
    fn duplicate_policy_is_order_independent_between_coordinates() {
        let coo =
            CooArray::from_triplets(2, 2, [(1, 1, 3.0), (0, 0, 1.0), (0, 0, 2.0), (1, 1, -3.0)]);

        let summed = coo_to_csr_with_duplicates(coo.clone(), true);
        assert_eq!(summed.nnz(), 1);
        assert_eq!(summed.get(0, 0), Some(3.0));
        assert_eq!(summed.get(1, 1), None);

        let kept = coo_to_csr_with_duplicates(coo, false);
        assert_eq!(kept.nnz(), 2);
        assert_eq!(kept.get(0, 0), Some(2.0));
        assert_eq!(kept.get(1, 1), Some(-3.0));
    }

    #[test]
    fn duplicate_policies_preserve_input_order_and_omit_exact_zero() {
        let coo = CooArray::from_triplets(
            6,
            5,
            [
                (4, 1, 1e16_f64),
                (2, 3, 1e16),
                (1, 2, 7.0),
                (4, 1, 1.0),
                (2, 3, -1e16),
                (4, 1, -1e16),
                (2, 3, 3.0),
                (1, 2, -0.0),
            ],
        );

        let summed = coo_to_csr_with_duplicates(coo.clone(), true);
        assert_eq!(summed.nnz(), 2);
        assert_eq!(summed.get(4, 1), None);
        assert_eq!(summed.get(2, 3), Some(3.0));
        assert_eq!(summed.get(1, 2), Some(7.0));

        let last = coo_to_csr_with_duplicates(coo, false);
        assert_eq!((last.nrows(), last.ncols(), last.nnz()), (6, 5, 2));
        assert_eq!(last.get(1, 2), None);
        assert_eq!(last.get(2, 3), Some(3.0));
        assert_eq!(last.get(4, 1), Some(-1e16));
        assert_eq!(last.row_entries(0).count(), 0);
        assert_eq!(last.row_entries(5).count(), 0);
    }
}

/// Converts CSR to COO (triplet materialization, not a view).
///
/// Every CSR entry is expanded into an owned `(row, col, value)` triplet: the
/// caller-visible `CooArray` owns fresh index/value vectors, so peak memory is
/// roughly the CSR plus one COO. Prefer the CSR directly when the consumer
/// only reads entries.
pub fn csr_to_coo_view<T: NumericElement>(csr: &CsrArray<T>) -> CooArray<T> {
    let mut triplets = Vec::with_capacity(csr.nnz());

    for row in 0..csr.nrows() {
        for (col, value) in csr.row_entries(row) {
            triplets.push((row, col, *value));
        }
    }

    CooArray::from_triplets(csr.nrows(), csr.ncols(), triplets)
}

/// Converts CSC to COO (triplet materialization, not a view).
///
/// Same ownership as [`csr_to_coo_view`]: the returned `CooArray` owns fresh
/// index/value vectors sized to the nonzero count.
pub fn csc_to_coo_view<T: NumericElement>(csc: &CscArray<T>) -> CooArray<T> {
    let mut triplets = Vec::with_capacity(csc.nnz());

    for col in 0..csc.ncols() {
        for (row, value) in csc.col_entries(col) {
            triplets.push((row, col, *value));
        }
    }

    CooArray::from_triplets(csc.nrows(), csc.ncols(), triplets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_csr_to_csc_transpose() {
        let triplets = vec![(0, 1, 1.0), (1, 0, 2.0)];
        let mut coo = CooArray::from_triplets(2, 2, triplets);
        coo.sort_by_row_column();

        let csr = CsrArray::from_coo(coo);
        let csc = csr_to_csc_transpose(&csr);

        // After transpose, (0,1) becomes (1,0) and (1,0) becomes (0,1)
        assert_eq!(csc.get(1, 0), Some(1.0));
        assert_eq!(csc.get(0, 1), Some(2.0));
    }

    #[test]
    fn test_coo_to_csr_sum_duplicates() {
        let triplets = vec![(0, 0, 1.0), (0, 0, 2.0), (1, 1, 3.0)];
        let mut coo = CooArray::from_triplets(2, 2, triplets);
        coo.sort_by_row_column();

        let csr = coo_to_csr_with_duplicates(coo, true);
        assert_eq!(csr.get(0, 0), Some(3.0)); // 1.0 + 2.0
        assert_eq!(csr.get(1, 1), Some(3.0));
    }

    #[test]
    fn test_coo_to_csr_keep_last() {
        let triplets = vec![(0, 0, 1.0), (0, 0, 2.0), (1, 1, 3.0)];
        let mut coo = CooArray::from_triplets(2, 2, triplets);
        coo.sort_by_row_column();

        let csr = coo_to_csr_with_duplicates(coo, false);
        assert_eq!(csr.get(0, 0), Some(2.0)); // Keep last value
        assert_eq!(csr.get(1, 1), Some(3.0));
    }
}
