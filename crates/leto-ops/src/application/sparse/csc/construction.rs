//! Construction of [`CscMatrix`](super::CscMatrix) from dense arrays, raw
//! parts, CSR transposition, and the all-zero matrix.

use super::super::compressed::regroup_csr;
use super::super::dense_compression::compress_dense;
use super::super::validation::validate_compressed_parts;
use super::types::CscMatrix;
use crate::application::sparse::CsrView;
use crate::domain::scalar::Scalar;
use leto::{ArrayView2, Result};

impl<T: Scalar> CscMatrix<T> {
    /// Compress a dense matrix view into CSC, dropping every exact-zero entry.
    #[must_use = "from_dense returns the compressed matrix"]
    pub fn from_dense(matrix: &ArrayView2<'_, T>) -> Self {
        let [nrows, ncols] = matrix.shape();
        let (values, row_indices, col_ptr) = compress_dense::<T, 1>(matrix);
        Self {
            values,
            row_indices,
            col_ptr,
            nrows,
            ncols,
        }
    }

    /// Construct CSC from raw parts, validating the structural invariants.
    ///
    /// # Errors
    /// [`leto::LetoError::StorageError`] if any CSC invariant is violated.
    pub fn from_parts(
        values: Vec<T>,
        row_indices: Vec<usize>,
        col_ptr: Vec<usize>,
        nrows: usize,
        ncols: usize,
    ) -> Result<Self> {
        validate_compressed_parts::<true>(values.len(), &row_indices, &col_ptr, ncols, nrows)?;
        Ok(Self {
            values,
            row_indices,
            col_ptr,
            nrows,
            ncols,
        })
    }

    /// Convert a borrowed CSR matrix to CSC, preserving its shape and values.
    ///
    /// Regroups the entries by column in `O(nrows + ncols + nnz)` time.
    /// Pass `&matrix.as_view()` for an owned
    /// [`CsrMatrix`](crate::application::sparse::CsrMatrix).
    #[must_use = "from_csr returns the column-compressed matrix"]
    pub fn from_csr(csr: &CsrView<'_, T>) -> Self {
        let (values, row_indices, col_ptr) = regroup_csr(csr);
        Self {
            values,
            row_indices,
            col_ptr,
            nrows: csr.nrows(),
            ncols: csr.ncols(),
        }
    }

    /// Construct an all-zero CSC matrix with shape `(nrows, ncols)`.
    #[must_use = "zeros returns the constructed sparse matrix"]
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            values: Vec::new(),
            row_indices: Vec::new(),
            col_ptr: vec![0; ncols.saturating_add(1)],
            nrows,
            ncols,
        }
    }
}
