//! Conversion between [`CscMatrix`](super::CscMatrix), [`CsrMatrix`], and
//! dense arrays.

use super::types::CscMatrix;
use crate::application::sparse::CsrMatrix;
use crate::domain::scalar::Scalar;
use leto::Array2;

impl<T: Scalar> CscMatrix<T> {
    /// Return the CSC transpose `A^T` as a [`CsrMatrix`].
    ///
    /// Source columns become output rows. The compressed offsets, minor
    /// indices and stored values already have the required order.
    #[must_use = "transpose returns the transposed sparse matrix (CSR)"]
    pub fn transpose(&self) -> CsrMatrix<T> {
        CsrMatrix::from_parts(
            self.values.clone(),
            self.row_indices.clone(),
            self.col_ptr.clone(),
            self.ncols,
            self.nrows,
        )
        .expect("CSC transpose invariants are preserved")
    }

    /// Convert CSC to CSR by transposition (delegates to [`transpose`](Self::transpose)).
    #[must_use = "to_csr returns the row-compressed matrix"]
    pub fn to_csr(&self) -> CsrMatrix<T> {
        self.transpose()
    }

    /// Reconstruct the dense matrix (`O(n·m)`; inverse of [`from_dense`](Self::from_dense)).
    #[must_use]
    pub fn to_dense(&self) -> Array2<T> {
        let mut dense = vec![T::ZERO; self.nrows * self.ncols];
        for j in 0..self.ncols {
            for p in self.col_ptr[j]..self.col_ptr[j + 1] {
                dense[self.row_indices[p] * self.ncols + j] = self.values[p];
            }
        }
        Array2::from_shape_vec([self.nrows, self.ncols], dense).expect("CSC dense shape is valid")
    }
}
