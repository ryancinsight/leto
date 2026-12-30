//! [`SparseLuSolver`]'s dense/sparse dispatch and solve/factor methods.

use super::owned::{OwnedLuRepr, OwnedNumericLu};
use super::types::{OrderingStrategy, SparseLuSolver};
use crate::application::linalg::lu::{decompose::factor_recoverable, LuDecomposition};
use crate::application::sparse::csc::CscMatrix;
use crate::application::sparse::csr::CsrMatrix;
use crate::application::sparse::lu_numeric::factor_numeric;
use crate::application::sparse::lu_symbolic::{
    amd_symbolic_input, apply_symmetric_perm, factor_symbolic, SymbolicLu,
};
use crate::domain::real::RealScalar;
use leto::{Array1, ArrayView1, Layout, LetoError, Result, Storage};

impl SparseLuSolver {
    /// Returns `true` if the solver will attempt a direct solve for this `size`.
    #[must_use]
    #[inline]
    pub fn can_handle_size(&self, size: usize) -> bool {
        size <= self.max_size
    }

    fn validate_matrix<T: RealScalar>(&self, matrix: &CsrMatrix<T>) -> Result<usize> {
        let n = matrix.nrows();
        if matrix.ncols() != n {
            return Err(LetoError::StorageError {
                reason: format!(
                    "SparseLuSolver requires a square matrix; got {}×{}",
                    n,
                    matrix.ncols()
                ),
            });
        }
        if n > self.max_size {
            return Err(LetoError::StorageError {
                reason: format!(
                    "SparseLuSolver: system order {n} exceeds max_size {}; \
                     use an Athena iterative solver for large sparse systems",
                    self.max_size
                ),
            });
        }
        Ok(n)
    }

    fn validate<T: RealScalar>(&self, matrix: &CsrMatrix<T>, rhs_len: usize) -> Result<usize> {
        let n = self.validate_matrix(matrix)?;
        if rhs_len != n {
            return Err(LetoError::StorageError {
                reason: format!(
                    "SparseLuSolver: RHS length {rhs_len} does not match matrix order {n}"
                ),
            });
        }
        Ok(n)
    }

    /// Dispatch predicate: returns `true` if the dense path should be used
    /// for a matrix of order `n` with `nnz` stored nonzeros.
    pub(super) fn use_dense_path(&self, n: usize, nnz: usize) -> bool {
        if n <= self.small_switch {
            return true;
        }
        let density = (nnz as f64) / ((n as f64) * (n as f64));
        density >= self.density_threshold
    }

    /// Dense fallback (also the small-`n` primary path): CSR → dense →
    /// existing partial-pivoting LU.
    fn solve_dense_fallback<T: RealScalar>(
        &self,
        matrix: &CsrMatrix<T>,
        rhs: &ArrayView1<'_, T>,
    ) -> Result<Array1<T>> {
        self.dense_lu(matrix)?.solve(rhs)
    }

    /// Real sparse LU path: CSR → CSC → symbolic → numeric → solve.
    /// Falls back to the dense path if partial pivoting is required (the
    /// symbolic L/U convention is only correct for pivoting-free factorizations).
    ///
    /// When `self.ordering` is [`OrderingStrategy::AmdApproxMinDegree`](super::types::OrderingStrategy::AmdApproxMinDegree),
    /// the column-ordering permutation is applied symmetrically to the
    /// CSC before the symbolic phase runs; the numeric solve
    /// inverse-permutes the result back to original row/column order.
    fn solve_sparse_path<T: RealScalar>(
        &self,
        matrix: &CsrMatrix<T>,
        rhs: &ArrayView1<'_, T>,
    ) -> Result<Array1<T>> {
        let csc = CscMatrix::from_csr(&matrix.as_view());
        let (symbolic, factor_input) = match self.ordering {
            OrderingStrategy::Natural => (factor_symbolic(&csc), csc),
            OrderingStrategy::AmdApproxMinDegree => amd_symbolic_input(&csc),
        };
        match factor_numeric(&factor_input, &symbolic, self.pivot_tolerance) {
            Ok(lu) => lu.solve(rhs),
            Err(LetoError::PivotRequired { .. }) => {
                // Partial pivoting needed; fall back to the dense LU path.
                drop((factor_input, symbolic));
                self.solve_dense_fallback(matrix, rhs)
            }
            Err(e) => Err(e),
        }
    }

    /// Shared dense-vs-sparse solve dispatch for a validated matrix and RHS.
    #[inline]
    fn solve_with_dispatch<T: RealScalar>(
        &self,
        n: usize,
        matrix: &CsrMatrix<T>,
        rhs: &ArrayView1<'_, T>,
    ) -> Result<Array1<T>> {
        if self.use_dense_path(n, matrix.nnz()) {
            self.solve_dense_fallback(matrix, rhs)
        } else {
            self.solve_sparse_path(matrix, rhs)
        }
    }

    /// Solve `A · x = b` from a native Leto one-dimensional view.
    ///
    /// The right-hand side remains borrowed through validation and the
    /// dispatch decision (dense or sparse path). The returned solution
    /// owns only its result storage; no consumer-side `Vec` staging is
    /// required.
    ///
    /// # Dispatch
    ///
    /// Matrices with `n ≤ self.small_switch` or `nnz/n² ≥ self.density_threshold`
    /// use dense partial-pivoting LU. Other inputs start with CSC symbolic and
    /// numeric factorization, with a dense retry if a row swap is required.
    ///
    /// # Errors
    ///
    /// Returns [`LetoError::StorageError`] when the matrix is non-square, the
    /// right-hand side length does not match the matrix order, the system
    /// exceeds `max_size`. Both routes return [`LetoError::SingularMatrix`]
    /// for a rejected pivot and [`LetoError::InvalidInput`] for invalid tolerance.
    pub fn solve_view<T: RealScalar>(
        &self,
        matrix: &CsrMatrix<T>,
        rhs: &ArrayView1<'_, T>,
    ) -> Result<Array1<T>> {
        let n = self.validate(matrix, rhs.shape()[0])?;
        self.solve_with_dispatch(n, matrix, rhs)
    }

    /// Solve `A · x = b` for a sparse square system `A`.
    ///
    /// Dispatches to the dense or sparse path per [`Self::solve_view`].
    /// Returns [`LetoError::StorageError`] when:
    /// - `n > self.max_size` (system too large — use an iterative solver)
    /// - `matrix` is not square
    /// - `rhs.len() != n`
    ///
    /// A rejected pivot returns [`LetoError::SingularMatrix`].
    pub fn solve<T: RealScalar>(&self, matrix: &CsrMatrix<T>, rhs: &[T]) -> Result<Vec<T>> {
        let n = self.validate(matrix, rhs.len())?;
        let rhs = ArrayView1::try_new(Layout::c_contiguous([n])?, rhs)?;
        self.solve_with_dispatch(n, matrix, &rhs)
            .map(Array1::into_vec)
    }

    /// Factor `matrix` once for repeated solves, reusing a precomputed
    /// symbolic analysis of its sparsity pattern.
    ///
    /// The factor-phase analogue of [`Self::solve_view`]: the same dispatch
    /// criteria route small or near-dense matrices through the dense
    /// partial-pivoting LU, and a sparse factorization that reports
    /// pivoting-required falls back to the dense path — so the returned
    /// factor is defined for any nonsingular input within `max_size`.
    /// Callers with an unchanged pattern amortize
    /// [`factor_symbolic`](crate::application::sparse::factor_symbolic)
    /// across refactorizations (the CFDrs block-preconditioner cache is
    /// the driving consumer); `symbolic` is consulted only on the sparse
    /// arm and must describe `matrix`'s pattern.
    ///
    /// # Errors
    ///
    /// - [`LetoError::ShapeMismatch`] when `symbolic.n()` differs from the
    ///   matrix order.
    /// - [`LetoError::StorageError`] when the matrix is non-square or exceeds
    ///   `max_size` independently of the numerical test.
    /// - [`LetoError::SingularMatrix`] for a rejected pivot.
    ///
    /// # Examples
    ///
    /// ```
    /// use leto_ops::application::sparse::{CooMatrix, factor_symbolic, CscMatrix, SparseLuSolver};
    /// use leto::Array1;
    ///
    /// let mut coo = CooMatrix::new(2, 2);
    /// coo.push(0, 0, 4.0_f64);
    /// coo.push(0, 1, 1.0_f64);
    /// coo.push(1, 0, 1.0_f64);
    /// coo.push(1, 1, 3.0_f64);
    /// let csr = coo.to_csr();
    /// let symbolic = factor_symbolic(&CscMatrix::from_csr(&csr.as_view()));
    /// let factor = SparseLuSolver::default()
    ///     .factor_sparse_with_symbolic(&csr, &symbolic)
    ///     .expect("2x2 SPD factors");
    ///
    /// let b = Array1::from_shape_vec([2], vec![11.0_f64, 11.0]).expect("b shape");
    /// let mut x = Array1::from_shape_vec([2], vec![0.0_f64; 2]).expect("x shape");
    /// factor.solve_into(&b.view(), &mut x.view_mut()).expect("solve");
    /// assert!((x[0] - 2.0_f64).abs() < 1e-10);
    /// assert!((x[1] - 3.0_f64).abs() < 1e-10);
    /// ```
    pub fn factor_sparse_with_symbolic<T: RealScalar>(
        &self,
        matrix: &CsrMatrix<T>,
        symbolic: &SymbolicLu,
    ) -> Result<OwnedNumericLu<T>> {
        let n = self.validate_matrix(matrix)?;
        if symbolic.n() != n {
            return Err(LetoError::ShapeMismatch {
                lhs: vec![symbolic.n()],
                rhs: vec![n],
            });
        }
        if self.use_dense_path(n, matrix.nnz()) {
            return self.factor_dense(matrix);
        }
        // If the caller's symbolic was produced under a column-ordering
        // strategy, the numeric phase must operate on the same
        // permuted matrix. Otherwise we fall back to the natural input.
        let csc = CscMatrix::from_csr(&matrix.as_view());
        let factor_input = match &symbolic.amd_col_perm {
            Some(perm) => apply_symmetric_perm(&csc, perm),
            None => csc,
        };
        match factor_numeric(&factor_input, symbolic, self.pivot_tolerance) {
            Ok(lu) => {
                let (l_values, u_values) = lu.into_parts();
                Ok(OwnedNumericLu {
                    repr: OwnedLuRepr::Sparse {
                        symbolic: symbolic.clone(),
                        l_values,
                        u_values,
                    },
                })
            }
            // Partial pivoting needed; the sparse value-storage convention
            // cannot represent it (see factor_numeric) — factor dense.
            Err(LetoError::PivotRequired { .. }) => self.factor_dense(matrix),
            Err(e) => Err(e),
        }
    }

    fn factor_dense<T: RealScalar>(&self, matrix: &CsrMatrix<T>) -> Result<OwnedNumericLu<T>> {
        Ok(OwnedNumericLu {
            repr: OwnedLuRepr::Dense(self.dense_lu(matrix)?),
        })
    }

    fn dense_lu<T: RealScalar>(&self, matrix: &CsrMatrix<T>) -> Result<LuDecomposition<T>> {
        let tol = super::super::lu_numeric::checked_tolerance::<T>(self.pivot_tolerance)?;
        let n = matrix.nrows();
        let expand = || super::csr_to_dense(matrix).into_vec();
        let lu = factor_recoverable(expand(), n, expand)?;
        // Scan original CSR entries once. No dense copy or column workspace.
        // Complete pivoting stores factor -> original, so invert only on that
        // exceptional path.
        let inverse = lu.col_pivots().map(|perm| {
            let mut inv = vec![0; n];
            for (step, &column) in perm.iter().enumerate() {
                inv[column] = step;
            }
            inv
        });
        // Dense LU owns a packed row-major square factor.
        let packed = lu.factors().storage().as_slice();
        let diagonal = |step: usize| packed[step * n + step];
        for step in 0..n {
            if !diagonal(step).is_finite() {
                return Err(LetoError::NumericalBreakdown("non-finite LU pivot".into()));
            }
        }
        if tol != T::ZERO {
            let mut first = n;
            for (&col, &value) in matrix.col_indices().iter().zip(matrix.values()) {
                let step = inverse.as_ref().map_or(col, |inv| inv[col]);
                if diagonal(step).abs() < tol * value.abs() {
                    first = first.min(step);
                }
            }
            if first < n {
                return Err(LetoError::SingularMatrix { column: first });
            }
        }
        Ok(lu)
    }
}
