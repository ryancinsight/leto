//! Triangular-solve path: [`NumericLu::solve`]/[`NumericLu::solve_into`] and
//! the shared [`triangular_solve_into`] core reused by `lu_sparse::OwnedNumericLu`.

use super::super::lu_symbolic::SymbolicLu;
use super::types::NumericLu;
use crate::application::index::validate_mutable_output;
use crate::domain::real::RealScalar;
use leto::{Array1, ArrayView1, ArrayViewMut1, LetoError, Result};

impl<'a, T: RealScalar> NumericLu<'a, T> {
    /// Solve `A · x = b` using the precomputed factorization.
    ///
    /// Returns a freshly-owned `Array1<T>`. The RHS is borrowed; no
    /// consumer-side staging vector is needed.
    ///
    /// # Errors
    ///
    /// Returns [`LetoError::ShapeMismatch`] if `rhs.len() != n`.
    pub fn solve(&self, rhs: &ArrayView1<'_, T>) -> Result<Array1<T>> {
        let n = self.n();
        let mut x =
            Array1::from_shape_vec([n], vec![T::ZERO; n]).map_err(|e| LetoError::StorageError {
                reason: format!("NumericLu::solve internal shape error: {e}"),
            })?;
        self.solve_into(rhs, &mut x.view_mut())?;
        Ok(x)
    }

    /// Solve `A · x = b` directly into a caller-owned view `out`.
    ///
    /// # Errors
    ///
    /// Returns [`LetoError::ShapeMismatch`] if `rhs` or `out` length
    /// differs from the matrix order `n`.
    pub fn solve_into(
        &self,
        rhs: &ArrayView1<'_, T>,
        out: &mut ArrayViewMut1<'_, T>,
    ) -> Result<()> {
        triangular_solve_into(self.symbolic, &self.l_values, &self.u_values, rhs, out)
    }
}

/// Shared triangular-solve core: forward-substitute `L · y = rhs`, then
/// back-substitute `U · x = y`.
///
/// One implementation serves both the borrowing [`NumericLu`] and the owning
/// `lu_sparse::OwnedNumericLu`. A factor exists only when no row exchange was
/// needed (see [`factor_numeric`](super::factor_numeric)), so rows keep the
/// order of the factored matrix.
///
/// Natural ordering substitutes in `out` itself when it is contiguous. With
/// AMD the factor describes `A[perm, perm]`: both the RHS gather and the
/// solution scatter go through `perm`, around one scratch vector. A strided
/// `out` needs the same scratch vector.
pub(in crate::application::sparse) fn triangular_solve_into<T: RealScalar>(
    symbolic: &SymbolicLu,
    l_values: &[T],
    u_values: &[T],
    rhs: &ArrayView1<'_, T>,
    out: &mut ArrayViewMut1<'_, T>,
) -> Result<()> {
    let n = symbolic.n();
    for len in [rhs.shape()[0], out.shape()[0]] {
        if len != n {
            return Err(LetoError::ShapeMismatch {
                lhs: vec![len],
                rhs: vec![n],
            });
        }
    }
    rhs.layout().validate_storage_len(rhs.data().len())?;
    validate_mutable_output(out, "sparse LU solve")?;
    validate_u_columns(symbolic, n)?;

    let perm = symbolic.amd_col_perm.as_deref();
    if perm.is_none() {
        if let Some(x) = out.as_mut_slice() {
            if rhs.as_slice().is_some() {
                gather(rhs, x, |row| row)?;
            } else {
                let mut scratch = vec![T::ZERO; n];
                gather(rhs, &mut scratch, |row| row)?;
                x.copy_from_slice(&scratch);
            }
            substitute(symbolic, l_values, u_values, x)?;
            return Ok(());
        }
    }
    let original_row = |row: usize| perm.map_or(row, |perm| perm[row]);
    let mut x = vec![T::ZERO; n];
    gather(rhs, &mut x, original_row)?;
    substitute(symbolic, l_values, u_values, &mut x)?;
    if let Some(out) = out.as_mut_slice() {
        for (row, &value) in x.iter().enumerate() {
            out[original_row(row)] = value;
        }
    } else {
        for (row, &value) in x.iter().enumerate() {
            *out.get_mut([original_row(row)])? = value;
        }
    }
    Ok(())
}

fn validate_u_columns(symbolic: &SymbolicLu, n: usize) -> Result<()> {
    if symbolic.u_col_ptr.len() != n + 1 {
        return Err(LetoError::StorageError {
            reason: format!(
                "sparse LU solve: u_col_ptr length {} does not match n + 1 ({})",
                symbolic.u_col_ptr.len(),
                n + 1
            ),
        });
    }
    for (j, bounds) in symbolic.u_col_ptr.windows(2).enumerate() {
        if bounds[1] <= bounds[0] {
            return Err(LetoError::StorageError {
                reason: format!("sparse LU solve: U column {j} is empty (missing diagonal)"),
            });
        }
    }
    Ok(())
}

fn gather<T: RealScalar>(
    rhs: &ArrayView1<'_, T>,
    x: &mut [T],
    original_row: impl Fn(usize) -> usize,
) -> Result<()> {
    if let Some(rhs) = rhs.as_slice() {
        for (row, value) in x.iter_mut().enumerate() {
            *value = rhs[original_row(row)];
        }
    } else {
        for (row, value) in x.iter_mut().enumerate() {
            *value = *rhs.get([original_row(row)])?;
        }
    }
    Ok(())
}

/// Overwrite the right-hand side `x` with the solution of `L · U · x = rhs`,
/// one factor column at a time.
fn substitute<T: RealScalar>(
    symbolic: &SymbolicLu,
    l_values: &[T],
    u_values: &[T],
    x: &mut [T],
) -> Result<()> {
    let subtract = |x: &mut [T], rows: &[usize], column: &[T], scale: T| {
        for (&row, &value) in rows.iter().zip(column) {
            x[row] -= value * scale;
        }
    };
    // L is unit lower triangular: its columns hold rows below the diagonal.
    for (j, bounds) in symbolic.l_col_ptr.windows(2).enumerate() {
        let range = bounds[0]..bounds[1];
        let scale = x[j];
        subtract(
            x,
            &symbolic.l_row_indices[range.clone()],
            &l_values[range],
            scale,
        );
    }
    // Each column of U ends with its diagonal.
    for (j, bounds) in symbolic.u_col_ptr.windows(2).enumerate().rev() {
        if bounds[1] <= bounds[0] {
            return Err(LetoError::StorageError {
                reason: format!("sparse LU solve: U column {j} is empty (missing diagonal)"),
            });
        }
        let (above, diagonal) = (bounds[0]..bounds[1] - 1, bounds[1] - 1);
        let scale = x[j] / u_values[diagonal];
        x[j] = scale;
        subtract(
            x,
            &symbolic.u_row_indices[above.clone()],
            &u_values[above],
            scale,
        );
    }
    Ok(())
}
