//! Triangular-solve path: [`NumericLu::solve`]/[`NumericLu::solve_into`] and
//! the shared [`triangular_solve_into`] core reused by `lu_sparse::OwnedNumericLu`.

use super::super::lu_symbolic::SymbolicLu;
use super::types::NumericLu;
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
        triangular_solve_into(
            self.symbolic,
            &self.l_values,
            &self.u_values,
            &self.row_perm,
            rhs,
            out,
        )
    }
}

/// Shared triangular-solve core: `y = P · rhs`, forward-substitute
/// `L · z = y`, back-substitute `U · x = z`, scatter `x` back to original
/// row order into `out`, then apply the column permutation inverse if one
/// was used during symbolic factorization.
///
/// One implementation serves both the borrowing [`NumericLu`] and the
/// owning `lu_sparse::OwnedNumericLu`; the storage convention (original-row
/// indices in the symbolic patterns, slot mapping via the inverse
/// permutation) is stated here once.
///
/// With AMD the factor describes `A[perm, perm]`. Both the RHS gather
/// and solution scatter compose its row indices with `perm`. Natural
/// ordering maps rows directly, without a materialized identity permutation.
pub(in crate::application::sparse) fn triangular_solve_into<T: RealScalar>(
    symbolic: &SymbolicLu,
    l_values: &[T],
    u_values: &[T],
    row_perm: &[usize],
    rhs: &ArrayView1<'_, T>,
    out: &mut ArrayViewMut1<'_, T>,
) -> Result<()> {
    match symbolic.amd_col_perm.as_deref() {
        Some(perm) => {
            solve_with_row_mapping(symbolic, l_values, u_values, row_perm, rhs, out, |row| {
                perm[row]
            })
        }
        None => solve_with_row_mapping(symbolic, l_values, u_values, row_perm, rhs, out, |row| row),
    }
}

fn solve_with_row_mapping<T: RealScalar>(
    symbolic: &SymbolicLu,
    l_values: &[T],
    u_values: &[T],
    row_perm: &[usize],
    rhs: &ArrayView1<'_, T>,
    out: &mut ArrayViewMut1<'_, T>,
    original_row: impl Fn(usize) -> usize,
) -> Result<()> {
    let n = symbolic.n();
    if rhs.shape()[0] != n {
        return Err(LetoError::ShapeMismatch {
            lhs: vec![rhs.shape()[0]],
            rhs: vec![n],
        });
    }
    if out.shape()[0] != n {
        return Err(LetoError::ShapeMismatch {
            lhs: vec![out.shape()[0]],
            rhs: vec![n],
        });
    }
    let mut y = vec![T::ZERO; n];

    // Gather b from the original matrix order into the factor's slot order.
    for (slot, &factor_row) in row_perm.iter().enumerate() {
        y[slot] = *rhs.get([original_row(factor_row)])?;
    }

    // Precompute inverse permutation: row_inv[orig_row] = slot.
    let mut row_inv = vec![0usize; n];
    for (slot, &orig) in row_perm.iter().enumerate() {
        row_inv[orig] = slot;
    }

    // Step 2: Forward-substitute L · z = y.
    // L is unit lower triangular; l_row_indices stores ORIGINAL row
    // indices i > j (in unpermuted order). Map i → slot via row_inv
    // so the update lands in the permuted y buffer.
    let l_col_ptr = &symbolic.l_col_ptr;
    let l_row_indices = &symbolic.l_row_indices;
    for j in 0..n {
        let yj = y[j];
        for (p, &orig_i) in l_row_indices
            .iter()
            .enumerate()
            .take(l_col_ptr[j + 1])
            .skip(l_col_ptr[j])
        {
            let slot_i = row_inv[orig_i];
            y[slot_i] -= l_values[p] * yj;
        }
    }

    // Step 3: Back-substitute U · x = y.
    // U is stored in CSC format with ORIGINAL row indices.  The diagonal
    // entries satisfy u_row_indices[p] == j (slot == original for pivots).
    // Off-diagonal entries at original row i < j are at slot row_inv[i].
    let u_col_ptr = &symbolic.u_col_ptr;
    let u_row_indices = &symbolic.u_row_indices;
    let mut x = y; // reuse buffer; overwritten column by column
    for j in (0..n).rev() {
        // Divide by diagonal U[j,j]  (u_row_indices[p] == j is slot j).
        let u_diag = u_row_indices
            .iter()
            .enumerate()
            .take(u_col_ptr[j + 1])
            .skip(u_col_ptr[j])
            .find(|(_, &r)| r == j)
            .map(|(p, _)| p);
        if let Some(p) = u_diag {
            x[j] = x[j] / u_values[p];
        }
        // Propagate: x[slot_i] -= U[orig_i, j] · x[j] for orig_i < j.
        let xj = x[j];
        for (p, &orig_i) in u_row_indices
            .iter()
            .enumerate()
            .take(u_col_ptr[j + 1])
            .skip(u_col_ptr[j])
        {
            if orig_i < j {
                let slot_i = row_inv[orig_i];
                x[slot_i] -= u_values[p] * xj;
            }
        }
    }

    // Return the slot-order solution in the original matrix order.
    for (slot, &factor_row) in row_perm.iter().enumerate() {
        *out.get_mut([original_row(factor_row)])? = x[slot];
    }
    Ok(())
}
