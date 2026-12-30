//! [`factor_numeric`]: left-looking numeric LU
//! factorization over a precomputed [`SymbolicLu`] pattern.

use super::super::lu_symbolic::SymbolicLu;
use super::super::CscMatrix;
use super::types::NumericLu;
use crate::domain::real::RealScalar;
use leto::{LetoError, Result};

/// Compute the numeric LU factorization of `A` over a precomputed symbolic
/// pattern.
///
/// The symbolic pattern uses natural row order. Each column tests the
/// largest-magnitude surviving entry. A required row exchange hands the
/// original matrix back to the dispatcher for pivoted dense factorization.
/// A successful sparse factor therefore has the identity row permutation.
///
/// The fill of each column is read from `symbolic`, which must come from a
/// matrix whose stored entries include those of `csc`.
///
/// # Errors
///
/// - [`LetoError::ShapeMismatch`] if `csc` is not square, or if
///   `symbolic.n() != csc.nrows()`.
/// - [`LetoError::InvalidInput`] if `csc` stores an entry outside the pattern
///   of `symbolic`.
/// - [`LetoError::SingularMatrix`] for zero pivots or pivots below
///   `pivot_tolerance` times the original column maximum magnitude.
/// - [`LetoError::InvalidInput`] for tolerances outside the finite interval [0, 1].
/// - [`LetoError::PivotRequired`] when a row exchange is required.
///
/// # Examples
///
/// ```
/// use leto_ops::application::sparse::{CooMatrix, factor_numeric, factor_symbolic};
///
/// let mut coo = CooMatrix::new(2, 2);
/// coo.push(0, 0, 4.0_f64);
/// coo.push(0, 1, 1.0_f64);
/// coo.push(1, 0, 1.0_f64);
/// coo.push(1, 1, 3.0_f64);
/// let csc = coo.to_csc();
/// let symbolic = factor_symbolic(&csc);
/// let lu = factor_numeric(&csc, &symbolic, 1e-12).expect("2x2 SPD recovery");
///
/// use leto::{Array1};
/// let b = Array1::from_shape_vec([2], vec![11.0_f64, 11.0]).expect("b shape");
/// let x = lu.solve(&b.view()).expect("solve");
/// assert!((x[0] - 2.0_f64).abs() < 1e-10);
/// assert!((x[1] - 3.0_f64).abs() < 1e-10);
/// ```
pub fn factor_numeric<'a, T: RealScalar>(
    csc: &CscMatrix<T>,
    symbolic: &'a SymbolicLu,
    pivot_tolerance: f64,
) -> Result<NumericLu<'a, T>> {
    let (nrows, ncols) = csc.shape();
    if nrows != ncols {
        return Err(LetoError::ShapeMismatch {
            lhs: vec![nrows, ncols],
            rhs: vec![nrows, nrows],
        });
    }
    let n = nrows;
    if symbolic.n() != n {
        return Err(LetoError::ShapeMismatch {
            lhs: vec![symbolic.n()],
            rhs: vec![n],
        });
    }

    let tol = super::checked_tolerance::<T>(pivot_tolerance)?;

    // CSC indices of A.
    let col_ptr = csc.col_ptr();
    let row_indices = csc.row_indices();
    let values = csc.values();

    let l_col_ptr = &symbolic.l_col_ptr;
    let l_row_indices = &symbolic.l_row_indices;
    let u_col_ptr = &symbolic.u_col_ptr;
    let u_row_indices = &symbolic.u_row_indices;

    // Numeric value buffers matching the symbolic patterns.
    let mut l_values: Vec<T> = vec![T::ZERO; l_row_indices.len()];
    let mut u_values: Vec<T> = vec![T::ZERO; u_row_indices.len()];

    // Dense workspace for one column, zero between columns, and the column
    // whose pattern last held each row.
    let mut work: Vec<T> = vec![T::ZERO; n];
    let mut in_pattern: Vec<usize> = vec![usize::MAX; n];

    // Column j: scatter A[:, j], eliminate with prior columns, pivot, store.
    for j in 0..n {
        let u_range = u_col_ptr[j]..u_col_ptr[j + 1];
        let l_range = l_col_ptr[j]..l_col_ptr[j + 1];
        let u_rows = &u_row_indices[u_range.clone()];
        let l_rows = &l_row_indices[l_range.clone()];
        for &row in u_rows.iter().chain(l_rows) {
            in_pattern[row] = j;
        }
        let entries = col_ptr[j]..col_ptr[j + 1];
        let mut original_max = T::ZERO;
        for (&row, &value) in row_indices[entries.clone()].iter().zip(&values[entries]) {
            if in_pattern[row] != j {
                return Err(LetoError::InvalidInput(format!(
                    "SparseLu: entry ({row}, {j}) is outside the symbolic pattern"
                )));
            }
            if !value.is_finite() {
                return Err(LetoError::InvalidInput(
                    "LU input contains a non-finite value".into(),
                ));
            }
            if value.abs() > original_max {
                original_max = value.abs();
            }
            work[row] = value;
        }

        // The pattern holds every predecessor in ascending order, which is a
        // dependency order, and ends with the diagonal.
        let above_diagonal = match u_rows.split_last() {
            Some((&last, above)) if last == j => above.len(),
            _ => {
                return Err(LetoError::InvalidInput(format!(
                    "SparseLu: symbolic column {j} of U does not end with its diagonal"
                )))
            }
        };
        let u_column = &mut u_values[u_range];
        for (&k, u_kj) in u_rows[..above_diagonal].iter().zip(&mut *u_column) {
            let scale = core::mem::replace(&mut work[k], T::ZERO);
            *u_kj = scale;
            if scale == T::ZERO {
                continue;
            }
            let fan_out = l_col_ptr[k]..l_col_ptr[k + 1];
            let rows = &l_row_indices[fan_out.clone()];
            for (&row, &l_ik) in rows.iter().zip(&l_values[fan_out]) {
                work[row] -= l_ik * scale;
            }
        }

        // Unvisited entries are zero. Keep the diagonal on magnitude ties.
        let pivot = core::mem::replace(&mut work[j], T::ZERO);
        let mut pivot_slot = j;
        let mut pivot_mag = pivot.abs();
        if !pivot_mag.is_finite() {
            return Err(LetoError::NumericalBreakdown("non-finite LU pivot".into()));
        }
        for &slot in l_rows {
            let mag = work[slot].abs();
            if !mag.is_finite() {
                return Err(LetoError::NumericalBreakdown(
                    "non-finite LU candidate".into(),
                ));
            }
            if mag > pivot_mag {
                pivot_mag = mag;
                pivot_slot = slot;
            }
        }
        // Use the input scale before elimination, even after cancellation.
        if pivot_mag == T::ZERO || pivot_mag < tol * original_max {
            return Err(LetoError::SingularMatrix { column: j });
        }
        if pivot_slot != j {
            return Err(LetoError::PivotRequired { column: j });
        }

        u_column[above_diagonal] = pivot;
        for (&row, l_ij) in l_rows.iter().zip(&mut l_values[l_range]) {
            *l_ij = core::mem::replace(&mut work[row], T::ZERO) / pivot;
        }
        debug_assert!(
            work.iter().all(|&value| value == T::ZERO),
            "the symbolic pattern holds all fill of column {j}"
        );
    }

    // Reuse the now-dead symbolic membership tags for the identity
    // permutation exposed by NumericLu. No second n-index allocation.
    for (index, tag) in in_pattern.iter_mut().enumerate() {
        *tag = index;
    }
    Ok(NumericLu {
        symbolic,
        l_values,
        u_values,
        row_perm: in_pattern,
    })
}
