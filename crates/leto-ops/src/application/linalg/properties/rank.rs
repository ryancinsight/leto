//! Numerical matrix rank via the singular-value spectrum.

use crate::domain::real::RealScalar;
use leto::{ArrayView2, LetoError, Result};

/// Numerical rank: the count of singular values above a relative threshold.
///
/// ```
/// use leto::Array2;
/// use leto_ops::{matrix_rank, matrix_rank_with_tolerance};
///
/// let full = Array2::from_shape_vec([2, 2], vec![1.0_f64, 0.0, 0.0, 3.0]).unwrap();
/// assert_eq!(matrix_rank(&full.view()).unwrap(), 2);
///
/// let nearly_zero = Array2::from_shape_vec([2, 2], vec![1.0_f64, 0.0, 0.0, 1.0e-12]).unwrap();
/// assert_eq!(matrix_rank_with_tolerance(&nearly_zero.view(), 1.0e-9).unwrap(), 1);
/// ```
///
/// # Theorem (rank equals the number of nonzero singular values)
/// For `A = U Σ Vᵀ` with `U, V` having orthonormal columns,
/// `rank(A) = #{ i : σᵢ ≠ 0 }`.
/// *Proof:* orthonormal-column factors are injective linear maps, so they
/// preserve rank; hence `rank(A) = rank(Σ)`. A (rectangular) diagonal matrix's
/// rank is exactly the number of nonzero diagonal entries. ∎
///
/// Exact rank is discontinuous under round-off, so the numerical rank counts
/// `σᵢ > τ · σ_max` for a *relative* tolerance `τ`: any singular value below the
/// noise floor of the largest is treated as structurally zero. This is the same
/// SVD-truncation criterion leto's `rank` uses.
///
/// Single source of truth: the spectrum is computed by
/// [`singular_values`](crate::singular_values) (which already returns zeros for
/// rank-deficient inputs); this function adds only the threshold count — there
/// is no second SVD path.
///
/// # Errors
/// Propagates [`LetoError`](leto::LetoError) for empty or non-finite input
/// (from the singular-value kernel).
#[inline]
pub fn matrix_rank_with_tolerance<T: RealScalar>(
    matrix: &ArrayView2<'_, T>,
    relative_tolerance: T,
) -> Result<usize> {
    let spectrum = crate::singular_values(matrix)?;
    Ok(spectrum_rank(spectrum.iter().copied(), relative_tolerance).0)
}

/// Numerical rank with a conservative default relative tolerance (`1e-9`).
///
/// See [`matrix_rank_with_tolerance`] for the criterion and proof.
///
/// # Errors
/// Propagates [`LetoError`](leto::LetoError) for empty or non-finite input.
#[inline]
pub fn matrix_rank<T: RealScalar>(matrix: &ArrayView2<'_, T>) -> Result<usize> {
    matrix_rank_with_tolerance(matrix, default_rank_tolerance::<T>())
}

/// Conservative relative singular-value floor used by [`matrix_rank`].
#[inline]
fn default_rank_tolerance<T: RealScalar>() -> T {
    T::ONE.div(T::from_count(1_000_000_000))
}

/// Numerical column identifiability of a matrix in the caller's parameter scaling.
///
/// A wide matrix is never full column rank even when every returned singular
/// value is positive. Undefined (or numerically singular) condition numbers
/// (and unrepresentable quotients) are represented by `None`,
/// not a finite pseudo-condition number.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatrixRankDiagnostics<T> {
    /// Number of singular values strictly above the relative cutoff.
    pub rank: usize,
    /// Number of matrix columns (parameters).
    pub columns: usize,
    /// Largest singular value, in the caller's scaling.
    pub sigma_max: T,
    /// Smallest singular value, including implicit zeros of wide matrices.
    pub sigma_min: T,
    /// Two-norm condition number when all columns are numerically identified
    /// and the quotient is representable.
    pub condition_number: Option<T>,
}

/// Compute rank and conditioning with one undamped, values-only SVD.
///
/// Scale columns in physically meaningful units before calling this routine.
/// It does not square the spectrum by forming normal equations, and does not
/// silently rescale the columns. The relative tolerance must be in (0, 1).
///
/// # Errors
/// Rejects invalid tolerance, empty or nonfinite input or a failed SVD.
pub fn matrix_rank_diagnostics<T: RealScalar>(
    matrix: &ArrayView2<'_, T>,
    relative_tolerance: T,
) -> Result<MatrixRankDiagnostics<T>> {
    if !(relative_tolerance > T::ZERO && relative_tolerance < T::ONE) {
        return Err(LetoError::InvalidInput(
            "rank tolerance must be in (0, 1)".into(),
        ));
    }
    let spectrum = crate::singular_values(matrix)?;
    let (rank, sigma_max, mut sigma_min) =
        spectrum_rank(spectrum.iter().copied(), relative_tolerance);
    let columns = matrix.shape()[1];
    if matrix.shape()[0] < columns {
        sigma_min = T::ZERO;
    }
    let condition_number = if rank == columns && sigma_min > T::ZERO {
        let kappa = sigma_max.div(sigma_min);
        kappa.is_finite().then_some(kappa)
    } else {
        None
    };
    Ok(MatrixRankDiagnostics {
        rank,
        columns,
        sigma_max,
        sigma_min,
        condition_number,
    })
}

// Shared threshold count for the legacy rank API and the new diagnostics.
fn spectrum_rank<T: RealScalar>(
    values: impl Iterator<Item = T> + Clone,
    relative_tolerance: T,
) -> (usize, T, T) {
    let max = values
        .clone()
        .fold(T::ZERO, |m, s| if s > m { s } else { m });
    let min = values.clone().fold(max, |m, s| if s < m { s } else { m });
    let rank = if max > T::ZERO {
        let threshold = max.mul(relative_tolerance);
        values.filter(|&s| s > threshold).count()
    } else {
        0
    };
    (rank, max, min)
}

#[cfg(test)]
mod diagnostics_tests {
    use super::*;
    use leto::Array2;

    #[test]
    fn full_deficient_and_wide() -> Result<()> {
        let full = Array2::from_shape_vec([3, 2], vec![4.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0])?;
        let report = matrix_rank_diagnostics(&full.view(), 1e-9)?;
        assert_eq!(report.rank, 2);
        assert!((report.condition_number.unwrap_or_default() - 4.0).abs() < 1e-12);
        let deficient = Array2::from_shape_vec([2, 2], vec![1.0_f64, 1.0, 2.0, 2.0])?;
        let report = matrix_rank_diagnostics(&deficient.view(), 1e-9)?;
        assert_eq!(report.rank, 1);
        assert!(report.condition_number.is_none());
        let wide = Array2::from_shape_vec([2, 3], vec![1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0])?;
        let report = matrix_rank_diagnostics(&wide.view(), 1e-9)?;
        assert_eq!(report.rank, 2);
        assert_eq!(report.columns, 3);
        assert!(report.condition_number.is_none());
        assert!(matrix_rank_diagnostics(&full.view(), f64::NAN).is_err());
        let reversed = Array2::from_shape_vec([3, 2], vec![0.0_f64, 0.0, 1.0, 0.0, 0.0, 4.0])?;
        let reordered = matrix_rank_diagnostics(&reversed.view(), 1e-9)?;
        assert_eq!(reordered.rank, 2);
        assert!((reordered.condition_number.unwrap_or_default() - 4.0).abs() < 1e-12);
        let zero = Array2::<f64>::zeros([3, 2]);
        assert_eq!(matrix_rank_diagnostics(&zero.view(), 1e-9)?.rank, 0);
        let bad = Array2::from_shape_vec([1, 1], vec![f64::NAN])?;
        assert!(matrix_rank_diagnostics(&bad.view(), 1e-9).is_err());
        Ok(())
    }
}
