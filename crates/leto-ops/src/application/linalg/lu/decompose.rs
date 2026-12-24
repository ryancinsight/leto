//! LU factorization driver: input validation, working copy, and path dispatch.

use super::eliminate::{lu_eliminate_blocked, lu_eliminate_range};
use super::LuDecomposition;
use crate::domain::real::RealScalar;
use crate::infrastructure::cache::{
    cached_cache_geometry, working_set_spills_llc_for_geometry, CacheGeometry,
};
use leto::{Array2, ArrayView2, LetoError, Result};

/// Whether an `n × n` LU over `element_bytes`-wide scalars runs the blocked
/// (BLAS-3) path: exactly when the factor working set spills past the shared
/// LLC, the same cache-aware threshold the parallel policy uses
/// ([`working_set_spills_llc_for_geometry`]). Cache-resident sizes keep the
/// unblocked SIMD-axpy path, which runs at cache bandwidth there.
pub(crate) fn lu_uses_blocked_path(
    geometry: CacheGeometry,
    n: usize,
    element_bytes: usize,
) -> bool {
    let working_set = n.saturating_mul(n).saturating_mul(element_bytes);
    working_set_spills_llc_for_geometry(geometry, working_set)
}

/// Compute the partially pivoted LU decomposition of a square matrix.
///
/// The input may be strided/transposed; it is copied once into row-major
/// working storage. [`lu_decompose_owned`] factors a matrix that is no longer
/// needed without that copy. Elimination dispatches on the factor working set
/// (the crate-private `lu_uses_blocked_path` gate): past the shared LLC it
/// runs right-looking blocked LU with BLAS-3 trailing updates, while
/// cache-resident sizes keep
/// the unblocked SIMD-axpy path, which runs at cache bandwidth there
/// (benchmarks.md "Blocked LU cache-resident regression"). Returns
/// [`LetoError::ShapeMismatch`] for non-square input and
/// [`LetoError::StorageError`] when a pivot column is exactly zero (the
/// matrix is singular to working precision).
pub fn lu_decompose<T: RealScalar>(matrix: &ArrayView2<'_, T>) -> Result<LuDecomposition<T>> {
    let n = square_order(matrix.shape())?;
    factor_in_place(matrix.to_contiguous().into_vec(), n)
}

/// Compute the partially pivoted LU decomposition, reusing the matrix storage.
///
/// The factors equal those of [`lu_decompose`] on the same matrix. A
/// C-contiguous matrix is factored in its own buffer, so one `n × n` buffer is
/// live and not two. Any other layout is copied once into row-major order.
///
/// # Errors
///
/// As [`lu_decompose`]. The matrix is consumed in every case.
///
/// # Examples
///
/// ```
/// use leto::Array2;
/// use leto_ops::lu_decompose_owned;
///
/// let a = Array2::from_shape_vec([2, 2], vec![0.0_f64, 2.0, 4.0, 1.0]).unwrap();
/// let lu = lu_decompose_owned(a).unwrap();
/// assert_eq!(lu.pivots(), &[1, 0]);
/// assert_eq!(lu.det(), -8.0);
/// ```
pub fn lu_decompose_owned<T: RealScalar>(matrix: Array2<T>) -> Result<LuDecomposition<T>> {
    let n = square_order(matrix.shape())?;
    let mut values = matrix.into_vec();
    // Storage may be longer than the layout that views it.
    values.truncate(n * n);
    factor_in_place(values, n)
}

fn square_order([rows, cols]: [usize; 2]) -> Result<usize> {
    if rows == cols {
        Ok(rows)
    } else {
        Err(LetoError::ShapeMismatch {
            lhs: vec![rows, cols],
            rhs: vec![rows, rows],
        })
    }
}

/// Factor `a`, the row-major elements of an `n × n` matrix, in its own buffer.
fn factor_in_place<T: RealScalar>(mut a: Vec<T>, n: usize) -> Result<LuDecomposition<T>> {
    if !a.iter().all(|value| value.is_finite()) {
        return Err(LetoError::StorageError {
            reason: "LU input contains a non-finite value".to_string(),
        });
    }

    let mut pivots: Vec<usize> = (0..n).collect();
    let mut sign = 1i8;

    if lu_uses_blocked_path(cached_cache_geometry(), n, core::mem::size_of::<T>()) {
        lu_eliminate_blocked(&mut a, n, &mut pivots, &mut sign)?;
    } else {
        lu_eliminate_range(&mut a, n, 0..n, n, &mut pivots, &mut sign)?;
    }

    Ok(LuDecomposition {
        factors: Array2::from_shape_vec([n, n], a).expect("square factor storage"),
        pivots,
        sign,
    })
}
