//! LU factorization driver: input validation, working copy, and path dispatch.

use super::eliminate::{lu_eliminate_blocked, lu_eliminate_complete, lu_eliminate_range};
use super::LuDecomposition;
use crate::application::linalg::thresholds::machine_epsilon;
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

/// Compute the LU decomposition of a square matrix.
///
/// The input may be strided/transposed; it is copied once into row-major
/// working storage, and kept intact alongside the working copy so the
/// growth safeguard below can re-factor it. [`lu_decompose_owned`] factors
/// a matrix that is no longer needed. Elimination dispatches on the factor
/// working set (the crate-private `lu_uses_blocked_path` gate): past the
/// shared LLC it runs right-looking blocked LU with BLAS-3 trailing
/// updates, while cache-resident sizes keep the unblocked SIMD-axpy path,
/// which runs at cache bandwidth there (benchmarks.md "Blocked LU
/// cache-resident regression").
///
/// Growth safeguard: partial pivoting's growth factor is measured on every
/// factorization (`max|U| / max|A|`, reported by
/// [`LuDecomposition::growth_factor`]). Growth is bounded by `2^(n−1)` and
/// the bound is attained — Wilkinson's matrix family reaches it while
/// staying well conditioned (`cond∞ ≈ n`), so an unguarded solve reports
/// success with a solution that is not backward stable at all (componentwise
/// backward error 0.34 at `n = 64`, measured pre-safeguard). When the
/// measured growth makes the classical backward-error bound `n·ε·growth`
/// exceed `1e-6` (the growth limit), the pristine input is re-factored with
/// complete pivoting — growth `O(n)` on the adversarial family — and the
/// returned decomposition carries the column permutation
/// ([`LuDecomposition::col_pivots`]). Ordinary inputs sit orders of
/// magnitude below the limit (growth ≤ 38 across the crate's fixtures and
/// random batteries at every size probed), so their factorizations are the
/// partial-pivoting ones, bit for bit.
///
/// Returns [`LetoError::ShapeMismatch`] for non-square input and
/// [`LetoError::SingularMatrix`] when a pivot column is exactly zero (the
/// matrix is singular to working precision).
pub fn lu_decompose<T: RealScalar>(matrix: &ArrayView2<'_, T>) -> Result<LuDecomposition<T>> {
    let n = square_order(matrix.shape())?;
    let working = matrix.to_contiguous().into_vec();
    factor_recoverable(working, n, || matrix.to_contiguous().into_vec())
}

/// Compute the LU decomposition of a square matrix, consuming it.
///
/// The factors equal those of [`lu_decompose`] on the same matrix. The
/// elements are snapshotted once into row-major order and the snapshot is
/// kept next to the working copy for the duration of the call, so the
/// growth safeguard can re-factor the pristine input if partial pivoting's
/// growth runs away; the snapshot is dropped when the call returns, leaving
/// the one factor buffer in the decomposition.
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
    let mut source = matrix.into_vec();
    // Storage may be longer than the layout that views it.
    source.truncate(n * n);
    factor_in_place(source.clone(), n, &source)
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

/// The growth factor at which the default path stops trusting a
/// partial-pivoting factorization: the classical componentwise
/// backward-error bound of an LU solve is `~n·ε·growth` (`ε` the scalar's
/// machine epsilon), and the safeguard re-factors with complete pivoting
/// once that bound passes `1e-6` — long before the error can approach the
/// `3e-1` measured on Wilkinson's family at `n = 64`, and orders of
/// magnitude above the growth of ordinary inputs. The `2^10` floor keeps
/// the trigger out of reach of ordinary inputs for reduced-precision
/// scalars, whose `ε` alone brings the bound near `1e-6` at moderate `n`.
fn growth_limit<T: RealScalar>(n: usize) -> T {
    let floor = T::from_f64(1024.0);
    let bound = T::from_f64(1.0e-6).div(T::from_count(n.max(1)).mul(machine_epsilon::<T>()));
    if bound > floor {
        bound
    } else {
        floor
    }
}

/// Growth factor of a packed factorization: `max|U| / max|A|`, with
/// `max|A|` the factored matrix's largest entry magnitude. `1` for a zero
/// or empty input, whose elimination has nothing to grow.
fn growth_factor<T: RealScalar>(factors: &[T], n: usize, input_max: T) -> T {
    if input_max == T::ZERO {
        return T::ONE;
    }
    let mut max_u = T::ZERO;
    for i in 0..n {
        let row_max = T::abs_max_slice(&factors[i * n + i..i * n + n]);
        if row_max > max_u {
            max_u = row_max;
        }
    }
    max_u.div(input_max)
}

/// Factor `a`, the row-major elements of an `n × n` matrix, in its own
/// buffer. `source` holds the same elements, pristine: the growth
/// safeguard re-factors from it when partial pivoting's growth factor
/// exceeds [`growth_limit`].
fn factor_in_place<T: RealScalar>(a: Vec<T>, n: usize, source: &[T]) -> Result<LuDecomposition<T>> {
    factor_recoverable(a, n, || source.to_vec())
}

/// A CSR caller can reconstruct pristine input on exceptional growth, so
/// it need not keep a second dense matrix alive during elimination.
pub(crate) fn factor_recoverable<T: RealScalar>(
    mut a: Vec<T>,
    n: usize,
    restore: impl FnOnce() -> Vec<T>,
) -> Result<LuDecomposition<T>> {
    if !a.iter().all(|value| value.is_finite()) {
        return Err(LetoError::InvalidInput(
            "LU input contains a non-finite value".into(),
        ));
    }
    let input_max = T::abs_max_slice(&a);

    let mut pivots: Vec<usize> = (0..n).collect();
    let mut sign = 1i8;

    if lu_uses_blocked_path(cached_cache_geometry(), n, core::mem::size_of::<T>()) {
        lu_eliminate_blocked(&mut a, n, &mut pivots, &mut sign)?;
    } else {
        lu_eliminate_range(&mut a, n, 0..n, n, &mut pivots, &mut sign)?;
    }

    let growth = growth_factor(&a, n, input_max);
    if growth <= growth_limit::<T>(n) {
        return Ok(LuDecomposition {
            factors: Array2::from_shape_vec([n, n], a).expect("square factor storage"),
            pivots,
            sign,
            col_pivots: None,
            growth,
        });
    }

    // Growth safeguard (leto #592): the partial-pivoting factors are
    // numerically worthless on this input — re-factor the pristine matrix
    // with complete pivoting, whose growth on the adversarial family is
    // O(n), and carry the column permutation in the decomposition.
    drop(a);
    let mut factored = restore();
    let mut row_pivots: Vec<usize> = (0..n).collect();
    let mut col_pivots: Vec<usize> = (0..n).collect();
    let mut complete_sign = 1i8;
    lu_eliminate_complete(
        &mut factored,
        n,
        &mut row_pivots,
        &mut col_pivots,
        &mut complete_sign,
    )?;
    let growth = growth_factor(&factored, n, input_max);
    Ok(LuDecomposition {
        factors: Array2::from_shape_vec([n, n], factored).expect("square factor storage"),
        pivots: row_pivots,
        sign: complete_sign,
        col_pivots: Some(col_pivots),
        growth,
    })
}
