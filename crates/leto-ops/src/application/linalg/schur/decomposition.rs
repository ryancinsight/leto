//! Real Schur decomposition type and driver entry points.

use super::{francis, standard_block, standardize};
use crate::application::linalg::scaling::{self, GateBound};
use crate::application::linalg::thresholds;
use crate::domain::real::RealScalar;
use leto::Complex;
use leto::{Array2, ArrayView2, LetoError, Result};

/// The matrix-tier gate for the Francis family (`schur`, `eigenvalues`):
/// degree 2, bound `2^(2r)`, `r = ⌈log₂(‖A‖_F/‖A‖_max)⌉`
/// ([`scaling::norm_ratio_log2`]).
///
/// The kernels form every local product scale-safely (`francis.rs`'s shift,
/// first column and `stack_reflector`, `standard_block.rs`'s `dlanv2`, the
/// Hessenberg reflector), and `stack_reflector`'s `v` is normalized as
/// `dlarfg`'s (`|vᵢ| ≤ 1`, `τ ≤ 2`), so the reflector applications
/// (`francis::bulge::apply_left`, `apply_right`) are sums of at most three
/// entry-scale terms: `|vᵀ·H[rows, j]| ≤ √3·‖A‖₂ ≤ √3·2^r·‖A‖_max`
/// (orthogonal similarity). The degree-1 sums (the Hessenberg reduction's
/// `vᵀ·A` with `‖v‖₂ ≤ 4√n`, `householder::reflect_in_place`; the deflation
/// test's `|hᵢᵢ| + |hᵢ₊₁ᵢ₊₁|`) are at most `4√n·2^r·‖A‖_max`.
///
/// The range stays degree 2, the form of LAPACK `dgees`/`dgeev`, which
/// scale `‖A‖_max` into `[√safmin/ε, ε/√safmin]` before `dlahqr`; it covers
/// the degree-1 sums (`(Ω·2^−2r)^½ ≤ Ω/(4√n·2^r)` for every order
/// `n ≤ Ω/16`), and its lower end `√smlnum` leaves the converging
/// subdiagonals `√smlnum/safmin` of headroom above the subnormals.
///
/// Deflation floor: `francis::run` also deflates subdiagonals at or below
/// [`francis::deflation_floor`]` = safmin`, at most `n` of them, so the gate's
/// lower end is raised until `√n·safmin ≤ ε·2^l·‖A‖_max ≤ ε·‖A‖_F`
/// ([`thresholds::deflation_count_log2`], [`scaling::norm_ratio_floor_log2`]).
#[cfg(test)]
pub(super) fn francis_bound<T: RealScalar>(n: usize) -> impl FnOnce(&[T], T) -> GateBound {
    francis_bound_impl(n)
}
#[cfg(not(test))]
fn francis_bound<T: RealScalar>(n: usize) -> impl FnOnce(&[T], T) -> GateBound {
    francis_bound_impl(n)
}

fn francis_bound_impl<T: RealScalar>(n: usize) -> impl FnOnce(&[T], T) -> GateBound {
    move |values, largest| GateBound {
        factor_log2: 2 * scaling::norm_ratio_log2(values, largest),
        floor_log2: thresholds::deflation_count_log2(n)
            - scaling::norm_ratio_floor_log2(values, largest),
    }
}

/// Real Schur decomposition `A = Q T Qᵀ`.
#[derive(Debug, Clone)]
pub struct RealSchur<T> {
    q: Vec<T>,
    t: Vec<T>,
    n: usize,
}

/// Compute the real Schur decomposition of a square real matrix.
///
/// # Errors
/// [`LetoError::ShapeMismatch`] for non-square input;
/// [`LetoError::StorageError`] for non-finite input;
/// [`LetoError::ConvergenceError`] for QR non-convergence: `residual` is
/// the stalled block's smallest subdiagonal relative to its neighbourhood,
/// `tol` the `ε` it had to reach.
pub fn schur<T: RealScalar>(matrix: &ArrayView2<'_, T>) -> Result<RealSchur<T>> {
    let [rows, cols] = matrix.shape();
    if rows != cols {
        return Err(LetoError::ShapeMismatch {
            lhs: vec![rows, cols],
            rhs: vec![rows, rows],
        });
    }
    let n = rows;
    if n == 0 {
        return Ok(RealSchur {
            q: vec![],
            t: vec![],
            n: 0,
        });
    }

    // Balance by an exact power of two; `Q` is scale-invariant, `T` scales.
    let balanced = scaling::balanced(matrix, 2, francis_bound(n))?;
    let (view, exponent) = match &balanced {
        Some((scaled, exponent)) => (scaled.view(), *exponent),
        None => (*matrix, 0),
    };

    // Reduce to Hessenberg (validates finiteness; reused — SSOT). `H = Qᴴᵀ A Qᴴ`.
    let hess = crate::hessenberg(&view)?;
    let (q_arr, h_arr) = hess.into_parts();
    let mut q: Vec<T> = q_arr.into_vec();
    let mut t: Vec<T> = h_arr.into_vec();

    francis::run::<T, true>(&mut t, &mut q, n)?;
    standardize::standardize(&mut t, &mut q, n);
    scaling::restore(
        &mut t,
        exponent,
        "Schur form entry exceeds the scalar range",
    )?;

    Ok(RealSchur { q, t, n })
}

/// Eigenvalues of a square real matrix, **without** forming the Schur vectors.
///
/// Reduces to Hessenberg, runs the Francis double-shift QR with Q-accumulation
/// disabled (the `apply_right(z, …)` similarity update is DCE'd at
/// monomorphization — zero cost), and reads the eigenvalues off the resulting
/// quasi-triangular blocks. Standardization is skipped because the eigenvalues of
/// a 2×2 block are extracted from its quadratic regardless of whether the block
/// is triangularized. This is the fast path backing
/// [`eigenvalues`](crate::eigenvalues); the full [`schur()`] retains the `Q` path.
///
/// # Errors
/// [`LetoError::ShapeMismatch`] for non-square input;
/// [`LetoError::StorageError`] for non-finite input;
/// [`LetoError::ConvergenceError`] for QR non-convergence: `residual` is
/// the stalled block's smallest subdiagonal relative to its neighbourhood,
/// `tol` the `ε` it had to reach.
pub(crate) fn real_eigenvalues<T: RealScalar>(
    matrix: &ArrayView2<'_, T>,
) -> Result<Vec<Complex<T>>> {
    let [rows, cols] = matrix.shape();
    if rows != cols {
        return Err(LetoError::ShapeMismatch {
            lhs: vec![rows, cols],
            rhs: vec![rows, rows],
        });
    }
    let n = rows;
    if n == 0 {
        return Ok(Vec::new());
    }
    // Eigenvalues-only: reduce to Hessenberg without accumulating Q (similarity
    // invariance means the Schur vectors are never needed), saving the O(n³) Q
    // update. Mirrors the `ACCUMULATE_Q = false` Francis stage below.
    // Balance by an exact power of two; eigenvalues scale with the matrix.
    let balanced = scaling::balanced(matrix, 2, francis_bound(n))?;
    let (view, exponent) = match &balanced {
        Some((scaled, exponent)) => (scaled.view(), *exponent),
        None => (*matrix, 0),
    };
    let (mut h, hn) = crate::application::linalg::hessenberg::hessenberg_values(&view)?;
    debug_assert_eq!(hn, n);
    // No Schur vectors: pass an empty accumulator; the const-generic guarantees
    // it is never touched.
    let mut unused: [T; 0] = [];
    francis::run::<T, false>(&mut h, &mut unused, n)?;
    let mut eigenvalues = eigenvalues_from_quasi_triangular(&h, n);
    if exponent != 0 {
        let mut parts: Vec<T> = eigenvalues.iter().flat_map(|z| [z.re, z.im]).collect();
        scaling::restore(&mut parts, exponent, "eigenvalue exceeds the scalar range")?;
        for (z, pair) in eigenvalues.iter_mut().zip(parts.chunks_exact(2)) {
            *z = Complex::new(pair[0], pair[1]);
        }
    }
    Ok(eigenvalues)
}

/// Read the eigenvalues off a real quasi-upper-triangular matrix `t` (`n × n`):
/// each 1×1 block is a real eigenvalue, each 2×2 block (nonzero subdiagonal)
/// yields its pair through LAPACK `dlanv2`
/// ([`standard_block`]). Shared by
/// [`RealSchur::eigenvalues`] and [`real_eigenvalues`] (SSOT).
///
/// The characteristic quadratic `(tr ± √(tr² − 4·det))/2` cancels to rounding
/// level on a double eigenvalue (`O(√ε)` errors) and over- or underflows for
/// entries near the ends of the range (`f32` at `2⁻⁸⁶` returned `{3, 3}` for
/// `{2, 4}`); `dlanv2` avoids both.
pub(crate) fn eigenvalues_from_quasi_triangular<T: RealScalar>(
    t: &[T],
    n: usize,
) -> Vec<Complex<T>> {
    let mut eigs = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        let is_block = i + 1 < n && t[(i + 1) * n + i] != T::ZERO;
        if is_block {
            let (re1, im1, re2, im2) = standard_block::standardize_block(
                t[i * n + i],
                t[i * n + i + 1],
                t[(i + 1) * n + i],
                t[(i + 1) * n + i + 1],
            )
            .eigenvalues();
            eigs.push(Complex::new(re1, im1));
            eigs.push(Complex::new(re2, im2));
            i += 2;
        } else {
            eigs.push(Complex::new(t[i * n + i], T::ZERO));
            i += 1;
        }
    }
    eigs
}

impl<T: RealScalar> RealSchur<T> {
    /// The orthogonal Schur-vector matrix `Q` (`n × n`).
    #[must_use]
    pub fn q(&self) -> Array2<T> {
        Array2::from_shape_vec([self.n, self.n], self.q.clone()).expect("Q shape matches storage")
    }

    /// The real quasi-upper-triangular factor `T` (`n × n`).
    #[must_use]
    pub fn t(&self) -> Array2<T> {
        Array2::from_shape_vec([self.n, self.n], self.t.clone()).expect("T shape matches storage")
    }

    /// Consume the decomposition and return `(Q, T)` without copying.
    #[must_use]
    pub fn into_parts(self) -> (Array2<T>, Array2<T>) {
        let q = Array2::from_shape_vec([self.n, self.n], self.q).expect("Q shape matches storage");
        let t = Array2::from_shape_vec([self.n, self.n], self.t).expect("T shape matches storage");
        (q, t)
    }

    /// Eigenvalues read off the diagonal blocks of `T` (real and complex).
    #[must_use]
    pub fn eigenvalues(&self) -> Vec<Complex<T>> {
        eigenvalues_from_quasi_triangular(&self.t, self.n)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test scope")]
mod bidi_tests {
    use super::*;
    use leto::Storage;

    #[test]
    fn orthogonal_decompositions_into_parts_preserve_factors() {
        let a = Array2::from_shape_vec(
            [3, 3],
            vec![4.0_f64, 1.0, -2.0, 1.0, 2.0, 0.0, -2.0, 0.0, 3.0],
        )
        .unwrap();

        let hess = crate::hessenberg(&a.view()).unwrap();
        let h_ref = hess.h().clone();
        let (hq, hh) = hess.into_parts();
        assert_eq!(hq.shape(), [3, 3]);
        assert_eq!(hh.storage().as_slice(), h_ref.storage().as_slice());

        let bidi = crate::bidiagonalize(&a.view()).unwrap();
        let b_ref = bidi.b().clone();
        let (bu, bb, bv) = bidi.into_parts();
        assert_eq!(bu.shape(), [3, 3]);
        assert_eq!(bv.shape(), [3, 3]);
        assert_eq!(bb.storage().as_slice(), b_ref.storage().as_slice());

        let s = schur(&a.view()).unwrap();
        let t_ref = s.t();
        let (sq, st) = s.into_parts();
        assert_eq!(sq.shape(), [3, 3]);
        assert_eq!(st.storage().as_slice(), t_ref.storage().as_slice());
    }
}
