//! LU decomposition with partial pivoting: `P · A = L · U`.
//!
//! Growth safeguard: partial pivoting's growth factor can reach `2^(n−1)`
//! (Wilkinson's matrix family), silently destroying backward stability on
//! well-conditioned matrices. [`lu_decompose`] measures the growth of every
//! factorization and re-factors with complete pivoting when it passes the
//! safeguard limit, so the returned decomposition is always one whose
//! solves are backward stable; see [`LuDecomposition::growth_factor`] and
//! [`LuDecomposition::col_pivots`].
//!
//! Vertical structure (SoC, mirroring `qr/{decompose, solve}`): the `decompose`
//! leaf owns the factorization driver ([`lu_decompose`]) and the blocked-path
//! gate; the `eliminate` leaf owns the elimination kernels; the `solvers`
//! leaf owns substitution, the determinant, and the one-call conveniences.
//! This module owns the [`LuDecomposition`] type and its materialization
//! accessors.

pub mod decompose;
pub mod eliminate;
pub mod solvers;

pub use decompose::{lu_decompose, lu_decompose_owned};
pub use solvers::{det, inv, solve};

#[cfg(test)]
mod tests;

use crate::domain::real::RealScalar;
use leto::{Array2, Storage};

/// LU decomposition of a square matrix: ordinarily partial pivoting,
/// `P · A = L · U`.
///
/// `L` (unit lower-triangular) and `U` (upper-triangular) are packed into one
/// row-major `n × n` factor matrix (`L` strictly below the diagonal, `U` on
/// and above it); `pivots` records the row permutation; `sign` is the
/// permutation parity (`+1`/`-1`), used by [`det`](Self::det).
///
/// When partial pivoting's growth factor on the input passes the safeguard
/// limit (see [`lu_decompose`]), the factors instead come from complete
/// pivoting, `P · A · Q = L · U`, and [`col_pivots`](Self::col_pivots)
/// carries the column permutation `Q`. Solves, the determinant, and the
/// inverse account for `Q` internally; only readers of the raw
/// [`factors`](Self::factors) need to know which form they hold.
///
/// Generic over `T: RealScalar`; elimination runs in the native precision of
/// `T` per the `Scalar` contract (no hidden widening — a caller needing a
/// wider working precision converts the input explicitly). Driver: CFDrs
/// `cfd-math` dense solver paths (leto replacement Stage A1).
#[derive(Debug, Clone)]
pub struct LuDecomposition<T> {
    pub(super) factors: Array2<T>,
    pub(super) pivots: Vec<usize>,
    pub(super) sign: i8,
    pub(super) col_pivots: Option<Vec<usize>>,
    pub(super) growth: T,
}

impl<T: RealScalar> LuDecomposition<T> {
    /// Construct an LU decomposition directly from its raw components.
    ///
    /// The parts are taken to be a partial-pivoting factorization (no column
    /// permutation). The factored matrix is not available to this
    /// constructor, so [`growth_factor`](Self::growth_factor) is recorded
    /// relative to the largest packed entry rather than to `max|A|`.
    #[must_use]
    #[inline]
    pub fn from_raw_parts(factors: Array2<T>, pivots: Vec<usize>, sign: i8) -> Self {
        let n = pivots.len();
        let packed = factors.storage().as_slice();
        let mut max_u = T::ZERO;
        let mut max_packed = T::ZERO;
        for i in 0..n {
            for j in 0..n {
                let mag = packed[i * n + j].abs();
                if mag > max_packed {
                    max_packed = mag;
                }
                if j >= i && mag > max_u {
                    max_u = mag;
                }
            }
        }
        let growth = if max_packed == T::ZERO {
            T::ONE
        } else {
            max_u.div(max_packed)
        };
        Self {
            factors,
            pivots,
            sign,
            col_pivots: None,
            growth,
        }
    }

    /// Matrix dimension `n`.
    #[must_use]
    #[inline]
    pub fn dim(&self) -> usize {
        self.pivots.len()
    }

    /// The packed `L`/`U` factor matrix (unit `L` strictly below the
    /// diagonal, `U` on and above it), in row-major order. When
    /// [`col_pivots`](Self::col_pivots) is `Some`, these are the factors of
    /// `P · A · Q`, not of `P · A`.
    #[must_use]
    #[inline]
    pub fn factors(&self) -> &Array2<T> {
        &self.factors
    }

    /// The permutation pivots vector.
    #[must_use]
    #[inline]
    pub fn pivots(&self) -> &[usize] {
        &self.pivots
    }

    /// The column permutation of a safeguarded (complete-pivoting)
    /// factorization: `col_pivots()[k]` is the original column now at
    /// position `k`, and the packed factors satisfy `P · A · Q = L · U`.
    /// `None` for an ordinary partial-pivoting factorization, where `Q` is
    /// the identity.
    #[must_use]
    #[inline]
    pub fn col_pivots(&self) -> Option<&[usize]> {
        self.col_pivots.as_deref()
    }

    /// The growth factor of the factorization this decomposition holds:
    /// `max|U| / max|A|` over the factored matrix. Partial pivoting admits
    /// growth up to `2^(n−1)`; a value far above the safeguard limit is
    /// never returned, because such an input is re-factored with complete
    /// pivoting first (whose growth is the value reported then).
    #[must_use]
    #[inline]
    pub fn growth_factor(&self) -> T {
        self.growth
    }
}
