//! Bunch–Kaufman `P A Pᵀ = L D Lᵀ` factorization kernel (partial pivoting).

use crate::domain::real::RealScalar;
use leto::{ArrayView2, LetoError, Result};

/// Factored form: unit lower-triangular `L` (row-major `n×n`), block-diagonal
/// `D` (row-major `n×n`, with 1×1 and 2×2 blocks), the symmetric permutation
/// `perm` (`perm[i]` = original index now at position `i`), and `two[k] = true`
/// marking the start of a 2×2 pivot block at columns `(k, k+1)`.
#[derive(Debug, Clone)]
pub(super) struct Factored<T> {
    pub(super) l: Vec<T>,
    pub(super) d: Vec<T>,
    pub(super) perm: Vec<usize>,
    pub(super) two: Vec<bool>,
    pub(super) n: usize,
}

#[inline]
fn idx(i: usize, j: usize, n: usize) -> usize {
    i * n + j
}

/// Symmetric 2×2 pivot block normalized by its max entry magnitude so
/// determinant and inverse computations do not overflow or underflow on
/// well-conditioned extreme-scale matrices.
pub(super) struct ScaledBlock2x2<T> {
    scale: T,
    s00: T,
    s01: T,
    s11: T,
    det_s: T,
}

impl<T: RealScalar> ScaledBlock2x2<T> {
    pub(super) fn try_new(e00: T, e01: T, e11: T, singular_reason: &str) -> Result<Self> {
        if !e00.is_finite() || !e01.is_finite() || !e11.is_finite() {
            return Err(LetoError::StorageError {
                reason: "Bunch-Kaufman encountered a non-finite 2x2 pivot".to_string(),
            });
        }
        let scale = e00.abs().max(e01.abs()).max(e11.abs());
        if !scale.is_finite() || scale == T::ZERO {
            return Err(LetoError::StorageError {
                reason: singular_reason.to_string(),
            });
        }
        let s00 = e00.div(scale);
        let s01 = e01.div(scale);
        let s11 = e11.div(scale);
        let det_s = s00.mul(s11).sub(s01.mul(s01));
        if !det_s.is_finite() || det_s == T::ZERO {
            return Err(LetoError::StorageError {
                reason: singular_reason.to_string(),
            });
        }
        Ok(Self {
            scale,
            s00,
            s01,
            s11,
            det_s,
        })
    }

    #[inline]
    pub(super) fn scale(&self) -> T {
        self.scale
    }

    #[inline]
    pub(super) fn det_s(&self) -> T {
        self.det_s
    }

    /// Solve `E * x = [c0, c1]` (equivalently `[c0, c1] * E⁻¹` for symmetric
    /// `E`) by dividing by `scale` before applying the normalized adjugate and
    /// `det_s`.
    #[inline]
    pub(super) fn solve_pair(&self, c0: T, c1: T, context: &str) -> Result<(T, T)> {
        if !c0.is_finite() || !c1.is_finite() {
            return Err(LetoError::StorageError {
                reason: format!("{context}: non-finite operand"),
            });
        }
        let y0 = c0.div(self.scale);
        let y1 = c1.div(self.scale);
        let x0 = self.s11.mul(y0).sub(self.s01.mul(y1)).div(self.det_s);
        let x1 = self.s00.mul(y1).sub(self.s01.mul(y0)).div(self.det_s);
        if !x0.is_finite() || !x1.is_finite() {
            return Err(LetoError::StorageError {
                reason: format!("{context}: non-finite 2x2 solve result"),
            });
        }
        Ok((x0, x1))
    }
}

/// Bunch–Kaufman partial-pivoting factorization of a symmetric matrix.
///
/// Maintains a full working copy `a` of the symmetric matrix (mirrored), applies
/// **symmetric** row+column interchanges, and eliminates one 1×1 or 2×2 pivot
/// block per step, accumulating the unit lower factor `L` and block-diagonal `D`.
pub(super) fn factor<T: RealScalar>(matrix: &ArrayView2<'_, T>) -> Result<Factored<T>> {
    let [n, cols] = matrix.shape();
    if n != cols {
        return Err(LetoError::ShapeMismatch {
            lhs: vec![n, cols],
            rhs: vec![n, n],
        });
    }
    if n == 0 {
        return Ok(Factored {
            l: vec![],
            d: vec![],
            perm: vec![],
            two: vec![],
            n: 0,
        });
    }

    // Working full symmetric matrix: one bulk row-major copy (idx is i*n+j, so
    // the contiguous layout matches) instead of per-element bounds-checked gets.
    let mut a = if let Some(slice) = matrix.as_slice() {
        slice.to_vec()
    } else {
        matrix.to_contiguous().into_storage().into_inner()
    };

    // Symmetry + finiteness validation (same contract as UDU).
    let mut scale = T::ZERO;
    for &value in &a {
        if !value.is_finite() {
            return Err(LetoError::StorageError {
                reason: "Bunch-Kaufman input contains a non-finite value".to_string(),
            });
        }
        if value.abs() > scale {
            scale = value.abs();
        }
    }

    let sym_tol = scale.mul(T::ONE.div(T::from_count(1_000_000_000)));
    for i in 0..n {
        for j in (i + 1)..n {
            let diff = a[idx(i, j, n)].sub(a[idx(j, i, n)]).abs();
            if diff > sym_tol {
                return Err(LetoError::StorageError {
                    reason: "Bunch-Kaufman requires a symmetric matrix".to_string(),
                });
            }
        }
    }

    let mut l = vec![T::ZERO; n * n];
    for i in 0..n {
        l[idx(i, i, n)] = T::ONE; // unit diagonal
    }
    let mut d = vec![T::ZERO; n * n];
    let mut perm: Vec<usize> = (0..n).collect();
    let mut two = vec![false; n];

    // alpha = (1 + sqrt(17)) / 8, the Bunch–Kaufman pivot-growth threshold.
    let alpha = T::ONE.add(T::from_count(17).sqrt()).div(T::from_count(8));

    let mut k = 0usize;
    while k < n {
        // Largest off-diagonal magnitude in column k below the diagonal.
        let mut lambda = T::ZERO;
        let mut r = k;
        for i in (k + 1)..n {
            let mag = a[idx(i, k, n)].abs();
            if !mag.is_finite() {
                return Err(LetoError::StorageError {
                    reason: "Bunch-Kaufman encountered a non-finite entry".to_string(),
                });
            }
            if mag > lambda {
                lambda = mag;
                r = i;
            }
        }

        let diag = a[idx(k, k, n)];
        if !diag.is_finite() {
            return Err(LetoError::StorageError {
                reason: "Bunch-Kaufman encountered a non-finite pivot".to_string(),
            });
        }
        if lambda == T::ZERO {
            // Column already eliminated: 1×1 pivot, no interchange.
            d[idx(k, k, n)] = diag;
            k += 1;
            continue;
        }

        let a_kk = diag.abs();
        // Decide pivot kind and interchange target.
        let mut use_two = false;
        let mut swap_with = k; // 1×1 interchange target (k = none)
        if a_kk >= alpha.mul(lambda) {
            // 1×1, diagonal already acceptable.
        } else {
            // sigma = largest off-diagonal magnitude in column r (trailing block).
            let mut sigma = T::ZERO;
            for i in k..n {
                if i != r {
                    let mag = a[idx(i, r, n)].abs();
                    if !mag.is_finite() {
                        return Err(LetoError::StorageError {
                            reason: "Bunch-Kaufman encountered a non-finite entry".to_string(),
                        });
                    }
                    if mag > sigma {
                        sigma = mag;
                    }
                }
            }
            let a_rr = a[idx(r, r, n)].abs();
            if !a_rr.is_finite() {
                return Err(LetoError::StorageError {
                    reason: "Bunch-Kaufman encountered a non-finite pivot".to_string(),
                });
            }
            if sigma > T::ZERO && a_kk.div(lambda) >= alpha.mul(lambda.div(sigma)) {
                // 1×1 with the current diagonal.
            } else if a_rr >= alpha.mul(sigma) {
                // 1×1 with interchange k ↔ r.
                swap_with = r;
            } else {
                // 2×2 pivot from {k, r}; bring r to position k+1.
                use_two = true;
                swap_with = r; // handled below as a (k+1 ↔ r) swap
            }
        }

        if use_two {
            symmetric_swap(&mut a, &mut l, &mut perm, k + 1, swap_with, k, n);
            eliminate_2x2(&mut a, &mut l, &mut d, &mut two, k, n)?;
            k += 2;
        } else {
            if swap_with != k {
                symmetric_swap(&mut a, &mut l, &mut perm, k, swap_with, k, n);
            }
            eliminate_1x1(&mut a, &mut l, &mut d, k, n)?;
            k += 1;
        }
    }

    Ok(Factored { l, d, perm, two, n })
}

/// Symmetric interchange of indices `p` and `q`: swap rows and columns `p,q` in
/// the working matrix `a`, swap rows `p,q` in already-computed columns of `L`,
/// and record the swap in `perm`.
fn symmetric_swap<T: RealScalar>(
    a: &mut [T],
    l: &mut [T],
    perm: &mut [usize],
    p: usize,
    q: usize,
    processed_cols: usize,
    n: usize,
) {
    if p == q {
        return;
    }
    for j in 0..n {
        a.swap(idx(p, j, n), idx(q, j, n));
    }
    for i in 0..n {
        a.swap(idx(i, p, n), idx(i, q, n));
    }
    for j in 0..processed_cols {
        l.swap(idx(p, j, n), idx(q, j, n));
    }
    perm.swap(p, q);
}

/// Eliminate a 1×1 pivot at column `k` and rank-1 update the trailing block.
fn eliminate_1x1<T: RealScalar>(
    a: &mut [T],
    l: &mut [T],
    d: &mut [T],
    k: usize,
    n: usize,
) -> Result<()> {
    let pivot = a[idx(k, k, n)];
    if !pivot.is_finite() || pivot == T::ZERO {
        return Err(LetoError::StorageError {
            reason: "Bunch-Kaufman encountered a singular or non-finite pivot".to_string(),
        });
    }
    d[idx(k, k, n)] = pivot;
    for i in (k + 1)..n {
        let factor = a[idx(i, k, n)].div(pivot);
        if !factor.is_finite() {
            return Err(LetoError::StorageError {
                reason: "Bunch-Kaufman encountered a non-finite multiplier".to_string(),
            });
        }
        l[idx(i, k, n)] = factor;
    }

    let (row_k_part, trailing_part) = a.split_at_mut((k + 1) * n);
    let row_k = &row_k_part[k * n + (k + 1)..];

    // `row_i[k+1..] -= factor · row_k[k+1..]` — a fused axpy over two
    // contiguous, disjoint rows (`k < i`), dispatched through the SIMD
    // `axpy_slice` (SSOT with `lu.rs`'s partial-pivot row update).
    for i in (k + 1)..n {
        let factor = l[idx(i, k, n)];
        let row_i_idx = (i - (k + 1)) * n;
        let row_i = &mut trailing_part[row_i_idx + (k + 1)..row_i_idx + n];
        T::axpy_slice(T::ZERO.sub(factor), row_k, row_i);
    }
    Ok(())
}

/// Eliminate a 2×2 pivot at columns `(k, k+1)` and rank-2 update the trailing
/// block.
fn eliminate_2x2<T: RealScalar>(
    a: &mut [T],
    l: &mut [T],
    d: &mut [T],
    two: &mut [bool],
    k: usize,
    n: usize,
) -> Result<()> {
    let e00 = a[idx(k, k, n)];
    let e01 = a[idx(k, k + 1, n)];
    let e11 = a[idx(k + 1, k + 1, n)];
    let block = ScaledBlock2x2::try_new(
        e00,
        e01,
        e11,
        "Bunch-Kaufman encountered a singular 2x2 pivot",
    )?;
    // D block.
    d[idx(k, k, n)] = e00;
    d[idx(k, k + 1, n)] = e01;
    d[idx(k + 1, k, n)] = e01;
    d[idx(k + 1, k + 1, n)] = e11;
    two[k] = true;

    for i in (k + 2)..n {
        let c0 = a[idx(i, k, n)];
        let c1 = a[idx(i, k + 1, n)];
        // [l_i] = [c0 c1] · E⁻¹  (E symmetric: same as E⁻¹ · [c0 c1]ᵀ).
        let (li0, li1) = block.solve_pair(c0, c1, "Bunch-Kaufman elimination")?;
        l[idx(i, k, n)] = li0;
        l[idx(i, k + 1, n)] = li1;
    }

    let (rows_k_k1, trailing_part) = a.split_at_mut((k + 2) * n);
    let row_k = &rows_k_k1[k * n + (k + 2)..(k + 1) * n];
    let row_k1 = &rows_k_k1[(k + 1) * n + (k + 2)..(k + 2) * n];

    // `row_i[k+2..] -= li0 · row_k[k+2..] + li1 · row_k1[k+2..]` — a rank-2
    // update as two fused axpys over contiguous, disjoint rows, each
    // dispatched through the SIMD `axpy_slice`.
    for i in (k + 2)..n {
        let li0 = l[idx(i, k, n)];
        let li1 = l[idx(i, k + 1, n)];
        let row_i_idx = (i - (k + 2)) * n;
        let row_i = &mut trailing_part[row_i_idx + (k + 2)..row_i_idx + n];
        T::axpy_slice(T::ZERO.sub(li0), row_k, row_i);
        T::axpy_slice(T::ZERO.sub(li1), row_k1, row_i);
    }
    Ok(())
}
