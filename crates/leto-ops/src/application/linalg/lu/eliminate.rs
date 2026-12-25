//! LU elimination kernels: the shared partial-pivot step and the
//! right-looking blocked driver.

use crate::application::matrix::matmul_accumulate;
use crate::domain::real::RealScalar;
use leto::{ArrayView2, ArrayViewMut2, Layout, LetoError, Result};

/// Panel width of the blocked LU path: 64 columns per panel, the width the
/// 2026-07-20 experiment verified correct (`P·A = L·U` at n = 200). A panel
/// streams `n × 64` elements — L2-resident into the multi-thousand `n` where
/// the gate engages — while the trailing update's arithmetic intensity
/// (`2·64` flops per element) is fully BLAS-3.
const LU_PANEL_WIDTH: usize = 64;

/// Elimination steps applied to a trailing row in one traversal. Eight
/// multipliers span one cache line of an `f64` row. Sixteen saved under 5 % of
/// the instructions on a dense matrix of order 256 and lost 3 % on a circuit
/// matrix.
const FUSED_STEPS: usize = 8;

/// Row count up to which steps are taken singly. A dense matrix breaks even
/// near 28 rows and a circuit matrix, whose zero multipliers cost a single
/// step nothing, above 64.
const SINGLE_STEP_ROWS: usize = 32;

/// Complete-pivoting elimination over row-major `a` (`n × n`): at each step
/// the largest-magnitude entry of the trailing submatrix is brought to the
/// pivot by a row and a column exchange, then the rank-1 update runs through
/// the same SIMD `axpy_slice` as [`lu_eliminate_step`]. Row exchanges are
/// recorded in `pivots`, column exchanges in `col_pivots` (both start as the
/// identity: `pivots[k]` is the original row now at position `k`), and every
/// exchange flips `sign`, so `sign · ∏ Uₖₖ` stays the determinant.
///
/// This backs the growth safeguard in `decompose`: it only runs on a matrix
/// partial pivoting already factored, i.e. one nonsingular to working
/// precision, and it carries the default path's singularity contract — the
/// error fires on an exactly zero trailing submatrix, with no relative rank
/// cutoff. (`full_piv_lu` runs the same elimination shape with a
/// rank-revealing cutoff for its rank-reporting contract; the two stopping
/// rules are deliberately separate.)
pub(crate) fn lu_eliminate_complete<T: RealScalar>(
    a: &mut [T],
    n: usize,
    pivots: &mut [usize],
    col_pivots: &mut [usize],
    sign: &mut i8,
) -> Result<()> {
    for k in 0..n {
        // Complete pivot: largest |a[i][j]| over the trailing submatrix.
        let mut pivot_row = k;
        let mut pivot_col = k;
        let mut pivot_mag = T::ZERO;
        for i in k..n {
            for j in k..n {
                let mag = a[i * n + j].abs();
                if mag > pivot_mag {
                    pivot_mag = mag;
                    pivot_row = i;
                    pivot_col = j;
                }
            }
        }
        if pivot_mag == T::ZERO {
            return Err(LetoError::StorageError {
                reason: format!("LU pivot column {k} is exactly zero: matrix is singular"),
            });
        }
        if pivot_row != k {
            // `k < pivot_row`, so the two rows sit on either side of the split.
            let (upper, lower) = a.split_at_mut(pivot_row * n);
            upper[k * n..(k + 1) * n].swap_with_slice(&mut lower[..n]);
            pivots.swap(k, pivot_row);
            *sign = -*sign;
        }
        if pivot_col != k {
            for i in 0..n {
                a.swap(i * n + k, i * n + pivot_col);
            }
            col_pivots.swap(k, pivot_col);
            *sign = -*sign;
        }

        let pivot = a[k * n + k];
        // Rank-1 elimination of the trailing submatrix, as in
        // `lu_eliminate_step` but over the full row width.
        let (head, tail) = a.split_at_mut((k + 1) * n);
        let pivot_entries = &head[k * n + (k + 1)..k * n + n];
        for r in (k + 1)..n {
            let base = (r - (k + 1)) * n;
            let factor = tail[base + k].div(pivot);
            tail[base + k] = factor;
            if factor == T::ZERO {
                continue;
            }
            let target = &mut tail[base + (k + 1)..base + n];
            T::axpy_slice(T::ZERO.sub(factor), pivot_entries, target);
        }
    }
    Ok(())
}

/// One partial-pivot elimination step over row-major `a` (`n × n`): pivot
/// search in column `k`, full-row swap, column scale, and the rank-1 update
/// of row segments `k + 1..update_end` through the SIMD `axpy_slice`.
///
/// [`lu_eliminate_range`] runs it for small row counts, with `update_end = n`
/// in unblocked elimination and at the panel end in the blocked path. Full-row
/// swaps keep the already-factored `L` columns consistent in both. A row whose
/// factor is zero needs no update.
pub(crate) fn lu_eliminate_step<T: RealScalar>(
    a: &mut [T],
    n: usize,
    k: usize,
    update_end: usize,
    pivots: &mut [usize],
    sign: &mut i8,
) -> Result<()> {
    // Partial pivot: row with the largest |a[r][k]| for r >= k.
    let mut pivot_row = k;
    let mut pivot_mag = a[k * n + k].abs();
    for r in (k + 1)..n {
        let mag = a[r * n + k].abs();
        if mag > pivot_mag {
            pivot_mag = mag;
            pivot_row = r;
        }
    }
    if pivot_mag == T::ZERO {
        return Err(LetoError::StorageError {
            reason: format!("LU pivot column {k} is exactly zero: matrix is singular"),
        });
    }
    if pivot_row != k {
        // `k < pivot_row`, so the two rows sit on either side of the split.
        let (upper, lower) = a.split_at_mut(pivot_row * n);
        upper[k * n..(k + 1) * n].swap_with_slice(&mut lower[..n]);
        pivots.swap(k, pivot_row);
        *sign = -*sign;
    }

    let pivot = a[k * n + k];
    // Rank-1 elimination of the trailing row segments. For each row r > k,
    // `a[r, k+1..update_end] -= (a[r,k]/pivot) · a[k, k+1..update_end]` — a
    // fused axpy over two contiguous, disjoint rows (k < r), dispatched
    // through the SIMD `axpy_slice` (SSOT with the matmul/QR row updates).
    // `split_at_mut` separates the pivot row (in `head`) from the trailing
    // rows (`tail`).
    let (head, tail) = a.split_at_mut((k + 1) * n);
    let pivot_row = &head[k * n + (k + 1)..k * n + update_end];
    for r in (k + 1)..n {
        let base = (r - (k + 1)) * n;
        let factor = tail[base + k].div(pivot);
        tail[base + k] = factor;
        if factor == T::ZERO {
            continue;
        }
        let target = &mut tail[base + (k + 1)..base + update_end];
        // target += (−factor)·pivot_row  ≡  target −= factor·pivot_row.
        T::axpy_slice(T::ZERO.sub(factor), pivot_row, target);
    }
    Ok(())
}

/// Factor columns `columns` of rows `columns.start..n` with partial pivoting,
/// updating those rows up to column `update_end`.
///
/// Steps are taken in groups of up to [`FUSED_STEPS`]. The columns of a group
/// are factored in a contiguous column-major copy, where the pivot search and
/// the updates run at unit stride over the full row count. The group is then
/// applied to each trailing row in one traversal, so a row is loaded and
/// stored once per group and not once per step.
///
/// Every element receives the same fused multiply-adds in the same order as in
/// one-step-at-a-time elimination, so the factors are equal and not merely
/// close. A trailing row whose multipliers are all zero is left alone. Circuit
/// and stencil matrices consist mostly of such rows. This differs from adding
/// zero only after an overflow has left a nonfinite element in the factors,
/// and substitution still multiplies that element into the solution.
pub(crate) fn lu_eliminate_range<T: RealScalar>(
    a: &mut [T],
    n: usize,
    columns: core::ops::Range<usize>,
    update_end: usize,
    pivots: &mut [usize],
    sign: &mut i8,
) -> Result<()> {
    if n - columns.start <= SINGLE_STEP_ROWS {
        for k in columns {
            lu_eliminate_step(a, n, k, update_end, pivots, sign)?;
        }
        return Ok(());
    }
    let mut panel = vec![T::ZERO; (n - columns.start) * FUSED_STEPS.min(columns.len())];
    let mut k = columns.start;
    while k < columns.end {
        let end = columns.end.min(k + FUSED_STEPS);
        let (depth, rows) = (end - k, n - k);
        let panel = &mut panel[..depth * rows];
        for (r, row) in a[k * n..].chunks_exact(n).enumerate() {
            for (c, &value) in row[k..end].iter().enumerate() {
                panel[c * rows + r] = value;
            }
        }
        factor_group(panel, a, n, k, pivots, sign)?;
        for r in 0..rows {
            let (above, rest) = a.split_at_mut((k + r) * n);
            let (factors, target) = rest[k..update_end].split_at_mut(depth);
            for (c, slot) in factors.iter_mut().enumerate() {
                *slot = panel[c * rows + r];
            }
            if target.is_empty() {
                continue;
            }
            // Row r of the group follows from the r steps above it. Steps
            // outside the first and last nonzero multiplier change nothing.
            let steps = &factors[..r.min(depth)];
            let changes = |&factor: &T| factor != T::ZERO;
            let (Some(first), Some(last)) = (
                steps.iter().position(changes),
                steps.iter().rposition(changes),
            ) else {
                continue;
            };
            let steps = &steps[first..=last];
            let mut scales = [T::ZERO; FUSED_STEPS];
            for (scale, &factor) in scales.iter_mut().zip(steps) {
                *scale = T::ZERO.sub(factor);
            }
            let pivot_rows = &above[(k + first) * n + end..];
            T::gemv_transpose_strided(pivot_rows, &scales, target, steps.len(), target.len(), n);
        }
        k = end;
    }
    Ok(())
}

/// Factor the column-major `panel` holding columns `k..` of rows `k..n`,
/// carrying each row exchange into the full rows of `a`.
fn factor_group<T: RealScalar>(
    panel: &mut [T],
    a: &mut [T],
    n: usize,
    k: usize,
    pivots: &mut [usize],
    sign: &mut i8,
) -> Result<()> {
    let rows = n - k;
    for j in 0..panel.len() / rows {
        // Partial pivot: the first row holding the largest magnitude.
        let mut pivot_row = j;
        let mut pivot_mag = panel[j * rows + j].abs();
        for (r, value) in panel[j * rows..(j + 1) * rows].iter().enumerate().skip(j) {
            let mag = value.abs();
            if mag > pivot_mag {
                pivot_mag = mag;
                pivot_row = r;
            }
        }
        if pivot_mag == T::ZERO {
            return Err(LetoError::StorageError {
                reason: format!(
                    "LU pivot column {} is exactly zero: matrix is singular",
                    k + j
                ),
            });
        }
        if pivot_row != j {
            for column in panel.chunks_exact_mut(rows) {
                column.swap(j, pivot_row);
            }
            let (upper, lower) = a.split_at_mut((k + pivot_row) * n);
            upper[(k + j) * n..(k + j + 1) * n].swap_with_slice(&mut lower[..n]);
            pivots.swap(k + j, k + pivot_row);
            *sign = -*sign;
        }
        let (done, later) = panel.split_at_mut((j + 1) * rows);
        let pivot = done[j * rows + j];
        let factors = &mut done[j * rows + j + 1..];
        for factor in factors.iter_mut() {
            *factor = factor.div(pivot);
        }
        for column in later.chunks_exact_mut(rows) {
            let (head, target) = column.split_at_mut(j + 1);
            if head[j] != T::ZERO {
                T::axpy_slice(T::ZERO.sub(head[j]), factors, target);
            }
        }
    }
    Ok(())
}

/// Right-looking blocked LU (LAPACK `dgetrf` shape) over the row-major
/// working buffer: per panel, partial-pivot panel factorization through
/// [`lu_eliminate_range`], a unit-lower block-row solve, and a rank-`nb`
/// trailing update `A22 −= L21·U12` through [`matmul_accumulate`].
///
/// The GEMM inputs are packed contiguous copies — the negated `L21` and the
/// `U12` — into two buffers sized once to the widest panel and reused every
/// step, while the trailing block is a strided mutable view: no panel
/// extraction beyond the packing the GEMM's own dispatch performs for
/// strided inputs anyway (benchmarks.md "Blocked LU cache-resident
/// regression", condition b). The accumulation sign comes from the negated
/// `L21` pack because the GEMM has no alpha.
pub(crate) fn lu_eliminate_blocked<T: RealScalar>(
    a: &mut [T],
    n: usize,
    pivots: &mut [usize],
    sign: &mut i8,
) -> Result<()> {
    let mut neg_l21 = vec![T::ZERO; n * LU_PANEL_WIDTH];
    let mut u12 = vec![T::ZERO; n * LU_PANEL_WIDTH];
    let mut k = 0;
    while k < n {
        let nb = (n - k).min(LU_PANEL_WIDTH);
        let panel_end = k + nb;
        lu_eliminate_range(a, n, k..panel_end, panel_end, pivots, sign)?;
        if panel_end < n {
            let m = n - panel_end;
            // Top block row: solve L11·X = A12 in place (unit lower). Row r
            // takes the r rows above it in one traversal along the row.
            for r in 1..nb {
                let (above, rest) = a.split_at_mut((k + r) * n);
                let (factors, target) = rest[k..n].split_at_mut(nb);
                let mut scales = [T::ZERO; LU_PANEL_WIDTH];
                for (scale, &factor) in scales.iter_mut().zip(&factors[..r]) {
                    *scale = T::ZERO.sub(factor);
                }
                let solved = &above[k * n + panel_end..];
                T::gemv_transpose_strided(solved, &scales, target, r, m, n);
            }
            // Pack the negated L21 (m × nb) and U12 (nb × m) panels.
            for (i, row) in (panel_end..n).enumerate() {
                for (j, col) in (k..panel_end).enumerate() {
                    neg_l21[i * nb + j] = T::ZERO.sub(a[row * n + col]);
                }
            }
            for (i, row) in (k..panel_end).enumerate() {
                for (j, col) in (panel_end..n).enumerate() {
                    u12[i * m + j] = a[row * n + col];
                }
            }
            // Trailing update through the GEMM: A22 += (−L21)·U12.
            let lhs: ArrayView2<'_, T> =
                ArrayView2::try_new(Layout::c_contiguous([m, nb])?, &neg_l21[..m * nb])?;
            let rhs: ArrayView2<'_, T> =
                ArrayView2::try_new(Layout::c_contiguous([nb, m])?, &u12[..nb * m])?;
            let stride = isize::try_from(n)
                .expect("LU dimension fits a view stride: n² elements are allocated");
            let mut trailing: ArrayViewMut2<'_, T> = ArrayViewMut2::try_new(
                Layout::try_new([m, m], [stride, 1], panel_end * n + panel_end)?,
                &mut *a,
            )?;
            matmul_accumulate(&lhs, &rhs, &mut trailing)?;
        }
        k = panel_end;
    }
    Ok(())
}
