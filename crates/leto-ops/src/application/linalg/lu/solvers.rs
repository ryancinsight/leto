//! LU substitution and one-call conveniences.

use super::decompose::lu_decompose;
use super::LuDecomposition;
use crate::application::index::validate_mutable_output;
use crate::domain::real::RealScalar;
use leto::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, LetoError, Result, Storage};

impl<T: RealScalar> LuDecomposition<T> {
    /// Solve `A · x = rhs` directly into a caller-owned view `out`.
    ///
    /// A contiguous `out` is solved in place. A strided one is filled from a
    /// contiguous scratch vector.
    pub fn solve_into(
        &self,
        rhs: &ArrayView1<'_, T>,
        out: &mut ArrayViewMut1<'_, T>,
    ) -> Result<()> {
        let n = self.dim();
        for shape in [rhs.shape(), out.shape()] {
            if shape != [n] {
                return Err(LetoError::ShapeMismatch {
                    lhs: shape.to_vec(),
                    rhs: vec![n],
                });
            }
        }
        rhs.layout().validate_storage_len(rhs.data().len())?;
        validate_mutable_output(out, "LU solve")?;

        if let Some(x) = out.as_mut_slice() {
            if rhs.as_slice().is_some() {
                self.permute(rhs, x)?;
            } else {
                let mut scratch = vec![T::ZERO; n];
                self.permute(rhs, &mut scratch)?;
                x.copy_from_slice(&scratch);
            }
            self.solve_in_place(x);
            self.unpermute(x);
        } else {
            let mut x = vec![T::ZERO; n];
            self.permute(rhs, &mut x)?;
            self.solve_in_place(&mut x);
            self.unpermute(&mut x);
            for (k, value) in x.into_iter().enumerate() {
                *out.get_mut([k])? = value;
            }
        }
        Ok(())
    }

    /// Apply a safeguarded factorization's column permutation: substitution
    /// solved `L · U · y = P · rhs` where `y = Qᵀ · x`, so scatter
    /// `x[col_pivots[k]] = y[k]`. No-op for partial-pivoting factorizations.
    fn unpermute(&self, x: &mut [T]) {
        let Some(col_pivots) = &self.col_pivots else {
            return;
        };
        let solved: Vec<T> = x.to_vec();
        for (k, &column) in col_pivots.iter().enumerate() {
            x[column] = solved[k];
        }
    }

    /// Copy `P · rhs` into `x`.
    fn permute(&self, rhs: &ArrayView1<'_, T>, x: &mut [T]) -> Result<()> {
        if let Some(rhs) = rhs.as_slice() {
            for (value, &row) in x.iter_mut().zip(&self.pivots) {
                *value = rhs[row];
            }
        } else {
            for (value, &row) in x.iter_mut().zip(&self.pivots) {
                *value = *rhs.get([row])?;
            }
        }
        Ok(())
    }

    /// Solve `A · x = rhs` for one right-hand-side vector.
    pub fn solve(&self, rhs: &ArrayView1<'_, T>) -> Result<Array1<T>> {
        let n = self.dim();
        let mut out = Array1::from_elem([n], T::ZERO);
        self.solve_into(rhs, &mut out.view_mut())?;
        Ok(out)
    }

    /// Inverse of the original matrix, from `U · X = L⁻¹` and `A⁻¹ = X · P`.
    ///
    /// Both triangular solves combine whole rows of the result. A row of `L⁻¹`
    /// ends at its diagonal, so the forward solve skips the zeros past it.
    /// A safeguarded (complete-pivoting) factorization inverts by solving
    /// against the identity columns through the permutation-aware
    /// [`solve`](Self::solve) instead: the row-combining route above is
    /// written against the partial-pivoting packed layout.
    pub fn inv(&self) -> Result<Array2<T>> {
        let n = self.dim();
        if self.col_pivots.is_some() {
            let mut values = vec![T::ZERO; n * n];
            for col in 0..n {
                let mut unit = vec![T::ZERO; n];
                unit[col] = T::ONE;
                let rhs = Array1::from_shape_vec([n], unit).expect("unit vector shape");
                let column = self.solve(&rhs.view())?;
                for (row, &value) in column.storage().as_slice().iter().enumerate() {
                    values[row * n + col] = value;
                }
            }
            return Array2::from_shape_vec([n, n], values);
        }
        let f = self.factors.storage().as_slice();
        let mut out = vec![T::ZERO; n * n];
        let mut scratch = vec![T::ZERO; n];
        // Row r of L⁻¹: eᵣ − Σ_{c<r} L[r,c]·row c.
        for r in 0..n {
            let (above, row) = out.split_at_mut(r * n);
            if r > 0 {
                negate_into(&f[r * n..r * n + r], &mut scratch);
                T::gemv_transpose_strided(above, &scratch, &mut row[..r], r, r, n);
            }
            row[r] = T::ONE;
        }
        // Row r of X: (row r of L⁻¹ − Σ_{c>r} U[r,c]·row c) / U[r,r].
        for r in (0..n).rev() {
            let (row, below) = out[r * n..].split_at_mut(n);
            let factors = &f[r * n + r..r * n + n];
            if r + 1 < n {
                negate_into(&factors[1..], &mut scratch);
                T::gemv_transpose_strided(below, &scratch, row, n - r - 1, n, n);
            }
            for value in &mut *row {
                *value = value.div(factors[0]);
            }
        }
        // Column k of X belongs to original row pivots[k].
        for row in out.chunks_exact_mut(n.max(1)) {
            scratch.copy_from_slice(row);
            for (&column, &value) in self.pivots.iter().zip(&scratch) {
                row[column] = value;
            }
        }
        Array2::from_shape_vec([n, n], out)
    }

    /// Determinant of the original matrix: parity × product of `U`'s diagonal.
    #[must_use]
    pub fn det(&self) -> T {
        let n = self.dim();
        let mut det = if self.sign >= 0 {
            T::ONE
        } else {
            T::ZERO.sub(T::ONE)
        };
        for k in 0..n {
            det = det.mul(*self.factors.get([k, k]).expect("diagonal in bounds"));
        }
        det
    }

    /// Forward- then back-substitution over the packed factors. `x` arrives
    /// already permuted and leaves holding the solution.
    ///
    /// Rows are taken in groups of [`GROUP_ROWS`]. One GEMV over the row-major
    /// factors subtracts everything solved so far from a whole group, and plain
    /// substitution finishes the small triangle on the diagonal. A dot product
    /// per row would dispatch to the SIMD kernel twice per unknown.
    fn solve_in_place(&self, x: &mut [T]) {
        let n = self.dim();
        let f = self.factors.storage().as_slice(); // row-major packed L (below) / U (on+above)

        // Forward: L · y = P · rhs (unit diagonal). yᵣ = xᵣ − Σ_{c<r} L[r,c]·y_c.
        for start in (0..n).step_by(GROUP_ROWS) {
            let end = n.min(start + GROUP_ROWS);
            let (solved, rest) = x.split_at_mut(start);
            let group = &mut rest[..end - start];
            subtract_product(&f[start * n..], solved, group, n);
            for r in 1..group.len() {
                let factors = &f[(start + r) * n + start..][..r];
                let (above, row) = group.split_at_mut(r);
                row[0] = subtract_dot(row[0], factors, above);
            }
        }
        // Backward: U · x = y. xᵣ = (yᵣ − Σ_{c>r} U[r,c]·x_c) / U[r,r].
        for start in (0..n).step_by(GROUP_ROWS).rev() {
            let end = n.min(start + GROUP_ROWS);
            let (rest, solved) = x.split_at_mut(end);
            let group = &mut rest[start..];
            subtract_product(&f[start * n + end..], solved, group, n);
            for r in (0..group.len()).rev() {
                let factors = &f[(start + r) * n + start + r..(start + r) * n + end];
                let (row, below) = group[r..].split_at_mut(1);
                row[0] = subtract_dot(row[0], &factors[1..], below).div(factors[0]);
            }
        }
    }
}

/// Unknowns solved per matrix-vector product in the LU substitutions.
const GROUP_ROWS: usize = 8;

/// `group -= a · solved`, for the rows of `a` that start `lda` apart.
fn subtract_product<T: RealScalar>(a: &[T], solved: &[T], group: &mut [T], lda: usize) {
    if solved.is_empty() {
        return;
    }
    let mut products = [T::ZERO; GROUP_ROWS];
    let rows = group.len();
    T::gemv_strided(a, solved, &mut products[..rows], rows, solved.len(), lda);
    for (value, &product) in group.iter_mut().zip(&products) {
        *value = value.sub(product);
    }
}

/// Write `−source` over the start of `target`.
fn negate_into<T: RealScalar>(source: &[T], target: &mut [T]) {
    for (target, &value) in target.iter_mut().zip(source) {
        *target = T::ZERO.sub(value);
    }
}

/// `value − Σ factors[i]·x[i]` for the few terms of a diagonal triangle.
fn subtract_dot<T: RealScalar>(value: T, factors: &[T], x: &[T]) -> T {
    factors
        .iter()
        .zip(x)
        .fold(value, |rest, (&factor, &x)| rest.sub(factor.mul(x)))
}

/// Convenience: decompose and solve `A · x = rhs` in one call.
#[inline]
pub fn solve<T: RealScalar>(
    matrix: &ArrayView2<'_, T>,
    rhs: &ArrayView1<'_, T>,
) -> Result<Array1<T>> {
    lu_decompose(matrix)?.solve(rhs)
}

/// Convenience: determinant via LU. Singular matrices return zero rather
/// than an error (the zero-pivot rejection applies to solving, not to the
/// determinant value itself).
pub fn det<T: RealScalar>(matrix: &ArrayView2<'_, T>) -> Result<T> {
    match lu_decompose(matrix) {
        Ok(decomposition) => Ok(decomposition.det()),
        Err(LetoError::SingularMatrix { .. }) => Ok(T::ZERO),
        Err(other) => Err(other),
    }
}

/// Convenience: matrix inverse via LU.
#[inline]
pub fn inv<T: RealScalar>(matrix: &ArrayView2<'_, T>) -> Result<Array2<T>> {
    lu_decompose(matrix)?.inv()
}
