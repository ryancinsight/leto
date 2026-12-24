//! LU substitution and one-call conveniences.

use super::decompose::lu_decompose;
use super::LuDecomposition;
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

        if let Some(x) = out.as_mut_slice() {
            self.permute(rhs, x)?;
            self.solve_in_place(x);
        } else {
            let mut x = vec![T::ZERO; n];
            self.permute(rhs, &mut x)?;
            self.solve_in_place(&mut x);
            for (k, value) in x.into_iter().enumerate() {
                *out.get_mut([k])? = value;
            }
        }
        Ok(())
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

    /// Inverse of the original matrix, solving against the identity columns.
    pub fn inv(&self) -> Result<Array2<T>> {
        let n = self.dim();
        let mut out = vec![T::ZERO; n * n];
        let mut column = vec![T::ZERO; n];
        for j in 0..n {
            // Permuted j-th identity column.
            for (k, slot) in column.iter_mut().enumerate() {
                *slot = if self.pivots[k] == j { T::ONE } else { T::ZERO };
            }
            self.solve_in_place(&mut column);
            for r in 0..n {
                out[r * n + j] = column[r];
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
        Err(LetoError::StorageError { reason }) if reason.contains("singular") => Ok(T::ZERO),
        Err(other) => Err(other),
    }
}

/// Convenience: matrix inverse via LU.
#[inline]
pub fn inv<T: RealScalar>(matrix: &ArrayView2<'_, T>) -> Result<Array2<T>> {
    lu_decompose(matrix)?.inv()
}
