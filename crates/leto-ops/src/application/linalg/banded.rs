//! Compact real band solvers. No dense fallback or iterative tolerance.
use eunomia::RealField;
use leto::{LetoError, Result};

/// Solve a diagonally dominant tridiagonal system without pivoting.
/// Compact lower and upper have length n-1. Row i uses `lower[i-1]` and
/// `upper[i]`. RHS is overwritten, including on breakdown. Work needs n slots.
/// Relative cancellation checks are independent of the caller's physical units.
pub fn tridiagonal_solve<T: RealField>(
    lower: &[T],
    diagonal: &[T],
    upper: &[T],
    rhs: &mut [T],
    work: &mut [T],
) -> Result<()> {
    forward(lower, diagonal, upper, rhs, work)?;
    let mut z = rhs[rhs.len() - 1];
    for i in (0..rhs.len() - 1).rev() {
        z = rhs[i] - work[i] * z;
        rhs[i] = z;
    }
    finite_solution(rhs)
}

/// One Thomas row. The natural spline has strict diagonal dominance
/// and generates its bands and right hand side in the same pass.
#[inline]
pub(crate) fn eliminate<T: RealField, const DOMINANT: bool>(
    lower: T,
    diag: T,
    upper: T,
    rhs: T,
    prev: (T, T),
    row: usize,
) -> Result<(T, T)> {
    let correction = lower * prev.0;
    let p = diag - correction;
    let eps = T::from_f64(4.) * T::EPSILON;
    if p == T::ZERO
        || !p.is_finite()
        || (!DOMINANT && p.abs() <= eps * diag.abs() + eps * correction.abs())
    {
        return Err(LetoError::NumericalBreakdown(format!(
            "tridiagonal pivot at row {row}"
        )));
    }
    Ok((upper / p, (rhs - lower * prev.1) / p))
}

fn forward<T: RealField>(
    lower: &[T],
    diagonal: &[T],
    upper: &[T],
    rhs: &mut [T],
    work: &mut [T],
) -> Result<()> {
    let n = diagonal.len();
    if n == 0 || lower.len() != n - 1 || upper.len() != n - 1 || rhs.len() != n || work.len() < n {
        return Err(LetoError::InvalidInput(
            "tridiagonal band or workspace length".into(),
        ));
    }
    let mut prev = (T::ZERO, T::ZERO);
    for i in 0..n {
        let l = if i == 0 { T::ZERO } else { lower[i - 1] };
        let u = upper.get(i).copied().unwrap_or(T::ZERO);
        prev = eliminate::<T, false>(l, diagonal[i], u, rhs[i], prev, i)?;
        work[i] = prev.0;
        rhs[i] = prev.1;
    }
    Ok(())
}

fn finite_solution<T: RealField>(v: &[T]) -> Result<()> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(LetoError::NumericalBreakdown(
            "nonfinite band solution".into(),
        ))
    }
}

/// Fold a ring into a path (0, n-1, 1, n-2, ...). Cyclic distance d
/// becomes at most 2d, including the wraparound entries.
pub(crate) fn fold(i: usize, n: usize) -> usize {
    (2 * i).min(2 * (n - i) - 1)
}

/// Row-relative storage for a half-bandwidth w, with another w upper
/// diagonals reserved for pivot fill. Lower multipliers stay in elimination
/// order. Replay each swap immediately before its elimination on every RHS.
#[derive(Default)]
pub(crate) struct Band<T> {
    n: usize,
    w: usize,
    data: Vec<T>,
    swaps: Vec<usize>,
}
impl<T: RealField> Band<T> {
    pub(crate) fn new(n: usize, width: usize) -> Result<Self> {
        let w = width.min(n.saturating_sub(1));
        let size = w
            .checked_mul(3)
            .and_then(|v| v.checked_add(1))
            .and_then(|v| v.checked_mul(n))
            .filter(|&s| s <= isize::MAX as usize / std::mem::size_of::<T>())
            .ok_or_else(|| LetoError::InvalidInput("band too large".into()))?;
        Ok(Self {
            n,
            w,
            data: vec![T::ZERO; size],
            swaps: vec![0; n],
        })
    }
    pub(crate) fn clear(&mut self) {
        self.data.fill(T::ZERO);
    }
    fn index(&self, i: usize, j: usize) -> usize {
        debug_assert!(i < self.n && j < self.n && j + self.w >= i && j <= i + 2 * self.w);
        i * (3 * self.w + 1) + self.w + j - i
    }
    pub(crate) fn add(&mut self, i: usize, j: usize, v: T) -> Result<()> {
        if v == T::ZERO {
            return Ok(());
        }
        if i.abs_diff(j) > self.w || !v.is_finite() {
            return Err(LetoError::InvalidInput(
                "invalid band entry or unsupported collocation row".into(),
            ));
        }
        let pos = self.index(i, j);
        self.data[pos] += v;
        Ok(())
    }
    fn at(&self, i: usize, j: usize) -> T {
        self.data[self.index(i, j)]
    }
    pub(crate) fn factor(mut self) -> Result<BandLu<T>> {
        for i in 0..self.n {
            let end = (i + 1 + self.w).min(self.n);
            let right = (i + 1 + 2 * self.w).min(self.n);
            let mut p = i;
            for j in i + 1..end {
                if self.at(j, i).abs() > self.at(p, i).abs() {
                    p = j;
                }
            }
            self.swaps[i] = p;
            let d = self.at(p, i);
            if d == T::ZERO || !d.is_finite() {
                return Err(LetoError::NumericalBreakdown(format!(
                    "singular band pivot {i}"
                )));
            }
            for j in i..right {
                let a = self.index(i, j);
                let b = self.index(p, j);
                self.data.swap(a, b);
            }
            for r in i + 1..end {
                let f = self.at(r, i) / d;
                let pos = self.index(r, i);
                self.data[pos] = f;
                if f != T::ZERO {
                    for j in i + 1..right {
                        let pos = self.index(r, j);
                        let delta = f * self.at(i, j);
                        self.data[pos] -= delta;
                    }
                }
            }
        }
        Ok(BandLu(self))
    }
}
pub(crate) struct BandLu<T>(Band<T>);
impl<T: RealField> BandLu<T> {
    pub(crate) fn solve(&self, b: &mut [T]) -> Result<()> {
        let a = &self.0;
        assert_eq!(a.n, b.len());
        for i in 0..a.n {
            b.swap(i, a.swaps[i]);
            for r in i + 1..(i + 1 + a.w).min(a.n) {
                b[r] -= a.at(r, i) * b[i];
            }
        }
        for i in (0..a.n).rev() {
            for j in i + 1..(i + 1 + 2 * a.w).min(a.n) {
                b[i] -= a.at(i, j) * b[j];
            }
            b[i] = b[i] / a.at(i, i);
        }
        finite_solution(b)
    }
}
impl BandLu<f64> {
    pub(crate) fn recycle(self) -> Band<f64> {
        self.0
    }
    /// Directional derivative of log |det A|, i.e. trace(A^-1 D).
    /// Differentiate elimination in pivot order, reusing the stored factors.
    /// Only the active band of the tangent D is needed.
    pub(crate) fn log_det_derivative(&self, tangent: &mut Band<f64>) -> f64 {
        let a = &self.0;
        let mut trace = 0.;
        for i in 0..a.n {
            let right = (i + 1 + 2 * a.w).min(a.n);
            for j in i..right {
                let u = a.index(i, j);
                let v = a.index(a.swaps[i], j);
                tangent.data.swap(u, v);
            }
            let d = tangent.at(i, i);
            let p = a.at(i, i);
            trace += d / p;
            for r in i + 1..(i + 1 + a.w).min(a.n) {
                let f = a.at(r, i);
                let df = (tangent.at(r, i) - f * d) / p;
                for j in i + 1..right {
                    let update = df * a.at(i, j) + f * tangent.at(i, j);
                    tangent.data[a.index(r, j)] -= update;
                }
            }
        }
        trace
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_and_pivoted() -> Result<()> {
        let mut b = [0., 0., 4e-15];
        tridiagonal_solve(
            &[-1e-15; 2],
            &[2e-15; 3],
            &[-1e-15; 2],
            &mut b,
            &mut [0.; 3],
        )?;
        assert!((b[2] - 3_f64).abs() < 1e-14);
        assert!(tridiagonal_solve(&[], &[0.], &[], &mut [1.], &mut [0.]).is_err());
        let mut a = Band::new(3, 1)?;
        for (i, j, v) in [
            (0, 1, 1.),
            (1, 0, 2.),
            (1, 1, 1.),
            (1, 2, 3.),
            (2, 1, 2.),
            (2, 2, 1.),
        ] {
            a.add(i, j, v)?;
        }
        let lu = a.factor()?;
        for k in [1., 2.] {
            let mut rhs = [2. * k, 13. * k, 7. * k];
            lu.solve(&mut rhs)?;
            assert_eq!(rhs, [k, 2. * k, 3. * k]);
        }
        Ok(())
    }
}
