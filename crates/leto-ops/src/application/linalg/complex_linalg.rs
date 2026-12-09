//! Complex LU factorization and triangular solves using Eunomia's complex arithmetic.
//!
//! Partial pivoting uses the maximum absolute component, which cannot overflow
//! or erase a nonzero subnormal. Inversion reuses one factorization.

#![cfg_attr(test, allow(clippy::unwrap_used, reason = "test scope"))]

use eunomia::{Complex, NumericElement};
use leto::{Array1, Array2, LetoError, Result};

type C64 = Complex<f64>;

fn pivot_key(value: C64) -> f64 {
    value.re.abs().max(value.im.abs())
}

struct ComplexLu {
    n: usize,
    factors: Vec<C64>,
    permutation: Vec<usize>,
}

impl ComplexLu {
    fn factor(a: &Array2<C64>) -> Result<Self> {
        let n = a.shape()[0];
        if a.shape()[1] != n {
            return Err(LetoError::InvalidInput(format!(
                "complex LU: A must be square, got {}×{}",
                a.shape()[0],
                a.shape()[1]
            )));
        }
        let mut factors: Vec<C64> = a.iter().copied().collect();
        if factors
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(LetoError::NumericalBreakdown(
                "complex LU: nonfinite matrix entry".into(),
            ));
        }
        let mut permutation: Vec<usize> = (0..n).collect();
        for i in 0..n {
            let mut max_row = i;
            let mut max_val = pivot_key(factors[i * n + i]);
            for k in i + 1..n {
                let v = pivot_key(factors[k * n + i]);
                if v > max_val {
                    max_val = v;
                    max_row = k;
                }
            }
            if max_row != i {
                for j in 0..n {
                    factors.swap(i * n + j, max_row * n + j);
                }
                permutation.swap(i, max_row);
            }
            let pivot = factors[i * n + i];
            if pivot.re == 0.0 && pivot.im == 0.0 {
                return Err(LetoError::NumericalBreakdown(format!(
                    "complex LU: zero pivot at position {i}"
                )));
            }
            if !pivot.re.is_finite() || !pivot.im.is_finite() {
                return Err(LetoError::NumericalBreakdown(format!(
                    "complex LU: nonfinite pivot at position {i}"
                )));
            }
            for k in i + 1..n {
                // Store the multiplier below the diagonal. Eunomia owns
                // range-preserving division, including triangular solves.
                let fac = factors[k * n + i] / pivot;
                factors[k * n + i] = fac;
                for j in i + 1..n {
                    let v = factors[k * n + j];
                    factors[k * n + j] = (-fac).scalar_fmadd(factors[i * n + j], v);
                }
            }
        }
        Ok(Self {
            n,
            factors,
            permutation,
        })
    }

    /// Solve in place for a right-hand side already in pivoted row order.
    fn solve_permuted(&self, rhs: &mut [C64]) {
        for i in 0..self.n {
            let mut value = rhs[i];
            for (j, previous) in rhs[..i].iter().enumerate() {
                value = (-self.factors[i * self.n + j]).scalar_fmadd(*previous, value);
            }
            rhs[i] = value;
        }
        for i in (0..self.n).rev() {
            let mut value = rhs[i];
            for (j, next) in rhs.iter().enumerate().skip(i + 1) {
                value = (-self.factors[i * self.n + j]).scalar_fmadd(*next, value);
            }
            rhs[i] = value / self.factors[i * self.n + i];
        }
    }
}

/// Solve the complex linear system `A·x = b` by partial-pivoted LU.
///
/// A singular pivot is exactly zero; this is not a condition estimate.
/// Logical row-major iteration supports non-contiguous input storage.
///
/// # Errors
/// Returns an error for inconsistent shapes, nonfinite matrix entries or
/// pivots, or exact-zero pivots.
pub fn complex_solve(a: &Array2<C64>, b: &Array1<C64>) -> Result<Array1<C64>> {
    let n = a.shape()[0];
    if b.shape()[0] != n {
        return Err(LetoError::InvalidInput(format!(
            "complex_solve: b length {} != matrix size {n}",
            b.shape()[0]
        )));
    }
    let lu = ComplexLu::factor(a)?;
    let mut rhs: Vec<C64> = lu.permutation.iter().map(|&row| b[row]).collect();
    lu.solve_permuted(&mut rhs);
    Array1::from_vec([n], rhs)
        .map_err(|e| LetoError::InvalidInput(format!("complex_solve: output reshape failed: {e}")))
}

/// Compute the inverse with one LU factorization and one reusable RHS buffer.
///
/// # Errors
/// Same as [`complex_solve`].
pub fn complex_inv(a: &Array2<C64>) -> Result<Array2<C64>> {
    let lu = ComplexLu::factor(a)?;
    let n = lu.n;
    let zero = C64::new(0.0, 0.0);
    let one = C64::new(1.0, 0.0);
    let mut result = vec![zero; n * n];
    let mut rhs = vec![zero; n];
    for col in 0..n {
        for (slot, &original_row) in rhs.iter_mut().zip(&lu.permutation) {
            *slot = if original_row == col { one } else { zero };
        }
        lu.solve_permuted(&mut rhs);
        for (row, value) in rhs.iter().enumerate() {
            result[row * n + col] = *value;
        }
    }
    Array2::from_vec([n, n], result)
        .map_err(|e| LetoError::InvalidInput(format!("complex_inv: reshape failed: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_2x2() {
        // A = [[2+i, 1], [1, 2-i]], b = [3+i, 2-i]
        let a = Array2::from_vec(
            [2, 2],
            vec![
                C64::new(2.0, 1.0),
                C64::new(1.0, 0.0),
                C64::new(1.0, 0.0),
                C64::new(2.0, -1.0),
            ],
        )
        .unwrap();
        let b = Array1::from_vec([2], vec![C64::new(3.0, 1.0), C64::new(2.0, -1.0)]).unwrap();
        let x = complex_solve(&a, &b).expect("solve");
        // Verify A·x ≈ b
        for i in 0..2 {
            let mut ax = C64::new(0.0, 0.0);
            for j in 0..2 {
                ax += a[[i, j]] * x[j];
            }
            assert!(
                (ax - b[i]).norm() < 1e-12,
                "row {i}: Ax = {ax}, b = {}",
                b[i]
            );
        }
    }

    #[test]
    fn identity_inverse() {
        let eye = Array2::from_vec(
            [2, 2],
            vec![
                C64::new(1.0, 0.0),
                C64::new(0.0, 0.0),
                C64::new(0.0, 0.0),
                C64::new(1.0, 0.0),
            ],
        )
        .unwrap();
        let inv = complex_inv(&eye).expect("inverse of identity");
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((inv[[i, j]].re - expected).abs() < 1e-12);
                assert!(inv[[i, j]].im.abs() < 1e-12);
            }
        }
    }

    #[test]
    fn singular_returns_err() {
        let sing = Array2::from_vec(
            [2, 2],
            vec![
                C64::new(1.0, 0.0),
                C64::new(2.0, 0.0),
                C64::new(2.0, 0.0),
                C64::new(4.0, 0.0),
            ],
        )
        .unwrap();
        let b = Array1::from_vec([2], vec![C64::new(1.0, 0.0), C64::new(2.0, 0.0)]).unwrap();
        assert!(complex_solve(&sing, &b).is_err());
    }

    #[test]
    fn exact_one_by_one_across_scales() {
        for exponent in [-600, 0, 600] {
            let s = 2.0_f64.powi(exponent);
            let z = C64::new(s, s);
            let a = Array2::from_vec([1, 1], vec![z]).expect("matrix");
            let b = Array1::from_vec([1], vec![z]).expect("rhs");
            let x = complex_solve(&a, &b).expect("solve");
            assert_eq!(x[0], C64::new(1.0, 0.0));
            let inverse = complex_inv(&a).expect("inverse");
            let expected = 2.0_f64.powi(-exponent - 1);
            assert_eq!(inverse[[0, 0]], C64::new(expected, -expected));
        }
    }

    #[test]
    fn scaled_row_swap_and_elimination() {
        for exponent in [-600, 0, 600] {
            let s = 2.0_f64.powi(exponent);
            let a = Array2::from_vec(
                [2, 2],
                vec![
                    C64::new(s, 0.0),
                    C64::new(s, 0.0),
                    C64::new(2.0 * s, 0.0),
                    C64::new(3.0 * s, 0.0),
                ],
            )
            .expect("matrix");
            let b = Array1::from_vec([2], vec![C64::new(2.0 * s, 0.0), C64::new(5.0 * s, 0.0)])
                .expect("rhs");
            let lu = ComplexLu::factor(&a).expect("factorization");
            assert_eq!(lu.permutation, vec![1, 0]);
            assert_eq!(lu.factors[2], C64::new(0.5, 0.0));
            let x = complex_solve(&a, &b).expect("solve");
            assert_eq!(x[0], C64::new(1.0, 0.0));
            assert_eq!(x[1], C64::new(1.0, 0.0));
            let inverse = complex_inv(&a).expect("inverse");
            let r = 2.0_f64.powi(-exponent);
            assert_eq!(inverse[[0, 0]], C64::new(3.0 * r, 0.0));
            assert_eq!(inverse[[0, 1]], C64::new(-r, 0.0));
            assert_eq!(inverse[[1, 0]], C64::new(-2.0 * r, 0.0));
            assert_eq!(inverse[[1, 1]], C64::new(r, 0.0));
        }
    }

    #[test]
    fn mixed_diagonal_and_mixed_component_rhs() {
        let big = 2.0_f64.powi(600);
        let small = 2.0_f64.powi(-600);
        let zero = C64::new(0.0, 0.0);
        let a = Array2::from_vec(
            [2, 2],
            vec![C64::new(big, big), zero, zero, C64::new(small, small)],
        )
        .expect("matrix");
        let b =
            Array1::from_vec([2], vec![C64::new(big, big), C64::new(small, small)]).expect("rhs");
        let x = complex_solve(&a, &b).expect("solve");
        assert_eq!(x[0], C64::new(1.0, 0.0));
        assert_eq!(x[1], C64::new(1.0, 0.0));
        let inverse = complex_inv(&a).expect("inverse");
        assert_eq!(inverse[[0, 0]], C64::new(small * 0.5, -small * 0.5));
        assert_eq!(inverse[[1, 1]], C64::new(big * 0.5, -big * 0.5));
        assert_eq!(inverse[[0, 1]], zero);
        assert_eq!(inverse[[1, 0]], zero);

        let a = Array2::from_vec([1, 1], vec![C64::new(1.0, 0.0)]).expect("matrix");
        let z = C64::new(2.0_f64.powi(1023), 2.0_f64.powi(-51));
        let b = Array1::from_vec([1], vec![z]).expect("rhs");
        assert_eq!(complex_solve(&a, &b).expect("solve")[0], z);
    }

    #[test]
    fn pivot_key_has_no_range_loss() {
        let high = C64::new(f64::MAX * 0.625, f64::MAX * 0.625);
        let low = C64::new(f64::MAX * 0.5625, f64::MAX * 0.5625);
        assert!(pivot_key(high) > pivot_key(low));
        assert_eq!(
            pivot_key(C64::new(f64::from_bits(1), 0.0)),
            f64::from_bits(1)
        );
    }

    #[test]
    fn elimination_preserves_finite_update_after_product_overflow() {
        let large = f64::MAX * 0.75;
        let z = C64::new(large, large);
        let a = Array2::from_vec(
            [2, 2],
            vec![C64::new(1.0, 0.0), z, C64::new(1.0, 1.0), z],
        )
        .expect("matrix");
        let b = Array1::from_vec([2], vec![z, z]).expect("rhs");
        let lu = ComplexLu::factor(&a).expect("factorization");
        assert_eq!(lu.factors[3], C64::new(large, -large));
        let x = complex_solve(&a, &b).expect("solve");
        assert_eq!(x[0], C64::new(0.0, 0.0));
        assert_eq!(x[1], C64::new(1.0, 0.0));
    }
}
