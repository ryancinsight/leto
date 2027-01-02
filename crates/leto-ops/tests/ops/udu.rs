//! Tests for symmetric indefinite unpivoted `A = U D Uᵀ`.

#![expect(
    clippy::unwrap_used,
    reason = "test scope: failed precondition = test failure"
)]

use leto::{Array, Array2, Storage};
use leto_ops::{udu_decompose, MatrixDecompose, MatrixProduct};

#[track_caller]
fn assert_close(actual: f64, expected: f64) {
    eunomia::assert_close!(actual, expected, eunomia::Tol::rel(1.0e-9, 1.0e-9));
}

#[track_caller]
fn assert_close_slice(actual: &[f64], expected: &[f64]) {
    eunomia::assert_slice_close!(actual, expected, eunomia::Tol::rel(1.0e-9, 1.0e-9));
}

fn diagonal_matrix(values: &[f64]) -> Array2<f64> {
    let n = values.len();
    let mut out = vec![0.0; n * n];
    for (i, value) in values.iter().enumerate() {
        out[i * n + i] = *value;
    }
    Array2::from_shape_vec([n, n], out).unwrap()
}

#[test]
fn udu_reconstructs_symmetric_indefinite_matrix() {
    let n = 3;
    let values = vec![4.0, 2.0, -2.0, 2.0, -3.0, 1.0, -2.0, 1.0, 2.0];
    let a = Array2::from_shape_vec([n, n], values.clone()).unwrap();
    let f = udu_decompose(&a.view()).unwrap();

    let u = f.u();
    let d = diagonal_matrix(f.diagonal());
    let u_transposed = u.transpose([1, 0]).unwrap();
    let reconstructed = u.matmul(&d).unwrap().matmul(&u_transposed).unwrap();
    assert_close_slice(reconstructed.storage().as_slice(), &values);

    // Self-validate det via product of diagonal entries (U is unit-triangular, det(U)=1).
    let det_from_diag: f64 = f.diagonal().iter().product();
    assert_close(f.det(), det_from_diag);
}

#[test]
fn udu_solve_and_inverse_self_consistent() {
    let n = 3;
    let values = vec![4.0, 2.0, -2.0, 2.0, -3.0, 1.0, -2.0, 1.0, 2.0];
    let rhs_values = vec![3.0, -1.0, 2.0];
    let a = Array2::from_shape_vec([n, n], values.clone()).unwrap();
    let rhs = Array::from_shape_vec([n], rhs_values.clone()).unwrap();
    let f = a.udu().unwrap();

    let x = f.solve(&rhs.view()).unwrap();

    // Self-validate: A · x = b (element-wise since x is rank-1).
    for (i, &rhs_value) in rhs_values.iter().enumerate().take(n) {
        let mut sum = 0.0;
        for j in 0..n {
            sum += a.get([i, j]).unwrap() * x.get([j]).unwrap();
        }
        assert_close(sum, rhs_value);
    }

    let inv = f.inv().unwrap();

    // Self-validate: A · A⁻¹ = I.
    let product = a.matmul(&inv).unwrap();
    for r in 0..n {
        for c in 0..n {
            let expected = if r == c { 1.0 } else { 0.0 };
            assert_close(*product.get([r, c]).unwrap(), expected);
        }
    }

    // Self-validate: A⁻¹ · A = I.
    let product_rev = inv.matmul(&a).unwrap();
    for r in 0..n {
        for c in 0..n {
            let expected = if r == c { 1.0 } else { 0.0 };
            assert_close(*product_rev.get([r, c]).unwrap(), expected);
        }
    }
}

#[test]
fn udu_rejects_invalid_contracts() {
    let non_square = Array2::from_shape_vec([2, 3], vec![1.0, 2.0, 3.0, 2.0, 4.0, 5.0]).unwrap();
    assert!(udu_decompose(&non_square.view()).is_err());

    let nonsymmetric = Array2::from_shape_vec([2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    assert!(udu_decompose(&nonsymmetric.view()).is_err());

    let zero_pivot = Array2::from_shape_vec([2, 2], vec![1.0, 1.0, 1.0, 0.0]).unwrap();
    assert!(udu_decompose(&zero_pivot.view()).is_err());
}

#[test]
fn accepts_one_ulp_symmetric_and_rejects_asymmetric_across_precisions() {
    use eunomia::{Bf16, F16};

    macro_rules! check_precision {
        ($t:ty, $from_f64:expr, $next_up:expr, $nan:expr, $inf:expr) => {{
            let four = $from_f64(4.0);
            let three = $from_f64(3.0);
            let one = $from_f64(1.0);
            let two = $from_f64(2.0);
            let perturbed =
                Array2::<$t>::from_shape_vec([2, 2], vec![four, $next_up(one), one, three])
                    .unwrap();
            assert!(udu_decompose(&perturbed.view()).is_ok());

            let asym = Array2::<$t>::from_shape_vec([2, 2], vec![four, one, two, three]).unwrap();
            assert!(udu_decompose(&asym.view()).is_err());

            let nan_mat =
                Array2::<$t>::from_shape_vec([2, 2], vec![$nan, one, one, three]).unwrap();
            assert!(udu_decompose(&nan_mat.view()).is_err());

            let inf_mat =
                Array2::<$t>::from_shape_vec([2, 2], vec![$inf, one, one, three]).unwrap();
            assert!(udu_decompose(&inf_mat.view()).is_err());
        }};
    }

    check_precision!(
        f64,
        |v: f64| v,
        |v: f64| f64::from_bits(v.to_bits() + 1),
        f64::NAN,
        f64::INFINITY
    );
    check_precision!(
        f32,
        |v: f64| v as f32,
        |v: f32| f32::from_bits(v.to_bits() + 1),
        f32::NAN,
        f32::INFINITY
    );
    check_precision!(
        F16,
        F16::from_f64,
        |v: F16| F16::from_bits(v.to_bits() + 1),
        F16::NAN,
        F16::INFINITY
    );
    check_precision!(
        Bf16,
        Bf16::from_f64,
        |v: Bf16| Bf16::from_bits(v.to_bits() + 1),
        Bf16::NAN,
        Bf16::INFINITY
    );
}
