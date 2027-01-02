//! Bunch–Kaufman `P A Pᵀ = L D Lᵀ`: exact reconstruction + LU differential.

#![expect(
    clippy::unwrap_used,
    reason = "test scope: failed precondition = test failure"
)]

use leto::{Array1, Array2, LetoError, Storage};
use leto_ops::{bunch_kaufman, det as lu_det, solve as lu_solve, MatrixDecompose};

#[track_caller]
fn assert_close(actual: f64, expected: f64) {
    eunomia::assert_close!(actual, expected, eunomia::Tol::rel(1.0e-9, 1.0e-9));
}

fn mat(n: usize, data: Vec<f64>) -> Array2<f64> {
    Array2::from_shape_vec([n, n], data).unwrap()
}

/// `(L D Lᵀ)[i,j]` reconstructed by nested loops (small `n`).
fn reconstruct(l: &Array2<f64>, d: &Array2<f64>, n: usize) -> Vec<f64> {
    let ls = l.storage().as_slice();
    let ds = d.storage().as_slice();
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0;
            for p in 0..n {
                for q in 0..n {
                    acc += ls[i * n + p] * ds[p * n + q] * ls[j * n + q];
                }
            }
            m[i * n + j] = acc;
        }
    }
    m
}

/// Assert `L D Lᵀ == P A Pᵀ`, i.e. `(L D Lᵀ)[i,j] == A[perm[i], perm[j]]`.
#[track_caller]
fn assert_reconstructs(a: &Array2<f64>, n: usize) {
    let bk = bunch_kaufman(&a.view()).unwrap();
    let m = reconstruct(&bk.l(), &bk.d(), n);
    let perm = bk.permutation();
    let asl = a.storage().as_slice();
    for i in 0..n {
        for j in 0..n {
            assert_close(m[i * n + j], asl[perm[i] * n + perm[j]]);
        }
    }
}

#[test]
fn reconstructs_zero_diagonal_indefinite() {
    // [[0,1],[1,0]] has zero diagonal — unpivoted UDU fails, Bunch–Kaufman uses
    // a 2×2 pivot.
    let a = mat(2, vec![0.0, 1.0, 1.0, 0.0]);
    assert_reconstructs(&a, 2);
    let bk = bunch_kaufman(&a.view()).unwrap();
    assert!(bk.is_two_by_two()[0], "zero-diagonal forces a 2x2 pivot");
    assert_close(bk.det(), -1.0); // det([[0,1],[1,0]]) = -1
}

#[test]
fn reconstructs_definite_and_indefinite() {
    // Symmetric positive definite.
    assert_reconstructs(
        &mat(3, vec![4.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0]),
        3,
    );
    // Symmetric indefinite (mixed-sign spectrum).
    assert_reconstructs(
        &mat(
            4,
            vec![
                1.0, 2.0, 0.0, 1.0, //
                2.0, 1.0, 3.0, 0.0, //
                0.0, 3.0, 1.0, 2.0, //
                1.0, 0.0, 2.0, 1.0,
            ],
        ),
        4,
    );
}

#[test]
fn reconstructs_one_by_one_symmetric_interchange() {
    // Small a00, large off-diagonal in column 0, and dominant a11 force the
    // Bunch-Kaufman 1x1 pivot with symmetric interchange 0 <-> 1.
    let a = mat(3, vec![0.1, 10.0, 0.0, 10.0, 1000.0, 0.0, 0.0, 0.0, 2.0]);
    let bk = bunch_kaufman(&a.view()).unwrap();
    assert_eq!(bk.permutation()[0], 1);
    assert_reconstructs(&a, 3);
}

#[test]
fn solve_matches_lu() {
    let a = mat(3, vec![2.0, 1.0, 0.0, 1.0, -3.0, 2.0, 0.0, 2.0, 1.0]);
    let b = Array1::from_shape_vec([3], vec![1.0, -2.0, 3.0]).unwrap();
    let bk = bunch_kaufman(&a.view()).unwrap();
    let x_bk = bk.solve(&b.view()).unwrap();
    let x_lu = lu_solve(&a.view(), &b.view()).unwrap();
    for i in 0..3 {
        assert_close(*x_bk.get([i]).unwrap(), *x_lu.get([i]).unwrap());
    }
    // Residual A x ≈ b.
    let asl = a.storage().as_slice();
    for i in 0..3 {
        let mut row = 0.0;
        for j in 0..3 {
            row += asl[i * 3 + j] * *x_bk.get([j]).unwrap();
        }
        assert_close(row, *b.get([i]).unwrap());
    }
}

#[test]
fn det_matches_lu() {
    let a = mat(
        4,
        vec![
            3.0, 1.0, 0.0, 2.0, //
            1.0, -2.0, 1.0, 0.0, //
            0.0, 1.0, 4.0, 1.0, //
            2.0, 0.0, 1.0, -1.0,
        ],
    );
    let bk = bunch_kaufman(&a.view()).unwrap();
    assert_close(bk.det(), lu_det(&a.view()).unwrap());
}

#[test]
fn inverse_satisfies_identity() {
    let a = mat(3, vec![4.0, 1.0, 2.0, 1.0, -3.0, 0.0, 2.0, 0.0, 5.0]);
    let bk = bunch_kaufman(&a.view()).unwrap();
    let inv = bk.inv().unwrap();
    let asl = a.storage().as_slice();
    let isl = inv.storage().as_slice();
    // A · A⁻¹ = I.
    for i in 0..3 {
        for j in 0..3 {
            let mut acc = 0.0;
            for k in 0..3 {
                acc += asl[i * 3 + k] * isl[k * 3 + j];
            }
            assert_close(acc, if i == j { 1.0 } else { 0.0 });
        }
    }
}

#[test]
fn fluent_method_matches_free_function() {
    let a = mat(3, vec![4.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0]);
    let free = bunch_kaufman(&a.view()).unwrap();
    let fluent = a.bunch_kaufman().unwrap();
    assert_close(fluent.det(), free.det());
}

#[test]
fn rejects_non_square_nonsymmetric_nonfinite() {
    let rect = Array2::from_shape_vec([2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    assert_eq!(
        bunch_kaufman(&rect.view()).unwrap_err(),
        LetoError::ShapeMismatch {
            lhs: vec![2, 3],
            rhs: vec![2, 2],
        }
    );
    let asym = mat(2, vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        bunch_kaufman(&asym.view()).unwrap_err(),
        LetoError::StorageError {
            reason: "Bunch-Kaufman requires a symmetric matrix".to_string(),
        }
    );
    let nan = mat(2, vec![1.0, 0.0, 0.0, f64::NAN]);
    assert_eq!(
        bunch_kaufman(&nan.view()).unwrap_err(),
        LetoError::StorageError {
            reason: "Bunch-Kaufman input contains a non-finite value".to_string(),
        }
    );
}

#[track_caller]
fn assert_relative_solve_f64(a: &[f64], n: usize, x_true: &[f64]) {
    let mat_a = Array2::from_shape_vec([n, n], a.to_vec()).unwrap();
    let mut b = vec![0.0_f64; n];
    for i in 0..n {
        for j in 0..n {
            b[i] += a[i * n + j] * x_true[j];
        }
    }
    let rhs = Array1::from_shape_vec([n], b.clone()).unwrap();
    let bk = bunch_kaufman(&mat_a.view()).unwrap();
    let x = bk.solve(&rhs.view()).unwrap();
    let mut max_err = 0.0_f64;
    let mut max_ref = 0.0_f64;
    for i in 0..n {
        assert!(x[i].is_finite(), "non-finite solution entry {i}");
        max_err = max_err.max((x[i] - x_true[i]).abs());
        max_ref = max_ref.max(x_true[i].abs());
    }
    assert!(
        max_err <= 64.0 * f64::EPSILON * max_ref,
        "f64 relative error {max_err} / {max_ref} exceeded tolerance for {a:?}"
    );
}

#[track_caller]
fn assert_relative_solve_f32(a: &[f32], n: usize, x_true: &[f32]) {
    let mat_a = Array2::from_shape_vec([n, n], a.to_vec()).unwrap();
    let mut b = vec![0.0_f32; n];
    for i in 0..n {
        for j in 0..n {
            b[i] += a[i * n + j] * x_true[j];
        }
    }
    let rhs = Array1::from_shape_vec([n], b).unwrap();
    let bk = bunch_kaufman(&mat_a.view()).unwrap();
    let x = bk.solve(&rhs.view()).unwrap();
    let mut max_err = 0.0_f32;
    let mut max_ref = 0.0_f32;
    for i in 0..n {
        assert!(x[i].is_finite(), "non-finite solution entry {i}");
        max_err = max_err.max((x[i] - x_true[i]).abs());
        max_ref = max_ref.max(x_true[i].abs());
    }
    assert!(
        max_err <= 64.0 * f32::EPSILON * max_ref,
        "f32 relative error {max_err} / {max_ref} exceeded tolerance for {a:?}"
    );
}

#[test]
fn extreme_scale_f64_2x2_and_3x3_solve_accurately() {
    let cases_2x2: [&[f64]; 4] = [
        &[0.0, 1.0e160, 1.0e160, 0.0],
        &[0.0, 1.0e-162, 1.0e-162, 0.0],
        &[1.0e-162, 2.0e-162, 2.0e-162, 1.0e-162],
        &[1.0e155, 1.0e160, 1.0e160, 1.0e155],
    ];
    for case in cases_2x2 {
        assert_relative_solve_f64(case, 2, &[1.25, -2.5]);
    }

    let cases_3x3: [&[f64]; 3] = [
        &[0.0, 1.0e160, 0.0, 1.0e160, 0.0, 0.0, 0.0, 0.0, 1.0e160],
        &[0.0, 1.0e-162, 0.0, 1.0e-162, 0.0, 0.0, 0.0, 0.0, 1.0e-162],
        &[
            1.0e155, 1.0e160, 0.5e155, 1.0e160, 1.0e155, 0.5e155, 0.5e155, 0.5e155, 1.0e160,
        ],
    ];
    for case in cases_3x3 {
        assert_relative_solve_f64(case, 3, &[1.0, -2.0, 0.5]);
    }
}

#[test]
fn extreme_scale_f32_2x2_and_3x3_solve_accurately() {
    let cases_2x2: [&[f32]; 4] = [
        &[0.0, 1.0e20, 1.0e20, 0.0],
        &[0.0, -1.0e20, -1.0e20, 0.0],
        &[0.0, 1.0e-23, 1.0e-23, 0.0],
        &[1.0e-23, 2.0e-23, 2.0e-23, 1.0e-23],
    ];
    for case in cases_2x2 {
        assert_relative_solve_f32(case, 2, &[1.25, -2.5]);
    }
    assert_relative_solve_f32(
        &[1.0e15, 1.0e20, 0.0, 1.0e20, 1.0e15, 0.0, 0.0, 0.0, -1.0e20],
        3,
        &[1.0, -2.0, 0.5],
    );
}

#[test]
fn rejects_non_finite_elimination_and_solve_intermediates() {
    // Finite symmetric 3x3 whose trailing Schur complement overflows to -inf.
    let overflow_elim = mat(
        3,
        vec![
            0.0, 1.0e308, 1.0e308, //
            1.0e308, 0.0, 1.0e308, //
            1.0e308, 1.0e308, 1.0,
        ],
    );
    assert!(bunch_kaufman(&overflow_elim.view()).is_err());

    let well = mat(2, vec![0.0, 1.0, 1.0, 0.0]);
    let bk = bunch_kaufman(&well.view()).unwrap();
    let nan_rhs = Array1::from_shape_vec([2], vec![f64::NAN, 1.0]).unwrap();
    assert!(bk.solve(&nan_rhs.view()).is_err());
    let inf_rhs = Array1::from_shape_vec([2], vec![f64::INFINITY, 1.0]).unwrap();
    assert!(bk.solve(&inf_rhs.view()).is_err());

    let tiny = mat(2, vec![0.0, 1.0e-308, 1.0e-308, 0.0]);
    let bk_tiny = bunch_kaufman(&tiny.view()).unwrap();
    let big_rhs = Array1::from_shape_vec([2], vec![1.0e100, 1.0e100]).unwrap();
    assert!(bk_tiny.solve(&big_rhs.view()).is_err());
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
            assert!(bunch_kaufman(&perturbed.view()).is_ok());

            let asym = Array2::<$t>::from_shape_vec([2, 2], vec![four, one, two, three]).unwrap();
            assert!(bunch_kaufman(&asym.view()).is_err());

            let nan_mat =
                Array2::<$t>::from_shape_vec([2, 2], vec![$nan, one, one, three]).unwrap();
            assert!(bunch_kaufman(&nan_mat.view()).is_err());

            let inf_mat =
                Array2::<$t>::from_shape_vec([2, 2], vec![$inf, one, one, three]).unwrap();
            assert!(bunch_kaufman(&inf_mat.view()).is_err());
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
