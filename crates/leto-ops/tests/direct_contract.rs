//! Direct LU errors are part of the public API, including reused factors.
use leto::{Array1, Array2, LetoError};
use leto_ops::application::sparse::{
    factor_symbolic, CooMatrix, CscMatrix, CsrMatrix, SparseLuSolver,
};
use leto_ops::{det, solve_csr_via_dense_lu};

fn system(block: [f64; 4]) -> CsrMatrix<f64> {
    let mut a = CooMatrix::new(40, 40);
    for (k, v) in block.into_iter().enumerate() {
        if v != 0.0 {
            a.push(k / 2, k % 2, v);
        }
    }
    for i in 2..40 {
        a.push(i, i, 1.0);
    }
    a.to_csr()
}

#[test]
fn singularity_survives_every_dispatch_and_refactor() {
    for block in [[1., 1., 1., 1.], [0., 0., 2., 1.]] {
        let a = system(block);
        let symbolic = factor_symbolic(&CscMatrix::from_csr(&a.as_view()));
        let err = LetoError::SingularMatrix { column: 1 };
        for small_switch in [0, 40] {
            let solver = SparseLuSolver {
                small_switch,
                ..Default::default()
            };
            assert!(matches!(
                solver.factor_sparse_with_symbolic(&a, &symbolic),
                Err(LetoError::SingularMatrix { column: 1 })
            ));
            for load in [0., 1.] {
                let b = Array1::from_shape_vec([40], vec![load; 40]).expect("shape");
                assert_eq!(solver.solve(&a, &[load; 40]).expect_err("singular"), err);
                assert_eq!(solver.solve_view(&a, &b.view()).expect_err("singular"), err);
                assert_eq!(solve_csr_via_dense_lu(&a, &b).expect_err("singular"), err);
            }
        }
        let dense = Array2::from_shape_vec([2, 2], block.to_vec()).expect("shape");
        assert_eq!(det(&dense.view()).expect("singular determinant"), 0.);
    }
}

#[test]
fn cancellation_uses_original_column_scale_and_validates_tolerance() {
    for small_switch in [0, 40] {
        let mut solver = SparseLuSolver {
            small_switch,
            ..Default::default()
        };
        let near = system([1., 1., 1., 1. + f64::EPSILON]);
        let scaled = system([1., 0., 0., 1e-20]);
        let b = [1.; 40];
        assert_eq!(
            solver.solve(&near, &b).expect_err("tiny pivot"),
            LetoError::SingularMatrix { column: 1 }
        );
        assert!(solver.solve(&scaled, &b).is_ok());
        solver.pivot_tolerance = 0.;
        assert!(solver.solve(&near, &b).is_ok());
        for bad in [-1., 1.1, f64::NAN, f64::INFINITY] {
            solver.pivot_tolerance = bad;
            assert!(matches!(
                solver.solve(&scaled, &b),
                Err(LetoError::InvalidInput(_))
            ));
        }
    }
}

#[test]
fn dense_growth_recovery_restores_the_original_csr() {
    // Wilkinson growth forces the complete-pivoting safeguard.
    let n = 64;
    let mut a = CooMatrix::new(n, n);
    for i in 0..n {
        for j in 0..i {
            a.push(i, j, -1.0_f64);
        }
        if i + 1 < n {
            a.push(i, i, 1.);
        }
        a.push(i, n - 1, 1.);
    }
    let rhs = (0..n)
        .map(|i| {
            if i + 1 == n {
                1. - i as f64
            } else {
                2. - i as f64
            }
        })
        .collect::<Vec<_>>();
    let x = SparseLuSolver::default()
        .solve(&a.to_csr(), &rhs)
        .expect("stable recovery");
    assert!(x.iter().all(|v| (v - 1.).abs() <= 1e-12));
}

#[test]
fn required_pivot_can_still_end_in_numerical_refusal() {
    let a = system([0.5, 0.5, 1., 1. + f64::EPSILON]);
    let solver = SparseLuSolver::default();
    assert_eq!(
        solver.solve(&a, &[0.; 40]).expect_err("cancelled pivot"),
        LetoError::SingularMatrix { column: 1 }
    );
    let bad = system([1., 0., 0., f64::NAN]);
    assert!(matches!(
        solver.solve(&bad, &[1.; 40]),
        Err(LetoError::InvalidInput(_))
    ));
}

#[test]
fn band_pattern_requires_exact_structure_and_preserves_pivoting() {
    for n in [2, 3, 33, 256] {
        let mut a = CooMatrix::new(n, n);
        for j in 0..n {
            a.push(j, j, if j == 0 { 0.25_f64 } else { 5. });
            if j > 0 {
                a.push(j - 1, j, -1.);
                a.push(j, j - 1, -1.);
            }
        }
        let pattern = factor_symbolic(&a.to_csc());
        for j in 0..n {
            let upper = &pattern.u_row_indices[pattern.u_col_ptr[j]..pattern.u_col_ptr[j + 1]];
            let lower = &pattern.l_row_indices[pattern.l_col_ptr[j]..pattern.l_col_ptr[j + 1]];
            assert!(upper.iter().copied().eq(j.saturating_sub(1)..=j));
            assert!(lower.iter().copied().eq(j + 1..(j + 2).min(n)));
        }
        let mut b = vec![3.; n];
        b[0] = -0.75;
        b[n - 1] = 4.;
        let x = SparseLuSolver::default()
            .solve(&a.to_csr(), &b)
            .expect("row exchange");
        assert!(x.iter().all(|v| (v - 1.).abs() < 1e-12));
    }
    // Seven entries, just like a full three-row band, but (2,0)
    // replaces (1,0). The general reach must retain the far entry.
    let mut other = CooMatrix::new(3, 3);
    for (row, col) in [(0, 0), (2, 0), (0, 1), (1, 1), (2, 1), (1, 2), (2, 2)] {
        other.push(row, col, 1.0_f64);
    }
    let pattern = factor_symbolic(&other.to_csc());
    assert_eq!(pattern.l_row_indices[0], 2);
}
