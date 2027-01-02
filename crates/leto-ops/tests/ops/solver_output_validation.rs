//! Regression tests for output and RHS view validation across `*_into` solvers (#701).

#![expect(
    clippy::unwrap_used,
    reason = "test scope: failed precondition = test failure"
)]

use leto::{Array1, Array2, ArrayView1, ArrayViewMut1, Layout, LetoError, Storage};
use leto_ops::{
    cholesky_decompose, factor_numeric, factor_symbolic, lu_decompose, qr_decompose, CooMatrix,
    CscMatrix,
};

fn spd_3x3() -> Array2<f64> {
    Array2::from_shape_vec([3, 3], vec![6.0, 2.0, 1.0, 2.0, 5.0, 2.0, 1.0, 2.0, 4.0]).unwrap()
}

fn sparse_3x3() -> CscMatrix<f64> {
    let mut coo = CooMatrix::new(3, 3);
    for (r, c, v) in [
        (0, 0, 6.0),
        (0, 1, 2.0),
        (1, 0, 2.0),
        (1, 1, 5.0),
        (1, 2, 2.0),
        (2, 1, 2.0),
        (2, 2, 4.0),
    ] {
        coo.push(r, c, v);
    }
    coo.to_csc()
}

fn assert_all_solvers_reject<F>(mut run: F)
where
    F: FnMut(
        &str,
        &mut dyn FnMut(&ArrayView1<'_, f64>, &mut ArrayViewMut1<'_, f64>) -> leto::Result<()>,
    ),
{
    let a = spd_3x3();
    let chol = cholesky_decompose(&a.view()).unwrap();
    let lu = lu_decompose(&a.view()).unwrap();
    let qr = qr_decompose(&a.view()).unwrap();
    let csc = sparse_3x3();
    let sym = factor_symbolic(&csc);
    let sp = factor_numeric(&csc, &sym, 1e-12).unwrap();

    run("cholesky", &mut |rhs, out| chol.solve_into(rhs, out));
    run("lu", &mut |rhs, out| lu.solve_into(rhs, out));
    run("qr", &mut |rhs, out| qr.solve_least_squares_into(rhs, out));
    run("sparse_lu", &mut |rhs, out| sp.solve_into(rhs, out));
}

#[test]
fn into_solvers_reject_non_injective_output_without_mutation() {
    let rhs = Array1::from_shape_vec([3], vec![9.0_f64, 9.0, 7.0]).unwrap();
    let zero_stride = Layout::try_new([3], [0], 0).unwrap();

    assert_all_solvers_reject(|name, solve| {
        let mut backing = vec![42.0_f64; 1];
        let mut out = ArrayViewMut1::try_new(zero_stride, &mut backing).unwrap();
        let err = solve(&rhs.view(), &mut out).expect_err(name);
        assert!(
            matches!(err, LetoError::StorageError { .. }),
            "{name}: unexpected {err:?}"
        );
        assert_eq!(backing, vec![42.0], "{name} mutated non-injective output");
    });
}

#[test]
fn into_solvers_reject_shared_window_output_without_mutation() {
    let rhs = Array1::from_shape_vec([3], vec![9.0_f64, 9.0, 7.0]).unwrap();

    assert_all_solvers_reject(|name, solve| {
        let mut mat =
            Array2::from_shape_vec([3, 2], vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]).unwrap();
        {
            let mut cols = mat.view_mut().axis_iter_mut::<1>(1).unwrap();
            let mut col = cols.next().unwrap();
            assert!(
                !col.has_exclusive_window(),
                "test setup requires shared window"
            );
            let err = solve(&rhs.view(), &mut col).expect_err(name);
            assert!(
                matches!(err, LetoError::StorageError { .. }),
                "{name}: unexpected {err:?}"
            );
        }
        assert_eq!(
            mat.storage().as_slice(),
            &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "{name} mutated shared-window output"
        );
    });
}

#[test]
fn into_solvers_reject_short_rhs_and_short_output_without_mutation() {
    let rhs_valid = Array1::from_shape_vec([3], vec![9.0_f64, 9.0, 7.0]).unwrap();
    let logical_3 = Layout::c_contiguous([3]).unwrap();

    assert_all_solvers_reject(|name, solve| {
        let short_rhs_backing = vec![1.0_f64, 2.0];
        let short_rhs = ArrayView1::new(logical_3, &short_rhs_backing);
        let mut out = Array1::from_shape_vec([3], vec![7.0_f64, 8.0, 9.0]).unwrap();
        let err = solve(&short_rhs, &mut out.view_mut()).expect_err(name);
        assert!(
            matches!(err, LetoError::StorageError { .. }),
            "{name}: unexpected {err:?}"
        );
        assert_eq!(
            out.storage().as_slice(),
            &[7.0, 8.0, 9.0],
            "{name} mutated output on short rhs"
        );

        let mut short_out_backing = vec![5.0_f64, 6.0];
        let mut short_out = ArrayViewMut1::new(logical_3, &mut short_out_backing);
        let err = solve(&rhs_valid.view(), &mut short_out).expect_err(name);
        assert!(
            matches!(err, LetoError::StorageError { .. }),
            "{name}: unexpected {err:?}"
        );
        assert_eq!(
            short_out_backing,
            vec![5.0, 6.0],
            "{name} mutated short output"
        );
    });
}

#[test]
fn cholesky_solve_into_contiguous_equals_strided() {
    let a = spd_3x3();
    let chol = cholesky_decompose(&a.view()).unwrap();
    let rhs_backing = Array1::from_shape_vec([6], vec![9.0, -1.0, 9.0, -2.0, 7.0, -3.0]).unwrap();
    let rhs_strided = rhs_backing.slice(&[(0, 6, 2)]).unwrap();
    let rhs_contig = Array1::from_shape_vec([3], vec![9.0, 9.0, 7.0]).unwrap();

    let mut out_contig = Array1::from_elem([3], 0.0_f64);
    chol.solve_into(&rhs_contig.view(), &mut out_contig.view_mut())
        .unwrap();

    let mut out_backing = Array1::from_elem([6], 99.0_f64);
    {
        let mut out_strided = out_backing.slice_mut(&[(0, 6, 2)]).unwrap();
        chol.solve_into(&rhs_strided, &mut out_strided).unwrap();
    }

    for i in 0..3 {
        assert_eq!(
            out_backing.get([2 * i]).unwrap().to_bits(),
            out_contig.get([i]).unwrap().to_bits()
        );
        assert_eq!(*out_backing.get([2 * i + 1]).unwrap(), 99.0);
    }
}
