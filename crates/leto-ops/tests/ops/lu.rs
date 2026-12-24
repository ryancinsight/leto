#![expect(
    clippy::unwrap_used,
    reason = "test scope: failed precondition = test failure"
)]

use leto::{Array, Layout, SliceArg, Storage, VecStorage};
use leto_ops::{
    det, infrastructure::cache::cached_cache_geometry, inv, lu_decompose, lu_decompose_owned,
    matmul, solve,
};

const EPS: f64 = 1e-10;

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= EPS * expected.abs().max(1.0),
        "actual {actual} expected {expected}"
    );
}

fn assert_close_slice(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected.iter()) {
        assert_close(*a, *e);
    }
}

#[test]
fn solve_matches_closed_form_fixture() {
    let a = Array::from_shape_vec(
        [3, 3],
        vec![4.0f64, -2.0, 1.0, -2.0, 4.0, -2.0, 1.0, -2.0, 4.0],
    )
    .unwrap();
    let rhs = Array::from_shape_vec([3], vec![11.0f64, -16.0, 17.0]).unwrap();

    let x = solve(&a.view(), &rhs.view()).unwrap();

    assert_close_slice(x.storage().as_slice(), &[1.0, -2.0, 3.0]);
}

#[test]
fn det_matches_closed_form_with_pivoting_parity() {
    // Requires row swaps (zero leading pivot), exercising the parity sign.
    let a = Array::from_shape_vec([3, 3], vec![0.0f64, 2.0, 1.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0])
        .unwrap();

    assert_close(det(&a.view()).unwrap(), 58.0);
}

#[test]
fn lu_exposes_pivot_permutation_without_copying() {
    let a = Array::from_shape_vec([3, 3], vec![0.0f64, 2.0, 1.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0])
        .unwrap();

    let lu = lu_decompose(&a.view()).unwrap();

    assert_eq!(lu.pivots(), &[2, 1, 0]);
}

#[test]
fn solve_into_handles_partial_groups_and_strided_vectors() {
    // Orders around the substitution's group of eight rows.
    let every_other = [SliceArg::range(None, None, 2)];
    for n in [1usize, 7, 8, 9, 16, 21] {
        let mut data: Vec<f64> = (0..n * n)
            .map(|k| ((k * 37 + 11) % 23) as f64 / 23.0 - 0.5)
            .collect();
        for i in 0..n {
            data[i * n + (i + 1) % n] += n as f64; // largest off the diagonal
        }
        let expected: Vec<f64> = (0..n).map(|i| i as f64 - 2.5).collect();
        let b: Vec<f64> = data
            .chunks_exact(n)
            .map(|row| row.iter().zip(&expected).map(|(a, x)| a * x).sum())
            .collect();
        let spread = b.iter().flat_map(|&v| [v, f64::NAN]).collect();
        let spread = Array::from_shape_vec([2 * n], spread).unwrap();
        let b = Array::from_shape_vec([n], b).unwrap();
        let a = Array::from_shape_vec([n, n], data).unwrap();
        let lu = lu_decompose(&a.view()).unwrap();

        let x = lu.solve(&b.view()).unwrap();
        assert_close_slice(x.storage().as_slice(), &expected);
        for rhs in [b.view(), spread.slice_with(&every_other).unwrap()] {
            let mut backing = Array::from_shape_vec([2 * n], vec![7.0; 2 * n]).unwrap();
            let mut out = backing.slice_with_mut(&every_other).unwrap();
            lu.solve_into(&rhs, &mut out).unwrap();
            for i in 0..n {
                assert_eq!(backing[2 * i].to_bits(), x[i].to_bits());
                assert_eq!(backing[2 * i + 1], 7.0);
            }
        }
    }
}

#[test]
fn inverse_undoes_row_exchanges_at_every_group_size() {
    for n in [0usize, 1, 2, 9, 33] {
        let mut data: Vec<f64> = (0..n * n)
            .map(|k| ((k * 37 + 11) % 23) as f64 / 23.0 - 0.5)
            .collect();
        for i in 0..n {
            data[i * n + (i * 5 + 1) % n] += 2.0 * n as f64; // a scattered permutation
        }
        let a = Array::from_shape_vec([n, n], data).unwrap();
        let inverse = inv(&a.view()).unwrap();
        assert_eq!(inverse.shape(), [n, n]);
        let mut product = Array::from_shape_vec([n, n], vec![0.0; n * n]).unwrap();
        matmul(&a.view(), &inverse.view(), &mut product.view_mut()).unwrap();
        for i in 0..n {
            for j in 0..n {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (product[[i, j]] - expected).abs() < 1e-14,
                    "n = {n} ({i}, {j})"
                );
            }
        }
    }
}

#[test]
fn owned_lu_matches_borrowed_for_every_storage_layout() {
    let values = vec![0.0f64, 2.0, 1.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0];
    let padded = [values.clone(), vec![7.0; 4]].concat();
    for (layout, storage) in [
        (Layout::c_contiguous([3, 3]).unwrap(), values.clone()),
        // Row-major in a longer buffer, then column-major.
        (Layout::c_contiguous([3, 3]).unwrap(), padded),
        (Layout::try_new([3, 3], [1, 3], 0).unwrap(), values),
    ] {
        let a = Array::new(layout, VecStorage::new(storage)).unwrap();
        let expected = lu_decompose(&a.view()).unwrap();
        let actual = lu_decompose_owned(a).unwrap();
        assert_eq!(actual.factors(), expected.factors());
        assert_eq!(actual.pivots(), expected.pivots());
        assert_eq!(actual.det().to_bits(), expected.det().to_bits());
    }
}

#[test]
fn owned_lu_rejects_what_borrowed_lu_rejects() {
    for (shape, values) in [
        ([2, 3], vec![1.0f64; 6]),
        ([2, 2], vec![1.0, f64::NAN, 0.0, 1.0]),
        ([2, 2], vec![1.0, 2.0, 2.0, 4.0]),
    ] {
        let a = Array::from_shape_vec(shape, values).unwrap();
        let expected = lu_decompose(&a.view()).unwrap_err();
        let actual = lu_decompose_owned(a).unwrap_err();
        assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
    }
}

#[test]
fn lu_reconstructs_permuted_matrix_at_scale() {
    // Beyond the small fixtures, verify the defining identity `P·A = L·U` on a
    // 200×200 matrix: (L·U)[i,j] must equal A[pivots[i], j]. A diagonally
    // dominant matrix is well-conditioned, so the reconstruction error is O(n·ε).
    let n = 200usize;
    let mut data = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            data[i * n + j] = ((i * 7 + j * 13) % 17) as f64 * 0.01 - 0.08;
        }
        data[i * n + i] += n as f64; // strong diagonal → well-conditioned
    }
    let a = Array::from_shape_vec([n, n], data.clone()).unwrap();
    let lu = lu_decompose(&a.view()).unwrap();
    let f = lu.factors().storage().as_slice();
    let pivots = lu.pivots();

    let mut max_err = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            // (L·U)[i,j] with unit-lower L (diagonal 1) packed below, U on/above.
            let mut lu_ij = 0.0f64;
            for k in 0..=i.min(j) {
                let l = if k < i { f[i * n + k] } else { 1.0 };
                lu_ij += l * f[k * n + j];
            }
            max_err = max_err.max((lu_ij - data[pivots[i] * n + j]).abs());
        }
    }
    // Stable-factorization error is ~n·ε (≈4e-14 here); 1e-9 is far above that
    // and far below any real factorization defect.
    assert!(max_err < 1e-9, "LU reconstruction max error {max_err}");
}

#[test]
fn lu_reconstructs_past_the_llc() {
    // Public-API coverage at the scale the gate engages: n is the smallest
    // order whose f64 factor working set spills this host's LLC (2173 on a
    // 36 MiB host), capped at 2600 so exotic-L3 hosts stay in budget.
    // Routing itself is pinned by `gate_pins_the_spill_boundary` and the
    // blocked kernel by the differential unit tests; this test owns
    // large-n correctness of whichever path the gate selects.
    // Reconstruction runs through `matmul` (a naive triple loop would cost
    // ~10 G flops here); the tolerance scales the n = 200 test's by n.
    let l3 = cached_cache_geometry().l3_bytes();
    let n = ((l3 / 8) as f64).sqrt() as usize + 1;
    let n = n.min(2600);
    let mut data = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            data[i * n + j] = ((i * 7 + j * 13) % 17) as f64 * 0.01 - 0.08;
        }
        data[i * n + i] += n as f64;
    }
    let a = Array::from_shape_vec([n, n], data.clone()).unwrap();
    let lu = lu_decompose(&a.view()).unwrap();
    let f = lu.factors().storage().as_slice();
    let pivots = lu.pivots();

    let mut l = vec![0.0f64; n * n];
    let mut u = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            l[i * n + j] = if i > j {
                f[i * n + j]
            } else if i == j {
                1.0
            } else {
                0.0
            };
            u[i * n + j] = if i <= j { f[i * n + j] } else { 0.0 };
        }
    }
    let l = Array::from_shape_vec([n, n], l).unwrap();
    let u = Array::from_shape_vec([n, n], u).unwrap();
    let mut product = Array::zeros([n, n]);
    matmul(&l.view(), &u.view(), &mut product.view_mut()).unwrap();

    let got = product.storage().as_slice();
    let mut max_err = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            max_err = max_err.max((got[i * n + j] - data[pivots[i] * n + j]).abs());
        }
    }
    assert!(max_err < 1e-8, "LU reconstruction max error {max_err}");
}

#[test]
fn inv_times_original_is_identity() {
    let values = vec![2.0f64, 1.0, 1.0, 1.0, 3.0, 2.0, 1.0, 0.0, 0.5];
    let a = Array::from_shape_vec([3, 3], values.clone()).unwrap();

    let a_inv = inv(&a.view()).unwrap();
    let mut product = Array::zeros([3, 3]);
    matmul(&a.view(), &a_inv.view(), &mut product.view_mut()).unwrap();

    let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    assert_close_slice(product.storage().as_slice(), &identity);

    let expected_inverse = [
        1.0,
        -1.0 / 3.0,
        -2.0 / 3.0,
        1.0,
        0.0,
        -2.0,
        -2.0,
        2.0 / 3.0,
        10.0 / 3.0,
    ];
    assert_close_slice(a_inv.storage().as_slice(), &expected_inverse);
}

#[test]
fn strided_transposed_input_decomposes_by_logical_values() {
    // A^T viewed without copying must factor as the logical transpose.
    let values = vec![4.0f64, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0];
    let a = Array::from_shape_vec([3, 3], values.clone()).unwrap();
    let at = a.transpose([1, 0]).unwrap();

    let det_a = det(&a.view()).unwrap();
    let det_at = det(&at).unwrap();
    // det(A) == det(A^T)
    assert_close(det_at, det_a);
}

#[test]
fn singular_matrix_rejected_for_solve_and_zero_for_det() {
    // Row 2 = 2 × row 1: rank deficient.
    let values = vec![1.0f64, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 0.0, 1.0];
    let a = Array::from_shape_vec([3, 3], values).unwrap();
    let rhs = Array::from_shape_vec([3], vec![1.0f64, 2.0, 3.0]).unwrap();

    assert!(lu_decompose(&a.view()).is_err());
    assert!(solve(&a.view(), &rhs.view()).is_err());
    assert_eq!(det(&a.view()).unwrap(), 0.0);
}

#[test]
fn non_square_and_non_finite_rejected() {
    let rect = Array::from_shape_vec([2, 3], vec![1.0f64; 6]).unwrap();
    assert!(lu_decompose(&rect.view()).is_err());

    let nan = Array::from_shape_vec([2, 2], vec![1.0f64, f64::NAN, 0.0, 1.0]).unwrap();
    assert!(lu_decompose(&nan.view()).is_err());
}

#[test]
fn lu_is_generic_over_reduced_width_scalar() {
    // f32 path proves the generic entry point; well-conditioned 2x2.
    let a = Array::from_shape_vec([2, 2], vec![3.0f32, 1.0, 1.0, 2.0]).unwrap();
    let rhs = Array::from_shape_vec([2], vec![9.0f32, 8.0]).unwrap();
    let x = solve(&a.view(), &rhs.view()).unwrap();
    // Solution of [[3,1],[1,2]] x = [9,8] is [2,3].
    let got = x.storage().as_slice();
    assert!((got[0] - 2.0).abs() < 1e-5 && (got[1] - 3.0).abs() < 1e-5);
}
