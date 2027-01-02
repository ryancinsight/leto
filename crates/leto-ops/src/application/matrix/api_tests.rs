use super::*;

#[test]
fn matmul_and_accumulate_handle_row_strided_ldc_edge_cases() {
    let a = Array::from_shape_vec([2, 3], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = Array::from_shape_vec([3, 2], vec![7.0_f64, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();

    // ldc = 5 > cols = 2: sentinel values in padding columns must be preserved.
    let mut backing = vec![-99.0_f64; 2 * 5];
    let layout = Layout::try_new([2, 2], [5, 1], 0).unwrap();
    {
        let mut out = ArrayViewMut::try_new(layout, &mut backing).unwrap();
        matmul(&a.view(), &b.view(), &mut out).unwrap();
    }
    assert_eq!(&backing[0..2], &[58.0, 64.0]);
    assert_eq!(&backing[2..5], &[-99.0, -99.0, -99.0]);
    assert_eq!(&backing[5..7], &[139.0, 154.0]);
    assert_eq!(&backing[7..10], &[-99.0, -99.0, -99.0]);

    {
        let mut out = ArrayViewMut::try_new(layout, &mut backing).unwrap();
        matmul_accumulate(&a.view(), &b.view(), &mut out).unwrap();
    }
    assert_eq!(&backing[0..2], &[116.0, 128.0]);
    assert_eq!(&backing[5..7], &[278.0, 308.0]);

    // rows == 1
    let a1 = Array::from_shape_vec([1, 3], vec![1.0_f64, 2.0, 3.0]).unwrap();
    let mut b1 = vec![0.0_f64; 4];
    let l1 = Layout::try_new([1, 2], [4, 1], 0).unwrap();
    let mut o1 = ArrayViewMut::try_new(l1, &mut b1).unwrap();
    matmul(&a1.view(), &b.view(), &mut o1).unwrap();
    assert_eq!(&b1[0..2], &[58.0, 64.0]);

    // rows == 0
    let a0 = Array::from_shape_vec([0, 3], vec![]).unwrap();
    let mut b0: Vec<f64> = vec![];
    let l0 = Layout::try_new([0, 2], [5, 1], 0).unwrap();
    let mut o0 = ArrayViewMut::try_new(l0, &mut b0).unwrap();
    matmul(&a0.view(), &b.view(), &mut o0).unwrap();

    // negative row stride must fall back cleanly and match exact values.
    let mut bneg = vec![0.0_f64; 2 * 2];
    let lneg = Layout::try_new([2, 2], [-2, 1], 2).unwrap();
    let mut oneg = ArrayViewMut::try_new(lneg, &mut bneg).unwrap();
    matmul(&a.view(), &b.view(), &mut oneg).unwrap();
    assert_eq!(bneg, vec![139.0, 154.0, 58.0, 64.0]);
}

#[test]
fn batched_matmul_rejects_overlapping_output_window() {
    let a = Array::from_shape_vec([2, 2, 2], vec![1.0_f64; 8]).unwrap();
    let b = Array::from_shape_vec([2, 2, 2], vec![1.0_f64; 8]).unwrap();
    let mut out_backing = vec![0.0_f64; 8];
    let layout = Layout::try_new([2, 2, 2], [0, 2, 1], 0).unwrap();
    let mut out = ArrayViewMut::try_new(layout, &mut out_backing).unwrap();
    assert!(matches!(
        batched_matmul(&a.view(), &b.view(), &mut out),
        Err(LetoError::StorageError { .. })
    ));
}

#[test]
fn batched_matmul_f_dense_and_strided_outputs_match_serial_reference() {
    let batch = 4_usize;
    let n = 64_usize;
    let lhs_data: Vec<f64> = (0..(batch * n * n))
        .map(|i| f64::from(u32::try_from((i * 7 + 3) % 19).unwrap()) * 0.1 - 0.9)
        .collect();
    let rhs_data: Vec<f64> = (0..(batch * n * n))
        .map(|i| f64::from(u32::try_from((i * 5 + 1) % 17).unwrap()) * 0.1 - 0.8)
        .collect();
    let lhs = Array::from_shape_vec([batch, n, n], lhs_data).unwrap();
    let rhs = Array::from_shape_vec([batch, n, n], rhs_data).unwrap();
    let n_s = isize::try_from(n).unwrap();
    let mat_s = isize::try_from(n * n).unwrap();

    let mut expected = vec![0.0_f64; batch * n * n];
    for b in 0..batch {
        let lhs_b = ArrayView::new(
            Layout::try_new([n, n], [n_s, 1], b * n * n).unwrap(),
            lhs.view().data(),
        );
        let rhs_b = ArrayView::new(
            Layout::try_new([n, n], [n_s, 1], b * n * n).unwrap(),
            rhs.view().data(),
        );
        let mut out_b = ArrayViewMut::new(
            Layout::try_new([n, n], [n_s, 1], 0).unwrap(),
            &mut expected[b * n * n..(b + 1) * n * n],
        );
        matmul(&lhs_b, &rhs_b, &mut out_b).unwrap();
    }

    // F-dense per-batch output: [4, 64, 64] exceeds PARALLEL_MIN_MATMUL_MACS.
    let mut f_backing = vec![0.0_f64; batch * n * n];
    let f_layout = Layout::try_new([batch, n, n], [mat_s, 1, n_s], 0).unwrap();
    let mut f_out = ArrayViewMut::try_new(f_layout, &mut f_backing).unwrap();
    batched_matmul(&lhs.view(), &rhs.view(), &mut f_out).unwrap();
    for b in 0..batch {
        for i in 0..n {
            for j in 0..n {
                let actual = f_backing[b * n * n + i + j * n];
                let want = expected[b * n * n + i * n + j];
                assert!(
                    (actual - want).abs() < 1e-10,
                    "f-dense ({b},{i},{j}): {actual} != {want}"
                );
            }
        }
    }

    // General-strided output: disjoint batches taking scratch + copy-back arm.
    let col_stride = (n + 1) * 2;
    let batch_stride = n * col_stride;
    let mut s_backing = vec![-77.0_f64; batch * batch_stride];
    let s_layout = Layout::try_new(
        [batch, n, n],
        [
            isize::try_from(batch_stride).unwrap(),
            2,
            isize::try_from(col_stride).unwrap(),
        ],
        0,
    )
    .unwrap();
    let mut s_out = ArrayViewMut::try_new(s_layout, &mut s_backing).unwrap();
    batched_matmul(&lhs.view(), &rhs.view(), &mut s_out).unwrap();
    for b in 0..batch {
        for i in 0..n {
            for j in 0..n {
                let actual = s_backing[b * batch_stride + i * 2 + j * col_stride];
                let want = expected[b * n * n + i * n + j];
                assert!(
                    (actual - want).abs() < 1e-10,
                    "strided ({b},{i},{j}): {actual} != {want}"
                );
            }
        }
    }
}
