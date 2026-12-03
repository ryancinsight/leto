use super::{CscMatrix, CscView, CsrMatrix, CsrView};
use leto::{Array2, ArrayView2, Result, SliceArg};

fn check_compression(view: &ArrayView2<'_, f64>) -> Result<()> {
    let [rows, cols] = view.shape();
    let csr = CsrMatrix::from_dense(view);
    let csc = CscMatrix::from_dense(view);
    let (values, indices, offsets) = csr.as_parts();
    CsrView::from_slices(values, indices, offsets, rows, cols)?;
    let (values, indices, offsets) = csc.as_parts();
    CscView::from_slices(values, indices, offsets, rows, cols)?;

    let dense_csr = csr.to_dense();
    let dense_csc = csc.to_dense();
    assert_eq!(dense_csr.shape(), [rows, cols]);
    assert_eq!(dense_csc.shape(), [rows, cols]);
    let mut nnz = 0;
    for i in 0..rows {
        for j in 0..cols {
            let expected = *view.get([i, j])?;
            nnz += usize::from(expected != 0.0);
            assert_eq!(dense_csr[[i, j]], expected, "CSR at ({i}, {j})");
            assert_eq!(dense_csc[[i, j]], expected, "CSC at ({i}, {j})");
        }
    }
    assert_eq!(csr.nnz(), nnz);
    assert_eq!(csc.nnz(), nnz);
    Ok(())
}

#[test]
fn dense_compression_uses_logical_indices_for_strided_views() -> Result<()> {
    let matrix = Array2::from_shape_vec(
        [4, 5],
        vec![
            0.0, 1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 0.0, 5.0, 6.0, 7.0, 0.0, 8.0, 0.0, 9.0, 0.0, 10.0,
            0.0, 11.0, 12.0,
        ],
    )?;
    let view = matrix.view();
    check_compression(&view)?;
    check_compression(&view.transpose([1, 0])?)?;
    let subview = view.slice(&[(1, 4, 1), (1, 5, 1)])?;
    check_compression(&subview)?;
    check_compression(&subview.slice_with(&[
        SliceArg::range(None, None, -1),
        SliceArg::range(None, None, -2),
    ])?)?;
    let row = view.slice(&[(1, 2, 1), (0, 5, 1)])?;
    check_compression(&row.broadcast([3, 5])?)?;
    check_compression(&row.broadcast([3, 5])?.transpose([1, 0])?)?;
    Ok(())
}

#[test]
fn dense_compression_preserves_empty_shapes() -> Result<()> {
    for shape in [[0, 0], [3, 0], [0, 5]] {
        let matrix = Array2::<f64>::from_shape_vec(shape, vec![])?;
        check_compression(&matrix.view())?;
    }
    Ok(())
}

#[test]
fn dense_compression_preserves_order_when_input_runs_cross_output_runs() -> Result<()> {
    let matrix = Array2::from_shape_fn([769, 1024], |[row, col]| {
        if row % 9 < 3 && (row + col * 11) % 23 == 0 {
            (row * 1024 + col + 1) as f64
        } else {
            0.0
        }
    });
    let view = matrix.view();
    let offset = view.slice(&[(1, 769, 1), (0, 1024, 1)])?;
    check_compression(&offset)?;
    check_compression(&offset.transpose([1, 0])?)?;
    Ok(())
}

#[test]
fn dense_compression_preserves_large_dense_and_zero_inputs() -> Result<()> {
    let dense = Array2::from_shape_fn([512, 1024], |[row, col]| {
        if (row + col) % 5 == 0 {
            -0.0
        } else {
            (row * 1024 + col + 1) as f64
        }
    });
    check_compression(&dense.view())?;
    check_compression(&dense.view().transpose([1, 0])?)?;
    let zero = Array2::from_elem([512, 1024], 0.0);
    let compressed = CscMatrix::from_dense(&zero.view());
    assert_eq!(compressed.col_ptr(), vec![0; 1025]);
    assert_eq!(compressed.nnz(), 0);
    Ok(())
}
