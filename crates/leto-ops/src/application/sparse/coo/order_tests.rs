use super::CooMatrix;

#[test]
fn accumulates_in_insertion_order_in_both_formats() {
    for (rows, cols) in [(7, 13), (13, 17)] {
        let mut coo = CooMatrix::new(rows, cols);
        for value in [1e16_f64, 1.0, -1e16, 7.0] {
            for i in 0..rows * cols {
                let linear = i * 37 % (rows * cols);
                let (row, col) = (linear / cols, linear % cols);
                if row > 0 && col + 1 < cols {
                    coo.push(row, col, value);
                }
            }
        }
        let csr = coo.to_csr();
        let csc = coo.to_csc();
        let dense = coo.to_dense();
        assert_eq!(csr.shape(), (rows, cols));
        assert_eq!(csc.shape(), (rows, cols));
        assert_eq!(csr.nnz(), (rows - 1) * (cols - 1));
        assert_eq!(csc.nnz(), csr.nnz());
        assert!(csr.values().iter().all(|&value| value == 7.0));
        assert!(csc.values().iter().all(|&value| value == 7.0));
        assert_eq!(csr.to_dense(), dense);
        assert_eq!(csc.to_dense(), dense);
        assert_eq!(csr.row_ptr()[1], 0);
        assert_eq!(csc.col_ptr()[cols - 1], csc.nnz());
    }
}

#[test]
fn ordered_conversion_drops_zero_sums_and_keeps_single_nan_payload() {
    let payload = 0x7ff8_0000_0000_008b;
    let mut coo = CooMatrix::new(4, 7);
    for (row, col, value) in [
        (0, 2, -0.0),
        (0, 2, 0.0),
        (1, 4, 1e16_f64),
        (1, 4, -1e16),
        (1, 4, 3.0),
        (2, 4, f64::from_bits(payload)),
        (3, 5, 4.0),
        (3, 5, -4.0),
    ] {
        coo.push(row, col, value);
    }
    let csr = coo.to_csr();
    let csc = coo.to_csc();
    assert_eq!(csr.shape(), (4, 7));
    assert_eq!(csc.shape(), (4, 7));
    for (values, minors, offsets) in [csr.as_parts(), csc.as_parts()] {
        assert_eq!(values.len(), 2);
        assert_eq!(values[0], 3.0);
        assert_eq!(values[1].to_bits(), payload);
        assert_eq!(minors.len(), 2);
        assert_eq!(offsets.last(), Some(&2));
    }
    assert_eq!(csr.col_indices(), &[4, 4]);
    assert_eq!(csr.row_ptr(), &[0, 0, 1, 2, 2]);
    assert_eq!(csc.row_indices(), &[1, 2]);
    assert_eq!(csc.col_ptr(), &[0, 0, 0, 0, 0, 2, 2, 2]);
}

#[test]
fn empty_coo_preserves_zero_axes() {
    for (rows, cols) in [(0, 0), (0, 7), (4, 0), (3, 8)] {
        let empty = CooMatrix::<f64>::new(rows, cols);
        let csr = empty.to_csr();
        let csc = empty.to_csc();
        assert_eq!(csr.shape(), (rows, cols));
        assert_eq!(csc.shape(), (rows, cols));
        assert_eq!(csr.row_ptr(), vec![0; rows + 1]);
        assert_eq!(csc.col_ptr(), vec![0; cols + 1]);
        assert_eq!((csr.nnz(), csc.nnz()), (0, 0));
    }
}
