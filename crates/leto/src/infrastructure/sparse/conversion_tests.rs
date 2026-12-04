use super::{
    convert::{coo_to_csr_with_duplicates, csc_to_coo_view, csr_to_coo_view},
    CooArray, CscArray, SparseStorage,
};

#[test]
fn coo_to_csc_preserves_shape_coordinates_and_sum_policy() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0081);
    let coo = CooArray::from_triplets(
        4,
        6,
        [
            (2, 1, 1e16_f64),
            (0, 3, 5.0),
            (2, 1, 1.0),
            (3, 4, 3.0),
            (2, 1, -1e16),
            (0, 3, -0.0),
            (3, 4, -3.0),
            (2, 1, 7.0),
            (1, 3, nan),
            (2, 5, -0.0),
        ],
    );
    let csc = coo.to_csc();
    assert_eq!((csc.nrows(), csc.ncols(), csc.nnz()), (4, 6, 3));
    assert_eq!(csc.get(2, 1), Some(7.0));
    assert_eq!(csc.get(0, 3), Some(5.0));
    assert_eq!(csc.get(1, 3).map(f64::to_bits), Some(nan.to_bits()));
    assert_eq!(csc.get(3, 4), None);
    assert_eq!(csc.get(2, 5), None);
    assert_eq!((csc.col_nnz(0), csc.col_nnz(3), csc.col_nnz(5)), (0, 2, 0));

    let last = coo_to_csr_with_duplicates(coo.clone(), false);
    assert_eq!(last.get(0, 3), None);
    assert_eq!(last.get(3, 4), Some(-3.0));

    let explicit = CscArray::from_coo(coo);
    assert_eq!(explicit.nnz(), 10);
    assert_eq!(explicit.col_nnz(1), 4);
    assert_eq!(explicit.col_nnz(5), 1);
}

#[test]
fn coo_conversions_preserve_empty_rectangular_shapes() {
    for (rows, cols) in [(0, 0), (0, 9), (4, 0)] {
        let coo = CooArray::<f64>::new(rows, cols);
        let csc = coo.to_csc();
        assert_eq!((csc.nrows(), csc.ncols(), csc.nnz()), (rows, cols, 0));
        let expanded = csc.to_coo();
        assert_eq!(
            (expanded.nrows(), expanded.ncols(), expanded.nnz()),
            (rows, cols, 0)
        );
    }
}

#[test]
fn compressed_to_coo_keeps_runs_duplicates_and_value_bits() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    let coo = CooArray::from_triplets(
        5,
        8,
        [(4, 1, -0.0), (1, 7, 11.0), (4, 1, nan), (2, 3, -4.0)],
    );
    let csr = coo.to_csr();
    let csc = CscArray::from_coo(coo);
    let pairs = [
        (
            csr.to_coo(),
            [(1, 7, 11.0), (2, 3, -4.0), (4, 1, -0.0), (4, 1, nan)],
        ),
        (
            csr_to_coo_view(&csr),
            [(1, 7, 11.0), (2, 3, -4.0), (4, 1, -0.0), (4, 1, nan)],
        ),
        (
            csc.to_coo(),
            [(4, 1, -0.0), (4, 1, nan), (2, 3, -4.0), (1, 7, 11.0)],
        ),
        (
            csc_to_coo_view(&csc),
            [(4, 1, -0.0), (4, 1, nan), (2, 3, -4.0), (1, 7, 11.0)],
        ),
    ];
    for (actual, expected) in pairs {
        assert_eq!((actual.nrows(), actual.ncols(), actual.nnz()), (5, 8, 4));
        assert_eq!(
            actual
                .entries()
                .map(|(row, col, value)| (row, col, value.to_bits()))
                .collect::<Vec<_>>(),
            expected.map(|(row, col, value)| (row, col, value.to_bits()))
        );
    }
}
