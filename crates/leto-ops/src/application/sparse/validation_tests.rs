use super::{CscMatrix, CscView, CsrMatrix, CsrView};
use leto::{LetoError, Result};

fn check_rejections(
    values: &[f64],
    indices: &[usize],
    offsets: &[usize],
    [major, minor]: [usize; 2],
    csr_reason: &str,
    csc_reason: &str,
) {
    let csr = LetoError::StorageError {
        reason: format!("invalid CSR: {csr_reason}"),
    };
    let csc = LetoError::StorageError {
        reason: format!("invalid CSC: {csc_reason}"),
    };
    assert_eq!(
        CsrMatrix::from_parts(
            values.to_vec(),
            indices.to_vec(),
            offsets.to_vec(),
            major,
            minor
        ),
        Err(csr.clone())
    );
    assert_eq!(
        CsrView::from_slices(values, indices, offsets, major, minor),
        Err(csr)
    );
    assert_eq!(
        CscMatrix::from_parts(
            values.to_vec(),
            indices.to_vec(),
            offsets.to_vec(),
            minor,
            major
        ),
        Err(csc.clone())
    );
    assert_eq!(
        CscView::from_slices(values, indices, offsets, minor, major),
        Err(csc)
    );
}

#[test]
fn raw_validation_preserves_errors_and_precedence_for_owned_and_borrowed_formats() {
    check_rejections(
        &[],
        &[],
        &[],
        [usize::MAX, 1],
        "nrows + 1 overflows usize",
        "ncols + 1 overflows usize",
    );
    check_rejections(
        &[1.0],
        &[],
        &[0],
        [1, 3],
        "row_ptr length must be nrows + 1",
        "col_ptr length must be ncols + 1",
    );
    check_rejections(
        &[1.0],
        &[],
        &[1, 1],
        [1, 3],
        "col_indices and values lengths differ",
        "row_indices and values lengths differ",
    );
    for offsets in [[1, 1], [0, 2]] {
        check_rejections(
            &[1.0],
            &[3],
            &offsets,
            [1, 3],
            "row_ptr must start at 0 and end at nnz",
            "col_ptr must start at 0 and end at nnz",
        );
    }
    check_rejections(
        &[1.0; 3],
        &[3, 1, 0],
        &[0, 2, 1, 3],
        [3, 3],
        "row_ptr must be non-decreasing",
        "col_ptr must be non-decreasing",
    );
    check_rejections(
        &[1.0],
        &[0],
        &[0, usize::MAX, 1],
        [2, 1],
        "row_ptr must be non-decreasing",
        "col_ptr must be non-decreasing",
    );
    for (indices, offsets) in [([3, 1, 0], [0, 2, 3]), ([1, 0, 3], [0, 2, 3])] {
        check_rejections(
            &[1.0; 3],
            &indices,
            &offsets,
            [2, 3],
            "column index out of range",
            "row index out of range",
        );
    }
    for indices in [[1, 0], [1, 1]] {
        check_rejections(
            &[1.0; 2],
            &indices,
            &[0, 2],
            [1, 3],
            "column indices in each row must be strictly increasing",
            "row indices in each column must be strictly increasing",
        );
    }
}

#[test]
fn raw_validation_accepts_empty_runs_and_extreme_minor_extent() -> Result<()> {
    for (major, minor, offsets, indices) in [
        (0, 0, &[0][..], &[][..]),
        (0, usize::MAX, &[0][..], &[][..]),
        (2, 0, &[0, 0, 0][..], &[][..]),
        (
            4,
            usize::MAX,
            &[0, 0, 2, 2, 3][..],
            &[0, usize::MAX - 1, 2][..],
        ),
    ] {
        let storage = [1.0, -0.0, 3.0];
        let values = &storage[..indices.len()];
        let csr = CsrView::from_slices(values, indices, offsets, major, minor)?;
        let csc = CscView::from_slices(values, indices, offsets, minor, major)?;
        for (view_values, view_indices, view_offsets) in [csr.as_parts(), csc.as_parts()] {
            assert_eq!(view_values.as_ptr(), values.as_ptr());
            assert_eq!(view_indices.as_ptr(), indices.as_ptr());
            assert_eq!(view_offsets.as_ptr(), offsets.as_ptr());
        }
        let owned_csr = CsrMatrix::from_parts(
            values.to_vec(),
            indices.to_vec(),
            offsets.to_vec(),
            major,
            minor,
        )?;
        let owned_csc = CscMatrix::from_parts(
            values.to_vec(),
            indices.to_vec(),
            offsets.to_vec(),
            minor,
            major,
        )?;
        assert_eq!(owned_csr.as_view(), csr);
        assert_eq!(owned_csc.as_view(), csc);
    }
    Ok(())
}
