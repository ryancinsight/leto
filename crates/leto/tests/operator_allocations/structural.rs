use super::allocations_during;
use leto::{concat, stack, Array2, Storage};
use tracing::info_span;

#[test]
fn only_the_final_buffer_allocates() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let (left, right, col, empty) = info_span!("arrange").in_scope(|| {
        (
            Array2::from_shape_vec([3, 2], vec![1, 4, 2, 5, 3, 6]).unwrap(),
            Array2::from_shape_vec([2, 3], vec![7, 8, 9, 10, 11, 12]).unwrap(),
            Array2::from_shape_vec([2, 1], vec![13, 14]).unwrap(),
            Array2::<i32>::zeros([2, 0]),
        )
    });
    let a = left.view().transpose([1, 0]).unwrap();
    let b = right.view();
    let c = col.view().broadcast([2, 3]).unwrap();
    let (joined, j) = info_span!("act", operation = "concat")
        .in_scope(|| allocations_during(|| concat(&[a, empty.view(), col.view(), b], 1).unwrap()));
    let (layers, s) = info_span!("act", operation = "stack")
        .in_scope(|| allocations_during(|| stack::<_, 2, 3>(&[a, b, c], 2).unwrap()));
    let (none, e) = info_span!("act", operation = "empty")
        .in_scope(|| allocations_during(|| stack::<_, 2, 3>(&[empty.view()], 0).unwrap()));
    info_span!("assert").in_scope(|| {
        assert_eq!(joined.shape(), [2, 7]);
        assert_eq!(
            joined.storage().as_slice(),
            &[1, 2, 3, 13, 7, 8, 9, 4, 5, 6, 14, 10, 11, 12]
        );
        assert_eq!(layers.shape(), [2, 3, 3]);
        assert_eq!(
            layers.storage().as_slice(),
            &[1, 7, 13, 2, 8, 13, 3, 9, 13, 4, 10, 14, 5, 11, 14, 6, 12, 14]
        );
        assert_eq!(none.shape(), [1, 2, 0]);
        assert_eq!([j, s, e], [1, 1, 0]);
    });
}

#[test]
fn borrowed_outputs_stream_blocks_without_tables() {
    use leto::{concat_into, stack_into, Array3, SliceArg};
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let (a, b, mut dense, mut strided, mut stacked) = info_span!("arrange").in_scope(|| {
        (
            Array2::from_shape_vec([2, 2], vec![1, 2, 3, 4]).unwrap(),
            Array2::from_shape_vec([2, 2], vec![5, 6, 7, 8]).unwrap(),
            Array2::zeros([2, 4]),
            Array2::zeros([4, 2]),
            Array3::zeros([2, 2, 2]),
        )
    });
    let reversed = a
        .view()
        .slice_with::<2>(&[SliceArg::All, SliceArg::All.step(-1)])
        .unwrap();
    let ((), j) = info_span!("act", operation = "dense").in_scope(|| {
        allocations_during(|| concat_into(&[a.view(), b.view()], 1, &mut dense.view_mut()).unwrap())
    });
    let ((), t) = info_span!("act", operation = "strided").in_scope(|| {
        allocations_during(|| {
            concat_into(
                &[reversed, b.view()],
                1,
                &mut strided.view_mut().transpose_mut([1, 0]).unwrap(),
            )
            .unwrap()
        })
    });
    let ((), s) = info_span!("act", operation = "stack").in_scope(|| {
        allocations_during(|| {
            stack_into(&[b.view(), a.view()], 1, &mut stacked.view_mut()).unwrap()
        })
    });
    info_span!("assert").in_scope(|| {
        assert_eq!(dense.storage().as_slice(), &[1, 2, 5, 6, 3, 4, 7, 8]);
        assert_eq!(strided.storage().as_slice(), &[2, 4, 1, 3, 5, 7, 6, 8]);
        assert_eq!(stacked.storage().as_slice(), &[5, 6, 1, 2, 7, 8, 3, 4]);
        assert_eq!([j, t, s], [0; 3]);
    });
}

#[test]
fn short_source_cannot_partially_write_the_destination() {
    use leto::{concat_into, stack_into, Array3, ArrayView, Layout, LetoError};
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let (layout, mut joined, mut stacked) = info_span!("arrange").in_scope(|| {
        (
            Layout::c_contiguous([1, 2]).unwrap(),
            Array2::from_shape_vec([1, 4], vec![7, 9, 11, 13]).unwrap(),
            Array3::from_shape_vec([1, 2, 2], vec![17, 19, 23, 29]).unwrap(),
        )
    });
    let inputs = [
        ArrayView::new(layout, &[1, 2]),
        ArrayView::new(layout, &[3]),
    ];
    let (j, s) = info_span!("act").in_scope(|| {
        (
            concat_into(&inputs, 1, &mut joined.view_mut()),
            stack_into(&inputs, 2, &mut stacked.view_mut()),
        )
    });
    info_span!("assert").in_scope(|| {
        assert!(matches!(j, Err(LetoError::StorageError { .. })));
        assert!(matches!(s, Err(LetoError::StorageError { .. })));
        assert_eq!(joined.storage().as_slice(), &[7, 9, 11, 13]);
        assert_eq!(stacked.storage().as_slice(), &[17, 19, 23, 29]);
        assert!(matches!(
            concat(&inputs, 1),
            Err(LetoError::StorageError { .. })
        ));
        assert!(matches!(
            stack::<_, 2, 3>(&inputs, 2),
            Err(LetoError::StorageError { .. })
        ));
    });
}

#[test]
fn broadcast_extent_fits_but_owned_byte_count_overflows() {
    use leto::{ArrayView, Layout, LetoError};
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let v = info_span!("arrange").in_scope(|| {
        let layout = Layout::try_new([isize::MAX as usize], [0], 0).unwrap();
        ArrayView::try_new(layout, &[17u16]).unwrap()
    });
    let (joined, stacked) =
        info_span!("act").in_scope(|| (concat(&[v], 0), stack::<_, 1, 2>(&[v], 0)));
    info_span!("assert").in_scope(|| {
        assert!(matches!(joined, Err(LetoError::Overflow { .. })));
        assert!(matches!(stacked, Err(LetoError::Overflow { .. })));
    });
}
