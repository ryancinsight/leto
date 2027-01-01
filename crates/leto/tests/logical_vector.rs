//! Array conversion owns the logical row-major sequence, even over a longer buffer.
#[cfg(feature = "mnemosyne-alloc")]
use leto::MnemosyneStorage;
use leto::{Array, Layout, VecStorage};

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .without_time()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

fn check<const N: usize>(layout: Layout<N>, expected: &[i32]) {
    let _case = tracing::info_span!("conversion", rank = N, ?layout).entered();
    let input = [-5, 13, -17, 41, 59, 73];
    let values = tracing::info_span!("arrange").in_scope(|| input.to_vec());
    let ptr = values.as_ptr();
    let result = tracing::info_span!("act").in_scope(|| {
        Array::new(layout, VecStorage::new(values))
            .expect("in bounds")
            .into_vec()
    });
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(result, expected);
        if layout.is_c_contiguous() {
            assert_eq!(result.as_ptr(), ptr);
        }
    });
    #[cfg(feature = "mnemosyne-alloc")]
    {
        let storage =
            tracing::info_span!("arrange").in_scope(|| MnemosyneStorage::from_slice(&input));
        let moved = tracing::info_span!("act")
            .in_scope(|| Array::new(layout, storage).expect("in bounds").into_vec());
        tracing::info_span!("assert").in_scope(|| {
            assert_eq!(moved, expected);
            if expected.is_empty() {
                assert_eq!(moved.capacity(), 0);
            }
        });
    }
}

#[test]
fn logical_layout_controls_both_transfers() {
    let _trace = trace();
    check(
        Layout::c_contiguous([2, 2]).expect("matrix"),
        &[-5, 13, -17, 41],
    );
    check(
        Layout::c_contiguous([2, 3]).expect("exact"),
        &[-5, 13, -17, 41, 59, 73],
    );
    check(Layout::c_contiguous([2, 0]).expect("empty"), &[]);
    check(Layout::c_contiguous([]).expect("scalar"), &[-5]);
    check(
        Layout::try_new([2, 1], [1, -3], 0).expect("singleton"),
        &[-5, 13],
    );
    check(Layout::try_new([2], [1], 2).expect("offset"), &[-17, 41]);
    check(
        Layout::try_new([3], [-2], 5).expect("reversed"),
        &[73, 41, 13],
    );
    check(
        Layout::try_new([2, 2], [0, 1], 1).expect("broadcast"),
        &[13, -17, 13, -17],
    );
}

#[cfg(feature = "mnemosyne-alloc")]
#[test]
fn reshape_preserves_logical_extent() {
    let _trace = trace();
    let array = tracing::info_span!("arrange").in_scope(|| {
        Array::new(
            Layout::c_contiguous([2, 2]).expect("matrix"),
            MnemosyneStorage::from_vec(vec![11, -19, 23, -29, 31, 37]),
        )
        .expect("long backing")
    });
    let values = tracing::info_span!("act")
        .in_scope(|| array.into_shape([4]).expect("same size").into_vec());
    tracing::info_span!("assert").in_scope(|| assert_eq!(values, [11, -19, 23, -29]));
}

#[cfg(all(feature = "mnemosyne-alloc", panic = "unwind"))]
#[test]
fn suffix_unwind_releases_each_element_once_without_cloning() {
    use std::{
        cell::Cell,
        panic::{catch_unwind, AssertUnwindSafe},
    };
    struct Item<'a>(&'a Cell<usize>, bool);
    impl Clone for Item<'_> {
        fn clone(&self) -> Self {
            panic!("contiguous transfer cloned an element")
        }
    }
    impl Drop for Item<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
            assert!(!self.1, "tail drop");
        }
    }
    let _trace = trace();
    for fail in [None, Some(2), Some(3), Some(4)] {
        let _case = tracing::info_span!("suffix", ?fail).entered();
        let counts = [const { Cell::new(0) }; 5];
        let array = tracing::info_span!("arrange").in_scope(|| {
            let items = counts
                .iter()
                .enumerate()
                .map(|(i, c)| Item(c, Some(i) == fail))
                .collect();
            Array::new(
                Layout::c_contiguous([2]).expect("prefix"),
                MnemosyneStorage::from_vec(items),
            )
            .expect("long backing")
        });
        let result = tracing::info_span!("act")
            .in_scope(|| catch_unwind(AssertUnwindSafe(|| array.into_vec())));
        tracing::info_span!("assert").in_scope(|| {
            assert_eq!(result.is_err(), fail.is_some());
            if let Ok(values) = result {
                assert_eq!(values.len(), 2);
                assert_eq!(counts.each_ref().map(Cell::get), [0, 0, 1, 1, 1]);
                drop(values);
            }
            assert_eq!(counts.each_ref().map(Cell::get), [1; 5]);
        });
    }
}

#[cfg(feature = "mnemosyne-alloc")]
#[test]
fn aligned_zero_sized_tail_has_distinct_drop_obligations() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static DROPS: AtomicUsize = AtomicUsize::new(0);
    #[derive(Clone)]
    #[repr(align(128))]
    struct Marker;
    impl Drop for Marker {
        fn drop(&mut self) {
            DROPS.fetch_add(1, Relaxed);
        }
    }
    let _trace = trace();
    let array = tracing::info_span!("arrange").in_scope(|| {
        Array::new(
            Layout::c_contiguous([2]).expect("prefix"),
            MnemosyneStorage::from_vec((0..5).map(|_| Marker).collect()),
        )
        .expect("long backing")
    });
    let values = tracing::info_span!("act").in_scope(|| array.into_vec());
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(values.len(), 2);
        assert_eq!(DROPS.load(Relaxed), 3);
        drop(values);
        assert_eq!(DROPS.load(Relaxed), 5);
    });
}
