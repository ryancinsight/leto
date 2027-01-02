//! Public axis reductions on strided and broadcast storage.
use super::allocations_during;
use leto::application::reduction::{mean_axis, std_axis, sum_axis, var_axis};
use leto::{Array2, Layout, LetoError, VecStorage};
use tracing::info_span;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

#[test]
fn one_output_for_sum_and_mean() {
    let _trace = trace();
    let arr = info_span!("arrange").in_scope(|| {
        Array2::new(
            Layout::try_new([2, 3], [-4, 1], 5).unwrap(),
            VecStorage::new(vec![17., -3., 5., 16., 71., 1., 9., 2., 29.]),
        )
        .unwrap()
    });
    let act = info_span!("act").entered();
    let (sum, sum_allocs) = allocations_during(|| sum_axis::<_, _, 2, 1>(&arr, 0).unwrap());
    let (mean, allocs) = allocations_during(|| mean_axis::<_, _, 2, 1>(&arr, 0).unwrap());
    let (other, row_allocs) = allocations_during(|| mean_axis::<_, _, 2, 1>(&arr, 1).unwrap());
    let (var, var_allocs) = allocations_during(|| var_axis::<_, _, 2, 1>(&arr, 0, 0.).unwrap());
    let (std, std_allocs) = allocations_during(|| std_axis::<_, _, 2, 1>(&arr, 0, 0.).unwrap());
    drop(act);
    let _assert = info_span!("assert").entered();
    assert_eq!(sum.as_slice().unwrap(), &[-2., 14., 18.]);
    assert_eq!(sum_allocs, 1);
    assert_eq!(mean.as_slice().unwrap(), &[-1., 7., 9.]);
    assert_eq!(other.as_slice().unwrap(), &[4., 6.]);
    assert_eq!(var.as_slice().unwrap(), &[4., 4., 49.]);
    assert_eq!(std.as_slice().unwrap(), &[2., 2., 7.]);
    assert!(arr.iter().copied().eq([1., 9., 2., -3., 5., 16.]));
    assert_eq!((allocs, row_allocs, var_allocs, std_allocs), (1, 1, 2, 2));
}

#[test]
fn reject_axis_bytes_before_materialization() {
    let _trace = trace();
    let arr = info_span!("arrange").in_scope(|| {
        Array2::new(
            Layout::try_new([1, isize::MAX as usize / size_of::<f64>() + 1], [0, 0], 0).unwrap(),
            VecStorage::new(vec![7_f64]),
        )
        .unwrap()
    });
    let act = info_span!("act").entered();
    let sum = sum_axis::<_, _, 2, 1>(&arr, 0);
    let mean = mean_axis::<_, _, 2, 1>(&arr, 0);
    let variance = var_axis::<_, _, 2, 1>(&arr, 0, 0.);
    drop(act);
    let _assert = info_span!("assert").entered();
    for result in [sum, mean, variance] {
        assert!(matches!(result, Err(LetoError::Overflow { .. })));
    }
}

#[test]
fn empty_complement_needs_no_storage() {
    let _trace = trace();
    let arr = info_span!("arrange").in_scope(|| Array2::<f64>::zeros([3, 0]));
    let (out, count) = info_span!("act")
        .in_scope(|| allocations_during(|| mean_axis::<_, _, 2, 1>(&arr, 0).unwrap()));
    let _assert = info_span!("assert").entered();
    assert_eq!(out.shape(), [0]);
    assert_eq!(count, 0);
    assert!(mean_axis::<_, _, 2, 1>(&arr, 1).is_err());
}

#[test]
fn extrema_keep_first_ties_in_logical_order() {
    use leto::application::reduction::{argmax, argmin, max_axis, min_axis};
    let _trace = trace();
    let a = info_span!("arrange").in_scope(|| {
        Array2::new(
            Layout::try_new([2, 4], [5, -1], 4).unwrap(),
            VecStorage::new(vec![71, 9, -1, -1, 9, 17, -7, 6, 6, 0]),
        )
        .unwrap()
    });
    let act = info_span!("act").entered();
    let (lo, c1) = allocations_during(|| min_axis::<_, _, 2, 1>(&a, 1).unwrap());
    let (hi, c2) = allocations_during(|| max_axis::<_, _, 2, 1>(&a, 1).unwrap());
    let (imin, c3) = allocations_during(|| argmin::<_, _, 2, 1>(&a, 1).unwrap());
    let (imax, c4) = allocations_during(|| argmax::<_, _, 2, 1>(&a, 1).unwrap());
    let cross = argmin::<_, _, 2, 1>(&a, 0).unwrap();
    drop(act);
    let _assert = info_span!("assert").entered();
    assert_eq!(lo.as_slice().unwrap(), &[-1, -7]);
    assert_eq!(hi.as_slice().unwrap(), &[9, 6]);
    assert_eq!(imin.as_slice().unwrap(), &[1, 3]);
    assert_eq!(imax.as_slice().unwrap(), &[0, 1]);
    assert_eq!(cross.as_slice().unwrap(), &[1, 0, 0, 1]);
    assert_eq!((c1, c2, c3, c4), (1, 1, 1, 1));
}

#[test]
fn extrema_reject_unrepresentable_output() {
    use leto::application::reduction::{argmax, argmin, max_axis, min_axis};
    let _trace = trace();
    let a = info_span!("arrange").in_scope(|| {
        Array2::new(
            Layout::try_new([1, isize::MAX as usize], [0, 0], 0).unwrap(),
            VecStorage::new(vec![71usize]),
        )
        .unwrap()
    });
    let results = info_span!("act").in_scope(|| {
        [
            min_axis::<_, _, 2, 1>(&a, 0),
            max_axis::<_, _, 2, 1>(&a, 0),
            argmin::<_, _, 2, 1>(&a, 0),
            argmax::<_, _, 2, 1>(&a, 0),
        ]
    });
    let _assert = info_span!("assert").entered();
    for result in results {
        assert!(matches!(result, Err(LetoError::Overflow { .. })));
    }
}

#[test]
fn extrema_preserve_tiles_and_partial_order() {
    use leto::application::reduction::{argmax, argmin, max_axis, min_axis};
    use leto::Array3;
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    // Two slabs, each with a complete tile and three trailing columns.
    let a = Array3::from_shape_fn([2, 3, 2051], |[i, j, k]| (i + j + k) % 3);
    let large = Array2::from_shape_vec([2, 2], vec![17i128, -9, -3, 7]).unwrap();
    let partial = Array2::from_shape_vec([2, 2], vec![f64::NAN, 7., -1., f64::NAN]).unwrap();
    let small = Array2::new(
        Layout::try_new([1, isize::MAX as usize / size_of::<usize>() + 1], [0, 0], 0).unwrap(),
        VecStorage::new(vec![9u8]),
    )
    .unwrap();
    drop(arrange);
    let act = info_span!("act").entered();
    let (lo, count) = allocations_during(|| argmin::<_, _, 3, 2>(&a, 1).unwrap());
    let hi = argmax::<_, _, 3, 2>(&a, 1).unwrap();
    let values = min_axis::<_, _, 3, 2>(&a, 1).unwrap();
    let last = argmin::<_, _, 2, 1>(&large, 1).unwrap();
    let invalid = argmax::<_, _, 2, 1>(&large, 2);
    let wide = argmax::<_, _, 2, 1>(&large, 0).unwrap();
    let unordered = max_axis::<_, _, 2, 1>(&partial, 0).unwrap();
    let too_many = argmin::<_, _, 2, 1>(&small, 0);
    drop(act);
    let _assert = info_span!("assert").entered();
    assert_eq!(count, 1);
    assert_eq!(lo.shape(), [2, 2051]);
    for i in 0..2 {
        for k in 0..2051 {
            assert_eq!(lo[[i, k]], (3 - (i + k) % 3) % 3);
            assert_eq!(hi[[i, k]], 2 - (i + k) % 3);
            assert_eq!(values[[i, k]], 0);
        }
    }
    assert_eq!(last.as_slice().unwrap(), &[1, 0]);
    assert!(invalid.is_err());
    assert_eq!(wide.as_slice().unwrap(), &[0, 1]);
    assert!(unordered[[0]].is_nan());
    assert_eq!(unordered[[1]], 7.);
    assert!(matches!(too_many, Err(LetoError::Overflow { .. })));
}
