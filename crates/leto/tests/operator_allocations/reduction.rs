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
