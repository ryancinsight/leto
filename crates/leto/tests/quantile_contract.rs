#![expect(clippy::unwrap_used, reason = "test preconditions")]
use leto::application::reduction::{quantile_all, quantile_axis, Interpolation::*};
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
fn empty_outputs_still_validate_probability() {
    let _trace = trace();
    let a =
        info_span!("arrange").in_scope(|| Array2::<f64>::from_shape_vec([0, 5], vec![]).unwrap());
    for q in [f64::NAN, f64::NEG_INFINITY, -0.25, 1.0f64.next_up()] {
        let result = info_span!("act").in_scope(|| quantile_axis::<_, _, 2, 1>(&a, 1, q, Linear));
        info_span!("assert")
            .in_scope(|| assert!(matches!(result, Err(LetoError::StorageError { .. }))));
    }
    assert_eq!(
        quantile_axis::<_, _, 2, 1>(&a, 1, 0.5, Linear)
            .unwrap()
            .shape(),
        [0]
    );
}

#[test]
fn reject_broadcast_bytes_before_materializing() {
    let _trace = trace();
    let a = info_span!("arrange").in_scope(|| {
        Array2::new(
            Layout::try_new([1, isize::MAX as usize / size_of::<f64>() + 1], [0, 0], 0).unwrap(),
            VecStorage::new(vec![3f64]),
        )
        .unwrap()
    });
    let _act = info_span!("act").entered();
    let invalid = quantile_all(&a, -1., Lower);
    let all = quantile_all(&a, 0.5, Lower);
    let output = quantile_axis::<_, _, 2, 1>(&a, 0, 0.5, Lower);
    let lane = quantile_axis::<_, _, 2, 1>(&a, 1, 0.5, Lower);
    drop(_act);
    let _assert = info_span!("assert").entered();
    assert!(matches!(invalid, Err(LetoError::StorageError { .. })));
    assert!(matches!(all, Err(LetoError::Overflow { .. })));
    for result in [lane, output] {
        assert!(matches!(result, Err(LetoError::Overflow { .. })));
    }
}

#[test]
fn logical_order_survives_equal_signed_zeros() {
    let _trace = trace();
    let a = info_span!("arrange").in_scope(|| {
        Array2::new(
            Layout::try_new([2, 4], [0, -1], 3).unwrap(),
            VecStorage::new(vec![7f64, 0., -0., -3.]),
        )
        .unwrap()
    });
    let _act = info_span!("act").entered();
    let lo = quantile_axis::<_, _, 2, 1>(&a, 1, 0.5, Lower).unwrap();
    let hi = quantile_axis::<_, _, 2, 1>(&a, 1, 0.5, Higher).unwrap();
    let whole = quantile_all(&a, 0.5, Lower).unwrap();
    drop(_act);
    let _assert = info_span!("assert").entered();
    for i in 0..2 {
        assert_eq!(lo[[i]].to_bits(), (-0f64).to_bits());
        assert_eq!(hi[[i]].to_bits(), 0);
    }
    assert_eq!(whole.to_bits(), 0);
}

#[test]
fn finite_brackets_do_not_overflow() {
    let _trace = trace();
    let a = info_span!("arrange").in_scope(|| {
        Array2::from_shape_vec(
            [3, 2],
            vec![
                -f64::MAX,
                f64::MAX,
                f64::MAX,
                f64::MAX,
                0.,
                f64::from_bits(2),
            ],
        )
        .unwrap()
    });
    let _act = info_span!("act").entered();
    let mid = quantile_axis::<_, _, 2, 1>(&a, 1, 0.5, Midpoint).unwrap();
    let linear = quantile_axis::<_, _, 2, 1>(&a, 1, 0.25, Linear).unwrap();
    let first = quantile_axis::<_, _, 2, 1>(&a, 1, 0., Midpoint).unwrap();
    drop(_act);
    let _assert = info_span!("assert").entered();
    assert_eq!(mid.as_slice().unwrap(), &[0., f64::MAX, f64::from_bits(1)]);
    assert_eq!(linear.as_slice().unwrap(), &[-f64::MAX / 2., f64::MAX, 0.]);
    assert_eq!(first.as_slice().unwrap(), &[-f64::MAX, f64::MAX, 0.]);
}

#[test]
fn rounded_endpoint_cannot_escape_last_index() {
    let _trace = trace();
    let a = info_span!("arrange").in_scope(|| {
        Array2::from_shape_fn(
            [1, 16_777_220],
            |[_, i]| if i == 16_777_219 { 7f32 } else { -3. },
        )
    });
    let result = info_span!("act").in_scope(|| quantile_all(&a, 1., Higher));
    info_span!("assert").in_scope(|| assert_eq!(result.unwrap(), 7.));
}

#[test]
fn fractional_rank_precedes_rounding() {
    use eunomia::{FloatElement, F16};
    let _trace = trace();
    let a = info_span!("arrange")
        .in_scope(|| Array2::from_shape_fn([1, 2052], |[_, i]| F16::from_count(i.min(1027))));
    for (prob, method, expected) in [
        (0.5, Lower, 1025),
        (0.5, Higher, 1026),
        (0.5, Nearest, 1026),
        (0.49975586, Lower, 1024),
        (0.5004883, Higher, 1027),
    ] {
        let result = info_span!("act").in_scope(|| quantile_all(&a, F16::from_f32(prob), method));
        info_span!("assert").in_scope(|| assert_eq!(result.unwrap(), F16::from_count(expected)));
    }
}

#[test]
fn dyadic_ranks_match_integer_oracle() {
    use eunomia::{Bf16, Bf4, Bf8, FloatElement, F16, F32, F4, F64, F8};
    fn check<T: FloatElement>() {
        let _kind = info_span!("dyadic_rank", element = std::any::type_name::<T>()).entered();
        let a = info_span!("arrange").in_scope(|| {
            Array2::from_shape_fn([1, 2], |[_, j]| if j == 0 { T::ONE } else { T::ZERO })
        });
        for k in 0..=256 {
            let q = T::from_f64(f64::from(k) / 256.);
            let value = info_span!("act").in_scope(|| quantile_all(&a, q, Linear).unwrap());
            info_span!("assert").in_scope(|| assert_eq!(value, q));
        }
    }
    let _trace = trace();
    check::<F4>();
    check::<Bf4>();
    check::<F8>();
    check::<Bf8>();
    check::<F16>();
    check::<Bf16>();
    check::<F32>();
    check::<F64>();
    check::<f32>();
    check::<f64>();
}

#[test]
fn rank_neighbors_with_nontrivial_lane_lengths() {
    let _trace = trace();
    for n in [4usize, 6, 15, 33] {
        let a = info_span!("arrange")
            .in_scope(|| Array2::from_shape_fn([1, n], |[_, i]| (n - i - 1) as f64));
        for k in 0..=128 {
            let h = k * (n - 1);
            let lo = h / 128;
            let rem = h % 128;
            let hi = lo + usize::from(rem != 0);
            let nearest = lo + usize::from(rem > 64 || (rem == 64 && lo % 2 == 1));
            for (method, expected) in [
                (Linear, h as f64 / 128.),
                (Nearest, nearest as f64),
                (Lower, lo as f64),
                (Higher, hi as f64),
                (Midpoint, (lo + hi) as f64 / 2.),
            ] {
                let value = info_span!("act")
                    .in_scope(|| quantile_all(&a, k as f64 / 128., method).unwrap());
                info_span!("assert").in_scope(|| assert_eq!(value, expected));
            }
        }
    }
}

#[test]
fn adjacent_probabilities_straddle_the_tie() {
    let _trace = trace();
    let a =
        info_span!("arrange").in_scope(|| Array2::from_shape_vec([1, 2], vec![0f64, 1.]).unwrap());
    for q in [
        f64::from_bits(1),
        0.5f64.next_down(),
        0.5,
        0.5f64.next_up(),
        1f64.next_down(),
    ] {
        let (linear, nearest) = info_span!("act").in_scope(|| {
            (
                quantile_all(&a, q, Linear).unwrap(),
                quantile_all(&a, q, Nearest).unwrap(),
            )
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(linear.to_bits(), q.to_bits());
            assert_eq!(nearest, if q > 0.5 { 1. } else { 0. });
        });
    }
}

#[test]
fn tiny_exact_midpoint_preserves_both_components() {
    use eunomia::DoubleWord;
    let _trace = trace();
    for start in [0, (1 << 52) - 2, 1 << 52] {
        let a = info_span!("arrange").in_scope(|| {
            Array2::from_shape_fn([1, 2], |[_, i]| {
                DoubleWord::from_f64(f64::from_bits(start + 1 + 2 * i as u64))
            })
        });
        let values = info_span!("act").in_scope(|| {
            [Midpoint, Linear].map(|m| quantile_all(&a, DoubleWord::from_f64(0.5), m).unwrap())
        });
        info_span!("assert")
            .in_scope(|| assert_eq!(values, [DoubleWord::from_f64(f64::from_bits(start + 2)); 2]));
    }
}

#[test]
fn interpolated_zero_signs_follow_the_declared_formulas() {
    let _trace = trace();
    for l in [-0f64, 0.] {
        for h in [-0f64, 0.] {
            let a = info_span!("arrange")
                .in_scope(|| Array2::from_shape_vec([1, 2], vec![l, h]).unwrap());
            for q in [0.25, 0.5, 0.75] {
                let actual = info_span!("act").in_scope(|| {
                    [Midpoint, Linear].map(|m| quantile_all(&a, q, m).unwrap().to_bits())
                });
                info_span!("assert").in_scope(|| {
                    assert_eq!(
                        actual,
                        [((l + h) / 2.).to_bits(), (l + q * (h - l)).to_bits()]
                    )
                });
            }
        }
    }
}
