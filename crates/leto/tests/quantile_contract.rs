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

#[test]
fn double_word_linear_quarters_round_the_total_on_both_axes() {
    use eunomia::DoubleWord as D;
    let _trace = trace();
    // For a two-element lane the exact position in minimum binary64
    // quanta is ((4-k)*lo + k*hi)/4. Integer ties go to the even tick.
    let tick = |n: i64| D::from_f64(f64::from_bits(n.unsigned_abs()).copysign(n as f64));
    for start in [0, (1_i64 << 52) - 4, 1_i64 << 52] {
        for (a, b) in [(1, 3), (1, 4), (2, 6), (3, 7), (1, 7)] {
            for (l, h) in [
                (start + a, start + b),
                (-start - b, -start - a),
                (-start - a, start + b),
            ] {
                let array = info_span!("arrange").in_scope(|| {
                    Array2::from_shape_vec([2, 2], vec![tick(h), tick(l), tick(l), tick(h)])
                        .unwrap()
                });
                for k in [1, 3] {
                    let num = (4 - k) * l + k * h;
                    let floor = num.div_euclid(4);
                    let rem = num.rem_euclid(4);
                    let even = floor + i64::from(rem > 2 || rem == 2 && floor % 2 != 0);
                    let want = if even == 0 && num < 0 {
                        D::from_f64(-0.0)
                    } else {
                        tick(even)
                    };
                    let q = D::from_f64(k as f64 / 4.);
                    let _act = info_span!("act").entered();
                    let two = Array2::from_shape_vec([1, 2], vec![tick(h), tick(l)]).unwrap();
                    let whole = quantile_all(&two, q, Linear).unwrap();
                    let axes = [0, 1]
                        .map(|axis| quantile_axis::<_, _, 2, 1>(&array, axis, q, Linear).unwrap());
                    drop(_act);
                    let _assert = info_span!("assert").entered();
                    for value in [
                        whole,
                        axes[0][[0]],
                        axes[0][[1]],
                        axes[1][[0]],
                        axes[1][[1]],
                    ] {
                        assert_eq!(
                            (value.hi.to_bits(), value.lo.to_bits()),
                            (want.hi.to_bits(), 0),
                            "{l} {h} {k}/4"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn double_word_midpoint_retains_the_bit_above_a_head_tie() {
    use eunomia::DoubleWord as D;
    let _trace = trace();
    let hi = 0.5_f64.next_up();
    let lane = info_span!("arrange").in_scope(|| {
        Array2::from_shape_vec(
            [1, 2],
            vec![D::from_f64(0.5), D::from_raw(hi, 2f64.powi(-106))],
        )
        .unwrap()
    });
    // Exact midpoint is 1/2 + 2^-54 + 2^-107. The upper head wins,
    // leaving exactly -2^-54 + 2^-107 as the correction.
    for method in [Midpoint, Linear] {
        let value =
            info_span!("act").in_scope(|| quantile_all(&lane, D::from_f64(0.5), method).unwrap());
        info_span!("assert")
            .in_scope(|| assert_eq!(value, D::from_raw(hi, (-2f64.powi(-54)).next_up())));
    }
}

#[test]
fn double_word_sparse_weight_survives_rank_reconstruction() {
    use eunomia::DoubleWord as D;
    let _trace = trace();
    for last in [1_u32, 3, 7] {
        let lane = info_span!("arrange").in_scope(|| {
            Array2::from_shape_fn([1, last as usize + 1], |[_, i]| D::from_f64(i as f64))
        });
        for tiny in [2f64.powi(-200), f64::from_bits(1)] {
            for tail in [-tiny, tiny] {
                let q = D::from_raw(0.5, tail);
                let value = info_span!("act").in_scope(|| quantile_all(&lane, q, Linear).unwrap());
                let scale = f64::from(last);
                info_span!("assert").in_scope(|| {
                    assert_eq!(value, D::from_raw(scale * 0.5, scale * tail));
                });
            }
        }
    }
}

#[test]
fn double_word_infinite_brackets_preserve_classification() {
    use eunomia::{DoubleWord as D, NumericElement};
    let _trace = trace();
    let inf = D::INFINITY;
    for (lo, hi, expected) in [
        (D::ZERO, inf, inf),
        (-inf, D::ONE, -inf),
        (inf, inf, inf),
        (-inf, -inf, -inf),
        (-inf, inf, D::NAN),
    ] {
        let a = info_span!("arrange")
            .in_scope(|| Array2::from_shape_vec([1, 2], vec![lo, hi]).unwrap());
        for method in [Midpoint, Linear] {
            let got =
                info_span!("act").in_scope(|| quantile_all(&a, D::from_f64(0.25), method).unwrap());
            info_span!("assert").in_scope(|| {
                if expected.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got, expected);
                }
            });
        }
    }
}

#[test]
fn double_word_probability_is_validated_as_one_number() {
    use eunomia::DoubleWord as D;
    let _trace = trace();
    let first = D::from_f64(2.);
    let last = D::from_f64(7.);
    let lane = info_span!("arrange")
        .in_scope(|| Array2::from_shape_vec([1, 2], vec![first, last]).unwrap());
    for (q, expected) in [
        (D::from_raw(0.5, 0.5), Some(last)),
        (D::from_raw(1f64.next_down(), 2f64.powi(-53)), Some(last)),
        (D::from_raw(1f64.next_up(), -2f64.powi(-52)), Some(last)),
        (D::from_raw(0.25, -0.25), Some(first)),
        (D::from_raw(0.75, 0.75), None),
        (D::from_raw(0.25, -0.5), None),
    ] {
        let (whole, axis) = info_span!("act").in_scope(|| {
            (
                quantile_all(&lane, q, Lower),
                quantile_axis::<_, _, 2, 1>(&lane, 1, q, Lower),
            )
        });
        info_span!("assert").in_scope(|| {
            if let Some(want) = expected {
                assert_eq!(whole.unwrap(), want);
                assert_eq!(axis.unwrap()[[0]], want);
            } else {
                assert!(matches!(whole, Err(LetoError::StorageError { .. })));
                assert!(matches!(axis, Err(LetoError::StorageError { .. })));
            }
        });
    }
}
