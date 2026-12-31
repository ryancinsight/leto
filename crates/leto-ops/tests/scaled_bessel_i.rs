//! Independent scaled modified-Bessel-I reference and support contracts.
use leto_ops::{
    bessel_i0e, bessel_i1e, ScaledBesselIError, ScaledBesselIPlan, ScaledBesselISupport,
};

#[test]
fn scaled_order_reference_values() {
    // Small arguments: 80-digit decimal power series (DLMF 10.25.2).
    // Larger arguments: independently integrate
    // exp(-2*t*sin(theta/2)^2)*cos(n*theta)/pi over [0,pi],
    // changing variables u=theta*sqrt(t) for broad distributions.
    // Do not impose relative accuracy on the negligible cutoff itself.
    for (t, central_order, n, expected) in [
        (0.5, 32, 0, 0.6450352704491501_f64),
        (0.5, 32, 1, 0.1564208031848717),
        (4.0, 32, 2, 0.11762650147276904),
        (4.0, 32, 32, 3.374104561032295e-28),
        (400.0, 257, 20, 0.0120960086979164),
        (720.0, 257, 26, 0.009296566507013354),
        (900.0, 257, 30, 0.008064943073464222),
        (4096.0, 257, 257, 0.0000019674864927462935),
        (1e6, 64, 1000, 0.00024197070435489395),
        (1048575.0, 16, 16, 0.00038954474810010126),
        (1048576.0, 16, 16, 0.000389544562395951),
        (1048577.0, 16, 16, 0.00038954437669206645),
        (1048575.0, 1024, 1024, 0.00023629951688369875),
        (1048576.0, 1024, 1024, 0.00023629951688380625),
        (1048577.0, 1024, 1024, 0.00023629951688380627),
        (1048576.0, 1025, 1025, 0.00023606875563690312),
        (1e8, 8192, 8192, 0.000028522331234434377),
        (1e100, 1024, 1024, 3.9894228040143264e-51),
        (f64::MAX, 257, 257, 2.9754474593159e-155),
    ] {
        let plan = ScaledBesselIPlan::new(t, central_order).expect("finite reference plan");
        let mut out = vec![f64::NAN; plan.coefficient_count()];
        plan.fill(&mut out).expect("exact output shape");
        let relative = (out[n] / expected - 1.0).abs();
        assert!(relative < 2e-13, "t={t}, n={n}, relative={relative:e}");
    }
}

#[test]
fn support_mass_and_scalar_anchors() {
    for (t, central_order, support, count) in [
        (0.0, 0, ScaledBesselISupport::NormalizedTail, 25),
        (720.0, 257, ScaledBesselISupport::NormalizedTail, 294),
        (1048575.0, 16, ScaledBesselISupport::NormalizedTail, 10265),
        (1048576.0, 16, ScaledBesselISupport::CentralPrefix, 17),
        (1048577.0, 16, ScaledBesselISupport::CentralPrefix, 17),
        (1048575.0, 1024, ScaledBesselISupport::NormalizedTail, 10265),
        (1048576.0, 1024, ScaledBesselISupport::CentralPrefix, 1025),
        (1048577.0, 1024, ScaledBesselISupport::CentralPrefix, 1025),
        (1048576.0, 1025, ScaledBesselISupport::NormalizedTail, 10265),
        (1e8, 0, ScaledBesselISupport::CentralPrefix, 1),
        (1e8, 8192, ScaledBesselISupport::CentralPrefix, 8193),
        (f64::MAX, 257, ScaledBesselISupport::CentralPrefix, 258),
    ] {
        let plan = ScaledBesselIPlan::new(t, central_order).expect("finite plan");
        assert_eq!(plan.support(), support);
        assert_eq!(plan.coefficient_count(), count);
        let mut out = vec![f64::NAN; count];
        plan.fill(&mut out).expect("exact output shape");
        assert!(out.iter().all(|x| x.is_finite() && *x >= 0.0));
        if let Some(n) = out.windows(2).position(|w| w[1] > w[0]) {
            assert_eq!(support, ScaledBesselISupport::NormalizedTail);
            // MGF exp(t(cosh(s)-1)); optimized two-sided Chernoff bound.
            let q = n as f64 / t;
            let bound = 2.0 * (t * q * q / (q.hypot(1.0) + 1.0) - n as f64 * q.asinh()).exp();
            let resolution = f64::EPSILON * out[0];
            assert!(bound <= resolution, "true tail at {n}, t={t}: {bound:e}");
            assert!(2.0 * out[n..].iter().sum::<f64>() <= resolution);
        }
        let mass = out[0] + 2.0 * out[1..].iter().sum::<f64>();
        match support {
            ScaledBesselISupport::CentralPrefix => {
                assert!(mass < 1.0);
                assert_eq!(out[0].to_bits(), bessel_i0e(t).to_bits());
                if count > 1 {
                    assert_eq!(out[1].to_bits(), bessel_i1e(t).to_bits());
                }
            }
            ScaledBesselISupport::NormalizedTail => {
                assert!((mass - 1.0).abs() < 2e-13);
                assert!((out[0] / bessel_i0e(t) - 1.0).abs() < 2e-13);
                if t == 0.0 {
                    assert_eq!(out[0], 1.0);
                    assert!(out[1..].iter().all(|value| *value == 0.0));
                } else {
                    assert!((out[1] / bessel_i1e(t) - 1.0).abs() < 2e-13);
                }
            }
        }
    }
}

#[test]
fn scalar_large_argument_regime_preserves_accuracy_and_sign() {
    for (t, i0, i1) in [
        (
            1048575.0,
            0.00038959230291971814_f64,
            0.0003895921171474101_f64,
        ),
        (1048576.0, 0.000389592117147543, 0.0003895919313755007),
        (1e8, 0.00003989422809001105, 0.000039894227890539916),
        (f64::MAX, 2.9754474593159e-155, 2.9754474593159e-155),
    ] {
        assert!((bessel_i0e(t) / i0 - 1.0).abs() < 5e-15);
        assert!((bessel_i1e(t) / i1 - 1.0).abs() < 5e-15);
        assert_eq!(bessel_i0e(-t), bessel_i0e(t));
        assert_eq!(bessel_i1e(-t), -bessel_i1e(t));
    }
}

#[test]
fn planning_rejects_invalid_input_and_never_touches_mismatched_storage() {
    for invalid in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY, -1.0] {
        assert!(matches!(
            ScaledBesselIPlan::new(invalid, 1),
            Err(ScaledBesselIError::InvalidArgument)
        ));
    }
    for t in [1e38, f64::MAX] {
        assert!(matches!(
            ScaledBesselIPlan::new(t, usize::MAX),
            Err(ScaledBesselIError::LengthOverflow)
        ));
    }
    let plan = ScaledBesselIPlan::new(1e8, 1).expect("finite two-order prefix");
    let mut wrong = [17.0; 3];
    assert!(matches!(
        plan.fill(&mut wrong),
        Err(ScaledBesselIError::OutputLength {
            expected: 2,
            actual: 3
        })
    ));
    assert_eq!(wrong, [17.0; 3]);
    assert!(plan.fill(&mut wrong[..1]).is_err());
    assert_eq!(wrong, [17.0; 3]);
    plan.fill(&mut wrong[..2]).expect("exact reusable prefix");
    assert_eq!(wrong[2], 17.0);
}
