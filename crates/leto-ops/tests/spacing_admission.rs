//! Admission and scalar preservation at the physical spacing boundary.
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use leto::LetoError;
use leto_ops::{
    staggered_first_derivative_coefficients, FiniteDifference3D,
    FiniteDifference3DScheme as Scheme, InverseSpacing3, Spacing3, StaggeredLeapfrog3D, YeeCurl,
};
use tracing::info_span;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

const SCHEMES: [Scheme; 5] = [
    Scheme::CentralSecondOrder,
    Scheme::CentralFourthOrder,
    Scheme::CentralSixthOrder,
    Scheme::StaggeredForward,
    Scheme::StaggeredBackward,
];

#[test]
fn every_scheme_checks_each_length_and_retains_si_values() {
    let _trace = trace();
    let valid = info_span!("arrange").in_scope(|| {
        Spacing3::new(
            Length::from_unit::<Millimeter>(250.0_f64),
            Length::from_base(2.0),
            Length::from_unit::<Millimeter>(500.0),
        )
    });
    for scheme in SCHEMES {
        let _case = info_span!("scheme", ?scheme).entered();
        let op = info_span!("act")
            .in_scope(|| FiniteDifference3D::new(scheme, valid))
            .expect("valid SI lengths");
        info_span!("assert").in_scope(|| assert_eq!(op.spacing().metres(), [0.25, 2.0, 0.5]));
        for axis in 0..3 {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, -0.0, 0.0] {
                let mut lengths = valid.metres();
                lengths[axis] = bad;
                let got = info_span!("act", axis, bad).in_scope(|| {
                    FiniteDifference3D::new(scheme, Spacing3::from_metres_array(lengths))
                });
                info_span!("assert").in_scope(|| {
                    assert!(
                        matches!(got, Err(LetoError::InvalidInput(_))),
                        "{scheme:?} {axis} {bad}"
                    )
                });
            }
        }
    }
}

#[test]
fn finite_lengths_keep_their_bits_without_a_reciprocal_round_trip() {
    let _trace = trace();
    let values = info_span!("arrange").in_scope(|| [f64::from_bits(1), 49.0, f64::MAX]);
    for scheme in SCHEMES {
        let op = info_span!("act", ?scheme)
            .in_scope(|| FiniteDifference3D::new(scheme, Spacing3::from_metres_array(values)))
            .expect("positive finite lengths");
        info_span!("assert").in_scope(|| {
            assert_eq!(
                op.spacing().metres().map(f64::to_bits),
                values.map(f64::to_bits)
            )
        });
    }
}

#[test]
fn shared_predicate_preserves_leapfrog_and_yee_rejection() {
    let _trace = trace();
    let taps = info_span!("arrange")
        .in_scope(|| staggered_first_derivative_coefficients::<f32>(1).expect("one pair"));
    for axis in 0..3 {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, -0.0, 0.0] {
            let mut v = [0.5, 1.0, 2.0];
            v[axis] = bad;
            let spacing = Spacing3::from_metres_array(v);
            let (direct, parts, yee) = info_span!("act", axis, bad).in_scope(|| {
                (
                    StaggeredLeapfrog3D::new(2, spacing),
                    StaggeredLeapfrog3D::from_parts(taps, InverseSpacing3::from_per_metre_array(v)),
                    YeeCurl::new([2; 3], spacing),
                )
            });
            let _assert = info_span!("assert").entered();
            assert!(matches!(direct, Err(LetoError::InvalidInput(_))));
            assert!(matches!(parts, Err(LetoError::InvalidInput(_))));
            assert!(yee.is_err());
        }
    }
    let tiny = Spacing3::from_metres(f32::from_bits(1), 1., 1.);
    assert!(YeeCurl::new([2; 3], tiny).is_err());
}
