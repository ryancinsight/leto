//! Independent crossover and high-order regressions for Leto #600 and Kwavers #2076.
use leto_ops::{j0, j1, jn, spherical_bessel_j, spherical_bessel_y};

#[test]
fn external_report_600() {
    for (x, a, b) in [
        (8.0_f64.next_down(), 0.17165080713755412, 0.2346363468539145),
        (8.0, 0.1716508071375539, 0.23463634685391463),
        (8.0_f64.next_up(), 0.17165080713755348, 0.23463634685391488),
        (9.0, -0.09033361118287614, 0.24531178657332528),
        (10.0, -0.24593576445134835, 0.04347274616886144),
        (1e16, 8.661427680921677e-10, 7.931694266803265e-9),
    ] {
        let tol = 1e-15 * (core::f64::consts::FRAC_2_PI / x).sqrt();
        for sign in [-1.0, 1.0] {
            assert!((j0(sign * x) - a).abs() <= tol, "J0({x})");
            assert!((j1(sign * x) - sign * b).abs() <= tol, "J1({x})");
        }
    }
}

#[test]
fn high_orders_preserve_small_nonzero_values_and_overflow_signs() {
    for (n, x, expected) in [
        (26, 1e-6, 6.331034093497455e-192),
        (40, 0.5, 1.4053298053951285e-73),
        (26, 21.81530758226037, 0.003537789371851754),
    ] {
        assert!((spherical_bessel_j(n, x) / expected - 1.0).abs() <= 1e-12);
    }
    assert!((jn(100, 50.0) / 1.1159273690838094e-21 - 1.0).abs() <= 1e-12);
    assert_eq!(spherical_bessel_y(4, 1e-200), f64::NEG_INFINITY);
    assert_eq!(spherical_bessel_y(4, -1e-200), f64::INFINITY);
    assert_eq!(spherical_bessel_y(5, -1e-200), f64::NEG_INFINITY);
    assert_eq!(spherical_bessel_j(usize::MAX, 1.0), 0.0);
    assert_eq!(jn(usize::MAX, 1.0), 0.0);
}

#[test]
fn scalar_routes_use_eunomia_and_preserve_domain() {
    use eunomia::RealField;
    use leto_ops::{bessel_k0, bessel_k1};
    for x in [
        f64::from_bits(1),
        2.0,
        2.5,
        5.0,
        8.0,
        15.75,
        31.5,
        32.0,
        710.0,
    ] {
        assert_eq!(j0(x).to_bits(), eunomia::cylindrical_j0(x).to_bits());
        assert_eq!(j1(x).to_bits(), eunomia::cylindrical_j1(x).to_bits());
        assert_eq!(bessel_k0(x).to_bits(), x.bessel_k0().to_bits());
        assert_eq!(bessel_k1(x).to_bits(), x.bessel_k1().to_bits());
    }
    for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(j0(x).is_nan() && j1(x).is_nan());
    }
    assert_eq!(j1(-0.0).to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn spherical_cancellation_near_oscillatory_zeros() {
    // 65-digit half-integer Bessel references rounded to binary64.
    for sign in [-1.0_f64, 1.0] {
        let j = spherical_bessel_j(26, sign * 56.5);
        let y = spherical_bessel_y(39, sign * 42.75);
        assert!((j / -2.554_500_582_432_994e-5 - 1.0).abs() <= 1e-12);
        assert!((y / 9.578_290_462_436_227e-6 - 1.0).abs() <= 1e-12);
    }
}
