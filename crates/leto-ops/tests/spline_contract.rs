//! Fixed independent references generated with SciPy 1.17.0.
use leto::Result;
use leto_ops::application::interpolation::{CubicEnd, CubicSplineInterpolation, Interpolation1D};

#[test]
fn natural_legacy_bits_and_scipy_ends() -> Result<()> {
    use CubicEnd::{Clamped, First, NotAKnot, Periodic, Second};
    let x = vec![0., 0.3, 0.45, 1.1, 1.15, 2., 2.7, 3.5, 4.];
    let y = vec![1., 0., -3., 4., 2., 1., 0., -1., 1.];
    let s = CubicSplineInterpolation::<f64>::new(x.clone(), y.clone())?;
    // Golden values from the pre-612 recurrence.
    let mid: [f64; 8] = [
        1.3801011424179332,
        -1.662626428022417,
        2.5482207919188387,
        3.0294565372271394,
        -3.670690466216289,
        1.661266916732871,
        -1.2262652456062773,
        -0.14734978374891017,
    ];
    for (w, v) in x.windows(2).zip(mid) {
        assert_eq!(s.interpolate((w[0] + w[1]) / 2.)?.to_bits(), v.to_bits());
    }
    assert!(s.interpolate(-0.1).is_err());
    assert!(s.derivative(f64::NAN, 2).is_err());
    for (a, b, v, d, area) in [
        (
            Periodic,
            Periodic,
            0.9772182465006611,
            -9.341796446569118,
            -0.3459192986130455,
        ),
        (
            NotAKnot,
            NotAKnot,
            1.7954349082078847,
            -23.247348133077573,
            -0.022828877682243925,
        ),
        (
            Clamped,
            Clamped,
            0.883192716064261,
            -7.743865424513816,
            -0.36142693017889527,
        ),
        (
            First(2.),
            Second(-3.),
            0.924113219085632,
            -8.4392802447161,
            -0.3660370275451228,
        ),
    ] {
        let spline = CubicSplineInterpolation::with_ends(x.clone(), y.clone(), a, b)?;
        assert!((spline.interpolate(0.23)? - v).abs() < 1e-13);
        assert!((spline.derivative(0.23, 1)? - d).abs() < 1e-12);
        assert!((spline.integrate(3.9, 0.1)? + area).abs() < 1e-13);
    }
    Ok(())
}
