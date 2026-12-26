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

use leto_ops::application::interpolation::{BSpline, SplineBoundary};
#[test]
fn quintic_collocation_and_calculus() -> Result<()> {
    let x: [f64; 7] = [0., 0.2, 0.4, 0.55, 0.67, 0.9, 1.];
    let y = x.map(|t| t.powi(5));
    for bc in [
        SplineBoundary::NotAKnot,
        SplineBoundary::Ends(&[(1, 0.), (2, 0.)], &[(1, 5.), (2, 20.)]),
    ] {
        let s = BSpline::fit(&x, &y, 5, None, bc)?;
        for (&t, &v) in x.iter().zip(&y) {
            assert!((s.interpolate(t)? - v).abs() < 2e-15);
        }
        assert!((s.derivative(0.5, 2)? - 2.5).abs() < 1e-12);
        assert!((s.integrate(0., 1.)? - 1. / 6.).abs() < 1e-14);
        assert_eq!(s.derivative(0.5, 6)?, 0.);
    }
    let p = BSpline::fit(
        &x,
        &[0., 1., 2., -1., 1., 2., 0.],
        5,
        None,
        SplineBoundary::Periodic,
    )?;
    for d in 0..5 {
        assert!((p.derivative(0., d)? - p.derivative(1., d)?).abs() < 1e-9);
    }
    Ok(())
}
#[test]
fn repeated_weighted_samples_and_missing_support() -> Result<()> {
    let t = [0., 0., 1., 1.];
    let s = BSpline::least_squares(&[0., 0., 1.], &[0., 5., 3.], &t, 1, Some(&[1., 2., 1.]))?;
    assert!((s.interpolate(0.)? - 4.).abs() < 1e-14);
    assert!(BSpline::least_squares(&[0., 0., 0.], &[0., 5., 3.], &t, 1, None).is_err());
    assert!(
        BSpline::least_squares(&[0., 0., 1.], &[0., 5., 3.], &t, 1, Some(&[1., 1., 0.])).is_err()
    );
    Ok(())
}

#[test]
fn smoothing_weight_convention_and_limits() -> Result<()> {
    let x: Vec<_> = (0..8).map(|i| 2. * f64::from(i) / 7. - 1.).collect();
    let y = [1., 3., 0., 1., -1., 2., 1., 2.];
    let w = [1., 2., 3., 4., 5., 6., 7., 8.];
    let (s, _) = BSpline::smoothing(&x, &y, Some(&w), Some(0.004))?;
    let expected = [
        1.6183849768852363,
        1.9829245339765587,
        2.712003648159203,
        0.19987901397989763,
        0.8430732431371033,
        -1.2929577556840472,
        2.3209378218506953,
        0.8155636641785697,
        1.567552814969381,
        1.9435473903647869,
    ];
    for (&a, b) in s.coefficients().iter().zip(expected) {
        assert!((a - b).abs() < 1e-13);
    }
    let (line, _) = BSpline::smoothing(&x, &y, None, Some(1e300))?;
    assert!(line.derivative(0.1, 2)?.abs() < 1e-12);
    let (s, lambda) = BSpline::smoothing(&x, &y, None, None)?;
    assert!((0.0..=8.).contains(&lambda));
    assert!(s.derivative(-1., 2)?.abs() < 1e-12);
    assert!(BSpline::smoothing(&x, &y, Some(&[0.; 8]), None).is_err());
    Ok(())
}

use leto_ops::application::interpolation::{GridBounds, GridMethod, RegularGrid};
#[test]
fn descending_tensor_mixed_partial_and_fill() -> Result<()> {
    let x = [2., 1.1, 0.8, 0.5, 0.3, -1.];
    let y = [-2., -0.1, 0., 0.5, 1., 1.5, 3.];
    let mut values = vec![];
    for u in x {
        for v in y {
            values.extend([u * u * v, u * v * v]);
        }
    }
    for method in [GridMethod::Cubic, GridMethod::Quintic] {
        let grid = RegularGrid::new(
            vec![x.to_vec(), y.to_vec()],
            values.clone(),
            2,
            method,
            GridBounds::Fill(-4.),
        )?;
        let v = grid.evaluate(&[0.45, 1.25], &[1, 1])?;
        assert!((v[0] - 0.9).abs() < 1e-12 && (v[1] - 2.5).abs() < 1e-12);
        assert_eq!(grid.evaluate(&[2.1, 1.], &[])?, [-4., -4.]);
        assert_eq!(grid.evaluate(&[0.25, 1.], &[0, 6])?, [0., 0.]);
    }
    Ok(())
}
#[test]
fn repeated_knots_use_right_hand_basis() -> Result<()> {
    let s = BSpline::new(
        vec![0., 0., 0., 0.4, 0.4, 1., 1., 1.],
        vec![1., 2., 3., 4., 5.],
        2,
    )?;
    let mut row = [0.; 3];
    let first = s.basis_into(0.4, 0, &mut row)?;
    assert_eq!(first, 2);
    assert_eq!(row, [1., 0., 0.]);
    assert!(s.basis_into(0.4, 1, &mut row[..2]).is_err());
    assert!(s.basis_into(f64::NAN, 0, &mut row).is_err());
    assert!((s.derivative(0.4, 1)? - 2. / 0.6).abs() < 1e-14);
    Ok(())
}

#[test]
fn step_integral_uses_last_nonempty_span() -> Result<()> {
    let s = BSpline::fit(
        &[0., 1., 2.],
        &[1., 2., 37.],
        0,
        None,
        SplineBoundary::NotAKnot,
    )?;
    // The last observation is a point value, contributing zero area.
    assert_eq!(s.interpolate(2.)?, 37.);
    assert_eq!(s.integrate(0., 2.)?, 3.);
    assert_eq!(s.integrate(2., 0.5)?, -2.5);
    let primitive = s.antiderivative()?;
    assert_eq!(primitive.derivative(2., 1)?, 2.);
    assert_eq!(primitive.extrapolate(2.5, 0)?, 4.);
    Ok(())
}
