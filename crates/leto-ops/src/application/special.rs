//! Special mathematical functions — SSOT for the Atlas simulation stack.
//!
//! Functions here are pure numerics without domain-specific coupling.
//! They complement [`eunomia`] scalar types and the `leto-ops` linear-algebra
//! kernels.
//!
//! ## Functions
//!
//! | Function | Description |
//! |----------|-------------|
//! | [Sinc](crate::application::special::sinc) | Unnormalized cardinal sine sin(x)/x |
//! | [Error function](crate::application::special::erf) | Gaussian error function (A&S 7.1.26) |
//! | [J₀](crate::application::special::j0), [J₁](crate::application::special::j1), [Jₙ](crate::application::special::jn) | Bessel functions of the first kind |

use eunomia::RealField;

pub mod bessel;
pub use bessel::{
    cylindrical_j, cylindrical_j0, cylindrical_j1, spherical_j_sequence_into,
    spherical_sequence_into, SphericalBesselError, SphericalBesselSample,
};

/// Unnormalized cardinal sine `sinc(x) = sin(x)/x`, with the removable
/// singularity `sinc(0) = 1`.
///
/// This is the *unnormalized* convention.  For the signal-processing form
/// `sin(πx)/(πx)`, pass `π·x`.
#[inline]
#[must_use]
pub fn sinc(x: f64) -> f64 {
    if x.abs() <= f64::EPSILON {
        1.0
    } else {
        x.sin() / x
    }
}

/// Gaussian error function `erf(x)` via the Abramowitz & Stegun 7.1.26
/// rational approximation.
///
/// Maximum absolute error `|ε| ≤ 1.5×10⁻⁷`.
#[inline]
#[must_use]
pub fn erf(x: f64) -> f64 {
    const P: f64 = 0.327_591_1;
    const A: [f64; 5] = [
        0.254_829_592,
        -0.284_496_736,
        1.421_413_741,
        -1.453_152_027,
        1.061_405_429,
    ];
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + P * ax);
    let poly = (A[4]
        .mul_add(t, A[3])
        .mul_add(t, A[2])
        .mul_add(t, A[1])
        .mul_add(t, A[0]))
        * t;
    sign * poly.mul_add(-(-ax * ax).exp(), 1.0)
}

/// Cylindrical Bessel J0 in binary64 (compatibility entry point).
#[must_use]
pub fn j0(x: f64) -> f64 {
    cylindrical_j0(x)
}

/// Cylindrical Bessel J1 in binary64 (compatibility entry point).
#[must_use]
pub fn j1(x: f64) -> f64 {
    cylindrical_j1(x)
}

/// Cylindrical Bessel Jn in binary64 (compatibility entry point).
#[must_use]
pub fn jn(n: usize, x: f64) -> f64 {
    cylindrical_j(n, x)
}

/// Modified Bessel function of the second kind, order zero: `K₀(x)` for `x > 0`.
///
/// Delegates to the one generic core on [`RealField`]:
/// Abramowitz & Stegun 9.8.5 for `0 < x ≤ 2`, and 9.8.6 for `x > 2`. Both
/// polynomial forms carry an absolute error below `1e-7` on their stated
/// domains. `K₀` diverges at the origin and is undefined for `x ≤ 0`, so
/// non-positive and non-finite arguments return `NaN`.
#[must_use]
pub fn bessel_k0(x: f64) -> f64 {
    <f64 as RealField>::bessel_k0(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinc_at_zero() {
        assert_eq!(sinc(0.0), 1.0);
    }

    #[test]
    fn bessel_k0_matches_reference_values() {
        // Reference values: DLMF 10.32 / A&S Table 9.8.
        //
        // Tolerances follow the quoted error bounds of the two branches:
        // 9.8.5 bounds the absolute error of the small-argument form by 1e-8,
        // and 9.8.6 bounds the error of x^{1/2}·e^{x}·K₀(x) by 1.9e-7, i.e. a
        // relative error near 1.5e-7 on K₀ itself.
        for &(x, expected) in &[
            (0.1_f64, 2.427_069_0_f64),
            (1.0, 0.421_024_4),
            (2.0, 0.113_893_9),
        ] {
            let error = (bessel_k0(x) - expected).abs();
            assert!(error < 1e-6, "K0({x}) absolute error {error}");
        }
        for &(x, expected) in &[
            (3.0_f64, 0.034_739_504_2_f64),
            (5.0, 0.003_691_098_3),
            (10.0, 1.778_006_23e-5),
        ] {
            let error = ((bessel_k0(x) - expected) / expected).abs();
            assert!(error < 2e-7, "K0({x}) relative error {error}");
        }
    }

    #[test]
    fn bessel_k0_rejects_non_positive_arguments() {
        assert!(bessel_k0(0.0).is_nan());
        assert!(bessel_k0(-1.0).is_nan());
        assert!(bessel_k0(f64::NAN).is_nan());
        assert!(bessel_k0(f64::INFINITY).is_nan());
    }

    #[test]
    fn bessel_k0_is_positive_and_decreasing() {
        let mut previous = f64::INFINITY;
        for step in 1..60 {
            let x = f64::from(step) * 0.25;
            let value = bessel_k0(x);
            assert!(value.is_finite() && value > 0.0, "K0({x}) = {value}");
            assert!(value < previous, "K0 must decrease at x = {x}");
            previous = value;
        }
    }

    #[test]
    fn sinc_is_even() {
        assert_eq!(sinc(-0.7), sinc(0.7));
    }

    #[test]
    fn erf_odd_and_saturates() {
        assert!((erf(0.0)).abs() < 1e-7); // A&S 7.1.26 tolerance
        assert!((erf(6.0) - 1.0).abs() < 1e-7);
        assert!((erf(-6.0) + 1.0).abs() < 1e-7);
        assert!((erf(-1.0) + erf(1.0)).abs() < 1e-15); // odd symmetry is exact
    }

    #[test]
    fn j0_j1_at_zero() {
        assert!((j0(0.0) - 1.0).abs() < 1e-15);
        assert!(j1(0.0).abs() < 1e-15);
    }

    #[test]
    fn j0_first_zero() {
        // First zero of J₀ ≈ 2.4048.
        assert!(j0(2.4048).abs() < 1e-3);
    }

    #[test]
    fn j1_asymptotic_coefficients() {
        // Validate against kwavers/DLMF reference values on the Hankel branch (|x| ≥ 8).
        let v10 = j1(10.0);
        let v15 = j1(15.0);
        eprintln!("j1(10.0) = {v10:.12}");
        eprintln!("j1(15.0) = {v15:.12}");
        // kwavers-validated reference: J_1(10) ≈ 0.0434727462 (tolerance 1e-5).
        assert!(
            (v10 - 0.043_472_746_2).abs() < 1e-5,
            "j1(10) off by {}",
            (v10 - 0.043_472_746_2).abs()
        );
        // J_1(15) is positive (between zeros 13.32 and 16.47); the NR asymptotic
        // approximation has ≲2e-3 error at this argument.
        assert!(
            (v15 - 0.205_104_107_9).abs() < 1e-3,
            "j1(15) off by {}",
            (v15 - 0.205_104_107_9).abs()
        );
    }

    #[test]
    fn jn_two_buffer_normalization() {
        // Reference values from kwavers tests (validated against A&S).
        let v21 = jn(2, 1.0);
        let v32 = jn(3, 2.0);
        let v53 = jn(5, 3.0);
        eprintln!("jn(2, 1.0) = {v21:.12}");
        eprintln!("jn(3, 2.0) = {v32:.12}");
        eprintln!("jn(5, 3.0) = {v53:.12}");
        assert!((v21 - 0.114_903_484_9).abs() < 1e-8, "jn(2,1) off");
        assert!((v32 - 0.128_943_249_8).abs() < 1e-8, "jn(3,2) off");
        // The two-buffer normalization algorithm has bounded error for moderate n/x.
        assert!(
            (v53 - 0.043_028_434_7).abs() < 1e-5,
            "jn(5,3) off by {}",
            (v53 - 0.043_028_434_7).abs()
        );
        assert_eq!(jn(0, 0.0), 1.0);
        assert_eq!(jn(5, 0.0), 0.0);
    }
}
