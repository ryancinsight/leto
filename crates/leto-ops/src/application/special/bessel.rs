//! Allocation-free, precision-generic Bessel recurrences.
//!
//! Spherical functions follow DLMF 10.47, 10.51, 10.52 and 10.53.
//! The initial real spherical contract is x in [0, 128], order <= 64;
//! the irregular sequence excludes x < 0.01 and rejects overflow.
//! Complex arguments and scaled irregular outputs are separate work.

use eunomia::{Complex, RealField};

/// Failure to evaluate the requested unscaled spherical sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SphericalBesselError {
    /// The argument, order, or output length is outside the supported domain.
    Domain,
    /// The supplied scratch slice is too short.
    Workspace,
    /// At least one required result cannot be represented as a finite scalar.
    NonFinite,
}

/// One order of the real spherical Bessel functions and argument derivatives.
#[derive(Debug, Clone, Copy)]
pub struct SphericalBesselSample<T> {
    /// Regular spherical Bessel function.
    pub j: T,
    /// Irregular spherical Bessel function.
    pub y: T,
    /// Derivative of j with respect to its dimensionless argument.
    pub dj: T,
    /// Derivative of y with respect to its dimensionless argument.
    pub dy: T,
}

impl<T: RealField> SphericalBesselSample<T> {
    /// Outgoing spherical Hankel function for the exp(-i omega t) convention.
    #[must_use]
    pub fn hankel_1(self) -> Complex<T> {
        Complex::new(self.j, self.y)
    }

    /// Incoming spherical Hankel function for the exp(-i omega t) convention.
    #[must_use]
    pub fn hankel_2(self) -> Complex<T> {
        Complex::new(self.j, -self.y)
    }

    /// Derivative of the outgoing spherical Hankel function.
    #[must_use]
    pub fn dhankel_1(self) -> Complex<T> {
        Complex::new(self.dj, self.dy)
    }

    /// Derivative of the incoming spherical Hankel function.
    #[must_use]
    pub fn dhankel_2(self) -> Complex<T> {
        Complex::new(self.dj, -self.dy)
    }
}

/// Cylindrical J0, using Eunomia's native-precision primitive.
#[must_use]
pub fn cylindrical_j0<T: RealField>(x: T) -> T {
    x.bessel_j0()
}

/// Cylindrical J1, using Eunomia's native-precision primitive.
#[must_use]
pub fn cylindrical_j1<T: RealField>(x: T) -> T {
    x.bessel_j1()
}

// Downward Miller recurrence, normalized to the larger analytic seed.
// The output is the contiguous order interval [n + 1 - out.len(), n].
// Rescale the active pair and recorded orders together, using exact binary
// scaling provided by Eunomia. No heap allocation or dynamic dispatch.
fn miller<T: RealField>(
    n: usize,
    start: usize,
    x: T,
    seed: [T; 2],
    spherical: bool,
    out: &mut [T],
) {
    out.fill(T::ZERO);
    let first = n + 1 - out.len();
    let threshold = T::max_value().binary_exponent().unwrap_or(0) / 2 - 1;
    let mut cur = T::ONE;
    let mut next = T::ZERO;
    for l in (1..=start).rev() {
        if let Some(exponent) = cur.abs().binary_exponent() {
            if exponent > threshold {
                cur = cur.scale_binary(-exponent);
                next = next.scale_binary(-exponent);
                for value in out.iter_mut() {
                    *value = value.scale_binary(-exponent);
                }
            }
        }
        if l >= first && l <= n {
            out[l - first] = cur;
        }
        let coefficient = T::from_count(2 * l + usize::from(spherical)) / x;
        let prev = coefficient * cur - next;
        next = cur;
        cur = prev;
    }
    if first == 0 {
        out[0] = cur;
    }
    let scale = if seed[0].abs() >= seed[1].abs() {
        seed[0] / cur
    } else {
        seed[1] / next
    };
    for value in out {
        *value = *value * scale;
    }
}

// Small-argument series. The caller supplies the leading term, computed
// recursively across orders where a sequence is requested.
fn regular_series<T: RealField>(x: T, n: usize, leading: T, spherical: bool) -> T {
    let mut term = leading;
    let mut sum = term;
    for q in 1..=12 {
        let denominator = if spherical {
            T::from_count(2 * q) * T::from_count(2 * n + 2 * q + 1)
        } else {
            T::from_count(4 * q) * T::from_count(n + q)
        };
        term = -(term * x) * x / denominator;
        sum = sum + term;
    }
    sum
}

/// Cylindrical Jn for a nonnegative integer order and real argument.
/// Negative arguments use integer-order parity. NaN is returned for
/// nonfinite input or unrepresentable recurrence metadata.
///
/// The native f32/f64 paths require independent qualification for any
/// additional precision or argument regime.
#[must_use]
pub fn cylindrical_j<T: RealField>(n: usize, x: T) -> T {
    if !x.is_finite() {
        return T::nan();
    }
    if n == 0 {
        return cylindrical_j0(x);
    }
    if n == 1 {
        return cylindrical_j1(x);
    }
    let Some(start) = n.checked_add(n.max(48)) else {
        return T::nan();
    };
    if start > (usize::MAX - 1) / 2 {
        return T::nan();
    }
    let ax = x.abs();
    if ax == T::ZERO {
        return T::ZERO;
    }
    let result = if ax < T::from_f64(0.5) {
        let mut leading = T::ONE;
        for l in 1..=n {
            leading = leading * (ax / T::from_count(l) / T::from_f64(2.0));
            if leading == T::ZERO {
                break;
            }
        }
        regular_series(ax, n, leading, false)
    } else {
        let seed = [cylindrical_j0(ax), cylindrical_j1(ax)];
        if ax >= T::from_count(n + 1) {
            let [mut prev, mut cur] = seed;
            for l in 1..n {
                let next = (T::from_count(2 * l) / ax) * cur - prev;
                prev = cur;
                cur = next;
            }
            cur
        } else {
            let mut result = [T::ZERO];
            miller(n, start, ax, seed, false, &mut result);
            result[0]
        }
    };
    if x < T::ZERO && n % 2 == 1 {
        -result
    } else {
        result
    }
}

fn spherical_seeds<T: RealField>(x: T) -> [T; 2] {
    if x < T::from_f64(0.5) {
        [
            regular_series(x, 0, T::ONE, true),
            regular_series(x, 1, x / T::from_f64(3.0), true),
        ]
    } else {
        let j0 = x.sin() / x;
        [j0, (j0 - x.cos()) / x]
    }
}

/// Fill regular spherical Bessel orders 0 through output.len()-1.
/// The initial supported argument range is 0 <= x <= 128 and maximum order
/// 64. This path does not evaluate the singular irregular functions.
/// No allocation is performed; output is unspecified after an error.
///
/// # Errors
/// Returns a domain error for unsupported arguments or lengths, or
/// NonFinite if a result cannot be represented.
pub fn spherical_j_sequence_into<T: RealField>(
    x: T,
    output: &mut [T],
) -> Result<(), SphericalBesselError> {
    if output.is_empty()
        || output.len() > 65
        || !x.is_finite()
        || x < T::ZERO
        || x > T::from_f64(128.0)
    {
        return Err(SphericalBesselError::Domain);
    }
    let n = output.len() - 1;
    if x < T::from_f64(0.5) {
        let mut leading = T::ONE;
        for (l, value) in output.iter_mut().enumerate() {
            if l != 0 {
                leading = leading * (x / T::from_count(2 * l + 1));
            }
            *value = regular_series(x, l, leading, true);
        }
    } else {
        let seed = spherical_seeds(x);
        if n < 2 || x >= T::from_count(n + 1) {
            output[0] = seed[0];
            if n != 0 {
                output[1] = seed[1];
            }
            for l in 1..n {
                output[l + 1] = (T::from_count(2 * l + 1) / x) * output[l] - output[l - 1];
            }
        } else {
            miller(n, n + 48, x, seed, true, output);
        }
    }
    if output.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(SphericalBesselError::NonFinite)
    }
}

/// Fill regular and irregular spherical functions and their derivatives.
/// The initial domain is 0.01 <= x <= 128, maximum order 64; the unscaled
/// irregular outputs must all be finite in T. The scratch slice must have
/// at least output.len() elements. Output is unspecified after an error.
///
/// # Errors
/// Returns Domain, Workspace or NonFinite for unsupported inputs,
/// insufficient scratch or nonfinite results, respectively.
pub fn spherical_sequence_into<T: RealField>(
    x: T,
    output: &mut [SphericalBesselSample<T>],
    workspace: &mut [T],
) -> Result<(), SphericalBesselError> {
    if !x.is_finite() || x < T::from_f64(0.01) {
        return Err(SphericalBesselError::Domain);
    }
    let len = output.len();
    let regular = workspace
        .get_mut(..len)
        .ok_or(SphericalBesselError::Workspace)?;
    spherical_j_sequence_into(x, regular)?;
    let y0 = -x.cos() / x;
    let y1 = (y0 - x.sin()) / x;
    let j1 = if len > 1 {
        regular[1]
    } else {
        spherical_seeds(x)[1]
    };
    output[0] = SphericalBesselSample {
        j: regular[0],
        y: y0,
        dj: -j1,
        dy: -y1,
    };
    let mut prev = y0;
    let mut cur = y1;
    for l in 1..len {
        let coefficient = T::from_count(l + 1) / x;
        output[l] = SphericalBesselSample {
            j: regular[l],
            y: cur,
            dj: regular[l - 1] - coefficient * regular[l],
            dy: prev - coefficient * cur,
        };
        if l + 1 < len {
            let next = (T::from_count(2 * l + 1) / x) * cur - prev;
            prev = cur;
            cur = next;
        }
    }
    if output
        .iter()
        .all(|v| v.j.is_finite() && v.y.is_finite() && v.dj.is_finite() && v.dy.is_finite())
    {
        Ok(())
    } else {
        Err(SphericalBesselError::NonFinite)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independently generated SciPy spherical_jn/yn fixtures.
    const CASES: [(f64, usize, [f64; 4]); 6] = [
        (
            0.1,
            1,
            [
                0.033300011902557616,
                -100.49875069427084,
                0.332_333_928_417_129_3,
                2000.0249722326364,
            ],
        ),
        (
            0.5,
            8,
            [
                1.1261439602121288e-10,
                -1046527178.0488364,
                1.7988649406220202e-9,
                18802560106.089794,
            ],
        ),
        (
            core::f64::consts::TAU,
            8,
            [
                0.023_518_365_710_172_53,
                -0.612_875_532_047_034_9,
                0.021_220_457_411_049_95,
                0.524_049_882_393_612_2,
            ],
        ),
        (
            core::f64::consts::TAU,
            16,
            [
                5.253_806_657_401_219e-7,
                -9_932.203_725_935_977,
                1.2405006855126807e-6,
                24761.836946516778,
            ],
        ),
        (
            3.0 * core::f64::consts::PI,
            16,
            [
                0.000_164_017_752_104_229_2,
                -23.936554653343563,
                0.00023078041921490702,
                34.958_540_173_688_73,
            ],
        ),
        (
            32.0,
            32,
            [
                0.026680863840593833,
                -0.061_838_090_833_518_92,
                0.008_245_945_177_116_396,
                0.017490025657238006,
            ],
        ),
    ];

    fn compare<T: RealField>() {
        let zero = SphericalBesselSample {
            j: T::ZERO,
            y: T::ZERO,
            dj: T::ZERO,
            dy: T::ZERO,
        };
        let mut output = [zero; 65];
        let mut scratch = [T::ZERO; 65];
        for (x, n, expected) in CASES {
            assert!(spherical_sequence_into(T::from_f64(x), &mut output[..=n], &mut scratch).is_ok());
            let actual = output[n];
            for (got, want) in [actual.j, actual.y, actual.dj, actual.dy]
                .into_iter()
                .zip(expected)
            {
                let want = T::from_f64(want);
                let tol = T::from_f64(128.0) * T::EPSILON * want.abs();
                assert!((got - want).abs() <= tol, "order {n}, x {x}");
            }
        }
    }

    #[test]
    fn independent_f64() {
        compare::<f64>();
    }

    #[test]
    fn independent_f32() {
        compare::<f32>();
    }

    #[test]
    fn origin_and_rejections() {
        let mut regular = [0.0_f64; 4];
        assert!(spherical_j_sequence_into(0.0, &mut regular).is_ok());
        assert_eq!(regular, [1.0, 0.0, 0.0, 0.0]);
        assert!(spherical_j_sequence_into(f64::NAN, &mut regular).is_err());
        let zero = SphericalBesselSample {
            j: 0.0_f32,
            y: 0.0,
            dj: 0.0,
            dy: 0.0,
        };
        assert_eq!(
            spherical_sequence_into(0.01, &mut [zero; 65], &mut [0.0; 65]),
            Err(SphericalBesselError::NonFinite)
        );
        assert_eq!(
            spherical_sequence_into(1.0, &mut [zero; 2], &mut [0.0; 1]),
            Err(SphericalBesselError::Workspace)
        );
    }

    #[test]
    fn cylindrical_generic_parity() {
        let expected = 0.1149034849319005_f64; // SciPy jv(2, 1)
        assert!((cylindrical_j(2, 1.0_f64) - expected).abs() < 2e-15);
        assert!((cylindrical_j(2, 1.0_f32) - expected as f32).abs() < 2e-7);
        assert_eq!(cylindrical_j(3, -1.0_f64), -cylindrical_j(3, 1.0_f64));
    }
}
