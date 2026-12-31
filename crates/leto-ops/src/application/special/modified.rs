//! Scalar modified Bessel I of orders zero and one. The scaled family
//! uses exp(-|x|), including for negative arguments. Discrete Gaussian
//! sequences use the adjacent scaled-order recurrence and tail policy.

// DLMF 10.25.2 after factoring out (x/2)^order. The largest term omitted
// on each interval is below 1e-18 of the sum at its upper end. Generate
// the two constant tables at compile time, without a runtime factorial.
const fn series(order: usize) -> [f64; 40] {
    let mut a = [1.0; 40];
    let mut k = 1;
    while k < a.len() {
        a[k] = a[k - 1] / (k * (k + order)) as f64;
        k += 1;
    }
    a
}

// DLMF 10.40.1 for x >= 24. Evaluate in 1/x, before the exponential.
const fn asymptotic(mu: f64) -> [f64; 23] {
    let mut a = [1.0; 23];
    let mut k = 1;
    while k < a.len() {
        let odd = (2 * k - 1) as f64;
        a[k] = a[k - 1] * (odd * odd - mu) / (8 * k) as f64;
        k += 1;
    }
    a
}

const SERIES: [[f64; 40]; 2] = [series(0), series(1)];
const TAIL: [[f64; 23]; 2] = [asymptotic(0.0), asymptotic(4.0)];

// Above this standard deviation the magnitude of the sixth asymptotic
// term is below 6e-37 (DLMF 10.40.1), far below binary64 rounding. Keep
// the recurrence's multiplication order shared with scalar evaluation.
pub(super) const CENTRAL_MIN_SIGMA: f64 = 1024.0;

#[inline]
pub(super) fn central_anchor<const ONE: bool>(t: f64, scale: f64) -> f64 {
    let mu = if ONE { 4.0 } else { 0.0 };
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..=5 {
        let odd = f64::from(2 * k - 1);
        term *= (odd * odd - mu) / (8.0 * f64::from(k)) / t;
        sum += term;
    }
    scale * sum
}

#[inline]
fn polynomial(a: &[f64], z: f64) -> f64 {
    // Independent even/odd Horner chains halve the dependency depth.
    let z2 = z * z;
    let mut pairs = a.chunks_exact(2);
    let mut even = pairs.remainder().first().copied().unwrap_or(0.0);
    let mut odd = 0.0;
    for pair in pairs.by_ref().rev() {
        even = even * z2 + pair[0];
        odd = odd * z2 + pair[1];
    }
    even + z * odd
}

#[inline]
fn modified<const ONE: bool, const SCALED: bool>(x: f64) -> f64 {
    let t = x.abs();
    let order = usize::from(ONE);
    let value = if t < 24.0 {
        let a = &SERIES[order];
        let z = (0.25 * t) * t;
        let p = if t <= 5.0 {
            polynomial(&a[..18], z)
        } else if t <= 10.0 {
            polynomial(&a[..25], z)
        } else if t <= 16.0 {
            polynomial(&a[..32], z)
        } else {
            polynomial(a, z)
        };
        let v = if ONE { 0.5 * t * p } else { p };
        if SCALED {
            v * (-t).exp()
        } else {
            v
        }
    } else if t.is_infinite() {
        if SCALED {
            0.0
        } else {
            t
        }
    } else {
        let sigma = t.sqrt();
        let scale = (0.5 / std::f64::consts::PI).sqrt();
        let v = if sigma >= CENTRAL_MIN_SIGMA {
            central_anchor::<ONE>(t, scale / sigma)
        } else {
            polynomial(&TAIL[order], t.recip()) * scale / sigma
        };
        if SCALED {
            v
        } else {
            // exp(t) overflows several units before I_n(t).
            let half = (0.5 * t).exp();
            (v * half) * half
        }
    };
    if ONE {
        value.copysign(x)
    } else {
        value
    }
}

/// Modified Bessel I₀. Even, with I₀(0) = 1. Overflow gives +∞.
#[inline]
#[must_use]
pub fn bessel_i0(x: f64) -> f64 {
    modified::<false, false>(x)
}

/// Modified Bessel I₁. Odd, preserving signed zero and signed overflow.
#[inline]
#[must_use]
pub fn bessel_i1(x: f64) -> f64 {
    modified::<true, false>(x)
}

/// exp(−|x|) I₀(x), with limit zero at either infinity.
#[inline]
#[must_use]
pub fn bessel_i0e(x: f64) -> f64 {
    modified::<false, true>(x)
}

/// exp(−|x|) I₁(x), preserving the sign of zero and the infinite limits.
#[inline]
#[must_use]
pub fn bessel_i1e(x: f64) -> f64 {
    modified::<true, true>(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modified_limits_and_parity() {
        assert_eq!(bessel_i0(0.0), 1.0);
        assert_eq!(bessel_i1(-0.0).to_bits(), (-0.0_f64).to_bits());
        for x in [0.25, 5.0, 8.6, 14.0, 24.0, 710.0] {
            assert!(bessel_i0(x).is_finite());
            assert_eq!(bessel_i0(-x), bessel_i0(x));
            assert_eq!(bessel_i1(-x), -bessel_i1(x));
            assert_eq!(bessel_i0e(-x), bessel_i0e(x));
            assert_eq!(bessel_i1e(-x), -bessel_i1e(x));
        }
        assert!(bessel_i0(f64::NAN).is_nan());
        assert_eq!(bessel_i1(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(bessel_i0e(f64::INFINITY), 0.0);
        assert!(bessel_i1e(f64::MAX) > 0.0);
    }

    #[test]
    fn independent_scaled_values() {
        // scipy.special.i0e / i1e
        for (x, i0, i1) in [
            (0.5, 0.64503527044915_f64, 0.15642080318487173_f64),
            (5.0, 0.18354081260932834_f64, 0.16397226694454234_f64),
            (8.6, 0.13816424739806846_f64, 0.1298640504957047_f64),
            (14.0, 0.10761525167069509_f64, 0.10369766746314275_f64),
            (24.0, 0.0818682883340306_f64, 0.08014413927653474_f64),
            (100.0, 0.03994437929909668_f64, 0.03974415302513025_f64),
            (1000.0, 0.012617240455891257_f64, 0.01261093025692863_f64),
        ] {
            assert!((bessel_i0e(x) / i0 - 1.0).abs() < 5e-15);
            assert!((bessel_i1e(x) / i1 - 1.0).abs() < 5e-15);
        }
    }
}
