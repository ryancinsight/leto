//! Canonical window-coefficient functions.
//!
//! Each function takes a **normalized symmetric position** `x = i/(N−1) ∈ [0, 1]`
//! and returns the window weight at that position.
//!
//! Hosting these here (the `leto-ops` foundation layer) lets all Atlas consumers
//! (kwavers, helios, CFDrs) evaluate identical formulas without duplication.
//!
//! Window vectors are one-time host-side setup (mapped over indices, uploaded
//! once), so these scalars have no GPU counterpart by design.
//!
//! # References
//! - Harris, F.J. (1978). "On the Use of Windows for Harmonic Analysis with the
//!   Discrete Fourier Transform". *Proc. IEEE* 66(1):51–83.

use crate::application::special::{bessel_i0, bessel_i0e};
use std::f64::consts::PI;

const TWO_PI: f64 = 2.0 * PI;
const FOUR_PI: f64 = 4.0 * PI;

/// Hann (von Hann) window: `w(x) = 0.5·(1 − cos(2πx))`.
///
/// Zero at both endpoints; unity at the centre (`x = 0.5`).
/// Good general-purpose choice: first sidelobe ≈ −31 dB.
#[inline]
#[must_use]
pub fn hann(x: f64) -> f64 {
    0.5 * (1.0 - (TWO_PI * x).cos())
}

/// Hamming window: `w(x) = 0.54 − 0.46·cos(2πx)`.
///
/// Non-zero pedestal (≈ 0.08) at the endpoints; first sidelobe ≈ −43 dB.
#[inline]
#[must_use]
pub fn hamming(x: f64) -> f64 {
    0.46f64.mul_add(-(TWO_PI * x).cos(), 0.54)
}

/// Blackman window: `w(x) = 0.42 − 0.5·cos(2πx) + 0.08·cos(4πx)`.
///
/// Near-zero at the endpoints; sidelobes ≈ −58 dB.
#[inline]
#[must_use]
pub fn blackman(x: f64) -> f64 {
    0.08f64.mul_add(
        (FOUR_PI * x).cos(),
        0.5f64.mul_add(-(TWO_PI * x).cos(), 0.42),
    )
}

/// Tukey (tapered-cosine) window with cosine fraction `r ∈ [0, 1]`.
///
/// Cosine tapers over the outer `r/2` fraction of each end; flat unity inside.
///
/// - `r = 0` → rectangular window (`w ≡ 1`).
/// - `r = 1` → Hann window.
///
/// For `x = i/(N−1) ∈ [0, 1]`:
/// ```text
/// w(x) = 0.5·(1 + cos((2π/r)·(x − r/2)))         for x < r/2
///      = 1                                        for r/2 ≤ x ≤ 1 − r/2
///      = 0.5·(1 + cos((2π/r)·(x − 1 + r/2)))      for x > 1 − r/2
/// ```
#[inline]
#[must_use]
pub fn tukey(x: f64, r: f64) -> f64 {
    let r = r.clamp(0.0, 1.0);
    if r == 0.0 {
        return 1.0;
    }
    // Halving the smallest r can produce zero, and 2π/r can overflow.
    // Scale the bounded ratio first only in that extreme regime.
    if r <= TWO_PI / f64::MAX {
        let twice_edge = 2.0 * x.min(1.0 - x);
        return if twice_edge >= r {
            1.0
        } else {
            0.5 * (1.0 + (PI * (twice_edge / r - 1.0)).cos())
        };
    }
    let half = 0.5 * r;
    if x < half {
        0.5 * (1.0 + (TWO_PI / r * (x - half)).cos())
    } else if x <= 1.0 - half {
        1.0
    } else {
        0.5 * (1.0 + (TWO_PI / r * (x - 1.0 + half)).cos())
    }
}

/// Symmetric Kaiser window with a reusable normalization. Holds two scalars.
/// Finite negative beta has the same effect as its magnitude (I₀ is even).
#[derive(Clone, Copy, Debug)]
pub struct Kaiser {
    beta: f64,
    denominator: f64,
}

impl Kaiser {
    /// Prepare once for all positions of an aperture.
    #[inline]
    #[must_use]
    pub fn new(beta: f64) -> Self {
        let beta = beta.abs();
        let denominator = if beta == 0.0 {
            1.0
        } else if beta < 24.0 {
            bessel_i0(beta)
        } else {
            bessel_i0e(beta)
        };
        Self { beta, denominator }
    }

    /// Evaluate at normalized position x. Invalid positions and nonfinite
    /// beta return NaN. A zero beta gives exactly one at every valid x.
    #[inline]
    #[must_use]
    pub fn weight(self, x: f64) -> f64 {
        if !(0.0..=1.0).contains(&x) || !self.beta.is_finite() {
            return f64::NAN;
        }
        if self.beta == 0.0 || x == 0.5 {
            return 1.0;
        }
        let t = 2.0 * x - 1.0;
        let r = (1.0 - t * t).sqrt();
        if self.beta < 24.0 {
            bessel_i0(self.beta * r) / self.denominator
        } else {
            // Rationalize r - 1 near the peak and avoid inf / inf in the tails.
            let exponent = -self.beta * (t * t / (1.0 + r));
            (bessel_i0e(self.beta * r) / self.denominator * exponent.exp()).min(1.0)
        }
    }
}

/// Symmetric Kaiser coefficient I₀(β √(1 − (2x − 1)²)) / I₀(β).
/// See [Kaiser::weight] for the domain and [Kaiser::new] for repeated use.
#[inline]
#[must_use]
pub fn kaiser(x: f64, beta: f64) -> f64 {
    Kaiser::new(beta).weight(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_tukey_tapers() {
        for r in [f64::from_bits(1), f64::MIN_POSITIVE] {
            assert_eq!(tukey(0.0, r), 0.0);
            assert_eq!(tukey(1.0, r), 0.0);
            assert_eq!(tukey(0.5, r), 1.0);
        }
    }

    #[test]
    fn kaiser_scipy_and_limits() {
        // scipy.signal.windows.kaiser(9, beta, sym=True), samples 0 and 2.
        for (beta, edge, quarter) in [
            (0.0, 1.0, 1.0),
            (5.0, 0.036710892271286676, 0.5528517696991324),
            (8.6, 0.0013325139979024198, 0.34039362244018856),
            (14.0, 7.726866835270368e-6, 0.16493218754795197),
        ] {
            assert!((kaiser(0.0, beta) - edge).abs() < 1e-14);
            assert!((kaiser(1.0, beta) - edge).abs() < 1e-14);
            assert!((kaiser(0.25, beta) - quarter).abs() < 1e-14);
            assert_eq!(kaiser(0.5, beta), 1.0);
            assert_eq!(kaiser(0.25, beta), kaiser(0.75, -beta));
        }
        for beta in [0.0, 1000.0, f64::MAX] {
            for i in 0..=256 {
                let v = kaiser(f64::from(i) / 256.0, beta);
                assert!((0.0..=1.0).contains(&v));
                if beta == 0.0 {
                    assert_eq!(v, 1.0);
                }
            }
        }
        assert!(kaiser(0.5, f64::NAN).is_nan());
        assert!(kaiser(0.0, f64::INFINITY).is_nan());
        assert!(kaiser(-0.1, 1.0).is_nan());
    }

    #[test]
    fn hann_endpoints_and_centre() {
        assert!((hann(0.0)).abs() < 1e-12);
        assert!((hann(1.0)).abs() < 1e-12);
        assert!((hann(0.5) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn hamming_pedestal_and_centre() {
        assert!((hamming(0.0) - 0.08).abs() < 1e-12);
        assert!((hamming(0.5) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn blackman_endpoints_and_centre() {
        assert!((blackman(0.0)).abs() < 1e-12);
        assert!((blackman(0.5) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn tukey_degenerates_to_rectangular_and_hann() {
        for &x in &[0.0, 0.25, 0.5, 0.75, 1.0] {
            assert!((tukey(x, 0.0) - 1.0).abs() < 1e-12, "r=0 at x={x}");
        }
        for k in 0..=10 {
            let x = k as f64 / 10.0;
            assert!(
                (tukey(x, 1.0) - hann(x)).abs() < 1e-12,
                "r=1 vs hann at x={x}"
            );
        }
    }

    #[test]
    fn tukey_taper_and_flat_top() {
        let r = 0.5;
        assert!((tukey(0.0, r)).abs() < 1e-12);
        assert!((tukey(1.0, r)).abs() < 1e-12);
        assert!((tukey(0.25, r) - 1.0).abs() < 1e-12);
        assert!((tukey(0.5, r) - 1.0).abs() < 1e-12);
        assert!((tukey(0.1, r) - tukey(0.9, r)).abs() < 1e-12);
    }
}
