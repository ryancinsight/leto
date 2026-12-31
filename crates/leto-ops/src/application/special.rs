//! Special mathematical functions — SSOT for the Atlas simulation stack.
//!
//! Eunomia owns the binary64 J₀, J₁, K₀, K₁ and error function kernels.
//! This module exposes them to scalar callers and implements integer-order
//! and spherical recurrences, including scaled modified-I sequences. Both K
//! functions call `eunomia::RealField`.
//! Scalar J₀ and J₁ use local expansions for `2 ≤ |x| < 32` away from roots.
//! Unary J lanes retain the bitwise `RealField` path and can differ in the
//! last bits from the scalar functions.
//!
//! The erf and cylindrical J and K measurements use the rounded references
//! in `tests/special_oracle.rs` with Eunomia 0.13.17 on x86-64.
//! They describe those samples only. Amplitude scaling divides absolute
//! error by 1 for `|x| < 1` and by `sqrt(2/(π |x|))` elsewhere.
//!
//! ## Functions
//!
//! | Function | Description |
//! |----------|-------------|
//! | [Sinc](crate::application::special::sinc) | Unnormalized cardinal sine sin(x)/x |
//! | [Error function](crate::application::special::erf) | Gaussian error function |
//! | [J₀](crate::application::special::j0), [J₁](crate::application::special::j1), [Jₙ](crate::application::special::jn) | Bessel functions of the first kind |
//! | [I₀](crate::application::special::bessel_i0), [I₁](crate::application::special::bessel_i1), [scaled orders](crate::application::special::ScaledBesselIPlan) | Modified Bessel functions of the first kind |
//! | [K₀](crate::application::special::bessel_k0), [K₁](crate::application::special::bessel_k1) | Modified Bessel functions of the second kind |
//! | [jₙ](crate::application::special::spherical_bessel_j), [yₙ](crate::application::special::spherical_bessel_y) | Spherical Bessel functions of the first and second kind |

mod modified;
pub use modified::{bessel_i0, bessel_i0e, bessel_i1, bessel_i1e};
mod modified_sequence;
pub use modified_sequence::{ScaledBesselIError, ScaledBesselIPlan, ScaledBesselISupport};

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

use eunomia::{FloatElement, RealField};

/// Gaussian error function evaluated by Eunomia in binary64.
/// Peak relative error was below 2e-16 on 59 nonzero reference values.
#[must_use]
pub fn erf(x: f64) -> f64 {
    <f64 as FloatElement>::erf(x)
}

/// Cylindrical J₀ via Eunomia. Nonfinite arguments return NaN.
///
/// On 59 reference values, peak amplitude-scaled errors were below
/// 1.12e-16 for `|x| < 2`, 1.57e-16 for `2 ≤ |x| < 32` and 2.08e-16
/// for `|x| ≥ 32`.
#[must_use]
pub fn j0(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    eunomia::cylindrical_j0(x)
}

/// Cylindrical J₁ via Eunomia. Nonfinite arguments return NaN.
///
/// On 59 reference values, peak amplitude-scaled errors were below
/// 1.74e-16 for `|x| < 2`, 1.74e-16 for `2 ≤ |x| < 32` and 2.13e-16
/// for `|x| ≥ 32`.
#[must_use]
pub fn j1(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    eunomia::cylindrical_j1(x)
}

/// Power series for `Jₙ(x)`, `n ≥ 2`, `0 < x ≤ 2`:
/// `Jₙ(x) = Σₖ (-1)ᵏ (x/2)²ᵏ⁺ⁿ / (k! (n+k)!)`, summed from the leading
/// term `(x/2)ⁿ/n!` — formed as a product of factors `≤ 1`, so it
/// underflows gracefully to the true (subnormal-scale) value's rounding.
fn jn_series(n: usize, x: f64) -> f64 {
    let h = x / 2.0;
    let mut term = 1.0_f64;
    for i in 1..=n {
        if term == 0.0 {
            return 0.0;
        }
        term *= h / i as f64;
    }
    let mut sum = term;
    for k in 1..=200usize {
        term *= -h * h / (k as f64 * (n as f64 + k as f64));
        sum += term;
        if term.abs() <= 1e-17 * sum.abs() || term == 0.0 {
            break;
        }
    }
    sum
}

/// Upward recurrence for `Jₙ(x)`, `2 ≤ n ≤ x`, from the [`j0`]/[`j1`]
/// anchors. Upward recurrence for `J` is stable in this regime (the
/// dominant-solution contamination stays at anchor scale while
/// `n ≤ x`); it is the `n > x` regime where it fails, which is what
/// [`jn_miller`] covers.
fn jn_upward(n: usize, x: f64) -> f64 {
    let mut b_prev = j0(x);
    let mut b_cur = j1(x);
    if n == 2 {
        return 2.0 / x * b_cur - b_prev;
    }
    for k in 1..n {
        let b_next = (2.0 * k as f64 / x) * b_cur - b_prev;
        b_prev = b_cur;
        b_cur = b_next;
    }
    b_cur
}

/// Miller downward recurrence for `Jₙ(x)`, `n ≥ 2`, `n > x > 2`.
///
/// The starting order `M` sits above `n` (hence above `x`) by a
/// margin growing like `x^{1/3}` (the retired implementation started
/// at `n + max(n, 30)`, which `x` alone can exceed — the sequence then
/// has the wrong order profile and no normalisation can repair it;
/// leto #593). Normalisation uses the exact identity
/// `J₀ + 2·Σₖ J₂ₖ = 1`, accumulated with Kahan compensation during the
/// downward pass, so it does not depend on any anchor value and is
/// insensitive to zeros of `J₀`/`J₁`. The pass rescales by `1e-100`
/// chunks whenever the unnormalised sequence overflows its range
/// (the `n ≫ x` regime), rescaling the captured value and the sum
/// identically.
fn jn_miller(n: usize, x: f64) -> f64 {
    let margin = 30 + (2.5 * x.cbrt()).ceil() as usize;
    let Some(mut m) = n.checked_add(margin).filter(|&v| v < usize::MAX) else {
        return f64::NAN;
    };
    if m % 2 == 1 {
        m += 1; // even start: the identity sum closes on an even order
    }
    let two_over_x = 2.0 / x;
    let mut b_next = 0.0_f64; // b_{k+1}
    let mut b_cur = 1.0_f64; // b_k, initially k = m
    let mut ans = 0.0_f64; // b_n, captured on the way down
    let mut sum = 0.0_f64; // b_0 + 2·Σ b_{2k}
    let mut comp = 0.0_f64; // Kahan compensation for `sum`
    let add_sum = |sum: &mut f64, comp: &mut f64, v: f64| {
        let y = v - *comp;
        let t = *sum + y;
        *comp = (t - *sum) - y;
        *sum = t;
    };
    if m == n {
        ans = b_cur;
    }
    add_sum(&mut sum, &mut comp, 2.0 * b_cur); // k = m (even, ≥ 2)
    for k in (1..=m).rev() {
        // step down: b_{k-1} = (2k/x)·b_k − b_{k+1}
        let b_prev = k as f64 * two_over_x * b_cur - b_next;
        b_next = b_cur;
        b_cur = b_prev;
        if b_cur.abs() > 1.0e100 {
            let s = 1.0e-100;
            b_cur *= s;
            b_next *= s;
            ans *= s;
            sum *= s;
            comp *= s;
        }
        let order = k - 1;
        if order == n {
            ans = b_cur;
        }
        if order % 2 == 0 {
            add_sum(
                &mut sum,
                &mut comp,
                if order == 0 { b_cur } else { 2.0 * b_cur },
            );
        }
    }
    ans / sum
}

/// Bessel function of the first kind Jₙ(x) for integer order n ≥ 0.
///
/// Delegates to [`j0`]/[`j1`] for n ∈ {0, 1}. For n ≥ 2: power series
/// for `|x| ≤ 2`, upward recurrence from the anchors for
/// `2 < |x|` with `n ≤ |x|`, Miller downward recurrence for `n > |x|`
/// (see `jn_miller`). Returns exact 0 for n ≥ 1 at x = 0; negative
/// arguments follow the parity `Jₙ(−x) = (−1)ⁿ Jₙ(x)`.
///
/// Peak amplitude-scaled error was below 8e-16 on 67 reference values,
/// including `x > 2n`. In particular, `J₂(55.08441802252816)` is
/// approximately 0.06463547.
///
/// Miller's loop has a runtime trip count, so `jn` has no straight-line
/// device expression and no GPU counterpart (principled asymmetry shared with
/// the Legendre recurrences: batch evaluation maps this scalar over host
/// lanes; no fleet caller needs it on device).
#[must_use]
pub fn jn(n: usize, x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    match n {
        0 => j0(x),
        1 => j1(x),
        _ => {
            if x == 0.0 {
                return 0.0;
            }
            let ax = x.abs();
            let v = if ax <= 2.0 {
                jn_series(n, ax)
            } else if (n as f64) <= ax {
                jn_upward(n, ax)
            } else {
                jn_miller(n, ax)
            };
            if x < 0.0 && n % 2 == 1 {
                -v
            } else {
                v
            }
        }
    }
}

/// Power series for the spherical Bessel function `jₙ(x)`, `n ≥ 0`,
/// `0 < x ≤ 2`: `jₙ(x) = Σₖ (−1)ᵏ xⁿ⁺²ᵏ / (2ᵏ k! (2n+2k+1)!!)`,
/// summed from the leading term `xⁿ/(2n+1)!!` — formed as a product
/// of factors `x/(2i+1) ≤ 2/3`, so it underflows gracefully to the
/// true value's rounding (the regime where upward recurrence loses
/// every digit; kwavers #2076).
fn spherical_j_series(n: usize, x: f64) -> f64 {
    let mut term = 1.0_f64;
    for i in 1..=n {
        if term == 0.0 {
            return 0.0;
        }
        term *= x / (2.0 * i as f64 + 1.0);
    }
    let mut sum = term;
    for k in 1..=200usize {
        term *= -x * x / (2.0 * k as f64 * (2.0 * n as f64 + 2.0 * k as f64 + 1.0));
        sum += term;
        if term.abs() <= 1e-17 * sum.abs() || term == 0.0 {
            break;
        }
    }
    sum
}

/// Recompute only near a zero, where rounding in the upstream orders can
/// dominate the result. Recur on x times the function from orders −1 and
/// 0. Carry the division, product and subtraction residuals one order ahead.
/// The trigonometric seeds still limit relative accuracy at a root.
#[cold]
fn spherical_near_zero(n: usize, x: f64, mut prev: f64, mut cur: f64) -> f64 {
    let (mut prev_err, mut cur_err) = (0.0, 0.0);
    for k in 0..n {
        let odd = 2.0 * k as f64 + 1.0;
        let factor = odd / x;
        let factor_err = (-factor).mul_add(x, odd) / x;
        let product = factor * cur;
        let product_err = factor.mul_add(cur, -product);
        let next = product - prev;
        let shift = next - product;
        let diff_err = (product - (next - shift)) - (prev + shift);
        let next_err = (factor * cur_err - prev_err) + (factor_err * cur + product_err + diff_err);
        (prev, cur) = (cur, next);
        (prev_err, cur_err) = (cur_err, next_err);
    }
    (cur + cur_err) / x
}

/// Upward recurrence for `jₙ(x)`, `2 ≤ n ≤ x`, from the anchors
/// `j₀ = sin x / x`, `j₁ = sin x / x² − cos x / x`. Stable in this
/// regime only; `n > x` is [`spherical_j_miller`]'s.
fn spherical_j_upward(n: usize, x: f64) -> f64 {
    let sx = x.sin();
    let cx = x.cos();
    let mut b_prev = sx / x;
    let mut b_cur = sx / (x * x) - cx / x;
    for k in 1..n {
        let b_next = (2.0 * k as f64 + 1.0) / x * b_cur - b_prev;
        b_prev = b_cur;
        b_cur = b_next;
    }
    if b_cur.abs() < 0.01 * b_prev.abs() {
        return spherical_near_zero(n, x, cx, sx);
    }
    b_cur
}

/// Miller downward recurrence for `jₙ(x)`, `n ≥ 2`, `n > x > 2`,
/// normalised against the larger of the `j₀`/`j₁` anchors (their
/// zeros interlace, so the larger anchor is never near a zero). The
/// starting order sits above `n` by a margin growing like `x^{1/3}`;
/// the pass rescales by `1e-100` chunks in the `n ≫ x` regime.
fn spherical_j_miller(n: usize, x: f64) -> f64 {
    let margin = 30 + (2.5 * x.cbrt()).ceil() as usize;
    let Some(m) = n.checked_add(margin) else {
        return f64::NAN;
    };
    let mut b_next = 0.0_f64; // b_{k+1}
    let mut b_cur = 1.0_f64; // b_k, initially k = m
    let mut ans = 0.0_f64;
    let mut b0 = 0.0_f64;
    let mut b1 = 0.0_f64;
    for k in (1..=m).rev() {
        // step down: b_{k-1} = ((2k+1)/x)·b_k − b_{k+1}
        let b_prev = (2.0 * k as f64 + 1.0) / x * b_cur - b_next;
        b_next = b_cur;
        b_cur = b_prev;
        if b_cur.abs() > 1.0e100 {
            let s = 1.0e-100;
            b_cur *= s;
            b_next *= s;
            ans *= s;
            b0 *= s;
            b1 *= s;
        }
        let order = k - 1;
        if order == n {
            ans = b_cur;
        }
        if order == 1 {
            b1 = b_cur;
        }
        if order == 0 {
            b0 = b_cur;
        }
    }
    let sx = x.sin();
    let cx = x.cos();
    let scale = if b0.abs() >= b1.abs() {
        (sx / x) / b0
    } else {
        (sx / (x * x) - cx / x) / b1
    };
    ans * scale
}

/// Spherical Bessel function of the first kind `jₙ(x)`, `n ≥ 0`.
///
/// For positive orders, uses a power series for `|x| ≤ 2`. At larger
/// arguments, uses upward recurrence up to the argument magnitude and
/// Miller downward recurrence above it. Negative
/// arguments follow `jₙ(−x) = (−1)ⁿ jₙ(x)`. At zero only `j₀` is nonzero,
/// with value 1.
///
/// Across 12,341 comparisons with 65-digit half-integer Bessel references
/// (orders 0 through 40, arguments from 1e-6 to 60), the peak relative
/// error was below 5.36e-14. This includes `j₂₆(1e-6)` from Kwavers #2076.
#[must_use]
pub fn spherical_bessel_j(n: usize, x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return if n == 0 { 1.0 } else { 0.0 };
    }
    let ax = x.abs();
    let v = match n {
        0 => ax.sin() / ax,
        // The closed form for j₁ cancels catastrophically at small x
        // (two ~1/x terms differing by ~x/3), so n = 1 joins the
        // series branch there.
        _ if ax <= 2.0 => spherical_j_series(n, ax),
        1 => ax.sin() / (ax * ax) - ax.cos() / ax,
        _ if (n as f64) <= ax => spherical_j_upward(n, ax),
        _ => spherical_j_miller(n, ax),
    };
    if x < 0.0 && n % 2 == 1 {
        -v
    } else {
        v
    }
}

/// Fill `out[n]` with the spherical Bessel function `jₙ(x)` for consecutive
/// orders starting at zero, without allocating. An empty slice is a no-op.
/// Nonfinite inputs produce NaNs. Negative arguments use the scalar parity.
///
/// Recur upwards only as far as the argument. Above the turning point
/// propagate down from two scalar seeds. If the upper seed is subnormal
/// or close to underflow, use scalar evaluation for the tail instead of
/// propagating lost bits to the lower orders.
pub fn spherical_bessel_j_sequence(x: f64, out: &mut [f64]) {
    if out.is_empty() {
        return;
    }
    let ax = x.abs();
    if !ax.is_finite() || ax == 0.0 {
        out.fill(if ax == 0.0 { 0.0 } else { f64::NAN });
        if ax == 0.0 {
            out[0] = 1.0;
        }
        return;
    }
    let top = out.len() - 1;
    let split = top.min(ax as usize);
    out[0] = spherical_bessel_j(0, ax);
    if split >= 1 {
        out[1] = spherical_bessel_j(1, ax);
    }
    for k in 1..split {
        let value = (2.0 * k as f64 + 1.0) / ax * out[k] - out[k - 1];
        out[k + 1] = if value.abs() < 0.01 * out[k].abs() {
            spherical_near_zero(k + 1, ax, ax.cos(), ax.sin())
        } else {
            value
        };
    }
    if top > split {
        out[top] = spherical_bessel_j(top, ax);
        if out[top].abs() < 1e-250 {
            for (n, value) in out.iter_mut().enumerate().take(top).skip(split + 1) {
                *value = spherical_bessel_j(n, ax);
            }
        } else if top > split + 1 {
            out[top - 1] = spherical_bessel_j(top - 1, ax);
            for k in (split + 2..top).rev() {
                out[k - 1] = (2.0 * k as f64 + 1.0) / ax * out[k] - out[k + 1];
            }
        }
    }
    if x < 0.0 {
        for value in out.iter_mut().skip(1).step_by(2) {
            *value = -*value;
        }
    }
}

/// Spherical Bessel function of the second kind `yₙ(x)`, `n ≥ 0`,
/// `x ≠ 0`.
///
/// Uses upward recurrence from `y₀ = −cos x / x` and
/// `y₁ = −cos x / x² − sin x / x`, with compensation near oscillatory
/// zeros. Negative arguments follow `yₙ(−x) = (−1)ⁿ⁺¹ yₙ(x)`.
/// At zero this function returns negative infinity.
///
/// On the same 12,341 samples as [`spherical_bessel_j`], the peak
/// relative error was below 6.73e-14.
#[must_use]
pub fn spherical_bessel_y(n: usize, x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    let ax = x.abs();
    let sx = ax.sin();
    let cx = ax.cos();
    let mut b_prev = -cx / ax;
    let mut b_cur = -cx / (ax * ax) - sx / ax;
    let v = match n {
        0 => b_prev,
        1 => b_cur,
        _ => {
            for k in 1..n {
                if b_cur == f64::NEG_INFINITY {
                    break;
                }
                let b_next = (2.0 * k as f64 + 1.0) / ax * b_cur - b_prev;
                b_prev = b_cur;
                b_cur = b_next;
            }
            if ax >= n as f64 && b_cur.abs() < 0.01 * b_prev.abs() {
                spherical_near_zero(n, ax, sx, -cx)
            } else {
                b_cur
            }
        }
    };
    if x < 0.0 && n.is_multiple_of(2) {
        -v
    } else {
        v
    }
}

/// Modified Bessel K₀ via Eunomia. Requires finite x > 0.
/// Peak relative error was below 1.77e-15 on 55 reference values
/// with `0 < x < 700`.
#[must_use]
pub fn bessel_k0(x: f64) -> f64 {
    <f64 as RealField>::bessel_k0(x)
}

/// Modified Bessel K₁ via Eunomia. Requires finite x > 0.
/// Peak relative error was below 1.20e-14 on 55 reference values
/// with `0 < x < 700`.
#[must_use]
pub fn bessel_k1(x: f64) -> f64 {
    <f64 as RealField>::bessel_k1(x)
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
        // Reference values: 60-digit mpmath oracle (DLMF 10.32);
        // sampled fixtures live in tests/special_oracle.rs.
        for &(x, expected) in &[
            (0.1_f64, 2.427_069_024_702_017_f64),
            (1.0, 0.421_024_438_240_708_34),
            (2.0, 0.113_893_872_749_533_44),
            (3.0, 0.034_739_504_386_279_25),
            (5.0, 0.003_691_098_334_042_594_2),
            (10.0, 1.778_006_231_616_765_4e-5),
        ] {
            let error = ((bessel_k0(x) - expected) / expected).abs();
            assert!(error < 1e-13, "K0({x}) relative error {error}");
        }
    }

    #[test]
    fn bessel_k1_matches_reference_values() {
        // Reference values: 60-digit mpmath oracle (DLMF 10.32).
        for &(x, expected) in &[
            (0.1_f64, 9.853_844_780_870_606_f64),
            (1.0, 0.601_907_230_197_234_6),
            (2.0, 0.139_865_881_816_522_43),
            (3.0, 0.040_156_431_128_194_184),
            (5.0, 0.004_044_613_445_452_164),
            (10.0, 1.864_877_345_382_558_5e-5),
        ] {
            let error = ((bessel_k1(x) - expected) / expected).abs();
            assert!(error < 1e-13, "K1({x}) relative error {error}");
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
    fn bessel_k1_rejects_non_positive_arguments() {
        assert!(bessel_k1(0.0).is_nan());
        assert!(bessel_k1(-1.0).is_nan());
        assert!(bessel_k1(f64::NAN).is_nan());
        assert!(bessel_k1(f64::INFINITY).is_nan());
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
        assert_eq!(erf(0.0), 0.0);
        assert!((erf(1.0) - 0.842_700_792_949_714_9).abs() < 1e-15);
        assert_eq!(erf(6.0), 1.0); // saturated to f64 resolution
        assert_eq!(erf(-6.0), -1.0);
        assert_eq!(erf(-1.0) + erf(1.0), 0.0); // odd symmetry is exact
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
    fn jn_reference_values() {
        // Reference values: 60-digit mpmath oracle (the legacy kwavers
        // spot constants these replace were themselves off by up to
        // 4e-10 — inside their old 1e-8/1e-5 test tolerances, but not
        // at this one). Sampled fixtures live in
        // tests/special_oracle.rs.
        let v21 = jn(2, 1.0);
        let v32 = jn(3, 2.0);
        let v53 = jn(5, 3.0);
        assert!((v21 - 0.11490348493190048).abs() < 1e-12, "jn(2,1) off");
        assert!((v32 - 0.12894324947440205).abs() < 1e-12, "jn(3,2) off");
        assert!((v53 - 0.043028434877047584).abs() < 1e-12, "jn(5,3) off");
        assert_eq!(jn(0, 0.0), 1.0);
        assert_eq!(jn(5, 0.0), 0.0);
    }
}
