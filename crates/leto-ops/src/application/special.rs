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
//! | [Error function](crate::application::special::erf) | Gaussian error function |
//! | [J₀](crate::application::special::j0), [J₁](crate::application::special::j1), [Jₙ](crate::application::special::jn) | Bessel functions of the first kind |
//! | [K₀](crate::application::special::bessel_k0), [K₁](crate::application::special::bessel_k1) | Modified Bessel functions of the second kind |
//! | [jₙ](crate::application::special::spherical_bessel_j), [yₙ](crate::application::special::spherical_bessel_y) | Spherical Bessel functions of the first and second kind |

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
#[must_use]
pub fn erf(x: f64) -> f64 {
    <f64 as FloatElement>::erf(x)
}

/// Cylindrical J₀ via Eunomia. Nonfinite arguments return NaN.
#[must_use]
pub fn j0(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    <f64 as RealField>::bessel_j0(x)
}

/// Cylindrical J₁ via Eunomia. Nonfinite arguments return NaN.
#[must_use]
pub fn j1(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    <f64 as RealField>::bessel_j1(x)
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
/// (see [`jn_miller`]). Returns exact 0 for n ≥ 1 at x = 0; negative
/// arguments follow the parity `Jₙ(−x) = (−1)ⁿ Jₙ(x)`.
///
/// Measured against a 60-digit mpmath oracle on the 12,024-point
/// check grid (leto #593): max amplitude-scaled error 9.2e-15 over
/// all regimes, including `x > 2n` — where the retired implementation
/// returned values with the wrong sign (at (2, 55.08): −0.0870 for the
/// true +0.0646).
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
/// **SSOT (kwavers #2076):** this pair lives here so consumers
/// (kwavers' Mie scattering) call it instead of keeping private
/// copies — kwavers' upward-recurrence copy was catastrophically
/// wrong for `x ≲ n` (median relative error 1.4e168 at `x ≤ 1`,
/// `n ≥ 10`). Program: power series for `|x| ≤ 2`, upward recurrence
/// for `n ≤ |x|`, Miller downward recurrence for `n > |x|`. Negative
/// arguments follow the parity `jₙ(−x) = (−1)ⁿ jₙ(x)`; `jₙ(0)` is
/// `1` for `n = 0` and `0` otherwise.
///
/// Measured against a 60-digit mpmath oracle on the 9,884-point
/// check grid: max amplitude-scaled error 3.0e-15 outside underflow
/// (acceptance ≤ 1e-12), including `(26, 1e-6)`, where the retired
/// kwavers copy returned overflow-scale garbage.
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
/// Upward recurrence from `y₀ = −cos x / x`,
/// `y₁ = −cos x / x² − sin x / x` is stable in **all** regimes
/// (`yₙ` is the dominant solution of the recurrence — the asymmetry
/// that makes its `jₙ` twin fail). Negative arguments follow
/// `yₙ(−x) = (−1)ⁿ⁺¹ yₙ(x)`. `yₙ` diverges at the origin:
/// `yₙ(0) = −∞`.
///
/// Measured against a 60-digit mpmath oracle on the 9,883-point
/// check grid: max relative error 5.2e-13 outside overflow
/// (acceptance ≤ 1e-12).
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

// Temporary binary64 kernels pending registry availability of Eunomia #380.
fn cheb_eval(coeffs: &[f64], a: f64, b: f64, x: f64) -> f64 {
    let t = (2.0 * x - a - b) / (b - a);
    let mut b1 = 0.0_f64;
    let mut b2 = 0.0_f64;
    for &c in coeffs[1..].iter().rev() {
        let b0 = 2.0 * t * b1 - b2 + c;
        b2 = b1;
        b1 = b0;
    }
    t * b1 - b2 + coeffs[0]
}
const K0_CHEB_2_6: [f64; 23] = [
    1.2144244327334908,
    0.018441889040600533,
    -0.004415529283632436,
    0.0010661900872526498,
    -0.00025935387254484506,
    6.34987419862766e-05,
    -1.5635869495638723e-05,
    3.869764231775658e-06,
    -9.620888286356355e-07,
    2.401656794021556e-07,
    -6.017236633084835e-08,
    1.5125942881345773e-08,
    -3.813779732436831e-09,
    9.642323164893674e-10,
    -2.4439922988902916e-10,
    6.208992047806033e-11,
    -1.5807628623092174e-11,
    4.032432018996075e-12,
    -1.0305434212403594e-12,
    2.6388268387089074e-13,
    -6.793537507638773e-14,
    1.851773289907475e-14,
    -4.465798567575092e-15,
];

const K0_CHEB_6_10: [f64; 21] = [
    1.2344253381912125,
    0.00450461746889009,
    -0.00053870443003525,
    6.459613955068283e-05,
    -7.764833182304414e-06,
    9.35499705299681e-07,
    -1.1294485487447665e-07,
    1.3662607299426627e-08,
    -1.6557123791723557e-09,
    2.0098616110954321e-10,
    -2.4435900642276982e-11,
    2.9752746651997943e-12,
    -3.6276212608324024e-13,
    4.428699517598064e-14,
    -5.413228159776321e-15,
    6.624171685008344e-16,
    -8.114725129188955e-17,
    9.95081343954428e-18,
    -1.2216787836610625e-18,
    1.5232665682374925e-19,
    -1.845117594691573e-20,
];

const K0_CHEB_10_18: [f64; 23] = [
    1.2421096002963201,
    0.003146072446958931,
    -0.0004421904165724402,
    6.221829889492807e-05,
    -8.763340406056103e-06,
    1.23549345917812e-06,
    -1.743446678265376e-07,
    2.4623748080753764e-08,
    -3.4806326240794268e-09,
    4.923833205302843e-10,
    -6.970651647841693e-11,
    9.875366104293479e-12,
    -1.4000021036170117e-12,
    1.9860337663931116e-13,
    -2.819127160748721e-14,
    4.0040659074124506e-15,
    -5.690303254032233e-16,
    8.09109008999917e-17,
    -1.1510827731783278e-17,
    1.638431715795793e-18,
    -2.334170300895929e-19,
    3.391739633771035e-20,
    -4.738153149531976e-21,
];

const K1_CHEB_2_6: [f64; 23] = [
    1.3779556420249564,
    -0.062474860147378866,
    0.0157596655631525,
    -0.0039973639363107055,
    0.0010186596093473932,
    -0.0002606302912909876,
    6.69153544835566e-05,
    -1.7232093582485982e-05,
    4.449393992824956e-06,
    -1.1515417466206625e-06,
    2.986490044310841e-07,
    -7.759767134923244e-08,
    2.0195759379058246e-08,
    -5.26410712387749e-09,
    1.3739817409381958e-09,
    -3.5906704628158856e-10,
    9.394243773166394e-11,
    -2.460363576381552e-11,
    6.449999771366524e-12,
    -1.692882822888692e-12,
    4.465237018252486e-13,
    -1.2486609034266228e-13,
    3.071170655311939e-14,
];

const K1_CHEB_6_10: [f64; 21] = [
    1.3117180581638581,
    -0.014328037326286916,
    0.001760933307744794,
    -0.00021680051071790526,
    2.673429514988521e-05,
    -3.3014650457272043e-06,
    4.0824420679400595e-07,
    -5.054297988185346e-08,
    6.26450366499339e-09,
    -7.772481359363512e-10,
    9.652640374978333e-11,
    -1.1998189074865245e-11,
    1.492592291783184e-12,
    -1.858223972574294e-13,
    2.3150698329999694e-14,
    -2.8861518553164964e-15,
    3.600352543914977e-16,
    -4.493932568564214e-17,
    5.613707223570346e-18,
    -7.1223786748665575e-19,
    8.766835129943307e-20,
];

const K1_CHEB_10_18: [f64; 23] = [
    1.2875480572889162,
    -0.00977886502590339,
    0.0013977114009640856,
    -0.00019991860489586624,
    2.8613880084400032e-05,
    -4.097990026866228e-06,
    5.872456820640879e-07,
    -8.419940417231584e-08,
    1.2078835389413674e-08,
    -1.7336267807395537e-09,
    2.4893687229334975e-10,
    -3.576146902155521e-11,
    5.139538990361256e-12,
    -7.389355534675051e-13,
    1.0628061790771458e-13,
    -1.5291806563258684e-14,
    2.2009662111139685e-15,
    -3.168917510681333e-16,
    4.5639945458357255e-17,
    -6.575269618441827e-18,
    9.479532451107768e-19,
    -1.394269521343965e-19,
    1.969390772243867e-20,
];

/// Euler–Mascheroni constant γ.
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

/// `(K₀(x), K₁(x))` for `0 < x ≤ 2` from the power series
/// (DLMF 10.25.2 / 10.31.1): with `z = x²/4` and `L = ln(x/2) + γ`,
/// `K₀ = −L·I₀ + Σₖ Hₖ zᵏ/(k!)²` and
/// `K₁ = −K₀′ = I₀/x + L·I₁ − (x/2)·Σₖ≥₁ Hₖ zᵏ⁻¹/(k!(k−1)!)`,
/// all four sums advanced by simultaneous recurrence. No cancellation
/// beyond the intrinsic conditioning of the formulas.
fn bessel_k_series(x: f64) -> (f64, f64) {
    let z = x * x / 4.0;
    let l = (x.ln() - core::f64::consts::LN_2) + EULER_GAMMA;
    let mut t = 1.0_f64; // z^k/(k!)^2
    let mut i0 = 1.0_f64;
    let mut s = 0.0_f64; // Σ H_k t_k
    let mut h = 0.0_f64; // H_k
    let mut v = 1.0_f64; // z^k/(k!(k+1)!)
    let mut i1s = 1.0_f64;
    let mut w = 1.0_f64; // z^(k-1)/(k!(k-1)!), k = 1
    let mut hk = 1.0_f64; // H_1
    let mut sp = 1.0_f64; // Σ_{k>=1} H_k w_k
    for k in 1..=100usize {
        let kf = k as f64;
        h += 1.0 / kf;
        t *= z / (kf * kf);
        i0 += t;
        s += h * t;
        v *= z / (kf * (kf + 1.0));
        i1s += v;
        if k >= 2 {
            hk += 1.0 / kf;
            w *= z / ((kf - 1.0) * kf);
            sp += hk * w;
        }
        if k >= 2 && t.abs() <= 1e-19 && v.abs() <= 1e-19 && (hk * w).abs() <= 1e-19 {
            break;
        }
    }
    let i1 = (x / 2.0) * i1s;
    (-l * i0 + s, i0 / x + l * i1 - (x / 2.0) * sp)
}

/// `K_ν(x)` for `x ≥ 18` from the Hankel asymptotic expansion
/// `K_ν(x) ~ √(π/(2x))·e^{−x}·Σₖ aₖ/xᵏ` with
/// `aₖ = aₖ₋₁(4ν² − (2k−1)²)/(8k)` generated at runtime and
/// near-optimal truncation (the sum stops before the first growing
/// term). At the `x = 18` entry the least term is ~1.5e-17 relative.
fn bessel_k_asym(x: f64, nu: f64) -> f64 {
    use core::f64::consts::PI;
    let four_nu2 = 4.0 * nu * nu;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for k in 1..=200usize {
        let kf = k as f64;
        let next = term * (four_nu2 - (2.0 * kf - 1.0) * (2.0 * kf - 1.0)) / (8.0 * kf * x);
        if next.abs() >= term.abs() {
            break; // least term reached: near-optimal truncation
        }
        sum += next;
        term = next;
        if term.abs() <= 1e-18 * sum {
            break;
        }
    }
    let half = (-0.5 * x).exp();
    ((PI / (2.0 * x)).sqrt() * sum * half) * half
}

/// Shared driver for both orders: series for
/// `x ≤ 2`, Chebyshev tables of `K_ν(x)·eˣ·√x` on `[2, 6]`, `[6, 10]`,
/// `[10, 18]`, Hankel asymptotic above. Non-positive and non-finite
/// arguments return `NaN` (`K_ν` diverges at the origin and is
/// undefined for `x ≤ 0`).
fn bessel_k(x: f64, one: bool) -> f64 {
    if x.is_nan() || x <= 0.0 || x == f64::INFINITY {
        return f64::NAN;
    }
    if x <= 2.0 {
        let (k0, k1) = bessel_k_series(x);
        return if one { k1 } else { k0 };
    }
    if x >= 18.0 {
        return bessel_k_asym(x, if one { 1.0 } else { 0.0 });
    }
    let scaled = match (one, x <= 6.0, x <= 10.0) {
        (false, true, _) => cheb_eval(&K0_CHEB_2_6, 2.0, 6.0, x),
        (false, false, true) => cheb_eval(&K0_CHEB_6_10, 6.0, 10.0, x),
        (false, false, false) => cheb_eval(&K0_CHEB_10_18, 10.0, 18.0, x),
        (true, true, _) => cheb_eval(&K1_CHEB_2_6, 2.0, 6.0, x),
        (true, false, true) => cheb_eval(&K1_CHEB_6_10, 6.0, 10.0, x),
        (true, false, false) => cheb_eval(&K1_CHEB_10_18, 10.0, 18.0, x),
    };
    scaled * (-x).exp() / x.sqrt()
}

/// Modified Bessel K₀. Requires finite x > 0.
#[must_use]
pub fn bessel_k0(x: f64) -> f64 {
    bessel_k(x, false)
}

/// Modified Bessel K₁. Requires finite x > 0.
#[must_use]
pub fn bessel_k1(x: f64) -> f64 {
    bessel_k(x, true)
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
