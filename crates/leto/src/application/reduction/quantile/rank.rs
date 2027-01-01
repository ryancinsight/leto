//! Exact type-7 rank metadata. A count need not fit in the sample format.
//! Split q into binary digits, multiply by the last index in radix 2^64,
//! then decide the brackets and nearest tie before rounding a weight.
//! The smallest bit of any sealed Eunomia float (including either word
//! of DoubleWord) is 2^-1074. Hence 17 words cover every fractional bit.
use super::Interpolation;
use eunomia::FloatElement;

const WORDS: usize = 1074usize.div_ceil(64);

#[derive(Clone, Copy)]
pub(super) struct Rank<T> {
    pub(super) index: usize,
    blend: Blend<T>,
}

#[derive(Clone, Copy)]
enum Blend<T> {
    Exact,
    Midpoint,
    Linear { weight: T, reverse: bool },
}

impl<T: FloatElement> Rank<T> {
    pub(super) fn new(mut q: T, last: usize, method: Interpolation) -> Self {
        let exact = |index| Self {
            index,
            blend: Blend::Exact,
        };
        if last == 0 || q == T::ZERO {
            return exact(0);
        }
        if q == T::ONE {
            return exact(last);
        }
        let mut words = [0u64; WORDS];
        // Doubling is exact and subtracting one from [1,2) is exact by Sterbenz.
        for word in &mut words {
            if q == T::ZERO {
                break;
            }
            for shift in (0..64).rev() {
                q = q + q;
                if q >= T::ONE {
                    *word |= 1 << shift;
                    q -= T::ONE;
                }
                if q == T::ZERO {
                    break;
                }
            }
        }
        debug_assert_eq!(q, T::ZERO);
        // Each product plus carry is at most (2^64-1)^2 + (2^64-1).
        let mut carry = 0u128;
        for word in words.iter_mut().rev() {
            let product = u128::from(*word) * (last as u128) + carry;
            *word = product as u64;
            carry = product >> 64;
        }
        let index = carry as usize; // floor(q * last) <= last
        if words.iter().all(|&w| w == 0) {
            return exact(index);
        }
        let top = 1 << 63;
        let reverse = words[0] >= top;
        let tie = words[0] == top && words[1..].iter().all(|&w| w == 0);
        match method {
            Interpolation::Lower => exact(index),
            Interpolation::Higher => exact(index + 1),
            Interpolation::Nearest => {
                exact(index + usize::from(reverse && (!tie || index % 2 == 1)))
            }
            Interpolation::Midpoint => Self {
                index,
                blend: Blend::Midpoint,
            },
            Interpolation::Linear => {
                // Use the distance from the nearer end to avoid cancellation
                // when a fraction just below one rounds to one.
                if reverse {
                    let mut add = true;
                    for word in words.iter_mut().rev() {
                        (*word, add) = (!*word).overflowing_add(u64::from(add));
                    }
                }
                Self {
                    index,
                    blend: Blend::Linear {
                        weight: fraction(words),
                        reverse,
                    },
                }
            }
        }
    }

    pub(super) fn needs_neighbor(self) -> bool {
        !matches!(self.blend, Blend::Exact)
    }

    pub(super) fn interpolate(self, low: T, high: T) -> T {
        let half = T::ONE / T::from_integer(2);
        let (weight, reverse) = match self.blend {
            Blend::Exact => return low,
            Blend::Midpoint => (half, false),
            Blend::Linear { weight, reverse } => {
                if low == T::ZERO && high == T::ZERO {
                    // Preserve the signed-zero result of the documented expression.
                    return low + weight * (high - low);
                }
                (weight, reverse)
            }
        };
        if !low.is_finite() || !high.is_finite() {
            // A finite-only error-free addition can turn an infinite endpoint
            // into NaN. Classify the logical operands before arithmetic.
            return T::fused_sum(&[low, high]);
        }
        // A DoubleWord sum can lose a low-word bit before scaling,
        // even for two normal endpoints below one. Keep the single-word
        // shortcut below. This type check folds away per instantiation.
        if weight == half
            && core::any::TypeId::of::<T>() == core::any::TypeId::of::<eunomia::DoubleWord>()
        {
            return T::fused_product_sum([low, high], [half, half], T::from_f64(-0.0));
        }
        if weight == half
            && ((low <= T::ZERO && high >= T::ZERO)
                || (low.abs() <= T::ONE && high.abs() <= T::ONE))
        {
            // Opposite signs cannot overflow. Within the unit interval
            // the sum is bounded by two in every supported format.
            // This includes the normal/subnormal boundary where
            // independently halving endpoints can lose a bit (#407).
            // A sum smaller than twice the normal threshold is exact
            // in minimum quanta. Above that, scaling by 1/2 is exact.
            return (low + high).scale_binary(-1);
        }
        let (base, other) = if reverse { (high, low) } else { (low, high) };
        // Avoid forming a possibly overflowing endpoint difference.
        T::fused_product_difference([other, base], [weight, weight], base)
    }
}

/// Add descending powers exactly until the first half-ulp. At that
/// point a nonzero suffix breaks the tie upward. With no suffix the
/// scalar addition itself resolves ties to even.
fn fraction<T: FloatElement>(words: [u64; WORDS]) -> T {
    let mut sum = T::ZERO;
    let mut unit = T::ONE;
    let two = T::from_integer(2);
    for (i, &word) in words.iter().enumerate() {
        for shift in (0..64).rev() {
            if word & (u64::MAX >> (63 - shift)) == 0 && words[i + 1..].iter().all(|&w| w == 0) {
                return sum;
            }
            unit = unit / two;
            let bit = 1u64 << shift;
            let next = sum + unit;
            if next - sum != unit {
                if word & bit == 0 {
                    return sum;
                }
                let sticky = word & (bit - 1) != 0 || words[i + 1..].iter().any(|&w| w != 0);
                return if sticky { sum + (unit + unit) } else { next };
            }
            if word & bit != 0 {
                sum = next;
            }
        }
    }
    sum
}
