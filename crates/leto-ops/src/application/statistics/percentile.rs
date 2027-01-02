//! Distribution percentile ranges.

use eunomia::{convert::IntegerTarget, FloatElement, RealField};

/// Inter-percentile range P95 − P05 of a value distribution.
///
/// Returns `T::ZERO` for fewer than 2 samples, and `NaN` if any sample is
/// `NaN`.
#[must_use]
pub fn percentile_range<T: RealField>(mut values: Vec<T>) -> T {
    if values.len() < 2 {
        return T::ZERO;
    }
    if values.iter().any(|value| value.is_nan()) {
        return T::from_f64(f64::NAN);
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let last = values.len() - 1;
    // Nearest-rank indices: round in `f64` (half away from zero, as before),
    // then convert the already-integral value exactly.
    let last_f = f64::from_count(last);
    let p05 = values[usize::from_truncated((0.05 * last_f).round())];
    let p95 = values[usize::from_truncated((0.95 * last_f).round())];
    p95 - p05
}

#[cfg(test)]
mod tests {
    use super::percentile_range;

    #[test]
    fn percentile_range_monotone() {
        let v: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let r = percentile_range(v);
        assert!(r > 0.0 && r <= 9.0);
    }

    #[test]
    fn percentile_range_single_element() {
        assert_eq!(percentile_range(vec![42.0_f64]), 0.0_f64);
    }

    #[test]
    fn percentile_range_returns_nan_without_panicking_for_various_lengths_and_positions() {
        for len in [2usize, 5, 20, 32, 64] {
            for pos in [0usize, 1, len / 2, len - 1] {
                let mut v: Vec<f64> = (0..len).map(|i| (len - i) as f64).collect();
                v[pos] = f64::NAN;
                assert!(
                    percentile_range(v).is_nan(),
                    "expected NaN for len={len}, pos={pos}"
                );
            }
        }
        let mut mixed: Vec<f32> = (0..25).map(|i| i as f32).collect();
        mixed[0] = f32::NAN;
        mixed[12] = f32::NAN;
        mixed[24] = f32::NAN;
        assert!(percentile_range(mixed).is_nan());
        assert!(percentile_range(vec![f64::NAN; 24]).is_nan());
    }
}
