//! Phase-shift correlation and its inverse.

use aequitas::systems::si::quantities::Angle;
use eunomia::RealField;

/// Pearson correlation of same-frequency sinusoids separated by phase.
///
/// For `A(t) = sin(omega t)` and `B(t) = sin(omega t + phi)`, the Pearson
/// coefficient is `cos(phi)`. Each phase is an [`Angle`]; the cosine uses the
/// radian base unit.
///
/// # Errors
///
/// Returns an error when any phase value is non-finite.
pub fn phase_shift_correlation_curve<T: RealField>(phase: &[Angle<T>]) -> Result<Vec<T>, String> {
    if let Some((index, value)) = phase
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.into_base().is_finite())
    {
        return Err(format!("phase[{index}] must be finite, got {value:?}"));
    }

    Ok(phase
        .iter()
        .copied()
        .map(|phase| phase.into_base().cos())
        .collect())
}

/// Phase error of a target same-frequency sinusoid correlation.
///
/// This is the inverse of `r(phi) = cos(phi)` over `0 <= phi <= pi`, as an
/// [`Angle`]. Degrees are `in_unit::<Degree>()`, not a separate numeric return.
///
/// # Errors
///
/// Returns an error when `correlation` is non-finite or outside `[-1, 1]`.
pub fn phase_error_for_correlation<T: RealField>(correlation: T) -> Result<Angle<T>, String> {
    if !correlation.is_finite() {
        return Err(format!("correlation must be finite, got {correlation:?}"));
    }
    if correlation < -T::ONE || correlation > T::ONE {
        return Err(format!(
            "correlation must be in [-1, 1], got {correlation:?}"
        ));
    }

    Ok(Angle::from_base(correlation.acos()))
}

#[cfg(test)]
mod tests {
    use super::{phase_error_for_correlation, phase_shift_correlation_curve};
    use aequitas::systems::si::quantities::Angle;
    use aequitas::systems::si::units::Degree;

    #[test]
    fn phase_shift_correlation_curve_matches_theorem_samples() {
        use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4};
        let phase = [
            Angle::from_base(0.0),
            Angle::from_base(FRAC_PI_4),
            Angle::from_base(FRAC_PI_2),
        ];
        let observed = phase_shift_correlation_curve(&phase).unwrap();
        let expected = [1.0, FRAC_1_SQRT_2, 0.0];

        for (actual, expected) in observed.iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= 2.0 * f64::EPSILON,
                "actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn phase_shift_correlation_curve_rejects_nonfinite_phase() {
        let err =
            phase_shift_correlation_curve(&[Angle::from_base(0.0), Angle::from_base(f64::NAN)])
                .unwrap_err();
        assert!(err.contains("phase[1] must be finite"));
    }

    #[test]
    fn phase_error_for_correlation_matches_inverse_theorem() {
        let observed = phase_error_for_correlation(0.99).unwrap();
        let expected = 0.99_f64.acos().to_degrees();

        assert!((observed.in_unit::<Degree>() - expected).abs() <= f64::EPSILON);
        assert_eq!(
            phase_error_for_correlation(1.0)
                .unwrap()
                .in_unit::<Degree>(),
            0.0
        );
        assert_eq!(
            phase_error_for_correlation(-1.0)
                .unwrap()
                .in_unit::<Degree>(),
            180.0
        );
        assert_eq!(
            phase_error_for_correlation(-1.0).unwrap().into_base(),
            (-1.0_f64).acos()
        );
    }

    #[test]
    fn phase_error_for_correlation_rejects_invalid_correlation() {
        let high = phase_error_for_correlation(1.01).unwrap_err();
        assert!(high.contains("correlation must be in [-1, 1]"));

        let nonfinite = phase_error_for_correlation(f64::INFINITY).unwrap_err();
        assert!(nonfinite.contains("correlation must be finite"));
    }
}
