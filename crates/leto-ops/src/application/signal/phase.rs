//! Canonical phase-angle utilities.
//!
//! Phase differences must be compared on the circle, where `θ` and `θ` plus a
//! whole number of turns are identical. This module is the SSOT for wrapping
//! to the principal interval, used by FWI misfit functions, PINN phase losses,
//! and beamforming.

use aequitas::systems::si::quantities::Angle;
use aequitas::systems::si::units::Degree;

/// One full turn, in the radian base unit of [`Angle`].
///
/// aequitas has no turn unit. A circle is 360 [`Degree`], and that unit's
/// scale is the defining ratio `π / 180`, so this is the base-unit length of
/// one revolution without a handwritten `2π`.
#[inline]
fn full_turn_radians() -> f64 {
    Angle::from_unit::<Degree>(360.0).into_base()
}

/// Wrap a phase angle to the principal interval `(−π, π]`.
///
/// For any finite `θ`, the result differs from `θ` by a whole number of turns
/// and lies in `(−π, π]`. The implementation uses `rem_euclid` on the radian
/// base (branch-free, exact for finite inputs) rather than iterative
/// subtraction of turns.
#[must_use]
#[inline]
pub fn wrap_to_pi(theta: Angle<f64>) -> Angle<f64> {
    let full_turn = full_turn_radians();
    let half_turn = Angle::from_unit::<Degree>(180.0).into_base();
    let wrapped = theta.into_base().rem_euclid(full_turn);
    let principal = if wrapped > half_turn {
        wrapped - full_turn
    } else {
        wrapped
    };
    Angle::from_base(principal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn radians(theta: f64) -> f64 {
        wrap_to_pi(Angle::from_base(theta)).into_base()
    }

    #[test]
    fn wraps_into_principal_interval() {
        let full_turn = full_turn_radians();
        for k in -5..=5_i32 {
            for &base in &[-3.0, -1.0, 0.0, 0.5, 2.9, PI - 0.01] {
                let theta = base + full_turn * f64::from(k);
                let w = radians(theta);
                assert!(
                    w > -PI - 1e-9 && w <= PI + 1e-9,
                    "wrap_to_pi({theta}) = {w} outside (-π, π]"
                );
                let diff = (w - theta) / full_turn;
                assert!(
                    (diff - diff.round()).abs() < 1e-9,
                    "wrap changed angle modulo one turn: {theta} -> {w}"
                );
            }
        }
    }

    #[test]
    fn fixed_points_and_boundaries() {
        let full_turn = full_turn_radians();
        assert!(radians(0.0).abs() < 1e-12);
        assert!((radians(0.5) - 0.5).abs() < 1e-12);
        assert!((radians(-0.5) + 0.5).abs() < 1e-12);
        assert!((radians(PI) - PI).abs() < 1e-9);
        assert!((radians(-PI) - PI).abs() < 1e-9);
        assert!((radians(full_turn - 0.1) + 0.1).abs() < 1e-9);
    }

    #[test]
    fn degree_half_turn_matches_pi() {
        let half_turn = wrap_to_pi(Angle::from_unit::<Degree>(180.0)).into_base();
        assert!((half_turn - PI).abs() < 1e-12);
        let negative = wrap_to_pi(Angle::from_unit::<Degree>(-180.0)).into_base();
        assert!((negative - PI).abs() < 1e-9);
    }
}
