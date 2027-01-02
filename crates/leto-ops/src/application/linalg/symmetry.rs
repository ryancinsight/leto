//! Shared finiteness and symmetry validation for symmetric linear factorizations.

use crate::application::linalg::thresholds::machine_epsilon;
use crate::domain::real::RealScalar;
use leto::{LetoError, Result};

/// Validates that a row-major `n × n` matrix contains only finite values and
/// is symmetric within `4 * machine_epsilon::<T>() * max_abs`.
///
/// Returns `max_abs` (the ∞-norm element scale) so callers such as UDU can
/// derive their pivot floor from the same pass. Multiplying `4` by
/// `machine_epsilon` first keeps the relative tolerance `< 1` across every
/// floating-point format (`f64`, `f32`, `F16`, `Bf16`), avoiding overflow even
/// when `max_abs == T::MAX`.
pub(crate) fn validate_symmetric_finite<T: RealScalar>(
    a: &[T],
    n: usize,
    caller: &str,
) -> Result<T> {
    debug_assert_eq!(a.len(), n * n);
    let mut scale = T::ZERO;
    for &value in a {
        if !value.is_finite() {
            return Err(LetoError::StorageError {
                reason: format!("{caller} input contains a non-finite value"),
            });
        }
        if value.abs() > scale {
            scale = value.abs();
        }
    }
    let rel_tol = T::from_count(4).mul(machine_epsilon::<T>());
    let sym_tol = scale.mul(rel_tol);
    for i in 0..n {
        for j in (i + 1)..n {
            if a[i * n + j].sub(a[j * n + i]).abs() > sym_tol {
                return Err(LetoError::StorageError {
                    reason: format!("{caller} requires a symmetric matrix"),
                });
            }
        }
    }
    Ok(scale)
}
