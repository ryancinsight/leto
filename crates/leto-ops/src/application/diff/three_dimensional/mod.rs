//! Generic 3-D finite-difference operators.
//!
//! SSOT extension of the 1-D [`FiniteDifference`](super::FiniteDifference) and
//! the 2-D [`crate::laplacian_2d_into`] operators to three spatial dimensions.
//! Replaces the per-consumer FD kernels previously duplicated in
//! `kwavers-math`, `cfd-math`, and `helios-imaging`.
//!
//! The provider covers the families the FDTD / acoustic / CFD / RT kernels
//! actually call:
//!
//! | Scheme | Order | Stencil | dst shape on diff axis |
//! |--------|-------|---------|------------------------|
//! | [`FiniteDifference3DScheme::CentralSecondOrder`] | O(Δx²) 3-point | symmetric interior | matches `field` |
//! | [`FiniteDifference3DScheme::CentralFourthOrder`] | O(Δx⁴) 5-point + 2nd/1st fall-back, any axis length | matches `field` |
//! | [`FiniteDifference3DScheme::CentralSixthOrder`] | O(Δx⁶) 7-point + 4th/2nd/1st fall-back | matches `field` |
//! | [`FiniteDifference3DScheme::StaggeredForward`] | O(Δx) Yee face | one cell smaller |
//! | [`FiniteDifference3DScheme::StaggeredBackward`] | O(Δx) cell-on-integer-grid | matches `field` |
//!
//! Stencils read a borrowed field and write to a caller-owned mutable view.
//! For `x³ + y − z`, the fourth-order interior recovers `3x²`. At the two
//! adjacent points the centered second-order difference gives `3x² + Δx²`.
//! The endpoints use one-sided secants, giving `3x² ± 3x Δx + Δx²`
//! with the plus sign on the left.
//!
//! ```rust
//! use aequitas::systems::si::{quantities::Length, units::Millimeter};
//! use leto::Array3;
//! use leto_ops::{FiniteDifference3D, Spacing3};
//!
//! let spacing = Spacing3::new(
//!     Length::from_unit::<Millimeter>(250.0_f64),
//!     Length::from_base(0.5),
//!     Length::from_base(2.0),
//! );
//! let op = FiniteDifference3D::central_fourth_order(spacing)?;
//! let shape = [7, 2, 2];
//! let field = Array3::from_shape_fn(shape, |[i, j, k]| {
//!     let x = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5][i];
//!     x * x * x + [0.0, 0.5][j] - [0.0, 2.0][k]
//! });
//! let mut gradient = Array3::from_elem(shape, f64::NAN);
//! op.apply_x_into(field.view(), &mut gradient.view_mut())?;
//! let expected = [0.0625, 0.25, 0.75, 1.6875, 3.0, 4.75, 5.6875];
//! for (i, slope) in expected.into_iter().enumerate() {
//!     for j in 0..2 {
//!         for k in 0..2 {
//!             assert_eq!(gradient[[i, j, k]], slope);
//!         }
//!     }
//! }
//! # Ok::<(), leto::LetoError>(())
//! ```

use eunomia::FloatElement;

mod adjoint;
mod central;
mod checks;
mod coefficients;
mod fourth_order;
mod leapfrog;
mod operator;
mod staggered;
#[cfg(test)]
mod tests;
mod window;

#[inline]
pub(super) fn f<T: FloatElement>(v: f64) -> T {
    T::from_f64(v)
}

/// Stencil family + kernel ordering for [`FiniteDifference3D`].
///
/// Variant naming follows the FDTD / CFD cell-sweep vocabulary. Note that
/// [`Self::StaggeredBackward`] is the kwavers-side convention: dst shape
/// matches `field.shape` (the integer-cell arrangement rather than the
/// half-cell staggered arrangement), and `i=0` falls back to a forward
/// difference. This preserves the kwavers-side Yee-coupling solver contract
/// bit-equivalent to the previous `StaggeredGridOperator::apply_backward_*_into`
/// kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FiniteDifference3DScheme {
    /// Second-order central difference `dst = (f[i+1] − f[i−1]) / (2Δ)`.
    CentralSecondOrder,
    /// Fourth-order central `dst = (−f[i+2] + 8f[i+1] − 8f[i−1] + f[i−2]) / (12Δ)`.
    CentralFourthOrder,
    /// Sixth-order central:
    /// `dst = (−f[i−3] + 9f[i−2] − 45f[i−1] + 45f[i+1] − 9f[i+2] + f[i+3]) / (60Δ)`.
    CentralSixthOrder,
    /// Yee staggered forward face derivative:
    /// `dst[i,j,k] = (f[i+1,j,k] − f[i,j,k]) / Δ`. `dst` has one fewer cell on
    /// the differentiated axis.
    StaggeredForward,
    /// Yee coupling-field backward sweep (kwavers-side convention):
    /// `dst[0,j,k] = (f[1,j,k] − f[0,j,k]) / Δ` (forward fall-back at `i=0`),
    /// `dst[i>0,j,k] = (f[i,j,k] − f[i−1,j,k]) / Δ`. `dst` shape matches `field`.
    StaggeredBackward,
}

pub use coefficients::{
    central_first_derivative_coefficients, staggered_first_derivative_coefficients,
    TapCoefficients, MAX_HALF_ORDER,
};
pub use leapfrog::{Axis, InvalidYeeLayout, StaggeredLeapfrog3D, YeeCurl, YeeWall};
pub use operator::FiniteDifference3D;
pub use window::{PlaneWindow, PlaneWindowMut};
