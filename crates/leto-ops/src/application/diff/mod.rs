//! Finite-difference differentiation schemes for 1-D arrays.
//!
//! SSOT for generic scalar finite-difference operators in the Atlas stack.
//! All operators are generic over `T: RealField`.
//!
//! ## Schemes
//!
//! | Scheme | Order | Notes |
//! |--------|-------|-------|
//! | `Forward` | 1st | One-sided, uses forward stencil |
//! | `Backward` | 1st | One-sided, uses backward stencil |
//! | `Central` | 2nd | Symmetric; preferred for interior points |
//! | `ForwardSecondOrder` | 2nd | Three-point one-sided forward |
//! | `BackwardSecondOrder` | 2nd | Three-point one-sided backward |
//!
//! ## Boundary handling
//!
//! At the boundary points where the primary stencil would go out-of-range,
//! all operators fall back to the nearest-equivalent one-sided scheme of the
//! same (or lower) accuracy.

pub mod finite_difference;
mod schemes;
mod spacing;
pub mod three_dimensional;

pub use finite_difference::FiniteDifference;
pub use schemes::FiniteDifferenceScheme;
pub use spacing::{InverseSpacing3, Spacing3};
pub use three_dimensional::{
    central_first_derivative_coefficients, staggered_first_derivative_coefficients, Axis,
    FiniteDifference3D, FiniteDifference3DScheme, InvalidYeeLayout, PlaneWindow, PlaneWindowMut,
    StaggeredLeapfrog3D, TapCoefficients, YeeCurl, YeeWall, MAX_HALF_ORDER,
};
