//! Unary Bessel operations evaluate Eunomia's [`RealField`] methods.
//! J₀ and J₁ lanes retain the libm route. The scalar binary64 functions
//! use Eunomia's local expansions away from roots on 2 ≤ |x| < 32,
//! so their last bits can differ. Binary64 K₀ uses the same kernel for
//! lanes and scalars. The f32 lane retains the A&S approximation.
//! GPU dialects evaluate separate shader implementations.

use super::contract::UnaryOp;
use crate::domain::RealScalar;
use eunomia::RealField;

/// Bessel function of the first kind J0 operation marker.
///
/// Zero-sized: evaluates [`RealField::bessel_j0`] in lane precision
/// with libm semantics, including near the zeros.
#[derive(Clone, Copy, Debug, Default)]
pub struct J0Op;
impl crate::private::Sealed for J0Op {}
impl<T: RealScalar + RealField> UnaryOp<T> for J0Op {
    #[inline(always)]
    fn apply(&self, x: T) -> T {
        x.bessel_j0()
    }
}
/// Bessel function of the first kind J1 operation marker.
///
/// Zero-sized: evaluates [`RealField::bessel_j1`] in lane precision
/// with the same libm routing as [`J0Op`].
#[derive(Clone, Copy, Debug, Default)]
pub struct J1Op;
impl crate::private::Sealed for J1Op {}
impl<T: RealScalar + RealField> UnaryOp<T> for J1Op {
    #[inline(always)]
    fn apply(&self, x: T) -> T {
        x.bessel_j1()
    }
}
/// Modified Bessel function of the second kind K0 operation marker.
///
/// Zero-sized: evaluates [`RealField::bessel_k0`] in lane precision
/// and shares the scalar [`bessel_k0`](crate::application::special::bessel_k0)
/// implementation for binary64.
#[derive(Clone, Copy, Debug, Default)]
pub struct K0Op;
impl crate::private::Sealed for K0Op {}
impl<T: RealScalar + RealField> UnaryOp<T> for K0Op {
    #[inline(always)]
    fn apply(&self, x: T) -> T {
        x.bessel_k0()
    }
}
