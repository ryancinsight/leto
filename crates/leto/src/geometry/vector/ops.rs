//! Arithmetic operators for [`Vector`].
//!
//! Element-wise operators build the result with [`core::array::from_fn`] — one
//! const-generic expression each, no hand-rolled loops — and monomorphize to
//! the same code as a fixed-width implementation.
//!
//! Both operands carry the same dimension and frame. A length does not add to
//! a dimensionless vector, and an LPS vector does not add to a k-j-i vector.

use super::Vector;
use crate::geometry::frame::CoordinateFrame;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

impl<T: Add<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> Add for Vector<T, N, D, F> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::from_array(core::array::from_fn(|i| self.data[i] + rhs.data[i]))
    }
}

impl<T: Sub<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> Sub for Vector<T, N, D, F> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self::from_array(core::array::from_fn(|i| self.data[i] - rhs.data[i]))
    }
}

impl<T: Neg<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> Neg for Vector<T, N, D, F> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self::from_array(core::array::from_fn(|i| -self.data[i]))
    }
}

impl<T: Mul<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> Mul<T>
    for Vector<T, N, D, F>
{
    type Output = Self;
    /// Scalar multiplication. The scalar is dimensionless; the dimension and
    /// frame of `self` are unchanged.
    #[inline(always)]
    fn mul(self, scalar: T) -> Self {
        Self::from_array(core::array::from_fn(|i| self.data[i] * scalar))
    }
}

impl<T: Div<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> Div<T>
    for Vector<T, N, D, F>
{
    type Output = Self;
    /// Scalar division. The scalar is dimensionless; the dimension and frame
    /// of `self` are unchanged.
    #[inline(always)]
    fn div(self, scalar: T) -> Self {
        Self::from_array(core::array::from_fn(|i| self.data[i] / scalar))
    }
}

impl<T: Add<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> AddAssign
    for Vector<T, N, D, F>
{
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<T: Sub<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> SubAssign
    for Vector<T, N, D, F>
{
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<T: Mul<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> MulAssign<T>
    for Vector<T, N, D, F>
{
    #[inline(always)]
    fn mul_assign(&mut self, scalar: T) {
        *self = *self * scalar;
    }
}

impl<T: Div<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> DivAssign<T>
    for Vector<T, N, D, F>
{
    #[inline(always)]
    fn div_assign(&mut self, scalar: T) {
        *self = *self / scalar;
    }
}

impl<T: Mul<Output = T> + Copy, const N: usize, D, F: CoordinateFrame> Vector<T, N, D, F> {
    /// Element-wise (Hadamard) product `aᵢ · bᵢ`.
    #[inline(always)]
    pub fn component_mul(self, rhs: Self) -> Self {
        Self::from_array(core::array::from_fn(|i| self.data[i] * rhs.data[i]))
    }
}

impl<T: Copy + Default + Add<Output = T>, const N: usize, D, F: CoordinateFrame>
    core::iter::Sum<Self> for Vector<T, N, D, F>
{
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |acc, v| acc + v)
    }
}

impl<'a, T: Copy + Default + Add<Output = T> + 'a, const N: usize, D, F: CoordinateFrame>
    core::iter::Sum<&'a Self> for Vector<T, N, D, F>
{
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |acc, &v| acc + v)
    }
}

#[cfg(test)]
mod component_mul_tests {
    use crate::Vector3;

    #[test]
    fn component_mul_is_elementwise() {
        let a = Vector3::new(2.0_f64, -3.0, 4.0);
        let b = Vector3::new(5.0_f64, 6.0, -0.5);
        let c = a.component_mul(b);
        assert_eq!(c.as_array(), &[10.0, -18.0, -2.0]);
    }
}
