//! `Scalar` implementations: SIMD-backed for the floating-point types, plain
//! for the integers, and the complex lift.

use crate::domain::strategy::{SimdOperations, SimdStrategy};
use eunomia::{Bf16, Complex, NumericElement, RealElement, F16};

use super::fallback::{
    scalar_axpy_rows_batch_fallback, scalar_axpy_rows_fallback, scalar_gemv_strided_fallback,
    scalar_gemv_transpose_strided_fallback, scalar_max_fallback, scalar_min_fallback,
    scalar_tiled_gemm_fallback,
};
use super::Scalar;

/// Routes every slice operation through [`SimdStrategy`] first, falling back
/// to the scalar loop when the strategy declines.
macro_rules! impl_scalar_simd {
    ($t:ty) => {
        impl Scalar for $t {
            #[inline]
            fn add_slice(a: &[Self], b: &[Self], out: &mut [Self]) {
                assert_eq!(a.len(), b.len(), "add_slice: a.len() != b.len()");
                assert_eq!(a.len(), out.len(), "add_slice: output length mismatch");
                if <SimdStrategy as SimdOperations<Self>>::add_slice(a, b, out).is_ok() {
                    return;
                }
                for ((o, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
                    *o = x + y;
                }
            }

            #[inline]
            fn sub_slice(a: &[Self], b: &[Self], out: &mut [Self]) {
                assert_eq!(a.len(), b.len(), "sub_slice: a.len() != b.len()");
                assert_eq!(a.len(), out.len(), "sub_slice: output length mismatch");
                if <SimdStrategy as SimdOperations<Self>>::sub_slice(a, b, out).is_ok() {
                    return;
                }
                for ((o, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
                    *o = x - y;
                }
            }

            #[inline]
            fn mul_slice(a: &[Self], b: &[Self], out: &mut [Self]) {
                assert_eq!(a.len(), b.len(), "mul_slice: a.len() != b.len()");
                assert_eq!(a.len(), out.len(), "mul_slice: output length mismatch");
                if <SimdStrategy as SimdOperations<Self>>::mul_slice(a, b, out).is_ok() {
                    return;
                }
                for ((o, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
                    *o = x * y;
                }
            }

            #[inline]
            fn div_slice(a: &[Self], b: &[Self], out: &mut [Self]) {
                assert_eq!(a.len(), b.len(), "div_slice: a.len() != b.len()");
                assert_eq!(a.len(), out.len(), "div_slice: output length mismatch");
                if <SimdStrategy as SimdOperations<Self>>::div_slice(a, b, out).is_ok() {
                    return;
                }
                for ((o, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
                    *o = x / y;
                }
            }

            #[inline]
            fn scale_slice(data: &mut [Self], scalar: Self) {
                if <SimdStrategy as SimdOperations<Self>>::scale_slice(data, scalar).is_ok() {
                    return;
                }
                for x in data.iter_mut() {
                    *x *= scalar;
                }
            }

            #[inline]
            fn sum_slice(s: &[Self]) -> Self {
                if let Some(res) = <SimdStrategy as SimdOperations<Self>>::sum_slice(s) {
                    res
                } else {
                    s.iter()
                        .copied()
                        .fold(<Self as NumericElement>::ZERO, |acc, x| acc + x)
                }
            }

            #[inline]
            fn dot_slice(a: &[Self], b: &[Self]) -> Self {
                assert_eq!(a.len(), b.len(), "dot_slice: a.len() != b.len()");
                if let Some(res) = <SimdStrategy as SimdOperations<Self>>::dot_slice(a, b) {
                    res
                } else {
                    a.iter()
                        .copied()
                        .zip(b.iter().copied())
                        .fold(<Self as NumericElement>::ZERO, |acc, (x, y)| acc + x * y)
                }
            }

            #[inline]
            fn axpy_slice(alpha: Self, x: &[Self], out: &mut [Self]) {
                assert_eq!(x.len(), out.len(), "axpy_slice: x.len() != out.len()");
                if <SimdStrategy as SimdOperations<Self>>::axpy_slice(alpha, x, out).is_ok() {
                    return;
                }
                for (o, &xv) in out.iter_mut().zip(x.iter()) {
                    *o += alpha * xv;
                }
            }

            #[inline]
            fn axpy_pair_slice(
                alpha_a: Self,
                x_a: &[Self],
                out_a: &mut [Self],
                alpha_b: Self,
                x_b: &[Self],
                out_b: &mut [Self],
            ) {
                assert_eq!(
                    x_a.len(),
                    out_a.len(),
                    "axpy_pair_slice: x_a.len() != out_a.len()"
                );
                assert_eq!(
                    x_b.len(),
                    out_b.len(),
                    "axpy_pair_slice: x_b.len() != out_b.len()"
                );
                assert_eq!(
                    out_a.len(),
                    out_b.len(),
                    "axpy_pair_slice: output length mismatch"
                );
                if <SimdStrategy as SimdOperations<Self>>::axpy_pair_slice(
                    alpha_a, x_a, out_a, alpha_b, x_b, out_b,
                )
                .is_ok()
                {
                    return;
                }
                for (((oa, &xa), ob), &xb) in out_a
                    .iter_mut()
                    .zip(x_a.iter())
                    .zip(out_b.iter_mut())
                    .zip(x_b.iter())
                {
                    *oa += alpha_a * xa;
                    *ob += alpha_b * xb;
                }
            }

            #[inline]
            fn axpy_rows(
                alphas: &[Self],
                x: &[Self],
                out: &mut [Self],
                row_stride: usize,
                rows: usize,
                cols: usize,
            ) {
                if <SimdStrategy as SimdOperations<Self>>::axpy_rows(
                    alphas, x, out, row_stride, rows, cols,
                )
                .is_ok()
                {
                    return;
                }
                scalar_axpy_rows_fallback(alphas, x, out, row_stride, rows, cols);
            }

            #[inline]
            fn axpy_rows_batch(
                alphas: &[Self],
                x_panel: &[Self],
                out: &mut [Self],
                row_stride: usize,
                rows: usize,
                depth: usize,
                cols: usize,
            ) {
                if <SimdStrategy as SimdOperations<Self>>::axpy_rows_batch(
                    alphas, x_panel, out, row_stride, rows, depth, cols,
                )
                .is_ok()
                {
                    return;
                }
                scalar_axpy_rows_batch_fallback(
                    alphas, x_panel, out, row_stride, rows, depth, cols,
                );
            }

            #[inline]
            fn tiled_gemm(a: &[Self], b: &[Self], c: &mut [Self], m: usize, n: usize, k: usize) {
                if <SimdStrategy as SimdOperations<Self>>::tiled_gemm(a, b, c, m, n, k).is_ok() {
                    return;
                }
                scalar_tiled_gemm_fallback(a, b, c, m, n, k);
            }

            #[inline]
            fn gemv_strided(
                a: &[Self],
                x: &[Self],
                y: &mut [Self],
                nrows: usize,
                ncols: usize,
                lda: usize,
            ) {
                if <SimdStrategy as SimdOperations<Self>>::gemv_strided(a, x, y, nrows, ncols, lda)
                    .is_ok()
                {
                    return;
                }
                scalar_gemv_strided_fallback(a, x, y, nrows, ncols, lda);
            }

            #[inline]
            fn gemv_transpose_strided(
                a: &[Self],
                x: &[Self],
                y: &mut [Self],
                nrows: usize,
                ncols: usize,
                lda: usize,
            ) {
                if <SimdStrategy as SimdOperations<Self>>::gemv_transpose_strided(
                    a, x, y, nrows, ncols, lda,
                )
                .is_ok()
                {
                    return;
                }
                scalar_gemv_transpose_strided_fallback(a, x, y, nrows, ncols, lda);
            }

            #[inline]
            fn min_slice(s: &[Self]) -> Self {
                if let Some(res) = <SimdStrategy as SimdOperations<Self>>::min_slice(s) {
                    res
                } else {
                    scalar_min_fallback(s)
                }
            }

            #[inline]
            fn max_slice(s: &[Self]) -> Self {
                if let Some(res) = <SimdStrategy as SimdOperations<Self>>::max_slice(s) {
                    res
                } else {
                    scalar_max_fallback(s)
                }
            }

            #[inline]
            fn jaccard_distance(a: &[Self], b: &[Self]) -> Option<f64> {
                <SimdStrategy as SimdOperations<Self>>::jaccard_distance(a, b)
            }

            #[inline]
            fn hamming_distance(a: &[Self], b: &[Self]) -> Option<u64> {
                <SimdStrategy as SimdOperations<Self>>::hamming_distance(a, b)
            }
        }
    };
}

macro_rules! impl_scalar_plain {
    ($t:ty) => {
        impl Scalar for $t {}
    };
}

impl_scalar_simd!(f32);
impl_scalar_simd!(f64);
// Hermes serves every routed operation at F16 and Bf16 (elementwise,
// reductions, axpy, gemv, tiled GEMM), so both reduced-precision types take
// the same path as the machine floats.
impl_scalar_simd!(F16);
impl_scalar_simd!(Bf16);

/// Complex scalars participate in the operation contract through the same
/// element-wise defaults as the plain real and integer types.
///
/// The SIMD specializations are deliberately not taken: Hermes lanes are
/// real-valued, so a complex slice operation lowers to the interleaved
/// re/im arithmetic the default methods already express. Admitting complex
/// here is what lets the canonical containers — `CsrMatrix<T>`,
/// `CooMatrix<T>`, and the dense arrays — serve frequency-domain consumers
/// (boundary-element Helmholtz operators, spectral kernels) without a
/// parallel complex-only container.
///
/// `min`/`max` reductions are defined for complex input through the
/// lexicographic order of [`NumericElement::min_scalar`] and
/// [`NumericElement::max_scalar`]: real part, then imaginary part. That order
/// is a convention for selecting an element, not a field order; the other
/// ordering-dependent surfaces stay real by construction, bound on
/// [`RealScalar`](crate::domain::real::RealScalar), which complex does not
/// implement because the complex field admits no total order.
// Components are real by Eunomia 0.13's `RealElement` contract, the exact
// bound under which `Complex<T>` is a `NumericElement`. Naming it here keeps
// the admitted set legible and rejects `Complex<Complex<T>>`, whose ordering
// and square root Eunomia no longer supports.
impl<T> Scalar for Complex<T> where T: Scalar + RealElement + core::ops::Neg<Output = T> {}

impl_scalar_plain!(i8);
impl_scalar_plain!(u8);
impl_scalar_plain!(i16);
impl_scalar_plain!(u16);
impl_scalar_plain!(i32);
impl_scalar_plain!(u32);
impl_scalar_plain!(i64);
impl_scalar_plain!(u64);
impl_scalar_plain!(isize);
impl_scalar_plain!(usize);

#[cfg(test)]
mod complex_scalar_contract {
    use super::*;

    #[test]
    fn supported_complex_components_remain_scalars() {
        fn require_scalar<T: Scalar>() {}
        require_scalar::<Complex<f32>>();
        require_scalar::<Complex<f64>>();
        require_scalar::<Complex<F16>>();
        require_scalar::<Complex<Bf16>>();
        require_scalar::<Complex<i8>>();
        require_scalar::<Complex<i16>>();
        require_scalar::<Complex<i32>>();
        require_scalar::<Complex<i64>>();
        require_scalar::<Complex<isize>>();
    }

    #[test]
    fn complex_slice_arithmetic_uses_scalar_contract() {
        let a = [Complex::new(1.0_f64, 2.0), Complex::new(3.0, -1.0)];
        let b = [Complex::new(2.0_f64, -1.0), Complex::new(-2.0, 4.0)];
        let mut out = [Complex::new(0.0_f64, 0.0); 2];
        <Complex<f64> as Scalar>::add_slice(&a, &b, &mut out);
        assert_eq!(out, [Complex::new(3.0, 1.0), Complex::new(1.0, 3.0)]);
        <Complex<f64> as Scalar>::mul_slice(&a, &b, &mut out);
        assert_eq!(out, [Complex::new(4.0, 3.0), Complex::new(-2.0, 14.0)]);
    }
}
