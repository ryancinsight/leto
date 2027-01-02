//! Kronecker (tensor) product of two matrices.

use crate::application::index::validate_mutable_output;
use crate::domain::scalar::Scalar;
use leto::{Array2, ArrayView2, ArrayViewMut, LetoError, Result};
use std::borrow::Cow;

/// Compute the Kronecker product `A ⊗ B` directly into `out`.
///
/// `out` must have shape `[a_rows · b_rows, a_cols · b_cols]`, exclusively own
/// its storage window, and have an injective (non-aliasing) layout. Non-overlapping
/// row-strided or C-contiguous outputs are written directly; general strided
/// outputs are supported via layout indexing.
///
/// # Errors
/// [`LetoError::Overflow`] if the product dimensions overflow `usize`;
/// [`LetoError::ShapeMismatch`] if `out` does not match `[a_rows · b_rows, a_cols · b_cols]`;
/// [`LetoError::StorageError`] if `out` is non-exclusive, short, or non-injective.
pub fn kron_into<T: Scalar>(
    a: &ArrayView2<'_, T>,
    b: &ArrayView2<'_, T>,
    out: &mut ArrayViewMut<'_, T, 2>,
) -> Result<()> {
    kron_into_impl::<T, false>(a, b, out)
}

#[inline]
fn checked_strided_offset(
    offset: usize,
    row: usize,
    col: usize,
    strides: [isize; 2],
) -> Result<usize> {
    let base = isize::try_from(offset).map_err(|_| LetoError::Overflow {
        reason: "kronecker output offset",
    })?;
    let r = isize::try_from(row).map_err(|_| LetoError::Overflow {
        reason: "kronecker output row index",
    })?;
    let c = isize::try_from(col).map_err(|_| LetoError::Overflow {
        reason: "kronecker output column index",
    })?;
    let r_off = r.checked_mul(strides[0]).ok_or(LetoError::Overflow {
        reason: "kronecker output row offset",
    })?;
    let c_off = c.checked_mul(strides[1]).ok_or(LetoError::Overflow {
        reason: "kronecker output column offset",
    })?;
    let off = base
        .checked_add(r_off)
        .and_then(|v| v.checked_add(c_off))
        .ok_or(LetoError::Overflow {
            reason: "kronecker output offset",
        })?;
    usize::try_from(off).map_err(|_| LetoError::Overflow {
        reason: "kronecker output offset negative",
    })
}

fn kron_into_impl<T: Scalar, const OUTPUT_ZEROED: bool>(
    a: &ArrayView2<'_, T>,
    b: &ArrayView2<'_, T>,
    out: &mut ArrayViewMut<'_, T, 2>,
) -> Result<()> {
    let [a_rows, a_cols] = a.shape();
    let [b_rows, b_cols] = b.shape();
    a.layout().validate_storage_len(a.data().len())?;
    b.layout().validate_storage_len(b.data().len())?;
    validate_mutable_output(out, "kronecker")?;

    // Checked dimension products: a wrapped multiply would under-allocate
    // or miss shape mismatch checks.
    let rows = a_rows.checked_mul(b_rows).ok_or(LetoError::Overflow {
        reason: "kronecker output row count",
    })?;
    let cols = a_cols.checked_mul(b_cols).ok_or(LetoError::Overflow {
        reason: "kronecker output column count",
    })?;
    let b_total = b_rows.checked_mul(b_cols).ok_or(LetoError::Overflow {
        reason: "kronecker right operand element count",
    })?;
    let out_total = rows.checked_mul(cols).ok_or(LetoError::Overflow {
        reason: "kronecker output element count",
    })?;
    if out.shape() != [rows, cols] {
        return Err(LetoError::ShapeMismatch {
            lhs: out.shape().to_vec(),
            rhs: vec![rows, cols],
        });
    }
    if rows == 0 || cols == 0 {
        return Ok(());
    }

    // Borrow `b` directly when already C-contiguous; materialize only for
    // non-contiguous layouts to keep the hot innermost loop linear.
    let b_cached: Cow<'_, [T]> = if let Some(slice) = b.as_slice() {
        Cow::Borrowed(&slice[..b_total])
    } else {
        let mut owned = Vec::with_capacity(b_total);
        for k in 0..b_rows {
            for l in 0..b_cols {
                owned.push(*b.get([k, l])?);
            }
        }
        Cow::Owned(owned)
    };
    let b_slice: &[T] = &b_cached;

    let out_strides = out.strides();
    let out_start = out.offset();
    let out_is_c_dense = out.is_c_dense();
    let out_row_stride_opt = if out_strides[1] == 1 {
        if rows <= 1 {
            Some(cols)
        } else {
            usize::try_from(out_strides[0]).ok().filter(|&s| s >= cols)
        }
    } else {
        None
    };

    if out_is_c_dense {
        let out_end = out_start
            .checked_add(out_total)
            .ok_or(LetoError::Overflow {
                reason: "kronecker output slice end",
            })?;
        let values = &mut out.data_mut()[out_start..out_end];
        if !OUTPUT_ZEROED {
            values.fill(T::ZERO);
        }
        return kron_fill_row_strided(a, a_rows, a_cols, b_slice, b_rows, b_cols, values, cols);
    }

    if let Some(row_stride) = out_row_stride_opt {
        let out_data = out.data_mut();
        if !OUTPUT_ZEROED {
            for r in 0..rows {
                let row_start = out_start + r * row_stride;
                out_data[row_start..row_start + cols].fill(T::ZERO);
            }
        }
        return kron_fill_row_strided(
            a,
            a_rows,
            a_cols,
            b_slice,
            b_rows,
            b_cols,
            &mut out_data[out_start..],
            row_stride,
        );
    }

    let out_data = out.data_mut();
    if !OUTPUT_ZEROED {
        for r in 0..rows {
            for c in 0..cols {
                let idx = checked_strided_offset(out_start, r, c, out_strides)?;
                out_data[idx] = T::ZERO;
            }
        }
    }
    for i in 0..a_rows {
        let row_base = i * b_rows;
        for j in 0..a_cols {
            let scale = *a.get([i, j])?;
            if scale == T::ZERO {
                continue;
            }
            let col_base = j * b_cols;
            for k in 0..b_rows {
                let b_row_off = k * b_cols;
                for l in 0..b_cols {
                    let idx =
                        checked_strided_offset(out_start, row_base + k, col_base + l, out_strides)?;
                    out_data[idx] = scale.mul(b_slice[b_row_off + l]);
                }
            }
        }
    }
    Ok(())
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_scaled_block<T: Scalar>(
    scale: T,
    b_slice: &[T],
    b_rows: usize,
    b_cols: usize,
    values: &mut [T],
    out_row_stride: usize,
    row_base: usize,
    col_base: usize,
) {
    for k in 0..b_rows {
        let out_row_off = (row_base + k) * out_row_stride + col_base;
        let b_row_off = k * b_cols;
        let dst_row = &mut values[out_row_off..out_row_off + b_cols];
        let src_row = &b_slice[b_row_off..b_row_off + b_cols];
        for (dst, &b_val) in dst_row.iter_mut().zip(src_row) {
            *dst = scale.mul(b_val);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn kron_fill_row_strided<T: Scalar>(
    a: &ArrayView2<'_, T>,
    a_rows: usize,
    a_cols: usize,
    b_slice: &[T],
    b_rows: usize,
    b_cols: usize,
    values: &mut [T],
    out_row_stride: usize,
) -> Result<()> {
    if let Some(a_slice) = a.as_slice() {
        for i in 0..a_rows {
            let row_base = i * b_rows;
            let a_row = &a_slice[i * a_cols..(i + 1) * a_cols];
            for (j, &scale) in a_row.iter().enumerate() {
                if scale == T::ZERO {
                    continue;
                }
                write_scaled_block(
                    scale,
                    b_slice,
                    b_rows,
                    b_cols,
                    values,
                    out_row_stride,
                    row_base,
                    j * b_cols,
                );
            }
        }
    } else {
        for i in 0..a_rows {
            let row_base = i * b_rows;
            for j in 0..a_cols {
                let scale = *a.get([i, j])?;
                if scale == T::ZERO {
                    continue;
                }
                write_scaled_block(
                    scale,
                    b_slice,
                    b_rows,
                    b_cols,
                    values,
                    out_row_stride,
                    row_base,
                    j * b_cols,
                );
            }
        }
    }
    Ok(())
}

/// Kronecker product `A ⊗ B`.
///
/// ```
/// use leto::{Array2, Storage};
/// use leto_ops::kron;
///
/// let a = Array2::from_shape_vec([1, 2], vec![2_i32, 3]).unwrap();
/// let b = Array2::from_shape_vec([2, 1], vec![5_i32, 7]).unwrap();
///
/// let product = kron(&a.view(), &b.view()).unwrap();
/// assert_eq!(product.shape(), [2, 2]);
/// assert_eq!(product.storage().as_slice(), &[10, 15, 14, 21]);
/// ```
///
/// For `A ∈ Tᵐˣⁿ` and `B ∈ Tᵖˣ۹` the result is the `mp × nq` block matrix whose
/// `(i, j)` block is the scalar multiple `aᵢⱼ · B`:
///
/// ```text
/// (A ⊗ B)[i·p + k][j·q + l] = aᵢⱼ · bₖₗ.
/// ```
///
/// # Theorem (mixed-product property)
/// `(A ⊗ B)(C ⊗ D) = (AC) ⊗ (BD)` whenever the ordinary products `AC` and `BD`
/// are defined. *Proof:* the `((i,k),(j,l))` entry of the left side is
/// `Σₚ Σᵣ aᵢₚ bₖᵣ cₚⱼ dᵣₗ = (Σₚ aᵢₚ cₚⱼ)(Σᵣ bₖᵣ dᵣₗ) = (AC)ᵢⱼ (BD)ₖₗ`,
/// which is the `((i,k),(j,l))` entry of the right side. ∎
///
/// Corollaries (used as oracle-independent test invariants):
/// - **Transpose:** `(A ⊗ B)ᵀ = Aᵀ ⊗ Bᵀ`.
/// - **Trace (square `A, B`):** `tr(A ⊗ B) = tr(A) · tr(B)`.
///
/// Output is C-contiguous, filled in a single pass in the native precision of
/// `T` with no per-block temporary allocation.
#[inline]
pub fn kron<T: Scalar>(a: &ArrayView2<'_, T>, b: &ArrayView2<'_, T>) -> Result<Array2<T>> {
    let [a_rows, a_cols] = a.shape();
    let [b_rows, b_cols] = b.shape();
    let rows = a_rows.checked_mul(b_rows).ok_or(LetoError::Overflow {
        reason: "kronecker output row count",
    })?;
    let cols = a_cols.checked_mul(b_cols).ok_or(LetoError::Overflow {
        reason: "kronecker output column count",
    })?;
    let _total = rows.checked_mul(cols).ok_or(LetoError::Overflow {
        reason: "kronecker output element count",
    })?;
    let mut out = Array2::from_elem([rows, cols], T::ZERO);
    let mut out_view = out.view_mut();
    kron_into_impl::<T, true>(a, b, &mut out_view)?;
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test scope")]
mod bidi_tests {
    use super::*;
    use leto::{Layout, Storage};

    #[test]
    fn kron_into_matches_kron_for_contiguous_and_strided_outputs() {
        let a = Array2::from_shape_vec([2, 2], vec![1.0_f64, 2.0, 0.0, 3.0]).unwrap();
        let b = Array2::from_shape_vec([2, 1], vec![4.0_f64, 5.0]).unwrap();
        let expected = kron(&a.view(), &b.view()).unwrap();

        let mut backing = vec![-1.0_f64; 4 * 4];
        let layout = Layout::try_new([4, 2], [4, 1], 0).unwrap();
        let mut out = ArrayViewMut::try_new(layout, &mut backing).unwrap();
        kron_into(&a.view(), &b.view(), &mut out).unwrap();
        for r in 0..4 {
            assert_eq!(
                &backing[r * 4..r * 4 + 2],
                &[expected[[r, 0]], expected[[r, 1]]]
            );
            assert_eq!(&backing[r * 4 + 2..r * 4 + 4], &[-1.0, -1.0]);
        }
    }

    #[test]
    fn kron_into_rejects_broadcast_and_non_injective_outputs() {
        let a = Array2::from_shape_vec([2, 1], vec![1.0_f64, 2.0]).unwrap();
        let b = Array2::from_shape_vec([1, 2], vec![3.0_f64, 4.0]).unwrap();

        let mut backing_broadcast = vec![0.0_f64; 4];
        let broadcast_layout = Layout::try_new([2, 2], [0, 1], 0).unwrap();
        let mut out_broadcast =
            ArrayViewMut::try_new(broadcast_layout, &mut backing_broadcast).unwrap();
        assert!(matches!(
            kron_into(&a.view(), &b.view(), &mut out_broadcast),
            Err(LetoError::StorageError { .. })
        ));

        let mut backing_alias = vec![0.0_f64; 4];
        let alias_layout = Layout::try_new([2, 2], [1, 1], 0).unwrap();
        let mut out_alias = ArrayViewMut::try_new(alias_layout, &mut backing_alias).unwrap();
        assert!(matches!(
            kron_into(&a.view(), &b.view(), &mut out_alias),
            Err(LetoError::StorageError { .. })
        ));
    }

    #[test]
    fn kron_into_handles_single_row_negative_stride_and_zero_a_entries() {
        let a = Array2::from_shape_vec([1, 2], vec![0.0_f64, 3.0]).unwrap();
        let b = Array2::from_shape_vec([1, 2], vec![4.0_f64, 5.0]).unwrap();
        let mut backing = vec![99.0_f64; 4];
        let layout = Layout::try_new([1, 4], [-1, 1], 0).unwrap();
        let mut out = ArrayViewMut::try_new(layout, &mut backing).unwrap();
        kron_into(&a.view(), &b.view(), &mut out).unwrap();
        assert_eq!(backing, vec![0.0, 0.0, 12.0, 15.0]);
    }

    #[test]
    fn kron_into_handles_broadcast_right_operand_and_layout_guards_overflow() {
        assert!(matches!(
            Layout::try_new([usize::MAX / 2 + 1, 2], [0, 0], 0),
            Err(LetoError::Overflow { .. })
        ));
        let a = Array2::from_shape_vec([1, 2], vec![2.0_f64, 3.0]).unwrap();
        let b_backing = vec![5.0_f64];
        let b_layout = Layout::try_new([2, 2], [0, 0], 0).unwrap();
        let b = ArrayView2::try_new(b_layout, &b_backing).unwrap();
        let mut out_backing = vec![0.0_f64; 8];
        let out_layout = Layout::try_new([2, 4], [4, 1], 0).unwrap();
        let mut out = ArrayViewMut::try_new(out_layout, &mut out_backing).unwrap();
        kron_into(&a.view(), &b, &mut out).unwrap();
        assert_eq!(
            out_backing,
            vec![10.0, 10.0, 15.0, 15.0, 10.0, 10.0, 15.0, 15.0]
        );
    }

    #[test]
    fn kron_and_kron_into_agree_for_strided_inputs() {
        let a_backing = vec![1.0_f64, 99.0, 0.0, 99.0, 2.0, 99.0, 3.0, 99.0];
        let a_layout = Layout::try_new([2, 2], [4, 2], 0).unwrap();
        let a = ArrayView2::try_new(a_layout, &a_backing).unwrap();

        let b_backing = vec![4.0_f64, 5.0, 6.0, 7.0];
        let b_layout = Layout::try_new([2, 2], [1, 2], 0).unwrap();
        let b = ArrayView2::try_new(b_layout, &b_backing).unwrap();

        let via_kron = kron(&a, &b).unwrap();
        let mut out_backing = vec![-7.0_f64; 16];
        let out_layout = Layout::try_new([4, 4], [4, 1], 0).unwrap();
        let mut out = ArrayViewMut::try_new(out_layout, &mut out_backing).unwrap();
        kron_into(&a, &b, &mut out).unwrap();
        assert_eq!(out_backing, via_kron.storage().as_slice());

        // General non-unit-column-stride output also matches.
        let mut general_backing = vec![-9.0_f64; 16];
        let general_layout = Layout::try_new([4, 4], [1, 4], 0).unwrap();
        let mut general_out = ArrayViewMut::try_new(general_layout, &mut general_backing).unwrap();
        kron_into(&a, &b, &mut general_out).unwrap();
        for r in 0..4 {
            for c in 0..4 {
                assert_eq!(general_out[[r, c]], via_kron[[r, c]]);
            }
        }
    }
}
