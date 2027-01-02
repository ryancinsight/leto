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
#[path = "kronecker_tests.rs"]
mod bidi_tests;
