//! Kronecker (tensor) product of two matrices.

use crate::domain::scalar::Scalar;
use leto::{Array2, ArrayView2, ArrayViewMut, LetoError, Result};
use std::borrow::Cow;

/// Compute the Kronecker product `A ⊗ B` directly into `out`.
///
/// `out` must have shape `[a_rows · b_rows, a_cols · b_cols]`. Non-overlapping
/// row-strided or C-contiguous outputs are written directly; general strided
/// outputs are supported via layout indexing.
///
/// # Errors
/// [`LetoError::Overflow`] if the product dimensions overflow `usize`;
/// [`LetoError::ShapeMismatch`] if `out` does not match `[a_rows · b_rows, a_cols · b_cols]`.
pub fn kron_into<T: Scalar>(
    a: &ArrayView2<'_, T>,
    b: &ArrayView2<'_, T>,
    out: &mut ArrayViewMut<'_, T, 2>,
) -> Result<()> {
    let [a_rows, a_cols] = a.shape();
    let [b_rows, b_cols] = b.shape();
    // Establishes the storage proof the strided branch's `get_unchecked` on
    // `a_data` relies on. `b` is read through the checked `get`/`as_slice`
    // paths, but is validated too so both operands carry the same contract.
    a.layout().validate_storage_len(a.data().len())?;
    b.layout().validate_storage_len(b.data().len())?;
    out.layout().validate_storage_len(out.data().len())?;
    // Checked dimension products: a wrapped multiply would under-allocate
    // or miss shape mismatch checks.
    let rows = a_rows.checked_mul(b_rows).ok_or(LetoError::Overflow {
        reason: "kronecker output row count",
    })?;
    let cols = a_cols.checked_mul(b_cols).ok_or(LetoError::Overflow {
        reason: "kronecker output column count",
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
        Cow::Borrowed(&slice[..b_rows * b_cols])
    } else {
        let mut owned = Vec::with_capacity(b_rows * b_cols);
        for k in 0..b_rows {
            for l in 0..b_cols {
                owned.push(*b.get([k, l])?);
            }
        }
        Cow::Owned(owned)
    };
    let b_slice: &[T] = &b_cached;

    let out_strides = out.strides();
    let out_offset = out.offset() as isize;
    let out_is_c_dense = out.is_c_dense();
    let out_row_strided_disjoint =
        out_strides[1] == 1 && (rows <= 1 || out_strides[0] >= cols as isize);

    if out_is_c_dense {
        let out_start = out.offset();
        let values = &mut out.data_mut()[out_start..out_start + rows * cols];
        values.fill(T::ZERO);
        kron_fill_row_strided(a, a_rows, a_cols, b_slice, b_rows, b_cols, values, cols);
        return Ok(());
    }

    if out_row_strided_disjoint {
        let row_stride = out_strides[0] as usize;
        let out_start = out.offset();
        let out_data = out.data_mut();
        for r in 0..rows {
            let row_start = out_start + r * row_stride;
            out_data[row_start..row_start + cols].fill(T::ZERO);
        }
        kron_fill_row_strided(
            a,
            a_rows,
            a_cols,
            b_slice,
            b_rows,
            b_cols,
            &mut out_data[out_start..],
            row_stride,
        );
        return Ok(());
    }

    let out_data = out.data_mut();
    for r in 0..rows {
        let roff = out_offset + r as isize * out_strides[0];
        for c in 0..cols {
            let idx = (roff + c as isize * out_strides[1]) as usize;
            out_data[idx] = T::ZERO;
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
                let roff = out_offset + (row_base + k) as isize * out_strides[0];
                let b_row_off = k * b_cols;
                for l in 0..b_cols {
                    let idx = (roff + (col_base + l) as isize * out_strides[1]) as usize;
                    out_data[idx] = scale.mul(b_slice[b_row_off + l]);
                }
            }
        }
    }
    Ok(())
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
) {
    if let Some(a_slice) = a.as_slice() {
        for i in 0..a_rows {
            let row_base = i * b_rows;
            for j in 0..a_cols {
                let scale = a_slice[i * a_cols + j];
                if scale == T::ZERO {
                    continue;
                }
                let col_base = j * b_cols;
                for k in 0..b_rows {
                    let out_row_off = (row_base + k) * out_row_stride + col_base;
                    let b_row_off = k * b_cols;
                    for l in 0..b_cols {
                        // SAFETY: caller validated output span (`rows <= 1 || out_row_stride >= cols`)
                        // and `b_slice` holds `b_rows * b_cols` elements.
                        unsafe {
                            let b_val = *b_slice.get_unchecked(b_row_off + l);
                            *values.get_unchecked_mut(out_row_off + l) = scale.mul(b_val);
                        }
                    }
                }
            }
        }
    } else {
        let a_data = a.data();
        let a_strides = a.strides();
        let a_offset = a.offset() as isize;
        for i in 0..a_rows {
            let a_row_off = a_offset + i as isize * a_strides[0];
            let row_base = i * b_rows;
            for j in 0..a_cols {
                let a_off = a_row_off + j as isize * a_strides[1];
                // SAFETY: `validate_storage_len` in `kron_into` proved every
                // physical offset `a`'s layout addresses lies inside `a_data`.
                let scale = unsafe { *a_data.get_unchecked(a_off as usize) };
                if scale == T::ZERO {
                    continue;
                }
                let col_base = j * b_cols;
                for k in 0..b_rows {
                    let out_row_off = (row_base + k) * out_row_stride + col_base;
                    let b_row_off = k * b_cols;
                    for l in 0..b_cols {
                        // SAFETY: caller validated output span and `b_slice` length.
                        unsafe {
                            let b_val = *b_slice.get_unchecked(b_row_off + l);
                            *values.get_unchecked_mut(out_row_off + l) = scale.mul(b_val);
                        }
                    }
                }
            }
        }
    }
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
    let total = rows.checked_mul(cols).ok_or(LetoError::Overflow {
        reason: "kronecker output element count",
    })?;
    let mut out = Array2::from_elem([rows, cols], T::ZERO);
    let mut out_view = out.view_mut();
    let _ = total;
    kron_into(a, b, &mut out_view)?;
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test scope")]
mod bidi_tests {
    use super::*;
    use leto::Layout;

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
}
