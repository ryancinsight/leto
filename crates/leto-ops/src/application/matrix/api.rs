use super::dispatch::{route_matmul, route_matmul_inner};
use super::packing::copy_back_to_out;
use super::types::MATMUL_ROW_BLOCK;
use crate::application::index::validate_mutable_output;
use crate::domain::scalar::Scalar;
use crate::infrastructure::cache::MatmulTilePolicy;
#[cfg(feature = "parallel")]
use crate::infrastructure::parallel::{SendConstPtr, SendPtr, PARALLEL_MIN_MATMUL_MACS};
use leto::{Array, ArrayView, ArrayViewMut, Layout, LetoError, Result};

/// True when `out` has contiguous rows whose row stride never overlaps
/// neighboring rows (`ldc >= cols` when there are multiple rows). Such outputs
/// can be written directly in place by the row-blocked kernel without staging.
#[inline]
fn is_row_strided_disjoint<T>(out: &ArrayViewMut<'_, T, 2>) -> bool {
    out.strides()[1] == 1 && (out.shape()[0] <= 1 || out.strides()[0] >= out.shape()[1] as isize)
}

/// Perform matrix multiplication `out = lhs * rhs` for 2D views.
pub fn matmul<T: Scalar>(
    lhs: &ArrayView<'_, T, 2>,
    rhs: &ArrayView<'_, T, 2>,
    out: &mut ArrayViewMut<'_, T, 2>,
) -> Result<()> {
    matmul_with_tile_policy(
        lhs,
        rhs,
        out,
        MatmulTilePolicy::fixed(MATMUL_ROW_BLOCK)
            .expect("the measured default row block is supported"),
    )
}

/// Perform matrix multiplication with an explicit bounded row-tile policy.
///
/// This is primarily useful for controlled provider benchmarks and callers
/// that already own a topology policy. Normal callers should use [`matmul`],
/// which retains the measured fixed 32-row production policy.
pub fn matmul_with_tile_policy<T: Scalar>(
    lhs: &ArrayView<'_, T, 2>,
    rhs: &ArrayView<'_, T, 2>,
    out: &mut ArrayViewMut<'_, T, 2>,
    tile_policy: MatmulTilePolicy,
) -> Result<()> {
    matmul_with_tile_policy_inner::<T, true>(lhs, rhs, out, tile_policy)
}

fn matmul_with_tile_policy_inner<T: Scalar, const ALLOW_PARALLEL: bool>(
    lhs: &ArrayView<'_, T, 2>,
    rhs: &ArrayView<'_, T, 2>,
    out: &mut ArrayViewMut<'_, T, 2>,
    tile_policy: MatmulTilePolicy,
) -> Result<()> {
    // Dense-but-offset and disjoint row-strided (ldc >= cols) outputs route in
    // place: the kernels write through the layout offset and row stride, so
    // only genuinely non-contiguous/overlapping outputs need scratch + copy-back.
    if out.is_c_dense() || is_row_strided_disjoint(out) {
        let mut out_view = out.reborrow();
        route_matmul_inner::<T, ALLOW_PARALLEL>(lhs, rhs, &mut out_view, false, tile_policy)
    } else if out.is_f_dense() {
        let lhs_t = lhs.transpose([1, 0])?;
        let rhs_t = rhs.transpose([1, 0])?;
        let mut out_t = out.reborrow().transpose_mut([1, 0])?;
        route_matmul_inner::<T, ALLOW_PARALLEL>(&rhs_t, &lhs_t, &mut out_t, false, tile_policy)
    } else {
        let mut out_contig = Array::from_elem(out.shape(), T::ZERO);
        let mut out_view = out_contig.view_mut();
        // The scratch is already zeroed; accumulating into it skips the
        // kernel's own zero pass, so the output is written once, not twice.
        route_matmul_inner::<T, ALLOW_PARALLEL>(lhs, rhs, &mut out_view, true, tile_policy)?;
        copy_back_to_out(&out_view, out)?;
        Ok(())
    }
}

/// Perform accumulating matrix multiplication `out += lhs * rhs` for 2D views.
pub fn matmul_accumulate<T: Scalar>(
    lhs: &ArrayView<'_, T, 2>,
    rhs: &ArrayView<'_, T, 2>,
    out: &mut ArrayViewMut<'_, T, 2>,
) -> Result<()> {
    // Dense-but-offset and disjoint row-strided outputs route in place; only
    // genuinely non-contiguous/overlapping outputs need scratch + copy-back.
    if out.is_c_dense() || is_row_strided_disjoint(out) {
        let mut out_view = out.reborrow();
        route_matmul(
            lhs,
            rhs,
            &mut out_view,
            true,
            MatmulTilePolicy::fixed(MATMUL_ROW_BLOCK)
                .expect("the measured default row block is supported"),
        )
    } else if out.is_f_dense() {
        let lhs_t = lhs.transpose([1, 0])?;
        let rhs_t = rhs.transpose([1, 0])?;
        let mut out_t = out.reborrow().transpose_mut([1, 0])?;
        route_matmul(
            &rhs_t,
            &lhs_t,
            &mut out_t,
            true,
            MatmulTilePolicy::fixed(MATMUL_ROW_BLOCK)
                .expect("the measured default row block is supported"),
        )
    } else {
        let mut out_contig = out.to_contiguous();
        let mut out_view = out_contig.view_mut();
        route_matmul(
            lhs,
            rhs,
            &mut out_view,
            true,
            MatmulTilePolicy::fixed(MATMUL_ROW_BLOCK)
                .expect("the measured default row block is supported"),
        )?;
        copy_back_to_out(&out_view, out)?;
        Ok(())
    }
}

/// Perform batched matrix multiplication `out[i] = lhs[i] * rhs[i]` for rank-3
/// views shaped `[B, M, K] x [B, K, N] -> [B, M, N]`.
///
/// The batch dimension of either input may be `1`, in which case that operand
/// is broadcast across all `B` batches at zero stride (no materialization).
/// Each batch slice is dispatched to the rank-2 [`matmul`] kernel, so there is
/// one authoritative contraction implementation; this function only resolves
/// per-batch 2D layouts.
pub fn batched_matmul<T: Scalar>(
    lhs: &ArrayView<'_, T, 3>,
    rhs: &ArrayView<'_, T, 3>,
    out: &mut ArrayViewMut<'_, T, 3>,
) -> Result<()> {
    let [lhs_batch, m, lhs_k] = lhs.shape();
    let [rhs_batch, rhs_k, n] = rhs.shape();
    let [out_batch, out_m, out_n] = out.shape();

    let batch = out_batch;
    let lhs_batches_ok = lhs_batch == batch || lhs_batch == 1;
    let rhs_batches_ok = rhs_batch == batch || rhs_batch == 1;
    if !lhs_batches_ok || !rhs_batches_ok || lhs_k != rhs_k || m != out_m || n != out_n {
        return Err(LetoError::ShapeMismatch {
            lhs: lhs.shape().to_vec(),
            rhs: rhs.shape().to_vec(),
        });
    }

    lhs.layout().validate_storage_len(lhs.data().len())?;
    rhs.layout().validate_storage_len(rhs.data().len())?;
    validate_mutable_output(out, "batched_matmul")?;

    let lhs_batch_stride = if lhs_batch == 1 { 0 } else { lhs.strides()[0] };
    let rhs_batch_stride = if rhs_batch == 1 { 0 } else { rhs.strides()[0] };
    let out_batch_stride = out.strides()[0];

    let lhs_mat = |b: usize| {
        Layout::try_new(
            [m, lhs_k],
            [lhs.strides()[1], lhs.strides()[2]],
            (lhs.offset() as isize + b as isize * lhs_batch_stride) as usize,
        )
        .expect("invariant: batch submatrix layout derives from a validated parent")
    };
    let rhs_mat = |b: usize| {
        Layout::try_new(
            [rhs_k, n],
            [rhs.strides()[1], rhs.strides()[2]],
            (rhs.offset() as isize + b as isize * rhs_batch_stride) as usize,
        )
        .expect("invariant: batch submatrix layout derives from a validated parent")
    };
    let out_offset = out.offset() as isize;
    let out_strides = [out.strides()[1], out.strides()[2]];

    #[cfg(feature = "parallel")]
    {
        struct BatchErrorState {
            had_error: core::sync::atomic::AtomicBool,
            error_slot: std::sync::Mutex<Option<LetoError>>,
        }

        // The parallel path hands each task a `&mut` over only its own batch's
        // physical footprint, so concurrent tasks never hold overlapping `&mut`
        // slices. (Forming N `&mut` over the same full buffer is UB under
        // Stacked/Tree Borrows even when the writes are physically disjoint.)
        // This requires the per-batch footprints to be physically disjoint;
        // they are unless the batch stride is smaller than one matrix's physical
        // span (an interleaved-batch output view), in which case we fall through
        // to the sequential loop below, which reborrows one batch at a time and
        // is unconditionally sound.
        let out_span = 1
            + out_m.saturating_sub(1) * out_strides[0].unsigned_abs()
            + out_n.saturating_sub(1) * out_strides[1].unsigned_abs();
        let batches_disjoint = out_batch_stride.unsigned_abs() >= out_span;
        let total_macs = batch
            .saturating_mul(out_m)
            .saturating_mul(out_n)
            .saturating_mul(lhs_k);
        // Non-empty and total-MAC guards: avoid scheduler overhead on tiny
        // batches and keep per-batch kernels serial to prevent nested fan-out.
        if batch > 1
            && batches_disjoint
            && out_m > 0
            && out_n > 0
            && total_macs >= PARALLEL_MIN_MATMUL_MACS
        {
            // Hot-path early-out uses a relaxed atomic flag rather than locking a
            // mutex on every batch index; the mutex is acquired only on the
            // (pre-validated, effectively unreachable) error path to record the
            // first failure. The `for_each_index_with` join supplies the
            // happens-before barrier for the recorded error.
            let error_state = std::sync::Arc::new(BatchErrorState {
                had_error: core::sync::atomic::AtomicBool::new(false),
                error_slot: std::sync::Mutex::new(None),
            });
            let error_state_w = std::sync::Arc::clone(&error_state);
            // SAFETY: inputs remain immutable and live for the join scope, and
            // `batches_disjoint` guarantees each worker mutates a disjoint
            // physical slice of `out`.
            let lhs_ptr = unsafe { SendConstPtr::new(lhs.data().as_ptr()) };
            let rhs_ptr = unsafe { SendConstPtr::new(rhs.data().as_ptr()) };
            let out_ptr = unsafe { SendPtr::new(out.data_mut().as_mut_ptr()) };
            let lhs_len = lhs.data().len();
            let rhs_len = rhs.data().len();

            let lhs_offset = lhs.offset() as isize;
            let rhs_offset = rhs.offset() as isize;
            let lhs_strides = [lhs.strides()[1], lhs.strides()[2]];
            let rhs_strides = [rhs.strides()[1], rhs.strides()[2]];
            let tile_policy = MatmulTilePolicy::fixed(MATMUL_ROW_BLOCK)
                .expect("the measured default row block is supported");

            moirai::for_each_index_with::<moirai::AdaptiveWithThreshold<2>, _>(batch, move |b| {
                if error_state_w
                    .had_error
                    .load(core::sync::atomic::Ordering::Relaxed)
                {
                    return;
                }

                let lhs_layout = Layout::try_new(
                    [m, lhs_k],
                    lhs_strides,
                    (lhs_offset + b as isize * lhs_batch_stride) as usize,
                )
                .expect("invariant: batch submatrix layout derives from a validated parent");
                let rhs_layout = Layout::try_new(
                    [rhs_k, n],
                    rhs_strides,
                    (rhs_offset + b as isize * rhs_batch_stride) as usize,
                )
                .expect("invariant: batch submatrix layout derives from a validated parent");

                let lhs_view = unsafe {
                    ArrayView::new(
                        lhs_layout,
                        core::slice::from_raw_parts(lhs_ptr.as_ptr(), lhs_len),
                    )
                };
                let rhs_view = unsafe {
                    ArrayView::new(
                        rhs_layout,
                        core::slice::from_raw_parts(rhs_ptr.as_ptr(), rhs_len),
                    )
                };
                let abs_offset = (out_offset + b as isize * out_batch_stride) as usize;
                let out_layout = Layout::try_new([out_m, out_n], out_strides, abs_offset)
                    .expect("invariant: batch submatrix layout derives from a validated parent");
                // Borrow only this batch's physical span `[lo, hi]` and rebase
                // the offset into it. `batches_disjoint` (checked above)
                // guarantees these per-batch slices never overlap across tasks,
                // so no two concurrent `&mut` alias.
                let (lo, hi) = out_layout.min_max_offsets();
                let mut out_view = unsafe {
                    ArrayViewMut::new(
                        Layout::try_new([out_m, out_n], out_strides, abs_offset - lo).expect(
                            "invariant: batch submatrix layout derives from a validated parent",
                        ),
                        core::slice::from_raw_parts_mut(out_ptr.as_ptr().add(lo), hi - lo + 1),
                    )
                };

                let result = matmul_with_tile_policy_inner::<T, false>(
                    &lhs_view,
                    &rhs_view,
                    &mut out_view,
                    tile_policy,
                );
                if let Err(e) = result {
                    let mut slot = error_state_w.error_slot.lock().expect("mutex not poisoned");
                    if slot.is_none() {
                        *slot = Some(e);
                    }
                    error_state_w
                        .had_error
                        .store(true, core::sync::atomic::Ordering::Relaxed);
                }
            });

            if let Some(e) = error_state
                .error_slot
                .lock()
                .expect("mutex not poisoned")
                .take()
            {
                return Err(e);
            }
            return Ok(());
        }
    }

    for b in 0..batch {
        let lhs_view = ArrayView::new(lhs_mat(b), lhs.data());
        let rhs_view = ArrayView::new(rhs_mat(b), rhs.data());
        let out_layout = Layout::try_new(
            [out_m, out_n],
            out_strides,
            (out_offset + b as isize * out_batch_stride) as usize,
        )
        .expect("invariant: batch submatrix layout derives from a validated parent");
        let mut out_view = ArrayViewMut::new(out_layout, out.data_mut());
        matmul(&lhs_view, &rhs_view, &mut out_view)?;
    }

    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test scope")]
mod bidi_tests {
    use super::*;

    #[test]
    fn matmul_and_accumulate_handle_row_strided_ldc_edge_cases() {
        let a = Array::from_shape_vec([2, 3], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Array::from_shape_vec([3, 2], vec![7.0_f64, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();

        // ldc = 5 > cols = 2: sentinel values in padding columns must be preserved.
        let mut backing = vec![-99.0_f64; 2 * 5];
        let layout = Layout::try_new([2, 2], [5, 1], 0).unwrap();
        {
            let mut out = ArrayViewMut::try_new(layout, &mut backing).unwrap();
            matmul(&a.view(), &b.view(), &mut out).unwrap();
        }
        assert_eq!(&backing[0..2], &[58.0, 64.0]);
        assert_eq!(&backing[2..5], &[-99.0, -99.0, -99.0]);
        assert_eq!(&backing[5..7], &[139.0, 154.0]);
        assert_eq!(&backing[7..10], &[-99.0, -99.0, -99.0]);

        {
            let mut out = ArrayViewMut::try_new(layout, &mut backing).unwrap();
            matmul_accumulate(&a.view(), &b.view(), &mut out).unwrap();
        }
        assert_eq!(&backing[0..2], &[116.0, 128.0]);
        assert_eq!(&backing[5..7], &[278.0, 308.0]);

        // rows == 1
        let a1 = Array::from_shape_vec([1, 3], vec![1.0_f64, 2.0, 3.0]).unwrap();
        let mut b1 = vec![0.0_f64; 4];
        let l1 = Layout::try_new([1, 2], [4, 1], 0).unwrap();
        let mut o1 = ArrayViewMut::try_new(l1, &mut b1).unwrap();
        matmul(&a1.view(), &b.view(), &mut o1).unwrap();
        assert_eq!(&b1[0..2], &[58.0, 64.0]);

        // rows == 0
        let a0 = Array::from_shape_vec([0, 3], vec![]).unwrap();
        let mut b0: Vec<f64> = vec![];
        let l0 = Layout::try_new([0, 2], [5, 1], 0).unwrap();
        let mut o0 = ArrayViewMut::try_new(l0, &mut b0).unwrap();
        matmul(&a0.view(), &b.view(), &mut o0).unwrap();

        // negative row stride must fall back cleanly and match exact values.
        let mut bneg = vec![0.0_f64; 2 * 2];
        let lneg = Layout::try_new([2, 2], [-2, 1], 2).unwrap();
        let mut oneg = ArrayViewMut::try_new(lneg, &mut bneg).unwrap();
        matmul(&a.view(), &b.view(), &mut oneg).unwrap();
        assert_eq!(bneg, vec![139.0, 154.0, 58.0, 64.0]);
    }

    #[test]
    fn batched_matmul_rejects_overlapping_output_window() {
        let a = Array::from_shape_vec([2, 2, 2], vec![1.0_f64; 8]).unwrap();
        let b = Array::from_shape_vec([2, 2, 2], vec![1.0_f64; 8]).unwrap();
        let mut out_backing = vec![0.0_f64; 8];
        let layout = Layout::try_new([2, 2, 2], [0, 2, 1], 0).unwrap();
        let mut out = ArrayViewMut::try_new(layout, &mut out_backing).unwrap();
        assert!(matches!(
            batched_matmul(&a.view(), &b.view(), &mut out),
            Err(LetoError::StorageError { .. })
        ));
    }

    #[test]
    fn batched_matmul_f_dense_and_strided_outputs_match_serial_reference() {
        let batch = 4_usize;
        let n = 64_usize;
        let lhs_data: Vec<f64> = (0..(batch * n * n))
            .map(|i| f64::from(u32::try_from((i * 7 + 3) % 19).unwrap()) * 0.1 - 0.9)
            .collect();
        let rhs_data: Vec<f64> = (0..(batch * n * n))
            .map(|i| f64::from(u32::try_from((i * 5 + 1) % 17).unwrap()) * 0.1 - 0.8)
            .collect();
        let lhs = Array::from_shape_vec([batch, n, n], lhs_data).unwrap();
        let rhs = Array::from_shape_vec([batch, n, n], rhs_data).unwrap();
        let n_s = isize::try_from(n).unwrap();
        let mat_s = isize::try_from(n * n).unwrap();

        let mut expected = vec![0.0_f64; batch * n * n];
        for b in 0..batch {
            let lhs_b = ArrayView::new(
                Layout::try_new([n, n], [n_s, 1], b * n * n).unwrap(),
                lhs.view().data(),
            );
            let rhs_b = ArrayView::new(
                Layout::try_new([n, n], [n_s, 1], b * n * n).unwrap(),
                rhs.view().data(),
            );
            let mut out_b = ArrayViewMut::new(
                Layout::try_new([n, n], [n_s, 1], 0).unwrap(),
                &mut expected[b * n * n..(b + 1) * n * n],
            );
            matmul(&lhs_b, &rhs_b, &mut out_b).unwrap();
        }

        // F-dense per-batch output: [4, 64, 64] exceeds PARALLEL_MIN_MATMUL_MACS.
        let mut f_backing = vec![0.0_f64; batch * n * n];
        let f_layout = Layout::try_new([batch, n, n], [mat_s, 1, n_s], 0).unwrap();
        let mut f_out = ArrayViewMut::try_new(f_layout, &mut f_backing).unwrap();
        batched_matmul(&lhs.view(), &rhs.view(), &mut f_out).unwrap();
        for b in 0..batch {
            for i in 0..n {
                for j in 0..n {
                    let actual = f_backing[b * n * n + i + j * n];
                    let want = expected[b * n * n + i * n + j];
                    assert!(
                        (actual - want).abs() < 1e-10,
                        "f-dense ({b},{i},{j}): {actual} != {want}"
                    );
                }
            }
        }

        // General-strided output: disjoint batches taking scratch + copy-back arm.
        let col_stride = (n + 1) * 2;
        let batch_stride = n * col_stride;
        let mut s_backing = vec![-77.0_f64; batch * batch_stride];
        let s_layout = Layout::try_new(
            [batch, n, n],
            [
                isize::try_from(batch_stride).unwrap(),
                2,
                isize::try_from(col_stride).unwrap(),
            ],
            0,
        )
        .unwrap();
        let mut s_out = ArrayViewMut::try_new(s_layout, &mut s_backing).unwrap();
        batched_matmul(&lhs.view(), &rhs.view(), &mut s_out).unwrap();
        for b in 0..batch {
            for i in 0..n {
                for j in 0..n {
                    let actual = s_backing[b * batch_stride + i * 2 + j * col_stride];
                    let want = expected[b * n * n + i * n + j];
                    assert!(
                        (actual - want).abs() < 1e-10,
                        "strided ({b},{i},{j}): {actual} != {want}"
                    );
                }
            }
        }
    }
}
