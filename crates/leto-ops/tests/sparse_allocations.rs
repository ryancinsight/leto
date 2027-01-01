//! Allocation and symbolic fill baselines for the sparse Criterion fixtures.

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use eunomia::F64;
use leto::{Array1, Array2, Result, SliceArg};
use leto_ops::{
    factor_symbolic_with_ordering, lu_decompose, lu_decompose_owned, spgemm, spmm_into,
    spmm_view_into, spmv_into, spmv_view_into, CscMatrix, OrderingStrategy, SparseLuSolver,
};
use std::alloc::System;

#[path = "support/sparse_fixtures.rs"]
mod sparse_fixtures;
use sparse_fixtures::{
    arrowhead_system, banded_csr, HALF_BAND, LU_ORDER, SPGEMM_ORDER, SPMM_COLUMNS, SPMM_ORDER,
    SPMV_ORDER,
};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Census {
    calls: usize,
    live: isize,
    peak: isize,
}

thread_local! {
    static ACTIVE: Cell<Option<Census>> = const { Cell::new(None) };
}

struct CountingAllocator;

fn record(calls: usize, bytes: isize) {
    let _ = ACTIVE.try_with(|slot| {
        if let Some(mut census) = slot.get() {
            census.calls += calls;
            census.live += bytes;
            census.peak = census.peak.max(census.live);
            slot.set(Some(census));
        }
    });
}

// SAFETY: the allocator forwards the original pointers and layouts to System.
// Only the measured thread updates its allocation counters. A valid layout
// size (including a successful reallocation) fits in isize; cast_signed
// preserves that value without introducing a panicking allocator path.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record(1, layout.size().cast_signed());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record(1, layout.size().cast_signed());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record(0, -(layout.size().cast_signed()));
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let updated = unsafe { System.realloc(ptr, layout, new_size) };
        if !updated.is_null() {
            record(1, new_size.cast_signed() - layout.size().cast_signed());
        }
        updated
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn measure<T>(label: &str, work: impl FnOnce() -> T) -> (T, Census) {
    assert!(ACTIVE.replace(Some(Census::default())).is_none());
    let result = work();
    let census = ACTIVE.replace(None).expect("measurement is active");
    println!("{label} {census:?}");
    (result, census)
}

fn stencil_row_sum(order: usize, row: usize) -> f64 {
    let missing_left = HALF_BAND.saturating_sub(row);
    let missing_right = HALF_BAND.saturating_sub(order - row - 1);
    F64::from_count(1 + missing_left + missing_right).0
}

#[test]
fn owned_and_borrowed_sparse_dense_products_allocate_only_for_strided_inputs() -> Result<()> {
    let a = banded_csr(SPMV_ORDER, HALF_BAND);
    let borrowed = a.as_view();
    let x = Array1::from_elem([SPMV_ORDER], 1.0);
    let backing = Array1::from_elem([2 * SPMV_ORDER], 1.0);
    let strided = backing.slice_with(&[SliceArg::range(None, None, 2)])?;
    let mut y = vec![0.0; SPMV_ORDER];
    for (name, input, owned, copies) in [
        ("spmv_owned", x.view(), true, 0),
        ("spmv_view", x.view(), false, 0),
        ("spmv_owned_strided", strided, true, 1),
        ("spmv_view_strided", strided, false, 1),
    ] {
        let (result, census) = measure(name, || {
            if owned {
                spmv_into(&a, &input, &mut y)
            } else {
                spmv_view_into(&borrowed, &input, &mut y)
            }
        });
        result?;
        assert_eq!(census.calls, copies);
        assert_eq!(
            census.peak.cast_unsigned(),
            copies * SPMV_ORDER * size_of::<f64>()
        );
        for (i, &value) in y.iter().enumerate() {
            assert_eq!(value, stencil_row_sum(SPMV_ORDER, i));
        }
    }

    let a = banded_csr(SPMM_ORDER, HALF_BAND);
    let borrowed = a.as_view();
    let b = Array2::from_elem([SPMM_ORDER, SPMM_COLUMNS], 1.0);
    let backing = Array2::from_elem([SPMM_COLUMNS, SPMM_ORDER], 1.0);
    let transposed = backing.view().transpose([1, 0])?;
    let mut out = vec![0.0; SPMM_ORDER * SPMM_COLUMNS];
    for (name, input, owned, copies) in [
        ("spmm_owned", b.view(), true, 0),
        ("spmm_view", b.view(), false, 0),
        ("spmm_owned_transposed", transposed, true, 1),
        ("spmm_view_transposed", transposed, false, 1),
    ] {
        let (result, census) = measure(name, || {
            if owned {
                spmm_into(&a, &input, &mut out)
            } else {
                spmm_view_into(&borrowed, &input, &mut out)
            }
        });
        result?;
        assert_eq!(census.calls, copies);
        assert_eq!(
            census.peak.cast_unsigned(),
            copies * out.len() * size_of::<f64>()
        );
        for (i, row) in out.chunks_exact(SPMM_COLUMNS).enumerate() {
            assert!(row
                .iter()
                .all(|&value| value == stencil_row_sum(SPMM_ORDER, i)));
        }
    }
    Ok(())
}

#[test]
fn banded_spgemm_has_bounded_workspace_and_exact_values() -> Result<()> {
    let a = banded_csr(SPGEMM_ORDER, HALF_BAND);
    let (product, census) = measure("spgemm", || spgemm(&a, &a));
    let product = product?;
    assert_eq!(product.nnz(), 13 * SPGEMM_ORDER - 42);
    assert!((1..=26).contains(&census.calls));
    // The banded path allocates only the three output buffers and their growth.
    assert_eq!(census.peak, census.live);
    let stencil = |i: usize, j: usize| {
        if i == j {
            7.0
        } else if i.abs_diff(j) <= HALF_BAND {
            -1.0
        } else {
            0.0
        }
    };
    for i in 0..SPGEMM_ORDER {
        let row = product.row(i);
        for (&j, &actual) in row.col_indices().iter().zip(row.values()) {
            let expected: f64 = (i.saturating_sub(HALF_BAND)
                ..=(i + HALF_BAND).min(SPGEMM_ORDER - 1))
                .map(|k| stencil(i, k) * stencil(k, j))
                .sum();
            assert_ne!(expected, 0.0);
            assert_eq!(actual, expected);
        }
    }
    Ok(())
}

#[test]
fn sparse_lu_tracks_natural_and_amd_fill_and_allocations() -> Result<()> {
    let (a, b) = arrowhead_system();
    let csc = CscMatrix::from_csr(&a.as_view());
    let mut results = Vec::new();
    for (name, ordering, expected_fill) in [
        ("natural", OrderingStrategy::Natural, LU_ORDER * LU_ORDER),
        (
            "amd",
            OrderingStrategy::AmdApproxMinDegree,
            3 * LU_ORDER - 2,
        ),
    ] {
        let symbolic = factor_symbolic_with_ordering(&csc, ordering);
        let fill = symbolic.l_nnz() + symbolic.u_nnz();
        assert_eq!(fill, expected_fill);
        let solver = SparseLuSolver {
            ordering,
            ..SparseLuSolver::default()
        };
        let (result, census) = measure(name, || solver.solve_view(&a, &b.view()));
        let solution = result?;
        let tolerance = 32.0 * F64::from_count(LU_ORDER).0 * f64::EPSILON;
        for i in 0..LU_ORDER {
            assert!((solution[i] - 1.0).abs() <= tolerance);
        }
        let sum: f64 = (1..LU_ORDER).map(|i| solution[i]).sum();
        assert!(
            (F64::from_count(LU_ORDER + 1).0 * solution[0] - sum - b[0]).abs() <= 4.0 * tolerance
        );
        for i in 1..LU_ORDER {
            assert!((2.0 * solution[i] - solution[0] - b[i]).abs() <= tolerance);
        }
        assert!(census.calls > 0);
        assert!(census.peak.cast_unsigned() >= fill * size_of::<f64>());
        results.push(census.peak);
    }
    assert!(
        results[1] < results[0],
        "AMD should reduce peak bytes for the arrowhead"
    );
    Ok(())
}

#[test]
fn repeated_sparse_solves_do_not_allocate() -> Result<()> {
    let (a, b) = arrowhead_system();
    let csc = CscMatrix::from_csr(&a.as_view());
    let solver = SparseLuSolver::default();
    let mut x = Array1::from_elem([LU_ORDER], 0.0);
    for (name, ordering, calls) in [
        ("natural_solve", OrderingStrategy::Natural, 0),
        ("amd_solve", OrderingStrategy::AmdApproxMinDegree, 1),
    ] {
        let symbolic = factor_symbolic_with_ordering(&csc, ordering);
        let factor = solver.factor_sparse_with_symbolic(&a, &symbolic)?;
        let (result, census) = measure(name, || factor.solve_into(&b.view(), &mut x.view_mut()));
        result?;
        assert_eq!(census.calls, calls);
        assert_eq!(census.live, 0);
    }
    Ok(())
}

#[test]
fn owned_dense_lu_factors_in_the_matrix_storage() -> Result<()> {
    let (a, _) = arrowhead_system();
    let dense = a.to_dense();
    let matrix_bytes = LU_ORDER * LU_ORDER * size_of::<f64>();
    // The first factorization also reads the host cache geometry.
    lu_decompose(&dense.view())?;
    let (expected, copied) = measure("lu_decompose", || lu_decompose(&dense.view()));
    let (actual, reused) = measure("lu_decompose_owned", || lu_decompose_owned(dense));
    let (expected, actual) = (expected?, actual?);
    assert_eq!(actual.factors(), expected.factors());
    assert_eq!(actual.pivots(), expected.pivots());
    // Both paths now allocate a single working buffer on the ordinary
    // (non-growth-recovery) path; `lu_decompose` allocates one fresh buffer
    // while `lu_decompose_owned` reuses the caller's matrix storage.
    assert_eq!(copied.calls, reused.calls);
    assert_eq!(copied.peak, reused.peak);
    assert_eq!(
        copied.live.cast_unsigned(),
        reused.live.cast_unsigned() + matrix_bytes
    );
    Ok(())
}

#[test]
fn spgemm_workspace_scales_with_touched_columns_and_keeps_accumulation_order() -> Result<()> {
    use leto_ops::CsrMatrix;

    let a = CsrMatrix::from_parts(vec![1.0; 4], vec![0, 1, 2, 2], vec![0, 3, 4, 4], 3, 3)?;
    let far = usize::MAX - 1;
    for (name, first) in [("spgemm_wide", 3), ("spgemm_window_at_limit", far - 1)] {
        let b = CsrMatrix::from_parts(
            vec![2.0, 1e16, 1.0, -1e16],
            vec![first, far, far, far],
            vec![0, 2, 3, 4],
            3,
            usize::MAX,
        )?;
        let (result, census) = measure(name, || spgemm(&a, &b));
        let result = result?;
        assert_eq!(result.shape(), (3, usize::MAX));
        // The high column's first row folds [1e16, 1, -1e16] to zero.
        assert_eq!(
            result.as_parts(),
            (&[2.0, -1e16][..], &[first, far][..], &[0, 1, 2, 2][..])
        );
        assert!(census.peak < 1024);
    }
    Ok(())
}
