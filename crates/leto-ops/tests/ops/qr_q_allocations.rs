//! The tiled Q operation needs exactly the existing output construction's
//! calling-thread allocator traffic. Reuse the established census rather
//! than adding a second allocator implementation.

use super::measured;
use leto::Array2;
use leto_ops::qr_decompose;

fn check_q_allocation(m: usize, n: usize) {
    let input = Array2::from_shape_fn([m, n], |[row, col]| {
        if row == col {
            5.0_f32
        } else {
            0.01 / (1.0 + row.abs_diff(col) as f32)
        }
    });
    let qr = qr_decompose(&input.view()).expect("full-rank fixture");
    // Construct the same output representation as Q, excluding factorization
    // from both measured sections. Both paths include the
    // m*m Vec and the actual Array constructor used by the configured backend.
    let (baseline, allocations, reallocations) = measured(|| {
        Array2::from_shape_vec([m, m], vec![0.0_f32; m * m]).expect("dense output")
    });
    drop(baseline);
    let (q, q_allocations, q_reallocations) = measured(|| qr.q());
    assert_eq!(q.shape(), [m, m]);
    assert_eq!(
        (q_allocations, q_reallocations),
        (allocations, reallocations),
        "Q added allocator traffic at {m}x{n}"
    );
    println!("qr-q {m}x{n} allocation_count={q_allocations} reallocations={q_reallocations}");
}

#[test]
fn q_tile_adds_no_allocation_calls_at_tile_boundaries() {
    for (m, n) in [(63, 5), (64, 5), (65, 5), (70, 35), (129, 7)] {
        check_q_allocation(m, n);
    }
}

#[test]
#[ignore = "run separately in release profile at the Hephaestus target"]
fn q_tile_large_target_adds_no_allocation_calls() {
    check_q_allocation(2048, 129);
}
