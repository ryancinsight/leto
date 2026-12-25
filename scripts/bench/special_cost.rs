//! Run as a single-threaded release example, outside the test harness.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;
struct Counter;
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static HEAP: Counter = Counter;
// SAFETY: each operation forwards its original pointer and layout to System.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(layout.size(), Relaxed);
        // SAFETY: the caller supplies a valid layout.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: System allocated this pointer with the given layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}
fn measure(name: &str, f: impl Fn(f64) -> f64) {
    let inputs = [
        0.125, 1.0, 2.0, 3.5, 7.999, 8.0, 8.001, 12.0, 20.0, 55.08, 256.0, 600.0,
    ];
    measure_inputs(name, f, inputs);
}
fn measure_inputs(name: &str, f: impl Fn(f64) -> f64, inputs: [f64; 12]) {
    let mut samples = [0.0; 11];
    for x in inputs {
        black_box(f(black_box(x)));
    }
    let calls = CALLS.load(Relaxed);
    let bytes = BYTES.load(Relaxed);
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..10000 {
            for x in inputs {
                black_box(f(black_box(x)));
            }
        }
        *sample = start.elapsed().as_secs_f64() * 1e9 / 120000.0;
    }
    let delta = (CALLS.load(Relaxed) - calls, BYTES.load(Relaxed) - bytes);
    assert_eq!(delta, (0, 0), "{name}");
    samples.sort_unstable_by(f64::total_cmp);
    println!(
        "{name} median_ns={} allocations={} bytes={}",
        samples[5], delta.0, delta.1
    );
}
fn main() {
    measure("j0", leto_ops::j0);
    measure("j1", leto_ops::j1);
    measure("erf", leto_ops::erf);
    measure("jn26", |x| leto_ops::jn(26, x));
    measure("k0", leto_ops::bessel_k0);
    // Exercise identical regimes on the old and new revisions. The latter
    // uses local expansions on [2,32), except in neighborhoods of zeros.
    let panels = [2., 3., 4., 5., 6., 8., 9., 10., 12., 16., 25., 31.5];
    let fallback = [
        0.125, 0.5, 1., 1.999, 32., 33., 55.08, 80., 120., 256., 600., 1e16,
    ];
    measure_inputs("panels_j0", leto_ops::j0, panels);
    measure_inputs("panels_j1", leto_ops::j1, panels);
    measure_inputs("fallback_j0", leto_ops::j0, fallback);
    measure_inputs("fallback_j1", leto_ops::j1, fallback);
    // CANDIDATE
    // Same release binary and mixed inputs as the optimized scalar paths.
    measure("realfield_j0", <f64 as eunomia::RealField>::bessel_j0);
    measure("realfield_j1", <f64 as eunomia::RealField>::bessel_j1);
    measure_inputs(
        "panels_realfield_j0",
        <f64 as eunomia::RealField>::bessel_j0,
        panels,
    );
    measure_inputs(
        "panels_realfield_j1",
        <f64 as eunomia::RealField>::bessel_j1,
        panels,
    );
    measure_inputs(
        "fallback_realfield_j0",
        <f64 as eunomia::RealField>::bessel_j0,
        fallback,
    );
    measure_inputs(
        "fallback_realfield_j1",
        <f64 as eunomia::RealField>::bessel_j1,
        fallback,
    );
    measure("k1", leto_ops::bessel_k1);
    measure("spherical_j26", |x| leto_ops::spherical_bessel_j(26, x));
    measure("spherical_y26", |x| leto_ops::spherical_bessel_y(26, x));
    measure("spherical_j_0_to_26", |x| {
        let mut orders = [0.0; 27];
        leto_ops::spherical_bessel_j_sequence(x, &mut orders);
        black_box(&orders);
        orders[26]
    });
}
