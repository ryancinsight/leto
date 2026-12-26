//! Run with cargo run --locked --release -p leto-ops --example interpolation_cost.
//! Counts successful allocation requests and requested bytes, not RSS.
use leto_ops::application::interpolation::{
    BSpline, CubicSplineInterpolation, GridBounds, GridMethod, GridWorkspace, Interpolation1D,
    RegularGrid, SplineBoundary,
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

struct Count;
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOCATOR: Count = Count;
// SAFETY: Layout and ownership pass unchanged to the system allocator.
// Atomics cannot allocate. Default realloc uses alloc, copy and dealloc.
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: The caller supplies a valid layout.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            CALLS.fetch_add(1, Relaxed);
            BYTES.fetch_add(layout.size(), Relaxed);
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: All allocations came from System with this layout.
        unsafe {
            System.dealloc(ptr, layout);
        }
    }
}
fn measure<T>(label: &str, reps: u32, mut op: impl FnMut() -> T) -> (usize, usize) {
    black_box(op());
    CALLS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    black_box(op());
    let stats = (CALLS.load(Relaxed), BYTES.load(Relaxed));
    let mut times = [0.; 9];
    for sample in &mut times {
        let start = Instant::now();
        for _ in 0..reps {
            black_box(op());
        }
        *sample = start.elapsed().as_secs_f64() * 1e9 / f64::from(reps);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{label} median_ns={:.1} allocations={} requested_bytes={}",
        times[4], stats.0, stats.1
    );
    stats
}
fn main() -> leto::Result<()> {
    for n in [512, 4096] {
        println!("n={n}");
        let x: Vec<_> = (0..n).map(|i| f64::from(i) / f64::from(n - 1)).collect();
        let y: Vec<_> = x.iter().map(|&v| (v * 10.).sin()).collect();
        let natural = || CubicSplineInterpolation::new(x.clone(), y.clone()).expect("natural");
        let (calls, bytes) = measure("natural", 100, natural);
        assert_eq!((calls, bytes), (5, (5 * n as usize - 2) * size_of::<f64>()));
        let s = natural();
        assert_eq!(
            measure("natural value", 10000, || s
                .interpolate(black_box(0.41))
                .expect("value")),
            (0, 0)
        );
        let fit = || BSpline::fit(&x, &y, 5, None, SplineBoundary::NotAKnot).expect("spline");
        let (_, cost) = measure("quintic", 10, fit);
        assert!(cost < 256 * n as usize);
        let spline = fit();
        assert_eq!(
            measure("quintic derivative", 10000, || spline
                .derivative(black_box(0.41), 1)
                .expect("slope")),
            (0, 0)
        );
        let t: Vec<_> = std::iter::repeat_n(0., 4)
            .chain(x[1..x.len() - 1].iter().step_by(4).copied())
            .chain([1.; 4])
            .collect();
        let weights: Vec<_> = y.iter().map(|v| v.abs() + 1.).collect();
        let (calls, bytes) = measure("weighted QR", 10, || {
            BSpline::least_squares(&x, &y, &t, 3, Some(&weights)).expect("QR")
        });
        assert!(calls <= 4 && bytes <= 16 * n as usize);
        let (calls, bytes) = measure("fixed smoothing", 2, || {
            BSpline::smoothing(&x, &y, None, Some(0.001)).expect("smooth")
        });
        assert!(calls <= 7 && bytes <= 640 * n as usize);
        if n == 512 {
            let (calls, bytes) = measure("GCV", 1, || {
                BSpline::smoothing(&x, &y, None, None).expect("GCV")
            });
            assert!(calls <= 10 && bytes < 1200 * n as usize);
        }
    }
    let axis: Vec<_> = (0..24).map(f64::from).collect();
    let values: Vec<_> = (0..24 * 24 * 24).map(|i| f64::from(i).sin()).collect();
    let build = || {
        RegularGrid::new(
            vec![axis.clone(); 3],
            values.clone(),
            1,
            GridMethod::Quintic,
            GridBounds::Error,
        )
        .expect("tensor")
    };
    let (calls, bytes) = measure("24^3 quintic grid", 4, build);
    // Includes a clone of the input. Auxiliary storage must fit in 16 KiB.
    assert!(calls <= 21 && bytes <= values.len() * size_of::<f64>() + 16 * 1024);
    let grid = build();
    let mut work = GridWorkspace::default();
    let mut out = [0.];
    assert_eq!(
        measure("grid partial", 2000, || {
            grid.evaluate_into(
                black_box(&[4.1, 8.3, 13.2]),
                &[1, 0, 1],
                &mut out,
                &mut work,
            )
            .expect("partial");
            out[0]
        }),
        (0, 0)
    );
    Ok(())
}
