//! Successful calls only. Construct inputs and warm up outside measurement.
use leto::{
    geometry::{se3_exp, se3_log_columns},
    Vector3,
};
use leto_ops::{kabsch_rigid_arrays, umeyama_similarity_arrays};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box as bb,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
struct Counting;
// SAFETY: Forward the original layout and pointer unchanged to System.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size(), Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static HEAP: Counting = Counting;
fn measure<T>(f: &impl Fn() -> T, n: usize) -> (f64, usize, usize) {
    bb(f());
    CALLS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    let start = Instant::now();
    for _ in 0..n {
        bb(f());
    }
    (
        start.elapsed().as_nanos() as f64 / n as f64,
        CALLS.load(Relaxed).div_ceil(n),
        BYTES.load(Relaxed).div_ceil(n),
    )
}
fn check<T>(name: &str, n: usize, f: impl Fn() -> T) {
    let mut ns = [0.0; 9];
    for sample in &mut ns {
        let (time, calls, bytes) = measure(&f, (100_000 / n).max(50));
        assert_eq!((calls, bytes), (0, 0), "{name}, n={n}");
        *sample = time;
    }
    ns.sort_by(f64::total_cmp);
    println!(
        "{name}, n={n}, median {:.1} ns, 0 calls, 0 requested bytes",
        ns[4]
    );
}
fn main() {
    let w = [0.2_f64, -0.3, 0.4, 1., -2., 3.];
    let g = se3_exp(w).expect("pose");
    let m = g.rotation.into_inner().to_rotation_matrix3();
    let col = |i: usize| Vector3::new(m[(0, i)], m[(1, i)], m[(2, i)]);
    check("SE3 exp", 1, || se3_exp(bb(w)).expect("pose"));
    check("SE3 log", 1, || {
        se3_log_columns(bb(col(0)), bb(col(1)), bb(col(2)), bb(g.translation)).expect("pose")
    });
    for n in [3, 32, 256, 4096] {
        let x: Vec<_> = (0..n)
            .map(|i| {
                let t = i as f64;
                [t.sin(), (1.3 * t).cos(), (0.21 * t).sin()]
            })
            .collect();
        let y: Vec<_> = x
            .iter()
            .map(|[a, b, c]| [-b + 1., a - 2., c + 3.])
            .collect();
        check("Kabsch", n, || {
            kabsch_rigid_arrays(bb(&x), bb(&y)).expect("fit")
        });
        check("Umeyama", n, || {
            umeyama_similarity_arrays(bb(&x), bb(&y)).expect("fit")
        });
        let vx: Vec<_> = x.into_iter().map(Vector3::from_array).collect();
        let vy: Vec<_> = y.into_iter().map(Vector3::from_array).collect();
        check("Kabsch vectors", n, || {
            leto_ops::kabsch_rigid(bb(&vx), bb(&vy)).expect("fit")
        });
        check("Umeyama vectors", n, || {
            leto_ops::umeyama_similarity(bb(&vx), bb(&vy)).expect("fit")
        });
    }
}
