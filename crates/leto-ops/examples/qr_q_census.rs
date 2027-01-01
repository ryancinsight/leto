//! Standalone, single-threaded Q census. Build this same driver against both
//! revisions. Serialization, factorization, and teardown are outside the timer.
use eunomia::{Bf16, F16};
use leto::Array2;
use leto_ops::{qr_decompose, QrDecomposition, RealScalar};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

struct Census;
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static FREES: AtomicUsize = AtomicUsize::new(0);

fn count(bytes: usize) {
    CALLS.fetch_add(1, Relaxed);
    BYTES.fetch_add(bytes, Relaxed);
}

// SAFETY: All pointers and layouts pass through unchanged to System.
// The accounting uses only non-allocating atomic operations.
unsafe impl GlobalAlloc for Census {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count(size);
        unsafe { System.realloc(p, layout, size) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        FREES.fetch_add(1, Relaxed);
        unsafe { System.dealloc(p, layout) }
    }
}

#[global_allocator]
static ALLOC: Census = Census;

fn measure<T: RealScalar>(qr: &QrDecomposition<T>, reps: usize) -> Array2<T> {
    let (m, n) = qr.shape();
    let mut total = 0;
    let mut out = None;
    for _ in 0..reps {
        drop(out.take());
        let start = Instant::now();
        let calls = CALLS.load(Relaxed);
        let bytes = BYTES.load(Relaxed);
        let frees = FREES.load(Relaxed);
        let q = black_box(black_box(qr).q());
        let allocated = BYTES.load(Relaxed) - bytes;
        let allocations = CALLS.load(Relaxed) - calls;
        let released = FREES.load(Relaxed) - frees;
        total += start.elapsed().as_nanos();
        assert_eq!(q.shape(), [m, m]);
        assert_eq!(
            (allocations, allocated, released),
            (usize::from(m != 0), m * m * size_of::<T>(), 0)
        );
        out = Some(q);
    }
    println!(
        "{} {m} {n} {reps} {} {} {}",
        std::any::type_name::<T>(),
        total / reps as u128,
        usize::from(m != 0),
        m * m * size_of::<T>()
    );
    out.expect("positive repetitions")
}

// Write inputs as well as outputs. A difference in factorization cannot be
// mistaken for a successful byte comparison of the materialization.
macro_rules! record {
    ($file:expr, $qr:expr, $reps:expr) => {{
        let qr = $qr;
        let q = measure(&qr, $reps);
        for slice in [
            qr.packed(),
            qr.heads(),
            qr.betas(),
            q.as_slice().expect("dense Q"),
        ] {
            for x in slice {
                $file.write_all(&x.to_bits().to_le_bytes()).expect("write");
            }
        }
    }};
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut file =
        BufWriter::new(std::fs::File::create(args.next().expect("dump path")).expect("create"));
    let suite = args.next();
    let large = suite.as_deref() == Some("large");
    let boundary = if cfg!(debug_assertions) { 64 } else { 2048 };
    let medium = if cfg!(debug_assertions) { 32 } else { 512 };
    let cases: &[(usize, usize, usize)] = if large {
        &[(2048, 129, 1)]
    } else if suite.as_deref() == Some("boundary") {
        &[
            (63, 5, boundary),
            (64, 5, boundary),
            (65, 5, boundary),
            (70, 35, medium),
        ]
    } else {
        &[
            (1, 1, 5000),
            (4, 3, 2000),
            (31, 7, 100),
            (64, 31, 10),
            (70, 35, 10),
            (127, 19, 4),
            (128, 19, 4),
            (129, 19, 4),
            (257, 35, 1),
        ]
    };
    for &(m, n, reps) in cases {
        let data: Vec<f32> = (0..m * n)
            .map(|i| {
                let d = (i / n).abs_diff(i % n);
                if d == 0 {
                    5.0
                } else {
                    0.01 / (1.0 + d as f32)
                }
            })
            .collect();
        let a = Array2::from_vec([m, n], data.clone()).expect("f32 shape");
        record!(file, qr_decompose(&a.view()).expect("f32 QR"), reps);
        if suite.as_deref() == Some("small") {
            let a = Array2::from_vec([m, n], data.into_iter().map(f64::from).collect())
                .expect("f64 shape");
            record!(file, qr_decompose(&a.view()).expect("f64 QR"), reps);
        }
    }
    if suite.as_deref() == Some("small") {
        // Non-unit heads, negative zeros and skipped reflectors. Keep the
        // same native rounding through both products and each accumulation.
        for m in [7, 129] {
            let tail: Vec<f32> = (0..m * 3)
                .map(|i| [-0.0, 0.03125, -0.126, 0.0, 0.119][i % 5])
                .collect();
            macro_rules! raw {
                ($convert:expr) => {{
                    let cv = $convert;
                    record!(
                        file,
                        QrDecomposition::from_raw_parts(
                            tail.iter().copied().map(cv).collect(),
                            [1.3, -1.0, -0.75].map(cv).to_vec(),
                            [0.4, -0.0, 0.3].map(cv).to_vec(),
                            m,
                            3
                        ),
                        1
                    );
                }};
            }
            raw!(F16::from_f32);
            raw!(Bf16::from_f32);
            raw!(std::convert::identity::<f32>);
            raw!(f64::from);
        }
    }
    file.flush().expect("flush");
}
