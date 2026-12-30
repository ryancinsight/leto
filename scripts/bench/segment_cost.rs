//! Standalone allocator and elapsed time probe. Run with the hosted segment job.
//! Compare equal inputs and outputs, charging the control for its edge products.
//! Setup peak includes both topologies and all scratch. Report times, gate bytes.
use leto_ops::application::sparse::polynomial::{
    Error, Layout, Operation, Path, Plan, Rows, Topology,
};
use std::alloc::{GlobalAlloc, Layout as Mem, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

struct Counter;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static HEAP: Counter = Counter;
// SAFETY: delegate unchanged layouts and pointers to System, count successful requests.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Mem) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            ALLOCS.fetch_add(1, Relaxed);
            PEAK.fetch_max(LIVE.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Mem) {
        LIVE.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
}
fn start() -> usize {
    let live = LIVE.load(Relaxed);
    PEAK.store(live, Relaxed);
    ALLOCS.store(0, Relaxed);
    live
}
fn measure() -> (usize, usize) {
    (ALLOCS.load(Relaxed), PEAK.load(Relaxed))
}
fn benchmark(n: usize, u: usize) -> Result<(), Error> {
    let rows = n / 16;
    let s: Vec<_> = (0..n).map(|i| i * 37 % rows).collect();
    let r: Vec<_> = (0..n).map(|i| i / 16).collect();
    let init = |len: usize| {
        (0..len)
            .map(|i| ((i * 17 % 101) as f32 - 43.) / 53.)
            .collect::<Vec<_>>()
    };
    let x = init(rows * u);
    let y = init(n * u);
    let w = init(n * u);
    let mut out = vec![0f32; rows * u];
    let mut control = out.clone();
    let live = start();

    let gather = Layout::dense(Rows::Indexed(0), 1, u)?;
    let batch = Layout::dense(Rows::Batch, 1, u)?;
    let scatter = Layout::dense(Rows::Indexed(1), 1, u)?;
    let plan = Plan::<f32, 3>::new(
        u,
        vec![gather, batch, batch],
        vec![scatter],
        vec![Operation {
            inputs: [0, 1, 2],
            output: 0,
            paths: vec![Path {
                segments: [0; 3],
                target: 0,
                coefficient: 0.75,
            }],
        }],
    )?;
    let mut sender = Topology::new(rows, n)?;
    let mut receiver = Topology::new(rows, n)?;
    let mut tmp = plan.scratch(4)?;
    let overhead = measure().1 - live;
    start();
    sender.refresh(&s)?;
    receiver.refresh(&r)?;
    assert_eq!(measure().0, 0, "refresh allocations");
    let maps = [&sender, &receiver];
    let forward = |out: &mut [f32], tmp: &mut [f32], budget| {
        out.fill(0.);
        plan.execute(n, &maps, &[&x, &y, &w], &mut [Some(out)], tmp, budget)
            .expect("validated inputs");
    };
    let materialize = |out: &mut [f32]| {
        out.fill(0.);
        let mut buf = vec![0f32; n * u];
        for (e, row) in buf.chunks_exact_mut(u).enumerate() {
            let a = &x[s[e] * u..][..u];
            let b = &y[e * u..][..u];
            let c = &w[e * u..][..u];
            for j in 0..u {
                row[j] = 0.75 * a[j] * b[j] * c[j];
            }
        }
        for (e, row) in black_box(&buf).chunks_exact(u).enumerate() {
            let z = &mut out[r[e] * u..][..u];
            for j in 0..u {
                z[j] += row[j];
            }
        }
    };
    for budget in [1, 4] {
        forward(&mut out, &mut tmp, budget);
    }
    let before = start();
    materialize(&mut control);
    let peak = measure().1 - before;
    assert_eq!(out, control);
    let mut samples = [[0u128; 9]; 3];
    let mut counts = [0; 3];
    for i in 0..9 {
        for j in 0..3 {
            let k = (i + j) % 3;
            start();
            let t = Instant::now();
            match k {
                0 => materialize(&mut control),
                1 => forward(&mut out, &mut tmp, 1),
                _ => forward(&mut out, &mut tmp, 4),
            }
            samples[k][i] = t.elapsed().as_nanos();
            counts[k] = counts[k].max(measure().0);
            assert_eq!(out, control);
        }
    }
    let input =
        (x.len() + y.len() + w.len() + out.len()) * 4 + 2 * n * std::mem::size_of::<usize>();
    println!("n={n} u={u} common_bytes={input} materialized_extra={peak} plan_peak_extra={overhead} scratch4_included={} alloc_max={counts:?}",tmp.len()*4);
    for (label, t) in ["materialized", "serial", "pool4"].iter().zip(&mut samples) {
        t.sort();
        println!("{label} ns={t:?} median={}", t[4]);
    }

    assert_eq!(&counts[1..], &[0, 0], "warm fused allocations");
    assert!(overhead < peak, "plan heap exceeded the edge temporary");
    Ok(())
}
fn main() -> Result<(), Error> {
    for n in [4096, 65536] {
        benchmark(n, 64)?;
    }
    Ok(())
}
