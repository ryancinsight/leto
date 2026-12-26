//! In CI, copy this file to examples and supply the base modules in legacy/.
//! Keep both implementations in this binary so CPU and allocator are identical.
use leto_ops::application::interpolation::{
    CubicSplineInterpolation as Candidate, Interpolation1D,
};
use std::{hint::black_box, time::Instant};
#[path = "legacy/cubic_spline.rs"]
mod baseline;
#[path = "legacy/search.rs"]
mod search;
use baseline::CubicSplineInterpolation as Base;

fn time<T>(mut build: impl FnMut() -> T, iterations: u32) -> f64 {
    let start = Instant::now();
    for _ in 0..iterations {
        black_box(build());
    }
    start.elapsed().as_secs_f64() * 1e9 / f64::from(iterations)
}

fn main() -> leto::Result<()> {
    for (n, reps) in [(512, 512), (4096, 64)] {
        let x: Vec<_> = (0..n).map(|i| f64::from(i) / f64::from(n - 1)).collect();
        let y: Vec<_> = x.iter().map(|t| (10. * t).sin()).collect();
        let base = || Base::new(black_box(x.clone()), black_box(y.clone())).expect("valid data");
        let candidate =
            || Candidate::new(black_box(x.clone()), black_box(y.clone())).expect("valid data");
        let old = base();
        let new = candidate();
        for i in 0..=10000 {
            let t = f64::from(i) / 10000.;
            assert_eq!(
                old.interpolate(t)?.to_bits(),
                new.interpolate(t)?.to_bits(),
                "n={n}, x={t}"
            );
        }
        time(base, reps);
        time(candidate, reps);
        let mut ratios = [0.; 51];
        let mut old_ns = ratios;
        let mut new_ns = ratios;
        for (i, r) in ratios.iter_mut().enumerate() {
            // Symmetric ABBA or BAAB blocks reduce bias from drift.
            let (a, b) = if i % 2 == 0 {
                let first = time(base, reps);
                let mid = time(candidate, 2 * reps);
                (first.midpoint(time(base, reps)), mid)
            } else {
                let first = time(candidate, reps);
                let mid = time(base, 2 * reps);
                (mid, first.midpoint(time(candidate, reps)))
            };
            old_ns[i] = a;
            new_ns[i] = b;
            *r = b / a;
        }
        for samples in [&mut old_ns, &mut new_ns, &mut ratios] {
            samples.sort_by(f64::total_cmp);
        }
        println!("natural n={n} bit_matches=10001 base_ns={:.1} candidate_ns={:.1} paired_median={:.5} p25={:.5} p75={:.5}",old_ns[25],new_ns[25],ratios[25],ratios[12],ratios[38]);
    }
    Ok(())
}
