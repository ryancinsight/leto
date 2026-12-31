//! Scalar performance qualification for the shared large-argument anchors.
//! The same fixture builds against the prior release.
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use leto_ops::{bessel_i0e, bessel_i1e};
use std::hint::black_box;

fn bench_bessel_i_anchors(c: &mut Criterion) {
    let mut group = c.benchmark_group("bessel_i_anchors");
    for (case, t) in [
        ("series", 5.0),
        ("asymptotic", 100.0),
        ("before_central", 1048575.0),
        ("central", 1048576.0),
        ("broad", 1e8),
        ("largest", f64::MAX),
    ] {
        group.bench_with_input(BenchmarkId::new("pair", case), &t, |b, &t| {
            b.iter(|| black_box((bessel_i0e(black_box(t)), bessel_i1e(black_box(t)))));
        });
    }
    group.finish();
}

criterion_group!(benches, bench_bessel_i_anchors);
criterion_main!(benches);
