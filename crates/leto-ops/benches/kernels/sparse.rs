//! Timing cases for the sparse product and factorization allocation fixtures.

use super::sparse_fixtures::{
    arrowhead_system, banded_csr, HALF_BAND, SPGEMM_ORDER, SPMM_COLUMNS, SPMM_ORDER, SPMV_ORDER,
};
use criterion::Criterion;
use leto::{Array1, Array2};
use leto_ops::{
    spgemm, spmm_into, spmm_view_into, spmv_into, spmv_view_into, OrderingStrategy, SparseLuSolver,
};
use std::hint::black_box;

pub(super) fn bench_sparse_products(c: &mut Criterion) {
    let a = banded_csr(SPMV_ORDER, HALF_BAND);
    let a_view = a.as_view();
    let x = Array1::from_elem([SPMV_ORDER], 1.0);
    let x = x.view();
    let mut y = vec![0.0; SPMV_ORDER];
    c.bench_function("spmv_view/banded7_4096", |bencher| {
        bencher.iter(|| {
            spmv_view_into(black_box(&a_view), black_box(&x), black_box(&mut y))
                .expect("compatible SpMV fixture")
        });
    });
    c.bench_function("spmv_owned/banded7_4096", |bencher| {
        bencher.iter(|| {
            spmv_into(black_box(&a), black_box(&x), black_box(&mut y))
                .expect("compatible SpMV fixture")
        });
    });

    let a = banded_csr(SPMM_ORDER, HALF_BAND);
    let a_view = a.as_view();
    let b = Array2::from_elem([SPMM_ORDER, SPMM_COLUMNS], 1.0);
    let b = b.view();
    let mut out = vec![0.0; SPMM_ORDER * SPMM_COLUMNS];
    c.bench_function("spmm_view/banded7_512x16", |bencher| {
        bencher.iter(|| {
            spmm_view_into(black_box(&a_view), black_box(&b), black_box(&mut out))
                .expect("compatible SpMM fixture")
        });
    });
    c.bench_function("spmm_owned/banded7_512x16", |bencher| {
        bencher.iter(|| {
            spmm_into(black_box(&a), black_box(&b), black_box(&mut out))
                .expect("compatible SpMM fixture")
        });
    });

    let a = banded_csr(SPGEMM_ORDER, HALF_BAND);
    c.bench_function("spgemm/banded7_256", |bencher| {
        bencher.iter(|| black_box(spgemm(black_box(&a), black_box(&a)).expect("square SpGEMM")));
    });
}

pub(super) fn bench_sparse_lu(c: &mut Criterion) {
    let (a, b) = arrowhead_system();
    let rhs = b.view();
    for (name, ordering) in [
        ("natural_arrowhead_128", OrderingStrategy::Natural),
        ("amd_arrowhead_128", OrderingStrategy::AmdApproxMinDegree),
    ] {
        let solver = SparseLuSolver {
            ordering,
            ..SparseLuSolver::default()
        };
        c.bench_function(&format!("sparse_lu/{name}"), |bencher| {
            bencher.iter(|| {
                black_box(
                    solver
                        .solve_view(black_box(&a), black_box(&rhs))
                        .expect("diagonally dominant sparse system"),
                )
            });
        });
    }
}
