# Coverage and Parity

Leto tracks its coverage row by row. The parity matrix in
[`docs/completeness/parity_matrix.md`](https://github.com/ryancinsight/leto/blob/main/docs/completeness/parity_matrix.md)
lists each operation beside a named reference — ndarray 0.16 for the
array surface, nalgebra 0.35 for dense linear algebra, NumPy where neither
Rust crate is the reference — and grades it with one of five
statuses:

- **Complete** — generic surface, value tests, and a benchmark.
- **Verified** — generic surface and value tests; no benchmark yet.
- **Partial** — a subset of the oracle's behavior is present.
- **Missing** — no Leto counterpart.
- **Excluded(reason)** — outside the parity denominator, with the
  rationale recorded.

This chapter explains how the grading works and summarizes where Leto
stands. The matrix is the row-by-row record; this page is a snapshot and
links back to it rather than restating every row.

## How the rows are tested

ndarray and nalgebra name what each row should cover. They are not run as
part of Leto's tests: both were dev-dependencies until July 2026 and have
since been removed. The matrix's legend and evidence notes still describe
the older differential tests against them.

Today the Rust tests compare Leto with closed forms, plain reference
loops, and mathematical invariants such as reconstruction and
orthogonality. `parity.rs` and `oracle_parity.rs` under
`crates/leto-ops/tests` hold the per-row tests, and the Criterion suite in
`crates/leto-ops/benches/kernels` measures Leto alone. The Python bindings
are the live comparison with another library: `test_numpy_parity.py` runs
them against NumPy and SciPy on identical inputs.

Runnable end-to-end examples (`scalar_reference_parity.rs`,
`poisson_sparse_lu_accuracy.rs`) supplement the per-row tests: they check
accumulated quantities against stated error bounds (for example the `γₙ`
rounding bound on sums, dot products, and matrix products) on realistic
workloads.

## Where Leto stands

### ndarray array surface

The array rows — construction, rank aliases, slicing,
transpose, broadcast, axis iteration, reshape, elementwise and scalar
arithmetic, unary math, map/zip families, reductions, scans, matmul,
structural ops, seeded random, operator overloads, the dynamic-rank
carrier, and the iterator/chunk/window/lane surface — sit at Verified or
Complete, with no Partial or Missing rows. The statistics rows (variance,
quantile/median with five interpolations, covariance, Pearson
correlation) are Verified too, against closed forms and reference loops.

### nalgebra linear-algebra surface

Every decomposition and property row the matrix lists is Verified or
Complete, including the rank-revealing and secondary factorizations:
full-pivot LU, column-pivoted QR, Bunch–Kaufman, UDU, rank-revealing SVD
with pseudo-inverse, non-symmetric eigenvalues via real Schur,
Hessenberg and bidiagonal reductions, matrix exponential and powers,
trace, numerical rank, and Kronecker products. Decompositions are
reachable both as free functions and as fluent methods on any rank-2
receiver (`m.lu()`, `m.det()`, `m.solve(&b)`).

nalgebra also ships a polar decomposition, a public symmetric
tridiagonalization, and complex versions of most factorizations. Leto's
decompositions are real-valued, apart from the Hermitian eigensolver and
the complex solve and inverse.

Two nalgebra rows are left out of the parity score, per ADR 0008:
compile-time fixed *shapes* on the array type (type-level dimensions
would fork the const-rank core type) and the geometry surface. Leto does
ship a small set of both outside that score: `FixedMatrix` and
`FixedVector`, and points, vectors, quaternions, and rigid transforms in
`leto::geometry`. They are not graded against nalgebra.

### Known gaps

Measured against the wider NumPy surface (audit of 2026-12-16), the
honest gaps are:

| Area | Status | Note |
| --- | --- | --- |
| `arange` / `linspace` / `logspace` | Missing | zeros/ones/eye/from-function exist; the range constructors do not |
| `sort` / `argsort` / `partition` | Missing | only `topk_axis` on dense arrays |
| `histogram` / `bincount` | Missing | — |
| Polynomials | Missing | no polynomial type or `polyfit`; Legendre *functions* exist |
| `.npy` / `.npz` I/O | Missing | the Python bridge converts live NumPy arrays in memory only |
| Random | Partial | seeded uniform/normal over Xorshift64; no other distributions, shuffle, or Generator API |
| Dtypes | Partial | SIMD kernels for f32, f64, f16, and bf16, plus integer and complex support; no bool kernels |
| Special functions | Partial | erf, erfc, log-gamma, digamma, sinc, Bessel J/K subset, Legendre; no gamma, beta, or elliptic functions |
| Masked arrays | Missing | no masked-array type |

FFT is absent by design, not by omission: spectral transforms are owned
by Atlas's `apollo` crates (`apollo-fft`, with `apollo-leto-interop`
bridging the two), and Leto's contiguity and memory-order slice access
exists partly to serve Apollo's in-place kernels.

## Performance snapshot

The matrix's first-pass comparison (2026-06-14, AVX2, Windows 11 x86_64;
median of Criterion sample-size 10; identical pinned f64 inputs):

| Benchmark | Leto | ndarray | nalgebra | Note |
| --- | --- | --- | --- | --- |
| add 64k | 18.9 µs | 13.3 µs | — | ~1.43× slower |
| exp 64k | 638 µs | 761 µs | — | ~0.84× (faster) |
| sum 64k | 3.53 µs | 4.53 µs | — | ~0.78× (faster) |
| dot 64k | 7.06 µs | 9.35 µs | — | ~0.76× (faster) |
| matmul 64² | 17.4 µs | 8.49 µs | 8.78 µs | ~2.05× slower (open) |
| matmul 128² | 109 µs | 66.5 µs | 62.9 µs | ~1.64× slower (open) |
| matmul 256² | 1.06 ms | 496 µs | 505 µs | ~2.14× slower (open) |
| sum reverse 256² | 4.78 µs | 6.07 µs | — | faster |
| norm_l2 reverse 256² | 9.35 µs | 30.9 µs | — | faster |

In that June run, reductions, `exp`, and the reversed views were faster
than the references, elementwise add was slower, and dense matmul trailed
by roughly 2×. The last comparison with ndarray, on 2026-07-23 with
parallel matmul, had Leto slower at 64², level at 128² within the
confidence intervals, and about 4× faster at 256². The matrix also records
singular values at about 3.6–3.8× nalgebra's time. These are single-machine
measurements. The July audit and Leto's own release medians are in
[`docs/benchmarks.md`](https://github.com/ryancinsight/leto/blob/main/docs/benchmarks.md);
a public, vs-incumbent benchmark page is planned but does not exist yet,
and no number on this page should be read as one.

## Source data

The full row-by-row matrix, with per-row evidence files, is
[`docs/completeness/parity_matrix.md`](https://github.com/ryancinsight/leto/blob/main/docs/completeness/parity_matrix.md).
It is updated per closed row; where this chapter and a row's status
disagree, the matrix wins.
