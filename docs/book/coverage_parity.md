# Coverage and Parity

Leto's coverage claims are scored, not asserted. The parity matrix in
[`docs/completeness/parity_matrix.md`](https://github.com/ryancinsight/leto/blob/main/docs/completeness/parity_matrix.md)
compares Leto row by row against a named oracle — ndarray 0.16 for the
array surface, nalgebra 0.35 for dense linear algebra, NumPy where neither
Rust crate is the reference — and grades each row with one of five
statuses:

- **Complete** — generic surface + differential test + oracle benchmark.
- **Verified** — generic surface + differential test; no perf benchmark yet.
- **Partial** — a subset of the oracle's behavior is present.
- **Missing** — no Leto counterpart.
- **Excluded(reason)** — outside the parity denominator, with the
  rationale recorded.

This chapter explains how the grading works and summarizes where Leto
stands. The matrix itself is the living scoreboard; this page is a
snapshot and links back to it rather than restating every row.

## How differential testing works

A differential test feeds the same inputs to Leto and to the oracle crate
and compares the outputs — values, shapes, and error behavior — instead of
checking Leto against hand-computed expectations alone. Where a closed
form exists, tests use both: the closed form pins the mathematics, the
oracle pins the semantics (tie-breaking, axis conventions, edge cases)
that prose specifications leave ambiguous.

Each matrix row names its evidence. `parity.rs` and `oracle_parity.rs`
are the differential test files; `kernels.rs` is the Criterion benchmark
suite that runs the same cases against the oracle, which is what promotes
a row from Verified to Complete. Runnable end-to-end examples
(`scalar_reference_parity.rs`, `poisson_sparse_lu_accuracy.rs`) supplement
the focused contract tests: they check accumulated quantities against
stated error bounds (for example the `γₙ` rounding bound on sums, dot
products, and matrix products) on realistic workloads, but they do not
replace the per-row tests that own each status.

## Where Leto stands

### ndarray array surface

All 28 enumerated array rows — construction, rank aliases, slicing,
transpose, broadcast, axis iteration, reshape, elementwise and scalar
arithmetic, unary math, map/zip families, reductions, scans, matmul,
structural ops, seeded random, operator overloads, the dynamic-rank
carrier, and the iterator/chunk/window/lane surface — sit at Verified or
Complete, with no Partial or Missing rows. Statistics rows (variance,
quantile/median with five interpolations, covariance, Pearson
correlation) are likewise Verified against ndarray-stats and NumPy
oracles.

### nalgebra linear-algebra surface

Every implemented decomposition and property row is Verified or
Complete, including the rank-revealing and secondary factorizations:
full-pivot LU, column-pivoted QR, Bunch–Kaufman, UDU, rank-revealing SVD
with pseudo-inverse, non-symmetric eigenvalues via real Schur,
Hessenberg and bidiagonal reductions, matrix exponential and powers,
trace, numerical rank, and Kronecker products. Decompositions are
reachable both as free functions and as fluent methods on any rank-2
receiver (`m.lu()`, `m.det()`, `m.solve(&b)`).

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
| Dtypes | Partial | f32/f64 SIMD kernels, integer and complex support; no bool or f16/bf16 kernels |
| Special functions | Partial | erf, Bessel J/K subset, sinc, digamma, Legendre; no gamma/beta or elliptic families |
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

The pattern is consistent: elementwise, reduction, and strided-view cases
run at or ahead of the oracles, while dense matmul trails by roughly 2×
and is tracked as an open item in the matrix. Internal release benchmarks
and their recorded medians live in
[`docs/benchmarks.md`](https://github.com/ryancinsight/leto/blob/main/docs/benchmarks.md);
a public, vs-incumbent benchmark page is planned but does not exist yet,
and no number on this page should be read as one.

## Source data

The full row-by-row matrix, with per-row evidence files, is
[`docs/completeness/parity_matrix.md`](https://github.com/ryancinsight/leto/blob/main/docs/completeness/parity_matrix.md).
It is updated per closed row; when this chapter and the matrix disagree,
the matrix wins.
