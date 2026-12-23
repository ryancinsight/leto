# Coverage and Parity

Leto tracks its coverage row by row. The parity matrix in
[`docs/completeness/parity_matrix.md`](https://github.com/ryancinsight/leto/blob/main/docs/completeness/parity_matrix.md)
lists each operation beside a named reference — ndarray 0.16 for the
array surface, nalgebra 0.35 for dense linear algebra, a companion crate
or a closed form for some of the rest — and grades it with one of five
statuses:

- **Complete** — generic surface, value tests, and a benchmark recorded
  against the reference.
- **Verified** — generic surface and value tests; no benchmark against the
  reference recorded.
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
orthogonality. They live in `crates/leto/tests/core` and
`crates/leto-ops/tests/ops`, where `parity.rs` and `oracle_parity.rs` cover
a first set of rows and most decompositions have files of their own. The
Criterion suite in `crates/leto-ops/benches/kernels` measures Leto alone. The Python bindings
are the live comparison with another library: `test_numpy_parity.py` runs
them against NumPy and SciPy on identical inputs.

Runnable end-to-end examples (`scalar_reference_parity.rs`,
`poisson_sparse_lu_accuracy.rs`) supplement the per-row tests: they check
accumulated quantities against stated error bounds (for example the `γₙ`
rounding bound on sums, dot products, and matrix products) on realistic
workloads.

## Where Leto stands

### ndarray array surface

The array rows — construction, rank aliases, slicing, transpose, broadcast, axis iteration, reshape, elementwise and scalar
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

Measured against the wider NumPy surface, the honest gaps as of December
2026 are:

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

The latest recorded comparison with other crates is for dense `f64` matmul,
from 2026-08-28, run outside the repository against ndarray 0.16 and
nalgebra 0.34. Leto's serial kernel took this share of ndarray's time on a
performance core:

| Matrix size | Leto time / ndarray time |
| --- | --- |
| 64² | 0.77 |
| 128² | 0.79 |
| 256² | 0.85 |
| 512² | 0.85 |

The same kernel was 2–3× faster than nalgebra's. On an efficiency core it
was level with ndarray except at 128², where it took 1.28× as long. These
are single-host measurements on one AVX2 machine. They replace the June
2026 matmul figures in the parity matrix, where Leto trailed.

Not every row is ahead. The matrix's June run has elementwise add at 1.43×
ndarray's time, with `exp`, `sum`, and `dot` faster. The changelog records
decomposition timings beside nalgebra's as each kernel changed; singular
values at 64×64 last stood at about 2.3× nalgebra's time.

Methods, limits, and Leto's own release medians are in
[`docs/benchmarks.md`](https://github.com/ryancinsight/leto/blob/main/docs/benchmarks.md).

## Source data

The full row-by-row matrix, with per-row evidence files, is
[`docs/completeness/parity_matrix.md`](https://github.com/ryancinsight/leto/blob/main/docs/completeness/parity_matrix.md).
It is updated per closed row; where this chapter and a row's status
disagree, the matrix wins.
