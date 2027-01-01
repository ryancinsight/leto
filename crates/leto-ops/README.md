# leto-ops

Math, reduction, SIMD, and parallel kernels for [`leto`](https://github.com/ryancinsight/leto/blob/main/crates/leto/README.md)
arrays.

`leto-ops` is the compute half of the [Leto workspace](https://github.com/ryancinsight/leto/blob/main/README.md). It
adds elementwise arithmetic, reductions, matrix multiplication, dense linear
algebra, sparse formats and solvers, and CPU attention on top of the layout and
storage types `leto` defines.

```rust
use leto::Array2;
use leto_ops::MatrixDecompose;

let a = Array2::<f64>::from_shape_fn([3, 3], |[i, j]| if i == j { 2.0 } else { 0.5 });
let qr = a.qr()?;
let r = qr.r();
assert_eq!(r.shape(), [3, 3]);
assert_eq!((r[[1, 0]], r[[2, 0]], r[[2, 1]]), (0.0, 0.0, 0.0));
// Strict diagonal dominance guarantees full rank.
assert!((0..3).all(|i| r[[i, i]].abs() > 0.0));
# Ok::<(), leto::LetoError>(())
```

## What is here

- One generic `binary_map::<Op, T, N>` traversal behind `add`, `sub`, `mul`,
  and `div`, with broadcasting into a caller-owned output shape.
- Strided map kernels derive cache-line micro-tiles from the process-cached
  topology; `map_into_with_cache_geometry` and
  `binary_map_with_cache_geometry` accept an explicit policy when external
  topology is authoritative.
- Native `f32`/`f64` paths route through Hermes SIMD, which runtime-dispatches
  AVX-512/AVX2/NEON with a scalar fallback. SIMD is not a build feature.
- `ComplexLayout::transpose_complex_matrices` moves homogeneous row-major matrix batches into
  transposed caller-owned storage. Measured high-count small matrices use
  exact-width Hermes register tiles; other shapes call Leto's checked,
  cache-blocked `transpose_copy` directly, and under `parallel` a batch of at
  least a mebibyte — one large matrix included — is written in tasks of whole
  destination rows.
- `ComplexLayout::transpose_square_inplace` exchanges a complex square's rows and columns in
  borrowed storage, with checked extents and no allocation on success or
  rejection. `SquareTransposeError` retains overflowing sides or mismatched
  storage dimensions without changing the input.
  Movement preserves every scalar bit, including NaN payloads and signed zero.
- Keep-dim axis reductions (`sum_axis`, `mean_axis`, `min_axis`, `max_axis`)
  and their caller-owned `*_into` forms, sharing one ZST-selected traversal.
- Unary math markers (`ExpOp`, `LnOp`, `SqrtOp`, …) over a `RealScalar` bound,
  plus `map_into` / `mapv` / `map` / `map_inplace`.
- `matmul` and `batched_matmul` writing into caller-owned output, over
  contiguous and strided/transposed inputs.
- Dense decompositions: LU (partial and full pivot), QR (Householder and
  column-pivoted), Cholesky, UDU, Bunch-Kaufman, Hessenberg, bidiagonalization,
  rank-revealing thin SVD, symmetric and Hermitian eigensolvers, the
  general non-symmetric `eigenvalues`, and real `schur`.
- Direct solvers: `solve`, `solve_least_squares` (column-pivoted QR), and
  `pinv`. Krylov recurrences live in Athena (Atlas ADR 0033), not here.
- Sparse `CooMatrix` / `CsrMatrix` / `CscMatrix` with `spmv`, `spmm`, `spgemm`,
  and a sparse LU (`SparseLuSolver`).
- A fluent rank-2 trait layer (`MatrixProduct`, `MatrixNorm`,
  `MatrixDecompose`, `MatrixSolve`, `MatrixProperties`, `MatrixFunction`) whose
  methods are zero-cost delegators to the free-function kernels.

## Runnable examples

```sh
cargo run --locked -p leto-ops --example scalar_reference_parity
cargo run --locked -p leto-ops --example poisson_sparse_lu_accuracy
```

Both are deterministic, CI-safe accuracy harnesses checked against
analytically derived bounds, not benchmarks.

## Documentation

API docs: <https://docs.rs/leto-ops>

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/ryancinsight/leto/blob/main/LICENSE-APACHE) or
[MIT license](https://github.com/ryancinsight/leto/blob/main/LICENSE-MIT) at your option.

Complex movement binds statically through `ComplexLayout`. Generic callers add
`T: ComplexLayout` and invoke the operation on `T`; see
[the migration contract](https://github.com/ryancinsight/leto/blob/main/docs/adr/0027-hermes-complex-batch-transpose.md).
