# Leto: N-Dimensional Arrays and Linear Algebra for Rust

Leto is a const-rank, zero-copy N-dimensional array library for Rust. Rank
is a compile-time parameter, shapes and strides are runtime values, and
views — slicing, transposition, broadcasting — borrow storage instead of
copying it. On top of that core sits a dense linear-algebra suite with
nalgebra's main decompositions, sparse storage and solvers, and the
elementwise, reduction, convolution, and attention kernels a numerics
codebase needs day to day.

Two crates:

- [`leto`](crates/leto/README.md) — the array core: layouts, storage
  backends (owned, borrowed, stack-allocated, sparse), zero-copy views,
  slicing, broadcasting, elementwise operators, reductions, and statistics.
- [`leto-ops`](crates/leto-ops/README.md) — the kernels: elementwise math,
  matmul, dense and sparse linear algebra, convolution, attention, and
  optimization extras, with SIMD and parallel dispatch.

Python users reach a subset of these kernels through
[`leto-python` on PyPI](https://pypi.org/project/leto-python/), a thin
PyO3/NumPy boundary with wheels for CPython 3.9–3.13.

## Install

```sh
cargo add leto leto-ops
```

```rust
use leto::{Array1, Array2};
use leto_ops::MatrixSolve; // fluent det(), solve(), inv(), pinv(), …

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Const-rank arrays: rank is a type parameter, shapes are values.
    let a = Array2::from_vec((2, 2), vec![4.0, 1.0, 1.0, 3.0])?;
    let b = &a + &Array2::<f64>::eye(2); // elementwise operators live in `leto`
    assert_eq!(b[[0, 0]], 5.0);

    // Dense linalg lives in `leto-ops`: free functions and fluent methods.
    assert_eq!(a.det()?, 11.0);
    let rhs = Array1::from_vec(2, vec![1.0, 2.0])?;
    let x = a.solve(&rhs.view())?;
    assert!((x[[0]] - 1.0 / 11.0).abs() < 1e-12);
    Ok(())
}
```

## Why Leto

- **Const-rank, zero-copy by default.** `Array<T, S, N>` fixes rank at
  compile time while shapes stay dynamic; slicing with negative indices and
  steps, new axes, and ellipsis produces views, not copies, and broadcasting
  reuses source strides.
- **Dense linear algebra.** LU with partial and full
  pivoting, QR with and without column pivoting, Cholesky, Bunch–Kaufman
  and UDU for symmetric-indefinite systems, SVD (rank-revealing), Schur,
  Hessenberg and bidiagonal reductions, symmetric and Hermitian
  eigensolvers, matrix exponential and powers, pseudo-inverse, and NNLS.
  All are free functions, and most are also fluent methods (`a.det()`,
  `a.solve(&b)`) on any rank-2 array.
- **Sparse and beyond-dense extras.** CSR/CSC/COO storage in the core;
  sparse LU and SpGEMM, convolution and transposed convolution, scaled
  dot-product attention, pooling, and L-BFGS in `leto-ops`.
- **Tested against known answers.** Rust kernels are checked against closed
  forms, reference loops, and mathematical invariants with stated error
  bounds, and the Python bindings against NumPy and SciPy on the same
  inputs. Coverage is tracked row by row against ndarray and nalgebra: see
  [Coverage and parity](https://ryancinsight.github.io/leto/coverage_parity.html).

## How It Compares, and Current Limits

Like `ndarray`, Leto fixes rank at compile time for its main array type and
offers a dynamic-rank carrier (`ArrayD`) for boundaries; Leto adds the
linear algebra in the same workspace. Against `nalgebra`, Leto keeps
the dimensions of its main array type as runtime values. Both ship the main
dense decompositions, Bunch–Kaufman, UDU, and full-pivot LU included. Leto adds an NNLS solver;
nalgebra adds polar decomposition and complex versions of most
factorizations. Against NumPy, Leto is native Rust with no interpreter
boundary — and a smaller surface. The honest gaps today: no
`arange`/`linspace` constructors yet, no general `sort`/`argsort` (only
`topk_axis`), random limited to seeded uniform/normal, no boolean kernels,
and no `.npy`/`.npz` file I/O from Rust. FFT is not a gap but a boundary:
spectral transforms live in Atlas's `apollo` crates, which consume Leto
views. The full matrix is in the
[coverage and parity chapter](https://ryancinsight.github.io/leto/coverage_parity.html).

## Learn More

- API documentation: [docs.rs/leto](https://docs.rs/leto),
  [docs.rs/leto-ops](https://docs.rs/leto-ops)
- Book: [ryancinsight.github.io/leto](https://ryancinsight.github.io/leto/)
- Python bindings: [`leto-python` on PyPI](https://pypi.org/project/leto-python/)
- Benchmarks and verification notes: [docs/benchmarks.md](docs/benchmarks.md)

## Background

Leto is a Rust workspace for N-dimensional strided array layouts, zero-copy
views, storage backends, and array operations. It replaces direct `ndarray`
and `nalgebra` usage as the shared non-differentiable memory, layout, and
dense-linear-algebra vocabulary between Atlas spectral transforms (`apollo`)
and tensor/autodiff systems (`coeus`, the Atlas replacement for `burn`).

Leto/Leto-ops 0.46 follows the Eunomia 0.10 provider cohort. Direct Rust
consumers advance numeric, SIMD, comparison and allocation requirements
alongside Leto; numerical kernels and layouts remain unchanged. The
[source-identity decision](docs/adr/0029-provider-source-identity-during-coevolution.md)
requires provider-first integration and one nominal type identity.

## Role In Atlas

Leto sits between:

- `mnemosyne`: optional aligned allocation and memory policy (which itself
  consumes `themis` placement law and `melinoe` branded-capability proofs).
- `moirai`: parallel scheduling for elementwise and reduction operations.
- `hermes`: SIMD-backed scalar/vector execution.
- `apollo`: spectral transforms that need shared 1D/2D/3D array views.
- `coeus`: tensor and autodiff systems that need layout-compatible storage
  without making Apollo depend on Coeus.

Layer boundary: Leto owns layout, storage, views, slicing, broadcasting,
elementwise math, reductions, matmul, shape ops, dense linear algebra, scaled
dot-product attention on CPU, and the narrow CPU CSR sparse-dense parity
kernels. Coeus owns autodiff graphs, NN orchestration, optimizers, and backend
selection; accelerator attention kernels belong to Hephaestus. Leto's
`stateful_update` optimizer rules are the CPU oracle for Hephaestus
conformance (ADR 0022), not production optimizer ownership. Apollo owns
Fourier, spectral, and transform kernels. `themis` and `melinoe` are consumed
indirectly via `mnemosyne`/`moirai`, not as direct leto dependencies.

## Naming

The name is intentional. In Greek mythology, Leto is the daughter of Coeus and
mother of Apollo. In Atlas architecture, `leto` is the shared array substrate
between `coeus` and `apollo`, so the name matches both the repository naming
scheme and the crate responsibility.

## Workspace

| Crate | Responsibility |
| --- | --- |
| [`leto`](crates/leto/README.md) | Core const-rank layout, slicing, array, view, and storage primitives. |
| [`leto-ops`](crates/leto-ops/README.md) | Elementwise arithmetic, reductions, matrix multiplication, dense and sparse linear algebra, SIMD hooks, and Moirai-backed parallel loops. |
| [`leto-python`](crates/leto-python/README.md) | Thin PyO3/NumPy boundary over Rust operations with GIL release around compute. |

## Python Releases

GitHub Releases tagged `leto-python-v<version>` build locked CPython 3.9–3.13
wheels for Linux, Windows, and macOS. The workflow installs and imports each
wheel as `leto_python`, verifies that its `leto-python` metadata version matches
the release tag, attests and attaches the exact wheel set to the GitHub Release,
then publishes those same artifacts to PyPI through OIDC Trusted Publishing.
The tag version must equal the Python binding's Cargo package version. Pull
requests run the same 30-row wheel matrix in verification mode, without release
attachment or PyPI publication.

## Rust Crate Releases

The `Crates.io Release` workflow validates a named workspace package on manual
dispatch. After that package's required first release is published locally and
its crates.io Trusted Publisher is registered, a GitHub Release tagged
`crate-<package>-v<version>` packages, verifies, and publishes the matching
Cargo version with a short-lived OIDC token. Validation runs in a separate
read-only job. The publish job is bound to the GitHub `crates-io` environment;
register each package's Trusted Publisher with that environment. `leto-python`
remains a wheel-only artifact and is marked `publish = false` for crates.io.

## Core API

The core type model separates layout from storage:

```rust
use leto::{Array, Layout, SliceArg, VecStorage};

let layout = Layout::c_contiguous([2, 3, 4])?;
let storage = VecStorage::new((0..24).collect::<Vec<_>>());
let array = Array::new(layout, storage)?;

let view = array.slice_with::<2>(&[
    SliceArg::Index(-1),
    SliceArg::NewAxis,
    SliceArg::range(Some(1), None, 1),
    SliceArg::Index(2),
])?;

assert_eq!(view.shape(), [1, 2]);
# Ok::<(), leto::LetoError>(())
```

### Layout Features

- C-contiguous and Fortran-contiguous layout construction.
- Const-rank shape and stride storage.
- Rank-readable aliases for `Array1`, `Array2`, `Array3`, `ArrayView1`,
  `ArrayView2`, `ArrayView3`, and mutable view variants.
- Owned-array constructors for `zeros`, `from_elem`, `from_vec`,
  `from_shape_vec`, `from_shape_fn`, `from_fn`, `eye`, iterator `collect`, and
  `into_vec`.
- `AxisIter` and `AxisIterMut` subview iteration over a selected axis.
- Named rank-2 `rows`, `columns`, `rows_mut`, and `columns_mut` helpers over
  the same zero-copy axis iterator implementation.
- Physical offset calculation.
- Zero-copy slicing, transposition, and broadcasting.
- Broadcast preserves source strides for same-shape axes and uses zero strides
  only for expanded singleton axes.
- ndarray-style slicing with:
  - full-axis selection,
  - optional signed bounds,
  - negative indices,
  - negative steps,
  - integer indexing that removes an axis,
  - inserted new axes,
  - ellipsis expansion,
  - implicit trailing full axes.

### Storage Features

- `SliceStorage<'a, T>` for borrowed read-only storage.
- `SliceStorageMut<'a, T>` for borrowed mutable storage.
- `VecStorage<T>` for owned heap-backed storage.
- `MnemosyneStorage<T>` behind `mnemosyne-alloc` for optional aligned
  allocation. `new(len)` requires `T: Default` and initializes elements before
  exposing safe slices. If one destructor unwinds, the remaining elements
  drop before Mnemosyne reclaims the allocation.

### Operation Features

`leto-ops` routes elementwise arithmetic through one generic
`binary_map::<Op, T, N>` traversal. Public wrappers such as `add`, `sub`, `mul`,
and `div` are thin calls into that kernel using zero-sized operation markers
(`AddOp`, `SubOp`, `MulOp`, `DivOp`). This keeps one authoritative contiguous,
strided, SIMD, and parallel dispatch path. Inputs may broadcast to the
caller-owned output shape, so `[N, 1]` and `[1, C]` views write directly into
`[N, C]` outputs without materializing broadcasted arrays.

- Contiguous views use slice kernels on the `Scalar` trait. Native `f32` and
  `f64` implementations always route through Hermes SIMD (which itself
  runtime-dispatches AVX-512/AVX2/NEON and a scalar fallback via CPUID); a
  per-method scalar loop remains as the fallback for types Hermes does not cover
  (e.g. integers and complex numbers); `f16` and `bf16` take the Hermes path.
  SIMD is not a build feature — Hermes is an unconditional
  dependency, so the best available path is always selected at runtime.
- Large contiguous and strided elementwise operations use Moirai through the
  `parallel` feature after layout storage spans are validated.
- Axis reductions use caller-owned output views and keep the reduced dimension
  as length one, matching Coeus tensor semantics such as `[N, C] -> [N, 1]`.
  `sum_axis_into`, `mean_axis_into`, `min_axis_into`, and `max_axis_into` share
  one ZST-selected reduction traversal and use Moirai for large output domains.
- Allocating axis-reduction wrappers (`sum_axis`, `mean_axis`, `min_axis`, and
  `max_axis`) produce C-contiguous output by delegating to the caller-owned
  reduction core after constructing `VecStorage`.
- Mean cross-entropy forward and additive backward operate directly over
  borrowed rank-two logits/probabilities and caller-owned scalar/gradient
  views. Stable log-sum-exp arithmetic, target validation, strided layouts,
  and failure-atomic preflight are provider-owned; saved probabilities and the
  upstream scalar require no tensor-sized staging allocation or copy.
- Unary mapping APIs provide `map_into` for caller-owned output and `mapv` /
  `map` for allocating C-contiguous output. Precision changes are explicit in
  the caller-provided closure rather than hidden in the traversal. `map_inplace`
  mutates a view in place (the `mapv_inplace` analogue).
- Named real unary math operations (`ExpOp`, `LnOp`, `SinOp`, `CosOp`,
  `SqrtOp`, `AbsOp`, `NegOp`, `RecipOp`, `PowfOp`) are ZST/value-carrying
  markers implementing the `UnaryOp` trait, routed through the same traversal
  kernel via `unary_map` / `unary_map_into`. They are bounded on `RealScalar`,
  a segregated transcendental extension of `Scalar` (native for `f32`/`f64`,
  documented `f32` fallback for `f16`/`bf16`).
- `scalar_map` / `scalar_map_into` apply an array–scalar operation reusing the
  `BinaryOp` markers (`AddOp`/`SubOp`/`MulOp`/`DivOp`); no scalar-specific
  kernel exists.
- Elementwise operators on `Array` (leto core, ADR 0004): `&a + &b`, `&a - &b`,
  `&a * &b`, `&a / &b`, `&a op scalar` (scalar bounded by `ScalarOperand`), and
  `-&a`. These are the allocating convenience tier (one shared `iter_elements`
  traversal); `binary_map`/`scalar_map` above remain the SIMD/broadcasting
  performance tier. `*` is elementwise (Hadamard), matching ndarray; matrix
  product is the `matmul` method. Unequal-shape array operators panic.
- `dot` computes a rank-1 dot product (contiguous fast path plus strided
  fallback) accumulating in native precision.
- Contiguity queries (`is_c_contiguous`, `is_f_contiguous`, `is_contiguous`)
  and memory-order slice access (`as_slice_memory_order`,
  `as_mut_slice_memory_order`) expose dense blocks of sliced or iterated
  subviews at non-zero offsets, the access pattern Apollo's in-place FFT
  butterfly kernels require. `as_slice` / `as_mut_slice` expose C-order dense
  blocks independent of offset.
- Exact chunk streaming (`exact_chunks`) yields non-overlapping zero-copy block
  views of a fixed shape, skipping remainders along each axis and preserving the
  parent strides for transposed or sliced inputs.
- Axis chunk streaming (`axis_chunks_iter`) yields non-overlapping zero-copy
  chunks along one axis, including the final remainder chunk while preserving
  the full extent and strides of every other axis.
- Logical mutable traversal is available through `iter_mut` for dense arrays
  and `indexed_iter_mut` for provably disjoint strided layouts; `index_axis` and
  `index_axis_mut` reduce rank without copying.
- Matrix multiplication lives in a dedicated matrix module, writes into
  caller-owned output, rejects zero-stride mutable output aliasing, and supports
  contiguous plus strided/transposed inputs. `batched_matmul` contracts rank-3
  `[B,M,K] x [B,K,N]` batches (batch dim broadcasts when 1) by dispatching each
  batch to the rank-2 kernel.
- Prefix/suffix scans (`scan_axis`, `cumsum`) keep shape and run along an axis
  through `CumSumOp`/`CumProdOp` markers and a `ScanDirection` (Forward/Reverse).
- Structural ops in leto core (`concat`, `pad`, `split`, `stack`) compose and
  partition arrays along an axis; `concat`/`pad`/`stack` allocate C-contiguous
  output in logical row-major order, `split` returns zero-copy subviews.
  `stack` is rank-increasing (`N→N+1`) via the `InsertAxis` compile-time rank
  helper (the dual of `RemoveAxis`), so dimension changes stay in the type
  system on stable Rust.
- Deterministic seeded random constructors (`uniform_with_seed`,
  `normal_with_seed` via Box-Muller) over an `Xorshift64` PRNG produce leto
  arrays; sampling runs in native precision.
- `zip_mut_with` is the statically dispatched in-place zip for one source view
  or a heterogeneous tuple of source views; `indexed_zip_mut_with` additionally
  passes logical `[usize; N]` coordinates for `Zip::indexed`-style call sites.
- Strided output layouts that can alias mutable writes through zero strides do
  not enter parallel write paths.
- The core `leto` crate remains independent of Hermes and Moirai; integration
  stays in `leto-ops` so layout/storage types can compile separately.

## Current Verification

The current local gate is clean:

```sh
cargo fmt --check
cargo test --all-features
cargo clippy --all-targets --all-features -- -D warnings
```

Current value-semantic coverage includes:

- C and Fortran contiguous layouts.
- Offset calculation and out-of-bounds rejection.
- Array construction and indexing.
- Legacy same-rank slicing.
- ndarray-style reverse slicing.
- integer-index axis dropping.
- new-axis insertion.
- ellipsis and implicit trailing axes.
- named rank-2 row and column iteration.
- transposition and broadcasting.
- property tests for C/F offset formulas, transpose value preservation,
  reverse slicing, composed slicing, empty-axis storage validation,
  singleton-axis broadcasting, and negative-stride storage span validation.
- elementwise arithmetic through the shared ZST `binary_map` kernel.
- strided/transposed elementwise traversal.
- keep-dim `sum_axis_into`, `mean_axis_into`, `min_axis_into`, and
  `max_axis_into` reductions over contiguous and strided inputs.
- allocating keep-dim `sum_axis`, `mean_axis`, `min_axis`, and `max_axis`
  reductions over contiguous, strided, and empty-axis inputs.
- `map_into`, `mapv`, and `map` over contiguous and strided inputs.
- differential tests for map-style contiguous/transposed traversal and
  keep-dim axis reductions against in-repo scalar reference implementations.
- `sum` and 2D `matmul`, including differential matmul checks for contiguous
  and transposed inputs against a reference triple loop.
- symmetric Jacobi eigendecomposition value tests (eigenvalue ordering,
  reconstruction, orthonormality, symmetry/finiteness rejection).
- PyO3 output conversion consumes owned Leto vectors into NumPy instead of
  cloning through an intermediate slice.
- PyO3 boundary tests cover value parity for `add`, `sum`, and `matmul`, shape
  mismatch rejection, and rejection of non-contiguous NumPy inputs.
- Apollo/Coeus migration fixtures cover representative `Array1`/`Array2`/
  `Array3` construction, complex precision mapping, half-pair storage,
  keep-dim reduction plus broadcasted elementwise ops, and dense-layer matmul
  shapes.

### Linear Algebra Features

All decompositions are generic over `T: RealScalar` and run in native
precision. Each is a free function returning a decomposition type; the fluent
trait layer below exposes the same kernels as rank-2 methods.

- Eigen, symmetric: `symmetric_eigen_jacobi` and
  `symmetric_eigen_jacobi_with_tolerance` (ascending eigenvalues, orthonormal
  column eigenvectors) via Jacobi rotations, with eigenvalues-only variants
  `symmetric_eigenvalues_jacobi` / `symmetric_eigenvalues_jacobi_with_tolerance`.
  This closed Apollo's `nalgebra` dependency: FrFT/GFT eigendecomposition now
  runs on Leto. `symmetric_eigen_qr` returns the same decomposition by
  Householder tridiagonalization and implicit-shift QL in `O(n³)`, and
  `SymmetricEigenWorkspace` reuses its buffers across many decompositions of
  one order (row eigenvectors, lower triangle read).
- Eigen, Hermitian: `hermitian_eigen_jacobi` and `hermitian_eigen_qr`
  (`f64`/`C64`), configured by `HermitianEigenConfig`, descending by default.
  Above order 32, QR uses unitary tridiagonal reduction and a shared QL chase;
  exhaustion is an error. [Tolerance and numerical contract](docs/design/hermitian-qr.md).
- Eigen, general: `eigenvalues` returns all eigenvalues of a general real
  matrix as `Complex<T>` (real ones with zero imaginary part, complex ones as
  conjugate pairs). Order is unspecified.
- Real Schur: `schur` computes `A = Q T Qᵀ` by Francis double-shift QR in real
  arithmetic. `RealSchur<T>` exposes `q()`, `t()` (quasi-upper-triangular, 1x1
  blocks for real eigenvalues and 2x2 blocks for conjugate pairs), and
  `eigenvalues()` read off the diagonal blocks in index order.
- Triangular and orthogonal factorizations: `lu_decompose` (partial pivot),
  `full_piv_lu` (complete pivot, rank-revealing), `qr_decompose` (Householder),
  `col_piv_qr` (rank-revealing), `cholesky_decompose` (SPD), `udu_decompose`
  and `bunch_kaufman` (symmetric indefinite), `hessenberg`, and
  `bidiagonalize` (Golub-Kahan).
- SVD: `svd_decompose`, `svd_rank_revealing`, `svd_via_bidiagonal`,
  `singular_values` (descending), and `pinv`, each with a `_with_tolerance`
  variant where a tolerance applies.
- Direct solvers and scalars: `solve`, `solve_least_squares`, `det`, `inv`,
  `trace`, `matrix_rank`, `kron`, `matexp`, `matpow`, and `nnls`.
- Krylov recurrences (CG, BiCGSTAB, restarted GMRES, LSQR) are not part of
  leto-ops: stack solver ownership moved to Athena (Atlas ADR 0033), whose
  backend-generic solvers consume leto arrays through the operator seams.
- A fluent rank-2 trait layer (ADR 0003) consolidates the ndarray strided-array
  and nalgebra matrix-method models onto the existing `Array2`/`ArrayView2`: any
  rank-2 receiver gains `matmul`, `norm_l1`/`norm_l2`/`norm_max`, `lu`, `qr`,
  `cholesky`, `svd`, `singular_values`, `symmetric_eigen`,
  `symmetric_eigenvalues`, `solve`, `solve_least_squares`, `inv`, and `det`
  through the `MatrixProduct`/`MatrixNorm`/`MatrixDecompose`/`MatrixSolve`
  traits. Each method is a zero-cost delegator to the free-function kernel above
  (single source of truth); the `AsMatrixView` bridge lets owned arrays,
  borrowed arrays, and strided views all carry the surface. The full ndarray
  0.16 / nalgebra 0.35 completeness program lives in `docs/completeness/`.

### Runnable Accuracy Evidence

`leto-ops` ships two deterministic, CI-safe accuracy examples. Neither
compares against a third-party provider: both check Leto against an
independent reference or an analytical bound.

```sh
cargo run --locked -p leto-ops --example scalar_reference_parity
cargo run --locked -p leto-ops --example poisson_sparse_lu_accuracy
```

`scalar_reference_parity` runs construction, elementwise addition, dot product,
matrix multiplication, sum, and `mapv` through Leto and recomputes each with a
plain-Rust scalar loop, reporting every absolute differential against
exact-operation or `γₙ` reduction bounds.

`poisson_sparse_lu_accuracy` solves a manufactured Dirichlet Poisson system
through `SparseLuSolver` by two assembly routes — a dense `Array2` converted
with `CsrMatrix::from_dense`, and COO triplets converted with `to_csr` — then
checks normalized backward errors against `γ(3n)` and both solutions against
the exact discrete sine eigenmode with condition-number-scaled forward bounds.

These are runnable workflow examples, not benchmarks. Controlled performance
comparisons remain in the Criterion targets.

## Replacement Status

- **nalgebra**: replaced for Apollo. Apollo removed its `nalgebra`
  dependency by migrating eigendecomposition to
  `leto_ops::symmetric_eigen_jacobi` and graph adjacency storage to
  `leto::Array2<f64>`.
- **ndarray, Apollo**: replaced. Apollo commit `324f380` uses native Leto host
  arrays across its transform families; its manifests and resolved Rust graph
  contain no `ndarray` or retired `ndarray-compat` dependency edge. Leto itself
  no longer depends on `ndarray` in any capacity, including dev-dependencies
  (ADR 0017); its differential oracles are in-repo reference implementations.
- **Coeus backend**: CPU array layer consolidated onto Leto (verified
  2026-06-15 against coeus HEAD `037fdd5`). Coeus's CPU `BackendOps` route every
  array primitive (elementwise, matmul + batched, axis reductions,
  argmax/argmin, cumsum/suffix, concat/pad/split/stack, seeded RNG,
  to_contiguous/reshape/permute, cross-backend transfer) through the
  `coeus-leto` const-rank dispatch shim (ADR 0002) into Leto/`leto-ops` kernels,
  with cross-repo contract and per-op differential tests (coeus workspace 255
  tests green). Coeus keeps `ComputeBackend`, autodiff, NN orchestration, and
  backend selection; Leto owns CPU attention and CSR sparse-dense parity
  kernels, while Hephaestus owns accelerator attention. `coeus-tensor` is the
  autodiff-integrated tensor wrapper (not duplicated layout). Consumer rev-bump
  to Leto 0.20.0 is pending the stack-wide themis-0.9 re-pin cascade
  (`gap_audit.md` §D).

The full gap analysis against `ndarray` 0.16 and `nalgebra` lives in
`gap_audit.md`; the tracked migration plan lives in `backlog.md`.

## Dependency Policy

No Leto crate depends on `ndarray` or `nalgebra` in any dependency section,
including dev-dependencies: ADR 0017 retired the last of them. Differential
tests and examples use in-repo scalar reference implementations and analytical
values as their oracles. No public feature, re-export, or conversion
implementation exposes either provider.
Language and FFI consumers construct native Leto arrays at their ownership
boundaries instead of routing through a provider compatibility module.

Downstream Atlas repositories consume Leto through a Git remote. Provider-side
changes must be committed and pushed before Apollo, Coeus, or other consumers
update their lockfiles.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.


### CSR reduction range

CSR products retain their four-lane native rounding when the result is finite.
A nonfinite result retries the original stored-order row fold, recovering
cases where lanes overflow before cancellation. This does not promise every
representable real sum is recovered or correctly rounded. See the
[finite-range verification](docs/verification/spmv-finite-range.md).
