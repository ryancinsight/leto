# Changelog

## [leto 0.59.8] - Unreleased

### Fixed

- [patch] #688 select Leto 0.59.8 in the automatic release cohort.

- [patch] #683 validate probability and byte counts before gathering.
  Use one reusable quantile lane through Mnemosyne when enabled.
- [patch] #684 select exact rank brackets before rounding the weight.
  Preserve first-to-last signed-zero order and interpolate finite extrema
  without overflowing their difference.

## [leto 0.59.7] - Unreleased

### Fixed

- [patch] #688 select Leto 0.59.7 in the automatic release cohort.

- [patch] #685 validate extremum result bytes and retain only the output
  allocation, including when returning first winning indices.
- [patch] #682 check axis reduction output storage before allocation.
  Normalize the owned sum in place and reuse its layout for variance.

## [leto 0.59.6] - Unreleased

### Fixed

- [patch] Validate source spans before writes in `concat_into` and `stack_into`
  (#676). Reject unrepresentable output byte counts (#677). Share row-major assembly with `concat` and `stack` and eliminate
  per-input scratch vectors and manual prefix destruction (#674, #675).

## [leto-ops 0.65.5] - Unreleased

### Fixed

- [patch] Reject nonfinite 3D finite-difference spacings and share the predicate with leapfrog and Yee (#665).

## [leto-ops 0.65.4] - Unreleased

### Fixed

- [patch] Reject short differentiated axes before reducing the staggered extent (#666).

## [leto-ops 0.65.3] - Unreleased

### Fixed

- [patch] Run the fourth-order derivative example with Aequitas lengths and a borrowed output view (#663).

## [leto 0.59.5, leto-ops 0.65.2] - Unreleased

### Fixed

- [patch] Declare each package's own README, link to repository files
  from outside the checkout and run both Rust examples as doctests (#660).

## [leto 0.59.4] - Unreleased

### Fixed

- [patch] Return only the logical row-major elements from `Array::into_vec`
  after construction or reshape over longer Vec or Mnemosyne storage (#485).
  Contiguous conversion drops unused elements without cloning.

## [leto 0.59.3] - Unreleased

### Fixed

- [patch] Drop the rest of a Mnemosyne storage slice and return its region
  to the allocator when one element destructor unwinds (#658).

## [leto-ops 0.65.1] - Unreleased

### Improved

- [patch] Tile full Householder Q accumulation over contiguous row storage
  while preserving each column's scalar operation order and the existing
  output allocation. This accelerates the host reference used in Hephaestus
  QR qualification (Hephaestus #709, Leto #655). See the
  [native qualification receipt](docs/qualification/qr-q-655.md).

## [leto-ops 0.65.0] - Unreleased

### Added

- [minor] Share scaled modified-Bessel-I consecutive orders with RITK (#618).
  A reusable output buffer and typed support distinguish a central prefix
  from a tail-normalized distribution. Scalar large-argument anchors and
  the central recurrence use the same binary64 evaluation.

## [leto-ops 0.64.3] - Unreleased

### Fixed

- [patch] Correct public mathematical and intra-doc references, and compile
  the CSC row-window helper only for its parallel driver or tests (#627).
  CI rejects rustdoc and minimal-feature warnings. Numerical behavior is unchanged.

## [leto-ops 0.61.0] - Unreleased

### Added

- [minor] Add scalar I₀/I₁ and scaled variants (#618), plus scalar and
  reusable Kaiser windows (#633). Higher-order Gaussian sequences remain
  separately owned pending RITK parity testing.

### Fixed

- [patch] Preserve Tukey tapers for extremely small positive widths (Apollo #822).

## [leto-ops 0.60.0] - Unreleased

### Added

- [minor] Expose `LuDecomposition::col_pivots` and `LuDecomposition::growth_factor`
  for growth-safeguarded LU factorizations (#592).

### Fixed

- [patch] Monitor partial-pivoting growth in `lu_decompose` / `lu_decompose_owned`
  and re-factor with complete pivoting when `n * eps * growth > 1e-6` (floored
  at `2^10` for reduced-precision scalars), eliminating silent Wilkinson growth
  failures (#592).

## [leto-ops 0.59.0] - Unreleased

### Added

- [minor] Add cubic boundary conditions and analytic calculus, B-spline
  interpolation, weighted QR fitting, smoothing with generalized cross-validation,
  and rectilinear interpolation with tensor partial derivatives (#612–616).
- [minor] Expose a real tridiagonal solve with caller-provided workspace (#529).

### Changed

- [patch] Reuse output buffers during natural cubic construction. The existing
  constructor retains natural boundaries and its three-node minimum.

## [leto-ops 0.58.0] - Unreleased

### Added

- [minor] Add spherical Bessel functions `spherical_bessel_j` and
  `spherical_bessel_y`. Use `spherical_bessel_j_sequence` to compute consecutive
  orders in a caller-provided slice without heap allocation.

### Changed

- [patch] Fix the scalar J₀ and J₁ coefficient errors reported in #600.
  The binary64 scalar functions use Eunomia's local expansions away from
  zeros for 2 ≤ |x| < 32. Unary lanes retain the bitwise `RealField` path.
- [patch] Stabilize integer-order Jₙ across the turning point and use
  Eunomia's binary64 kernels for erf, K₀ and K₁.

## [leto 0.56.1] - Unreleased

### Changed

- [patch] Raise the shared Eunomia requirement to 0.13.17 so the array
  and operator crates use the same scalar provider.

## [leto-ops 0.57.3] - 2026-12-25

### Changed

- [patch] All six convolution kernels run on one direct engine (#550). It
  decodes each output row once, keeps a tile of neighbouring outputs in
  registers while every tap runs over them, and spreads rows over Moirai's
  workers past one mebibyte of reads. A 16 to 16 channel 32³ kernel-3
  convolution takes 38 ms instead of 4.4 s on two cores, and a 256 × 256 one
  13 ms instead of 2.6 s. Forward passes and input gradients are unchanged
  bit for bit. Weight and bias gradients keep sixteen partial sums, so they
  differ in rounding.
- [patch] Padded extents and dilated kernels past `isize::MAX` return
  `LetoError::Overflow`. An empty output used to let such a kernel through.

## [leto-ops 0.57.2] - 2026-12-24

### Added

- [minor] `lu_decompose_owned` factors an owned matrix in its own storage, so
  one `n × n` buffer is live and not two. The sparse solver's dense route and
  `solve_csr_via_dense_lu` use it.

### Changed

- [patch] Dense LU applies eliminations in groups of eight and skips trailing
  rows with no nonzero multiplier. Factors are unchanged below the blocked
  path; there they differ in rounding, so a matrix that is singular within
  rounding can now be reported as singular, or the reverse. A circuit matrix
  of order 256 takes 64 % fewer instructions and a dense one 31 % fewer. The
  blocked path's block-row solve now runs along rows, which takes 27 % off a
  dense matrix of order 1,100.
- [patch] The sparse LU symbolic phase prunes its reach where the pattern is
  symmetric. The pattern is unchanged and a 40 × 40 grid takes 63 % fewer
  instructions in natural order.
- [patch] `factor_numeric` reads each column's fill from the symbolic pattern
  instead of finding it again. Factors are unchanged and take 53 to 59 % fewer
  instructions on grids. A matrix entry outside the symbolic pattern used to
  be dropped from the factor. It now returns `LetoError::InvalidInput`.
- [patch] Repeated solves with a sparse LU factor allocate nothing in natural
  order (two vectors before) and one vector in AMD order. They take 61 to 63 %
  fewer instructions on grids. Solutions are unchanged.
- [patch] Dense LU substitution takes eight rows per matrix-vector product
  instead of one dot product per row: 41 % fewer instructions per solve at order
  256, and 42 % fewer for `inv` at order 128. Results differ in rounding.
  Strided outputs are solved in a scratch vector.
- [patch] `LuDecomposition::inv` solves both triangles by whole rows of the
  result: 82 % fewer instructions at order 128 and 78 % at 256 than before the
  two substitution changes.

## [leto 0.55.2] - 2026-12-22

### Fixed

- [patch] Empty mutable lanes and axis subviews keep their shape and strides
  and expose zero-length storage without offsetting the backing pointer.
  Thanks to lwz23 for the reproducer in #583. Empty read-only lane, axis,
  axis chunk and dense element iteration also skip unused physical origins.

## [0.56.0] - 2026-12-20

### Breaking

- [minor] Leto 0.55.0 and Leto Ops 0.56.0 move to Aequitas 0.12.0. Both name
  aequitas quantities in their public signatures, so callers must use
  aequitas 0.12 types; a crate that mixes Leto with aequitas 0.11 no longer
  type-checks. No Leto API changes beyond the aequitas version.

### Changed

- [patch] Eunomia floor raised to 0.13.6, the newest release, and
  `Cargo.lock` refreshed to the latest compatible versions (mnemosyne-backend
  0.6.2 among them). The Eunomia qualification lane now pins the new floor.
  Mnemosyne Memory stays on 0.11 until Moirai Runtime publishes a release on
  Mnemosyne 0.12.

## [0.55.0] - 2026-12-17

### Breaking

- [minor] Leto Ops 0.55.0 types differential-operator spacing. `FiniteDifference`
  takes `Length<T>` and stores metres. `FiniteDifference3D`,
  `StaggeredLeapfrog3D` and `YeeCurl` take `Spacing3<T> { x, y, z }`, so three
  positional spacings are not a constructor. `StaggeredLeapfrog3D::from_parts`
  takes `InverseSpacing3` and still applies those reciprocals exactly, without
  a round trip through `1/(1/Δ)`. Stencil kernels are unchanged. Leto stays
  0.54.0.

## [0.54.0] - 2026-12-17

### Breaking

- [minor] Leto 0.54.0 gives `Point`, `Vector`, `Unit`, `Translation3`,
  `Isometry3` and `UnitQuaternion` an aequitas dimension and a coordinate
  frame. Both parameters default to `Dimensionless` and `Unframed`, so
  `Point3<T>` still names the previous raw value. `coords` and `data` are
  private; use `coords`, `as_array` and `from_array`. `From<Vector> for Point`
  is removed. A displacement becomes a position only through
  `Point::from_displacement_from_origin`. `UnitQuaternion::from_axis_angle`
  takes an aequitas `Angle`. Position and displacement still share the
  dimension marker: aequitas has no affine length split yet
  (`TODO(aequitas#212)`).
- [minor] Leto Ops 0.54.0 depends on Aequitas 0.11.0 in its public signatures.
  `phase_error_for_correlation` (formerly
  `phase_error_degrees_for_correlation`) returns an `Angle`.
  `phase_shift_correlation_curve` takes `&[Angle<T>]`. `wrap_to_pi` takes and
  returns `Angle<f64>`; a full turn is 360 `Degree`, not a handwritten `2π`.
  `ray_line_integrals` and `ray_line_integrals_into` take an `Xyz` length
  `Point3<f32, _, Xyz>` origin, a length `Vector3` spacing and a `Length<f32>`
  step. The march still runs on the metre components.

## [Unreleased]

### Added

- [patch] Add stack-allocated `FixedMatrix::solve_cholesky` and
  `FixedMatrix::solve_lu` in `leto` using `core::array::from_fn` for `no_std`
  compatibility.
- [patch] Add `Vector::normalize`, `Vector::try_normalize` (direct `self / norm`
  division), and Kahan-form `Vector::angle` (`2 * atan2(‖a - b‖, ‖a + b‖)`).

### Fixed

- [patch] Bump `leto` to `0.55.1` and `leto-ops` to `0.56.1` for the updated
  `leto` dependency requirement.

### Changed

- [patch] Leto Ops 0.53.1 requires Moirai 0.12.1 instead of 0.12.0. Moirai 0.12.1
  moves onto Mnemosyne Memory 0.11, so the graph carries a single Mnemosyne
  Memory 0.11, the version Leto already uses, instead of 0.10.2 beside
  0.11.0.

## [0.53.0] - 2026-12-14

### Breaking

- [major] Leto and Leto Ops 0.53.0 require Eunomia 0.13.1, Aequitas
  0.11.0, Mnemosyne Memory 0.11.0 and Hermes 0.12.0. All four are
  pre-1.0 minor releases whose types appear in the public API, so callers
  move them together. `Laplacian2D::new` and the quantity arrays use
  Aequitas 0.11 `Length` and quantity types. Earlier versions are
  incompatible Rust types. The Eunomia floor is 0.13.1 rather than 0.13.0
  because 0.13.0's correctly rounded complex products took the exact
  wide-accumulator path on every call, which made Hermitian QR about 19x
  slower; 0.13.1 keeps the same results with a certified fast path.
- [major] `Complex<T>` implements Leto Ops `Scalar` only for
  `T: Scalar + RealElement + Neg<Output = T>`, which is Eunomia 0.13's
  bound for `Complex<T>: NumericElement`. Every real float and integer
  component is still accepted. `Complex<Complex<T>>` is rejected because
  Eunomia no longer provides its ordering or square root.
- [major] Integer element arithmetic follows Eunomia 0.13 and Hermes 0.12.
  Dividing `I8`, `I16` or `I32` values or slices by a zero divisor panics,
  like the primitive operation, instead of returning `0`. Signed
  `abs(MIN)` saturates to `MAX`. Use `NumericElement::checked_div` when the
  divisor can be zero.
- [patch] `f32` and reduced-precision unit conversions round once against
  the exact coefficient. Their last bits can differ from 0.52, and a round
  trip through a subnormal coefficient is no longer exact.
- The Eunomia complex-scalar qualification runs one lane at the 0.13.1
  floor. The 0.12.2 lane only stood in for the narrowed component bound.
  Python bindings stay at 0.46.2.

## [0.52.2] - Unreleased (Leto core)

- [patch] Add statically dimensioned `QuantityArray<T, D, S, N>` and owned
  rank-three `QuantityField<D, T>` with Aequitas point operations, explicit
  scalar boundaries and no per-element dimension metadata. No allocation
  or copy is required to adopt or recover an existing Leto array.
- [patch] Keep Aequitas 0.5 on the 0.52 line. The public
  `Laplacian2D::new` constructor accepts its `Length` type. Migrating to
  0.6 requires a separate breaking release because Cargo treats those
  quantities as distinct Rust types.
- [patch] Use registry sources for Hermes, Mnemosyne, Moirai and Themis.
  The automatic release cohort covers only the two public Rust packages.

## [0.52.1] - Unreleased

- [patch] SpGEMM reuses fixed scratch when an output row's contributing
  columns fit in a 32-column window. Wider rows use sparse accumulation.
  Added timing and allocation baselines for the sparse product and LU paths.
- [patch] Leto Ops COO compression sums duplicate coordinates in
  insertion order in both CSR and CSC. Ordered input skips the index
  permutation. Large unordered inputs group by the compressed axis before
  sorting. Both paths reserve value and minor-index capacity from the
  number of distinct coordinates.
- [patch] Core `CooArray::to_csc` preserves dimensions and coordinates while
  summing duplicates in insertion order and dropping exact zeros. Use
  `coo.to_csr().to_csc()` when transposition is intended.
- [patch] Core CSR and CSC expand directly into their three owned COO
  buffers and preserve stored entry order, duplicates and explicit zeros.
- [patch] Leto Ops shares one validator for owned and borrowed CSR and
  CSC parts. Valid inputs check offset ranges and minor-index ordering
  in one pass over the runs. Error messages and precedence are preserved.
- [patch] Leto Ops CSR and CSC share dense-view compression. CSC uses
  logical row indices for transposed, sliced and broadcast input. Large
  dense blocks stored in the opposite order use a counting pass to
  allocate compressed output buffers at their final lengths.
- [patch] Core CSR and CSC now share an in-place mutation path. Inserting
  into an earlier CSR row keeps the entry in that row. Updates to existing
  nonzero values reuse their slot, and `reserve` preallocates both buffers
  for structural edits. Out-of-bounds `set` and `add` panic before modifying
  the matrix. Out-of-bounds `remove` remains a no-op.
- [patch] Versions `leto-ops` for the `Complex` `min`/`max` fix of leto#441,
  which changes the source of the published 0.52.0. No release is made here.
- [patch] `min`, `max`, `min_axis`, `max_axis` and `Scalar::min_slice` /
  `max_slice` return an element of a `Complex` input instead of the fold
  identity. They select the least or greatest non-NaN element: a `Complex`
  orders by real part, then imaginary part, and an element with any NaN
  component is ignored. An empty slice or an all-NaN lane reduces to the
  identity; `min` and `max` return an error for an empty input, and
  `min_axis` and `max_axis` for a zero-length axis. Fixed after the
  published 0.52.0.
- [patch] When the operands are zeros of both signs, the sign of the zero
  result of these reductions is unspecified and can differ between the
  contiguous and strided routes.

## [0.52.0] - 2026-11-20

### Breaking

- [major] Stencil spacing accepts `Length` from Aequitas 0.5.0. Use the
  same Aequitas identity throughout the consumer graph. Spacing remains
  canonical metres and the numerical stencil is unchanged.

## [0.51.0] - 2026-11-19

### Breaking

- [major] Leto and Leto Ops require the published Aequitas 0.4 and Eunomia
  0.12.1 provider lines. The two crates share those Rust types with Hermes
  0.10. Update callers that exchange typed quantities, scalar wrappers, or
  kernel values across these crates together. See [ADR 0040](docs/adr/0040-registry-scalar-provider.md).

## [0.50.0] - 2026-11-16

### Fixed

- [patch] Allocating `concat` and `stack` return validated empty outputs before
  dimension-prefix arithmetic, preventing overflow panics and empty copy walks
  for valid zero-volume arrays with large dimensions.

### Added

- [minor] `concat_into` / `stack_into` — caller-owned-output duals of
  `concat` / `stack` for direct-output assembly: elements flow directly into the
  supplied `ArrayViewMut` with no intermediate owned element array and
  O(input count) auxiliary metadata. C-dense inputs/outputs copy block-wise;
  strided or transposed views fall back to logical row-major traversal.
  `stack` / `stack_into` remain const-generic on output rank `M` for
  monomorphization over rank.

### Changed

- [major] `VecStorage::uninit` is removed: it called `Vec::set_len` over
  elements nothing had written, breaking std's precondition that the elements
  at `old_len..new_len` are initialized (ADR 0039). Construct storage with
  `generate`, `fill` or `new`. `embedding_gather`, the allocating axis
  reductions, `topk_axis`, `triangular` and `ray_line_integrals` zero-fill
  their output before overwriting it, and `pad` no longer allocates
  uninitialized storage, so a clone-padded `T` with drop glue never has an
  unwritten value destroyed.

- [patch] `CooMatrix::to_csr` requests removal of spare result capacity after
  coalescing. Documentation describes its borrowed-input allocation behavior
  and identifies `csr_to_coo_view` / `csc_to_coo_view` as triplet materialization,
  not borrowed views.

- [patch] `amd_order` uses a shared adjacency arena with geometrically
  growing row segments. Fill insertion shifts only its endpoint row, rather
  than the whole graph or every later offset. Compaction reclaims retired
  segments when they exceed half of live capacity, moving live rows in place. Memory scales with peak live
  adjacency including fill, with bounded arena slack and row metadata;
  it is not bounded solely by the initial graph's edge count. No per-vertex
  heap allocation is required, and permutation ordering remains unchanged.

### Fixed

- Assembly into empty outputs skips irrelevant prefix products after shape
  validation. Concatenation reports typed overflow for unrepresentable axis
  extents instead of panicking or wrapping.

- [patch] Above order 32, Hermitian QR now uses a phase-correct unitary
  reduction and the shared tridiagonal QL iteration. It returns a convergence
  error on exhaustion, counts completed shifts, and reports the global
  discarded-norm bound and errors in input units. Direct Jacobi and the
  small-matrix delegation retain their existing behavior.
- Regression coverage includes analytic complex spectra, the exact Kwavers
  120-by-120 Gram fixture, rank deficiency, residuals, orthogonality, absolute
  tiny-edge tolerances and extreme scales. See the
  [numerical contract](docs/design/hermitian-qr.md).
- The provider dependency lock, existing core/Python versions and unarmed
  automatic publisher are preserved; this patch does not establish release
  readiness for the unpublished provider cohort.

## Historical provider compatibility notes (before 0.52.0)

### Changed

- [patch] The Eunomia requirement widens to `>=0.10.0, <0.13.0`, admitting the published Eunomia 0.12 provider line while retaining the 0.10 and 0.11 lines. No numeric, dimensional or API behavior changes.


## [0.47.0] - 2026-10-30

### Added

- `DigammaOp` delegates real CPU digamma to Eunomia 0.11 through the existing
  layout-aware unary traversal. Tests cover transposed inputs/outputs, empty
  shapes, signed zeros, poles, special values and double-precision range.
- Pre-merge package-cohort verification reuses the canonical Atlas planner;
  pending registry prerequisites remain explicit release gates.

### Fixed

- Preserve main PR #385's quadrature contract correction: `order()` reports
  polynomial exactness degrees 3/5/9 for the fixed Gauss-Legendre rules and
  1/3 for trapezoidal/Simpson rules. Composite rules inherit their base rule's
  degree. Abscissae, weights and integration formulas are unchanged.

### Breaking

- [minor] `leto-ops`' op-marker traits (`ScanOp`, `BinaryOp`,
  `AxisReduction`, `NormKind`, `UnaryOp`) are now sealed through one
  crate-private `private::Sealed` point and spell their bounds via the
  `OpMarker` supertrait. `BinaryOp`/`AxisReduction` were already sealed
  per-module; `ScanOp`, `NormKind`, and `UnaryOp` close to downstream
  implementors (none exist in the Atlas stack). No function signatures
  change.

### Changed

- [minor] `leto`/`leto-ops` internal hierarchy: oversized `mod.rs` files
  split into one-concern leaves (linalg decompositions, quadrature rules,
  statistics metrics, layout core/serde, vector core, assign methods,
  reduction elements/tests, attention types, leapfrog operator).
  Public paths and re-exports are unchanged. Redundant
  `RealField + FloatElement` bounds collapse to `RealField`.

## [0.46.4] - 2026-10-21

### Added

- [patch] `Scalar::axpy_pair_slice` computes `out_a += alpha_a * x_a` and
  `out_b += alpha_b * x_b` in one traversal, routed through Hermes 0.9.2's
  `axpy_pair` SIMD kernel for the floating-point types, with the same
  per-element `fmadd` order as two `axpy_slice` calls on that path.
  Driver: athena's fused CG update (ATHENA-FUSED-UPDATE-20261020).

## [0.46.3] - 2026-10-20

### Fixed

- [patch] Recover the original native stored-order CSR SpMV result when the
  four-accumulator reduction is nonfinite. This restores finite cancellation
  rows and downstream exact-initial-solution GMRES checks without allocation.
  Finite four-lane results keep their existing rounding and range benefits.

### Changed

- Keep the four-lane arithmetic and conditional stored fold unchanged while
  exposing exact groups of four through borrowed arrays. This removes indexed
  loop bookkeeping and within-group bound checks without allocating or widening.
  Paired kernel/application controls and the retained whole-run anomaly remain
  subject to exact-head numerical/performance acceptance.
- Qualify the 0.46.2 numerical-order description: integer-valued inputs alone
  do not imply exact partial arithmetic, and cancellation can amplify relative
  rounding error. Recovery promises neither universal finite sums nor correct
  rounding. Native Leto/LetoOps advance together; private Python/FFI work is separate.

## [0.46.2] - 2026-10-20

### Changed

- [patch] Unroll the CSR SpMV gather-dot over four accumulators
  (`crates/leto-ops/src/application/sparse/spmv.rs`). Back-to-back
  criterion (banded-7): n=4096 -10.0%, n=65536 -11.9%, n=1048576 -8.1%.
  Fixed reduction order; bitwise-identical for exact integer data,
  rounding-level otherwise. Advance the native libraries to 0.46.2.

## [0.46.1] - 2026-10-19

- Require the published Hermes 0.9.1 compatibility bridge when admitting Eunomia 0.11; normalized packages must exclude the incompatible Hermes 0.9.0 family.

### Changed

- [patch] Admit Eunomia 0.10 and 0.11 during the coordinated provider transition.
  Keep the current locked 0.10 graph buildable; tighten final provider floors
  after the approved releases and canonical consumer checks complete.
- Require the Aequitas 0.3.1 compatibility bridge and admit the approved 0.4 cohort.
- Advance the native libraries to 0.46.1 and the existing binding to 0.46.2.
  Python linkage, release matrices, numerical behavior and CSR work stay unchanged.

## leto-python 0.46.1 — 2026-10-16

### Fixed

- [patch] Native binding tests link libpython; maturin explicitly selects
  extension-module linkage for wheels using PyO3's existing dependency feature.
  Rust library versions, scalar behavior and provider requirements stay unchanged.
- Extend native CI to the full workspace and require actual built-wheel import
  before the unchanged NumPy/SciPy parity suite. Existing release matrices,
  native test limits and assertions stay unchanged.
- Retain the Python extension's release symbol table to avoid the Rust/LLVM
  Mach-O stripping defect (rust-lang/rust#157750); keep release optimization
  and wheel ABI unchanged. Verify the full release wheel matrix on pull requests
  before a release can attach or publish artifacts.
- Run nine bounded, closed-form NumPy value/dtype/error contracts against each
  installed release wheel, including musl; retain all 29 NumPy/SciPy parity cases.
- Preserve fork and Dependabot wheel verification with the shared recipe's
  trusted-context attestation guard; retain all validation and release attestation.

All notable changes to Leto are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/) and the project adheres to
SemVer 2.0.0. Pre-1.0 minor bumps may include additive API surface.

## [0.46.0] - 2026-10-15

### Breaking

- [minor] Version the shared published numeric/provider boundary for Eunomia 0.10,
  Hermes 0.9, Aequitas 0.3 and Mnemosyne-memory 0.10; Moirai 0.9.3 consumes
  the compatible private allocator. Direct consumers must advance those
  requirements together with Leto/Leto-ops 0.46. Old and new pre-1.0 provider
  types must not cross one public boundary (ADR 0029).

### Changed

- Preserve all Rust implementations, numerical bounds and tests. Canonical
  Git URLs remain unpinned in manifests; the lock records one source per
  provider. Preserve the provider constraints merged in #364; require the
  integrated Moirai 0.9.3 line and refresh its merged source. The API gate
  compares the exact committed locked graphs.

## Historical changes between 0.41.0 and 0.46.0

### Changed

- [minor] `StaggeredLeapfrog3D::map_divergence_into(fields, pointwise, dst,
  combine)` fuses the three staggered divergences of a face-centred vector
  with the pointwise update that consumes them: each row's three divergences
  are swept into row buffers and combined into `dst` with the held value.
  Each divergence is `divergence_into`'s to the bit.
- [minor] `StaggeredLeapfrog3D::map_gradient_into(axis, field, pointwise, dst,
  combine)` fuses the staggered gradient with the pointwise update that
  consumes it: each row's gradient is swept into a row buffer its task keeps
  and combined into `dst` with the held value, so the gradient never makes a
  grid-sized round trip. The gradient is `gradient_into`'s to the bit.
- [major] `FiniteDifference3D::map_axis_derivatives`, `map_axis_derivatives_many`
  and `map_axis_derivatives_in_windows` fuse `N` axis derivatives and `M`
  pointwise inputs into `K` destinations in one pass, over whole grids or
  over `PlaneWindow`/`PlaneWindowMut` windows of x-planes (ADR 0032).
  `combine` receives the value each destination holds as its last argument
  -- `Fn([T; N], [T; M], [T; K]) -> [T; K]`, `Fn([T; N], [T; M], T) -> T`
  for `K = 1` -- so a pass can update a field in place; a combine that
  replaces its destination ignores it. `map_axis_derivatives_triple` is
  removed; `map_axis_derivatives_many` with `K = 3` replaces it.

- [minor] `FiniteDifference3D::divergence_into(fields, dst)` sums the three
  axis derivatives of three fields into one destination in a single pass,
  reading each field once per output lane instead of writing three per-axis
  buffers the caller then adds. Values are bit-identical to the composed
  form summed in x, y, z order. Implemented for `CentralFourthOrder`; the
  other schemes return `LetoError::InvalidInput` naming the composed route.

- [minor] `FiniteDifference3D` with `CentralFourthOrder` accepts an axis of
  any length. A singleton axis differentiates to zero and an axis under five
  points takes the first- and second-order closure rows; before, these
  returned `LetoError::InvalidInput`. C-dense fields are swept lane by lane
  across moirai unit tasks; values on longer axes are unchanged to the bit.

- [major] `leto_ops::infrastructure::parallel::parallel_for` is removed. It
  dispatched one closure call per index under `Adaptive`, and no code in leto,
  leto-ops or any consumer in the stack called it — it survived only because
  its module is public. A caller outside the tree takes
  `moirai::for_each_index_with::<Adaptive, _>(len, f)` directly, which is what
  it wrapped, or one of the unit-task operators when the pass can state the
  bytes a unit moves.

- [major] `leto_ops::infrastructure::parallel::parallel_for_chunks` is removed.
  It scheduled a caller-sized chunk count behind its own fixed
  16384-element threshold, which is the decision moirai ADR 0059 moved into one
  place; every in-tree caller now declares the bytes one unit moves and lets
  moirai choose the task width. A caller outside the tree takes
  `moirai::for_each_unit_task_range_with::<Parallel, _, _, _>(units,
  unit_bytes, init, f)` for an index walk, or
  `for_each_unit_task_mut_with` when the pass owns a dense output slice.

- [major] Complex matrix movement uses the static `ComplexLayout` scalar
  role. Free operation functions are removed; callers import the trait and
  call `T::transpose_complex_matrices` or `T::transpose_square_inplace`.
  Validation, errors and supported scalars are unchanged; see the
  [migration contract](docs/adr/0027-hermes-complex-batch-transpose.md).

- [patch] `transpose_copy` and `transpose_copy_strided` walk each tile along
  the side with the smaller stride — the destination rows when the source
  pitch is the wider — instead of by matrix shape alone. A column window of a
  wide matrix at a 64 KiB pitch, where every line a tile reuses maps to one
  cache set, moves 31% faster on one core (302 → 209 µs for apollo's 64³
  axis-0 window set); dense matrices are unchanged, the pitch being their
  column count.

### Added

- [minor] `symmetric_eigen_qr` and `SymmetricEigenWorkspace`: real symmetric
  eigendecomposition by Householder tridiagonalization and implicit-shift QL
  (`tred2` + `tql2`), `O(n³)` against classical Jacobi's `O(n²)` pivot search
  per rotation. The matrix is scaled by a power of two into `[1, 2)` before
  the reduction, so every format decomposes correctly across its exponent
  range or returns a typed error. The workspace reuses every buffer across
  calls, for any input layout, and exposes eigenvectors as contiguous rows;
  only the lower triangle is read. Failures are `ShapeMismatch`,
  `InvalidInput`, `ConvergenceError` and `Overflow`.
- [patch] The shared Householder reflector scales its input by a power of
  two before forming `‖x‖²` and `β = 2/vᵀv`, which overflowed in `F16` for
  `‖x‖` below `2.7e-3`; the reflector and every result it produces are
  unchanged where no overflow occurred.

- [minor] `leto::transpose_copy_strided` copies a column window of a
  row-major matrix — the source at a pitch wider than the window — into the
  matching rows of its transpose, with the checked extents, clone accounting
  and traversal of `transpose_copy`. Under `parallel`,
  `ComplexLayout::transpose_complex_matrices` cuts its tasks in destination
  rows through it, so a batch of one large matrix spreads over the runtime's
  workers as a batch of small ones already did; tasks and threshold keep
  their measured widths.

- [minor] `leto::transpose_copy` exposes the existing cache-blocked dense
  transpose over borrowed source and destination slices. Checked extents
  precede mutation; generic element cloning and existing assignment and view
  materialization behavior remain intact. Complex batches use this operation
  directly outside their existing register-tile regime
  ([ADR 0027](docs/adr/0027-hermes-complex-batch-transpose.md)).

- [minor] `map_into_with_cache_geometry` and
  `binary_map_with_cache_geometry` accept an explicit cache-line policy for
  strided elementwise kernels. The default `map_into` and `binary_map` paths
  use the process-cached topology, while external topology providers and
  reproducible policy measurements can supply a validated line width.

- [minor] `ComplexLayout::transpose_complex_matrices` adds a checked,
  allocation-free, caller-owned layout operation for homogeneous complex
  matrix batches. It validates both complete slice lengths before mutation,
  preserves asymmetric and ragged tails, and selects exact-width Hermes
  register tiles only for the measured high-count small-matrix regime.

- [minor] Read accessors for `QrDecomposition`'s compact Householder
  representation: `packed()`, `heads()`, and `betas()` expose the factor slices
  `from_raw_parts` already accepts, so a consumer can apply the reflectors
  itself — the hephaestus WGPU backend accumulates `Q` device-side instead of
  materializing it on the host via `q()`. Purely additive; no field, signature,
  or behavior changes, and no setters. The `packed` docs state the one
  non-obvious indexing rule (reflector `k` spans rows `k..m` of column `k`, but
  its head comes from `heads()[k]` because the diagonal slot holds `R`), pinned
  by a test that reconstructs `Q` from the three slices and matches `q()`
  bitwise.

- [minor] Owned-receiver elementwise operators on `Array`: `a + &b`, `a + b`,
  `a * scalar`, and `-a` consume the left operand and write the result into its
  existing allocation. A chained expression now allocates once instead of once
  per term — `&a + &b + &c` performs 1 allocation where the borrowed form
  `&(&a + &b) + &c` performs 2, and a 5-term chain drops from 4 to 1 — and the
  natural chain syntax type-checks, since Rust does not auto-borrow an operator's
  left operand. Purely additive: the borrowed `&a op &b` tier, its allocating
  behavior, and its shape-mismatch panic are unchanged, and no previously
  compiling expression changes meaning. Owned-receiver forms are the follow-up
  ADR 0004 records as additive.

### Fixed

- [patch] The bidiagonal QR iteration behind `singular_values` and
  `svd_decompose` chooses LAPACK `dbdsqr`'s chase direction: each block's
  bulge runs from its larger end towards its smaller, with the matching
  convergence test, so graded bidiagonals keep every singular value to high
  relative accuracy whichever end is small (Demmel & Kahan 1990, §5).
  Before, a bottom-heavy block returned singular values `≈ ε²·σ_max` as `0`
  in both `f32` and `f64`.
- [patch] `schur` and `eigenvalues` converge on Bf16 skew-symmetric
  tridiagonals whose iterate ties two eigenvalue clusters within one ulp:
  a block not deflated through both of `dlahqr`'s exceptional shifts
  deflates a subdiagonal `≤ ulp` times its neighbourhood (both diagonal
  entries and both adjacent subdiagonals), which the Ahues–Tisseur test
  never does across a zero diagonal. The iteration cap is `dlahqr`'s
  `30·max(10, n)` per deflation (was 2000). Non-convergence is now
  `LetoError::ConvergenceError` carrying the block's smallest relative
  subdiagonal, not `StorageError`.
- [patch] `singular_values`, `svd_decompose`, `pinv`, `schur`, `eigenvalues`,
  `col_piv_qr`, `symmetric_eigen_jacobi`/`symmetric_eigenvalues_jacobi` and
  `symmetric_eigen_qr` return neither a wrong `Ok` nor a non-convergence on
  what the tests cover, in `f64`, `f32`, `F16` and `Bf16`: fixed 3×3 matrices
  at every binary exponent from the smallest subnormal to three below the
  largest (all of these routines), and seeded graded, clustered,
  rank-deficient and skew-symmetric matrices of order 2 to 8 at every normal
  exponent (the SVD entry points and `schur`/`eigenvalues`). Values are
  checked a posteriori in every format — the residual and orthogonality of
  the returned factors, measured, certify each eigenvalue (Bauer–Fike) and
  singular value (Weyl) — and against backward-error bounds derived from the
  enumerated operations where those are below `1` (`f64`; `f32` except the
  Schur residual from order 5 and Francis at order 8; not the iterative
  routines in `F16` or `Bf16`). `schur` and `eigenvalues`
  follow LAPACK `dlahqr` (shifts, exceptional shifts, the bulge start at two
  consecutive small subdiagonals, `dlarfg`'s normalized reflector,
  Ahues–Tisseur deflation with the zero-diagonal neighbour fallback, the
  absolute threshold `SMLNUM` taken in units of the matrix and capped at `ε`)
  and `dlanv2` (2×2 blocks), which removes the F16/Bf16 stalls on
  nonsymmetric input, the `f64` stalls on skew-symmetric tridiagonals, the
  `O(√ε)` error on double eigenvalues, and a wrong `Ok` near `2⁻⁴⁸⁵` in `f64`
  (`1.0163` for `1.002` on a clustered 8×8); the bidiagonal QR follows
  `dbdsqr`'s relative-accuracy deflation, zero-shift sweep and `dlasv2` 2×2
  blocks. Local
  products (Givens and reflector norms, the Golub–Kahan shift) are formed
  scale-safely (`dlartg`, `dlarfg`), and both iterations deflate below an
  absolute underflow floor. The remaining whole-matrix intermediates are
  guarded by a per-routine gate (ADR 0033): an input inside it is factored
  unscaled, one outside it is moved by the minimal power of two and its
  results scaled back, and an order too large for the format's exponent
  range — including one where no scaling keeps the joint underflow floor
  `√k·safmin` below `ε·‖A‖_F` (in `F16` only past order `2¹⁴`) — is
  `LetoError::Overflow`.
  The SVD gate uses `dgesvd`'s degree-2 range. The gate's upper end is the
  overflow threshold, so Jacobi returns `diag(1e300, 1e-300)` and `f32`
  `diag(1e38, 1e-38)` exactly. Results for in-range inputs are not
  bit-identical to earlier releases. Originally: f64 SVD and Schur failed to
  converge beyond `2^±256` and returned wrong singular values near that edge,
  `col_piv_qr` of an f64 matrix returned rank 0 below `2⁻⁵¹²` and above
  `2⁵¹²`, and `RealSchur::eigenvalues`'s 2×2 block quadratic underflowed (f32
  at `2⁻⁸⁶` returned `{3, 3}` for `{2, 4}`). `pinv` reports
  `LetoError::Overflow` when a retained singular value's reciprocal is not
  finite, and an unrepresentable restored result is likewise
  `LetoError::Overflow`, rather than `±∞`/`NaN` as a wrong `Ok`. Cost:
  `dbdsqr`'s split tolerance (`tolmul·ε ≈ 90ε` in f64) raises the
  `svd_decompose` residual on ordinary f64 inputs to up to `90ε·‖A‖_F`, from
  `≤ 10ε·‖A‖_F`.
- [patch] Jacobi (`symmetric_eigen_jacobi`) mirrors the upper triangle onto
  the lower after the symmetry check, so an accepted rounding-level
  asymmetry is resolved by the upper triangle; `symmetric_eigen_qr` resolves
  by the lower. The relative-accuracy statement is for the resulting exactly
  symmetric matrix.

- [minor] Symmetric Jacobi (`symmetric_eigen_jacobi` and its variants): the
  absolute `1e-12` tolerance is replaced by the scale-aware pair criterion
  `|a_pq| ≤ τ·max(√(|a_pp|·|a_qq|), τ·‖A‖_F)` (default `τ = ε` of the scalar
  type; Demmel & Veselić 1992), so a small-magnitude matrix is no longer
  accepted unrotated (`[[2e-13, 1e-13], [1e-13, 2e-13]]` returned
  `{2e-13, 2e-13}`; it now returns `{1e-13, 3e-13}`); the explicit
  `_with_tolerance` argument is that `τ`. Symmetry acceptance no
  longer reuses the convergence tolerance: a pair is accepted when
  `|aᵢⱼ − aⱼᵢ| ≤ (n + 2)·ε·‖A‖_F`, the rounding of two length-`n` inner
  products assembling a symmetric matrix along different paths. The pair
  criterion gives high relative accuracy for positive definite matrices and
  the normwise accuracy of QR otherwise. Exhausting the `32·n²` rotation budget returns
  `LetoError::ConvergenceError` instead of a silent `Ok`, and invalid input
  returns `LetoError::InvalidInput`.

- [patch] Strided unary and binary elementwise micro-tiles now derive their
  side from the cached `CacheGeometry::cache_line_bytes()` value instead of
  assuming 64 bytes. The 64-byte fallback remains in force when topology is
  unavailable, and zero-width explicit policies are rejected.

- [patch] `CacheGeometry::cache_line_bytes` now reports the platform's
  cache-line width instead of always returning the 64-byte fallback.
  `geometry_from_cache_levels` matched `themis` `CacheLevel` records on `level`
  and `size_bytes` only and never read `line_bytes`, so a 128-byte-line target
  (Apple M-series, several aarch64 server parts) silently received 64 with no
  absence surfaced. The widest width reported by any level now governs, and
  `themis`'s typed absence (`None`, or a zero width) resolves to
  `FALLBACK_CACHE_LINE_BYTES` at exactly one documented site rather than
  winning implicitly per level. Capacity selection (L1/L2/L3) is unchanged.

- [patch] Mutable lane/axis iteration (`lanes_mut`, `axis_iter_mut`) now
  requires full layout injectivity instead of only rejecting zero strides; a
  zero-stride-free non-injective layout (for example shape `[2, 2]`, strides
  `[1, 1]`) could previously hand out two live `&mut` to one element from safe
  code.
- [patch] Views yielded by mutable lane/axis iterators over interleaved
  layouts no longer expose their physical window as a slice: `data`,
  `data_mut`, `into_slice`, and `as_view` panic on such views (the window
  contains sibling views' elements, so materializing it aliased their `&mut`
  references — undefined behavior before this change). Per-element access,
  `fill`, `try_assign`, `to_contiguous`, and the dense slice accessors
  (`as_slice`, `as_mut_slice`, `as_slice_memory_order`,
  `as_mut_slice_memory_order`) remain available; the new
  `ArrayViewMut::has_exclusive_window` reports the state.
- [patch] Every leto-ops mutable-output entry point (element-wise maps, zip,
  scan, random, reductions, matmul, convolution) now rejects non-injective
  output layouts and iterator-yielded interleaved sub-views with a typed
  error; serial kernels previously double-applied such outputs and parallel
  kernels raced on them.
- [patch] `sum` validates its view's storage up front and panics on a
  malformed (storage-exceeding) view instead of silently skipping rows and
  returning a truncated total.
- [patch] `kron` computes its output dimensions with checked multiplication,
  returning a typed overflow error instead of wrapping in release builds and
  under-allocating the buffer its unchecked writes assume.

### Performance

- [patch] Bf16 slice operations now take the existing runtime-dispatched
  Hermes path for elementwise operations, reductions, AXPY, GEMV, and tiled
  GEMM instead of the scalar fallback. The route preserves Eunomia's exact
  f32-widening and round-to-nearest-even narrowing contract; no temporary
  buffer or duplicate arithmetic implementation is introduced.

- [patch] The new complex matrix-batch operation reduces transpose medians by
  86.7-88.8% (`f32`) and 88.9-89.8% (`f64`) for 1,024 batches of 4x4 matrices,
  and by 28.3-53.3% (`f32`) and 26.1-30.5% (`f64`) for 256 batches of 16x16
  matrices, across two independently launched same-binary Criterion runs on
  the local Windows AVX2 workstation. The paired control is Leto's unchanged
  generic assignment; the claim does not extend to other shapes or machines.

- [patch] Assignment into a Fortran-dense destination now takes bulk-copy
  kernels instead of the per-element logical zip: a Fortran-dense source
  copies its dense block directly at any rank, and a rank-2 C-dense source
  goes through the cache-blocked `transpose_copy`. This completes the 2x2
  dense dispatch beside the existing C-destination routes; values and the
  zero-allocation profile are unchanged.
- [patch] `ArrayViewMut::fill` fills contiguous views through one dense
  memory-order slice pass instead of a per-element odometer with checked
  offset arithmetic per element.
- [patch] `Array::scaled_add` zips matching-order dense operands through
  their memory-order slices (one pass, no per-element offset computation);
  the strided route drops from three checked offset computations per element
  to two.
- [patch] `ArrayView::to_contiguous` materializes rank-2 Fortran-dense views
  through the cache-blocked tiled transpose instead of the per-element
  odometer, which also serves the strided-output matmul fallback.
- [patch] `binary_map` and `map_into` accept any shared dense memory order
  (identical strides, contiguous in C, F, or a permuted order) on their slice
  fast paths instead of canonical C order only.
- [patch] The strided-output matmul fallback accumulates into its pre-zeroed
  scratch instead of asking the kernel to zero it a second time.
- [patch] `MatrixDecompose::symmetric_eigen` routes through the QL solver
  (`symmetric_eigen_qr`) instead of classical Jacobi: 60x60 SPD at
  [75.5, 76.0, 76.5] us on the local Windows workstation (one Criterion run;
  the 6.2 ms Jacobi figure is ritk's MP-PCA Gram workload on its own host,
  not a paired control). The accepted set and upper-triangle resolution are
  unchanged; `symmetric_eigen_jacobi` remains the high-relative-accuracy
  option.

### Removed

- [major] The `LendingIterator` trait and the `application::iter::lending`
  module are removed; the module is renamed to `application::iter::tiles`,
  which continues to export `Tiles`. The trait had no implementor anywhere in
  the crate or the stack — `Tiles` yields views borrowing the *parent slice*,
  not the iterator, and has been a plain `Iterator` (plus
  `DoubleEndedIterator` and `ExactSizeIterator`) since the tile iterator was
  corrected. What remained was a public GAT seam whose only implementor was a
  synthetic test fixture. See ADR 0026.

  **Migration.** Drop `LendingIterator` from `use leto::{…}`; `Tiles` needs no
  trait import for `.next()`, `for` loops, or any adaptor. The trait's one
  method without an `Iterator` counterpart, `count_remaining()`, maps to
  `ExactSizeIterator::len()` where the implementor's length is exact — for
  `Tiles` it is, and unlike `count_remaining` it does not consume the
  iterator — or to `Iterator::count()`, which consumes it, where the length is
  not known exactly. Code that implemented `LendingIterator` for a genuinely
  lending type (one whose item borrows the iterator itself) should declare its
  own local trait; leto no longer publishes one.

### Changed

- [patch] Mnemosyne-backed shape generators initialize final provider storage
  in place. They no longer allocate an intermediate `Vec`, copy its elements,
  and release its allocation; partial initialization is dropped and deallocated
  if a generator panics.

- [minor] Built-in `Array` and `ArrayView` assignment sources now expose their
  borrowed layout to one shared, allocation-free assignment kernel.
  C-dense copies use `copy_from_slice`; C-destination/F-source rank-2 copies
  use a cache-budget-derived tiled transpose; other injective layouts use
  validated logical iterators. `ArrayViewMut::try_assign` adds a typed-error
  counterpart to `assign`. Shape and storage validation complete before
  built-in writes, while aliased destinations and external `AssignSource`
  implementations preserve the prior checked logical-overwrite semantics.
  At Apollo's four FFT aspect ratios, final same-binary observations place the
  Leto median from 0.5% above to 11.9% below Apollo's manual tiled-loop median.
  The independent Criterion samples are reported without a formal
  non-inferiority claim.

- [major] `Layout` no longer exposes `shape`, `strides` and `offset` as public
  fields, `Layout::new` is removed, and the struct is `#[non_exhaustive]`.
  `Layout::try_new` (and the equivalent
  `TryFrom<([usize; N], [isize; N], usize)>`) is now the only construction path
  outside the crate; it validates that the shape product fits `usize` and that
  every addressed physical offset neither overflows `isize` nor falls below
  zero, so the infallible `size`/`min_max_offsets`/`offset_of` accessors are
  total rather than panicking. `Deserialize` routes through the same validation,
  closing an untrusted-input path. See ADR 0025.

  **Migration.** Field reads become zero-cost `#[inline] const` accessor calls:
  `layout.shape` → `layout.shape()`, and likewise `strides` and `offset`.
  Construction becomes `Layout::try_new(shape, strides, offset)` propagated with
  `?`; where the layout is derived from an already validated one, pair it with
  `.expect("invariant: …")`. A dense row-major layout should use the existing
  `Layout::c_contiguous(shape)` instead. Struct literals must become constructor
  calls. `Layout::try_new` is not `const`, so a `const fn` returning a `Layout`
  must drop `const`.

### Fixed

- [patch] Out-of-bounds read and write reachable from entirely safe code. The
  four `Index`/`IndexMut` impls on `ArrayViewMut` computed a physical offset and
  dereferenced it without checking it against the backing length, while the
  `get`/`get_mut` siblings did check. A layout that is individually valid but
  larger than its buffer — `Layout::c_contiguous([1000])` over a four-element
  slice, built through the *validating* constructor — was enough to read
  kilobytes past the allocation with no panic. All four impls now assert
  `offset < len` before dereferencing, and the reproducer is pinned as a
  regression test. Note this was never a property `Layout` itself could enforce:
  it carries no pointer and no length.

- [patch] Three `leto-ops` entry points reached `get_unchecked` or raw pointer
  writes without establishing a storage bound, unlike their ~20 validating
  siblings. `trace` and `kron` (strided branch) now call `validate_storage_len`
  on their operands. `matmul`'s `copy_back_to_out` validated the *scratch*
  output view via `validate_matmul` while writing through the caller's `dst`;
  it now validates `dst`.

- [patch] `svd_decompose` and `singular_values` no longer fail with
  `bidiagonal SVD QR failed to converge` on **exactly** rank-deficient input.
  An exact rank deficiency can put an exact zero on the diagonal of the
  bidiagonal factor, which a shifted QR step cannot deflate — the implicit
  `BᵀB` is singular, so the sweep converges to `d = 0, e ≠ 0` and spins to the
  iteration cap. A negligible diagonal inside the active block is now chased out
  with Givens rotations (left rotations along the row for an interior zero,
  right rotations up the trailing column for a zero at the block's bottom),
  after which the block splits and normal deflation proceeds; `U` and `V` stay
  orthonormal because the chase is itself a product of plane rotations. The
  deflation criterion is unchanged, so no singular value's accuracy moves.
  Reproducer: `[[1,2],[2,4],[3,6]]` at `f32`. Exact rank deficiency is now
  tested at `f32` **and** `f64` across tall, wide, square, rank-1,
  rank-2-of-3 and rank-2-of-4 — the previous suite covered rank deficiency and
  `f32` genericity only separately.

### Removed

- [major] Retire the one-sided Jacobi SVD (`svd/jacobi.rs`), collapsing the two
  SVD implementations to one. ADR 0005 had justified Jacobi against the
  Gram-matrix path, which was deleted in 0.14.x; the surviving bidiagonal QR is
  itself rank-revealing, so the second implementation had no remaining premise.
  Measured before deletion: on exact rank deficiency, sub-tolerance singular
  values, and column-scaled graded matrices to κ ≈ 1e21 (the Demmel–Veselić
  class where Jacobi is published as more accurate), the two paths agree to 15
  significant digits, while Jacobi additionally returned a **non-orthonormal**
  `U` at deficient rank and lost reconstruction by the full magnitude of any
  singular value below its absolute tolerance (1e-14 vs 1.6e-30). ADR 0005 is
  re-derived in place with the measurements.
- [major] Remove `svd_rank_revealing`, `svd_rank_revealing_with_tolerance`,
  `svd_via_bidiagonal`, `svd_decompose_with_tolerance`, and
  `MatrixDecompose::svd_rank_revealing`. The SVD surface is now `svd_decompose`,
  `singular_values`, `pinv` and `MatrixDecompose::{svd, singular_values}`.
  Migration: `svd_rank_revealing` and `svd_via_bidiagonal` callers move to
  `svd_decompose` with no behavioral loss.

### Changed

- [major] `svd_decompose` no longer rejects rank-deficient input. Rank is
  reported as `σ = 0` in the returned `Σ` — the value the decomposition already
  computed — rather than as `Err`. Callers requiring full rank must now test
  `singular_values.last()` against their own noise floor; the silent
  `Err`-to-zero-σ change is the migration risk to check.
- [patch] `pinv` builds on `svd_decompose` instead of the Jacobi path, and its
  relative `τ·σ_max` cutoff is now backed by a genuinely orthonormal `U` at
  every rank.

## [0.41.0] - 2026-08-09

### Added

- [patch] Implement `IntoIterator` for borrowed owned arrays and borrowed mutable
  views, plus fallible plain mutable iteration through `Array::try_iter_mut` and
  `ArrayViewMut::try_iter_mut`. Iteration remains logical row-major and
  stride-aware; the mutable iterators reuse the injectivity proof from
  `indexed_iter_mut`, so zero-stride aliasing layouts are rejected before any
  `&mut T` escapes.

- [minor] Add `MatmulTilePolicy`, a bounded provider seam for the existing dense
  matmul row-block kernels. It uses power-of-two shapes derived from L2 geometry,
  while production convenience APIs retain the measured fixed 32-row route.
  An  alternating-order, checksum-consuming, value-preserving comparison of
  the generic fallback was inconclusive under current host variance (`329.68 µs`
  automatic 16-row vs `352.80 µs` fixed 32-row on a 3 MiB-L2 host, with
  overlapping intervals). Dense C×C now shares the policy-aware row-block /
  tiled-GEMM route; a 64×64 fixed-1 versus fixed-32 differential test confirms
  value equivalence. The route benchmark is evidence of coverage, not a speedup
  claim.

- [minor] Add provider-owned mean cross-entropy forward and additive backward
  over borrowed Leto views. The scalar-generic operation retains probabilities
  in caller-owned storage, accepts strided layouts, borrows the upstream scalar,
  validates targets and mutable-layout uniqueness before mutation, and keeps
  stable log-sum-exp arithmetic in the selected precision. See ADR 0023.

- [minor] Implement `Scalar` for `Complex<T>`, admitting complex scalars to the
  Leto operation contract. The canonical containers and kernels — `CsrMatrix`,
  `CooMatrix`, `spmv`, `spmv_into`, `spgemm`, and the dense arrays — now serve
  frequency-domain consumers (boundary-element Helmholtz operators, spectral
  kernels) at `Complex64` without a parallel complex-only container. The SIMD
  specializations are deliberately not taken, since Hermes lanes are
  real-valued; complex slice work uses the element-wise defaults.
  Ordering-dependent surfaces remain real by construction — they bind on
  `RealScalar`, which complex does not implement because the complex field
  admits no total order.

- [minor] Re-export the sparse LU family (`factor_numeric`, `factor_symbolic`,
  `NumericLu`, `OwnedNumericLu`, `SymbolicLu`) from the `leto-ops` root
  alongside `SparseLuSolver`, completing the deferred sweep from the
  owned-factor delivery; consumers no longer need the
  `application::sparse` deep path.

### Fixed

- [patch] Add registry descriptions for the `leto` and `leto-ops` packages so
  crates.io accepts the validated 0.40.0 archives.
- [patch] Bind the `moirai` crate alias to package `moirai-runtime` so fresh
  Git dependency resolution follows the provider's published facade identity.
- [patch] Bind the `themis` crate alias to the renamed `themis-topology`
  package so fresh Git dependency resolution follows the provider identity.
- [patch] Bind the `mnemosyne` crate alias to package `mnemosyne-memory` while
  preserving Rust imports.

- [patch] Accept finite zero learning rates in every stateful-update rule so
  warmup schedules preserve optimizer-state transitions without mutating the
  parameter.

- [patch] Make fixed-dimension Euclidean vector norms range-stable for finite
  representable large and small lengths without widening scalar precision.

### Breaking

- [major] Generalize the existing `leto-ops` `zip_mut_with` and
  `indexed_zip_mut_with` entry points to accept one source view or a
  statically dispatched heterogeneous tuple. Remove the arity-specific
  multi-input functions; migrate tuple callers by destructuring the source
  tuple in the closure. See ADR 0020.

### Added

- [minor] Add a sealed, scalar-preserving `stateful_update` operation family
  for SGD, Adam, AdamW, RMSProp, and AdaGrad. Borrowed parameter, gradient, and
  state views reuse monomorphized mutable-zip traversal without tensor-sized
  allocation or copies; parameter, shape, storage, and writable-layout
  validation completes before mutation. See ADR 0022.

- [minor] Add `OwnedNumericLu` and `SparseLuSolver::factor_sparse_with_symbolic`
  for factor-once/solve-many consumers (CFDrs block preconditioners): the owned
  factor stores the symbolic pattern inline and transparently holds the dense
  partial-pivoting factorization when the dispatch criteria or a
  pivoting-required report route dense. Add `NumericLu::solve_into` writing
  into a caller-owned view.
- [minor] Add scalar-preserving scaled dot-product attention forward and
  additive backward operations over borrowed rank-3 views. The CPU provider
  supports causal, broadcast, and repeated-head grouped keep masks without
  materialization, arbitrary strides, caller-owned outputs, typed
  failure-atomic validation, and optional gradient destinations. See ADR 0002.
- [major] Promote validated regular and transposed convolution parameters into
  the lightweight `leto` domain. CPU operations retain the same curated
  `leto-ops` exports while accelerator planners can share the parameter SSOT
  without depending on SIMD or execution-runtime infrastructure. This changes
  canonical item identity; generated API metadata consumers migrate those
  identities from `leto-ops` to `leto`.
- [minor] Add `ConvolutionParameters` and
  `convolution_forward_into` plus `convolution_backward_accumulate`, one
  scalar- and rank-generic N-dimensional CPU convolution family over borrowed
  Leto views and caller-owned outputs. Validation is failure-atomic and the
  successful paths perform no heap allocation.
- [minor] Add `TransposedConvolutionParameters` and
  `convolution_transposed_forward_into`, the matching scalar- and rank-generic
  transposed-convolution provider contract. It preserves the canonical
  `[input_channels, output_channels, kernel...]` weight layout and treats
  output padding as a shape parameter only.
- [minor] Add `convolution_transposed_backward_accumulate` with an explicit
  `TransposedConvolutionGradients` target bundle. The provider validates every
  selected gradient before mutation and supports strided 1-D, 2-D, and 3-D
  input, weight, output-gradient, and destination layouts.
- [minor] Add `SparseLuSolver::solve_view`, which accepts a native Leto
  `ArrayView1` and returns an owned `Array1` solution. Consumers can preserve
  their existing array storage across the sparse-LU boundary without staging
  the right-hand side or copying the returned solution through `Vec`.

### Fixed

- [patch] `factor_numeric` partial-pivot selection now compares magnitudes
  rather than raw signed values; columns whose only viable pivot is negative
  were misreported as singular instead of falling back to the dense path.

## 0.40.0 - 2026-07-21

### Removed

- [major] Remove `leto`'s public `ndarray-compat` feature, `ndarray` re-export,
  and owned/borrowed conversion implementations. No live Atlas consumer uses
  the boundary: Apollo consumes native Leto arrays, while `ndarray` remains a
  dev-only differential oracle. Consumers remove the feature and construct
  native Leto arrays at their language or third-party ownership boundary. This
  also deletes two unsafe raw-slice reconstructions; no compatibility shim is
  retained. See ADR 0017.
- [major] Remove `leto_ops::{cg, gmres}`, `CgResult`, and `GmresResult` after
  PCG and restarted right-preconditioned GMRES orchestration moved to Athena's
  shared Leto CPU and Hephaestus WGPU recurrences. Leto retains arrays, CSR,
  SpMV, reductions, and decompositions; no iterative-solver recurrence remains.

### Changed

- [patch] GitHub Releases tagged `leto-python-v<version>` now build, install,
  attest, and attach locked CPython 3.9–3.13 wheels for Linux, Windows, and
  macOS, then publish the exact wheel set to PyPI through OIDC.

- [minor] Add the typed `Laplacian2D<T>` Cartesian stencil contract and the
  allocation-free `leto-ops::laplacian_2d_into` CPU implementation. Aequitas
  lengths, boundary policy, and explicit polarity now define one provider-owned
  contract shared with accelerator backends.
- [minor] `leto-ops` binary elementwise ops (`add`/`sub`/`mul`/`div`) gate
  parallelism on the working set relative to the shared last-level cache instead
  of a fixed 65536-element count. A bandwidth-bound op now parallelizes only once
  its working set (`operands · N · size_of::<T>()`) spills past the LLC, where
  extra cores contribute DRAM bandwidth; below that a single core saturates cache
  bandwidth and thread dispatch is pure overhead. Fixes a 64k `f64` `add` running
  ~3× slower parallel than serial (**43 µs → 16 µs**, criterion — now faster than
  ndarray's 17.6 µs). Adds `CacheGeometry::l3_bytes()`, `FALLBACK_L3_BYTES`, and a
  process-cached `cached_cache_geometry()` (L3 is read from `themis` when the
  `topology` feature is active). The unary and reduction paths keep the fixed
  threshold pending per-op arithmetic-intensity classification (backlog
  `LETO-PARALLEL-INTENSITY-1`).
- [minor] `leto-ops` extends that cache-aware policy to unary and scalar-broadcast
  maps into caller-owned output (`unary_map_into`, `scalar_map_into`). `UnaryOp`
  gains a `COMPUTE_BOUND` const — transcendentals default `true`, trivial `neg`/
  `abs` are `false`; bandwidth-bound unary/scalar ops now gate on working-set-vs-
  LLC while compute-bound ops keep the eager threshold. A 64k `f64`
  `scalar_map_into` add drops **~73 µs → 9.4 µs** (criterion; the bandwidth-bound
  path no longer over-parallelizes). The raw-closure `map_into`/`mapv` keep the
  eager default (a closure's intensity is unknowable) and the serial allocating
  `mapv` is unaffected. Reductions were measured competitive (`sum` @64k serial
  3.3 µs ≈ parallel 3.6 µs — the parallel tree-reduction does not over-parallelize)
  and keep their threshold. Completes the unary/scalar half of
  `LETO-PARALLEL-INTENSITY-1`.
- [minor] `leto-ops` `normal_with_seed`/`normal_with_seed_into` draw standard
  normals with the **Ziggurat method** (Marsaglia & Tsang 2000, 128 layers) in
  place of Box-Muller. ~99% of samples take one table lookup and one integer
  comparison with no transcendental, versus Box-Muller's `ln`/`sqrt`/`sin`/`cos`
  on every sample: 64k `f64` normals run **210 µs, down from 1108 µs** in 0.39.0
  (5.3×), now at parity with ndarray's Ziggurat (212 µs). The `N(mean, std_dev)`
  distribution is verified against the analytic normal — first four moments, tail
  probabilities `P(|Z| > 1..4)`, and a 200-bin chi-squared goodness-of-fit over
  10M samples; per-seed determinism and layout independence still hold. As with
  any sampler change the exact per-seed draw *sequence* differs (Ziggurat consumes
  a data-dependent number of PRNG draws per sample), so callers depending on
  specific draw values rather than the documented distribution must re-baseline.
- [patch] `leto-ops` SpMV (`spmv`/`spmv_into`) drops the per-nonzero
  `values[p]`/`col_indices[p]`/`row_ptr[i]` bounds checks: each row's value and
  column runs are sliced and zipped with `row_ptr.windows(2)`, collapsing
  `O(nnz)` element checks into one `O(nrows)` slice check per row. Accumulation
  order — and therefore every result — is unchanged (pure refactor over the same
  nonzero traversal). Freeing the load pipeline from the interleaved checks
  restores prefetch/ILP on the streaming values/indices: a banded 7-point-stencil
  SpMV runs **−14% (n=4096, L2-resident) / −19% (n=65536, L3) / −27% (n=1<<20,
  DRAM-bound, wider CI 19–34%; ~12.6 → ~18 GB/s)** (criterion, `bench_spmv`,
  quiet host). SpMV is the kernel every Krylov iteration runs, so the gain
  compounds across a solve. The residual data-dependent `xs[col]` gather check is
  left in place; eliding it via `get_unchecked` is filed for a further quiet-host
  measurement (gap_audit).
- [patch] `leto-ops` CSC SpMV (`csc_spmv`/`csc_spmv_into`) gets the same
  bounds-check elision: each column's row-index/value runs are sliced and zipped
  with `col_ptr.windows(2)`, and the manual zeroing loop becomes `y.fill`. The
  scatter-add order is unchanged (bitwise-identical results). A banded
  7-point-stencil CSC SpMV runs **−24% (n=4096, L2) / −16% (n=65536, L3)**
  (criterion, `bench_csc_spmv`); the elision pays more here than for CSR because
  the residual per-nonzero work is a costlier `y[i]` scatter. (The DRAM-bound
  n=1<<20 case could not be measured cleanly under concurrent-build bandwidth
  contention; the change only removes work, so it cannot regress.)
- [patch] `leto-ops` Cholesky (`cholesky_decompose`) routes its dominant
  Cholesky–Crout inner product `Σ_{k<c} L[r][k]·L[c][k]` through the SIMD
  `dot_slice` instead of a hand-rolled scalar loop. That reduction carries a
  loop-borne FP dependency and never autovectorizes (even at the SSE2 baseline),
  so it was the entire `O(n³/3)` kernel cost. A well-conditioned SPD factorization
  runs **−49% (n=128) / −72% (n=256) / −65% (n=512)** — a 2–3.5× speedup
  (criterion, `bench_cholesky_scaling`). The multi-accumulator reduction reorders
  the summation (backward-stable, within the differential oracle's tolerance; all
  15 QR/Cholesky value tests pass). The same dispatch `solve_in_place` already
  used — the decompose path was simply never converted when LU/Householder were.
- [patch] `leto-ops` full SVD (`svd_via_bidiagonal`/`svd_decompose`) routes the
  U/V orthogonal-factor accumulation (`apply_reflectors_right`) through the SIMD
  `dot_slice` + `axpy_slice` instead of hand-rolled scalar loops. The per-row apply
  is a `dot` reduction (loop-carried FP dependency → never autovectorizes) plus an
  axpy, both over full-dimension contiguous slices — long enough that the SIMD
  dispatch pays for the axpy too (unlike QR's short within-panel slices, which
  regressed and were left scalar). A square SVD-with-vectors runs **−52% (n=64) /
  −49% (n=128) / −38% (n=192)** — a ~1.6–2.1× speedup (criterion,
  `bench_svd_scaling`, fair low-contention comparison). The reduction reorder is
  within the SVD differential/reconstruction oracle's tolerance (all 13 SVD value
  tests pass, incl. `f32`); the values-only path (`colmajor`) was already SIMD.
  De-duplicates `householder::apply_right`. Adds `bench_svd_scaling`.
- [patch] `leto-ops` UDUᵀ (`udu_decompose`) hoists the loop-invariant weights
  `w[k] = u[j][k]·d[k]` out of the inner elimination loop and reduces through the
  SIMD `dot_slice`. The pivot `dj` and every `u[i][j]` reduce against the *same*
  hoisted `w`, so this stacks two wins: it drops the `O(n³)` recompute of
  `u[j][k]·d[k]` (one multiply per inner term) and turns both weighted-dot
  reductions into SIMD. A symmetric factorization runs **−44% (n=64) / −62%
  (n=128) / −69% (n=256)** — a ~1.8–3.2× speedup (criterion, `bench_udu_scaling`,
  quiet host). The reorder+regroup is within the reconstruction oracle's tolerance
  (all 3 UDU value tests pass). Adds `bench_udu_scaling`.

## 0.39.0 - 2026-07-18

### Changed

- Leto and Leto Ops use Eunomia `F16`/`Bf16` for reduced-precision scalar,
  real-math, array arithmetic, and migration-fixture contracts. The provider
  lock resolves Eunomia 0.5.0 at `c196db5`, Hermes 0.4.0 at `c9bbdf8`, and
  Moirai 0.4.0 at `8a51b2a`.
- The reproducibility lock now resolves Eunomia 0.4.0 at `49dc115`, including
  the canonical round-to-nearest-even sub-byte conversion kernel.
- `leto-ops` 0.38.2 uses Eunomia complex values directly in migration,
  eigenvalue, and Schur oracles. Leto no longer owns a direct `num-complex`
  workspace dependency.

### Fixed

- The UDU solve oracle iterates directly over its right-hand side values,
  keeping the warning-denied Clippy gate clean without index-coupled access.
- `leto` 0.38.1 compacts duplicate COO coordinates with exact sum or keep-last
  semantics, removes zero sums, and normalizes arbitrary COO order when
  constructing CSC storage. CSR-to-CSC transpose and column access now preserve
  exact coordinates and values.
- The newly added sparse modules are formatter- and warning-clean, and their
  former tautological CSC assertion is replaced by exact lookup and column
  contracts.

- Leto 0.37.0 follows merged default branches for Mnemosyne, Moirai, Hermes,
  Eunomia, and Themis. The lockfile is the sole reproducibility pin.

### Tests

- The reduced-precision array-scalar contract runs once for Eunomia `F16` and
  `Bf16`, asserting exact addition and multiplication values. Leto Ops also
  pins exact `Scalar::from_usize` values for both formats.

### Breaking

- Leto 0.39.0 removes raw `half::f16`/`half::bf16` implementations from
  `ScalarOperand`, `Scalar`, and `RealScalar`. Consumers migrate reduced
  precision storage and kernels to `eunomia::F16`/`eunomia::Bf16`.
- Leto 0.37.0 requires Rust 1.95 because Mnemosyne 0.5/Core 0.2 require it.
  Consumers must update their toolchain before resolving the provider graph.

### Added

- `leto` [minor]: `UnitQuaternion::try_from_rotation_columns` converts a
  finite, right-handed orthonormal world-space basis into a rotation after
  explicit caller-selected tolerance validation. `RotationBasisError` reports
  invalid tolerances, non-finite or non-unit axes, non-orthogonal pairs, and
  left-handed frames. This is the canonical Leto geometry boundary for Helios
  DICOM `ImageOrientationPatient` poses; it never silently projects an affine
  basis to a rotation.

- `leto-ops` [minor]: `matvec(a: &ArrayView<T,2>, x: &ArrayView<T,1>, out: &mut
  ArrayViewMut<T,1>)` — dense matrix–vector product with a C-contiguous
  `dot_slice` fast path and a stride-addressed fallback (so a transposed view
  `a.transpose([1,0])` yields `Aᵀx` without materialisation). Native-precision
  accumulation per the `Scalar` contract; verified by value-semantic tests in
  `tests/ops/matmul.rs` (contiguous, transposed-strided, shape-mismatch).

### Fixed

- `leto-ops` now consumes Themis's current optional `cache_levels` contract,
  retaining its documented fallback geometry when cache discovery is absent.

- `leto` [patch]: `FixedMatrix<f64, 3, 3>::symmetric_eigen` computed the
  depressed-cubic constant `q` with an inverted sign
  (`(2I₁³ − 9I₁I₂ + 27I₃)/27` instead of the correct
  `(−2I₁³ + 9I₁I₂ − 27I₃)/27` from substituting `λ = μ + I₁/3` into
  `λ³ − I₁λ² + I₂λ − I₃`). This flipped `cos_arg` and produced wrong eigenvalues
  for any matrix whose eigenvalues are not symmetric about their mean (`q ≠ 0`);
  the prior tests only exercised `q = 0` cases (which mask the sign) and the
  identity. Fixed and covered with a `q ≠ 0` regression test (distinct
  eigenvalues + isotropic degenerate double root). Unblocks
  `kwavers-medium::anisotropic::christoffel` isotropic phase/group-velocity and
  polarization tests.
- `leto` [patch]: `Layout::has_zero_stride_aliasing` flagged empty C/F-contiguous
  layouts (e.g. `shape=[8,0,8]`) as aliased, because `c_contiguous_strides`
  defensively collapses the leading stride to 0 when an interior axis has size 0,
  and the predicate only checked `dim > 1 && stride == 0` per axis without
  considering total element count. An empty layout has no addressable elements,
  so overlapping writes are impossible; the predicate now returns `false` when
  `size() == 0`. Unblocks `kwavers-boundary::cpml::update` no-op kernels on
  degenerate CPML slices where `per_dimension.y = 0` produces an empty `psi_p_y`
  buffer. Covered with regression tests for the empty C/F-contiguous case plus
  positive and negative broadcast controls.

### Changed

- `leto` [patch]: replaced the ambiguous inherent
  `Array::<T, VecStorage<T>, 1>::from_iter` constructor with a standard
  `FromIterator<T>` implementation, so `(iter).collect::<Array1<_>>()` is the
  single iterator-construction surface.
- `leto-ops` [major]: rebased `Scalar` on `eunomia::NumericElement` and
  `RealScalar` on `eunomia::FloatElement`. Eunomia now owns numeric constants,
  primitive arithmetic/bit contracts, finite predicates, and real
  transcendental functions; Leto keeps only its operation-local slice/SIMD
  kernel hooks plus `Scalar::from_usize`. `isize` and `usize` scalar impls remain
  available through Eunomia's platform-sized `NumericElement` impls, not through
  Leto-local compatibility code. **Breaking**: downstream UFCS calls to
  removed Leto-owned associated items such as `<T as leto_ops::Scalar>::ZERO`,
  `<T as leto_ops::Scalar>::ONE`, or
  `<T as leto_ops::RealScalar>::from_f64` must use
  `eunomia::NumericElement` / `eunomia::FloatElement` directly. Leto does not
  provide compatibility aliases or forwarding shims. Verified with
  `leto-ops` check, fmt, clippy, and 271-test all-features nextest package
  gates.
- `leto-ops` [minor]: removed the `simd` cargo feature; `hermes-simd` is now an
  unconditional dependency. SIMD is not a build-time toggle — Hermes already
  runtime-dispatches AVX-512/AVX2/NEON with a scalar fallback (CPUID), so it is
  the automated-SIMD layer and is always compiled in. `f32`/`f64` slice ops
  always route through Hermes; F16 and Bf16 now do as well, and the per-method
  scalar loop remains only as the fallback for Hermes-uncovered types. The dead
  `impl_simd_ops_fallback!` "simd disabled" stub is deleted. **Breaking** for
  anyone selecting `--features simd` / `--no-default-features` expecting the flag;
  default builds are unaffected (it was a default feature).

### Fixed

- `leto-python` [patch]: marked the PyO3 extension library as not
  rustdoc-documented (`doc = false`). The crate still builds as `cdylib`/`rlib`
  and remains covered by clippy and nextest, while full workspace docs no
  longer hit the `numpy 0.23.0` rustdoc ICE from NumPy's intra-doc links.
- `leto` [patch]: replaced the const-rank `Layout<N>` Serde derive with a
  manual implementation that serializes shape/stride slices and validates rank
  on deserialization. This closes the Kwavers consumer build gap for ranks
  above Serde's fixed-array implementations without adding a downstream
  wrapper.

### Added

- `leto` [patch]: added `Array::exact_chunks` and
  `ArrayView::exact_chunks`, yielding non-overlapping zero-copy block views of
  a fixed chunk shape while skipping per-axis remainders. The iterator is
  double-ended, exact-size, preserves parent strides for transposed/sliced
  inputs, and rejects zero chunk extents.
- `leto` [patch]: added ndarray-style owned-array accessors and constructors:
  `len`, `is_empty`, `as_ptr`, `iter_mut`, `index_axis`, `index_axis_mut`,
  `Array2::eye`, `Array2::from_fn`, and complex `Array2::adjoint`, with
  value-semantic constructor and doctest coverage.
- `leto` [patch]: added `Array::axis_chunks_iter` and
  `ArrayView::axis_chunks_iter`, yielding non-overlapping zero-copy chunks along
  one axis, including the final remainder chunk. The iterator is double-ended,
  exact-size, preserves parent strides, and rejects invalid axes or zero chunk
  lengths.
- `leto` [patch]: added `Array::indexed_iter_mut` and
  `ArrayViewMut::indexed_iter_mut`, yielding logical row-major
  `([usize; N], &mut T)` pairs with double-ended iteration and alias rejection
  for layouts whose logical offsets are not provably disjoint.
- `leto-ops` [patch]: added CSR utility methods on `CsrMatrix` for diagonal
  extraction, scalar/value scaling, row scaling, column scaling, Frobenius
  norm, strict diagonal dominance, and a diagonal-dominance condition estimate.
  CFDrs consumes these to remove downstream sparse-extension CSR traversal
  loops while its public sparse storage boundary migrates separately.
- `leto-ops` [patch]: added `CsrMatrix::transpose()` for sorted CSR
  transposition without dense materialization. CFDrs AMG uses this provider
  contract to construct restriction operators (`R = P^T`) without
  `nalgebra_sparse::transpose_as_csc`.
- `leto-ops` [patch]: added `spgemm`, a CSR×CSR sparse matrix product with
  sorted output rows and exact-zero cancellation removal, plus `CsrRow::nnz`.
  CFDrs AMG can use this provider contract to replace `nalgebra_sparse`
  Galerkin products without a downstream sparse multiply.
- `leto` [patch]: added `FixedMatrix<T, 3, 3> * geometry::Vector3<T>` so
  consumers can replace nalgebra fixed matrix/vector transforms with
  Leto-owned fixed geometry. CFDrs uses this for
  `cfd-core::geometry::mesh::MeshOperations::rotate`.
- `leto` [patch]: added `geometry::Point1<T>` plus conditional `Eq` derives for
  fixed geometry values, and wired Leto `std`/`alloc` features through to
  serde. CFDrs uses this provider contract to migrate
  `cfd-core::geometry::shapes::Domain` and the dependent boundary/domain
  contract from nalgebra point/vector/scalar types to Leto/Eunomia.
- `leto` [patch]: added serde support for owned arrays/storage
  (`Array<T, S, N>`, `VecStorage<T>`, and `Layout<N>`). `Array`
  deserialization validates decoded layout/storage bounds through `Array::new`.
  CFDrs uses this provider contract to replace serialized nalgebra `DVector`
  state with `leto::Array1` without adding a downstream wrapper.
- `leto` [patch]: added `geometry::Vector2<T>` plus generic fixed-vector
  `norm_squared`, `norm`, `try_normalize`, and `normalize` methods. CFDrs FVM
  uses this provider contract to replace nalgebra `Vector2` face geometry and
  velocity-field storage.
- `leto` [patch]: added Serde derives for fixed geometry value types
  (`Point2`, `Point3`, `Vector3`, `UnitVector3`, and `Isometry3`). CFDrs uses
  this provider contract to replace serialized nalgebra `Vector3` velocity
  storage without adding a downstream compatibility wrapper.
- `leto-ops` [patch]: added named special-function unary markers
  `ErfOp`, `ErfcOp`, and `LgammaOp` over the Eunomia-backed `RealScalar`
  surface. These provide the provider-side elementwise lane consumed by Coeus
  for exact GELU and `torch.special`-style parity surfaces.
- `leto-ops` [patch]: added `zip3_mut_with`, a mutable zip traversal over one
  output view and three read-only input views. The Kwavers FWI pressure
  second-derivative stencil uses this provider API to replace
  `ndarray::Zip::from(out).and(a).and(b).and(c)` without a downstream adapter.
- `leto-ops` [patch]: added `zip_fold`, a two-read-view reduction traversal.
  Kwavers FWI uses it for relative model-change accumulation instead of adding
  a downstream ndarray-to-Leto helper.
- `leto-ops` [patch]: added `zip5_mut_with` and `indexed_zip4_mut_with`.
  Kwavers FWI uses these provider APIs for self-adjoint reconstructed and
  stored-history imaging-condition zips instead of keeping local ndarray
  traversal code.
- `leto-ops` [patch]: added `indexed_map_inplace`, a one-view indexed mutable
  traversal. Kwavers FWI uses it for the self-adjoint sponge builder, closing
  the last FWI time-domain `ndarray::Zip` call site without a downstream helper.
- `leto-ops` [patch]: added checked all-elements extrema reductions
  `min`/`max` through the shared reduction marker path. Kwavers FWI uses them
  for model-range reductions instead of adding a downstream ndarray-to-Leto
  helper.
- `leto-ops` [patch]: added `indexed_fold`, a one-view indexed reduction
  traversal. Kwavers FWI uses it for adjoint-gradient peak logging instead of
  keeping an `indexed_iter().fold` ndarray reduction after provider-owned
  gradient construction.
- `leto-ops` [patch]: added `indexed_map4_inplace`, a four-mutable-output
  indexed traversal. Kwavers MOFI uses it to fill rigid transform model and
  parameter-Jacobian buffers in one provider-owned pass instead of keeping a
  downstream coordinate loop.
- `leto-ops` [patch]: added `indexed_fold_fortran`, a one-view indexed
  reduction in logical Fortran/column-major order. Kwavers FWI uses it for
  recorder/source voxel-list construction where the row order is part of the
  numerical contract.
- `leto-ops` [patch]: added `coordinate_map_inplace`, a sparse logical
  coordinate mutable traversal. Kwavers self-adjoint FWI uses it for source
  injection instead of keeping downstream coordinate loops.
- `leto-ops` [patch]: added `CoordinateMapPlan`, `coordinate_map_plan`, and
  `coordinate_map_plan_inplace` for repeated sparse-coordinate mutation against
  a prevalidated view layout. The provider surface is verified with
  repeated-coordinate and layout-mismatch value tests; Kwavers remains on direct
  `coordinate_map_inplace` until planned consumption profiles below the 30 s
  focused-test budget.
- `leto` [minor]: added the Gaia/Kwavers-driven fixed-vector, fixed-matrix, and
  small geometry surface (`Point3`, `Vector3`, `UnitVector3`, `Isometry3`) so
  Atlas consumers can replace local nalgebra geometry edges through the provider
  crate instead of downstream helpers.
- `leto` [patch]: added rank-1 `Array1` indexing by `usize` and owned-array
  `PartialEq`/`Eq` value semantics. Kwavers CPML profile storage uses this
  provider contract to replace ndarray `Array1` without a downstream helper.
- `leto` [patch]: added `FixedMatrix<T, 3, 3>::try_inverse(min_abs_det)` for
  Gaia/Kwavers FEM tetrahedral Jacobian inversion. The inverse rejects non-finite
  or near-singular determinants and is covered by identity reconstruction and
  singular-matrix value tests.
- `leto` [minor]: added owned-array migration conveniences used by current Atlas
  consumers: mutable contiguous slice access, memory-order mutable slice access,
  `mapv`, `zip_map`, `fill`, `assign`, and `[usize; N]` indexing.
- `leto` [minor]: offset-independent dense-stride predicates `Layout::is_f_dense`
  and `is_c_dense`/`is_f_dense` on `ArrayView`/`ArrayViewMut` (the offset-free
  halves of `is_c_contiguous`/`is_f_contiguous`). They let kernels that address
  operands through the layout's own `offset` route a dense-but-offset sub-view
  (a batched/sliced block) without pinning `offset == 0`.

### Changed

- `leto-ops` [patch]: `matmul`/`matmul_accumulate`/`route_matmul` now select the
  in-place fast paths on the offset-independent `is_c_dense`/`is_f_dense`
  predicates instead of `is_c_contiguous`/`is_f_contiguous`. A dense output (or
  operand) at a non-zero offset — every batch `b > 0` of a contiguous
  `batched_matmul`, and any matmul into a sliced sub-array — previously fell to
  the allocating fallback (a per-call scratch `[M,N]` array, an operand
  `to_contiguous` copy, and a copy-back), bypassing the dot/cc/outer/row-blocked
  kernels entirely. Those kernels already address through the layout offset, so
  the views now route in place: no per-batch heap allocation, no copy-back, and
  the tuned kernels run. Offset-0 contiguous inputs (the benchmarked case) take
  the identical branch as before — `is_c_dense == is_c_contiguous` at offset 0 —
  so the change is allocation/contention reduction for offset views with no
  codegen change on the existing hot paths.
- `leto-ops` [patch]: `batched_matmul`'s parallel path no longer acquires a
  `Mutex` on every batch index. The per-batch early-out now reads a relaxed
  `AtomicBool`; the mutex (recording the first error) is taken only on the
  pre-validated, effectively-unreachable failure path, removing a serialization
  point from the parallel dispatch loop.
- `leto-ops` [minor]: added a narrow CPU CSR matrix representation, SpMV, and
  SpMM kernels (`CsrMatrix`, `spmv`, `spmv_into`, `spmm`, `spmm_into`) for sparse parity. CSR compression
  scans strided dense views without materializing a dense copy; SpMV borrows
  contiguous vectors zero-copy, SpMM borrows contiguous dense RHS matrices
  zero-copy, and both materialize only non-contiguous RHS views.
  Raw CSR construction validates row pointers, column bounds, and strictly
  increasing per-row column indices.
- `leto-ops` [patch]: confined the eigenvalues-only Francis apply to the active
  window `[lo, hi]` (left columns clipped to `≤ hi`, right rows to `≥ lo`). The
  skipped entries are strictly upper-triangular, lie off every diagonal block, and
  never feed back into a shift, the bulge band, or a future active block (`hi`
  only decreases; `lo` is monotone non-decreasing for fixed `hi` via exact-zero
  deflation), so the spectrum is bitwise identical to the unconfined sweep. The
  Schur (`ACCUMULATE_Q = true`) path keeps the full-matrix sweep since `T` is an
  output; the const generic resolves the branch at monomorphization. 64×64 `eig`
  1.69 ms → 1.50 ms. The within-block `[k, k+len]` narrowing (further perf, but
  perturbs ill-conditioned near-zero eigenvalues) remains gated on balancing.
- `leto-ops` [patch]: applied the same LU triangular-solve fix to Cholesky
  (`cholesky::solve_in_place`) — it had the identical `O(n³)`-under-`inv`
  bounds-checked `Array2::get` defect. Forward sweep now reduces over a contiguous
  row via SIMD `dot_slice`; backward (strided column) is direct-indexed scalar.
  `cholesky_solve`/`inv`/`det` speed up.
- `leto-ops` [patch]: replaced the bounds-checked logical `Array2::get([r,c])` in
  the LU triangular solve (`solve_in_place`) with the row-major contiguous slice and
  a SIMD `Scalar::dot_slice` reduction. `inv()` invokes the solve `n` times, so the
  `O(n³)` checked gets dominated every LU solve/inverse/determinant. 64² `matexp`
  (whose Padé denominator is inverted via LU) 2.14 → 0.39 ms (~5.7× → ~1.15× of
  nalgebra); all LU-backed solves speed up correspondingly.
- `leto-ops` [patch]: restricted the eigenvalues-only Francis apply to the LAPACK
  `dlahqr` WANTT=false window (left columns `[k, hi]`, right rows `[lo, k+len]`,
  explicit bulge zeroing) — ~half the apply work, cutting the dominant scalar
  right-apply to the bulge neighbourhood. 64² `eig` reaches **1.16× of nalgebra**
  (from ~4.6×; clean A/B 2.69 → 0.69 ms). Backward-stable; admissible since the
  eigenvalue battery's tolerance is now the derived `8·√(ε‖A‖)` (it diverges from
  the reference by `√(ε‖A‖)` only on a defective eigenvalue). Schur path unchanged.
- `leto-ops` [patch]: made the full-SVD bidiagonal-QR `U`/`V` accumulation
  contiguous by holding the factors transposed (`Uᵀ`/`Vᵀ`), so each Givens rotation
  mixes two contiguous rows instead of striding two columns of the row-major
  factors — bitwise-identical result, cache-friendly and auto-vectorized. 256²
  full SVD 164 → 34.7 ms (4.7×, faster than nalgebra); 64² 1.31 → 0.60 ms. The
  singular-values-only path is unchanged. (ADR 0010 Phase 3, SVD.)
- `leto-ops` [patch]: SIMD-vectorized the shared Householder apply and the Francis
  left-apply via `Scalar::axpy_slice` (the SSOT path used by LU/QR/matmul),
  replacing hand loops that relied on auto-vectorization. The contiguous inner
  sweeps are bitwise-identical to the scalar form (hermes `axpy` performs no FMA
  contraction); the Francis left-apply uses a run-owned reused scratch buffer
  (allocation-free) and a `SPAN_SIMD_MIN = 32` threshold so narrow spans stay
  scalar. Accelerates the bidiagonalization (SVD) and Hessenberg + Francis (eig):
  64×64 `svd` 759 → 417 µs (4.1× → 3.4× vs nalgebra), `singular_values` 275 →
  133 µs (3.8× → 2.3×), `eig` 1.50 ms → 1.11 ms (5.9× → 4.4×); 32×32 `eig` 284 →
  242 µs.
- `leto-ops` [patch]: corrected the non-symmetric eigenvalue battery's match
  tolerance from a fixed `1e-7` absolute to the derived backward-error bound
  `8·√(ε‖A‖)`. Machine-checked wrong-bound fix: the 16×16 fixture is singular with
  nullity 3 (`det ≈ −8.7e-30`), so its zero eigenvalue is defective and perturbs
  as `√(ε‖A‖) = 1.54e-7 > 1e-7`; two backward-stable solvers (leto, nalgebra) are
  only guaranteed to agree to that scale. The old bound brittlely pinned leto to
  nalgebra's exact rounding path. Exact / symmetric (perfectly-conditioned) cases
  keep the tight `1e-7` bound.
- `leto-ops` [minor]: added the compact-WY block Householder reflector
  (`linalg/reflector_block`, ADR 0010 Phase 1) — `Q = I − V T Vᵀ` (Schreiber–Van
  Loan, theorem + proof) applying `r` aggregated reflectors to a trailing block as
  three `tiled_gemm` (BLAS-3) products. First consumer: panel-blocked
  `qr_decompose` (`dgeqrf` structure), gated on `BLOCK_MIN_ROWS = 256` (measured
  crossover ≈ 200) so matrices below it run the exact unblocked sweep (64² QR
  unchanged) and large matrices win (256² QR 1.51 → 1.29 ms). Verified by the
  isolated block-apply differential (vs `r` sequential applies, `O(r·ε‖C‖)`) and a
  256² known-`x` solve. Establishes the seam for the eig/SVD Phase 2–3 consumers.
- `leto-ops` [patch]: optimized trace, Kronecker product, and keep-dim axis
  reductions over strided views by replacing repeated checked logical indexing in
  hot loops with validated stride walks. Added negative-stride regression tests
  for trace, Kronecker, and axis reductions so reverse views remain covered.

### Fixed

- `leto-ops` [patch]: synchronized the trace/rank/Kronecker public surface by
  re-exporting the new kernels and fluent traits through `leto_ops::application`,
  adding free-function doctests, and extending the properties differential tests
  to cover `rank_with_tolerance`, exact non-square trace errors, and
  crate-root-vs-application export parity.
- `leto-ops` [patch]: eliminated an aliasing-UB hazard in `batched_matmul`'s
  parallel path. Each batch task materialized `from_raw_parts_mut(out_ptr,
  out_len)` over the **full** output buffer and wrote only its batch sub-region;
  the writes were physically disjoint, but holding N concurrent `&mut [T]` over
  the same range is undefined behavior under Stacked/Tree Borrows regardless.
  Each task now borrows only its batch's physical span (`min_max_offsets`) with a
  rebased offset, so concurrent `&mut` slices never overlap. A disjointness guard
  (`batch_stride ≥ per-matrix span`) routes the rare interleaved-batch output —
  where bounding spans would overlap — to the unconditionally-sound sequential
  loop. Per-row/per-block kernels were already disjoint and are unchanged. New
  tests cover the interleaved-output fallback (vs C-contiguous reference) and the
  empty-output boundary; 407 workspace tests pass.
- `leto-ops` [patch]: `Scalar::tiled_gemm` now defaults to the scalar GEMM
  fallback, with SIMD dispatch provided only by concrete scalar impls whose
  `SimdStrategy: SimdOperations<T>` implementation exists. This preserves the
  SIMD path for supported real/half scalars while allowing generic integer
  `Scalar` call sites to compile through the fallback path.

### Validation

- `rustup run nightly cargo fmt --check`
- `rustup run nightly cargo fmt -p leto --check`
- `rustup run nightly cargo fmt -p leto-ops --check`
- `rustup run nightly cargo nextest run -p leto-ops --test ops_tests sparse --status-level fail` (18 tests)
- `rustup run nightly cargo nextest run -p leto-ops --test ops_tests structure --status-level fail` (36 tests)
- `rustup run nightly cargo nextest run -p leto-ops --test ops_tests elementwise --status-level fail` (18 tests)
- `rustup run nightly cargo nextest run -p leto-ops --test ops_tests properties --status-level fail` (11 tests)
- `rustup run nightly cargo nextest run -p leto-ops --all-features --status-level fail` (271 tests)
- `rustup run nightly cargo clippy -p leto-ops --all-targets --all-features -- -D warnings`
- `RUSTDOCFLAGS="-D warnings" rustup run nightly cargo doc -p leto-ops --all-features --no-deps`
- `rustup run nightly cargo nextest run -p leto serde indexing array_api --status-level fail` (18 tests)
- `rustup run nightly cargo nextest run -p leto geometry --status-level fail` (19 tests)
- `rustup run nightly cargo nextest run -p leto --all-features --status-level fail` (199 tests)
- `rustup run nightly cargo clippy -p leto --all-targets --all-features -- -D warnings`
- `RUSTDOCFLAGS="-D warnings" rustup run nightly cargo doc -p leto --all-features --no-deps`
- `rustup run nightly cargo clippy -p leto-python --all-targets --all-features -- -D warnings`
- `rustup run nightly cargo nextest run -p leto-python --all-features --status-level fail` (21 tests)
- `RUSTDOCFLAGS="-D warnings" rustup run nightly cargo doc --workspace --all-features --no-deps`
- `cargo bench -p leto-ops --bench kernels reductions/sum_reverse_last_axis_256x256 -- --warm-up-time 1 --measurement-time 2 --sample-size 10`
  reported 5.3588 µs median, −11.742%.

## [0.35.1] - 2026-06-16

### Changed

- `matexp` evaluates the degree-6 Padé approximant via the **even/odd split**
  (Paterson–Stockmeyer factoring): `N(B) = U + B·V`, `D(B) = U − B·V` with
  `U = Σ_{j even} c_j Bʲ`, `V = Σ_{j odd} c_j B^{j−1}`. This computes the even
  powers `B², B⁴, B⁶` and one product `B·V` — **4 matmuls instead of 6** for the
  Padé numerator/denominator (a 33% reduction on that step). Documents the
  even/odd identity; a compile-time assert ties the unrolling to `q = 6`. Added a
  shared `sub` dense helper.
  Evidence: op-count reduction (provable, 6→4) plus the unchanged matexp test
  battery (zero/diagonal/nilpotent/skew→rotation + nalgebra differential).
  Wall-clock benefit at the benched sizes (32–64, small norm ⇒ `s = 0`) is within
  criterion noise — there the LU inverse and remaining products dominate — and
  grows with `n` and when scaling (`s > 0`) increases the product count.

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo test -p leto-ops --test ops_tests` (186 tests; matexp 7)

## [0.35.0] - 2026-06-16

### Added

- Full thin SVD via implicit-shift bidiagonal QR with `U`/`V` accumulation
  (`svd_via_bidiagonal`, Golub–Reinsch) in `svd/bidiagonal_qr.rs`. The bidiagonal
  QR is const-generic over vector accumulation (`VEC`): the values-only path
  (`singular_values`) DCE's the `U`/`V` Givens rotations (zero cost), while the
  full path accumulates them into the bidiagonalization's orthogonal factors.
  Wide input is handled by `σ(A)=σ(Aᵀ)` with `U`/`V` swapped; pivots are
  sign-normalized to `σ ≥ 0` and sorted descending (carrying the `U`/`V` columns).
  Verified by reconstruction `A = U Σ Vᵀ`, orthonormal `U`/`V` columns,
  descending non-negative σ, and σ-match vs nalgebra across tall/square/wide
  shapes.

### Changed

- `svd_decompose` (default thin SVD) now routes to the bidiagonal-QR path,
  superseding the Gram-matrix implementation (deleted `svd/gram.rs` and the dead
  `singular_value_or_zero` helper — SSOT). The full-rank-rejection contract is
  preserved. **Performance** (criterion median, AVX2 Win11 x86_64): full SVD
  32×32 ~292 µs → 103.6 µs (gap vs nalgebra 10.6× → 3.5×); 64×64 ~3.1 ms →
  758.8 µs (18× → 4.1×). Values-only `singular_values` now skips factor
  accumulation through the same const-generic kernel: 57.1 µs (32×32) and
  275.0 µs (64×64), reducing local median time by 25.5% and 39.5%. The path is
  also more accurate than the former Gram route (`κ(A)` not `κ(A)²`). The
  rank-revealing one-sided Jacobi (`svd_rank_revealing`) is retained for
  rank-deficient / maximal-accuracy needs.

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo nextest run --workspace --all-features` (384 tests)
- `cargo test --doc --workspace --all-features` (5 doctests)
- `cargo doc -p leto -p leto-ops --all-features --no-deps` (warning-clean)
- `cargo doc --workspace --all-features --no-deps` remains blocked by the tracked
  rustdoc ICE in `numpy 0.23.0` while documenting `leto-python`.
- `cargo bench -p leto-ops --bench kernels -- decomposition_compare/svd`
- `cargo bench -p leto-ops --bench kernels -- decomposition_compare/singular_values`

## [0.34.3] - 2026-06-16

### Changed

- `singular_values` now uses an **implicit-shift bidiagonal QR** (Golub–Kahan)
  in a new `svd/bidiagonal_qr.rs` leaf, replacing the Gram-matrix path. It
  bidiagonalizes (reused, SSOT) then drives the bidiagonal to diagonal via shifted
  Givens sweeps **without forming `AᵀA`** — keeping conditioning at `κ(A)` instead
  of `κ(A)²`, so small singular values retain accuracy the Gram path loses
  (verified: `diag(1, 1e-6)` resolved to 1e-15, where `AᵀA` loses ~6 digits).
  Documents the σ-preservation theorem. The dead Gram `singular_values` is
  removed (one implementation, SSOT). Verified by a 21-matrix nalgebra
  differential battery (shapes/conditionings), closed-form, rank-deficient, and
  wide-dynamic-range cases. The follow-on 0.35.0 values-only specialization keeps
  the same bidiagonal QR oracle while avoiding `U`/`V` factor accumulation.

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo test -p leto-ops --test ops_tests` (185 tests; svd 13 incl. battery)
- `cargo bench -p leto-ops --bench kernels -- decomposition_compare/singular_values`

## [0.34.2] - 2026-06-16

### Changed

- Performance: `eigenvalues` now uses a **no-Q Francis path**. The Francis
  double-shift iteration (`schur::francis::run`) is const-generic over
  `ACCUMULATE_Q`; eigenvalues-only runs it with `false`, so the Schur-vector
  similarity update (`apply_right(z, …)`, the dominant per-reflector cost) is
  dead-code-eliminated at monomorphization (zero cost), and standardization is
  skipped (2×2-block eigenvalues come from the quadratic regardless). Block
  eigenvalue extraction is factored into one `eigenvalues_from_quasi_triangular`
  helper shared by `RealSchur::eigenvalues` and the no-Q path (SSOT). Cumulative
  with 0.34.1: 32×32 ~992 µs → 397.0 µs (≈2.5×), 64×64 ~4.8 ms → 2.52 ms
  (≈1.9×).
  Contract unchanged (eigenvalues 8 + schur 7 tests green vs nalgebra + known
  spectra). Residual gap vs nalgebra (~5.8–7.4×) is the scalar reflector application
  (vectorization is the next lever, deferred).

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo test -p leto-ops --test ops_tests` (183 tests)
- `cargo bench -p leto-ops --bench kernels -- decomposition_compare/eig`

## [0.34.1] - 2026-06-15

### Changed

- Performance: consolidated `eigenvalues` onto the real Schur (Francis
  double-shift) iteration — `eigenvalues = schur().eigenvalues()` — and **removed
  the complex single-shift QR** (`eigenvalues/{complex,qr}.rs` and the internal
  `Cplx` type). The crate now has a single non-symmetric QR iteration (SSOT),
  staying in real arithmetic (no per-element `Complex` cost) and sharing the
  Hessenberg reduction, double-shift step, and block eigenvalue extraction with
  the Schur-vector path. Measured 32×32: ~992 µs → ~581 µs (≈1.7× faster).
  Output contract unchanged (verified by the existing eigenvalues battery vs
  nalgebra + known spectra, and the schur tests).

### Added

- `decomposition_compare` criterion benchmark group: leto-vs-nalgebra baselines
  across LU/QR/Cholesky/SVD/eigenvalues/matexp/matpow (gap-analysis foundation;
  see `gap_audit.md` "Performance gap analysis"). Largest gaps are SVD (~10–18×,
  one-sided Jacobi) and eigenvalues; matmul (~2×) is smaller than expected.

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo test -p leto-ops --test ops_tests` (183 tests; eigenvalues 8 + schur 7
  green after consolidation)
- `cargo bench -p leto-ops --bench kernels -- decomposition_compare` (baselines
  recorded)

## [0.34.0] - 2026-06-15

### Added

- PyO3 runtime-rank interop (`leto_python.sum_dyn`): accepts an **arbitrary-rank**
  numpy array and reduces it, realizing the ADR 0007 boundary pattern at the
  binding edge. The numpy buffer is carried as a **zero-copy** `ArrayD` borrowing
  it through `SliceStorage`, then recovered to a const-rank `Array` via
  `into_dimensionality::<N>()` (bounded `match` on `ndim()`, ranks 1–6), at which
  point the existing rank-generic `sum` kernel runs with no per-rank binding code
  (SSOT). Releases the GIL around compute (`allow_threads`) and rejects
  non-C-contiguous input. This removes the prior compile-time-rank-2 constraint at
  the numpy boundary. Verified by embedded-CPython integration tests across ranks
  1/2/3 and non-contiguous rejection (binding-layer convention; 7 leto-python
  tests total).

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo test -p leto-python` (7 tests; real numpy arrays through the
  `#[pyfunction]` entry points via embedded CPython 3.13)

## [0.33.0] - 2026-06-15

### Added

- Stack-allocated array storage `StackStorage<T, const CAP>` (inline `[T; CAP]`,
  no heap; `no_std`-friendly; `Copy` when `T: Copy`) plus `Array::from_stack` /
  `from_stack_elem` constructors. Because every array operation is generic over
  the `Storage` trait (DIP), a stack-backed array inherits the **entire**
  operation surface — reductions, arithmetic, iteration, slicing, transpose, the
  LA kernels via views — with **no** duplicated kernels (SSOT). This is the
  allocation-free part of the nalgebra small-fixed-matrix surface (ADR 0008).
  Verified: construction, `CAP == ∏shape` validation, `from_stack_elem` fill,
  reductions (`sum`/`mean`/`var`), iteration, transpose, and `Copy`/heap-free
  clone on stack-backed arrays (6 tests).

### Changed

- ADR 0008 resolves the parity matrix's two `Excluded?` rows: stack allocation
  is delivered (above); compile-time fixed *shape* (type-level dims) is
  Excluded(architecture) — leto encodes const rank with runtime dims (ADR 0002);
  geometry (Rotation/Isometry/Quaternion/Perspective) is Excluded(bounded-
  context) — spatial transforms belong to a downstream domain crate, not the
  array substrate.

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo test -p leto --test core_tests stack_storage --all-features` (6 tests)

## [0.32.0] - 2026-06-15

### Added

- Real Schur decomposition `A = Q T Qᵀ` (`schur`, `RealSchur`,
  `MatrixDecompose::schur`) in a new `linalg/schur/{mod,francis,standardize}.rs`
  leaf hierarchy (nalgebra `Schur` parity). Unlike the existing `eigenvalues`
  (complex spectrum only), this returns the Schur **vectors**: the orthogonal
  `Q` and the real quasi-upper-triangular `T` (1×1 blocks for real eigenvalues,
  2×2 blocks for complex-conjugate pairs). Stays in real arithmetic via the
  Francis double-shift implicit QR — reduce to Hessenberg (reused, SSOT), chase
  the bulge with shared Householder reflectors (SSOT), deflate 1×1/2×2 blocks
  (precision-exact `d + |sub| == d` test), then split real 2×2 blocks. Documents
  the real-Schur theorem and the algorithmic proof (implicit-Q). Exposes
  `q`/`t`/`eigenvalues` plus the fluent method. Verified by the exact
  reconstruction `A = Q T Qᵀ`, `Q` orthogonality, quasi-triangular structure
  (2×2 only for complex pairs), and spectrum agreement with both the
  `eigenvalues` kernel and nalgebra across real/complex spectra (7 tests).
  Generic over `RealScalar`, native precision.

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo test -p leto-ops --test ops_tests` (183 tests: 176 + 7 schur)
- `cargo doc -p leto-ops --no-deps --all-features` (warning-clean)

## [0.31.0] - 2026-06-15

### Added

- Symmetric-indefinite Bunch–Kaufman `P A Pᵀ = L D Lᵀ` factorization with partial
  pivoting (`bunch_kaufman`, `BunchKaufmanDecomposition`,
  `MatrixDecompose::bunch_kaufman`) in a new `linalg/bunch_kaufman/{mod,decompose,
  solve}.rs` leaf hierarchy. The stable, fully general counterpart of the
  unpivoted `udu`: selects 1×1 / 2×2 pivot blocks via the α=(1+√17)/8 growth
  test, so it succeeds on indefinite matrices with zero diagonals (e.g.
  `[[0,1],[1,0]]`) where unpivoted UDU fails. Documents the constructive
  factorization theorem with proof and the determinant/solve corollaries.
  Exposes `l`, `d`, `permutation`, `is_two_by_two`, `det`, `solve`, `inv`, plus
  the fluent method. Verified by the **exact reconstruction identity**
  `P A Pᵀ = L D Lᵀ` (machine precision, definite and indefinite), determinant
  and solve/inverse differentials against the LU kernel, the zero-diagonal
  2×2-pivot case, the 1×1 symmetric-interchange case, and
  non-square/nonsymmetric/non-finite rejection (8 tests).
  Generic over `RealScalar`, native precision.

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo nextest run --workspace --all-features` (353 tests)
- `cargo test -p leto-ops --test ops_tests` (176 tests: 168 + 8 bunch_kaufman)
- `cargo doc -p leto-ops --no-deps --all-features` (warning-clean)

## [0.30.0] - 2026-06-15

### Added

- Matrix functions (`matpow`, `matexp`, `MatrixFunction` trait) in a new
  `linalg/matrix_function/` leaf hierarchy (nalgebra `pow`/`exp` parity):
  - `matpow(A, k)` — integer power `Aᵏ` by exponentiation-by-squaring (`Θ(log k)`
    matmuls), generic over `Scalar` so it is **exact for integer matrices**;
    documents the binary-decomposition theorem with proof.
  - `matexp(A)` — exponential `e^A` by scaling-and-squaring with a diagonal
    Padé(6) approximant; documents the scaling-and-squaring identity, Padé
    construction, and empirical/differential evidence tier.
  Both reuse the caller-owned `matmul` and the partial-pivot LU inverse (SSOT —
  no new contraction or solve path); shared dense helpers live in
  `matrix_function/dense.rs`. Also exposed as fluent methods (`a.matpow(k)`,
  `a.matexp()`) via the `MatrixFunction` trait (blanket impl over `AsMatrixView`,
  zero-cost delegation). Verified by closed-form oracles (zero→I, diagonal,
  nilpotent `I+N`, skew-symmetric→rotation) and nalgebra `exp`/`pow`
  differentials, plus non-square/non-finite rejection (12 tests).

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo nextest run --workspace --all-features` (345 tests)
- `cargo test -p leto-ops --test ops_tests` (168 tests: 156 + 12 matrix_function)
- `cargo doc -p leto-ops --no-deps --all-features` (warning-clean)
- `cargo bench -p leto-ops --bench kernels oracle_compare/sum_reverse_leto_256x256 -- --warm-up-time 2 --measurement-time 10 --sample-size 20`
  repeated after short-run noise; longer run showed improvement (`5.4561..6.1533
  us`, -17.069% median).

## [0.29.0] - 2026-06-15

### Added

- Runtime-rank (`IxDyn`) support via a boundary carrier + zero-copy rank bridge
  (ADR 0007), in new `domain/dynamic/` and `application/dynamic/` leaf
  hierarchies:
  - `LayoutDyn` — a `Box<[_]>`-backed strided layout whose rank is a runtime
    value, sharing all offset/size/validation arithmetic with `Layout<N>`.
  - `ArrayD<T, S>` — a runtime-rank array carrier: construct (`from_shape_vec`,
    `zeros`), inspect (`ndim`/`shape`/`strides`/`size`), index (`get(&[usize])`),
    reshape (`into_shape`), and materialize (`to_vec`).
  - Zero-copy bridge: `Array<T,S,N>::into_dyn()` and
    `ArrayD::into_dimensionality::<N>()` move the storage unchanged and translate
    only the `O(ndim)` shape/stride scalars (allocation-free theorem in the ADR),
    so all compute reuses the existing const-rank kernels (SSOT — no dynamic
    kernel duplication). Runtime-rank workflows dispatch via a bounded `match`
    on `ndim()`.
  Verified: construction/inspection/indexing, runtime-rank-as-value, arity/range
  rejection, `to_vec` row-major (incl. strided), zero-copy `into_shape`, strided
  `LayoutDyn` offsets, bridge round-trip, rank-mismatch rejection, compute via
  recovery, and the dynamic-dispatch pattern (12 tests).

### Changed

- Extracted the strided-layout arithmetic into slice-based SSOT kernels
  (`domain/layout/kernels.rs`: `shape_size`, `min_max_offsets`,
  `physical_offset`, `validate_storage`, `c_contiguous_strides`,
  `fill_index_from_flat`); `Layout<N>` and the new `LayoutDyn` both delegate, so
  the dynamic layout reuses — rather than duplicates — the offset logic.
  Behavior-preserving (existing suite unchanged).

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo nextest run --workspace --all-features` (333 tests)
- `cargo test -p leto --test core_tests dynamic --all-features` (12 tests)
- `cargo test -p leto --test core_tests layout --all-features` (11 filtered tests)
- `cargo test -p leto-ops --test ops_tests --all-features` (156 tests)
- `cargo test --doc --workspace --all-features` (5 doctests)
- `cargo doc -p leto -p leto-ops --all-features --no-deps` (warning-clean)
- `git diff --check`

## [0.28.0] - 2026-06-15

### Added

- Zero-copy lane iteration (`Array::lanes`/`lanes_mut`, `ArrayView::lanes`/`ArrayViewMut::lanes_mut` → `Lanes`/`LanesMut`) in a new `application/iter/lanes.rs` leaf (ndarray `lanes`/`lanes_mut` parity). Yields 1-D lane views of shape `[shape[axis]]` along `axis` for each complement axis coordinate. Zero-copy implementation reuses the parent strides and offsets. Mut iteration enforces non-aliasing layout to safely yield disjoint mutable views. Documents the lane partition theorem with proof.
  `Lanes` is `DoubleEndedIterator` + `ExactSizeIterator`. `LanesMut` is `ExactSizeIterator`. Verified: partition theorem, count and content across shapes, dual to rows/columns equivalence, transposed/strided zero-copy correctness, double-ended iteration, and mutable write disjointness.

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo test -p leto` (23 lib + 100 core_tests + others)
- `cargo miri test -p leto --test core_tests lanes` (8 tests; `LanesMut` unsafe
  disjointness machine-checked under miri)

## [0.27.0] - 2026-06-15

### Added

- Zero-copy sliding-window iteration (`Array::windows`/`ArrayView::windows` →
  `Windows`) in a new `application/iter/windows.rs` leaf (ndarray `windows`
  parity). Yields every `ArrayView<'a, T, N>` of a fixed window shape by sliding
  one step per axis; each window reuses the parent's strides and only shifts the
  offset (no element read or copy, overlapping windows share storage via shared
  borrows). Documents the window-count theorem `∏ᵢ (sᵢ − wᵢ + 1)` with proof.
  `DoubleEndedIterator` + `ExactSizeIterator` over a linear window-start counter
  decoded with `index_from_flat` (SSOT). Verified: count theorem across window
  shapes, row-major window content, full-window-equals-original, transposed/
  strided zero-copy correctness, double-ended meet-once, and zero/oversize-extent
  rejection.

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo test -p leto --test core_tests windows --all-features` (6 tests)

## [0.26.0] - 2026-06-15

### Added

- Logical-order element iteration (`Array::iter`/`indexed_iter`,
  `ArrayView::iter`/`indexed_iter` → `ElementIter`/`IndexedIter`) and
  `IntoIterator for &ArrayView` (ndarray `iter`/`indexed_iter` parity).
  `ElementIter` yields `&T`; `IndexedIter` yields `([usize; N], &T)`. Both walk
  every logical element in row-major order through the view's strides, so a
  transposed/strided/broadcast view iterates in the same logical order as its
  contiguous materialization. Both are `DoubleEndedIterator` (shared
  `[front, back)` cursor) and `ExactSizeIterator`; `fold`/`rev`/`map` etc. come
  free from the std `Iterator` blanket surface. A shared `elem_at` helper resolves
  offsets (SSOT). Verified: row-major order, transposed logical order, indexed
  pairs, double-ended meet-once + `rev`-equals-reverse, `&view` for-loop, and
  empty arrays.

### Changed

- Refactored the single `application/iter.rs` into a vertical `application/iter/`
  leaf hierarchy (`axis.rs`, `element.rs`, `mod.rs`) by iteration concern. The
  public paths (`leto::AxisIter`/`AxisIterMut`, `leto::application::iter::*`) are
  unchanged; all existing consumers compile and pass without edits.

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo test -p leto` (23 lib + 86 core_tests + others)
- `cargo test -p leto-ops` (156 ops_tests + others, AxisIter consumers green)

## [0.25.0] - 2026-06-15

### Added

- Whole-array argmin/argmax (`argmin_all`, `argmax_all`) in `leto` core
  `application/reduction/min_max.rs` (ndarray-stats `argmin`/`argmax` parity),
  returning the N-dimensional index `[usize; N]` of the global extremum (const-
  generic rank, so the multi-index is statically sized). Scans logical row-major
  order; first occurrence wins on ties. A single `arg_reduce_all` kernel backs
  both via a strict-comparison predicate (SSOT, mirroring the existing axis
  `axis_arg_reduce`). Verified by rank-1/rank-2 multi-index oracles, first-
  occurrence tie-break, a value-agrees-with-`min_all`/`max_all` cross-check, and
  empty-array rejection. This promotes the argmin/argmax parity row to Verified.

### Validation

- `cargo fmt --check`
- `cargo clippy -p leto --all-targets --all-features -- -D warnings`
- `cargo test -p leto --lib reduction::tests --all-features` (23 tests)

## [0.24.0] - 2026-06-15

### Added

- Multivariate covariance and Pearson correlation (`covariance`,
  `pearson_correlation`) in a new `leto` core `application/statistics/`
  bounded context (ndarray-stats `cov` / `pearson_correlation` parity). Both
  follow the numpy/ndarray-stats `rowvar = true` convention (rows are variables,
  columns observations) and return the symmetric `v × v` summary matrix.
  `covariance` is two-pass numerically stable (variables centered before the
  cross-products) and reuses the `degrees_of_freedom` contract shared with the
  variance reductions (SSOT); `pearson_correlation` delegates to `covariance`
  (SSOT) and documents the ddof-invariance theorem and the constant-variable
  NaN contract. Verified by closed-form sample/population oracles, a
  diagonal == `var_axis` cross-check, symmetry, perfect ±1 correlation cases,
  the `R = C / (σσ)` normalization identity with the `|R| ≤ 1` bound, and
  empty/excess-ddof rejection.

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo nextest run --workspace --all-features` (295 tests)
- `cargo test -p leto --test core_tests statistics --all-features` (7 tests)
- `cargo test -p leto --test core_tests quantile --all-features` (7 tests)
- `cargo test -p leto --test core_tests variance --all-features` (10 filtered tests;
  includes covariance cross-checks)
- `cargo test --doc --workspace --all-features` (5 doctests)
- `cargo doc -p leto -p leto-ops --all-features --no-deps`
- `git diff --check`

## [0.23.0] - 2026-06-15

### Added

- Quantile and median reductions (`quantile_all`/`median_all`/`quantile_axis`/
  `median_axis`) with an `Interpolation` strategy enum (Linear/Lower/Higher/
  Nearest/Midpoint) in `leto` core `application/reduction/quantile.rs`
  (ndarray-stats / numpy parity). Generic over `num_traits::Float`; documents the
  fractional-rank `h = q·(n−1)` theorem. A single shared `quantile_of_slice`
  kernel backs both the whole-array and per-axis paths (SSOT); the axis path
  reuses one `out_size × axis_len` scratch buffer across all lanes. Verified by
  closed-form analytical oracles for every interpolation method, per-lane
  equivalence between `quantile_axis` and `quantile_all`, and rejection of
  empty input, out-of-range `q`, and NaN data.

### Changed

- `var_axis` no longer allocates a redundant per-output gather buffer: it indexes
  the C-contiguous `mean_axis` result directly, removing one `Vec` allocation per
  call with no change in results.

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo nextest run --workspace --all-features` (288 tests)
- `cargo test -p leto --test core_tests quantile --all-features` (7 tests)
- `cargo test -p leto --test core_tests variance --all-features` (5 tests)
- `cargo test --doc --workspace --all-features` (5 doctests)
- `cargo doc -p leto -p leto-ops --all-features --no-deps`
- `git diff --check`

## [0.22.0] - 2026-06-15

### Added

- Variance and standard-deviation reductions (`var_all`/`std_all`/`var_axis`/
  `std_axis`) in `leto` core `application/reduction/variance.rs` (ndarray-stats
  parity), generic over `num_traits::Float`, with `ddof` (population/sample) and
  the numerically-stable two-pass theorem in rustdoc. Axis variants reduce rank
  by one via the shared `AxisIter`/`RemoveAxis` machinery (SSOT). Verified by
  closed-form references, invalid `ddof` rejection, and an ndarray
  `var`/`std`/`var_axis` differential.

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo nextest run --workspace --all-features` (281 tests)
- `cargo test -p leto --test core_tests variance --all-features`
- `cargo test --doc --workspace --all-features` (5 doctests)
- `cargo doc -p leto -p leto-ops --all-features --no-deps`
- `git diff --check`

## [0.21.0] - 2026-06-15

### Added

- Symmetric indefinite unpivoted `U D Uᵀ` factorization (`udu_decompose`,
  `MatrixDecompose::udu`, `UduDecomposition`) in
  `linalg/udu/{mod,decompose,solve}.rs`. The module documents the constructive
  UDU theorem, determinant corollary, and triangular-solve contract; it exposes
  `u`, `diagonal`, `det`, `solve`, and `inv`. Verification covers
  reconstruction `A = U D Uᵀ`, determinant parity with nalgebra, solve/inverse
  parity with nalgebra, and non-square/nonsymmetric/zero-pivot rejection.

### Changed

- Reconciled linalg PM artifacts: rank-revealing SVD, rank-deficient
  pseudoinverse, non-symmetric eigenvalues, full-pivot LU, column-pivoted QR,
  Hessenberg, trace, rank, and Kronecker are tracked as delivered surfaces;
  remaining nalgebra gaps are Schur vectors, pivoted symmetric-indefinite
  factorization, matrix functions, and consumer-driven fixed-size/geometry
  decisions.

### Validation

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo nextest run --workspace --all-features` (276 tests)
- `cargo test -p leto-ops --test ops_tests udu --all-features`
- `cargo test --doc --workspace --all-features` (5 doctests)
- `cargo doc -p leto -p leto-ops --all-features --no-deps`
- `git diff --check`

## [0.20.0] - 2026-06-15

### Added

- QR with column pivoting `A P = Q R` (`col_piv_qr`,
  `MatrixDecompose::col_piv_qr`) in `linalg/col_piv_qr/{mod,decompose}.rs` on the
  shared Householder primitive (DRY), with the column-pivoted-QR theorem + rank
  corollary. Rank-revealing (pivots the largest-tail-norm column, so the `R`
  diagonal is non-increasing); exposes `q`/`r`/`permutation`/`rank` and a
  full-column-rank `solve_least_squares`. Verified: reconstruction `A P = Q R`,
  `Q` orthogonality, `R` upper-triangular, least squares vs leto's QR solver and
  nalgebra normal equations, and rank-deficiency revelation.
- LU with complete (full) pivoting `P A Q = L U` (`full_piv_lu`,
  `MatrixDecompose::full_piv_lu`) in `linalg/full_piv_lu/{mod,decompose,solve}.rs`
  with the complete-pivoting existence theorem + rank/determinant corollary.
  Rank-revealing (orders pivots by decreasing magnitude) and maximally stable;
  exposes `rank`/`det`/`l`/`u`/permutations/`solve`/`inv`. Verified against
  nalgebra `FullPivLU` (det/solve/inverse), reconstruction `P A Q = L U`, and
  robust rank-deficiency revelation (where it correctly reports rank 2 on a case
  the Gram-spectrum `matrix_rank` inflates).
- Golub–Kahan bidiagonalization `A = U B Vᵀ` (`bidiagonalize`,
  `MatrixDecompose::bidiagonalize`; ADR 0006, `m ≥ n`) — the classical SVD-prep
  reduction, in `linalg/bidiagonal/{mod,reduce}.rs` with the reduction theorem +
  singular-value-preservation corollary. Introduced a **shared Householder
  reflector primitive** (`linalg/householder.rs`, SSOT) and refactored the
  Hessenberg reduction onto it (DRY; no duplicated reflector code; Hessenberg
  tests unchanged-green). Verified on the convention-independent contract
  (reconstruction, `U`/`V` orthogonality, upper-bidiagonal structure) plus
  singular-value preservation vs both leto's `singular_values` and nalgebra's SVD.
- Non-symmetric eigenvalues, real and complex (`eigenvalues`,
  `MatrixDecompose::eigenvalues` → `Vec<num_complex::Complex<T>>`; ADR 0006
  Phase 2). Hessenberg-reduce (reused — SSOT) then a **single-shift Wilkinson
  complex QR iteration** with one-eigenvalue-at-a-time deflation and exceptional
  shifts, in a leaf hierarchy `linalg/eigenvalues/{mod,complex,qr}.rs`. A
  compute-local `Cplx<T>` provides complex arithmetic over `RealScalar` (whose
  sealed bound `num_complex`'s operators can't use); the complex Givens rotation
  is derived in rustdoc and unit-tested in isolation (zeroes the off-element,
  unitary). The Schur-form theorem + the QR-similarity argument are documented.
  Verified against a nalgebra `complex_eigenvalues` battery (real/complex spectra,
  sizes 2–5) plus exact known spectra (diagonal, `1±i`, `±i`) and symmetric
  all-real agreement. (Schur *vectors* `Q`/`T` remain a follow-up.)
- Upper Hessenberg reduction `A = Q H Qᵀ` by Householder reflectors
  (`hessenberg`, `MatrixDecompose::hessenberg`; ADR 0006) in a
  leaf hierarchy `linalg/hessenberg/{mod,householder,reduce}.rs` with the
  reduction theorem + spectrum-preservation corollary in rustdoc. Generic over
  `RealScalar`, native precision. Verified on the convention-independent
  contract (reconstruction, `Q` orthogonality, upper-Hessenberg structure,
  symmetric→tridiagonal), orthogonal-similarity invariants (trace, Frobenius),
  and nalgebra Frobenius parity. (The Francis double-shift QR for the real Schur
  form / non-symmetric eigenvalues builds on this in the next phase.)
- Rank-revealing SVD via one-sided Jacobi (`svd_rank_revealing` (+`_with_tolerance`),
  `MatrixDecompose::svd_rank_revealing`; ADR 0005). Unlike the Gram-matrix
  `svd_decompose`, it **accepts rank-deficient input** (surfaces zero singular
  values, keeps `V` fully orthonormal) and never forms `AᵀA` (no condition-number
  squaring). `linalg/svd.rs` refactored into a leaf hierarchy
  (`svd/{mod,gram,jacobi,pseudoinverse}.rs`) with a monotone-convergence proof
  sketch in rustdoc. `pinv` is now unified onto this path, so it handles
  **rank-deficient** matrices too (`A⁺ = Σ_{σᵢ>τ} σᵢ⁻¹ vᵢ uᵢᵀ`). Differential vs
  nalgebra `SVD`/`pseudo_inverse` across tall/wide/deficient shapes, plus
  reconstruction, orthonormality, and both Moore-Penrose identities.
- Matrix `trace`, numerical `matrix_rank` (+ `_with_tolerance`), and Kronecker
  product `kron`, in a vertical leaf-module hierarchy (`linalg/properties/{trace,
  rank}.rs`, `linalg/products/kronecker.rs`) with theorem/proof rustdoc.
  `trace` is `Scalar`-generic (integers included); `rank` is SVD-spectrum-based
  (SSOT delegation to `singular_values`, no second SVD path). Exposed both as
  free functions and via fluent traits `MatrixProperties` (`trace`/`rank`/
  `rank_with_tolerance`) and `MatrixProduct::kron`. Differential tests vs
  nalgebra `trace`/`rank`/`kronecker` plus oracle-independent identities
  (Kronecker mixed-product `(A⊗B)(C⊗D)=(AC)⊗(BD)`, `tr(A⊗B)=tr(A)·tr(B)`).
- Moore-Penrose pseudoinverse `pinv` (free function + `MatrixSolve::pinv`) via
  the rank-revealing one-sided Jacobi SVD (`A⁺ = V Σ⁺ Uᵀ`, numerically sound —
  no normal-equations condition-number squaring). Covers tall, wide, square, and
  rank-deficient inputs. Differential test vs nalgebra `pseudo_inverse` plus the
  Moore-Penrose identities `A A⁺ A = A` and `A⁺ A A⁺ = A⁺`.

- Fluent rank-2 linear-algebra trait layer over the existing strided matrix
  (`Array2`/`ArrayView2`), consolidating the ndarray "strided array" and
  nalgebra "matrix methods" models into one type (ADR 0003). Role-segmented
  traits — `MatrixProduct` (`matmul`), `MatrixNorm` (`norm_l1`/`norm_l2`
  Frobenius/`norm_max`), `MatrixDecompose` (`lu`/`qr`/`cholesky`/`svd`/
  `singular_values`/`symmetric_eigen`/`symmetric_eigenvalues`), and
  `MatrixSolve` (`solve`/`solve_least_squares`/`inv`/`det`) — are blanket-impl'd
  for any rank-2 receiver via the `AsMatrixView` bridge. Each method is a
  zero-cost delegator to the existing free-function kernel (single source of
  truth; no kernel duplicated). Operator overloading remains deferred (ADR 0001).
- Elementwise arithmetic operators on `Array` (ADR 0004, supersedes ADR 0001's
  deferral): `&a + &b`, `&a - &b`, `&a * &b`, `&a / &b` (equal-shape), `&a op
  scalar` (bounded by the new sealed `ScalarOperand` marker), and `-&a`, all in
  `leto` core as the allocating convenience tier over one shared `iter_elements`
  traversal. `*` is **elementwise** (Hadamard, ndarray semantics); matrix product
  remains the explicit `matmul` method. The leto-ops `binary_map`/`scalar_map`
  family stays the SIMD/broadcasting performance tier. Unequal-shape array
  operators panic (the sanctioned operator exception).
- Completeness program against full ndarray 0.16 / nalgebra 0.35 parity:
  `docs/completeness/PLAN.md` and `docs/completeness/parity_matrix.md`; a
  differential-correctness harness (`tests/ops/parity.rs`) and a leto-vs-ndarray
  performance comparison bench group (`bench_parity_oracle` in
  `benches/kernels.rs`).

### Validation

- `cargo fmt --check`
- `cargo clippy -p leto-ops --all-targets --all-features -- -D warnings`
- `cargo test -p leto-ops --all-features` (ops_tests 122 green)
- `cargo test --doc -p leto-ops --all-features` (4 doctests green)

## [0.19.7] - 2026-06-13

### Changed

- Pinned `hermes-simd` to pushed Hermes revision `efac045`, which exposes the
  fused multi-row AXPY dispatch used by `leto-ops` dense matmul.
- `leto-ops` dense row-blocked matmul now routes positive-stride output row
  blocks through Hermes fused multi-row AXPY, reducing per-row SIMD dispatch
  overhead while preserving zero-copy caller-owned output.

### Performance

- Criterion oracle comparison (`--sample-size 10`) improved Leto dense matmul
  medians versus 0.19.5 baselines: 64x64 21.443 µs → 17.430 µs, 128x128
  127.63 µs → 108.98 µs, and 256x256 2.4357 ms → 1.0631 ms.
- Dense matmul still does not meet replacement-performance parity:
  ndarray/nalgebra medians were 8.492/8.775 µs at 64x64, 66.527/62.935 µs at
  128x128, and 495.95/505.35 µs at 256x256.

### Validation

- `cargo test -p leto-ops matmul --all-features`
- `cargo bench -p leto-ops --bench kernels --all-features
  "oracle_compare/matmul_(leto|ndarray|nalgebra)_(64|128|256)x(64|128|256)"
  -- --sample-size 10`
- `cargo fmt --check`; `cargo clippy --workspace --all-targets
  --all-features -- -D warnings`; `cargo test --workspace --all-features`;
  `cargo nextest run --workspace --all-features`; `cargo doc --workspace
  --exclude leto-python --all-features --no-deps`; `git diff --check`

## [0.19.6] - 2026-06-13

### Changed

- Updated direct registry dependency constraints: `bytemuck` 1.25, `ndarray`
  0.17, `nalgebra` 0.35, `pyo3` 0.28, `numpy` 0.28, `proptest` 1.11, and
  `criterion` 0.8.
- Migrated the thin PyO3 binding GIL-release calls from `Python::allow_threads`
  to `Python::detach` for PyO3 0.28 compatibility.

### Validation

- Full Git dependency update remains blocked upstream: pinned Mnemosyne still
  requires `themis ^0.8.0`, while Themis main reports `0.9.5`.

## [0.19.5] - 2026-06-13

### Added

- Extended dense matmul oracle benchmarks to compare Leto, ndarray, and
  nalgebra at 64x64, 128x128, and 256x256.

### Validation

- Rejected `MATMUL_ROW_BLOCK=16`: focused matmul tests passed, but the release
  benchmark process ended with `STATUS_ACCESS_VIOLATION`.
- Rejected first-shared-row output initialization: focused matmul tests passed,
  but 64x64 dense matmul regressed to 26.807 µs median and the release
  benchmark process ended with `STATUS_ACCESS_VIOLATION`.

## [0.19.4] - 2026-06-12

### Validation

- Dense matmul investigation continued against ndarray/nalgebra. Hermes
  `tiled_gemm` integration for f64 dense row-major matmul was rejected after
  `oracle_compare/matmul_leto_128x128` regressed to 317.46 µs.
- Parallel row-block scheduling remains beneficial for current small dense
  oracle cases: all-features 128x128 median 144.15 µs vs serial-SIMD
  170.25 µs; all-features 64x64 median 21.759 µs vs serial-SIMD 23.665 µs.

## [0.19.3] - 2026-06-12

### Changed

- `leto-ops`: matmul output initialization now fills dense output storage and
  unit-stride output rows through slices before falling back to per-element
  strided writes. This removes offset recomputation from the zeroing phase for
  contiguous outputs without changing the contraction kernel or allocating
  scratch buffers.

### Validation

- Rejected two dense-matmul kernel models: RHS-column packing plus
  `Scalar::dot_slice` regressed 128x128, and replacing Hermes AXPY row updates
  with an inlined scalar loop regressed 128x128. Dense matmul remains the active
  ndarray/nalgebra parity gap.

## [0.19.2] - 2026-06-12

### Changed

- `leto-ops`: criterion benchmarks now disable plot generation and borrow the
  ndarray reverse view in oracle reduction cases, keeping long oracle runs on
  the timing path instead of the Windows plotters/view-move failure path.

### Validation

- Sequential oracle investigation confirms dense matmul remains behind
  ndarray/nalgebra at 64x64, 128x128, and 256x256. A row-block branch-removal
  experiment was rejected after the canonical dense 256x256 benchmark showed
  unstable/regressed behavior.

## [0.19.1] - 2026-06-12

### Added

- `leto-ops`: ndarray/nalgebra oracle parity tests for LU solve/determinant/
  inverse, symmetric eigenvalues, Cholesky lower factors, singular values, and
  reverse-last-axis reductions.
- `leto-ops`: criterion oracle comparison benchmarks for dense 128x128 matmul
  against ndarray/nalgebra and reverse-last-axis 256x256 reductions against
  ndarray.

### Validation

- Results parity is covered by value-semantic differential tests against
  nalgebra and ndarray.
- Performance parity is not yet satisfied for dense 128x128 matmul:
  Leto median 259.03 µs vs ndarray 114.60 µs and nalgebra 103.68 µs.
  Reverse-last-axis reductions are at parity or faster than ndarray on the
  recorded benchmark shapes.

## [0.19.0] - 2026-06-12

### Added

- `leto-ops`: `NormKind::combine` default method for combining partial
  accumulators without forcing row partials through the final norm transform.

### Changed

- `leto-ops`: whole-array `sum` and `norm` now borrow physical row slices when
  the last-axis stride is `±1`, including reverse-last-axis views. Reverse rows
  route through existing dense slice reducers with no materialized copy.

### Performance (criterion, recorded in benchmark_results.md)

- `reductions/sum_reverse_last_axis_256x256`: 5.1575-5.2534 µs
  (**−21.56% median**, p < 0.05).
- `reductions/norm_l2_reverse_last_axis_256x256`: 9.1467-9.9752 µs
  (**−18.00% median**, p < 0.05).

## [0.18.1] - 2026-06-12

### Changed

- `leto-ops`: dense `matmul` now routes unit-stride RHS/output rows through a
  const-generic row-block kernel on top of the existing Hermes AXPY row
  update. The kernel reuses each RHS row across 32 output rows and writes
  caller-owned output in place with no temporary allocation.

### Performance (criterion, recorded in benchmark_results.md)

- `matmul/dense_64x64`: 28.1 µs recorded table baseline → 22.536 µs
  current median (**~−19.8%**).
- `matmul/dense_256x256`: 1.529 ms recorded table baseline → 1.4016 ms
  current median (**~−8.3%**).

## [0.18.0] - 2026-06-12

### Added

- `leto-ops`: optional `topology` feature, direct optional `themis`
  dependency, and public `CacheGeometry`/`cache_geometry` API for reading L1,
  L2, and cache-line geometry. With `topology` enabled, L1/L2 capacities are
  selected by walking the borrowed `themis::CacheLevel` slice; without the
  feature, documented fallback constants are returned.

### Changed

- Stage C3 matmul blocking now has a typed topology source but no hot-kernel
  dispatch change. No performance claim is attached to this release; blocking
  remains gated on criterion evidence against the AXPY row kernel.

## [0.17.0] - 2026-06-12

Dense `norm_l1`/`norm_max` route through the new hermes abs-reduction
kernels, closing the last scalar-fold dense norm paths.

### Added

- `leto-ops`: `RealScalar::{abs_sum_slice, abs_max_slice}` with scalar-fold
  defaults; f32/f64 override through `SimdOperations::{abs_sum_slice,
  abs_max_slice}` → `hermes_simd::{abs_sum, abs_max}` (lane-wise `abs` fused
  into the fold, delivered hermes 7f01309).
- `leto-ops`: criterion cases `norm_l1_64k`, `norm_max_64k` plus pinned
  scalar-fold reference series preserving the pre-0.17.0 dense-path body as
  the in-run before-number.

### Changed

- `NormL1`/`NormMax` implement `NormKind::accumulate_slice`, so any dense
  memory-order view reduces through hermes instead of the element fold
  (the path `NormL2` has used since 0.11.3).

### Performance (criterion, recorded in benchmark_results.md)

- `reductions/norm_l1_64k`: 34.174 µs (scalar-fold reference) → 4.069 µs
  (**−88.1%, 8.4×**).
- `reductions/norm_max_64k`: 39.961 µs (scalar-fold reference) → 5.293 µs
  (**−86.8%, 7.5×**).

## [0.16.1] - 2026-06-12

### Changed

- `leto-ops`: `zip_mut_with` strided fallback applies the shared
  `TileGeometry`/`line_elements` cache-line micro-tiling when either operand's
  last-axis walk skips whole lines, mirroring the binary/unary map paths.
  Mixed `T`/`U` element sizes choose the smaller elements-per-line count.

### Performance (criterion, recorded in benchmark_results.md)

- `zip/zip_mut_with_transposed_256x256`: 47.6 µs → 40.7 µs (**−14.5%**,
  non-overlapping CIs). Residual vs the binary tiled map is the opaque
  closure body.

## [0.16.0] - 2026-06-12

Stage C2 closure: matmul row updates dispatch through the new Hermes AXPY
provider; sum gains the dense memory-order fast path norms already had.

### Added

- `leto-ops`: `Scalar::axpy_slice` (`out[i] += alpha * x[i]`) with
  `SimdOperations::axpy_slice` strategy routing — f32/f64 through
  `hermes_simd::axpy` (fmadd lanes, scalar tail, zero temporaries), half and
  integer types through the scalar fallback loop.

### Changed

- `leto-ops`: matmul `multiply_row` unit-stride fast path now calls
  `Scalar::axpy_slice` over the row slices instead of the per-element
  read-modify-write loop. Strided (non-unit column stride) rows keep the
  pointer walk.
- `leto-ops`: `sum` detects any dense memory-order slice
  (`as_slice_memory_order`) and feeds `T::sum_slice` directly; summation is
  logically order-independent, so memory order is a valid evaluation order
  (same justification as the 0.11.3 norm path).

### Performance (criterion, recorded in benchmark_results.md)

- `matmul/dense_256x256`: 2.210 ms → 1.529 ms median (**−31%**,
  non-overlapping CIs). `dense_64x64` 27.4 µs → 28.1 µs (within noise).
- `reductions/sum_transposed_256x256`: 44.9 µs → 4.48 µs (**−90%**), now at
  the dense-detection level of `norm_l2_transposed`.

## [0.15.0] - 2026-06-12

Minor performance increment: cache-line micro-tiling for column-walk unary
`map_into` traversal (Stage C3, atlas ADR 0002 leto slice).

### Changed

- `leto-ops`: unary `map_into` strided fallbacks (serial + parallel) now use
  the shared `TileGeometry`/`line_elements` policy when input or output
  last-axis walks skip whole cache lines. Mixed input/output scalar maps choose
  the smaller element-per-line count, preserving a single generic traversal
  without type-specific variants.
- `line_elements` now treats zero-sized element types as non-tiling operands,
  preserving generic `map_into` support for strided ZST inputs without a
  divide-by-zero path.
- `leto-ops` criterion baselines now include unary contiguous and transposed
  `map_into` cases.

### Performance (criterion, recorded in benchmark_results.md)

- `unary_map/map_into_transposed_256x256`: 57.631 µs
  (56.477–58.379 µs CI) → 35.303 µs (34.221–36.468 µs CI), **−38.7%**
  median with non-overlapping confidence intervals. Contiguous `map_into`
  remains within observed run-to-run noise; no contiguous speedup is claimed.

## [0.14.4] - 2026-06-11

Patch performance increment: cache-line micro-tiling for column-walk strided
elementwise traversal (Stage C3, atlas ADR 0002 leto slice).

### Changed

- `leto-ops`: the binary strided fallbacks (serial + parallel) micro-tile the
  last two axes at `64 / size_of::<T>()` elements per side (8 for f64; the
  tile is derived from the 64-byte cache line, not tuned) when some operand's
  last-axis walk skips whole lines (`|stride| ≥ elements-per-line`). Within a
  tile the column-strided operand revisits the same lines across tile rows,
  restoring full line utilization. Unit and reverse-unit strides already
  consume lines fully and keep the cheaper row-walk; rank < 2 keeps row-walk.
  Parallel workers own disjoint (slab, row-block) pairs, preserving the
  aliasing-rejection guarantee.
- New `TileGeometry`/`line_elements` helpers in `application/index.rs` beside
  `RowMajorTraversal` (one geometry SSOT for tiled traversal).

### Performance (criterion, recorded in benchmark_results.md)

- `elementwise_add/transposed_256x256`: 50.65 µs → 28.4 µs (**−43.5%,
  p < 0.05**); `contiguous_64k` statistically unchanged (p = 0.40). The
  strided-vs-contiguous gap closes from ~3.6× to ~1.8×; the cumulative
  improvement from the original 1.206 ms baseline is **42×**.

## [0.14.3] - 2026-06-11

Patch audit increment for Stage C2 Hermes SIMD coverage.

### Changed

- Recorded the leto-ops SIMD coverage audit in backlog/checklist artifacts.
  Current Hermes-backed coverage is dense elementwise slice arithmetic and
  dense reductions/dot/min/max through `Scalar`; matmul remains scalar because
  Hermes does not expose a zero-allocation scalar-AXPY/fused row-update API
  through the current dependency surface.

### Performance

- Rejected two measured matmul candidates instead of shipping regressions:
  const-generic dense blocking measured `64x64` at ~48.5 µs and `256x256` at
  ~3.37 ms versus the existing ~28.3 µs and ~2.25 ms baselines; a generic
  `mul_add` hook measured `64x64` at ~245.6 µs and `256x256` at ~12.5 ms.

## [0.14.2] - 2026-06-11

Patch nalgebra-parity increment.

### Changed

- `leto-ops`: `singular_values` now computes only the smaller Gram-matrix
  spectrum and returns zero singular values for rank-deficient finite inputs.
  `svd_decompose` still rejects rank-deficient matrices because full singular
  vector completion requires a rank-revealing SVD contract.

### Tests

- Added value-semantic tall and wide rank-deficient singular-value coverage,
  while preserving explicit `svd_decompose` rejection tests.

## [0.14.1] - 2026-06-11

Patch nalgebra-parity increment.

### Changed

- `leto-ops`: `svd_decompose` and `singular_values` now accept wide
  full-row-rank matrices by diagonalizing `A A^T` and deriving right singular
  vectors with `V = A^T U Σ^-1`. Tall and square inputs keep the existing
  `A^T A` path; rank-deficient inputs still reject explicitly.

### Tests

- Added value-semantic wide SVD coverage proving reconstruction, singular
  values, and right singular-vector orthonormality.

## [0.14.0] - 2026-06-11

Minor nalgebra-parity and eigensolver memory-efficiency increment.

### Added

- `leto-ops`: `symmetric_eigenvalues_jacobi` and
  `symmetric_eigenvalues_jacobi_with_tolerance` compute sorted eigenvalues for
  real symmetric matrices without allocating or rotating an eigenvector matrix.

### Changed

- All package manifests now default both `parallel` and `mnemosyne-memory`.
  `leto` maps Mnemosyne memory to the existing Mnemosyne-backed storage
  implementation, `leto-ops` forwards memory into `leto`, and `leto-python`
  forwards both provider features to its Rust dependencies.

- `leto-ops`: the symmetric Jacobi implementation now routes rotations through
  a monomorphized `RotationTarget` strategy. Full decomposition uses an
  eigenvector workspace; eigenvalues-only uses a zero-sized no-vector target.
  The numerical diagonal update is shared by both paths and remains native
  precision over `T: RealScalar`.

### Tests

- Added value-semantic coverage proving the eigenvalues-only path matches the
  full decomposition, preserves strided-view semantics, and rejects the same
  invalid inputs.
- Added Apollo migration fixture coverage for mutable rank-1 lanes sliced out
  of rank-3 Leto arrays along all three axes, matching the ndarray-free 3D FFT
  axis-pass access pattern.

## [0.13.1] - 2026-06-11

Patch performance increment completing the row-walk traversal policy: every
strided fallback in leto-ops now routes through `RowMajorTraversal` (one
offset computation per innermost row/lane, stride-increment walks) — full
SSOT for strided traversal.

### Changed

- `leto-ops`: all four zip variants (`zip_mut_with`, `zip2_mut_with`, and the
  indexed forms) row-walk their strided fallbacks. The indexed forms update
  the last logical coordinate incrementally, so closures still receive exact
  indices with the per-element div/mod decomposition gone.
- `leto-ops`: `map_inplace`'s non-dense fallback row-walks.
- `leto-ops`: `scan_axis_into` lane walks — one offset per scan lane, then
  stride increments along the scan axis (reverse scans start at the lane's
  far end and walk the negated stride), replacing per-element
  `get`/`get_mut` offset products.

### Performance (criterion, recorded in benchmark_results.md)

- New `zip/zip_mut_with_transposed_256x256` case: 553.4 µs → 55.9 µs
  (**−89.9%, 9.9×, p < 0.05**).

## [0.13.0] - 2026-06-11

Minor nalgebra-replacement increment for thin SVD.

### Added

- `leto-ops`: `SvdDecomposition`, `svd_decompose`,
  `svd_decompose_with_tolerance`, and `singular_values`.
- The initial SVD surface supports tall or square full-column-rank matrices.
  It derives the thin decomposition from `A^T A` plus the existing symmetric
  Jacobi eigensolver, returning `U`, descending singular values, and `V`.
  Wide and rank-deficient inputs are rejected explicitly.

### Tests

- Added value-semantic SVD coverage for reconstruction, closed-form diagonal
  singular values, strided input, f32 generic execution, and invalid input
  rejection.

## [0.12.0] - 2026-06-11

Minor nalgebra-replacement increment for SPD linear algebra.

### Added

- `leto-ops`: `CholeskyDecomposition::det`, `CholeskyDecomposition::inv`,
  `cholesky_solve`, `cholesky_det`, and `cholesky_inv`.
- Cholesky inverse reuses the same private forward/back substitution helper as
  `solve`, preserving one authoritative SPD solve path.

### Tests

- Added value-semantic Cholesky determinant and inverse coverage: determinant
  checks against the nalgebra oracle, convenience API parity, and `A·A⁻¹ = I`
  through Leto `matmul`.

## [0.11.3] - 2026-06-11

Patch performance increment for dense L2/Frobenius norms.

### Changed

- `leto-ops`: added a generic `Scalar::dot_slice` reduction hook. Native
  f32/f64 route through Hermes SIMD dot dispatch; reduced-precision f16/bf16
  keep the existing native scalar fallback.
- `leto-ops`: rank-1 `dot` and dense-slice `NormL2` now reuse the shared
  `dot_slice` contract, keeping one authoritative dot reduction path.

### Performance (criterion, recorded in benchmark_results.md)

- `reductions/norm_l2_64k`: 28.07 µs → 5.508 µs (**−80.0%, p < 0.05**).
- `reductions/norm_l2_transposed_256x256`: 28.67 µs → 5.550 µs
  (**−80.7%, p < 0.05**) when the transposed view exposes a dense memory
  slice. Negative-stride `norm_l2` remains on the row-walk fallback.

### Tests

- Existing norm and dot value-semantic tests cover the shared dot-slice path,
  including reduced-precision fallback and strided fallback coverage.

## [0.11.2] - 2026-06-11

Patch performance increment for strided whole-array reductions and norms.

### Changed

- `leto-ops`: strided whole-array `sum` and generic `norm` traversal now use
  `RowMajorTraversal`, computing each innermost row base once and walking by
  the last-axis stride. This removes the per-element row-major index
  decomposition from reverse-last-axis and transposed reduction fallbacks.
- `crates/leto-ops/benches/kernels.rs`: added criterion baselines for
  transposed and reverse-last-axis `sum`/`norm_l2` reductions.

### Performance (criterion, recorded in benchmark_results.md)

- First measured strided reduction baselines: transposed `sum` 40.73 µs,
  transposed `norm_l2` 28.67 µs, reverse-last-axis `sum` 30.55 µs, and
  reverse-last-axis `norm_l2` 30.21 µs.

### Tests

- Added negative last-axis stride value-semantic coverage for whole-array
  `sum` and norms.

## [0.11.1] - 2026-06-11

Patch performance increment for strided unary and binary map traversal.

### Changed

- `leto-ops`: strided `map_into`, `mapv`, and `binary_map` now traverse by
  innermost logical rows. Each row computes base offsets once and then advances
  by signed last-axis strides, reducing per-element index decomposition and
  offset multiplication on Apollo/Coeus strided views.
- Shared the row traversal shape/chunk calculation through
  `RowMajorTraversal` to avoid maintaining separate unary and binary copies of
  the same traversal policy.

### Performance (criterion, recorded in benchmark_results.md)

- `elementwise_add/transposed_256x256`: 1.206 ms → 49–51 µs (**−95.9%,
  23.7×, p < 0.05**); `contiguous_64k` statistically unchanged (p = 0.56);
  untouched kernels (matmul, reductions) verified unchanged.

### Tests

- Added negative last-axis stride differential tests against ndarray for unary
  `mapv` and binary `add`, covering the signed-stride row-walk path.

## [0.11.0] - 2026-06-11

Stage A2 ndarray-parity increment: indexed mutable zip traversal for
position-aware Apollo/Coeus migration paths.

### Added

- `leto-ops`: `indexed_zip_mut_with` — `zip_mut_with` plus logical
  row-major `[usize; N]` coordinates passed into the closure, matching the
  `ndarray::Zip::indexed` use case without allocation or runtime dispatch.
- `leto-ops`: `indexed_zip2_mut_with` — indexed three-operand mutable zip for
  caller-owned outputs with two read-only inputs.

### Tests

- Value-semantic indexed zip tests cover logical coordinate use on dense
  rank-2 arrays and transposed strided views, including three-operand indexed
  traversal.

## [0.10.0] - 2026-06-10

Stage A1 third increment: Householder QR + least squares, and Cholesky (SPD).

### Added

- `leto-ops`: `application/linalg/qr.rs` — `qr_decompose` (Householder, m ≥ n,
  compact packed form: R upper, reflector tails below the diagonal, heads/β
  alongside; `Q` is never materialized — solves apply reflectors directly,
  the fast and memory-lean form) and `QrDecomposition::solve_least_squares`
  (`Qᵀ·rhs` by reflector application + back-substitution; exact solve at
  m = n). Rejections: underdetermined shape, non-finite input, exactly-zero
  pivot-column norm (documented exact contract — near-deficiency is
  conditioning, not detected by unpivoted QR).
- `leto-ops`: `application/linalg/cholesky.rs` — `cholesky_decompose`
  (`A = L·Lᵀ`, reads only the lower triangle so symmetric storage works
  unchanged) and `CholeskyDecomposition::solve`. Positive-definiteness is
  verified constructively (non-positive pivot rejects). Driver: CFDrs
  `cfd-math` SPD paths.

### Tests

- QR: square solve cross-checked against LU, overdetermined least squares vs
  the independent nalgebra SVD oracle, residual-orthogonality optimality
  property (`Aᵀ(Ax−b) ≈ 0`), underdetermined/zero-column rejection.
- Cholesky: factor vs nalgebra `cholesky().l()`, solve vs LU, transposed
  strided-view symmetry invariance, indefinite/non-square rejection.
- Both: f32 genericity cross-check (QR vs Cholesky agreement).

## [0.9.0] - 2026-06-10

Stage A1 second increment: LU with partial pivoting, solve, determinant,
inverse. Driver: CFDrs `cfd-math` dense solver paths.

### Added

- `leto-ops`: `application/linalg/lu.rs` — `lu_decompose` (partial pivoting,
  packed unit-L/U factors, permutation + parity), `LuDecomposition<T>` with
  `solve` (forward/back substitution), `det` (parity × U diagonal), and `inv`
  (identity-column solves); plus `solve`/`det`/`inv` convenience entry points.
  Generic over `RealScalar`, native-precision elimination (no hidden
  widening). `det` of a singular matrix returns zero; `solve`/`inv` reject
  singular and non-finite inputs with distinct error reasons.

### Tests

- nalgebra differential oracle (`lu().solve`, `determinant`, `try_inverse`),
  pivot-parity coverage via zero leading pivot, `inv·A = I` value check,
  strided/transposed logical-value decomposition (`det(Aᵀ) = det(A)`),
  singular/non-square/non-finite rejection, and f32 genericity.

## [0.8.0] - 2026-06-10

Stage A1 (nalgebra replacement) first increment: norms, plus a vertical
`linalg` module consolidating dense linear algebra.

### Added

- `leto-ops`: `application/linalg/norms.rs` — `NormKind` ZST contract with
  `NormL1` (`Σ|x|`), `NormL2` (`sqrt(Σx²)`; Euclidean over rank-1, Frobenius
  over rank-2+ through one generic entry point), and `NormMax` (`max|x|`)
  markers; one generic `norm::<K, T, N>` traversal (memory-order contiguous
  fast path + strided logical fallback) with `norm_l1`/`norm_l2`/`norm_max`
  wrappers. Generic over `RealScalar`, native-precision accumulation.
- `leto-ops`: top-level re-export of `symmetric_eigen_jacobi_with_tolerance`.

### Changed

- `leto-ops`: the eigensolver moved into the new `application/linalg/` module
  (`linalg/eigen.rs`); all public re-export paths (`leto_ops::symmetric_eigen_jacobi`,
  `SymmetricEigenDecomposition`) are unchanged.

### Tests

- Norm differential oracle vs nalgebra (`DVector::norm`/`lp_norm`/`amax`,
  `DMatrix::norm` Frobenius), strided/transposed layout-independence,
  logical-selection-only strided slices, empty-view zero, and exact
  reduced-precision (3-4-5 in `f16`) coverage.

## [0.7.0] - 2026-06-10

### Added

- `leto`: `InsertAxis` rank helper (`domain/insert_axis.rs`) — the dual of
  `RemoveAxis`, mapping rank `N -> N + 1` at compile time on stable Rust through
  the shared `RankMarker` ZST, for ranks 0..=7 (output 1..=8).
- `leto`: `stack` (`application/structure/stack.rs`) — stacks equal-shaped
  rank-`N` views along a new axis (inserted at `0..=N`), producing rank
  `M = N + 1` C-contiguous output in logical row-major order. Output rank is
  resolved via `InsertAxis`; call as `stack::<T, N, M>(..)`.

### Tests

- ndarray differential oracles added for `unary_map` (exp/sqrt), `scalar_map`,
  `concat`, `stack`, `batched_matmul` (per-batch `dot`), and `cumsum`, raising
  the `leto-ops` differential suite to 57 tests.

### Notes

- Closes the `stack` item deferred in 0.6.0. The rank-preserving structural ops
  (`concat`/`pad`/`split`) remain unchanged.

## [0.6.0] - 2026-06-10

Phase 6/7 gap remediation: structural ops, batched contraction, scans, seeded
RNG, and multi-operand zip. All const-rank per ADR 0002.

### Added

- `leto`: structural array operations in a new `application/structure/` module —
  `concat` (along an existing axis), `pad` (per-axis before/after with a fill
  value), and `split` (zero-copy subviews along an axis). `concat`/`pad`
  allocate C-contiguous output and read inputs in logical (row-major) order, so
  strided/transposed inputs are handled correctly.
- `leto-ops`: `batched_matmul` for rank-3 `[B,M,K] x [B,K,N] -> [B,M,N]`, with
  batch broadcasting when either operand's batch dim is 1. Dispatches each batch
  to the rank-2 `matmul` kernel (one authoritative contraction).
- `leto-ops`: prefix/suffix scans in a new `application/scan.rs` — `ScanOp`
  trait with `CumSumOp`/`CumProdOp` markers, `ScanDirection` (Forward/Reverse),
  `scan_axis`/`scan_axis_into`, and `cumsum`/`cumsum_into` wrappers.
- `leto-ops`: deterministic seeded random constructors `uniform_with_seed` and
  `normal_with_seed` (Box-Muller), backed by a new `Xorshift64` PRNG domain
  type (`domain/rng.rs`). Validated against closed-form distribution statistics.
- `leto-ops`: `zip2_mut_with`, the three-operand analogue of `zip_mut_with`
  (`ndarray`'s `Zip::from(out).and(a).and(b)`).
- `leto-ops`: construction-time scalar conversion for sampling and constants
  now resolves through Eunomia's `FloatElement::from_f64` SSOT.

### Notes

- `stack` (rank-increasing concat, rank `N -> N+1`) is deferred: stable Rust
  lacks const-generic rank arithmetic, so it needs an `InsertAxis` rank helper
  mirroring `RemoveAxis`. Tracked in backlog Phase 6.
- `batched_matmul` value tests cover explicit batches and batch broadcast; its
  per-batch path is the rank-2 `matmul` already differentially tested against
  `ndarray`.

## [0.5.0] - 2026-06-10

### Added

- `leto`: `Layout::reshape`, `Array::reshape`, `Array::into_shape`,
  `ArrayView::reshape`, and mutable reshape view variants for dense row-major
  layout reinterpretation without materializing storage.
- `leto`: `permute`/`permute_mut` named aliases over transpose semantics for
  arrays and views.
- `leto`: `to_contiguous` materialization for arrays and views, copying
  strided, transposed, or broadcasted layouts into canonical row-major storage.

## [0.4.0] - 2026-06-10

### Added

- `leto-ops`: `binary_map`/`add`/`sub`/`mul`/`div` now broadcast each input
  view to the caller-owned output layout when shapes are compatible, covering
  Coeus-style `[N, 1]` and `[1, C]` elementwise tensor paths without allocating
  broadcasted inputs.

## [0.3.0] - 2026-06-10

ndarray/nalgebra gap remediation toward Apollo hot-kernel and Coeus backend
readiness. See `gap_audit.md` for the full analysis and `docs/adr/` for the
two architectural decisions this release records.

### Added

- Offset-independent contiguity model on `Layout`: `is_contiguous` (dense in C
  or F order regardless of offset) and `is_c_dense`, alongside the existing
  canonical `is_c_contiguous`/`is_f_contiguous` (offset 0).
- Contiguity queries on `ArrayView`/`ArrayViewMut`: `is_c_contiguous`,
  `is_f_contiguous`, `is_contiguous`.
- Memory-order slice access on views: `as_slice_memory_order` (both views) and
  `as_mut_slice_memory_order` (mutable view), the `ndarray::as_slice_memory_order`
  analogue Apollo's in-place FFT butterfly kernels require. `as_slice`/
  `as_mut_slice` now expose dense C-order blocks at non-zero offsets (sliced and
  axis-iterated subviews).
- `leto-ops`: `RealScalar` trait (segregated transcendental extension of
  `Scalar`) implemented for `f32`/`f64` (native) and `f16`/`bf16` (documented
  `f32` fallback).
- `leto-ops`: named unary math operations as ZST/value-carrying markers
  (`ExpOp`, `LnOp`, `SinOp`, `CosOp`, `SqrtOp`, `AbsOp`, `NegOp`, `RecipOp`,
  `PowfOp`) routed through the shared traversal kernel via the `UnaryOp` trait
  and `unary_map`/`unary_map_into` entry points.
- `leto-ops`: `map_inplace` (the `ndarray::mapv_inplace` analogue).
- `leto-ops`: `scalar_map`/`scalar_map_into` reusing the `BinaryOp` markers for
  array–scalar broadcast arithmetic.
- `leto-ops`: rank-1 `dot` product (contiguous fast path + strided fallback,
  native-precision accumulation).

### Changed

- `symmetric_eigen_jacobi`/`symmetric_eigen_jacobi_with_tolerance` and
  `SymmetricEigenDecomposition` are now generic over `T: RealScalar` (previously
  `f64`-only with `Vec<f64>` eigenvalues), running in native precision with no
  hidden widening. The `f64` call sites are unchanged by inference.

### Notes

- std::ops operator overloading on `Array` is intentionally not added; the
  orphan rule prevents `leto-ops` from implementing foreign operator traits for
  the foreign `Array` type. See `docs/adr/0001-elementwise-operator-overloading.md`.
- The const-rank vs dynamic-rank boundary for Coeus integration is decided in
  `docs/adr/0002-coeus-rank-boundary.md` (const-generic dispatch shim at the
  Coeus boundary); implementation is tracked in backlog Phase 6.
