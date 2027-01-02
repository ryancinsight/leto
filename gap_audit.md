## Quantile scratch and rank (#683, #684) [patch]

At f89c5fd the axis path gathered the complete logical volume. Invalid
probabilities escaped empty outputs and a broadcast caused capacity
overflow. A binary32 endpoint selected index 16,777,220 for that length.
The direct midpoint and difference formulas overflowed finite brackets.

The default path now owns one Mnemosyne region of axis length. With the
provider feature disabled the same selection kernel uses VecStorage.
The public output remains VecStorage pending the Atlas ownership migration.
One in-place selection and a suffix minimum replace stable sorting.
Signed zeros recover their stable ordinal from the unchanged source.
Compute the rank once per operation. Integer carry determines brackets,
then Eunomia evaluates the weighted difference in the input format.

Review reproduced premature product rounding for DoubleWord subnormal
midpoints (ryancinsight/eunomia#407). Sum before halving for opposite signs
and endpoints bounded by unity, including the normal boundary. Other DoubleWord fused products remain subject to that upstream
contract. Signed-zero formulas are checked bitwise.

The hook fixture measures 16,392 requested bytes for 17 lanes instead
of the former 278,664-byte full scratch. It also checks release when a
later lane contains NaN. Recheck these contracts in the published package.

## Publisher selection (#688) [patch]

The reduction branch retained the structural join version 0.59.6.
The existing release test rejects that stale selection. Match the
manifest at 0.59.7 and retain leto-ops 0.65.5. The quantile branch advances only Leto to 0.59.8. Publication remains pending.

## Axis extrema (#685) [patch]

At af786fe all four public reductions panic on unrepresentable output.
Validate the projected element type before reserving. Strict comparison
preserves the earliest winning index in logical order. Dense outer lanes
keep at most 2,048 winning values of up to eight bytes on the stack.
Wider elements use a scalar scan. This avoids an output-sized scratch
allocation while bounding the tile to 16 KiB. Signed strides use lanes.

Tests cover repeated winners, unordered values, trailing tiles, independent
index overflow, both orientations and one heap allocation per result.
Recheck these contracts after publication.

## Axis reduction storage (#682) [patch]

At 68d0f9a, reducing a single broadcast source panicked when its output
exceeded the byte limit by one element. The mean used two allocations,
and variance and standard deviation each used three. The same public
regressions now reject oversized storage before reservation and count
one, two and two respectively. The two-pass estimator still needs means
while accumulating deviations. This change preserves arithmetic order
and does not resolve large-count precision issues #478 and #553.

## Subview CI (#681) [patch]

The baseline failed to compile when CI copied the allocation test root
without its modules. Compare both paths before skipping. Mirror the module
tree in the disposable baseline even for equal sizes and timestamps.
Reproduce with the subview-cost script on f131e017 and 76fb94b. Run both
throughput measurements and the candidate zero-allocation assertion.

## Finite spacing admission (#665) [patch]

On f1d18a2 the CentralSecondOrder constructor accepted NaN on axis x.
All five schemes now validate the original SI triple without arithmetic.
Leapfrog and Yee retain their existing checks, including Yee reciprocal
validation. The leapfrog reconstruction contract (#667), scaled denominators
(#670) and one-dimensional geometry (#671) remain separate.

## Staggered axis admission (#666) [patch]

At f1d18a2 and 2243b92 an empty forward axis panics in debug before validation.
Require n ≥ 2 before forming n − 1 adjacent pairs. One borrowed traversal
covers all axes. Backward output repeats the first pair at the left edge.
Test empty and singleton axes without writes and compare transposed quadratic
fields with exact signed secants. Spacing checks remain under #665 and #667.

## Dimensioned stencil example (#663) [patch]

Enabling the old example exposed four compiler errors, including the
obsolete constructor and missing apply_x. The replacement verifies all
28 derivatives of x³ + y − z. At h = 1/4 m the fourth-order stencil
is exact on cubics while the three-point stencil adds h² = 1/16.
All sums are exactly representable dyadic values. For interior slopes
0.75, 1.6875 and 3 the rounded reciprocal 1/3 incurs relative error
2⁻⁵⁴, less than half an ulp at each result. Both outer secants use
the adjacent samples. The previous quadratic could not distinguish a
second-order replacement in the interior.

## Structural joins [patch] (#674, #675, #676, #677)

At f131e017 the allocation oracle observes five requests for owned concat
and two for owned stack. Both require only the final VecStorage allocation.
The caller-owned dense, reversed/transposed and stacked cases each request
one temporary vector. All three now request none. The short second source
also overwrote three of four destination elements before returning an error.
Source span validation now precedes output allocation and mutation.
A zero-stride view with isize::MAX two-byte elements passes shape checks
but causes a capacity panic at f131e017. Validate the output byte layout
before allocating and return the typed overflow error (#677).

The shared traversal emits logical blocks in prefix, input, suffix order.
Typed ranks distinguish the inserted axis from concatenation. Dense blocks
borrow their source. Strided blocks advance the existing offset odometer.
For a trailing binary stack, two inline cursors avoid recomputing offsets.
Vec tracks its initialized prefix through clone unwind. The borrowed path
uses the existing checked mutable iterator for strided destinations.

Local arm64 release probe, 128 × 128 usize arrays, 11 batches of 100
calls per median, base/candidate/candidate/base. With a transposed first
input, axis-1 concat measured 36–38 vs 15–16 microseconds, trailing stack
31–32 vs 23–24 and axis-1 concat_into 81–83 vs 10–12. Dense trailing stack
varied between runs. These timings are diagnostic. The allocation and
logical-value tests are the acceptance criteria. No change to VecStorage
or the process allocator is implied.

## Package documentation [patch] (#660)

At 9f7396a both manifests resolved the workspace README while Cargo
archived the crate copies. The release regression reported both mismatches
and ten links escaping their package roots. Each public manifest now selects
its own README. The release check uses Cargo metadata and validates links
against repository files. Rustdoc executes both examples. The separate
ignored stencil example still uses raw spacings (#663).

## Logical vector extraction [patch] (#485)

On 8e39a7f9 the two-by-two array returned six elements. Reshaping the
Mnemosyne array to four retained the two unrelated values. A five-element
backing for two live elements returned five. All three regressions pass
with the same assertions after the fix.

Canonical C layouts have offset zero and row-major linear index k maps to
physical slot k. The array owns a logical prefix even if the storage has
additional elements. Truncating Vec storage preserves its pointer. Moving
the entire Mnemosyne buffer before truncation would allocate and copy the
unaddressed suffix. Instead the owner shortens its initialized range before
dropping that suffix, so a single unwinding destructor leaves disjoint
cleanup responsibilities. Strided and offset layouts use the iterator.
Exact storage requirements at construction would reject valid buffer reuse.

The default and all-feature suites each pass 429 active tests. The minimal
Vec-only regression, both storage paths in release and 223 applicable
SemVer checks pass. The package README warning remains under #660.

## Mnemosyne storage cleanup [patch] (#658)

At f1d18a25 a panic on the first of three elements left the observed
drop counts at [1, 0, 0] with no matching free. Leto 0.59.3 stores the
allocation separately from its initialized prefix. Slice drop handles
the tail, then field cleanup returns the original pointer and layout.
The same test observes [1, 1, 1] and one matching free on normal return
and each single unwind. Abort and double panic cannot guarantee cleanup.
The dependency migration in #652 remains separate.

## Incremental release baseline

Reviewed [leto 0.52.0](crates/leto/Cargo.toml) at [e929b7f8cb3e](https://github.com/ryancinsight/leto/tree/e929b7f8cb3eec824fa22a3b3e04f04a5d08cbe4). The exact version appears in the [registry](https://crates.io/crates/leto/0.52.0).

The next [patch] checkpoint uses [csr](crates/leto-ops/tests/ops/sparse/csr.rs). [Target version and acceptance criteria](backlog.md#leto-stable-qualification).

## 2026-11-16 Graded-scan vacuity derivation is sufficient-only [patch]

- risk: `derives_vacuous` (`crates/leto-ops/tests/ops/coverage.rs`) drops the deflation-floor factors at the dense SVD and Schur sites (the symmetric QL residual includes its floors), so `Coverage::record` can panic on an unasserted case whose full derived bound is `>= 1`; it fails safe, and a change to the rounding counts can trigger it.
- evidence: judge on leto#425, finding 4, recomputed one case (p = 11, counts 1531/966, order 8): `E(N_r) + 2ln(1+d) = 0.68593 < ln 2`, and the floors add `7 ln(1+4ε) = 0.02729`; not re-run here.
- re-open trigger: a count change makes `record` panic on a case the full derivation clears, or the derivation gains the floor terms.

## 2026-11-02 Hermitian QR correctness [patch]

- finding: n > 32 returned inaccurate eigenpairs and Ok on exhaustion; the old factor reconstruction used conjugation instead of the required adjoint and a real-only Householder phase.
- repair: unitary Hermitian reduction plus the shared QL kernel with an absolute convergence policy. Global discarded-norm accounting, safe tiny-edge shift arithmetic and original-unit diagnostics are exercised by regressions.
- evidence: baseline 33x33 relative residual 0.4336969091139751; repaired analytic and exact 120x120 consumer Gram eigenpairs pass. [Numerical contract](docs/design/hermitian-qr.md) separates convergence from roundoff and records the assertions.
- boundary: final normal gates and independent source review remain required; existing provider publication and protected owner holds are unchanged. The original reported 80% benchmark error is not claimed as independently reproduced.

## Digamma device parity — 2026-10-30 [minor]

The CPU digamma path is delivered and provider-owned, but no device kernel
exists: Hephaestus owns the accelerator implementation and its own validation.
CPU acceptance cannot establish device parity, and no device-to-host fallback
is permitted in the Coeus consumer.

Re-open trigger: the Hephaestus device kernel lands with its own differential
acceptance against the provider's scalar contract.

## 2026-10-16 Native/extension linkage and macOS wheel loader [patch] — closed

- findings: unconditional PyO3 extension linkage breaks native CPython 3.13 linking; implicit Rust/LLVM stripping misaligns the optimized macOS wheel; unprivileged PR verification previously attempted privileged attestation.
- delivery: #365 merges as `747d0bbb` with its reviewed tree unchanged; Atlas #542's immutable recipe guard is selected. [Python 0.46.1](https://pypi.org/project/leto-python/0.46.1/) publishes from that exact source in run `38835589358`; Rust packages stay 0.46.0 and all 223 external lock records are unchanged.
- evidence: default native 1,202 passed, zero skips; release 30 rows/270 cases, zero skips; all 31 registry files match release bytes and verified provenance. Actual registry wheel passes all 38 published-source tests; all ten Mac slices align; 534 critical source payloads equal rebuilt source. Automatic Pages run `38834105768` builds the same commit and serves HTTP 200.
- residual: the unchanged graded-scan correctness case remains slow at 38.885s under the existing 30/60s policy; no performance work or limit change occurred. The additional non-required managed scan cannot start its configured model and is explicitly accepted as nonblocking; no security setting changes.
- re-open: a supported native linker, wheel loader, value/error contract, release identity or source/registry hash check fails. Existing unrelated numerical findings below remain open.

## 2026-09-27 Francis skew ties beyond one ulp (Bf16)

- risk: a Bf16 skew tridiagonal whose iterate couples two `[[0, a], [−a, 0]]` blocks by `ulp·2a < δ ≲ 2·ulp·2a` cycles to the iteration cap and returns `ConvergenceError` (3 of 90,000 scan matrices, orders 3–8); `dhseqr`'s recovery for a failed `dlahqr` is `dlaqr0` (AED), which leto lacks.
- evidence: `tests/ops/schur.rs::unresolvable_bf16_skew_tie_reports_its_residual`; the Wilkinson shift sits between the clusters `±i(a ± δ/2)` and Bf16 rounding restores the tie after each exceptional shift.
- re-open trigger: a consumer needs Bf16 `schur`/`eigenvalues` on skew-symmetric input, or an AED (`dlaqr3`) port is planned.

## 2026-09-01 Apollo complex matrix-batch transpose

- risk: none (closed) — see ADR 0027.
- evidence: ADR 0027 records the provider median reductions (86.7-89.8% at
  1,024x4x4; 26.1-53.3% at 256x16x16) and the zero-allocation warmed census.
- re-open trigger: n/a.

## 2026-08-13 Convolution provider closure

- risk: none (closed) — ADR 0019; provider PRs #78-80 merged at `e525d8d`,
  Coeus consumer cutover at `aabdec6`.
- evidence: hosted runs `31663241086` (provider) and `31672329963`
  (consumer) passed full gates at those exact heads; re-verified 2026-09-27
  that `RUSTDOCFLAGS=-D warnings cargo doc -p leto -p leto-ops` is currently
  clean (the 33 broken-link warnings this entry recorded no longer exist).
- re-open trigger: n/a.

## 2026-08-08 Fallible plain mutable iteration

- risk: none (closed) — `ElementIterMut`, `Array::try_iter_mut`, and
  `ArrayViewMut::try_iter_mut` are landed and current
  (`crates/leto/src/application/iter/element/`).
- evidence: layout-rejecting preflight before any `&mut T` escapes; focused
  Nextest coverage at merge time.
- re-open trigger: n/a.

## 2026-08-08 Borrowed iterator ergonomics

- risk: none (closed) — `&Array`/`&ArrayViewMut` `IntoIterator` via
  `ElementIter` is landed; mutable iteration stays the fallible
  `indexed_iter_mut` contract by design (no infallible mutable
  `IntoIterator`).
- evidence: core iteration suite covered owned/transposed/mutable-view/
  indexed-mutable/double-ended/empty/alias-rejection cases, 14/14 at merge.
- re-open trigger: n/a.

## 2026-08-04 Provider-owned CPU cross-entropy gap

- risk: none (closed) — ADR 0023; PR #94 merged as `c743a60`. Confirmed
  current: `crates/leto-ops/src/application/loss/` exists.
- evidence: exact-head Rust verification passed at merge.
- re-open trigger: n/a. Accelerator execution and consumer dispatch are
  Hephaestus/Coeus, not Leto.

## 2026-07-29 Coeus convolution provider gap

- risk: none (closed) — ADR 0019; regular/transposed N-D forward/backward
  convolution landed generic over `T`, borrowed inputs, caller-owned
  outputs.
- evidence: 21 exact value-semantic/failure-atomicity tests across
  f32/f64/F16/Bf16 at merge; 196/196 applicable minor-release SemVer checks.
- re-open trigger: n/a. Coeus's own CPU-dispatch cutover is tracked in the
  Coeus backlog, not here.

## 2026-08-08 Topology-adaptive matmul policy

- risk: none (closed) — `MatmulTilePolicy` (`crates/leto-ops/src/application/matrix/`)
  is landed and threaded through serial/parallel row-block paths; the legacy
  unpolicy-aware fast path was removed.
- evidence: adaptive-vs-fixed-32 ranking stayed inconclusive (overlapping
  95% CIs) — full numbers in
  `docs/benchmarks.md#topology-policy-evaluation-2026-08-08`. Fixed 32 rows
  remains production; the adaptive selector remains available.
- re-open trigger: fresh hardware-specific evidence for adaptive ranking.

## 2026-07-23 Contiguous and non-unit-stride benchmark coverage

- risk: none (closed) — coverage gap only, no kernel defect; new
  `crates/leto-ops/benches/kernels.rs` rows for elementwise/sum/matmul
  C-dense vs step-2 views landed.
- evidence: numbers in
  `docs/benchmarks.md#contiguous-and-non-unit-stride-coverage-2026-07-23`.
- re-open trigger: n/a.

## 2026-07-23 Non-unit-stride reduction audit

- risk: none (closed) — an order-preserving four-way generic loop candidate
  was measured (not a significant improvement, p=0.06) and removed rather
  than retained as speculative optimization; existing zero-copy row-walk
  retained.
- evidence: numbers in
  `docs/benchmarks.md#non-unit-stride-reduction-audit-2026-07-23`.
- re-open trigger: a working profiler or an independent measured kernel
  model, before any further strided-reduction change.

## 2026-07-22 Sparse LU native-view boundary

- risk: none (closed) — `SparseLuSolver::solve_view` over `ArrayView1`
  landed (`crates/leto-ops/src/application/sparse/lu_sparse/solver.rs`);
  legacy `&[T]`/`Vec<T>` method routes through it; CFDrs migrated off the
  copy-in/copy-out boundary.
- evidence: provider/consumer value-semantic regression tests at merge.
- re-open trigger: n/a.

## 2026-07-20 Decomposition SIMD-dispatch gap

- risk: none (closed for the shipped kernels) — Cholesky/SVD/udu inner
  reductions converted to `dot_slice`; QR panel reflector axpy investigated
  and correctly kept scalar (short/shrinking slices regress under SIMD).
- evidence: per-kernel deltas, the long-vs-short-axpy meta-pattern, and the
  still-open full_piv_lu/bunch_kaufman/col_piv_qr follow-ups in
  `docs/benchmarks.md#decomposition-kernel-simd-dispatch-2026-07-20`.
- re-open trigger: n/a here — open follow-ups filed as backlog
  `LETO-DECOMP-AXPY-FOLLOWUPS-2026-09-27`. The hermes CSR-SpMV lead noted in
  this entry is hermes's own concern, not filed on this board.

## 2026-07-20 SpMV bounds-check elision (Krylov kernel)

- risk: none (closed for the shipped elision) — CSR/CSC per-nonzero bounds
  checks collapsed to per-row via `row_ptr.windows(2)`; bitwise-identical
  output (pure refactor).
- evidence: −14%/−19%/−27% (CSR, n=4096/65536/1<<20) and −24%/−16% (CSC,
  n=4096/65536); full numbers and the rejected `get_unchecked` gather
  candidate in
  `docs/benchmarks.md#spmv-bounds-check-elision-krylov-kernel-2026-07-20`.
- re-open trigger: n/a here — the blocked `usize`->`u32` CSR index-width
  lever is filed as backlog `LETO-CSR-INDEX-WIDTH-2026-09-27`.

## 2026-07-20 Blocked LU cache-resident regression

- risk: none (closed — reverted, never shipped a regression) — a
  right-looking blocked (BLAS-3) LU regressed at n=256/512 on this host's
  36 MiB L3 (unblocked SIMD axpy already runs at cache bandwidth below
  n≈1200).
- evidence: numbers and the required re-entry conditions in
  `docs/benchmarks.md#blocked-lu-cache-resident-regression-2026-07-20`.
- re-open trigger: filed as backlog `LETO-BLOCKED-LU-L3-GATE-2026-09-27`
  (cache-aware gate before any retry).

## 2026-07-18 Eunomia 0.4 provider refresh

- risk: none (closed, superseded) — eunomia is now 0.8.0
  (`Cargo.toml`), well past the 0.4.0 this entry recorded.
- evidence: current manifest.
- re-open trigger: n/a.

## 2026-07-18 Eunomia complex oracle ownership

- risk: none (closed) — `leto-ops` test oracles bind to
  `eunomia::{Complex, Complex32, Complex64}`; no direct `num-complex`
  manifest dependency exists today (re-verified 2026-09-27).
- evidence: current manifest search.
- re-open trigger: n/a. The residual "external nalgebra/ndarray test
  oracle" concern this entry raised (`LETO-EXTERNAL-ORACLE-1`, never filed)
  is superseded by ADR 0017's deliberate decision to keep `ndarray`/
  `nalgebra` as dev-dependency oracles — not an open gap.

## 2026-07-17 CFDrs sparse direct factorization gap

- risk: filed as backlog `LETO-SPARSE-DIRECT-1` — Leto's sparse LU is
  pivot-free and routes pivoting systems to the dense path, so CFDrs
  retains a third-party solver for its post-GMRES-stagnation tier.
- evidence: see the backlog item.
- re-open trigger: closes when `LETO-SPARSE-DIRECT-1` merges.

## 2026-07-15 Provider default-branch convergence

- risk: none (closed) — manifest follows Mnemosyne/Moirai/Hermes/Eunomia/
  Themis default branches; the locked provider-duplicate scan was empty at
  merge.
- evidence: focused fmt/Clippy/nextest/rustdoc gates passed at merge.
- re-open trigger: n/a. Downstream Hephaestus/Apollo lock convergence is
  their own board's concern.

## Layer boundary decision

- risk: none — promoted to ADR 0034 (Accepted, retroactive/as-built).
- evidence: `docs/adr/0034-layer-boundary-decision.md`.
- re-open trigger: n/a; revise ADR 0034 in place if the boundary changes.

## B. Gaps vs nalgebra (linear algebra)

- risk: none — this table is superseded by
  `docs/completeness/parity_matrix.md` and `docs/completeness/PLAN.md`,
  which explicitly overrides this entry's consumer-driven policy and
  re-opens several routines this entry recorded as permanently excluded.
- evidence: `docs/completeness/PLAN.md` §1 states the supersession.
- re-open trigger: n/a; consult the parity matrix for current linalg gap
  status, not this file.

## D. Residual Risk Register

- risk: none (closed) — this section recorded five point-in-time audits
  (2026-06-15 v0.24.0 status, 2026-06-23 matmul offset-routing/Tree-Borrows
  soundness sweep, 2026-07-02 scalar SSOT audit, 2026-07-04 layout serde
  rank gap, 2026-07-05 CR-4 scalar SSOT rebind), all resolved at the time
  and re-verified current 2026-09-27: `Scalar: NumericElement` /
  `RealScalar: Scalar + FloatElement + ...` still hold
  (`crates/leto-ops/src/domain/{scalar/contract,real}.rs`), and no stray
  `target_ag`/duplicate target tree exists under `D:/atlas`.
- evidence: full narrative in git history at this file's pre-2026-09-27
  revision; each audit's PR/commit is cited inline there (`git log -p --
  gap_audit.md` on a commit predating this compaction).
- re-open trigger: n/a. The 2026-06-23 matmul parallel-matmul Tree-Borrows
  soundness argument is standing evidence, not an open risk — re-derive
  only if `batched_matmul`'s disjointness guard changes.

## Leto rank-deficient singular-values parity

- risk: none (closed) — `singular_values` split from `svd_decompose`;
  diagonalizes the Gram matrix and maps near-zero eigenvalues to zero for
  finite rank-deficient inputs.
- evidence: value-semantic tall/wide rank-deficient tests at merge; no
  machine-checked proof performed.
- re-open trigger: n/a.

## Leto wide thin SVD parity

- risk: none (closed) — `svd_decompose`/`singular_values` generalized to
  all full-rank thin SVD shapes (wide via `A·Aᵀ`, `V = Aᵀ·U·Σ⁻¹`).
- evidence: value-semantic reconstruction/orthonormality tests at merge; no
  machine-checked proof performed.
- re-open trigger: rank-deficient wide inputs remain explicit errors until
  a rank-revealing SVD contract covers them (tracked in the parity matrix,
  not here).

## Leto 64² singular-values disparity

- risk: none as an open item — fully superseded by ADR 0012, which contains
  this entry's phase attribution, the dqds prototype-and-revert, and the
  later batched-reflector win (bidiag 1.72x -> ~1.40x nalgebra) in far more
  detail than this entry ever held.
- evidence: `docs/adr/0012-dqds-values-only-singular-values.md`.
- re-open trigger: n/a here; ADR 0012 states its own re-open gates for a
  scoped dqds/`dlasq4` [major] item.

## 2026-08-13 leto-ops criterion baselines

- risk: none (reference data) — relocated to `docs/benchmarks.md` 2026-09-27.
- evidence: criterion medians + 95% CI, harness `crates/leto-ops/benches/kernels.rs`.
- re-open trigger: n/a; see `docs/benchmarks.md` for the live gate baselines
  and the do-not-retry rejected-optimization list.

## 2026-09-26 Board narrative drift (backlog.md / gap_audit.md)

- risk: none (closed 2026-09-27) — all ~24 legacy entries this drift
  produced are now compacted to the risk/evidence/re-open-trigger/owner
  schema (`LETO-GAPAUDIT-ENTRY-COMPACTION`); `gap_audit.md` line count
  dropped from 664 to under 250.
- evidence: this file's git history for the pre-compaction text; per-entry
  numerical evidence relocated to `docs/benchmarks.md` and ADR 0012/0027/
  0034 rather than dropped.
- re-open trigger: `wc -l gap_audit.md` past 900, or entries again
  exceeding ~5 lines without a recurring compaction pass.

## 2026-09-26 Stack-owned source-identity pre-push check fails on lockfile pushes

- risk: `atlas-build-identity.py` (stack-owned) runs `cargo --locked` from
  `repo_root`, whose ancestor config discovery applies the `[patch]`
  overlay, which wants to rewrite the lock `--locked` forbids — fails on
  every push touching `Cargo.lock` from a member's main tree.
- evidence: reproduced twice (PR #255); confirmed fixed for lane pushes
  (`pre-push: lane of an overlaid member; gating outside the stack
  overlay`, verified on PR #256).
- re-open trigger: closes when atlas#314 lands and a main-tree
  `Cargo.lock` push verifies without `SKIP_LOCAL_GATE`. Owner: atlas (meta).
