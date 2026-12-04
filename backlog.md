# Leto backlog

[Atlas v1 dependency backlog and release checklist](docs/atlas-v1-handoffs.md)

<a id="leto-stable-qualification"></a>
## LETO-STABLE-QUALIFICATION — Leto workspace to v1.0.0 [major] — todo
- priority: correctness; milestone: M-1.0
- needs: M-array-core; M-ops-linalg; the sprint exits below
- basis: [`76e91803fabf`](https://github.com/ryancinsight/leto/commit/76e91803fabff287a68c1af910d8c61f4d001e85), re-validated 2026-12-04: package table against the manifests (`leto` and `leto-ops` 0.52.1, `leto-python` 0.46.2), the release tags and the crates.io and PyPI indexes
- scope: `crates/leto`, `crates/leto-ops`, `crates/leto-python`, `docs/`, `backlog.md`, `backlog/milestones.md`
- outcome: qualify the stable Rust array and numerical surfaces under [ADR 0037](docs/adr/0037-release-scope-1-0.md), and the independently versioned Python bindings through PyPI. Record each owned Atlas contract and its evidence before advancing the matching release.
- acceptance: each version exits through its series row below and the standing [milestone exits](backlog/milestones.md). Run final gates on the tagged source and confirm registry receipts and clean downstream installs.
- next step: take `LETO-REGISTRY-SCALAR-PROVIDER` (the 0.52.1 qualification), `LETO-SPARSE-BASELINES-2026-12-04` and `LETO-SPARSE-LU-SINGULAR-CONTROL-2026-12-04`; `LETO-STANDALONE-PACKAGING-2026-12-04` reopens once `leto` and `leto-ops` 0.52.1 are published. File Python 0.46.2 from its series row before starting it. Finish the current patch series before either sparse migration or Python API expansion.

### Current package baseline

| Package | Manifest at reviewed main | Last release with corroborating evidence | Responsibility |
| --- | --- | --- | --- |
| `leto` | 0.52.1 (workspace version) | [0.52.0](https://github.com/ryancinsight/leto/releases/tag/crate-leto-v0.52.0) (release and cached registry archive) | Owned arrays and views, layout, storage, typed geometry and sparse representation |
| `leto-ops` | 0.52.1 | [0.52.0](https://github.com/ryancinsight/leto/releases/tag/crate-leto-ops-v0.52.0) (release and cached registry archive) | Array kernels, reductions, dense decompositions and sparse numerical algorithms |
| `leto-python` | 0.46.2 | [0.46.1](https://github.com/ryancinsight/leto/releases/tag/leto-python-v0.46.1) (release and the PyPI receipt recorded in the gap audit) | NumPy-facing bindings and wheel distribution. Cargo sets the version, PyPI publishes the distribution and users import `leto_python`. |

Recheck live registry versions and artifact hashes at the first exit. The Rust
archives were checked against the local registry index. Later live registry
state still needs verification. The [gap audit](gap_audit.md) retains the
historical numerical findings and the Python release receipt.

### Incremental release sprints

`X` is the major, `Y` the minor and `Z` the patch in `vX.Y.Z`. Each
active minor has individually scoped sprints from `.0` through `.9`. If
a release gate still needs work, schedule `.10`, `.11` and further patches in
order. New minors start at `.0` after the preceding series passes its exit.
Use the minor's `.0` for new public capability or a reviewed pre-1.0 API
change. Use patches for compatible implementation work, fixes, measurement
and qualification. A patch sprint may qualify an existing version or close
with an evidence-only decision. Publish only candidates with a releasable
change, using the next available patch number. Record the actual release
beside the planned checkpoint if it differs.

The current Rust `0.52` line and Python `0.46` line start from the existing
history. Python is a separate PyPI distribution through `0.48.x`. The
three packages converge at the stable `1.0.0` cohort. The
board items hold the work of the current series; a later series carries only
its row below until it becomes current and its sprints are filed as items.

| Minor series | Primary outcome | Dependency and exit |
| --- | --- | --- |
| Leto and Leto Ops 0.52.x | Qualify the current provider graph and existing behavior. | Reconcile release receipts, exact-head regressions and Atlas conformance. Inventory both sparse families and review ADR 0041. |
| Leto and Leto Ops 0.53.x | Move CSR/CSC/COO storage and views to the accepted canonical boundary. Then harden conversions, ownership and allocation. | ADR 0041 and downstream reviews precede migration. Exit with both original test suites, consumer migration and view/product allocation evidence. Verify fixed- and runtime-rank layout equivalence against a simple index oracle over generated layouts. Preserve the [core allocation baseline for owned compressed edits](docs/benchmarks.md#sparse-conversion-and-edit-allocation-baselines). |
| Leto Ops 0.54.x | Ship sparse partial pivoting. Harden factor reuse, errors, fill, numerical range and low-precision factorization evidence. | Canonical storage precedes the pivoted path. Exit with a pivot-required case above order 2,048, independent backward error, factor/route evidence and memory measurements. |
| Leto 0.54.x and Leto Ops 0.55.x | Decide and qualify checked sparse index widths and sparse kernel scaling. | Measure the accepted sparse solver first. ADR 0038 governs the migration and the overturning criteria. Requalify finite-range SpMV with cancellation, Complex payloads and non-contiguous vectors against a stored-order reference on the scalar and SIMD routes. Record an evidence-only exit if the proposal is overturned. |
| Leto 0.55.x and Leto Ops 0.56.x | Close admitted host-array and numerical semantics, including nonnumeric, structured and masked cases. | Use Eunomia's descriptor, promotion and cast policy. Map each admitted capability to a test and close the declared host parity denominator. |
| Leto 0.56.x and Leto Ops 0.57.x | Verify interoperability, downstream adoption and the Rust release matrix. | Owned host behavior precedes dispatch, lifetime and admitted native interfaces. Freeze only after downstream builds against released packages and Atlas signs off on the qualification record. |
| Python 0.46.x | Qualify the existing wheels and observable binding behavior. | Match manifest, tag and registry receipts. Prove native and extension linkage, a cold install and the real NumPy/wheel coverage matrix. |
| Python 0.47.x | Close admitted rank, layout, dtype and numerical behavior through the Rust substrate. | Use qualified Rust layout and scalar behavior. Exit with installed-wheel differentials and documented copy and exception semantics. |
| Python 0.48.x | Qualify admitted Python protocols, release artifacts and compatibility. | Depends on the Rust interop and provider ownership decisions. Complete the PyPI candidate and freeze the supported Python ABI and NumPy matrix. |
| Beta, RC and stable | Qualify and publish the 1.0.0 cohort. | Require exact-source evidence. Publish Rust upstreams before dependents, then verify Python and cold downstream resolution before moving the Atlas pin. |

### Source review and implementation order

| Finding | Consequence for the sprint plan |
| --- | --- |
| Core exposes no raw compressed-buffer constructor or compressed view. `CooArray::from_triplets` takes bundled triplets without checking bounds. `CsrArray::from_coo` requires row/column order and `CscArray::from_coo` normalizes to column/row order. Both assume in-bounds coordinates. Ops `CooMatrix::from_triplets` checks lengths and bounds. Ops CSR and CSC `from_parts` and `from_slices` share strict ordering and pointer validation. | Port the [Ops compressed-parts fixtures](crates/leto-ops/src/application/sparse/validation_tests.rs) when moving storage under ADR 0041. Preserve the core assembly contracts and the Ops owned/borrowed error parity. |
| Core `CsrArray::from_coo` consumes sorted triplets and stores each entry. Ops COO compression sums equal coordinates in insertion order and drops zero sums. Ordered input uses no index permutation. Large unordered input groups by the compressed axis and uses original positions to break ties. The core duplicate-policy helper also exposes keep-last behavior. Ops raw CSR construction shares validation with borrowed views. | Freeze value, count, accumulation order and ownership semantics separately for every constructor. Use order-sensitive duplicate cancellation and an asymmetric rectangular matrix to distinguish conversion from transposition. Move validation once under ADR 0041. Preserve logical indexing across dense input strides and the [opposite-order allocation baseline](docs/benchmarks.md#sparse-conversion-and-edit-allocation-baselines) during migration. Carry over the [core COO orientation and bit-preservation fixtures](crates/leto/src/infrastructure/sparse/conversion_tests.rs) and the [compressed-to-COO peak allocation baseline](docs/benchmarks.md#sparse-conversion-and-edit-allocation-baselines). [Core conversion](crates/leto/src/infrastructure/sparse/convert.rs) · [Ops assembly](crates/leto-ops/src/application/sparse/coo.rs) |
| Sparse LU routes a required swap to dense factorization after the merged correctness repair. That is observable in the owned and borrowed dispatch paths. The local source already has the split sparse test modules linked to the still-open oversized-file finding. | Recheck the Atlas ratchet on the exact candidate before withdrawing the waiver. Test the handoff now, then separately prove native pivoting, factor reuse, failure classification and sparse memory scaling. [#338](https://github.com/ryancinsight/leto/issues/338) · [#443](https://github.com/ryancinsight/leto/pull/443) · [Solver](crates/leto-ops/src/application/sparse/lu_sparse/solver.rs) |
| The low-precision threshold test landed. The symmetric QR tally proposal reports zero of seven Bf16 cases with informative residual and orthogonality bounds. Pivoted QR and larger-order evidence are separate work. | Record per-site coverage for F16, Bf16, f32 and f64; require an independent a-posteriori check for a vacuous case. Preserve tolerance, convergence and error-unit contracts. [#448](https://github.com/ryancinsight/leto/pull/448) · [#450](https://github.com/ryancinsight/leto/pull/450) |
| The Python bridge currently requires C-contiguous arrays at its borrowed input boundary. `sum_dyn` dispatches f32 ranks 1–6. The wheel workflow runs `test_wheel_contract.py`; the broader NumPy/SciPy differential suite is separate. | Test current rejection and numerical guarantees in 0.46.x. Add a regression for shapes `(0, 2, 3) @ (1, 3, 4)`. NumPy 2.4.5 returns `(0, 2, 4)`. The current wrapper sizes the output to one batch and the Rust shape check rejects the zero-batch operand in that path. Qualify any support expansion in 0.47.0 or 0.48.0, then exercise it on installed wheels. Build a valid lifetime/borrow contract before exposing generalized strided or protocol inputs. [Bridge](crates/leto-python/src/numpy_bridge.rs) · [Bindings](crates/leto-python/src/elementwise.rs) · [Wheel workflow](.github/workflows/python-release.yml) |
| Minimal-feature CI uses `--no-default-features` and core still exposes std-backed code. The public feature and platform durability claims need a dedicated audit. | Test the actual minimal and alloc feature profiles. Qualify any freestanding/no-std promise on a real target before documenting it as supported. [CI](.github/workflows/ci.yml) · [Core manifest](crates/leto/Cargo.toml) |

### Provider and consumer dependencies

| Dependency or consumer | Contract and required evidence | Earliest qualification |
| --- | --- | --- |
| Eunomia, Aequitas, Mnemosyne, Melinoe, Hermes, Moirai and Themis | Resolve one coherent type and allocator graph from published sources. Exercise typed spacing and storage, SIMD/scalar equivalence, serial/parallel results and topology fallback. | Rust 0.52.x for graph and baseline; later sprints for affected surfaces |
| Prometheus | It builds species-by-reaction CSC through COO. Preserve ascending species per reaction, `νr` and mass balance `νᵀM` for a rectangular case. | Rust 0.53.x |
| Athena, CFDrs and Electra | Athena's direct tier uses `SparseLuSolver`. CFDrs exports a CSR alias and needs a direct path after GMRES. Electra supplied the row-pivot false-singularity case. Rebuild each caller and compare a manufactured residual or exact MNA reference as applicable. | Rust 0.53.x for storage and Rust Ops 0.54.x for solver routing |
| Apollo and Coeus | Apollo's FFT/layout path needs correct strided gather/scatter and bounded warmed allocations. Coeus consumes broadcast, reshape and permutation through Leto's layout contract. Run consumer-owned round trips and compare copy and allocation behavior. | Rust 0.53.x for core layouts and 0.56.x/0.57.x for release |
| Atlas parity and integration | Reconcile the feature, symbol and case inventory against the active Atlas ownership map. Each owned case requires a first-party implementation, an independent oracle and an exact-revision result. Review relative provider release order and prove the final gitlink against the released graph. | Define baseline in 0.52.x; qualify by Rust 0.56.x/0.57.x and 1.0.0 |

The [Atlas repository qualification record](https://github.com/ryancinsight/atlas/blob/17b0124a7548ad81e817284afc5cb115c1d1bc78/docs/parity/repositories.json)
requires complete owned host-array semantics and interoperability. The
local [comparison matrix](docs/completeness/parity_matrix.md) is a seed.
Track each admitted reference capability through a native implementation,
a case ID, an independent oracle and an exact-revision result. Coordinate
scalar and casting policy with Eunomia, quantity contracts with Aequitas,
memory and lifetime ownership with Mnemosyne/Melinoe, SIMD with Hermes,
parallelism with Moirai and topology with Themis. Keep higher-level solver,
tensor/AD and device ownership aligned with Athena, Coeus and Hephaestus.
Resolve open ownership or admission questions before beta.

<a id="LETO-REGISTRY-SCALAR-PROVIDER"></a>
## LETO-REGISTRY-SCALAR-PROVIDER [major]
- status: todo; priority: correctness; milestone: M-array-core; needs: none
- basis: 76e91803fabff287a68c1af910d8c61f4d001e85
- scope: `Cargo.toml` (`[workspace.dependencies]` `aequitas`, `eunomia`, `hermes-simd`), `crates/leto/Cargo.toml`, `crates/leto-ops/Cargo.toml`, `docs/adr/0040-registry-scalar-provider.md`
- outcome: the published `leto` and `leto-ops` 0.52.0 resolve one published scalar identity with Aequitas.
- evidence: the registry index (looked up 2026-12-04) lists `hermes-simd` 0.10.0 and `leto` and `leto-ops` 0.51.0 and 0.52.0; 0.51.0 requires `aequitas` ^0.4.0 and 0.52.0 requires ^0.5.0, both with `eunomia` ^0.12.1. Outside the overlay `cargo package --locked -p leto` exits 0; `-p leto-ops` stops because `leto ^0.52.1` is unpublished. No fresh-consumer resolution has been run.
- acceptance: [ADR 0040](docs/adr/0040-registry-scalar-provider.md); a fresh consumer of the registry's `leto` and `leto-ops` shows one `eunomia` and one `aequitas` identity in `cargo tree -d`, and both archives match their registry checksums.
- next step: resolve that consumer outside the Atlas overlay and record the tree.

<a id="LETO-DIGAMMA"></a>
## LETO-DIGAMMA [minor]
- status: blocked; priority: verification; milestone: M-array-core; needs: none; integrator: pi:01a1885f-3f38-73dd-a2f0-7e3fde63b66a
- Blocker: `leto-ops` 0.47.0 publication waits on `moirai-runtime` 0.11 on
  crates.io, and the Coeus optional backend capability belongs to its owner.
- Re-open trigger: the pending publisher reports the cohort published, or the
  Coeus owner lands the backend capability.
- Outcome: `DigammaOp` is a zero-sized `UnaryOp<T: RealScalar>` marker that
  calls Eunomia's single `FloatElement::digamma`; Leto keeps its layout-aware
  traversal, so contiguous, strided, offset, transposed and empty views stay
  copy-free and no scalar formula is duplicated in Leto.
- Delivered: provider delegation, the `leto`/`leto-ops` 0.47.0 cohort, the
  design note and the acceptance regressions. The design note is the contract:
  [digamma](docs/design/digamma.md).
- Evidence: analytic half/integer anchors, transposed input and output, empty
  shapes, signed zeros, poles, special values and native doubles outside the
  f32 range, each executed against the provider's own scalar contract.
- Provider: Eunomia 0.11.0 is published and 0.12.0 follows it. Leto keeps
  `>=0.11.0, <0.12.0` because Aequitas 0.3.1 caps the same cohort; a wider
  Leto range resolves two Eunomia versions in one packaged graph and fails the
  packaging verification, so the cohort moves together.
- Hardware remains partial until Hephaestus implements and validates its own
  device kernels; CPU results cannot establish device parity.

# Leto Work Backlog — [SpMV finite-range recovery (0.46.3)](backlog/leto-spmv-finite-range-20261020.md)

<a id="LETO-SPARSE-FORMAT-CONSOLIDATION-2026-11-13"></a>

## LETO-SPARSE-FORMAT-CONSOLIDATION-2026-11-13 — Two sparse format families, `leto::*Array` and `leto_ops::*Matrix` [arch] — todo
- priority: tightening; milestone: M-array-core
- needs: none
- basis: d2206475
- scope: `crates/leto/src/infrastructure/sparse/`, `crates/leto-ops/src/application/sparse/`, the `leto` crate-root re-exports, and every consumer of the retired family
- Evidence: at d2206475 `git grep -l -E '\b(CsrArray|CscArray|CooArray)\b'` over `*.rs` finds 7 files, all in `leto`, and one consumer file (prometheus `src/stoichiometry.rs`); `\b(CsrMatrix|CscMatrix|CooMatrix)\b` finds 42, all in `leto-ops`. `leto-ops` depends on `leto`. ADR 0028 (Accepted) governs the `*Array` family and ADR 0034 puts narrow CPU CSR kernels in Leto, so the survivor is a decision, not a default.
- Outcome: one sparse format family. An ADR (new, or a revision of ADR 0028) records the survivor and why; the retired structs, their tests ported, every in-repo caller and the `*Array` consumer migrate in the same slice, with no alias or adapter.
- Acceptance: `git grep -n -E 'pub struct (Csr|Csc|Coo)(Array|Matrix)\b' -- crates` lists one family; each retired test case runs against the survivor; prometheus builds against it.
- Next step: review [proposed ADR 0041](docs/adr/0041-canonical-sparse-storage.md) against both families’ APIs, test suites and the Prometheus consumer before starting migration.

<a id="LETO-CSR-INDEX-WIDTH-2026-09-27"></a>

## LETO-CSR-INDEX-WIDTH-2026-09-27 — Narrow sparse index storage from usize to u32 [major] [arch] — todo
- priority: tightening; milestone: M-array-core
- needs: LETO-SPARSE-FORMAT-CONSOLIDATION-2026-11-13
- basis: d2206475
- scope: `crates/leto-ops/src/application/sparse/` and `crates/leto/src/infrastructure/sparse/` (public format change); every consumer of the `&[usize]` accessors
- Delivered: [ADR 0038](docs/adr/0038-csr-index-width.md) (Proposed): decision, the derived `f64` ceiling `1.308×` on `bench_spmv`, two unverified hypotheses about what binds SpMV, and the migration consequences.
- Outcome: migrate the surviving format's CSR, CSC and COO to `I: SparseIndex = u32` with checked entry, then every in-repo caller, in one slice per format.
- Acceptance: count-level `fits::<I>` boundary tests; `u32` and `u64` results bitwise equal on the sparse suites; `bench_spmv` at 1<<20 gives a ratio interval with lower bound above 1 and not wholly above `1.308`, and `bench_csc_spmv` at 1<<20 a lower bound above 1 (ADR 0038, Verification plan), else the ADR's overturning clause applies.
- Next step: accept or redirect ADR 0038, then migrate `leto-ops` CSR with its callers.

<a id="LETO-BLOCKED-LU-L3-GATE-2026-09-27"></a>

## LETO-BLOCKED-LU-L3-GATE-2026-09-27 — Cache-aware gate for blocked (BLAS-3) LU [patch] — todo
- priority: tightening; milestone: M-array-core
- needs: none
- scope: `crates/leto-ops/src/application/linalg/lu/decompose.rs`, `crates/leto-ops/benches/kernels.rs`
- Evidence: the 2026-07-20 blocked-LU experiment (`docs/benchmarks.md#blocked-lu-cache-resident-regression-2026-07-20`) measured a right-looking blocked LU as a regression at n=256/512 on a 36 MiB-L3 host, because unblocked SIMD axpy already runs at cache bandwidth below `n ≈ 1200`; it was reverted, not deleted from history.
- Outcome: a blocked LU gated on `working_set > l3_bytes` (reusing the parallel policy's cache-aware threshold) that never regresses cache-resident sizes and wins past the LLC, with trailing-update copies eliminated via matmul into strided views.
- Acceptance: `lu_scaling` shows no regression at any cache-resident `n`, and a measured win past `l3_bytes` on a quiet host.
- Next step: instrument `working_set > l3_bytes` as the routing predicate before reintroducing the blocked path.

<a id="LETO-SPARSE-DIRECT-1"></a>

## LETO-SPARSE-DIRECT-1 — Sparse LU with partial pivoting past the dense route [feature] — todo
- priority: feature; milestone: M-ops-linalg
- needs: none
- basis: b738a4e2
- scope: `crates/leto-ops/src/application/sparse/{lu_numeric/,lu_symbolic.rs,lu_sparse/}`
- Evidence: delivered at b738a4e2 are `SparseLuSolver` (CSR, generic scalar, natural or AMD ordering, dense dispatch) and `examples/poisson_sparse_lu_accuracy.rs`, which exits 0 with a backward error of 9.2e-17 against its derived 3.4e-13 bound; 37 `lu_sparse`, `lu_numeric`, `lu_symbolic` and `amd` lib tests pass, among them `factor_random_sparse_n64_diff_dense` and `solver_is_generic_over_f32`. The sparse factorization is pivot-free: a matrix needing partial pivoting takes the dense route (`SMALL_SWITCH_DEFAULT` doc, test `owned_factor_falls_back_to_dense_when_pivoting_required`), and `max_size` (default 2048) rejects larger orders.
- Consumer: CFDrs keeps a third-party solver for its direct-after-GMRES tier until Leto offers this (`repos/CFDrs/gap_audit.md`, entry 2026-07-17); the failure-mode-independence requirement stands.
- Outcome: a generic sparse LU whose pivoting path stays sparse, so a pivoting-required system above the dense limit solves without an iterative fallback or dense materialization.
- Acceptance: a pivoting-required CSR system of order above 2048 solves with a residual below its derived backward-error bound; parity with the dense route at orders both reach.
- Next step: locate the authoritative reference algorithm for sparse LU with partial pivoting and its domain of validity before implementation.

<a id="LETO-LOW-PRECISION-FACTOR-ORACLE-2026-09-25"></a>

## LETO-LOW-PRECISION-FACTOR-ORACLE-2026-09-25 — Bf16 and large-order factor bounds are vacuous across the scans [patch] — todo
- priority: verification; milestone: M-array-core
- needs: none
- basis: beebc302c3e6b676860e21c6184bd5ebffbe03c3
- scope: `crates/leto-ops/tests/ops/backward_error/`, `coverage.rs`, `col_piv_qr.rs`, `scale_range/pivoted_qr.rs`; the id is cited at `schur/skew_ties.rs`
- Evidence: `gamma_tilde` is Higham and Mary, SIAM J. Sci. Comput. 41(5), 2019, Theorem 2.4, eqs. 2.1, 2.3 (MIMS EPrint 2018.33; journal pages from citing literature), `PROBABILISTIC_LAMBDA` 7. Delivered: `coverage.rs` tallies the SVD and Schur residual and orthogonality sites per format over the scan (F16 162 cases, Bf16 1506) and large-order bands, and requires every unasserted case to derive its bound at least 1 from its own rounding counts (`E(N_r) + 2 ln(1 + √m·expm1(E(N_v))) ≥ ln 2`, `E = ln(1 + γ̃)`). Tallies (asserted, vacuous), scan: F16 SVD (162, 0), Schur residual (148, 14), Schur orthogonality (162, 0); Bf16 SVD (0, 1506), Schur residual (0, 1506), Schur orthogonality (272, 1234); large orders: F16 (0, 12) and Bf16 (0, 6) at every site. They equal the b738a4e2 probe, which placed the 14 vacuous F16 Schur-residual cases at n = 8 and the 272 asserted Bf16 Schur-orthogonality cases at n = 2 and 3 (orders are not tabulated by the test). Symmetric QR is tallied in `symmetric_qr/mod.rs` (seven factorizations per format, the residual and orthogonality sites alike): F16 (6, 1), Bf16 (0, 7), f32 and f64 (7, 0); its residual composes `(1 + η)(1 + 2d) − 1` with `d = γ̃_{N_v}` and the deflation floors `(m − 1)·ln(1 + ε)`, the dense sites `(1 + η)(1 + d)² − 1` with `d = √m·γ̃_{N_v}` (`coverage.rs` module documentation). Not yet counted: pivoted QR (F16 2 of 2, Bf16 0 of 2, the PR 415 figures). `col_piv_qr.rs` `assert_contract` asserts only the deterministic residual bound and `2e + e²`, with no `col_piv_qr_tilde` branch, while `scale_range/pivoted_qr.rs` falls back to `col_piv_qr_tilde`; tallying the first needs its probabilistic branch added first.
- Bound: at `u = 2^-8` and `λ = 7`, `γ̃_k < 1` holds exactly for `k ≤ 624` (pinned by `coverage.rs`; the first-order `λ√k·u < ln 2` gives 642 and is necessary only); one length-3 reflector costs 24 (`γ̃_24 = 0.144`). At the current per-entry counts the Bf16 SVD and Schur-residual cases all derive vacuity.
- Outcome: for each F16 and Bf16 factor site (SVD, Schur, symmetric QR, pivoted QR) in the scan band and the large-order band, the residual and orthogonality are asserted by an oracle informative there, or the site is recorded vacuous by its derived rounding count and covered by the a-posteriori certificates; the original alternative is the deterministic bound at an instrumented transformation count.
- Acceptance: a counting test covers pivoted QR as `random_families_converge_accurately_at_every_normal_magnitude` covers SVD and Schur and `symmetric_eigen_qr_factor_sites_are_asserted_or_derived_vacuous` covers symmetric QR: per (format, site) the asserted and vacuous tallies, each vacuous case deriving its bound at least 1; `PROBABILISTIC_LAMBDA` stays 7 (a smaller `λ` raises the per-product failure probability `2exp(-λ²(1-u)²/2)`, a larger one widens the bound); no tolerance widening.
- Next step: tally pivoted QR (`col_piv_qr.rs`, `scale_range/pivoted_qr.rs`) through `Coverage::record` with its own `Site` derivation (`η + √m·η(1 + η)`, `col_piv_qr_tilde`); then instrument the per-entry rounding count of the Bf16 Francis and Golub-Kahan paths and tabulate the orders at which `γ̃` falls below 1.

<a id="LETO-OUTPUT-ZEROFILL-COST"></a>

## LETO-OUTPUT-ZEROFILL-COST — Confirm the zero-fill cost of the allocating kernels on isolated cores [patch] — todo
- priority: tightening; milestone: M-array-core
- needs: none
- basis: bd349c5e
- scope: `crates/leto-ops/benches/output_allocation.rs`, `embedding_gather`, `reduce_axis`, `topk_axis`, `triangular`, `ray_line_integrals`
- Evidence: [ADR 0039](docs/adr/0039-zero-initialized-output-storage.md) replaced `VecStorage::uninit` with zero-filled output storage. Its A/B wall-clock run under 29-100% peer load is discarded as invalid, since the spread inside one binary exceeds any effect, so the cost is neither established nor excluded.
- Outcome: per operation, the B/A median ratio with a confidence interval from isolated cores or instruction and cache counters, recorded in ADR 0039. A ratio above the noise bound on a hot path opens the typed `MaybeUninit` route (`refs/pull/360/head`) as sliced items.
- Acceptance: ADR 0039 carries the measured ratio and interval for each of the five operations at a recorded host load.
- Next step: run `cargo bench -p leto-ops --bench output_allocation` on a quiet host against `bd349c5e`.

<a id="LETO-MIRI-GATE-2026-09-10"></a>

## LETO-MIRI-GATE-2026-09-10 — Widen the Miri gate past the storage substrate and the reduction output [patch] [safety] — todo
- priority: verification; milestone: M-array-core
- needs: none
- basis: b738a4e2
- scope: `.github/workflows/ci.yml` (`miri` job), `.config/nextest.toml` (`[profile.miri]`), `crates/leto-ops/tests/ops/`
- Evidence: the job runs `leto --lib` and `leto-ops ops_tests -E test(/reduction/)` under both Stacked and Tree Borrows (the `Miri — reduction output` steps of `ci.yml`), the second excluding `parallel_axis_reduction_matches_the_serial_result` (the 40000x8 input exceeds the 600 s profile bound, so Miri covers the serial output path only). The serial route is safe code over zero-filled output storage, so Miri does not reach the `unsafe` raw-pointer writes of the parallel route; `VecStorage::uninit` is removed because it broke the `Vec::set_len` initialization precondition, which no Miri run can observe ([ADR 0039](docs/adr/0039-zero-initialized-output-storage.md)). Measured 2026-09-10 (Windows host, Miri 0.1.0, nightly 2026-08-26): `leto --lib` 130 tests 206 s Stacked, 363 s Tree; `leto-ops --lib` (216 tests), `leto-ops --test ops_tests` (352) and `leto layout_property_tests` each exceed 10 min, so they stay out as unaffordable, not as believed sound.
- Open observations, unconfirmed on Linux: `complex_transpose_allocations` aborts under Miri inside the test's own `CountingAllocator` (Windows `HeapFree`, `GetNumaHighestNodeNumber`); two `leapfrog` tests fail an exact `assert_eq!` under Miri with the native/interpreted float divergence unexplained.
- Outcome: each excluded surface, the parallel route of the reduction output included, joins the job with a measured bound or is closed with the reason it stays out; both borrow models stay (an MN-437 fix passed Stacked Borrows while Tree Borrows still rejected it).
- Acceptance: the `miri` job is green on main under both models over the widened scope; the two observations are confirmed or refuted on `ubuntu-latest`.
- Next step: run `leto-ops --lib` and `ops_tests` under Miri on `ubuntu-latest` with a bounded workload and record per-test time.

<a id="leto-windows-source-identity"></a>

## LETO-WINDOWS-SOURCE-IDENTITY — Regress the older-timestamp source swap in the atlas identity checker [patch] — todo
- priority: verification; milestone: M-array-core
- needs: none
- basis: b738a4e2
- scope: owner is the atlas stack scripts (`scripts/tests/test_atlas_build_identity.py`, `scripts/atlas_build_stale_packages.py`), not a leto path; leto's `.githooks/pre-push` is a stack-synced shim and stays unedited
- Evidence: the 2026-09-07 failure (release reused local `leto-2960c0092a779492` metadata without `transpose_copy`, E0432 in `application/layout/complex/batch.rs:8`, after a primary/lane source swap under one shared target) predates the shim. The shim runs `atlas-build-identity.py`, whose records bind path packages to file digests, so another tree's artifact cannot stand in for this one (`_path_packages` docstring), and one real-cargo test alternates source states under one shared target (`test_a_peer_rerunning_a_build_script_is_not_trusted`, in the `shutil.which("cargo")`-gated `MultiPackageRunTestCase`); `test_source_transition_cleans_once_and_rebuilds_the_affected_package` is a scripted-build unit test (a Python script writes the source token into a fake rlib under a patched toolchain identity), not cargo. Read at atlas 2b000c51 on 2026-11-13.
- Missing: no `scripts/tests/test_atlas_build_*.py` case gives the incoming source mtimes older than the recorded artifact (the only `os.utime` on a source file, `test_atlas_build_package_source.py:77`, moves its mtime forward), and no check covers an ad hoc `cargo build` outside the hook, the probable path of the 2026-09-07 failure (hypothesis: a local release-profile build; leto has no committed release test gate).
- Outcome: the checker's alternation of two source states of one path package under one shared target is regressed with the incoming state older, and the ad hoc and release-profile build cases are decided in or out of scope; if out, the release-profile reproduction is filed as `correctness`.
- Acceptance: state A builds, then state B whose files carry mtimes older than A's artifact builds; each build exposes exactly its own API and computes its expected values; no cache fork, flag suppression, retries or source workaround.
- Next step: file the regression with the atlas stack scripts board.

<a id="LETO-INPLACE-INTENSITY-GATE-2026-09-01"></a>

## LETO-INPLACE-INTENSITY-GATE-2026-09-01 — `map_inplace` has no cache-residency gate [minor] — blocked
- priority: tightening; milestone: M-array-core
- needs: none
- basis: b738a4e2
- scope: `crates/leto-ops/src/application/unary/traversal.rs`; `map_inplace`'s eager raw-closure behavior and the `_into` and binary gates stay unchanged; no new threshold constant
- Outcome: a typed `unary_map_inplace` that routes through the existing `map_into_gated` policy, so a `UnaryOp` with `COMPUTE_BOUND = false` stays sequential below the cache gate.
- Evidence: `unary_map_into` honors `UnaryOp::COMPUTE_BOUND`; `map_inplace` (`crates/leto-ops/src/application/unary/traversal.rs`) gates on the flat `PARALLEL_THRESHOLD` element count for every op. Measured against a sequential loop over the same slice and closure (36 MiB-L3 AVX2 host, best of 9): ratio 1.00 at 16384-49152 elements, parallel loses at 65536-131072 (f64 4.85-6.44, f32 7.82-9.80) and wins from about 1M elements (0.29 f64, 0.35 f32 at 1048576); a compute-bound `sin` control reads 0.15 at 65536. The LLC-byte model holds on the binary path (naive-parallel break-even 1.57M f64, 2.1M-3.1M f32); the in-place figures do not transfer to it.
- Blocker: no in-stack bandwidth-bound caller of an in-place `UnaryOp` (`AbsOp` and `NegOp` declare `COMPUTE_BOUND = false`); an API without a caller is speculative generality, so the hazard is documented at the call site.
- Re-open trigger: the first bandwidth-bound in-place caller in the stack, or an external report against published `map_inplace`. Re-checked 2026-11-13: no file outside leto imports `leto_ops::map_inplace`; the CFDrs hits are `Field2D::map_inplace` and the kwavers hits `indexed_map_inplace`, a sequential row walk.
- Acceptance: value-identical to `map_inplace` for the same op; a `COMPUTE_BOUND = false` op stays sequential below the cache gate and matches the sequential control within noise across 64 KiB-2 MiB; a `COMPUTE_BOUND` op parallelizes as today; zero allocations after caller storage.

<a id="LETO-HERMES-DISPATCH-UNARY-SCAN-2026-11-24"></a>
## LETO-HERMES-DISPATCH-UNARY-SCAN-2026-11-24 — Unary math and prefix scans bypass Hermes [patch] — todo
- priority: tightening; milestone: M-array-core
- needs: none
- basis: 9d322c397b8096875f8f6a8826a1e218c2d9b33d
- scope: `crates/leto-ops/src/application/unary/`, `crates/leto-ops/src/application/scan.rs`, `crates/leto-ops/src/domain/scalar/contract.rs`
- Evidence: the 0.14.3 hot-kernel audit (legacy Stage C2, retired in leto#439) listed the non-dense strided norm fallback, scans and unary math as not dispatched through Hermes. At 9d322c39 `git grep -n hermes_simd` over `application/unary` and `application/scan.rs` finds nothing, and the `Scalar` slice hooks in `contract.rs` cover elementwise arithmetic, scale, sum, dot, axpy, gemv, tiled gemm and min/max, with none named for unary functions or scans; the strided norm fallback is not re-checked here. The same audit named a Hermes fused square-accumulate kernel, to be pursued only if profiling shows the dot self-alias overhead of `norm_l2` (`Σx²` through Hermes `dot`) is material; no such profile is recorded.
- Outcome: for each of unary elementwise math, prefix scans and the strided norm fallback, the surface routes through a Hermes kernel with a Criterion comparison against its recorded baseline (`docs/benchmarks.md`), or the missing Hermes operation is filed on the Hermes board and cited here with the reason Leto keeps its loop; the profile-triggered fused square-accumulate kernel for `norm_l2` is carried in `docs/benchmarks.md` (Open measured targets) and outlives this item.
- Acceptance: one recorded outcome per surface, each a merged routing change with median and confidence interval or a Hermes board item; the existing value tests pass unchanged.
- Next step: list the `hermes_simd` public operations against `unary/operators/` and `scan.rs` and record which have a provider.

<a id="LETO-ZIP-PROVIDER-SURFACE-CONSUMERS-2026-11-24"></a>
## LETO-ZIP-PROVIDER-SURFACE-CONSUMERS-2026-11-24 — Seven Kwavers-driven zip and coordinate names have no in-stack consumer [major] — todo
- priority: tightening; milestone: M-array-core
- needs: none
- basis: 9d322c397b8096875f8f6a8826a1e218c2d9b33d
- scope: `crates/leto-ops/src/application/zip/{coordinate,fold,map}.rs`, the re-exports in `application/mod.rs`, `application/zip/mod.rs` and `lib.rs`, `crates/leto-ops/tests/ops/structure_ops.rs` and `structure_ops/`
- Evidence: `indexed_map4_inplace`, `indexed_fold`, `indexed_fold_fortran`, `coordinate_map_inplace`, `coordinate_map_plan`, `coordinate_map_plan_inplace` and `CoordinateMapPlan` were added for Kwavers (legacy Stage A0, retired in leto#439). At 9d322c39 `git grep -w` for each name matches only leto-ops sources and tests. On 2026-11-24, on the fetched default branch of all 27 other registered members (each equal to its remote HEAD), the same search finds none of the seven. None has a doctest or example. The retired entry recorded the coordinate plan as unconsumed until Kwavers' focused-test runtime is profiled below 30 s.
- Outcome: each name has a stack consumer, a doctest or example, or is deleted with its tests; deleting a published item is a break batched into the next major.
- Acceptance: `git grep -w` over every member's fetched default branch finds a consumer for each kept name; each deleted name is absent from `crates/`, and the next major's migration notes list it.
- Next step: ask the Kwavers board whether it plans a call site for any of the seven names.

<a id="LETO-FIXED-MATRIX-VECTOR3-MUL-2026-11-24"></a>
## LETO-FIXED-MATRIX-VECTOR3-MUL-2026-11-24 — `FixedMatrix<T, 3, 3> * geometry::Vector3<T>` is claimed but absent [minor] — todo
- priority: feature; milestone: M-array-core
- needs: none
- basis: 9d322c397b8096875f8f6a8826a1e218c2d9b33d
- scope: `crates/leto/src/geometry/operators.rs`, `crates/leto/tests/core/geometry.rs`, the `CHANGELOG.md` line that claims the operator
- Evidence: a retired Stage A0 `[x]` line (leto#439) and `CHANGELOG.md:1050` state the operator exists. At 9d322c39 `git grep -n -E 'Mul<.*Vector' -- crates/leto/src` finds six impls; none has `FixedMatrix` on the left and `geometry::Vector<T, N>` on the right (`Mul<FixedVector<T, C>> for FixedMatrix`, `fixed/matrix/ops.rs:91`, takes the other vector type). No commit reachable from origin/main adds it (`git log -G'Mul<[^>]*Vector'`). CFDrs works around it at `crates/cfd-core/src/geometry/mesh/operations.rs:44` (cbaf26ac).
- Outcome: implement `Mul<geometry::Vector3<T>> for FixedMatrix<T, 3, 3>`, which a consumer needs, rather than retract the claim; the `CHANGELOG.md` line becomes true by delivery. Priority `feature`: nothing computes a wrong value, so not `correctness`, and the operator is new public surface.
- Acceptance: a value-semantic test in `tests/core/geometry.rs`, over `f32` and `f64`, asserts `M * v` for a rotation and a non-symmetric matrix; it fails at the basis because the impl does not exist.
- Next step: add the impl beside `Mul<Vector3<T>> for Isometry3` in `geometry/operators.rs` with the test.

<a id="LETO-GROWTH-GAMMA-TILDE-SSOT-2026-11-16"></a>
## LETO-GROWTH-GAMMA-TILDE-SSOT-2026-11-16 — Write the `γ̃` exponent once in the graded scan [patch] — todo
- priority: tightening; milestone: M-array-core
- needs: none
- basis: beebc302c3e6b676860e21c6184bd5ebffbe03c3
- scope: `crates/leto-ops/tests/ops/coverage.rs`, `crates/leto-ops/tests/ops/backward_error/mod.rs`
- Evidence: `growth` (`coverage.rs:112-115`) repeats the exponent `λ√N·u + N·u²/(1−u)` that `gamma_tilde` exponentiates (`backward_error/mod.rs:119-122`); `growth_matches_gamma_tilde` (`:181`) pins
  one copy to the other within `ROUND_TRIP_ULPS = 8.0` (`:178`). Its doc names five operations, one rounding each and doubled for the libm functions; the judge sums them to 7 (F3), and the sum is 8 only
  if `sqrt` counts as libm, which the doc does not say. `git grep -c 'sqrt() \* u' -- crates/leto-ops/tests` finds the expression at two sites. Once the exponent is shared, a round-trip test checks
  only libm's `ln_1p(exp_m1(x))`, which no leto defect can fail, so the test is deleted, not retained. The crossing test at `:205` calls `growth`. Source: judge on leto#425, F2 and F3; leto#426, F1.
- Outcome: the exponent is written once, and no tolerance constant lacks its derivation.
- Acceptance: `git grep -c 'sqrt() \* u' -- crates/leto-ops/tests` totals 1; `gamma_tilde` and `derives_vacuous` call that one function; `growth`, `growth_matches_gamma_tilde`, `ROUND_TRIP_ULPS` and the
  `growth` crossing test (`:205`) are deleted; the `vacuity_threshold` tests of `coverage.rs` and the `assert_rows` tallies pass unchanged.
- Next step: make `gamma_tilde` exponentiate the shared exponent and read `derives_vacuous` from it, then delete the round-trip and `growth` crossing tests.

<a id="LETO-COVERAGE-RECORD-SIGNATURE-2026-11-16"></a>
## LETO-COVERAGE-RECORD-SIGNATURE-2026-11-16 — Type the arguments of `Coverage::record` [patch] — todo
- priority: tightening; milestone: M-array-core
- needs: none
- basis: beebc302c3e6b676860e21c6184bd5ebffbe03c3
- scope: `crates/leto-ops/tests/ops/coverage.rs`, `crates/leto-ops/tests/ops/graded_scan/case.rs`, `crates/leto-ops/tests/ops/symmetric_qr/fixtures.rs`
- Evidence: `Coverage::record(precision: i32, site, asserted: bool, counts, eps: f64)` (`coverage.rs:133-140`) takes a bare `bool` and both `precision` and `eps`, which are functions of the one
  format (`T::PRECISION`, `format::epsilon::<T>()` at `format.rs:51`). Callers: `case.rs:106`, `:123`, `:181`, `:198`, `symmetric_qr/fixtures.rs:165`, `:191`. Source: judge on leto#425, F5.
- Outcome: a call names the format once and states whether the assertion ran by a two-variant type, so a precision and an epsilon of different formats cannot be passed together.
- Acceptance: `git grep -nE 'enum Assertion' -- crates/leto-ops/tests` finds one definition with two variants; `Coverage::record` has no `bool` parameter and every one of the six callers passes an
  `Assertion`, so a renamed `bool` fails; `record` takes the format as one argument from which precision and epsilon derive; the `assert_rows` tallies and
  `cargo nextest run -p leto-ops -E 'test(graded_scan) | test(symmetric_eigen_qr_factor_sites)'` pass unchanged.
- Next step: replace the `bool` with `enum Assertion { Ran, Skipped }` and derive `precision` and `eps` from a `Format` type parameter.

<a id="LETO-SPARSE-BASELINES-2026-12-04"></a>
## LETO-SPARSE-BASELINES-2026-12-04 — Borrowed sparse products, SpGEMM and sparse LU have no timing or allocation baseline [patch] — todo
- priority: verification; milestone: M-array-core
- needs: none
- basis: d85f1f36d1732a514eb3cc53cea2467a17bfb2de
- scope: `crates/leto-ops/benches/kernels/` (`scaling.rs`, `oracle.rs`, `main.rs`), `crates/leto-ops/tests/sparse_allocations.rs`, `docs/benchmarks.md`
- Evidence: at the basis `cargo bench -p leto-ops --bench kernels -- --list` times owned CSR SpMV (`spmv/`, `spmv_into`), CSC SpMV (`csc_spmv/`) and owned SpMM (`sparse_compare/sparse_spmm_256sq_x32_5pct`, `spmm`), and lists nothing for borrowed `spmv_view_into` and `spmm_view_into`, `spgemm`, or `SparseLuSolver` under `OrderingStrategy::Natural` and `AmdApproxMinDegree`. No sparse test counts allocations, peak bytes or fill: `git grep -l GlobalAlloc -- ':(glob)crates/*/tests/**' ':(glob)crates/*/benches/**'` lists only `matmul_allocations.rs`, `complex_transpose_allocations.rs` and `operator_allocations.rs`, none of them sparse. `LETO-SPARSE-FORMAT-CONSOLIDATION-2026-11-13` and `LETO-CSR-INDEX-WIDTH-2026-09-27` change this storage and do not list this item in `needs:`.
- Outcome: the missing timing cases join the existing `kernels` target. Counters go in a nextest test, since a `#[global_allocator]` would distort a Criterion run: allocation count and peak live bytes for owned and borrowed SpMV and SpMM, SpGEMM and sparse LU under both orderings, plus symbolic fill (`SymbolicLu::l_nnz` + `u_nnz`).
- Acceptance: (1) `cargo bench -p leto-ops --bench kernels -- --list` lists a case under each of `spmv_view/`, `spmm_view/`, `spgemm/`, `sparse_lu/natural_` and `sparse_lu/amd_`, and `-- --test` exits 0; the `spmv_view/` and `spmm_view/` cases call `spmv_view_into` and `spmm_view_into`, and the `sparse_lu/` cases name `OrderingStrategy::Natural` and `AmdApproxMinDegree` (`git grep -l -F <token> -- crates/leto-ops/benches` exits 0 for each of `spmv_view_into`, `spmm_view_into`, `OrderingStrategy::Natural` and `AmdApproxMinDegree`, run once per token because a joined pattern passes on any one of them); at the basis `--list | grep -c -E '^(spmv_view|spmm_view|spgemm|sparse_lu)/'` prints 0 and all four token searches exit 1. (2) `cargo nextest run -p leto-ops --test sparse_allocations` passes with exact-value assertions on each counter above; at the basis it exits 101 with ``error: no test target named `sparse_allocations` in `leto-ops` package``. (3) `docs/benchmarks.md` records medians with confidence intervals, host class and load, apart from the counters.
- Next step: add the four timing functions to the `kernels` group in `main.rs`, reusing `banded_csr` and the `lu_sparse` test matrices. Start the counter test from the allocator in `matmul_allocations.rs`, which counts allocations and bytes but not peak live bytes: add live and peak tracking.

<a id="LETO-STANDALONE-PACKAGING-2026-12-04"></a>
## LETO-STANDALONE-PACKAGING-2026-12-04 — leto-ops packaging and consumer resolution are unproven for minimal, default and all features [patch] — blocked
- priority: verification; milestone: M-array-core
- needs: LETO-REGISTRY-SCALAR-PROVIDER
- blocker: release authority. Neither `leto 0.52.1` nor `leto-ops 0.52.1` is on crates.io: on 2026-12-04 the sparse index holds 18 `leto` versions and 13 `leto-ops` versions, each 0.40.0 through 0.52.0. So `leto-ops ^0.52.1` cannot resolve. Re-open trigger: both 0.52.1 versions appear in the index.
- basis: 76e91803fabff287a68c1af910d8c61f4d001e85
- scope: `crates/leto/Cargo.toml`, `crates/leto-ops/Cargo.toml`, `.github/workflows/ci.yml` (`Release package plan`)
- Evidence: outside the overlay (`scripts/lockfile.py` runner, a lane whose Rust sources and manifests equal the basis), `cargo package --locked -p leto` exits 0 with its verification build (153 files), while `cargo package --locked -p leto-ops`, with and without `--no-verify`, exits 101 with ``failed to select a version for the requirement `leto = "^0.52.1"` ``.
- Outcome: for `leto` and `leto-ops`, each of `--no-default-features`, the default features and `--all-features` packages, builds from its archive and resolves in a fresh registry consumer without the Atlas development overlay. The nominal source identities, the prerelease policy (no manifest carries a prerelease version at the basis) and the package metadata are recorded in the delivering PR.
- Acceptance: `cargo package --locked -p leto` and `-p leto-ops`, each with its verification build, then each again with `--no-default-features` and with `--all-features`, exit 0 outside the overlay, and a scratch crate depending on `leto-ops = "0.52.1"` passes `cargo check` against the registry. The workspace requirement `leto = { version = "0.52.1", ... }` (root `Cargo.toml:20`) stays at 0.52.1: lowering it does not satisfy the item. At the basis `-p leto-ops` exits 101 with the resolution error above.
- Next step: once both 0.52.1 versions are published, run the three profiles for each package through the overlay-free runner in `scripts/lockfile.py` and record the output.

<a id="LETO-SPARSE-LU-SINGULAR-CONTROL-2026-12-04"></a>
## LETO-SPARSE-LU-SINGULAR-CONTROL-2026-12-04 — No singular-input control reaches `SparseLuSolver`'s public solve routes [patch] — todo
- priority: verification; milestone: M-array-core
- needs: none
- basis: 76e91803fabff287a68c1af910d8c61f4d001e85
- scope: `crates/leto-ops/tests/ops/sparse/`
- Evidence: the `SparseLuSolver::solve` and `solve_view` docs promise `LetoError::StorageError` (a struct variant with a `reason`) for a matrix singular to working precision on both dispatch paths; a non-square matrix, a wrong-length right-hand side and an order above `max_size` return the same variant without any singular input. At the basis `git grep -n -i singular -- crates/leto-ops/src/application/sparse/lu_sparse/tests.rs crates/leto-ops/src/application/sparse/lu_sparse/tests ':(glob)crates/leto-ops/tests/ops/sparse/**'` finds only `csr.rs:129` and `:132` (one CSR `condition_estimate` test, not the solver), no integration test calls `SparseLuSolver`, and the one singular factor test sits below it (`lu_numeric/tests.rs:156`).
- Acceptance: `cargo nextest run -p leto-ops -E 'test(~singular_input_reports_storage_error)'` passes with four cases, `solve` and `solve_view` each on a dense-arm and a sparse-arm fixture. Every fixture is square, has right-hand-side length `n` and `n` at most `max_size`; the sparse-arm one has `n` above `small_switch` and `nnz/n^2` below `density_threshold`, so `use_dense_path` is false. Each case asserts `matches!(result, Err(LetoError::StorageError { ref reason }) if reason.contains("singular"))`, the idiom of `lu_numeric/tests.rs:165-166`; a tuple pattern does not compile against the struct variant, and without the `reason` check a malformed input passes. At the basis it runs no test and exits 4.
- Next step: build the dense-arm fixture from a duplicated row and the sparse-arm one from a structurally rank-deficient banded matrix above the default `small_switch` of 32 and below the default `density_threshold` of 0.1; confirm the reason text before asserting.

<a id="LETO-BOARD-INDEX-HEADING-2026-12-04"></a>
## LETO-BOARD-INDEX-HEADING-2026-12-04 — The board index check fails on one item file [patch] — todo
- priority: verification; milestone: M-array-core
- needs: none
- basis: 76e91803fabff287a68c1af910d8c61f4d001e85
- scope: `backlog/leto-spmv-finite-range-20261020.md`, `backlog.md`
- Evidence: `atlas-board-index.py check <root>` exits 1 at the basis: `backlog/leto-spmv-finite-range-20261020.md: no '## ' heading found`. The file is a pre-schema item (level-1 heading, `[ ]` bullets) and `backlog.md` also embeds a link to it in its title.
- Acceptance: `atlas-board-index.py check <root>` exits 0 and `backlog/leto-spmv-finite-range-20261020.md` still exists with a `## LETO-SPMV-FINITE-RANGE-20261020` heading and its `blocked` status; deleting the file does not satisfy it.
- Next step: convert the file to the item schema (`##` heading, status, outcome, acceptance, scope), then regenerate the index with `atlas-board-index.py generate`.

<a id="LETO-MILESTONE-LADDER-2026-12-04"></a>
## LETO-MILESTONE-LADDER-2026-12-04 — Two milestone blocks plan versions the manifests already passed, and two exits run whole packages [patch] — todo
- priority: verification; milestone: M-array-core
- needs: none
- basis: 76e91803fabff287a68c1af910d8c61f4d001e85
- scope: `backlog/milestones.md`, `docs/adr/0037-release-scope-1-0.md`
- Evidence: `backlog/milestones.md` plans M-array-core at 0.49.0 and M-ops-linalg at 0.50.0 while `Cargo.toml` and `crates/leto-ops/Cargo.toml` are 0.52.1, and its `cargo test -p leto` and `cargo test -p leto-ops` exits run whole packages. The atlas conformance baseline counts leto at `ladder_versions_reached: 2` and `ladder_exits_unscoped: 2`.
- Acceptance: `ladder_counts(<leto root>)` from `atlas-board-lint.py` returns 0 for `ladder_exits_unscoped` and `ladder_versions_reached`; at the basis it returns 2 for each. `backlog/milestones.md` keeps its three blocks (`M-array-core`, `M-ops-linalg`, `M-1.0`). `git grep -c '^- exit:' -- backlog/milestones.md` and `git grep -c -E '^- exit: .*.cargo (run|nextest run|bench) ' -- backlog/milestones.md` (the `.` matches the opening backtick) print the same number, at least 6; at the basis they print 6 and 4, the two package-wide `cargo test -p` exits being the difference. So an exit that is deleted, emptied, prose or a `cargo build` fails, and `ladder_counts` itself rejects a package-wide or name-substring filterset. Atlas then tightens its own leto baseline row, which this repository cannot do.
- Next step: derive each planned version from the sprint rule (minors above the highest release tag and manifest), replace each package-wide exit with exact test names, and record the change as a revision note on ADR 0037; the change needs a judge verdict.

<a id="LETO-CONSUMER-TYPE-USAGE-2026-12-04"></a>
## LETO-CONSUMER-TYPE-USAGE-2026-12-04 — No record traces which Leto items six consumers use [patch] — todo
- priority: verification; milestone: M-array-core
- needs: none
- basis: 76e91803fabff287a68c1af910d8c61f4d001e85
- scope: `docs/completeness/consumer_usage.md`
- Evidence: `docs/completeness/` holds the nalgebra and ndarray surface inventories and a parity matrix, and `git grep -l -i -E 'prometheus|apollo|coeus|athena|electra|cfdrs' -- docs/completeness` finds only `PLAN.md`, which names layer boundaries. The 0.53.x storage migration changes items these consumers call.
- Acceptance: `docs/completeness/consumer_usage.md` has one `## ` section for each of Prometheus, Athena, CFDrs, Electra, Apollo and Coeus (`grep -c '^## '` prints 6). Each lists the set of `leto` and `leto_ops` items the consumer uses at its gitlink in atlas `2b5b52d248d34fd6e893bf42915a09c20c0bd168` (`git ls-tree <that commit> repos/<consumer>` in an atlas checkout), one `path:line` per entry that resolves by `git show <rev>:<path>`. The set is every item named in a `use` statement whose path starts at `leto` or `leto_ops`, with brace groups expanded (nested and multi-line groups included, `self` naming the parent) and the statement located at its first line, plus every other qualified `leto::` or `leto_ops::` path; a glob leaf is listed as its module path with the items it re-exports, and a path inside a doc or line comment or a non-Rust file does not count. This redefines the set the earlier text gave (every `leto::` path in any file): `leto::Matrix3` in the `//!` line at CFDrs `crates/cfd-3d/src/fem/fluid.rs:6` and `leto::DMatrix` in the Markdown table at `docs/book/performance_and_atlas.md:38` leave it, because no `use` statement or code line in `*.rs` names either (CFDrs `DMatrix` in `*.rs` is `crate::matrix::DMatrix`). Candidate lines come from `git -C <consumer> grep -n -P '(?<![\w:])leto(_ops)?::' <rev> -- '*.rs'`, plus `(?<!\w)::leto(_ops)?::` for absolute paths; the left anchor excludes `athena_leto::`. Named cases: the CFDrs section lists the seven items of the multi-line group at `crates/cfd-math/src/lib.rs:159` (`CompositeQuadrature`, `GaussLegendre2`, `GaussLegendre3`, `GaussLegendre5`, `Quadrature`, `SimpsonsRule`, `TrapezoidalRule`) and the glob `leto_ops::application::linalg::norms::*` at `:117` with its ten public items at `leto-ops 0.52.0`, which CFDrs locks (tag `crate-leto-ops-v0.52.0`): `NormKind`, `NormL1`, `NormL2`, `NormMax`, `norm`, `norm_l1`, `norm_l2`, `norm_max`, `l2_normalize_into` and `l2_normalize`; the Prometheus section lists `CooArray`, `CscArray`, `SparseStorage` and `SparseStorageMut` at `src/stoichiometry.rs:13`, so it is not empty; the Athena section lists `Layout` at `crates/athena-leto/src/backend/block.rs:1` and no `LetoBackend`, which is `athena_leto::LetoBackend`. At the basis the file does not exist.
- Next step: run that `git grep` in each consumer at its gitlink revision, expand each `use` statement to its terminating `;`, and trace re-exports.

<a id="LETO-STABLE-QUALIFICATION-SPLIT-2026-12-04"></a>
## LETO-STABLE-QUALIFICATION-SPLIT-2026-12-04 — `LETO-STABLE-QUALIFICATION` carries 65 lines of tables and prose beside its fields [patch] — todo
- priority: tightening; milestone: M-array-core
- needs: none
- basis: d85f1f36d1732a514eb3cc53cea2467a17bfb2de
- scope: `backlog.md` (the `LETO-STABLE-QUALIFICATION` block), `docs/release-series.md` (new), `docs/benchmarks.md` (lines 500-503 name the item's series row)
- Evidence: at the basis the block spans 86 lines: its heading and 7 field lines, then 65 non-blank lines that are not fields: 4 `###` headings, 32 table lines (package baseline, release series, source review, provider and consumer dependencies) and 29 prose lines (registry-recheck note, sprint numbering rules, series paragraph, Atlas qualification paragraph). `ITEM_BUDGET` in `atlas-artifact-budget.py` covers only `backlog/*.md` item files (`oversized_item_files`), so no committed check measures this inline block: `atlas-artifact-budget.py report` prints `items_over_budget: 0` with it present.
- Outcome: the block keeps its heading and fields; the 65 lines move unreworded, in order, to `docs/release-series.md`, with relative link targets re-based to `docs/`. The receiving file is under `docs/` because the board index treats every `backlog/` file as an item. Veto point: the series table then sits in a docs file beside `backlog/milestones.md`.
- Acceptance: let `B` be the file written by `git show d85f1f36:backlog.md | awk '/^## LETO-STABLE-QUALIFICATION /{f=1;next} f&&/^## /{exit} f&&NF&&!/^- /&&!/^<a[ ]id=/' | sed -E 's/\]\([^)]*\)/]/g' | LC_ALL=C sort` (the 65 lines, link targets dropped). (1) `grep -c '^## LETO-STABLE-QUALIFICATION ' backlog.md` prints 1 and `awk '/^## /{if(f)exit; if(/^## LETO-STABLE-QUALIFICATION /)f=1} f&&NF&&!/^<a[ ]id=/{c++} END{print c+0}' backlog.md` prints 14 or fewer; it prints 73 at the basis. (2) `grep -v '^$' docs/release-series.md | sed -E 's/\]\([^)]*\)/]/g' | LC_ALL=C sort | LC_ALL=C comm -23 B -` prints nothing, so all 65 lines are present, each table row compared; at the basis the file is absent and 65 lines print. (3) `grep -v -E '^(- |<a[ ]id=|$)' backlog.md | sed -E 's/\]\([^)]*\)/]/g' | LC_ALL=C sort | LC_ALL=C comm -12 B -` prints nothing, so none stays; 65 print at the basis. (4) `grep -o -E '\]\([^)]*\)' docs/release-series.md | sed -E 's/^\]\(//; s/\)$//; s/#.*//' | grep -v -E '^(https?:|$)' | sort -u | while read -r p; do test -e "docs/$p" || echo "$p"; done` prints nothing, so every re-based link resolves.
- Next step: create `docs/release-series.md` with the 65 lines, prefix `../` on each relative target outside `docs/` and drop `docs/` from the others, delete the lines from `backlog.md`, point the acceptance and next step fields at the file instead of "below", and update `docs/benchmarks.md:500-503`.
