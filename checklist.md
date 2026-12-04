# Leto Development Checklist

[Atlas v1 dependency backlog and release checklist](docs/atlas-v1-handoffs.md)


## Stable release checklist

Review basis: [`beebc302c3e6`](https://github.com/ryancinsight/leto/commit/beebc302c3e6b676860e21c6184bd5ebffbe03c3).
The [backlog](backlog.md#incremental-release-sprints) records the ordered
minor and major exits, source review and dependency gates. Check each
patch sprint once its exit and applicable common gates have exact-revision evidence.

### Patch sprint checklist

Record the exact source SHA, affected package, entry dependency and
acceptance evidence per checkbox. A checked sprint records completed
work or a historical baseline with evidence. Where two Rust crates share a
row, record evidence for each affected crate. The package still uses
the next available SemVer patch if an earlier sprint needed only
evidence. At every `.9`, add consecutive `.10+` sprints if exit work
remains and name the specific requirement and its test.

#### Rust 0.52.x — Baselines and sparse contracts

- [x] **0.52.0** — Recorded Rust release baseline. Both release tags and both cached archives are present and the archives match the cached registry checksums.
- [ ] **0.52.1** — Qualify the current Rust candidates from a standalone lockfile. Recheck the live index and archive hashes, one Eunomia identity with typed Aequitas spacing, and the merged Complex min/max empty, NaN and scalar cases ([#446](https://github.com/ryancinsight/leto/pull/446), [#447](https://github.com/ryancinsight/leto/pull/447)).
- [ ] **0.52.2** — Compare public owned and borrowed sparse LU entry points on the exact 3×3 row-swap defect and a sparse-first order-33 assembly. Require the correct solution and dense route on the current handoff. Record singular and malformed controls. [#443](https://github.com/ryancinsight/leto/pull/443)
- [x] **0.52.3** — Verified the sparse test split on Leto main (`0ccaf0f5`). The Atlas member scan reported zero oversized files and no ratchet increases. The Atlas pin at `488e1ce` already contains the split, and the pin waiver file has no Leto entry. [Split commit](https://github.com/ryancinsight/leto/commit/dcfa0d813cdf9dae77629e6aca72b9d841391655) · [#338](https://github.com/ryancinsight/leto/issues/338)
- [x] **0.52.4** — [Inventoried core and Ops raw constructors](backlog.md#source-review-and-implementation-order).
  One Ops validator checks both orientations. Owned and borrowed fixtures
  match the error strings and precedence at `7e2979b`, including malformed
  endpoints, descending or out-of-range offsets, missing values, unsorted
  or duplicate indices and overflowing major dimensions. Empty shapes and
  the maximum minor extent pass, and the views alias all three input buffers.
- [x] **0.52.5** — Compare COO conversion, duplicate sum versus keep-last, exact zero and insertion order. Include an equal-key run whose floating-point cancellation changes with accumulation order. Use asymmetric rectangular coordinates and report orientation, stored count, dense values and copy behavior for every public route.
  - [x] Core COO conversion baseline — Rectangular cases pin orientation,
    duplicate summation versus keep-last, signed zero and NaN payloads.
    CSR and CSC expansion preserves traversal order and now uses the three
    result buffers directly. With 524,288 `f64` entries, each expansion
    peaked at 12 MiB of new live allocations versus 24 MiB at `73f761f`.
  - [x] Ops COO conversion baseline — Both output orientations preserve
    shape, sort minor indices and sum duplicates in insertion order. The
    7×13 and 13×17 fixtures pin order-sensitive cancellation. The 7×13
    case failed at `562b7a3`. Ordered and shuffled 524,288-triplet fixtures with 65,536
    distinct coordinates peaked at 1,114,120 and 5,308,424 additional live
    bytes respectively, down from 12,648,456 bytes each.
- [ ] **0.52.6** — Capture product and factorization baselines with owned and borrowed SpMV/SpMM, natural/AMD ordering, fill, allocation counts and peak bytes. Separate isolated host timing from arithmetic evidence.
- [ ] **0.52.7** — Prove standalone locked packaging and consumer resolution for Rust minimal, default and all features. Record nominal source identities, prerelease policy, package metadata and fresh registry installs without the Atlas development overlay.
- [ ] **0.52.8** — Reconcile the active board with merged evidence and the legacy cleanup. Trace exported type usages for Prometheus, Athena, CFDrs, Electra, Apollo and Coeus. Match Leto's Atlas parity rows to their owning crate and initial test IDs. [#451](https://github.com/ryancinsight/leto/pull/451)
- [ ] **0.52.9** — Record the proposed sparse ownership decision, exact migration inventory, tests to port and downstream sign-off. The release gate is the accepted decision and green baseline evidence. [ADR 0041](docs/adr/0041-canonical-sparse-storage.md)
- [ ] **0.52.10+ if needed** — Resolve any still-unmatched provider identity, Atlas pin waiver or constructor contract before 0.53.0.

#### Rust 0.53.x — Canonical sparse storage and layout

- [ ] **0.53.0** — Implement the accepted ADR 0041 as the minor API change. Migrate canonical CSR/CSC/COO and views, validate raw parts at one boundary, switch Ops and direct consumers in dependency order and port both test suites. The migration example must build from the exact Rust packages.
- [ ] **0.53.1** — Harden CSR validation and borrowed row traversal. Quantify pointer/value equivalence, allocation-free view creation and matching owned/view errors over empty, invalid and extreme index cases.
- [ ] **0.53.2** — Harden CSC column ownership and transpose/conversion semantics. Run Prometheus on a rectangular reaction network and verify ascending species order, net production and mass balance with independent calculations.
  - [x] Ops dense-view compression baseline — CSR and CSC round trips cover
    transposed, offset, reverse-strided, broadcast and empty inputs. For a
    1,536×2,048 matrix with roughly 4% occupancy in the opposite memory
    order, CSC compression retained 2,204,728 bytes and made three allocator
    calls, down from 4,210,696 bytes and 35 calls at `0469697`.
- [ ] **0.53.3** — Verify COO assembly and conversion preserve each documented duplicate/zero policy, ordering and floating-point payload contract. Measure peak temporary memory and correct misleading copy/view documentation.
- [ ] **0.53.4** — Validate mutable values and structural edits. Test borrowed re-use, write isolation, failed mutation before any partial write, and stable raw-part or serialization round trips wherever the API exposes them.
  - [x] Core owned CSR/CSC edit baseline — Earlier-row insertion, zero
    cancellation, duplicate order and failed-write atomicity have regression
    coverage. On a 512×128 matrix with 8,192 `i32` entries, existing-value
    updates and insert/remove pairs with one reserved slot made zero allocator
    calls in either format. Retest this baseline after the canonical migration.
- [ ] **0.53.5** — Verify fixed and runtime rank layout equivalence with C/F layouts, offset views, zero and negative strides, empty and rank-zero shapes, and checked size/offset overflow. Compare logical iteration with a simple index oracle.
- [ ] **0.53.6** — Exercise mutable disjointness and parallel output writes with small deterministic work partitions. Run focused Stacked and Tree Borrows coverage or attach reviewed safety evidence for unsupported execution configurations.
- [ ] **0.53.7** — Compare allocating versus caller-owned output kernels and the zero-fill baseline on isolated hardware. Require measured, value-preserving evidence before changing initialization. [ADR 0039](docs/adr/0039-zero-initialized-output-storage.md)
- [ ] **0.53.8** — Rebuild Prometheus, Athena, CFDrs and Electra after the representation change. Run Apollo layout-copy and Coeus reshape/broadcast controls and record allocation counts relative to the 0.52.x baseline.
- [ ] **0.53.9** — Requalify source and packaged Rust examples, arrays, sparse products and migrations across supported features. Record the final storage API and the benchmark baseline used by native sparse pivoting.
- [ ] **0.53.10+ if needed** — Close any allocator, lifetime or migration regression before the native pivoting minor.

#### Leto Ops 0.54.x — Sparse pivoting and factorization

- [ ] **0.54.0** — Deliver sparse partial pivoting over canonical storage, with an explicit permutation/fill policy and safe error path. A deterministic pivot-required sparse system above order 2,048 must meet a derived normalized backward-error bound with sparse dispatch and peak allocation evidence. [LETO-SPARSE-DIRECT-1](backlog.md#LETO-SPARSE-DIRECT-1)
- [ ] **0.54.1** — Pin row permutations and factor reconstruction against an independent dense partial-pivot oracle at overlapping orders. Cover true singular, near-singular and non-finite cases with distinguishable outcomes.
- [ ] **0.54.2** — Validate symbolic analysis, natural/AMD ordering and fill growth with reordered and disconnected patterns. Check symbolic reuse when values change and invalidate reuse when the structural preconditions fail.
- [ ] **0.54.3** — Verify repeated and multiple RHS solves, reusable factor/workspace allocation and the existing borrowed solve path against a manufactured solution, including failed RHS validation before output mutation.
- [ ] **0.54.4** — Qualify Electra node-ordering and MNA fixtures, Athena direct-tier routing and CFDrs's direct-after-GMRES path. Measure factor fill and peak allocation over increasing sizes and document where densification remains an intentional small-system choice.
- [ ] **0.54.5** — Reconcile [#450](https://github.com/ryancinsight/leto/pull/450). Pin symmetric QR residual and orthogonality coverage by precision and record the independent certificate for each vacuous Bf16 case.
- [ ] **0.54.6** — Add pivoted QR coverage through the shared rounding-bound machinery. Check permutation correctness, rank/residual and orthogonality, including mixed-scale real inputs.
- [ ] **0.54.7** — Qualify Bf16/F16 Schur and SVD range and large-order cases with a-posteriori evidence or informative derived bounds. Preserve the convergence and original-unit error contracts. Review the known Bf16 skew tie against the supported domain.
- [ ] **0.54.8** — Recheck Hermitian QR above the Jacobi threshold using analytic results and the existing consumer Gram case. Verify residual, orthogonality and exhaustion in original units.
- [ ] **0.54.9** — Gate on repeated packaged solver runs, independent residual and allocation evidence, and dense/strided decomposition baseline comparisons. Decide any measured blocked-LU route only within its documented cache regime.
- [ ] **0.54.10+ if needed** — Add one sprint per remaining rank, range, fill or numerical-certificate blocker before index-width qualification.

#### Leto 0.54.x / Leto Ops 0.55.x — Index width and sparse scaling

Use the migration work in this series only if ADR 0038 is approved. If its
overturning criteria are met, record the counter-evidence, retain the
measured width, run applicable scaling work and use the next releasable
version of each affected crate.

- [ ] **0.54.0 / 0.55.0** — Apply the approved index-width API and migration in the minor change. Review default width and caller compatibility against the measured sparse solver, then migrate constructor and accessor callers. Require a checked wide representation for sizes that exceed the narrow type. [ADR 0038](docs/adr/0038-csr-index-width.md)
- [ ] **0.54.1 / 0.55.1** — Test checked index bounds for dimensions, stored indices, terminal offsets and nnz without allocating boundary-sized matrices. Verify overflow rejection before narrowing or writes.
- [ ] **0.54.2 / 0.55.2** — Compare CSR construction, row traversal and SpMV across accepted widths using identical data. Require bitwise agreement for the same arithmetic path and measure CSR throughput at the ADR size.
- [ ] **0.54.3 / 0.55.3** — Verify CSC column traversal and SpMV width equivalence. Report the predeclared confidence interval for CSC, as well as empty column and rectangular controls.
- [ ] **0.54.4 / 0.55.4** — Verify COO conversions and duplicate reduction across widths. Check canonical sorted output, explicit zeros and malformed triplet diagnostics against the wide control.
- [ ] **0.54.5 / 0.55.5** — Verify width-safe row permutations, fill and symbolic/numeric solve reuse. Run the above-limit pivot-required fixture, plus a wide-index boundary fixture without constructing a giant matrix.
- [ ] **0.54.6 / 0.55.6** — Qualify SpMM and SpGEMM workspace and allocation scaling across empty, banded and skewed patterns. Compare dense products on bounded cases and count allocations on warmed calls.
- [ ] **0.54.7 / 0.55.7** — Requalify finite-range SpMV with cancellation, Complex payloads and non-contiguous vectors. Check stored-order reference and error bounds across scalar/SIMD routes.
- [ ] **0.54.8 / 0.55.8** — Run consumer compile/value checks for typed indices and boundary conversions in Prometheus, Athena, CFDrs and Electra. Verify raw-part adapters in the migration guide retain checked failure behavior.
- [ ] **0.54.9 / 0.55.9** — Close the ADR with recorded same-host CSR/CSC SpMV confidence intervals, bytes per nonzero and whole-factor peak memory. Require no correctness regression against the native sparse baseline.
- [ ] **0.54.10+ / 0.55.10+ if needed** — Resolve remaining checked conversion, wide index, or memory/performance exit evidence before promoting the line.

#### Leto 0.55.x / Leto Ops 0.56.x — Host array and numerical parity

- [ ] **0.55.0 / 0.56.0** — Publish the reviewed set of admitted host APIs and implement the required new surfaces for the minor. Establish Eunomia descriptor and cast ownership, plus representation/ownership contracts for admitted structured, masked and nonnumeric arrays.
- [ ] **0.55.1 / 0.56.1** — Verify scalar and shape constructors, rank-zero and empty shape behavior, overflow diagnostics, and fixed/dynamic layout bridges. Compare independent shape, strides, values and ownership for each admitted case.
- [ ] **0.55.2 / 0.56.2** — Verify basic and admitted advanced indexing, slicing order, repeated/negative indices, views versus copies, and failure atomicity on mutable outputs.
- [ ] **0.55.3 / 0.56.3** — Qualify concat/stack/split/pad and permuted or broadcast inputs. Assert result shape/order and exact mutation behavior. Use caller-owned output sentinels for failed shape validation.
- [ ] **0.55.4 / 0.56.4** — Verify casting, promotion, weak scalar and descriptor boundaries with Eunomia fixtures. Check field/subarray layout, fixed string or temporal cases and explicit supported-domain errors where admitted.
- [ ] **0.55.5 / 0.56.5** — Exercise masked values and structured payload traversal through shape and reduction operations. Verify mask propagation, object identity and lifetime ownership for admitted cases.
- [ ] **0.55.6 / 0.56.6** — Qualify elementwise and reduction axis semantics, scan order, signed zero, NaN and empty behavior. Verify serial, Hermes SIMD and Moirai parallel paths against the same scalar/error contract.
- [ ] **0.55.7 / 0.56.7** — Qualify sort/selection, quantiles and statistics on ties, NaNs, axis order and strided data. Check polynomial families, degree/domain diagnostics and independent value references where admitted.
- [ ] **0.55.8 / 0.56.8** — Verify dense product and decomposition contracts over real, complex, low-precision and noncontiguous inputs as supported. Compare residual/allocation/performance from the native, strided and reusable workspace paths.
- [ ] **0.55.9 / 0.56.9** — Audit the exact Atlas-owned host denominator, per-case results, error classes and claimed coverage. Resolve the fixed-matrix/Vector3 and unused zip surface items using consumer evidence and the accepted API scope.
- [ ] **0.55.10+ / 0.56.10+ if needed** — Close any admitted host contract missing a runnable independent oracle before the interop minor.

#### Leto 0.56.x / Leto Ops 0.57.x — Interop and Rust release qualification

- [ ] **0.56.0 / 0.57.0** — Implement newly admitted Rust interop surfaces at the agreed owner boundary. Map array conversion, dispatch and native cases to the Atlas ledger. Record the overload/ownership contract and supported ABI before qualification.
- [ ] **0.56.1 / 0.57.1** — Verify copy policy, shape/stride conversion, read-only behavior, owner retention and deallocation against independent data providers. Compare allocations on warmed zero-copy paths.
- [ ] **0.56.2 / 0.57.2** — Qualify dispatch precedence, fallback and error propagation, with observable callback state and type/lifetime evidence wherever the stable scope includes them.
- [ ] **0.56.3 / 0.57.3** — Prove admitted native boundary layout, alignment, byte order, descriptor retention and release on early failure. Run applicable safety checks for each ownership mode and ABI.
- [ ] **0.56.4 / 0.57.4** — Verify Apollo FFT round trips and warmed allocations, and Coeus reshape, broadcast, permutation and host kernel behavior against packaged Leto. Record their exact released dependency edges.
- [ ] **0.56.5 / 0.57.5** — Verify Prometheus, Athena, CFDrs and Electra against the candidate without source substitution. Compare mass balance, direct-tier selection and independent solver residuals against the qualified fixtures.
- [ ] **0.56.6 / 0.57.6** — Audit public symbols, error variants, type identity, feature graph and Rust MSRV. Verify minimal and alloc flag profiles and record platform scope backed by executed jobs.
- [ ] **0.56.7 / 0.57.7** — Run same-host dense, strided and sparse benchmark comparisons and allocation checks against qualified baselines. Verify any cache-dependent tuning on both sides of its dispatch boundary.
- [ ] **0.56.8 / 0.57.8** — Rehearse crate artifacts, SemVer reports and clean consumer resolution in publication order. Validate artifact bytes, provenance, feature combinations and ignored/skipped cases.
- [ ] **0.56.9 / 0.57.9** — Review the exact tree, upgrade guide and accepted scope with Atlas. Close supported-domain defects, publish the evidence for the last compatible 0.x release and freeze the API for beta.
- [ ] **0.56.10+ / 0.57.10+ if needed** — Close exact-source, downstream or interface evidence remaining before beta.

#### Python 0.46.x — Current wheel and binding contract

- [x] **0.46.0** — Historical source baseline. The [workspace manifest](https://github.com/ryancinsight/leto/blob/8b4ab407a90c15205405fa6c4d02d04d7a3835ad/Cargo.toml) supplied the binding version before the 0.46.1 repair. A PyPI receipt for 0.46.0 was unverified.
- [x] **0.46.1** — Historical macOS/native-link repair and PyPI receipt recorded in the gap audit.
- [ ] **0.46.2** — Verify the existing candidate manifest, tag and registry state. Run embedded Python and extension builds independently, then install the locked candidate wheel on the supported runners and check the distribution and import names.
- [ ] **0.46.3** — Verify release build input identity, CPython linkage, macOS universal wheel slices and Windows/Linux load behavior. Retain fail-closed provenance and attachment behavior after unprivileged PR verification.
- [ ] **0.46.4** — Pin current C-contiguous borrow and wrong-layout behavior for rank 1–3 in the bridge. Use Fortran, transposed, reversed and strided controls, and compare input mutability before and after a failed call.
- [ ] **0.46.5** — Pin current `sum_dyn` f32 ranks 1–6, rank-zero and above-limit diagnostics, empty reductions and the contiguous borrow path. Record behavior that needs an API decision in 0.47.0.
- [ ] **0.46.6** — Inventory each binding's dtype, copy behavior, error class and NumPy/SciPy comparison. Fix the zero-by-singleton batch case with a shared checked broadcast extent. Verify both operand orders and bad rank/shape/dtype on installed wheels.
- [ ] **0.46.7** — Compare the smoke suite with the broader differential suite. Exercise representative wheels at the supported interpreter/NumPy compatibility edges and document any metadata versus coverage gap.
- [ ] **0.46.8** — Validate normalized metadata, sdist build/install and digest/provenance handoff. Verify protected tag and OIDC release paths against an exact verified candidate.
- [ ] **0.46.9** — Publish or record the verified patch receipt and exact tested support matrix. Approve expanded dtype/rank/stride scope for the next line against Rust layout and scalar capabilities.
- [ ] **0.46.10+ if needed** — Keep the current binding contract stable while closing any ABI, provenance or wheel/differential mismatch.

#### Python 0.47.x — NumPy shape, dtype and numerical behavior

- [ ] **0.47.0** — Adopt approved rank, layout and dtype contracts through the Rust substrate. Qualify prerequisites from Rust layouts and host scalar policy before exposing new support. Document copy and borrow guarantees and provide migration examples.
- [ ] **0.47.1** — Compare rank-zero, rank-limit, empty and byte/element stride mapping against NumPy, including correct logical iteration or the declared rejection.
- [ ] **0.47.2** — Verify positive non-unit, negative and zero-stride handling, read-only inputs and views. Demonstrate pointer and owner retention on zero-copy cases and measure allocations where a deliberate copy is required.
- [ ] **0.47.3** — Verify dtype/promotion and cast paths against provider fixtures and NumPy. Cover incorrect dtype, unsupported dtype and permitted coercions with the declared exception/result.
- [ ] **0.47.4** — Exercise elementwise and reduction behavior with NaN, infinity, signed zero, empty shapes and bad inputs. Match independent values, shape and output dtype.
- [ ] **0.47.5** — Exercise `matmul` and `batched_matmul` on compatible checked strides and batch broadcasting, including zero batches broadcast with a singleton, and shape failures with unchanged inputs.
- [ ] **0.47.6** — Compare solve, QR, SVD, Schur and eigen outputs by residual, rank or reconstructed invariants. Verify singular and ill-conditioned inputs and preserve Python exception classes.
- [ ] **0.47.7** — Check Python-owned output lifetimes, thread-release boundaries and allocation behavior under repeated calls. Verify refcounts, read-only flags and safe handling of rejected aliases.
- [ ] **0.47.8** — Run the expanded installed-wheel differential suite on the declared matrix and the standalone sdist. Tie any skipped fixture to its documented unsupported environment.
- [ ] **0.47.9** — Freeze the documented dtype/rank/stride and exception behavior through a clean installed-wheel upgrade. Reconcile Python/Rust dependency receipts and review interop admission.
- [ ] **0.47.10+ if needed** — Close a remaining installed-wheel shape, dtype, striding or lifetime regression before enabling protocols.

#### Python 0.48.x — Python interop and release qualification

- [ ] **0.48.0** — Ship the admitted protocol contracts after the Rust interop and ownership decisions. Scope each conversion, dispatch and native boundary against the Atlas ledger and provide a tested migration example.
- [ ] **0.48.1** — Verify admitted array and buffer conversions with shape, stride, byte order, alignment and mutability evidence. Check Python ownership and Rust-backed storage reuse.
- [ ] **0.48.2** — Verify admitted dispatch precedence, reflected call, fallback and exception rules using independent Python providers and callback logs.
- [ ] **0.48.3** — Qualify admitted native interface owner retention, borrow/release and cleanup after failure. Run stress and deterministic lifetime cases for the supported provider types.
- [ ] **0.48.4** — Verify conversion and dispatch for the admitted structured, masked and nonnumeric cases using the Rust policy and installed-wheel fixtures.
- [ ] **0.48.5** — Verify exact minimum and compatible recent NumPy versions per supported CPython/platform lane. Reconcile metadata constraints, source-build prerequisites and compatibility behavior.
- [ ] **0.48.6** — Validate reproducible release artifacts, sdist build, wheel architecture/linking and provenance end to end. Verify registry identity from a fresh virtual environment.
- [ ] **0.48.7** — Verify import, API adjustment and failure-mode migration in a cold dependent environment. Record timing, copies and allocations for representative Python boundary calls.
- [ ] **0.48.8** — Rehearse normalized beta/RC artifact metadata, dependency order and immutable promotion on the pinned release recipe. Document tested ABI and upgrade constraints.
- [ ] **0.48.9** — Sign off on installed-wheel differential coverage, supported platform/NumPy matrix, artifact evidence and public binding documentation before freezing.
- [ ] **0.48.10+ if needed** — Schedule additional documented patch sprints for any release, ABI or admitted interop gate still open.

### Major release sprints

- [ ] **Rust 1.0.0-beta.1 / Python 1.0.0b1** — Freeze the supported symbol, feature, MSRV, NumPy and platform contracts and upgrade guide. Rehearse coordinated Rust prerelease dependency resolution. Confirm maturin maps Cargo's beta version to the PyPI distribution version in wheel and sdist metadata.
- [ ] **Rust 1.0.0-rc.1 / Python 1.0.0rc1** — Run the full release matrix, SemVer and independent qualification review on the exact RC. Record package digests, provenance and downstream verification. Advance to the next RC and repeat the gates if a change is required.
- [ ] **1.0.0** — Obtain release approval. Run verification on the tagged stable revision and publish Rust packages in provider order. Verify both registry archives and the Python wheel/sdist receipts. Promote the Atlas pin after cold dependent installs resolve the released graph.

### Common verification gates

- [ ] At every sprint, record the commit, package and feature versions,
      provider sources, linked work items, commands, results and any blockers.
      Record completed work as evidence in the associated backlog item.
- [ ] Run the applicable [milestone commands](backlog/milestones.md) and
      the repository CI. Include formatting, warning-denied Clippy, locked
      tests, doctests and rustdoc. Exercise Rust default and all-feature
      builds, and the `leto` minimal and explicit alloc feature configurations.
      Run the repository's native link and applicable safety checks. Include
      platform, property, fuzz, differential and performance evidence applicable
      to the changed surface. An unavailable check remains open.
- [ ] For Rust release candidates, verify the SemVer verdict against the
      published baseline. Use standalone locked package validation and clean
      registry-only consumer resolution, including any joint prerelease
      edges. Link the two Rust manifests and the lockfile to the exact
      dependency cohort. Publish upstream requirements before dependents.
- [ ] For Python release candidates, preserve native-test linkage and
      extension-wheel linkage on their respective paths. Use the declared
      Linux, Windows and universal macOS CPython 3.9–3.13 matrix, or an
      explicitly reviewed support change before beta. Install each artifact
      in a fresh environment, verify its distribution/import identity,
      and run its applicable NumPy/SciPy tests. Check the sdist and exact
      wheel provenance and hashes with the pinned release workflow.
