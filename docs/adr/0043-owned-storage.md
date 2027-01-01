# ADR 0043: Separate newly allocated arrays from imported vectors

- Status: Proposed
- Date: 2027-01-01
- Class: [arch] [major]

## Context

[Issue #679](https://github.com/ryancinsight/leto/issues/679) tracks the
default ownership boundary. At 76fb94b the default features include
`mnemosyne-memory`, but `Array1` through `Array4` still select `VecStorage`.
That type also provides a valuable guarantee. Importing a contiguous Vec
and extracting it can preserve its allocation. Installing a process allocator
inside a library would interfere with the application and would leave
foreign allocations outside that policy.

## Proposed decision

1. Leto owns shape, strides, logical order and the initialized prefix.
   Mnemosyne owns allocation, alignment padding, release and accounting.
   Use its typed Region for new fixed-size storage once the upstream
   [provider](https://github.com/ryancinsight/Mnemosyne/pull/473) is qualified.
   Do not install a global allocator.
2. Keep the storage parameter of Array and ArrayD explicit. Make generated
   owned outputs and the default owned aliases select the provider owner.
   Use the existing VecStorage type for imports and transfers where the
   allocator is the one required by Vec. A caller asking to import a vector
   without copying must name its imported owner. Borrowed and inline arrays
   retain their storage. Never change a public type through feature unification.
3. Express construction through one generic operation per initialization
   contract, selected by ownership type. Retain slice-only kernels over
   Storage and StorageMut, and use caller-provided outputs where possible.
   Replace storage-suffixed constructors and update all callers together at
   the approved breaking boundary. Avoid per-element owner tags or dispatch.
4. New owned results require the provider. Do not silently route a feature
   combination through System. Qualify [alloc-only support](https://github.com/ryancinsight/Mnemosyne/issues/474)
   before changing feature availability. Keep view and inline operations
   independent of allocation. Release the provider before upgrading consumers.

## Alternatives and compatibility

A tagged Vec-or-region owner would retain the old spelling at the cost of a
runtime branch and a less explicit export contract. Rebuilding every import
in a region would discard a valid zero-copy path. Reinterpreting a provider
pointer as a Vec would violate the release contract. The proposed separation
keeps provenance explicit at the cost of changing concrete signatures.

This changes alias expansion, trait availability, inference, constructors
and public return types. It requires sign-off and a coordinated breaking
migration with downstream compilation and a migration guide. Preserve the
existing versioned boundary through a deprecation window where feasible.
Do not introduce internal compatibility aliases. No API or feature changes
are authorized by this proposal.

See the [storage design and qualification matrix](../design/owned-storage.md).
