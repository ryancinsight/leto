# ADR 0042: Require representable geometry for leapfrog reconstruction

- Status: Proposed
- Date: 2027-01-01
- Class: [major]
- Issue [#667](https://github.com/ryancinsight/leto/issues/667)

## Context

`StaggeredLeapfrog3D::new` takes lengths. `from_parts` takes accelerator
reciprocals and must preserve their bits. The current contract promises
bitwise identical sweeps after rebuilding any operator from `new` using
its taps and reciprocal spacings.

At f1d18a2 an order-two operator accepts an x spacing of `f64::MAX`.
Its rounded inverse is 2⁻¹⁰²⁴. Rebuilding succeeds but reports infinity.
Rejecting just that inverse in `from_parts` breaks the reconstruction
guarantee. At the other extreme the smallest positive subnormal already
produces an infinite reciprocal in `new`.

## Proposed decision

Let P mean finite and strictly positive and R denote the rounded reciprocal
in the operator's scalar precision. On each axis, validate every argument
before division.

- For a supplied length h require P(h), P(R(h)) and P(R(R(h))). Store h
  and R(h) unchanged.
- For a supplied inverse q require P(q) and P(R(q)). Store q and R(q)
  unchanged. Never regenerate q from R(q).
- Return `LetoError::InvalidInput` with the invalid quantity and stage.
  Preserve order and tap validation.

For every admitted h, q = R(h) therefore meets both reconstruction checks.
The sweep receives exactly the original taps and scale bits. The reported
length may differ from h. The reverse direction is asymmetric because an
accelerator supplies q directly. Rebuilding from the reported lengths
of an arbitrary accelerator block carries no such guarantee.

## Boundary evidence

For binary32 and binary64 with gradual underflow and nearest-even rounding,
let p denote precision including the hidden bit and E the maximum normal
exponent. The reciprocal of x = 2^(-E-1) overflows. Its successor equals
x times (1 + 2^(3-p)). Its exact inverse lies 8 / (1 + 2^(3-p)) steps
below 2^(E+1) in the binade below that power. It rounds to eight steps
below the power, seven below the largest finite value. The inverse of
the largest finite value rounds to x. Use these as independent test
oracles. Production admission checks the actual scalar operations.

For the kth largest finite length, h = 2^(E+1) × (1 − k × 2^(-p)).
Its exact inverse exceeds x by a relative k / (2^p − k). Half a step
above x is a relative 4 / 2^p. For k = 1, 2, 3 the excess is smaller,
so the rounded inverse is x and reconstruction fails. At k = 4 it is
larger and the rounded inverse is the successor of x. Test all four
lengths explicitly for both precisions.

## Alternatives and migration

Clamping changes physical values. Widening changes device arithmetic.
Infinite reported lengths conceal invalid geometry. Narrowing admission
requires sign-off, a breaking release and a migration note. Callers must
propagate construction errors and choose a representation that can encode
their physical range. Keep the current implementation until approval.

## Verification

Exercise the predecessor, exact boundary, successor and largest finite
value in both directions on every axis. Include signed zero, negatives,
infinities and NaN. Cover each supported scalar directly. Use a supplied
inverse of 49 in binary64 on a unit-difference field to detect an extra
round trip. Compare actual gradient and divergence bits for admitted
reconstructed pairs. Keep Aequitas unit checks. Track scaled stencil
arithmetic and one-dimensional admission separately in #670 and #671.
