# ADR 0042: Metric methods of dimensioned geometry are traits, those of untyped geometry stay inherent

- Status: Accepted
- Date: 2026-12-27
- Class: [arch] [minor]
- Driver: [#624](https://github.com/ryancinsight/leto/issues/624)

## Context

`Vector<T, N, D, F>` and `Point<T, N, D, F>` carry an Aequitas dimension `D`,
but their metric methods ignored it. `norm`, `dot` and `distance` returned a
bare `T`, and `cross` of two lengths was again a length, so comparing an area
with a length compiled.

The results have to be quantities for an SI dimension and for `Local<D>`, whose
unit is stated at run time (Aequitas ADR 0025). Untyped geometry, `D =
Dimensionless`, is what every consumer uses today. It has to compile unchanged
and keep its bits.

Inference is the difficulty. `Vector3::from([x, y, z])` leaves `D` open, and
callers rely on a later line to settle it.

## Decision

The metric methods of `Vector` and `Point` are inherent for `D = Dimensionless`
only, with the signatures and code they had. `VectorMetric`, `CrossProduct` and
`PointMetric` in `leto::geometry::metric` are implemented for every `D` and have
methods of the same names. Their results are Aequitas quantities, with
`MultiplyDimension` as the only rule for products.

An inherent method is found before a trait method. Therefore:

- An untyped call is the same call as before, whether or not the traits are
  imported.
- A vector whose dimension is still open becomes untyped at its first metric
  call. A caller that meant a length gets a type error, never a wrong type.
- For any other `D`, and for a type parameter `D`, only the trait applies. Code
  that is generic over the dimension always gets a `Quantity`. `norm` and
  `distance` need no bound on `D`; `dot` and `cross` need
  `D: MultiplyDimension<E>`, and the squares `D: MultiplyDimension<D>`.

The operands of a dimensioned `dot` or `cross` may differ in dimension. The
triple product `(u × v) · w` needs that, and so does an edge times a normal.

A normalized vector has no dimension, and an angle is an `Angle`.

## Alternatives

- **A trait that maps `D` to the type of the result, `T` or a quantity.** The
  dimension of a cross product is then a projection. From `n.dot(g)` with an
  untyped `g` the compiler cannot conclude that the operands of `n = a × b` were
  untyped. Two functions of ritk-photogrammetry stopped compiling
  (`push_oriented_tri` and `compute_vertex_normals`), and a third did when the
  operands could also differ in dimension. Generic code would hold an opaque
  type. The map also has to list the Aequitas markers that have no exponents,
  such as the one of angles.
- **An inherent impl per marker.** `Dimensionless` is one of the `Dimension`
  types, so an impl for all of them overlaps with its own (E0592). Splitting them
  by exponent avoids that, but then an open dimension has several candidates
  (E0034).
- **New names beside the old ones.** The old methods would keep returning wrong
  types for a dimensioned vector.

## Consequences

- Dimensioned callers import the traits: `use leto::geometry::metric::*`.
  Without the import the compiler reports a missing method and names the trait.
- A dimensioned `norm`, `dot`, `distance` or `cross` changes its type, so Leto
  needs a breaking release.
- An untyped vector multiplies only an untyped one. Write `edge.dot(normal)`, or
  `CrossProduct::cross(normal, edge)` where the order matters.
- Code that is generic over `D` and returned the bare `T` of a `norm` no longer
  compiles. It returns a `Quantity<T, D>` or takes the number out of it.
- An affine dimension is not handled. The difference of two
  `Point<T, N, Position>` keeps `Position`, so their distance is a `Position`
  instead of a `Length`
  ([#626](https://github.com/ryancinsight/leto/issues/626)).
- A ratio, such as a local wave number times a local length, is a
  `Quantity<T, Dimensionless>`, as it is in Aequitas.

## Verification

- Compile-fail documentation tests refuse an area compared with a length and a
  cross product used as a length, for `Length` and for `Local<Length>`, a mesh
  distance used as metres, and a distance compared with a bare number.
- Tests compare the bits of every dimensioned result with the untyped one, over
  overflow, underflow and values that are not finite.
- A test holds the caller that the mapping trait broke.
- For x86-64 the untyped methods compile to the code of the previous release.
  Those of a length compile to the same code as the untyped ones, except
  `cap_magnitude`, which is eight instructions shorter.
