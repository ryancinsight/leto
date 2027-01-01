# Array storage and transfer contracts

[ADR 0043](../adr/0043-owned-storage.md) is proposed. This document specifies
the acceptance tests for that decision.

## Ownership invariant

For a valid shape, let n be its checked product. A zero extent gives zero
before multiplying the remaining extents. Check the array byte layout before
capacity reservation. For a nonempty non-ZST result, the owner retains the
original allocation even when the aligned payload starts later. At generator
step k the live elements are exactly [0, k). Write slot k before advancing
the count. On a single panic drop the initialized prefix by slice drop glue,
then release the original backing once. Empty and zero-sized storage has an
aligned dangling address, no provider request and the correct logical drop
count. Moving the handle must preserve its pointer and the payload's thread
restrictions.

| Transition | Required observation |
| --- | --- |
| New contiguous array | One provider allocation and one matching release for nonempty non-ZST storage. No intermediate Vec. |
| Imported Vec, contiguous prefix at offset zero | Preserve the original pointer and capacity. Drop the unused suffix exactly once before returning the Vec. |
| Imported Vec to provider storage | Move each live value once, disarm the source elements and free the original allocation through Vec. |
| Provider to Vec or NumPy via Vec | Allocate the destination under its required owner, transfer the logical elements, then release the provider base. |
| Sliced, transposed or broadcast export | Follow logical indices, respecting negative strides and repeated values. Clone repeated elements as needed. Never expose storage gaps. |
| Rejected layout or short backing | Return the typed error on fallible paths without source reads or destination mutation. Preserve documented infallible constructor failures. |

Maintain initialization guarantees in [ADR 0039](../adr/0039-zero-initialized-output-storage.md).
Do not generalize a zero-bit representation from Default. For owned operations
that reuse an input, retain the input owner and account for any required
conversion at the public boundary. Keep logical element order and numerical
precision independent of ownership.

## Baseline and acceptance

At 76fb94b an external test added to an isolated Leto 0.59.6 archive used
a counting System allocator and the Memory 0.16.0 hooks on a warmed thread.
It generated a 3 by 5 array with value 7(5i + j) + 2, compared every value
and checked provider base equality at release. Debug and release agreed.

| Measured interval | Process requests | Provider requests | Provider releases |
| --- | ---: | ---: | ---: |
| Import Vec and immediately export | 0 | 0 | 0 |
| Array2::from_shape_fn | 1 | 0 | 0 |
| Explicit Mnemosyne generation | 0 | 1 | 0 |
| Export the provider array into Vec | 1 | 0 | 1 |

The imported Vec pointer survived the round trip. The default-generation
row is the gap. The proposed result must match the explicit generation row.
Count the final release separately. Test hooks in an isolated process,
including cold and warm runs, failure injection through real layout bounds,
alignment above a segment, remote release after thread exit, generator
and destructor unwind, and both Miri borrowing models. Verify Serde round
trips and NumPy lifetime after the original array and Python views are dropped.
Check dynamic-rank iteration separately against [#495](https://github.com/ryancinsight/leto/issues/495).

## Downstream qualification

Compile real consumers with one published provider identity and repeat the
ownership assertions at their public interfaces. Baseline source examples
from the Atlas 8e95967c roster are listed below. Explicit type references
alone do not establish which paths run.

| Consumer revision | Boundary to verify |
| --- | --- |
| Apollo 586082bd | CZT plans return explicitly Mnemosyne-backed arrays. Verify provider identity and borrowed FFT inputs. |
| CFDrs e229f8a3 | cfd-3d atlas_array helpers require VecStorage. Remove storage-specific read bounds and redundant copies. |
| Coeus e2b21b28 | FFT DCT and real transforms import Vecs through explicit storage. Preserve import provenance. |
| Hephaestus 54d0006e | Host shape joins name VecStorage in the snapshot signature. Preserve alias rejection and repeated-buffer guard reuse. |
| Kwavers 588074a5 | Public electromagnetic fields expose dynamic rank with VecStorage. Coordinate the public type migration. |
| Leto 76fb94b | Exercise Leto Ops signatures and all three rank-specific NumPy exports. |

Before migration measure allocation counts, bytes and throughput with matched
shapes and layouts. Run SemVer against the prior public archives, document
every break, then test fresh consumers without path or patch overrides.
