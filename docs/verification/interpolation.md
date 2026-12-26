# Spline and rectilinear interpolation qualification

The existing generic `CubicSplineInterpolation::new` constructs a natural
spline on at least three points. `with_ends` accepts two or more and handles
the line and parabola limits of not-a-knot conditions. `interpolate` and
`derivative` reject queries outside the interval. `extrapolate` continues
the boundary polynomial. For periodic continuation wrap the query into
the half-open base interval before evaluation.

## Solver choices

- The natural spline and the real tridiagonal kernel proposed in #529
  share forward elimination with compact lower and upper bands. The
  natural system has a diagonal twice the sum of its interval widths.
  Its backward sweep forms coefficients in place. General callers have
  a relative cancellation check. Complex tridiagonal solves and changes
  to CFDrs or Kwavers are outside this implementation.
- `BSpline::fit` uses band LU with partial pivoting. Each row stores the
  original lower and upper bands and room for upper pivot fill. A cyclic
  permutation folds periodic couplings into a narrow band. Construction
  takes O(n k²) work and O(n k) storage for degree k. This is separate
  from dense LU growth and complex division work in #617 and #525.
- `BSpline::least_squares` streams local rows through Givens rotations,
  reusing Leto's scale-safe hypot. Weights multiply residuals. With
  sorted observations, the rightmost supported column never retreats.
  The triangular factor occupies n(k+1) scalars for n coefficients.
  A missing or numerically dependent column reports a breakdown.
- `BSpline::smoothing` weights squared residuals directly. Scaled cubic
  Taylor equations couple values, slopes, curvature and third derivatives.
  Holding the variable scaling fixed, differentiation of log absolute
  determinant along the penalty terms yields the residual degrees of
  freedom. The bounded Brent search reuses its band and tangent buffers.
  Each trial takes linear work and storage. The final B-spline coefficients
  come from the cubic blossom at adjacent knots.
- `RegularGrid` stores adjacent channels in C order. Use two channels for
  complex data with linear or tensor spline methods. Each spline axis is
  factored once. `evaluate_into` reuses a `GridWorkspace`. PCHIP contracts
  the last axis first and supports values only. Interpreting the two
  channels as complex has no invariant meaning for nonlinear PCHIP.

## Reproduction

Use Rust 1.97.0, NumPy 2.3.5, SciPy 1.17.0 and mpmath 1.3.0. The recorded
fixtures use SciPy 1.16.3 and high precision references. Only test data is
read from the pinned archive. No tsci code is compiled or imported.

```sh
set -eu
dir=$(mktemp -d)
curl -fsSL https://static.crates.io/crates/tsci-interpolate/tsci-interpolate-0.18.0.crate -o "$dir/references.crate"
echo "64fe707f5e96bf0fc133e73a26c6233daeee1da4a292307a182a9a30ae65a4da  $dir/references.crate" | sha256sum -c -
tar xzf "$dir/references.crate" -C "$dir" tsci-interpolate-0.18.0/tests/data
cargo test --locked -p leto-ops --test spline_contract
cargo build --locked --release --no-default-features -p leto-ops --example interpolation_reference --example interpolation_cost
bin=${CARGO_TARGET_DIR:-target}/release/examples
python scripts/interpolation_reference.py "$dir/tsci-interpolate-0.18.0/tests/data" "$bin/interpolation_reference"
"$bin/interpolation_cost"
```

The adapter fits batch and complex components separately and handles
periodic query wrapping and disabled extrapolation. It checks error
versus success, without requiring identical error messages. For cubic
splines it scores values and first derivatives. The exact smoothing set
checks all coefficient vectors and the 15 supplied lambda tolerances.
Grid spline comparisons use the per-output rounding column against
mpmath and twice that bound against directly solved SciPy results.

| Fixture | Rows | Largest fraction of bound |
|---|---:|---:|
| Cubic | 93 | 0.156 |
| B-spline interpolation | 167 | 0.028 |
| Weighted QR | 89 | 0.046 |
| Smoothing | 55 | 0.093 |
| High precision smoothing | 118 | 0.881 |
| Linear and nearest grids | 13 | 0.0012 |
| Spline and PCHIP grids | 83 | 0.034 |

The extra single-span fits compare against a 100-decimal-digit Bernstein
design and QR. Relative maximum coefficient errors for Leto and SciPy
were 2.83e-8 and 1.91e-7 at condition number 6.45e9, 1.16e-6 and 1.78e-6
at 2.39e11, and 1.25e-4 and 6.93e-5 at 6.45e12. Conditioning still limits
attainable accuracy.

## Local performance evidence

Linux x86-64, AMD EPYC 9V74, Rust 1.97.0. The release library had
default features disabled. The examples were linked with rustc at
optimization level 3 with one codegen unit. Times below are medians
over nine samples from one CPU-pinned run on a shared machine.
Allocation counts include input clones inside the benchmark operations.
Bytes are cumulative allocator requests. Peak resident memory was not
measured.

| Operation | Size | Median | Allocations | Requested bytes |
|---|---:|---:|---:|---:|
| Natural construction (initial) | 4096 | 64.0 µs | 6 | 196584 |
| Quintic construction | 4096 | 1.23 ms | 5 | 622688 |
| Weighted cubic QR | 4096 samples | 920 µs | 4 | 49408 |
| Fixed smoothing | 4096 | 2.53 ms | 7 | 2490424 |
| GCV | 512 | 21.9 ms | 9 | 589880 |
| Quintic grid construction | 24³ | 1.87 ms | 21 | 122640 |
| Mixed grid partial, reused storage | 24³ | 1.83 µs | 0 | 0 |
| Quintic first derivative | 4096 | 153 ns | 0 | 0 |

Before reusing buffers, GCV on the same 512 samples made 199 allocation
requests totaling 22110312 bytes. Both versions used the same penalty
selection criterion.

A separate comparison compiled the natural cubic from base 8e226500
alongside the candidate. The input was sin(10x) at equally spaced nodes
on [0,1]. All 10001 equally spaced queries at each of 512 and 4096
nodes agreed bit for bit. Five runs rotated operation order over 21
samples of 120 builds and 60000 queries each. Median paired construction
time ratios (candidate/base) were 1.045 at 512 and 0.733 at 4096.
Query ratios were 0.960 and 0.994. These measurements identified the 512-node regression.

## Construction revision

The revised natural path stages the two differently rounded secants in
the output buffers, generates the band entries as each row is eliminated,
and reuses the normalized upper diagonal for the cubic coefficients.
The ordered-node check uses a reduction. Sample finiteness is accumulated
while the two secants are formed. Natural-spline coefficient finiteness is
then accumulated during back substitution, while the separate not-a-knot
slope path inspects its three buffers together in one pass. Both inputs and
those three coefficient buffers now account for all five allocations.
The allocator harness enforces exactly 20,464 bytes at 512 nodes and
163,824 at 4,096, including the two input clones. It also enforces the
zero-allocation evaluation and smoothing workspace limits.

The hosted interpolation job compiles the original natural implementation
from 8e226500 alongside the candidate. It checks 10,001 query bit patterns
per size before timing 51 paired blocks. Each block alternates the outer
implementation around a double-length inner measurement to balance drift.
A paired ratio below one indicates faster construction. The job prints
the median and quartiles for review, since host scheduling affects wall
time. The reference replay and allocation assertions are hard failures.

For these workloads the allocation checks also bound weighted QR at
four requests and 16 bytes per sample, fixed smoothing at seven requests
and 640 bytes per sample, and a 24³ quintic grid at 21 requests and
16 KiB beyond the input value copy. These are cumulative requests for
the indicated shapes and knot densities.

A separate exact-area regression covers a degree-zero endpoint outside
the recorded interpolation cases. For nodes [0, 1, 2] and values
[1, 2, 37], the final point has zero width. The integral is 3. A positive
degree primitive must use the last nonempty interval for its limiting
value even though the original step function returns 37 at the endpoint.
