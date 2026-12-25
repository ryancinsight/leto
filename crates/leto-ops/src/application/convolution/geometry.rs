//! The spatial relation behind every convolution kernel.

/// One convolution's spatial axes, named by the side they index.
///
/// On every axis the two sides meet at
/// `large = small * stride + tap * dilation - padding`. A regular convolution
/// maps its input (large) to its output (small). A transposed convolution maps
/// its input (small) to its output (large). Each forward pass and each
/// gradient is one traversal of this relation, so the kernels share it.
///
/// Positions are signed offsets. The plans reject padded extents and kernels
/// past `isize::MAX`, [`Geometry::new`] replaces a stride or dilation that
/// only ever multiplies zero by one, and an empty run is all zeros. A step is
/// therefore nonzero only between two positions that both exist, so every
/// product with a view stride is an offset the layout already validated.
#[derive(Clone, Copy)]
pub(super) struct Geometry<const D: usize> {
    pub(super) small: [usize; D],
    pub(super) large: [usize; D],
    pub(super) kernel: [usize; D],
    stride: [isize; D],
    padding: [isize; D],
    dilation: [isize; D],
}

impl<const D: usize> Geometry<D> {
    pub(super) fn new(
        small: [usize; D],
        large: [usize; D],
        kernel: [usize; D],
        stride: [usize; D],
        padding: [usize; D],
        dilation: [usize; D],
    ) -> Self {
        Self {
            small,
            large,
            kernel,
            stride: core::array::from_fn(|axis| step(stride[axis], small[axis])),
            padding: padding.map(signed),
            dilation: core::array::from_fn(|axis| step(dilation[axis], kernel[axis])),
        }
    }

    /// Small-side positions whose tap `tap` lands inside the large side.
    pub(super) fn overlap(&self, axis: usize, tap: usize) -> Overlap {
        let shift = signed(tap) * self.dilation[axis] - self.padding[axis];
        let (first, end) = inside(
            shift,
            self.stride[axis],
            signed(self.small[axis]),
            signed(self.large[axis]),
        );
        let count = length(first, end);
        if count == 0 {
            return Overlap::default();
        }
        Overlap {
            small: first,
            large: shift + first * self.stride[axis],
            large_step: if count == 1 { 0 } else { self.stride[axis] },
            count,
        }
    }
}

/// A run of small-side positions and the large-side positions one tap pairs
/// them with.
#[derive(Clone, Copy, Default)]
pub(super) struct Overlap {
    pub(super) small: isize,
    pub(super) large: isize,
    pub(super) large_step: isize,
    pub(super) count: usize,
}

/// The taps that reach one output coordinate on one axis: tap
/// `tap + i * tap_step` reads position `read + i * read_step`.
#[derive(Clone, Copy, Default)]
pub(super) struct Taps {
    pub(super) read: isize,
    pub(super) read_step: isize,
    pub(super) tap: isize,
    pub(super) tap_step: isize,
    pub(super) count: usize,
}

impl Taps {
    /// Keep the taps that read inside `[0, extent)`.
    pub(super) fn clip(self, extent: usize) -> Self {
        let (first, end) = if self.read_step < 0 {
            // Mirror the axis so that the reads ascend.
            inside(
                signed(extent) - 1 - self.read,
                -self.read_step,
                signed(self.count),
                signed(extent),
            )
        } else {
            inside(
                self.read,
                self.read_step,
                signed(self.count),
                signed(extent),
            )
        };
        let count = length(first, end);
        if count == 0 {
            return Self::default();
        }
        let (read_step, tap_step) = if count == 1 {
            (0, 0)
        } else {
            (self.read_step, self.tap_step)
        };
        Self {
            read: self.read + first * self.read_step,
            read_step,
            tap: self.tap + first * self.tap_step,
            tap_step,
            count,
        }
    }

    /// Outputs `j < outputs`, each reading `j * advance` further on, that all
    /// taps reach from inside `[0, extent)`.
    pub(super) fn interior(
        self,
        advance: isize,
        outputs: usize,
        extent: usize,
    ) -> core::ops::Range<usize> {
        if self.count == 0 {
            return 0..0;
        }
        let last = self.read + (signed(self.count) - 1) * self.read_step;
        let low = self.read.min(last);
        let high = self.read.max(last);
        let first = first_nonnegative(low, advance, signed(outputs));
        let end = end_below(high, advance, signed(outputs), signed(extent)).max(first);
        first.unsigned_abs()..end.unsigned_abs()
    }

    /// The same taps, seen from the output `outputs` further on.
    pub(super) fn advanced(self, outputs: usize, advance: isize) -> Self {
        Self {
            read: self.read + signed(outputs) * advance,
            ..self
        }
    }
}

/// How a pass finds the taps that reach an output coordinate.
///
/// Implementors are zero-sized, so every kernel monomorphizes over its
/// direction and tap order.
pub(super) trait Direction<const D: usize>: Send + Sync {
    /// Extents of the side the pass writes.
    fn written(geometry: &Geometry<D>) -> [usize; D];
    /// Extents of the side the pass reads.
    fn read(geometry: &Geometry<D>) -> [usize; D];
    /// Interleaved classes of outputs that share one tap progression.
    fn phases(geometry: &Geometry<D>, axis: usize) -> usize;
    /// How far the reads move between neighbours of one class.
    fn advance(geometry: &Geometry<D>, axis: usize) -> isize;
    /// Taps for one output coordinate, before clipping to the read extent.
    fn taps(geometry: &Geometry<D>, axis: usize, position: usize) -> Taps;
}

/// Writes the small side: a forward pass, or a transposed input gradient.
pub(super) struct ToSmall;

impl<const D: usize> Direction<D> for ToSmall {
    fn written(geometry: &Geometry<D>) -> [usize; D] {
        geometry.small
    }

    fn read(geometry: &Geometry<D>) -> [usize; D] {
        geometry.large
    }

    fn phases(_: &Geometry<D>, _: usize) -> usize {
        1
    }

    fn advance(geometry: &Geometry<D>, axis: usize) -> isize {
        geometry.stride[axis]
    }

    fn taps(geometry: &Geometry<D>, axis: usize, position: usize) -> Taps {
        Taps {
            read: signed(position) * geometry.stride[axis] - geometry.padding[axis],
            read_step: geometry.dilation[axis],
            tap: 0,
            tap_step: 1,
            count: geometry.kernel[axis],
        }
    }
}

/// Writes the large side: an input gradient, or a transposed forward pass.
///
/// `DESCENDING` visits taps from last to first. That is the order in which a
/// scatter over ascending inputs reaches one output.
pub(super) struct ToLarge<const DESCENDING: bool>;

impl<const D: usize, const DESCENDING: bool> Direction<D> for ToLarge<DESCENDING> {
    fn written(geometry: &Geometry<D>) -> [usize; D] {
        geometry.large
    }

    fn read(geometry: &Geometry<D>) -> [usize; D] {
        geometry.small
    }

    fn phases(geometry: &Geometry<D>, axis: usize) -> usize {
        geometry.stride[axis]
            .unsigned_abs()
            .min(geometry.large[axis])
    }

    fn advance(_: &Geometry<D>, _: usize) -> isize {
        1
    }

    fn taps(geometry: &Geometry<D>, axis: usize, position: usize) -> Taps {
        let stride = geometry.stride[axis];
        let dilation = geometry.dilation[axis];
        let kernel = signed(geometry.kernel[axis]);
        let padded = signed(position) + geometry.padding[axis];
        // Tap `t` contributes when the stride divides `padded - t * dilation`,
        // so contributing taps repeat every `stride / gcd` taps.
        let shared = greatest_common_divisor(stride, dilation);
        let period = stride / shared;
        let first = (0..kernel.min(period)).find(|&tap| (padded - tap * dilation) % stride == 0);
        let Some(first) = first else {
            return Taps::default();
        };
        let count = (kernel - 1 - first) / period + 1;
        let ascending = Taps {
            read: (padded - first * dilation) / stride,
            read_step: -(dilation / shared),
            tap: first,
            tap_step: period,
            count: count.unsigned_abs(),
        };
        if DESCENDING {
            Taps {
                read: ascending.read + (count - 1) * ascending.read_step,
                read_step: -ascending.read_step,
                tap: ascending.tap + (count - 1) * ascending.tap_step,
                tap_step: -ascending.tap_step,
                ..ascending
            }
        } else {
            ascending
        }
    }
}

/// The `i` in `[0, count)` with `start + i * step` in `[0, extent)`, for a
/// nonnegative `step`, as `(first, end)`. The range is empty when
/// `end <= first`.
fn inside(start: isize, step: isize, count: isize, extent: isize) -> (isize, isize) {
    (
        first_nonnegative(start, step, count),
        end_below(start, step, count, extent),
    )
}

/// The first `i` in `[0, count]` with `start + i * step >= 0`.
fn first_nonnegative(start: isize, step: isize, count: isize) -> isize {
    if start >= 0 {
        0
    } else if step == 0 {
        count
    } else {
        ((-start - 1) / step + 1).min(count)
    }
}

/// The first `i` in `[0, count]` with `start + i * step >= extent`.
fn end_below(start: isize, step: isize, count: isize, extent: isize) -> isize {
    if start >= extent {
        0
    } else if step == 0 {
        count
    } else {
        ((extent - start - 1) / step + 1).min(count)
    }
}

fn length(first: isize, end: isize) -> usize {
    (end - first).max(0).unsigned_abs()
}

fn greatest_common_divisor(mut a: isize, mut b: isize) -> isize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// A stride or dilation between `positions` positions. With fewer than two
/// there is nothing to step between, and any value describes the same
/// relation.
fn step(value: usize, positions: usize) -> isize {
    if positions < 2 {
        1
    } else {
        signed(value)
    }
}

/// Convert an extent, a position or a step that the plan bounded.
pub(super) fn signed(value: usize) -> isize {
    isize::try_from(value).unwrap_or(isize::MAX)
}

#[cfg(test)]
mod tests {
    use super::{Direction, Geometry, ToLarge, ToSmall};

    /// Every (small, tap, large) triple of the relation, by definition.
    fn relation(
        small: usize,
        large: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
    ) -> Vec<(isize, isize, isize)> {
        let mut triples = Vec::new();
        for position in 0..small {
            for tap in 0..kernel {
                let padded = position * stride + tap * dilation;
                if padded >= padding && padded - padding < large {
                    triples.push((
                        position.cast_signed(),
                        tap.cast_signed(),
                        (padded - padding).cast_signed(),
                    ));
                }
            }
        }
        triples
    }

    fn visited<G: Direction<1>>(geometry: &Geometry<1>) -> Vec<(isize, isize, isize)> {
        let read_extent = G::read(geometry)[0];
        let outputs = G::written(geometry)[0];
        let mut triples = Vec::new();
        for position in 0..outputs {
            let taps = G::taps(geometry, 0, position).clip(read_extent);
            for i in 0..taps.count.cast_signed() {
                triples.push((
                    position.cast_signed(),
                    taps.tap + i * taps.tap_step,
                    taps.read + i * taps.read_step,
                ));
            }
        }
        triples
    }

    #[test]
    fn traversals_visit_the_relation_in_the_documented_order() {
        for (small, large, kernel) in [(1, 1, 1), (4, 7, 3), (5, 5, 2), (3, 11, 4), (6, 2, 5)] {
            for stride in 1..=4 {
                for padding in 0..=3 {
                    for dilation in 1..=3 {
                        let geometry = Geometry::new(
                            [small],
                            [large],
                            [kernel],
                            [stride],
                            [padding],
                            [dilation],
                        );
                        let expected = relation(small, large, kernel, stride, padding, dilation);
                        assert_eq!(visited::<ToSmall>(&geometry), expected);

                        let mut ascending: Vec<_> =
                            expected.iter().map(|&(s, t, l)| (l, t, s)).collect();
                        ascending.sort_unstable();
                        assert_eq!(visited::<ToLarge<false>>(&geometry), ascending);

                        let mut descending = ascending;
                        descending.sort_unstable_by_key(|&(l, t, _)| (l, -t));
                        assert_eq!(visited::<ToLarge<true>>(&geometry), descending);

                        let mut overlaps = Vec::new();
                        for tap in 0..kernel {
                            let run = geometry.overlap(0, tap);
                            for i in 0..run.count.cast_signed() {
                                overlaps.push((
                                    run.small + i,
                                    tap.cast_signed(),
                                    run.large + i * run.large_step,
                                ));
                            }
                        }
                        overlaps.sort_unstable();
                        assert_eq!(overlaps, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn interior_outputs_are_exactly_those_every_tap_reaches() {
        for stride in 1..=3 {
            for padding in 0..=4 {
                for dilation in 1..=3 {
                    let geometry = Geometry::new([6], [9], [3], [stride], [padding], [dilation]);
                    check_interior::<ToSmall>(&geometry);
                    check_interior::<ToLarge<false>>(&geometry);
                    check_interior::<ToLarge<true>>(&geometry);
                }
            }
        }
    }

    fn check_interior<G: Direction<1>>(geometry: &Geometry<1>) {
        let extent = G::read(geometry)[0];
        let written = G::written(geometry)[0];
        let phases = G::phases(geometry, 0);
        let advance = G::advance(geometry, 0);
        for phase in 0..phases {
            let outputs = (written - phase).div_ceil(phases);
            let taps = G::taps(geometry, 0, phase);
            let interior = taps.interior(advance, outputs, extent);
            for output in 0..outputs {
                let here = taps.advanced(output, advance);
                assert_eq!((here.read, here.tap, here.count), {
                    let direct = G::taps(geometry, 0, phase + output * phases);
                    (
                        if direct.count == 0 {
                            here.read
                        } else {
                            direct.read
                        },
                        direct.tap,
                        direct.count,
                    )
                });
                let complete = taps.count > 0 && here.clip(extent).count == taps.count;
                assert_eq!(interior.contains(&output), complete);
            }
        }
    }
}
