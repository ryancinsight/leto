//! Direct kernels over the convolution relation.
//!
//! A pass writes one row of its output's last axis at a time. It decodes the
//! row's coordinates and tap ranges once, then holds a tile of neighbouring
//! outputs in registers while every tap runs over them. Each output adds its
//! terms in read-channel order and then in the tap order of its
//! [`Direction`], so results do not depend on the tile width or on how rows
//! are spread over tasks.

use super::coordinates::decode_index;
use super::geometry::{signed, Direction, Geometry, Taps};
use crate::domain::scalar::Scalar;
use leto::{ArrayView, ArrayViewMut};

/// A read-only operand addressed by raw offsets that its layout validated.
#[derive(Clone, Copy)]
pub(super) struct Operand<'a, T, const D: usize> {
    data: &'a [T],
    origin: isize,
    lead: [isize; 2],
    spatial: [isize; D],
}

impl<'a, T, const D: usize> Operand<'a, T, D> {
    pub(super) fn new<const R: usize>(view: &ArrayView<'a, T, R>) -> Self {
        let strides = view.strides();
        Self {
            data: view.data(),
            origin: signed(view.offset()),
            lead: [strides[0], strides[1]],
            spatial: core::array::from_fn(|axis| strides[axis + 2]),
        }
    }

    /// The same operand with its two leading axes exchanged.
    pub(super) fn swapped(self) -> Self {
        Self {
            lead: [self.lead[1], self.lead[0]],
            ..self
        }
    }

    fn channel(&self, first: usize, second: usize) -> isize {
        self.origin + signed(first) * self.lead[0] + signed(second) * self.lead[1]
    }
}

/// One pass that writes every output of a [`Direction`]'s written side.
pub(super) struct Gather<'a, T, const D: usize> {
    pub(super) geometry: Geometry<D>,
    /// `[batch, read channel, spatial...]`
    pub(super) read: Operand<'a, T, D>,
    /// `[written channel, read channel, taps...]`
    pub(super) weight: Operand<'a, T, D>,
    pub(super) read_channels: usize,
}

/// Lanes a tile holds: 128 bytes, half of the baseline x86-64 or `AArch64`
/// vector file, which leaves registers for the reads.
const fn tile_lanes<T>() -> usize {
    match size_of::<T>() {
        0..=4 => 32,
        5..=8 => 16,
        _ => 8,
    }
}

impl<T: Scalar, const D: usize> Gather<'_, T, D> {
    /// Write `initial(channel)` plus every term into `output`.
    pub(super) fn assign<G: Direction<D>, const R: usize>(
        &self,
        output: &mut ArrayViewMut<'_, T, R>,
        initial: impl Fn(usize) -> T + Send + Sync,
    ) {
        self.run::<G, R>(output, initial, |slot, sum| *slot = sum);
    }

    /// Add every term's sum to `output`.
    pub(super) fn accumulate<G: Direction<D>, const R: usize>(
        &self,
        output: &mut ArrayViewMut<'_, T, R>,
    ) {
        self.run::<G, R>(output, |_| T::ZERO, |slot, sum| *slot += sum);
    }

    fn run<G: Direction<D>, const R: usize>(
        &self,
        output: &mut ArrayViewMut<'_, T, R>,
        initial: impl Fn(usize) -> T + Send + Sync,
        write: impl Fn(&mut T, T) + Copy + Send + Sync,
    ) {
        let shape = output.shape();
        let row_len = shape[R - 1];
        if shape.contains(&0) {
            return;
        }
        let mut rows_shape = shape;
        rows_shape[R - 1] = 1;

        if let Some(values) = output.as_mut_slice() {
            let taps: usize = self.geometry.kernel.iter().product();
            let row_bytes = row_len
                .saturating_mul(self.read_channels)
                .saturating_mul(taps)
                .saturating_mul(size_of::<T>());
            for_each_row(values, row_len, row_bytes, |row, values| {
                let mut index = [0; R];
                decode_index(row, &rows_shape, &mut index);
                self.row::<G, R>(&index, initial(index[1]), |position, sum| {
                    write(&mut values[position], sum);
                });
            });
            return;
        }

        let rows: usize = rows_shape.iter().product();
        let mut index = [0; R];
        for row in 0..rows {
            decode_index(row, &rows_shape, &mut index);
            self.row::<G, R>(&index, initial(index[1]), |position, sum| {
                let mut target = index;
                target[R - 1] = position;
                write(&mut output[target], sum);
            });
        }
    }

    /// Emit `(last-axis position, sum)` for one output row.
    fn row<G: Direction<D>, const R: usize>(
        &self,
        index: &[usize; R],
        initial: T,
        mut emit: impl FnMut(usize, T),
    ) {
        let geometry = &self.geometry;
        let read = G::read(geometry);
        let last = D - 1;
        let row_len = G::written(geometry)[last];

        let mut outer = Outer {
            read: self.read.channel(index[0], 0),
            weight: self.weight.channel(index[1], 0),
            read_steps: [0; D],
            weight_steps: [0; D],
            counts: [1; D],
        };
        for axis in 0..last {
            let taps = G::taps(geometry, axis, index[axis + 2]).clip(read[axis]);
            outer.bind(
                axis,
                taps,
                self.read.spatial[axis],
                self.weight.spatial[axis],
            );
        }

        let phases = G::phases(geometry, last);
        let advance = G::advance(geometry, last);
        for phase in 0..phases {
            let outputs = (row_len - phase).div_ceil(phases);
            let taps = G::taps(geometry, last, phase);
            let interior = taps.interior(advance, outputs, read[last]);
            let position = |output: usize| phase + output * phases;

            for output in (0..interior.start).chain(interior.end..outputs) {
                let taps = taps.advanced(output, advance).clip(read[last]);
                let [sum] = self.tile::<1>(&outer, taps, advance, initial);
                emit(position(output), sum);
            }

            let mut next = interior.start;
            let mut tiles = Tiles {
                pass: self,
                outer: &outer,
                taps,
                advance,
                initial,
                end: interior.end,
            };
            let mut sink = |output: usize, sum: T| emit(position(output), sum);
            if tile_lanes::<T>() == 32 {
                next = tiles.fill::<32>(next, &mut sink);
            }
            if tile_lanes::<T>() >= 16 {
                next = tiles.fill::<16>(next, &mut sink);
            }
            next = tiles.fill::<8>(next, &mut sink);
            next = tiles.fill::<4>(next, &mut sink);
            tiles.fill::<1>(next, &mut sink);
        }
    }

    /// Sums for `N` neighbouring outputs that every tap in `taps` reaches.
    #[inline]
    fn tile<const N: usize>(
        &self,
        outer: &Outer<D>,
        taps: Taps,
        advance: isize,
        initial: T,
    ) -> [T; N] {
        let last = D - 1;
        let read_stride = self.read.spatial[last];
        let weight_stride = self.weight.spatial[last];
        let lane_step = advance * read_stride;
        let mut sums = [initial; N];
        for channel in 0..self.read_channels {
            outer.for_each(
                signed(channel) * self.read.lead[1] + taps.read * read_stride,
                signed(channel) * self.weight.lead[1] + taps.tap * weight_stride,
                |read, weight| {
                    let mut lanes = sums;
                    for tap in 0..signed(taps.count) {
                        let factor =
                            self.weight.data[offset(weight + tap * taps.tap_step * weight_stride)];
                        let start = read + tap * taps.read_step * read_stride;
                        if lane_step == 1 {
                            let start = offset(start);
                            let source = &self.read.data[start..start + N];
                            for (lane, &value) in lanes.iter_mut().zip(source) {
                                *lane += value * factor;
                            }
                        } else {
                            let mut at = start;
                            for lane in &mut lanes {
                                *lane += self.read.data[offset(at)] * factor;
                                at += lane_step;
                            }
                        }
                    }
                    sums = lanes;
                },
            );
        }
        sums
    }
}

/// The interior of one output row, consumed by tiles of falling width.
struct Tiles<'a, 'data, T, const D: usize> {
    pass: &'a Gather<'data, T, D>,
    outer: &'a Outer<D>,
    taps: Taps,
    advance: isize,
    initial: T,
    end: usize,
}

impl<T: Scalar, const D: usize> Tiles<'_, '_, T, D> {
    fn fill<const N: usize>(&mut self, mut next: usize, emit: &mut impl FnMut(usize, T)) -> usize {
        while next + N <= self.end {
            let taps = self.taps.advanced(next, self.advance);
            let sums = self
                .pass
                .tile::<N>(self.outer, taps, self.advance, self.initial);
            for (lane, sum) in sums.into_iter().enumerate() {
                emit(next + lane, sum);
            }
            next += N;
        }
        next
    }
}

/// The taps of every axis but the last, as offsets into both operands.
struct Outer<const D: usize> {
    read: isize,
    weight: isize,
    read_steps: [isize; D],
    weight_steps: [isize; D],
    counts: [usize; D],
}

impl<const D: usize> Outer<D> {
    fn bind(&mut self, axis: usize, taps: Taps, read_stride: isize, weight_stride: isize) {
        self.read += taps.read * read_stride;
        self.weight += taps.tap * weight_stride;
        self.read_steps[axis] = taps.read_step * read_stride;
        self.weight_steps[axis] = taps.tap_step * weight_stride;
        self.counts[axis] = taps.count;
    }

    /// Visit `(read, weight)` offsets in row-major order.
    #[inline]
    fn for_each(&self, read: isize, weight: isize, mut visit: impl FnMut(isize, isize)) {
        if self.counts.contains(&0) {
            return;
        }
        let mut read = self.read + read;
        let mut weight = self.weight + weight;
        let mut index = [0; D];
        loop {
            visit(read, weight);
            // The last axis always has one entry: tiles run its taps.
            let mut axis = D - 1;
            loop {
                if axis == 0 {
                    return;
                }
                axis -= 1;
                index[axis] += 1;
                read += self.read_steps[axis];
                weight += self.weight_steps[axis];
                if index[axis] < self.counts[axis] {
                    break;
                }
                let rewind = signed(index[axis]);
                read -= rewind * self.read_steps[axis];
                weight -= rewind * self.weight_steps[axis];
                index[axis] = 0;
            }
        }
    }
}

/// The weight gradient: every pair of positions a tap joins.
pub(super) struct TapGradient<'a, T, const D: usize> {
    pub(super) geometry: Geometry<D>,
    /// `[batch, small channel, spatial...]`
    pub(super) small: Operand<'a, T, D>,
    /// `[batch, large channel, spatial...]`
    pub(super) large: Operand<'a, T, D>,
    pub(super) batch: usize,
}

/// Partial sums a reduction keeps. Each lane adds every `REDUCTION_LANES`-th
/// term and the lanes are then added pairwise, so the rounding error grows
/// with a sixteenth of the terms that one running sum would chain.
const REDUCTION_LANES: usize = 16;

impl<T: Scalar, const D: usize> TapGradient<'_, T, D> {
    /// Add the gradient to `target`, shaped
    /// `[small channel, large channel, taps...]`.
    pub(super) fn accumulate<const R: usize>(&self, target: &mut ArrayViewMut<'_, T, R>) {
        let shape = target.shape();
        if shape.contains(&0) {
            return;
        }
        if let Some(values) = target.as_mut_slice() {
            let positions: usize = self.geometry.small.iter().product();
            let element_bytes = self
                .batch
                .saturating_mul(positions)
                .saturating_mul(2 * size_of::<T>());
            for_each_row(values, 1, element_bytes, |element, value| {
                let mut index = [0; R];
                decode_index(element, &shape, &mut index);
                value[0] += self.element(&index);
            });
            return;
        }
        let elements: usize = shape.iter().product();
        let mut index = [0; R];
        for element in 0..elements {
            decode_index(element, &shape, &mut index);
            target[index] += self.element(&index);
        }
    }

    fn element<const R: usize>(&self, index: &[usize; R]) -> T {
        let last = D - 1;
        let mut rows = Outer {
            read: 0,
            weight: 0,
            read_steps: [0; D],
            weight_steps: [0; D],
            counts: [1; D],
        };
        for axis in 0..last {
            let run = self.geometry.overlap(axis, index[axis + 2]);
            rows.read += run.small * self.small.spatial[axis];
            rows.weight += run.large * self.large.spatial[axis];
            rows.read_steps[axis] = self.small.spatial[axis];
            rows.weight_steps[axis] = run.large_step * self.large.spatial[axis];
            rows.counts[axis] = run.count;
        }
        let run = self.geometry.overlap(last, index[last + 2]);
        let small_step = self.small.spatial[last];
        let large_step = run.large_step * self.large.spatial[last];
        let mut lanes = [T::ZERO; REDUCTION_LANES];
        for batch in 0..self.batch {
            rows.for_each(
                self.small.channel(batch, index[0]) + run.small * small_step,
                self.large.channel(batch, index[1]) + run.large * self.large.spatial[last],
                |small, large| {
                    if run.count == 0 {
                        return;
                    }
                    if small_step == 1 && large_step == 1 {
                        let small = &self.small.data[offset(small)..][..run.count];
                        let large = &self.large.data[offset(large)..][..run.count];
                        add_products(&mut lanes, small, large);
                    } else {
                        let (mut small, mut large) = (small, large);
                        for term in 0..run.count {
                            lanes[term % REDUCTION_LANES] +=
                                self.small.data[offset(small)] * self.large.data[offset(large)];
                            small += small_step;
                            large += large_step;
                        }
                    }
                },
            );
        }
        pairwise(lanes)
    }
}

/// Add `gradient`'s sum over batches and positions to each channel of `target`.
pub(super) fn accumulate_channel_sums<T: Scalar, const R: usize>(
    gradient: &ArrayView<'_, T, R>,
    target: &mut ArrayViewMut<'_, T, 1>,
) {
    let shape = gradient.shape();
    let strides = gradient.strides();
    let data = gradient.data();
    if shape.contains(&0) {
        return;
    }
    let mut rows_shape = shape;
    rows_shape[1] = 1;
    rows_shape[R - 1] = 1;
    let rows: usize = rows_shape.iter().product();
    for channel in 0..shape[1] {
        let mut lanes = [T::ZERO; REDUCTION_LANES];
        for row in 0..rows {
            let mut index = [0; R];
            decode_index(row, &rows_shape, &mut index);
            index[1] = channel;
            let mut at = signed(gradient.offset());
            for (position, stride) in index.iter().zip(strides) {
                at += signed(*position) * stride;
            }
            if strides[R - 1] == 1 {
                let values = &data[offset(at)..][..shape[R - 1]];
                let mut chunks = values.chunks_exact(REDUCTION_LANES);
                for chunk in &mut chunks {
                    for (lane, &value) in lanes.iter_mut().zip(chunk) {
                        *lane += value;
                    }
                }
                for (lane, &value) in lanes.iter_mut().zip(chunks.remainder()) {
                    *lane += value;
                }
            } else {
                for term in 0..shape[R - 1] {
                    lanes[term % REDUCTION_LANES] += data[offset(at)];
                    at += strides[R - 1];
                }
            }
        }
        target[channel] += pairwise(lanes);
    }
}

#[inline]
fn add_products<T: Scalar>(lanes: &mut [T; REDUCTION_LANES], left: &[T], right: &[T]) {
    let mut sums = *lanes;
    let mut left = left.chunks_exact(REDUCTION_LANES);
    let mut right = right.chunks_exact(REDUCTION_LANES);
    for (left, right) in (&mut left).zip(&mut right) {
        for ((sum, &left), &right) in sums.iter_mut().zip(left).zip(right) {
            *sum += left * right;
        }
    }
    let tail = left.remainder().iter().zip(right.remainder());
    for (sum, (&left, &right)) in sums.iter_mut().zip(tail) {
        *sum += left * right;
    }
    *lanes = sums;
}

fn pairwise<T: Scalar>(mut lanes: [T; REDUCTION_LANES]) -> T {
    let mut width = REDUCTION_LANES;
    while width > 1 {
        width /= 2;
        for lane in 0..width {
            lanes[lane] += lanes[lane + width];
        }
    }
    lanes[0]
}

/// Convert an in-bounds offset. A negative one would come from a broken
/// layout and fails the slice access that follows.
#[inline]
fn offset(value: isize) -> usize {
    value.cast_unsigned()
}

/// Run `row(index, values)` over consecutive rows of a dense output, on the
/// runtime's workers once the pass moves enough bytes.
fn for_each_row<T: Scalar>(
    output: &mut [T],
    row_len: usize,
    row_bytes: usize,
    row: impl Fn(usize, &mut [T]) + Send + Sync,
) {
    crate::infrastructure::parallel::for_each_plane_mut(output, row_len, row_bytes, row);
}
