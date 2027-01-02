//! Each output is the value or logical position of a strict winner.
//! Scanning in axis order preserves the first tie and partial ordering.
use super::{Array, Layout, LetoError, RankMarker, RemoveAxis, Result, Storage, VecStorage};

#[inline]
fn winner<T: Copy>(
    mut values: impl Iterator<Item = T>,
    better: &impl Fn(T, T) -> bool,
) -> (usize, T) {
    let first = values.next().expect("non-empty reduction axis");
    values.enumerate().fold((0, first), |(i, best), (j, v)| {
        if better(best, v) {
            (j + 1, v)
        } else {
            (i, best)
        }
    })
}

pub(super) fn reduce<
    T: Copy,
    S: Storage<T>,
    U,
    F: Fn(T, T) -> bool,
    const N: usize,
    const M: usize,
>(
    arr: &Array<T, S, N>,
    axis: usize,
    better: F,
    select: impl Fn(usize, T) -> U,
    rows: impl Fn(&[T], usize, &F, &mut Vec<U>),
) -> Result<Array<U, VecStorage<U>, M>>
where
    RankMarker<N>: RemoveAxis<N, SmallerShape = [usize; M], SmallerStrides = [isize; M]>,
{
    let shape = arr.shape();
    let out = Layout::c_contiguous(RankMarker::<N>.remove_shape(shape, axis)?)?;
    let n = shape[axis];
    if n == 0 {
        return Err(LetoError::StorageError {
            reason: format!("axis {axis} has length 0"),
        });
    }
    arr.layout().validate_storage_len(arr.storage().len())?;
    let count = out.buffer_len::<U>("axis extremum output byte count")?;
    let mut result = Vec::with_capacity(count);
    if count != 0 {
        if let Some(data) = arr.as_slice() {
            // Nonempty validated shapes bound every positive suffix product.
            let width = shape[axis + 1..].iter().product::<usize>();
            for slab in data.chunks_exact(n * width) {
                if width == 1 {
                    let (index, value) = winner(slab.iter().copied(), &better);
                    result.push(select(index, value));
                } else {
                    rows(slab, width, &better, &mut result);
                }
            }
        } else {
            for lane in arr.lanes::<M>(axis)? {
                let (index, value) = winner(lane.iter().copied(), &better);
                result.push(select(index, value));
            }
        }
    }
    Array::new(out, VecStorage::new(result))
}

/// For dense outer reductions the growing output is the accumulator.
#[inline]
pub(super) fn values<T: Copy>(
    slab: &[T],
    width: usize,
    better: &impl Fn(T, T) -> bool,
    result: &mut Vec<T>,
) {
    let start = result.len();
    result.extend_from_slice(&slab[..width]);
    let best = &mut result[start..];
    for row in slab[width..].chunks_exact(width) {
        for (value, &candidate) in best.iter_mut().zip(row) {
            *value = if better(*value, candidate) {
                candidate
            } else {
                *value
            };
        }
    }
}

/// Keep only the winning positions in the output. A bounded tile of
/// corresponding values avoids vertical cache misses and a second Vec.
/// Larger user-defined types use one candidate per column instead.
#[inline]
pub(super) fn positions<T: Copy>(
    slab: &[T],
    width: usize,
    better: &impl Fn(T, T) -> bool,
    result: &mut Vec<usize>,
) {
    if size_of::<T>() > size_of::<u64>() {
        for column in 0..width {
            result.push(winner(slab[column..].iter().step_by(width).copied(), better).0);
        }
        return;
    }
    let start = result.len();
    result.resize(start + width, 0);
    for (tile, indices) in result[start..].chunks_mut(TILE).enumerate() {
        block(slab, width, tile * TILE, better, indices);
    }
}

// At most 16 KiB of temporary values per invocation. Isolating this
// frame keeps it off the large-element and contiguous-lane paths.
const TILE: usize = 2048;
#[inline(never)]
fn block<T: Copy>(
    slab: &[T],
    width: usize,
    column: usize,
    better: &impl Fn(T, T) -> bool,
    indices: &mut [usize],
) {
    let mut best = [slab[column]; TILE];
    let range = column..column + indices.len();
    let values = &mut best[..indices.len()];
    values.copy_from_slice(&slab[range.clone()]);
    for (i, row) in slab.chunks_exact(width).enumerate().skip(1) {
        let next = &row[range.clone()];
        for ((value, index), candidate) in values.iter_mut().zip(indices.iter_mut()).zip(next) {
            if better(*value, *candidate) {
                *value = *candidate;
                *index = i;
            }
        }
    }
}
