//! Quantile and median reductions (leto-stats / leto parity).
//!
//! A quantile generalizes the median: the `q`-quantile of a sample is the value
//! below which a fraction `q ∈ [0, 1]` of the (sorted) data lies. Because a
//! finite sample rarely has an element at the exact fractional rank `q·(n−1)`,
//! an *interpolation method* selects a value between the two bracketing order
//! statistics; [`Interpolation`] enumerates the five standard choices, matching
//! leto's `leto.quantile` and `leto-stats`' `Quantile1dExt`.

use eunomia::FloatElement;

mod rank;
mod scratch;

use crate::application::array::Array;
use crate::application::reduction::iter_elements;
use crate::domain::error::{LetoError, Result};
use crate::domain::layout::Layout;
use crate::domain::remove_axis::{RankMarker, RemoveAxis};
use crate::infrastructure::storage::{Storage, StorageMut, VecStorage};
use rank::Rank;

/// Strategy for interpolating between the two order statistics that bracket a
/// fractional rank `h = q·(n−1)`.
///
/// With sorted data `v₀ ≤ … ≤ vₙ₋₁`, `lo = ⌊h⌋`, and `g = h − lo`:
/// - [`Linear`](Interpolation::Linear): `v[lo] + g·(v[lo+1] − v[lo])` — leto's
///   default; the unique method that is continuous in `q`.
/// - [`Lower`](Interpolation::Lower): `v[lo]`.
/// - [`Higher`](Interpolation::Higher): `v[⌈h⌉]`.
/// - [`Nearest`](Interpolation::Nearest): `v[round_ties_even(h)]`.
/// - [`Midpoint`](Interpolation::Midpoint): `(v[lo] + v[⌈h⌉]) / 2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interpolation {
    /// Continuous linear interpolation (leto default).
    #[default]
    Linear,
    /// Lower of the two bracketing order statistics.
    Lower,
    /// Higher of the two bracketing order statistics.
    Higher,
    /// Whichever bracketing order statistic is nearer the fractional rank.
    Nearest,
    /// Arithmetic mean of the two bracketing order statistics.
    Midpoint,
}

/// `q`-quantile of all elements under the chosen [`Interpolation`].
///
/// # Theorem (fractional-rank quantile)
/// For a sample of size `n`, the `q`-quantile sits at fractional rank
/// `h = q·(n−1)` within the sorted order statistics `v₀ ≤ … ≤ vₙ₋₁`
/// (`0`-based, so `q = 0 → v₀`, `q = 1 → vₙ₋₁`). [`Interpolation::Linear`]
/// returns the unique value making the empirical quantile function continuous
/// and piecewise-linear in `q`; the other methods select a representative order
/// statistic without interpolation. ∎
///
/// # Errors
/// [`LetoError`] if `arr` is empty, `q ∉ [0, 1]` or non-finite, or any element
/// is NaN (which would make the sort order ill-defined).
pub fn quantile_all<T, S, const N: usize>(
    arr: &Array<T, S, N>,
    q: T,
    method: Interpolation,
) -> Result<T>
where
    T: FloatElement,
    S: Storage<T>,
{
    let q = validated_probability(q)?;
    arr.layout().validate_storage_len(arr.storage().len())?;
    let n = arr
        .layout()
        .buffer_len::<T>("quantile scratch byte count")?;
    if n == 0 {
        return Err(LetoError::StorageError {
            reason: "quantile over empty array is undefined".to_string(),
        });
    }
    let view = arr.view();
    let mut values = scratch::gather(n, iter_elements(&view).copied());
    quantile_of_slice(values.as_mut_slice(), Rank::new(q, n - 1, method), || {
        view.iter().copied()
    })
}

/// Median of all elements: `quantile_all(arr, 0.5, Linear)`.
///
/// # Errors
/// As [`quantile_all`].
pub fn median_all<T, S, const N: usize>(arr: &Array<T, S, N>) -> Result<T>
where
    T: FloatElement,
    S: Storage<T>,
{
    let half = T::ONE / T::from_integer(2);
    quantile_all(arr, half, Interpolation::Linear)
}

/// `q`-quantile along `axis` (reducing rank by one) under `method`.
///
/// Gathers each output position's axis lane, selects its brackets, and interpolates per
/// [`quantile_all`]. A single `axis_len` scratch buffer is reused
/// across all lanes — no per-lane allocation.
///
/// # Errors
/// [`LetoError`] if `axis ≥ N`, the axis is empty, `q ∉ [0, 1]` or non-finite,
/// or any element is NaN.
pub fn quantile_axis<T, S, const N: usize, const M: usize>(
    arr: &Array<T, S, N>,
    axis: usize,
    q: T,
    method: Interpolation,
) -> Result<Array<T, VecStorage<T>, M>>
where
    T: FloatElement,
    S: Storage<T>,
    RankMarker<N>: RemoveAxis<N, SmallerShape = [usize; M], SmallerStrides = [isize; M]>,
{
    if axis >= N {
        return Err(LetoError::StorageError {
            reason: format!("axis {axis} out of bounds for rank {N}"),
        });
    }
    let axis_len = arr.shape()[axis];
    if axis_len == 0 {
        return Err(LetoError::StorageError {
            reason: format!("axis {axis} has length 0; quantile is undefined"),
        });
    }
    let q = validated_probability(q)?;
    let out_layout = Layout::c_contiguous(RankMarker::<N>.remove_shape(arr.shape(), axis)?)?;
    let count = out_layout.buffer_len::<T>("quantile output byte count")?;
    let mut lanes = arr.lanes::<M>(axis)?;
    if count == 0 {
        return Array::new(out_layout, VecStorage::new(Vec::new()));
    }
    let len = Layout::c_contiguous([axis_len])?.buffer_len::<T>("quantile lane byte count")?;
    let first = lanes.next().expect("nonempty complement");
    let mut scratch = scratch::gather(len, first.iter().copied());
    let values = scratch.as_mut_slice();
    let rank = Rank::new(q, len - 1, method);
    let mut buf = Vec::with_capacity(count);
    buf.push(quantile_of_slice(values, rank, || first.iter().copied())?);
    for lane in lanes {
        if let Some(data) = lane.as_slice() {
            values.copy_from_slice(data);
        } else {
            for (slot, &v) in values.iter_mut().zip(lane.iter()) {
                *slot = v;
            }
        }
        buf.push(quantile_of_slice(values, rank, || lane.iter().copied())?);
    }
    Array::new(out_layout, VecStorage::new(buf))
}

/// Median along `axis`: `quantile_axis(arr, axis, 0.5, Linear)`.
///
/// # Errors
/// As [`quantile_axis`].
pub fn median_axis<T, S, const N: usize, const M: usize>(
    arr: &Array<T, S, N>,
    axis: usize,
) -> Result<Array<T, VecStorage<T>, M>>
where
    T: FloatElement,
    S: Storage<T>,
    RankMarker<N>: RemoveAxis<N, SmallerShape = [usize; M], SmallerStrides = [isize; M]>,
{
    let half = T::ONE / T::from_integer(2);
    quantile_axis(arr, axis, half, Interpolation::Linear)
}

fn is_double_word<T: FloatElement>() -> bool {
    core::any::TypeId::of::<T>() == core::any::TypeId::of::<eunomia::DoubleWord>()
}

fn validated_probability<T: FloatElement>(q: T) -> Result<T> {
    // Raw DoubleWord pairs compare lexicographically. Normalize once per
    // reduction so validation, endpoint shortcuts and rank extraction all
    // see the same exact probability, including cancelling words.
    let q = if is_double_word::<T>() {
        T::fused_sum(&[q])
    } else {
        q
    };
    if !q.is_finite() || q < T::ZERO || q > T::ONE {
        return Err(LetoError::StorageError {
            reason: "quantile q must be finite and within [0, 1]".to_string(),
        });
    }
    Ok(q)
}

/// Selection partitions a lane in place. Its right partition has the
/// next order statistic as its minimum. Only signed zeros can compare
/// equal with distinct representations after excluding NaNs. Recover
/// their stable ordinal from the original logical order on demand.
fn quantile_of_slice<T: FloatElement, I: Iterator<Item = T>>(
    values: &mut [T],
    rank: Rank<T>,
    source: impl Fn() -> I,
) -> Result<T> {
    if values.iter().any(|v| v.is_nan()) {
        return Err(LetoError::StorageError {
            reason: "quantile over data containing NaN is undefined".to_string(),
        });
    }
    let lo_idx = rank.index;
    let compare = |a: &T, b: &T| a.partial_cmp(b).expect("NaN rejected");
    let (_, pivot, right) = values.select_nth_unstable_by(lo_idx, compare);
    let low = *pivot;
    let high = if rank.needs_neighbor() {
        *right
            .iter()
            .min_by(|a, b| compare(a, b))
            .expect("fractional rank has upper neighbor")
    } else {
        low
    };
    let (low, high) = if low == T::ZERO || high == T::ZERO {
        let negatives = values.iter().filter(|&&v| v < T::ZERO).count();
        let stable = |v: T, k: usize| {
            if v == T::ZERO {
                source()
                    .filter(|&x| x == T::ZERO)
                    .nth(k - negatives)
                    .expect("zero rank")
            } else {
                v
            }
        };
        let lower = stable(low, lo_idx);
        (
            lower,
            if rank.needs_neighbor() {
                stable(high, lo_idx + 1)
            } else {
                lower
            },
        )
    } else {
        (low, high)
    };
    Ok(rank.interpolate(low, high))
}
