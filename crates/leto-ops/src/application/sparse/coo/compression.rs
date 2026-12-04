//! COO compression in insertion order within each duplicate coordinate.

use super::super::compressed::{counts_to_starts, ends_to_offsets};
use crate::domain::scalar::Scalar;

const MIN_GROUPED_TRIPLETS: usize = 512;

pub(super) fn compress<T: Scalar>(
    major: &[usize],
    minor: &[usize],
    values: &[T],
    major_len: usize,
) -> (Vec<T>, Vec<usize>, Vec<usize>) {
    let mut offsets = vec![0; major_len + 1];
    if let Some(runs) = ordered_runs(major, minor) {
        let entries = major
            .iter()
            .copied()
            .zip(minor.iter().copied())
            .zip(values.iter().copied())
            .map(|((i, j), value)| (i, j, value));
        return pack_runs(entries, runs, offsets);
    }

    let (order, capacity) =
        if values.len() >= MIN_GROUPED_TRIPLETS && (2..=values.len()).contains(&major_len) {
            group_and_sort(major, minor, &mut offsets)
        } else {
            let mut order: Vec<usize> = (0..values.len()).collect();
            order.sort_unstable_by_key(|&p| (major[p], minor[p], p));
            (order, values.len())
        };
    let entries = order.into_iter().map(|p| (major[p], minor[p], values[p]));
    pack_runs(entries, capacity, offsets)
}

/// Group by major index first so the sort operates on short runs. The
/// original positions break minor-index ties without another allocation.
/// Count distinct coordinates while each sorted run is still local.
fn group_and_sort(major: &[usize], minor: &[usize], offsets: &mut [usize]) -> (Vec<usize>, usize) {
    for &i in major {
        offsets[i] += 1;
    }
    counts_to_starts(offsets);

    let mut order = vec![0; major.len()];
    for (position, &i) in major.iter().enumerate() {
        let slot = &mut offsets[i];
        order[*slot] = position;
        *slot += 1;
    }
    ends_to_offsets(offsets);
    let mut distinct = 0;
    for pair in offsets.windows(2) {
        let run = &mut order[pair[0]..pair[1]];
        run.sort_unstable_by_key(|&p| (minor[p], p));
        distinct += usize::from(!run.is_empty());
        distinct += run
            .windows(2)
            .filter(|p| minor[p[0]] != minor[p[1]])
            .count();
    }
    offsets.fill(0);
    (order, distinct)
}

/// Count distinct coordinates in an already ordered input. An inversion
/// ends the scan as soon as a permutation becomes necessary.
fn ordered_runs(major: &[usize], minor: &[usize]) -> Option<usize> {
    let mut coords = major.iter().copied().zip(minor.iter().copied());
    let Some(mut previous) = coords.next() else {
        return Some(0);
    };
    let mut runs = 1;
    for current in coords {
        if current < previous {
            return None;
        }
        runs += usize::from(current != previous);
        previous = current;
    }
    Some(runs)
}

fn pack_runs<T: Scalar>(
    entries: impl Iterator<Item = (usize, usize, T)>,
    capacity: usize,
    mut offsets: Vec<usize>,
) -> (Vec<T>, Vec<usize>, Vec<usize>) {
    let mut values = Vec::with_capacity(capacity);
    let mut minors = Vec::with_capacity(capacity);

    let mut entries = entries.peekable();
    while let Some((major, minor, mut sum)) = entries.next() {
        while let Some((_, _, value)) = entries.next_if(|&(i, j, _)| i == major && j == minor) {
            sum = sum.add(value);
        }
        if sum != T::ZERO {
            values.push(sum);
            minors.push(minor);
            offsets[major] += 1;
        }
    }
    drop(entries);
    counts_to_starts(&mut offsets);
    values.shrink_to_fit();
    minors.shrink_to_fit();
    (values, minors, offsets)
}
