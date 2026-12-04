//! Pack ordered COO entries into compressed runs.

use eunomia::NumericElement;

/// Assemble compressed buffers from entries in major/minor order. Coalescing
/// folds duplicate coordinates in input order and drops exact zeros.
pub(super) fn pack_entries<T: NumericElement, const COALESCE: bool>(
    major_len: usize,
    entries: impl IntoIterator<Item = (usize, usize, T)>,
) -> (Vec<T>, Vec<usize>, Vec<usize>) {
    let entries = entries.into_iter();
    let capacity = entries.size_hint().0;
    let mut values = Vec::with_capacity(capacity);
    let mut indices = Vec::with_capacity(capacity);
    let mut offsets = vec![0; major_len + 1];

    let mut current_major = 0;
    for (major, minor, value) in entries {
        while current_major < major {
            current_major += 1;
            offsets[current_major] = values.len();
        }
        if COALESCE {
            append_coalesced(
                offsets[current_major],
                minor,
                value,
                &mut indices,
                &mut values,
            );
        } else {
            indices.push(minor);
            values.push(value);
        }
    }
    offsets[current_major + 1..].fill(values.len());
    if COALESCE {
        indices.shrink_to_fit();
        values.shrink_to_fit();
    }
    (values, indices, offsets)
}

/// Append an entry to a sorted run. An exact zero after addition removes
/// the preceding entry, so a later duplicate starts a fresh sum.
#[inline]
pub(super) fn append_coalesced<T: NumericElement>(
    start: usize,
    index: usize,
    value: T,
    indices: &mut Vec<usize>,
    values: &mut Vec<T>,
) {
    if indices.len() > start && indices.last() == Some(&index) {
        let previous = values.last_mut().expect("each index has a value");
        *previous += value;
        if *previous == T::ZERO {
            indices.pop();
            values.pop();
        }
    } else if value != T::ZERO {
        indices.push(index);
        values.push(value);
    }
}
