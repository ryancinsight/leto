//! Regroup validated CSR entries into the compressed order of their columns.

use super::csr::CsrView;
use crate::domain::scalar::Scalar;

/// Build the buffers shared by CSC(A) and CSR(Aᵀ).
///
/// The pointer buffer starts as a histogram, becomes a prefix sum, and then
/// serves as the write cursors. After the scatter, each cursor is the end of
/// its column. Shifting those ends one slot to the right restores offsets.
pub(super) fn regroup_csr<T: Scalar>(source: &CsrView<'_, T>) -> (Vec<T>, Vec<usize>, Vec<usize>) {
    let (source_values, source_columns, source_offsets) = source.as_parts();
    let columns = source.ncols();
    let mut offsets = vec![0; columns + 1];
    for &column in source_columns {
        offsets[column] += 1;
    }
    counts_to_starts(&mut offsets);

    let mut values = vec![T::ZERO; source_values.len()];
    let mut indices = vec![0; source_values.len()];
    for row in 0..source.nrows() {
        for entry in source_offsets[row]..source_offsets[row + 1] {
            let column = source_columns[entry];
            let slot = offsets[column];
            values[slot] = source_values[entry];
            indices[slot] = row;
            offsets[column] += 1;
        }
    }
    ends_to_offsets(&mut offsets);

    (values, indices, offsets)
}

/// Replace counts (including a trailing zero) with their exclusive prefix sums.
pub(super) fn counts_to_starts(offsets: &mut [usize]) -> usize {
    let mut end = 0;
    for offset in offsets {
        let count = *offset;
        *offset = end;
        end += count;
    }
    end
}

/// Restore compressed offsets after advancing each start cursor to its end.
pub(super) fn ends_to_offsets(offsets: &mut [usize]) {
    offsets.copy_within(..offsets.len() - 1, 1);
    offsets[0] = 0;
}
