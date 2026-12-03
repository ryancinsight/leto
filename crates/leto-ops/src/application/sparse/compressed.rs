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
    let mut end = 0;
    for offset in &mut offsets {
        let count = *offset;
        *offset = end;
        end += count;
    }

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
    offsets.copy_within(..columns, 1);
    offsets[0] = 0;

    (values, indices, offsets)
}
