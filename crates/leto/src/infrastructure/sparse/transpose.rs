//! Common CSR/CSC transpose for the core sparse arrays.

use eunomia::NumericElement;

/// The compressed major axis is unchanged by transposing into the other format.
/// Combine duplicate minors in source order and omit exact zeros, matching
/// the core COO assembly semantics.
pub(super) fn transposed_parts<T: NumericElement>(
    offsets: &[usize],
    indices: &[usize],
    values: &[T],
) -> (Vec<T>, Vec<usize>, Vec<usize>) {
    let mut packed_offsets = Vec::with_capacity(offsets.len());
    let mut packed_indices = Vec::with_capacity(indices.len());
    let mut packed_values = Vec::with_capacity(values.len());
    let mut scratch = Vec::new();
    packed_offsets.push(0);

    for run in offsets.windows(2) {
        let span = run[0]..run[1];
        let minor = &indices[span.clone()];
        let entries = minor.iter().copied().zip(values[span].iter().copied());
        if minor.is_sorted() {
            append_run(entries, &mut packed_indices, &mut packed_values);
        } else {
            scratch.clear();
            scratch.extend(entries);
            scratch.sort_by_key(|&(index, _)| index);
            append_run(
                scratch.iter().copied(),
                &mut packed_indices,
                &mut packed_values,
            );
        }
        packed_offsets.push(packed_values.len());
    }

    packed_indices.shrink_to_fit();
    packed_values.shrink_to_fit();
    (packed_values, packed_indices, packed_offsets)
}

fn append_run<T: NumericElement>(
    entries: impl Iterator<Item = (usize, T)>,
    indices: &mut Vec<usize>,
    values: &mut Vec<T>,
) {
    let start = indices.len();
    for (index, value) in entries {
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
}

#[cfg(test)]
mod tests {
    use crate::infrastructure::sparse::{
        convert::{csc_to_csr_transpose, csr_to_csc_transpose},
        CooArray, CscArray, CsrArray, SparseStorage,
    };

    #[test]
    fn both_transposes_coalesce_in_source_order() {
        let payload = f64::from_bits(0x7ff8_0000_0000_0067);
        let coo = CooArray::from_triplets(
            5,
            7,
            [
                (3, 1, 1e16_f64),
                (0, 4, -0.0),
                (3, 1, 1.0),
                (2, 2, 2.0),
                (3, 1, -1e16),
                (3, 1, 7.0),
                (2, 2, -2.0),
                (2, 4, -3.0),
                (2, 0, payload),
            ],
        );
        let csc = csr_to_csc_transpose(&coo.to_csr());
        let csr = csc_to_csr_transpose(&CscArray::from_coo(coo));
        for matrix in [&csr as &dyn SparseStorage<f64>, &csc] {
            assert_eq!((matrix.nrows(), matrix.ncols(), matrix.nnz()), (7, 5, 3));
            assert_eq!(matrix.get(1, 3), Some(7.0));
            assert_eq!(matrix.get(4, 2), Some(-3.0));
            assert_eq!(matrix.get(0, 2).map(f64::to_bits), Some(payload.to_bits()));
            assert_eq!(matrix.get(2, 2), None);
            assert_eq!(matrix.get(4, 0), None);
        }
    }

    #[test]
    fn csr_transpose_normalizes_a_legacy_unsorted_run() {
        // Older compressed edits could leave the minors in a run unsorted.
        let csr = CsrArray::from_coo(CooArray::from_triplets(
            2,
            6,
            [(0, 4, 11.0_f64), (0, 1, 7.0)],
        ));
        assert_eq!(
            csr.row_entries(0).map(|(col, _)| col).collect::<Vec<_>>(),
            [4, 1]
        );

        let csc = csr.to_csc();
        assert_eq!(
            csc.col_entries(0)
                .map(|(row, &value)| (row, value))
                .collect::<Vec<_>>(),
            [(1, 7.0), (4, 11.0)]
        );
        assert_eq!(csc.col_nnz(1), 0);
    }

    #[test]
    fn empty_transposes_swap_shape() {
        for (rows, cols) in [(0, 0), (0, 5), (4, 0)] {
            let csc = CsrArray::<f64>::new(rows, cols).to_csc();
            let csr = CscArray::<f64>::new(rows, cols).to_csr();
            for matrix in [&csr as &dyn SparseStorage<f64>, &csc] {
                assert_eq!(
                    (matrix.nrows(), matrix.ncols(), matrix.nnz()),
                    (cols, rows, 0)
                );
            }
        }
    }
}
