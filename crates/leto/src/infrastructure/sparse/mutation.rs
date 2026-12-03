//! In-place structural edits shared by row- and column-compressed arrays.

use eunomia::NumericElement;

pub(super) struct CompressedMut<'a, T> {
    offsets: &'a mut [usize],
    indices: &'a mut Vec<usize>,
    values: &'a mut Vec<T>,
    minor_len: usize,
}

impl<'a, T: NumericElement> CompressedMut<'a, T> {
    pub(super) fn new(
        offsets: &'a mut [usize],
        indices: &'a mut Vec<usize>,
        values: &'a mut Vec<T>,
        minor_len: usize,
    ) -> Self {
        Self {
            offsets,
            indices,
            values,
            minor_len,
        }
    }

    pub(super) fn set(&mut self, major: usize, minor: usize, value: T) {
        self.edit(major, minor, |_| value);
    }

    pub(super) fn add(&mut self, major: usize, minor: usize, delta: T) {
        self.edit(major, minor, |old| {
            old.map_or(delta, |mut value| {
                value += delta;
                value
            })
        });
    }

    pub(super) fn remove(&mut self, major: usize, minor: usize) {
        if self.in_bounds(major, minor) {
            self.set(major, minor, T::ZERO);
        }
    }

    pub(super) fn reserve(&mut self, additional: usize) {
        self.indices.reserve(additional);
        self.values.reserve(additional);
    }

    pub(super) fn clear(&mut self) {
        self.indices.clear();
        self.values.clear();
        self.offsets.fill(0);
    }

    fn in_bounds(&self, major: usize, minor: usize) -> bool {
        major < self.offsets.len() - 1 && minor < self.minor_len
    }

    fn edit(&mut self, major: usize, minor: usize, update: impl FnOnce(Option<T>) -> T) {
        assert!(
            self.in_bounds(major, minor),
            "sparse coordinate out of bounds"
        );

        let start = self.offsets[major];
        let end = self.offsets[major + 1];
        // A lower bound also selects the first stored duplicate, as COO edits do.
        let slot = start + self.indices[start..end].partition_point(|&index| index < minor);
        let present = slot < end && self.indices[slot] == minor;
        let value = update(present.then(|| self.values[slot]));

        match (present, value == T::ZERO) {
            (true, false) => self.values[slot] = value,
            (true, true) => {
                self.values.remove(slot);
                self.indices.remove(slot);
                for offset in &mut self.offsets[major + 1..] {
                    *offset -= 1;
                }
            }
            (false, false) => {
                // Reserve both buffers before changing their lengths.
                self.reserve(1);
                self.values.insert(slot, value);
                self.indices.insert(slot, minor);
                for offset in &mut self.offsets[major + 1..] {
                    *offset += 1;
                }
            }
            (false, true) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::infrastructure::sparse::{CooArray, CscArray, SparseStorage, SparseStorageMut};
    use std::panic::{catch_unwind, AssertUnwindSafe};

    fn exercise<T: SparseStorageMut<i32>>(matrix: &mut T) {
        matrix.reserve(5);
        matrix.set(0, 6, -4);
        matrix.add(0, 1, 3);
        matrix.add(1, 6, 8);
        matrix.set(2, 3, 19);

        assert_eq!(matrix.get(0, 6), Some(-4));
        assert_eq!(matrix.get(0, 1), Some(3));
        assert_eq!(matrix.get(1, 6), Some(8));
        assert_eq!(matrix.get(2, 3), Some(19));
        assert_eq!(matrix.get(3, 5), Some(13));
        assert_eq!(matrix.nnz(), 5);

        matrix.add(0, 6, 4);
        matrix.set(1, 6, 0);
        matrix.remove(2, 3);
        matrix.remove(2, 4);
        matrix.remove(4, 0);
        assert_eq!(matrix.get(0, 6), None);
        assert_eq!(matrix.get(1, 6), None);
        assert_eq!(matrix.get(2, 3), None);
        assert_eq!(matrix.get(3, 5), Some(13));
        assert_eq!(matrix.nnz(), 2);
    }

    #[test]
    fn compressed_edits_keep_earlier_insertions_in_their_own_runs() {
        let coo = CooArray::from_triplets(4, 7, [(2, 3, 11_i32), (3, 5, 13)]);
        let mut csr = coo.to_csr();
        let mut csc = CscArray::from_coo(coo);
        exercise(&mut csr);
        exercise(&mut csc);

        assert_eq!(
            csr.row_entries(0)
                .map(|(col, &value)| (col, value))
                .collect::<Vec<_>>(),
            [(1, 3)]
        );
        assert_eq!(
            csc.col_entries(5)
                .map(|(row, &value)| (row, value))
                .collect::<Vec<_>>(),
            [(3, 13)]
        );
        csr.clear();
        csc.clear();
        csr.set(3, 0, 8);
        csc.set(3, 0, 8);
        assert_eq!(
            (csr.nrows(), csr.ncols(), csr.nnz(), csr.get(3, 0)),
            (4, 7, 1, Some(8))
        );
        assert_eq!(
            (csc.nrows(), csc.ncols(), csc.nnz(), csc.get(3, 0)),
            (4, 7, 1, Some(8))
        );
    }

    #[test]
    fn compressed_edits_change_the_first_duplicate() {
        let coo = CooArray::from_triplets(2, 4, [(1, 3, 5_i32), (1, 3, 12)]);
        let mut csr = coo.to_csr();
        let mut csc = CscArray::from_coo(coo);
        for matrix in [&mut csr as &mut dyn SparseStorageMut<i32>, &mut csc] {
            matrix.add(1, 3, 3);
            assert_eq!(matrix.get(1, 3), Some(8));
            assert_eq!(matrix.nnz(), 2);
            matrix.set(1, 3, 0);
            assert_eq!(matrix.get(1, 3), Some(12));
            assert_eq!(matrix.nnz(), 1);
        }
    }

    #[test]
    fn out_of_bounds_writes_leave_compressed_storage_unchanged() {
        let coo = CooArray::from_triplets(2, 4, [(1, 3, 5_i32)]);
        let mut csr = coo.to_csr();
        let mut csc = CscArray::from_coo(coo);
        for matrix in [&mut csr as &mut dyn SparseStorageMut<i32>, &mut csc] {
            assert!(catch_unwind(AssertUnwindSafe(|| matrix.set(2, 0, 1))).is_err());
            assert!(catch_unwind(AssertUnwindSafe(|| matrix.add(0, 4, 1))).is_err());
            assert_eq!(matrix.get(1, 3), Some(5));
            assert_eq!(matrix.nnz(), 1);
        }
    }
}
