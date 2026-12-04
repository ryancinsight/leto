//! Coordinate (COO) sparse matrix format.
//!
//! COO format stores non-zero entries as triplets (row, column, value).
//! This format is efficient for matrix construction and format conversion.

use crate::infrastructure::sparse::traits::{SparseFormat, SparseStorage, SparseStorageMut};
use eunomia::NumericElement;

// Forward declarations
use super::{CscArray, CsrArray};

/// Coordinate format sparse matrix.
///
/// Stores non-zero entries as (row, column, value) triplets.
/// Efficient for construction and format conversion, but less efficient
/// for arithmetic operations compared to CSR/CSC.
#[derive(Debug, Clone)]
pub struct CooArray<T: NumericElement> {
    /// Number of rows in the matrix.
    nrows: usize,
    /// Number of columns in the matrix.
    ncols: usize,
    /// Row indices of non-zero entries.
    row_indices: Vec<usize>,
    /// Column indices of non-zero entries.
    col_indices: Vec<usize>,
    /// Values of non-zero entries.
    data: Vec<T>,
}

impl<T: NumericElement> CooArray<T> {
    /// Creates a new empty COO matrix with the given dimensions.
    ///
    /// # Arguments
    /// * `nrows` - Number of rows
    /// * `ncols` - Number of columns
    pub fn new(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            row_indices: Vec::new(),
            col_indices: Vec::new(),
            data: Vec::new(),
        }
    }

    /// Creates a new COO matrix with pre-allocated capacity.
    ///
    /// # Arguments
    /// * `nrows` - Number of rows
    /// * `ncols` - Number of columns
    /// * `capacity` - Pre-allocated capacity for non-zero entries
    pub fn with_capacity(nrows: usize, ncols: usize, capacity: usize) -> Self {
        Self {
            nrows,
            ncols,
            row_indices: Vec::with_capacity(capacity),
            col_indices: Vec::with_capacity(capacity),
            data: Vec::with_capacity(capacity),
        }
    }

    /// Creates a COO matrix from triplets.
    ///
    /// # Arguments
    /// * `nrows` - Number of rows
    /// * `ncols` - Number of columns
    /// * `triplets` - Iterator of (row, col, value) tuples
    pub fn from_triplets<I>(nrows: usize, ncols: usize, triplets: I) -> Self
    where
        I: IntoIterator<Item = (usize, usize, T)>,
    {
        let triplets = triplets.into_iter();
        let mut coo = Self::with_capacity(nrows, ncols, triplets.size_hint().0);
        for (row, col, value) in triplets {
            coo.row_indices.push(row);
            coo.col_indices.push(col);
            coo.data.push(value);
        }
        coo
    }

    /// Returns an iterator over the non-zero entries as (row, col, value) triplets.
    pub fn entries(&self) -> impl Iterator<Item = (usize, usize, &T)> {
        self.row_indices
            .iter()
            .zip(self.col_indices.iter())
            .zip(self.data.iter())
            .map(|((&row, &col), value)| (row, col, value))
    }

    /// Materialize major/minor triplets without reordering equal coordinates.
    pub(super) fn sorted_entries<const CSC: bool>(&self) -> Vec<(usize, usize, T)> {
        let mut entries: Vec<_> = self
            .entries()
            .map(|(row, col, &value)| {
                if CSC {
                    (col, row, value)
                } else {
                    (row, col, value)
                }
            })
            .collect();
        entries.sort_by_key(|&(major, minor, _)| (major, minor));
        entries
    }

    /// Sorts entries by row, then column (required for conversion to CSR).
    pub fn sort_by_row_column(&mut self) {
        let entries = self.sorted_entries::<false>();
        self.clear();
        for (row, col, value) in entries {
            self.row_indices.push(row);
            self.col_indices.push(col);
            self.data.push(value);
        }
    }

    /// Converts to CSR format, retaining duplicate coordinates and explicit zeros.
    pub fn to_csr(&self) -> CsrArray<T> {
        CsrArray::from_row_entries(self.nrows, self.ncols, self.sorted_entries::<false>())
    }

    /// Converts to CSC format with the same shape and coordinates.
    ///
    /// Sums duplicates in insertion order and drops exact zeros. Use
    /// [`CscArray::from_coo`] to retain duplicates and explicit zeros.
    pub fn to_csc(&self) -> CscArray<T> {
        CscArray::from_column_entries::<true>(self.nrows, self.ncols, self.sorted_entries::<true>())
    }

    /// Expand a compressed major axis straight into owned COO buffers.
    pub(super) fn from_compressed<const CSC: bool>(
        nrows: usize,
        ncols: usize,
        offsets: &[usize],
        minors: &[usize],
        values: &[T],
    ) -> Self {
        let nnz = offsets[offsets.len() - 1];
        let mut majors = Vec::with_capacity(nnz);
        for (major, run) in offsets.windows(2).enumerate() {
            majors.extend(std::iter::repeat_n(major, run[1] - run[0]));
        }
        let minors = minors[..nnz].to_vec();
        let (row_indices, col_indices) = if CSC {
            (minors, majors)
        } else {
            (majors, minors)
        };
        Self {
            nrows,
            ncols,
            row_indices,
            col_indices,
            data: values[..nnz].to_vec(),
        }
    }
}

impl<T: NumericElement> SparseStorage<T> for CooArray<T> {
    fn nrows(&self) -> usize {
        self.nrows
    }

    fn ncols(&self) -> usize {
        self.ncols
    }

    fn nnz(&self) -> usize {
        self.data.len()
    }

    fn format(&self) -> SparseFormat {
        SparseFormat::Coo
    }

    fn get(&self, row: usize, col: usize) -> Option<T> {
        for (i, (&r, &c)) in self
            .row_indices
            .iter()
            .zip(self.col_indices.iter())
            .enumerate()
        {
            if r == row && c == col {
                return Some(self.data[i]);
            }
        }
        None
    }
}

impl<T: NumericElement> SparseStorageMut<T> for CooArray<T> {
    fn set(&mut self, row: usize, col: usize, value: T) {
        // Check if entry exists
        for i in 0..self.row_indices.len() {
            if self.row_indices[i] == row && self.col_indices[i] == col {
                if value == T::ZERO {
                    // Remove entry if setting to zero
                    self.row_indices.remove(i);
                    self.col_indices.remove(i);
                    self.data.remove(i);
                } else {
                    self.data[i] = value;
                }
                return;
            }
        }

        // Add new entry if value is non-zero
        if value != T::ZERO {
            self.row_indices.push(row);
            self.col_indices.push(col);
            self.data.push(value);
        }
    }

    fn add(&mut self, row: usize, col: usize, delta: T) {
        for i in 0..self.row_indices.len() {
            if self.row_indices[i] == row && self.col_indices[i] == col {
                self.data[i] += delta;
                if self.data[i] == T::ZERO {
                    self.row_indices.remove(i);
                    self.col_indices.remove(i);
                    self.data.remove(i);
                }
                return;
            }
        }

        // Add new entry if delta is non-zero
        if delta != T::ZERO {
            self.row_indices.push(row);
            self.col_indices.push(col);
            self.data.push(delta);
        }
    }

    fn remove(&mut self, row: usize, col: usize) {
        for i in 0..self.row_indices.len() {
            if self.row_indices[i] == row && self.col_indices[i] == col {
                self.row_indices.remove(i);
                self.col_indices.remove(i);
                self.data.remove(i);
                return;
            }
        }
    }

    fn reserve(&mut self, additional: usize) {
        self.row_indices.reserve(additional);
        self.col_indices.reserve(additional);
        self.data.reserve(additional);
    }

    fn clear(&mut self) {
        self.row_indices.clear();
        self.col_indices.clear();
        self.data.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coo_construction() {
        let coo = CooArray::<f64>::new(3, 3);
        assert_eq!(coo.nrows(), 3);
        assert_eq!(coo.ncols(), 3);
        assert_eq!(coo.nnz(), 0);
    }

    #[test]
    fn test_coo_from_triplets() {
        let triplets = vec![(0, 0, 1.0), (1, 1, 2.0), (2, 2, 3.0)];
        let coo = CooArray::from_triplets(3, 3, triplets);
        assert_eq!(coo.nnz(), 3);
        assert_eq!(coo.get(0, 0), Some(1.0));
        assert_eq!(coo.get(1, 1), Some(2.0));
        assert_eq!(coo.get(2, 2), Some(3.0));
    }

    #[test]
    fn borrowed_to_csr_retains_duplicate_order_and_explicit_zero() {
        let coo = CooArray::from_triplets(
            4,
            5,
            [(2, 4, 6.0_f64), (0, 1, -0.0), (2, 0, 9.0), (2, 4, 3.0)],
        );
        let csr = coo.to_csr();
        assert_eq!((csr.nrows(), csr.ncols(), csr.nnz()), (4, 5, 4));
        assert_eq!(csr.get(0, 1).map(f64::to_bits), Some((-0.0_f64).to_bits()));
        assert_eq!(
            csr.row_entries(2)
                .map(|(col, &value)| (col, value))
                .collect::<Vec<_>>(),
            [(0, 9.0), (4, 6.0), (4, 3.0)]
        );
        assert_eq!(coo.entries().next(), Some((2, 4, &6.0)));
    }

    #[test]
    fn test_coo_set_get() {
        let mut coo = CooArray::<f64>::new(3, 3);
        coo.set(0, 0, 1.0);
        assert_eq!(coo.get(0, 0), Some(1.0));
        assert_eq!(coo.get(1, 1), None);

        coo.set(0, 0, 0.0); // Set to zero should remove
        assert_eq!(coo.get(0, 0), None);
    }

    #[test]
    fn test_coo_add() {
        let mut coo = CooArray::<f64>::new(3, 3);
        coo.add(0, 0, 1.0);
        coo.add(0, 0, 2.0);
        assert_eq!(coo.get(0, 0), Some(3.0));
    }

    #[test]
    fn test_coo_remove() {
        let mut coo = CooArray::from_triplets(3, 3, vec![(0, 0, 1.0)]);
        coo.remove(0, 0);
        assert_eq!(coo.nnz(), 0);
        assert_eq!(coo.get(0, 0), None);
    }
}
