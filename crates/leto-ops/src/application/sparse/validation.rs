//! Validate the integer structure shared by CSR and CSC owned and borrowed matrices.

use leto::{LetoError, Result};

/// Validate the buffers in major/minor order. `CSC` selects the diagnostic
/// vocabulary at compile time. Values are only needed for their length.
pub(super) fn validate_compressed_parts<const CSC: bool>(
    nnz: usize,
    indices: &[usize],
    offsets: &[usize],
    major_len: usize,
    minor_len: usize,
) -> Result<()> {
    check_parts(nnz, indices, offsets, major_len, minor_len)
        .map_err(InvalidParts::storage_error::<CSC>)
}

enum InvalidParts {
    MajorOverflow,
    OffsetLength,
    IndexLength,
    Endpoints,
    OffsetOrder,
    IndexRange,
    IndexOrder,
}

impl InvalidParts {
    #[cold]
    fn storage_error<const CSC: bool>(self) -> LetoError {
        let [format, ptr, dim, indices, major, minor] = if CSC {
            ["CSC", "col_ptr", "ncols", "row_indices", "column", "row"]
        } else {
            ["CSR", "row_ptr", "nrows", "col_indices", "row", "column"]
        };
        let reason = match self {
            Self::MajorOverflow => format!("invalid {format}: {dim} + 1 overflows usize"),
            Self::OffsetLength => format!("invalid {format}: {ptr} length must be {dim} + 1"),
            Self::IndexLength => format!("invalid {format}: {indices} and values lengths differ"),
            Self::Endpoints => format!("invalid {format}: {ptr} must start at 0 and end at nnz"),
            Self::OffsetOrder => format!("invalid {format}: {ptr} must be non-decreasing"),
            Self::IndexRange => format!("invalid {format}: {minor} index out of range"),
            Self::IndexOrder => {
                format!(
                    "invalid {format}: {minor} indices in each {major} must be strictly increasing"
                )
            }
        };
        LetoError::StorageError { reason }
    }
}

fn check_parts(
    nnz: usize,
    indices: &[usize],
    offsets: &[usize],
    major_len: usize,
    minor_len: usize,
) -> core::result::Result<(), InvalidParts> {
    let expected_offsets = major_len
        .checked_add(1)
        .ok_or(InvalidParts::MajorOverflow)?;
    if offsets.len() != expected_offsets {
        return Err(InvalidParts::OffsetLength);
    }
    if indices.len() != nnz {
        return Err(InvalidParts::IndexLength);
    }
    if offsets.first() != Some(&0) || offsets.last() != Some(&nnz) {
        return Err(InvalidParts::Endpoints);
    }

    for pair in offsets.windows(2) {
        let Some(run) = indices.get(pair[0]..pair[1]) else {
            // With correct endpoints an invalid range implies descending offsets.
            return Err(InvalidParts::OffsetOrder);
        };
        // Strict order means the last index is the only bound we need to check.
        if run.last().is_some_and(|&last| last >= minor_len) || run.windows(2).any(|p| p[0] >= p[1])
        {
            return Err(diagnose_minor_failure(indices, offsets, minor_len));
        }
    }
    Ok(())
}

/// Keep the original error precedence for buffers with multiple faults.
#[cold]
fn diagnose_minor_failure(indices: &[usize], offsets: &[usize], minor_len: usize) -> InvalidParts {
    if offsets.windows(2).any(|p| p[0] > p[1]) {
        InvalidParts::OffsetOrder
    } else if indices.iter().any(|&index| index >= minor_len) {
        InvalidParts::IndexRange
    } else {
        InvalidParts::IndexOrder
    }
}
