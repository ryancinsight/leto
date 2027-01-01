//! Adjacent-pair stencils for face-centered and cell-centered outputs.
use eunomia::{NumericElement, RealField};
use leto::{ArrayView3, ArrayViewMut3, LetoError, Result};

use super::checks::assert_dst_shape;
use super::leapfrog::Axis;
use crate::application::zip::zip_mut_with;

/// For an axis of length n ≥ 2, there are n − 1 adjacent pairs. Forward
/// stores pair i at i. Backward stores it at i + 1 and repeats pair 0 at
/// the left boundary. Thus both schemes read exactly the same input pairs
/// in the same order. All other axes retain their extents and strides.
#[inline]
pub(super) fn staggered_into<T: RealField, const BACKWARD: bool>(
    field: ArrayView3<'_, T>,
    dst: &mut ArrayViewMut3<'_, T>,
    axis: Axis,
    spacing: T,
) -> Result<()> {
    let shape = field.shape();
    let d = axis.index();
    let n = shape[d];
    if n < 2 {
        let scheme = if BACKWARD {
            "StaggeredBackward"
        } else {
            "StaggeredForward"
        };
        return Err(LetoError::InvalidInput(format!(
            "{scheme}: need at least 2 points on the differentiated axis"
        )));
    }
    let mut expected = shape;
    if !BACKWARD {
        expected[d] = n - 1;
    }
    assert_dst_shape(&dst.shape(), &expected)?;

    let inv_h = <T as NumericElement>::ONE / spacing;
    let full = shape.map(|len| (0, len, 1));
    let range = |start, end| {
        let mut ranges = full;
        ranges[d] = (start, end, 1);
        ranges
    };
    let write = |out: &mut ArrayViewMut3<'_, T>, count| {
        let hi = field.slice(&range(1, count + 1))?;
        let lo = field.slice(&range(0, count))?;
        zip_mut_with(out, (&hi, &lo), |r, (&upper, &lower)| {
            *r = (upper - lower) * inv_h;
        })
    };
    if BACKWARD {
        write(&mut dst.reborrow().slice_mut(&range(1, n))?, n - 1)?;
        write(&mut dst.reborrow().slice_mut(&range(0, 1))?, 1)
    } else {
        write(dst, n - 1)
    }
}
