//! Subview iteration along a single axis (read-only and mutable).

use super::subview::MutableWindow;
use crate::application::view::{ArrayView, ArrayViewMut};
use crate::domain::layout::Layout;
use crate::domain::remove_axis::RemoveAxis;

// Empty subviews have no physical origins.
#[inline]
fn axis_cursor<const N: usize>(layout: Layout<N>, axis: usize) -> (isize, isize) {
    if layout.shape().contains(&0) {
        (0, 0)
    } else {
        (layout.offset() as isize, layout.strides()[axis])
    }
}

/// An iterator yielding read-only subviews along a given axis.
pub struct AxisIter<'a, T, const N: usize, const M: usize> {
    data: &'a [T],
    sub_shape: [usize; M],
    sub_strides: [isize; M],
    step_stride: isize,
    current_offset: isize,
    index: usize,
    len: usize,
}

impl<'a, T, const N: usize, const M: usize> AxisIter<'a, T, N, M> {
    /// Create a new AxisIter from an ArrayView and an axis.
    pub fn new<R>(
        view: &ArrayView<'a, T, N>,
        axis: usize,
        marker: R,
    ) -> crate::domain::error::Result<Self>
    where
        R: RemoveAxis<N, SmallerShape = [usize; M], SmallerStrides = [isize; M]>,
    {
        if axis >= N {
            return Err(crate::domain::error::LetoError::StorageError {
                reason: format!("Axis {axis} out of bounds for rank {N}"),
            });
        }
        let len = view.shape()[axis];
        let sub_shape = marker.remove_shape(view.shape(), axis)?;
        let sub_strides = marker.remove_strides(view.strides(), axis)?;
        let (current_offset, step_stride) = axis_cursor(view.layout(), axis);
        view.layout().validate_storage_len(view.data().len())?;

        Ok(Self {
            data: view.data(),
            sub_shape,
            sub_strides,
            step_stride,
            current_offset,
            index: 0,
            len,
        })
    }
}

impl<'a, T, const N: usize, const M: usize> Iterator for AxisIter<'a, T, N, M> {
    type Item = ArrayView<'a, T, M>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.len {
            None
        } else {
            let offset = self.current_offset as usize;
            let layout = Layout::from_parts_unchecked(self.sub_shape, self.sub_strides, offset);
            // Only the unused cursor past the last item can overflow.
            self.current_offset = self.current_offset.wrapping_add(self.step_stride);
            self.index += 1;
            Some(ArrayView::new(layout, self.data))
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.len - self.index;
        (remaining, Some(remaining))
    }
}

impl<'a, T, const N: usize, const M: usize> ExactSizeIterator for AxisIter<'a, T, N, M> {}

/// An iterator yielding mutable subviews along a given axis.
/// Empty children retain their shape and strides and own an empty window
/// at relative offset zero.
pub struct AxisIterMut<'a, T, const N: usize, const M: usize> {
    window: MutableWindow<'a, T, M>,
    step_stride: isize,
    current_offset: isize,
    index: usize,
    len: usize,
}

impl<'a, T, const N: usize, const M: usize> AxisIterMut<'a, T, N, M> {
    /// Create a new AxisIterMut from an ArrayViewMut and an axis.
    ///
    /// # Errors
    /// [`crate::domain::error::LetoError`] if `axis >= N`, the layout does not
    /// fit its storage, or the layout is not injective (any aliasing,
    /// zero-stride or otherwise), which would make distinct subviews share
    /// physical elements.
    pub fn new<R>(
        view: ArrayViewMut<'a, T, N>,
        axis: usize,
        marker: R,
    ) -> crate::domain::error::Result<Self>
    where
        R: RemoveAxis<N, SmallerShape = [usize; M], SmallerStrides = [isize; M]>,
    {
        if axis >= N {
            return Err(crate::domain::error::LetoError::StorageError {
                reason: format!("Axis {axis} out of bounds for rank {N}"),
            });
        }
        let len = view.shape()[axis];
        let sub_shape = marker.remove_shape(view.shape(), axis)?;
        let sub_strides = marker.remove_strides(view.strides(), axis)?;
        let (current_offset, step_stride) = axis_cursor(view.layout(), axis);
        view.layout().validate_storage_len(view.len)?;
        // Distinct subviews are disjoint only under full injectivity: a
        // zero-stride check alone admits layouts (e.g. shape [2, 2], strides
        // [1, 1]) whose subviews map onto shared physical elements.
        if !view.layout().is_injective()? {
            return Err(crate::domain::error::LetoError::StorageError {
                reason: "axis mutable iterator requires an injective (non-aliasing) layout"
                    .to_string(),
            });
        }
        // RemoveAxis is a public safe trait. Its output must agree with
        // the parent before we use it to justify unchecked pointer access.
        let shape = view.shape();
        let strides = view.strides();
        if M != N - 1
            || sub_shape[..axis] != shape[..axis]
            || sub_shape[axis..] != shape[axis + 1..]
            || sub_strides[..axis] != strides[..axis]
            || sub_strides[axis..] != strides[axis + 1..]
        {
            return Err(crate::domain::error::LetoError::StorageError {
                reason: "axis marker must remove exactly the selected axis".to_string(),
            });
        }

        Ok(Self {
            window: MutableWindow::new(view, sub_shape, sub_strides),
            step_stride,
            current_offset,
            index: 0,
            len,
        })
    }
}

impl<'a, T, const N: usize, const M: usize> Iterator for AxisIterMut<'a, T, N, M> {
    type Item = ArrayViewMut<'a, T, M>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.len {
            None
        } else {
            let offset = self.current_offset as usize;
            // Only the unused cursor past the last item can overflow.
            self.current_offset = self.current_offset.wrapping_add(self.step_stride);
            self.index += 1;

            // SAFETY: each fixed axis coordinate occurs once. Removing
            // exactly this axis partitions the validated injective parent.
            Some(unsafe { self.window.at(offset) })
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.len - self.index;
        (remaining, Some(remaining))
    }
}

impl<'a, T, const N: usize, const M: usize> ExactSizeIterator for AxisIterMut<'a, T, N, M> {}
