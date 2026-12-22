//! Physical window shared by mutable lane and axis iteration.

use crate::{ArrayViewMut, Layout};
use std::marker::PhantomData;
use std::ptr::NonNull;

/// Sibling subviews differ only by translation. Compute their relative
/// origin, span and slice access once, outside the iteration loop.
pub(super) struct MutableWindow<'a, T, const M: usize> {
    ptr: NonNull<T>,
    shape: [usize; M],
    strides: [isize; M],
    relative: usize,
    len: usize,
    shared: bool,
    marker: PhantomData<&'a mut [T]>,
}

impl<'a, T, const M: usize> MutableWindow<'a, T, M> {
    #[inline]
    pub(super) fn new<const N: usize>(
        parent: ArrayViewMut<'a, T, N>,
        shape: [usize; M],
        strides: [isize; M],
    ) -> Self {
        // An empty parent either yields nothing or yields only empty
        // children. Even the first origin need not be in the allocation.
        let (relative, len, shared) = if parent.shape().contains(&0) {
            (0, 0, false)
        } else {
            let first = Layout::from_parts_unchecked(shape, strides, parent.offset());
            let (min, max) = first.min_max_offsets();
            let span = max - min + 1;
            (parent.offset() - min, span, span != first.size())
        };
        Self {
            ptr: parent.ptr,
            shape,
            strides,
            relative,
            len,
            shared,
            marker: PhantomData,
        }
    }

    /// # Safety
    /// Each call must select a distinct child of the validated, injective
    /// parent. The child must have the prepared shape and strides, starting
    /// at `origin` in the parent window. Empty children ignore `origin`.
    #[inline]
    pub(super) unsafe fn at(&self, origin: usize) -> ArrayViewMut<'a, T, M> {
        let ptr = if self.len == 0 {
            // Preserve alignment without deriving any pointer from the offset.
            self.ptr
        } else {
            // SAFETY: the minimum is an addressed parent element. Only a
            // dense child owns the entire span. Holes may belong to siblings.
            unsafe { self.ptr.add(origin - self.relative) }
        };
        ArrayViewMut {
            layout: Layout::from_parts_unchecked(self.shape, self.strides, self.relative),
            ptr,
            len: self.len,
            window_shared: self.shared,
            _marker: PhantomData,
        }
    }
}
