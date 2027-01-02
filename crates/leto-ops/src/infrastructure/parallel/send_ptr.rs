//! Provenance-preserving raw-pointer wrappers for parallel kernels.

/// Wrapper around `*mut T` asserting thread safety when the caller guarantees
/// disjoint access across parallel workers.
///
/// The inner field is private so Rust 2021+ disjoint/precise closure capture
/// always captures the whole wrapper instead of projecting the `!Send` raw
/// pointer field.
pub(crate) struct SendPtr<T>(*mut T);

impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for SendPtr<T> {}

impl<T> SendPtr<T> {
    /// Wrap a mutable raw pointer for sharing across parallel workers.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that the pointer stays valid for the scope and
    /// that workers never perform unsynchronized aliasing writes or read/write
    /// races through it.
    #[inline]
    pub(crate) unsafe fn new(ptr: *mut T) -> Self {
        Self(ptr)
    }

    #[inline]
    pub(crate) fn as_ptr(self) -> *mut T {
        self.0
    }
}

// SAFETY: enforced by callers of `SendPtr::new`.
unsafe impl<T> Send for SendPtr<T> {}
// SAFETY: enforced by callers of `SendPtr::new`.
unsafe impl<T> Sync for SendPtr<T> {}

/// Wrapper around `*const T` asserting thread safety when the caller guarantees
/// shared immutability across parallel workers.
///
/// The inner field is private so Rust 2021+ disjoint/precise closure capture
/// always captures the whole wrapper instead of projecting the `!Send` raw
/// pointer field.
pub(crate) struct SendConstPtr<T>(*const T);

impl<T> Clone for SendConstPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for SendConstPtr<T> {}

impl<T> SendConstPtr<T> {
    /// Wrap a shared raw pointer for sharing across parallel workers.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that the pointed-to memory stays valid and
    /// unmutated for the entire task scope.
    #[inline]
    pub(crate) unsafe fn new(ptr: *const T) -> Self {
        Self(ptr)
    }

    #[inline]
    pub(crate) fn as_ptr(self) -> *const T {
        self.0
    }
}

// SAFETY: enforced by callers of `SendConstPtr::new`.
unsafe impl<T> Send for SendConstPtr<T> {}
// SAFETY: enforced by callers of `SendConstPtr::new`.
unsafe impl<T> Sync for SendConstPtr<T> {}
