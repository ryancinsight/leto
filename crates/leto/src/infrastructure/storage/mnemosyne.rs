use super::traits::{Storage, StorageMut};

/// Aligned, owned array storage allocated via the Mnemosyne systems allocator.
pub struct MnemosyneStorage<T> {
    region: Region<T>,
    // Exactly the initialized prefix, including during construction.
    len: usize,
}

mod region;
use region::Region;

impl<T: Default> MnemosyneStorage<T> {
    /// Allocate storage via Mnemosyne and initialize each element with `T::default()`.
    ///
    /// # Panics
    ///
    /// Panics when the allocation size overflows, Mnemosyne cannot allocate the
    /// requested storage, or `T::default()` panics. A default panic drops the
    /// initialized prefix and releases the allocation.
    pub fn new(len: usize) -> Self {
        Self::from_fn(len, |_| T::default())
    }
}

impl<T> MnemosyneStorage<T> {
    pub(crate) fn from_fn<F>(len: usize, mut generate: F) -> Self
    where
        F: FnMut(usize) -> T,
    {
        let mut storage = Self {
            region: Region::allocate(len),
            len: 0,
        };
        for index in 0..len {
            let value = generate(index);
            // SAFETY: index is the next unwritten slot in the exclusive region.
            // Publish the new prefix only after initialization succeeds.
            unsafe { storage.region.ptr.add(index).write(value) };
            storage.len += 1;
        }
        storage
    }

    /// Copy a slice into a new Mnemosyne region.
    pub fn from_slice(slice: &[T]) -> Self
    where
        T: Copy,
    {
        let region = Region::allocate(slice.len());
        // SAFETY: fresh storage is disjoint, aligned and sized for the slice.
        unsafe { std::ptr::copy_nonoverlapping(slice.as_ptr(), region.ptr, slice.len()) };
        Self {
            region,
            len: slice.len(),
        }
    }

    /// Move elements from a vector, releasing its capacity through its allocator.
    pub fn from_vec(mut vec: Vec<T>) -> Self {
        let len = vec.len();
        let region = Region::allocate(len);
        // SAFETY: both buffers cover len elements and are disjoint. Clear
        // the source length before either owner can drop the moved elements.
        unsafe {
            std::ptr::copy_nonoverlapping(vec.as_ptr(), region.ptr, len);
            vec.set_len(0);
        }
        Self { region, len }
    }

    /// Discard the unaddressed suffix before allocating a destination.
    pub(crate) fn into_prefix(mut self, size: usize) -> Vec<T> {
        if size < self.len {
            let tail = self.len - size;
            self.len = size;
            // SAFETY: the original initialized range partitions into [0, size)
            // and [size, size + tail). Self now owns only the first range.
            // Slice drop cleans the remaining suffix if a destructor unwinds,
            // then self drops the prefix and releases the original region.
            unsafe {
                let suffix = std::ptr::slice_from_raw_parts_mut(self.region.ptr.add(size), tail);
                std::ptr::drop_in_place(suffix);
            }
        }
        self.into_vec()
    }

    /// Move initialized elements from Mnemosyne storage into a vector.
    pub fn into_vec(mut self) -> Vec<T> {
        let mut vec = Vec::with_capacity(self.len);
        // SAFETY: the new vector has sufficient capacity. The move and
        // length updates cannot unwind. Only the vector drops the elements.
        unsafe {
            std::ptr::copy_nonoverlapping(self.region.ptr, vec.as_mut_ptr(), self.len);
            vec.set_len(self.len);
        }
        self.len = 0;
        vec
    }
}

impl<T> Drop for MnemosyneStorage<T> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: exactly the prefix 0..len is initialized and exclusively
        // owned. Slice drop cleans up the remaining tail on a single panic.
        // Rust then drops the region field on both return and unwind.
        unsafe { std::ptr::drop_in_place(self.as_mut_slice()) };
    }
}

// SAFETY: the region is uniquely owned and can be released on any thread.
// Moving the storage transfers every initialized element with it.
unsafe impl<T: Send> Send for MnemosyneStorage<T> {}
// SAFETY: shared access exposes only shared references to T.
unsafe impl<T: Sync> Sync for MnemosyneStorage<T> {}

impl<T> Storage<T> for MnemosyneStorage<T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.region.ptr` points to valid memory of `self.len` elements.
            unsafe { std::slice::from_raw_parts(self.region.ptr, self.len) }
        }
    }
}

impl<T> StorageMut<T> for MnemosyneStorage<T> {
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `self.region.ptr` points to valid mutable memory of `self.len` elements.
            unsafe { std::slice::from_raw_parts_mut(self.region.ptr, self.len) }
        }
    }
}
