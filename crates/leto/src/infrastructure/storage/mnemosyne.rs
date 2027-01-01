use super::traits::{Storage, StorageMut};

/// Aligned, owned array storage allocated via the Mnemosyne systems allocator.
pub struct MnemosyneStorage<T> {
    ptr: *mut T,
    len: usize,
    layout: std::alloc::Layout,
}

impl<T> MnemosyneStorage<T> {
    fn compute_layout(len: usize) -> std::alloc::Layout {
        let size = len
            .checked_mul(std::mem::size_of::<T>())
            .expect("MnemosyneStorage allocation size overflow");
        // Cache-line align non-ZST buffers for optimal SIMD / accelerator transfers.
        let align = if std::mem::size_of::<T>() > 0 {
            std::mem::align_of::<T>().max(64)
        } else {
            std::mem::align_of::<T>()
        };
        std::alloc::Layout::from_size_align(size, align)
            .expect("Invalid layout construction for MnemosyneStorage")
    }

    fn allocate_raw(len: usize) -> Self {
        use std::alloc::GlobalAlloc;

        let layout = Self::compute_layout(len);
        if layout.size() == 0 {
            return Self {
                ptr: std::ptr::NonNull::<T>::dangling().as_ptr(),
                len,
                layout,
            };
        }

        // SAFETY: `layout` is constructible and verified non-zero above.
        let ptr = unsafe { mnemosyne::Mnemosyne.alloc(layout) } as *mut T;
        if ptr.is_null() {
            panic!("Mnemosyne allocation failed");
        }

        Self { ptr, len, layout }
    }

    /// Allocate cache-line-aligned zero-initialized storage via Mnemosyne
    /// using `alloc_zeroed`.
    ///
    /// # Panics
    ///
    /// Panics when the allocation size overflows or Mnemosyne cannot satisfy
    /// the request.
    pub fn zeroed(len: usize) -> Self
    where
        T: eunomia::Zeroable,
    {
        use std::alloc::GlobalAlloc;

        let layout = Self::compute_layout(len);
        if layout.size() == 0 {
            return Self {
                ptr: std::ptr::NonNull::<T>::dangling().as_ptr(),
                len,
                layout,
            };
        }

        // SAFETY: `layout` is non-zero and valid; `T: Zeroable` permits an
        // all-zero bit pattern for every initialized element.
        let ptr = unsafe { mnemosyne::Mnemosyne.alloc_zeroed(layout) } as *mut T;
        if ptr.is_null() {
            panic!("Mnemosyne zeroed allocation failed");
        }

        Self { ptr, len, layout }
    }
}

struct MnemosyneInitGuard<T> {
    ptr: *mut T,
    initialized: usize,
    layout: std::alloc::Layout,
}

impl<T> Drop for MnemosyneInitGuard<T> {
    fn drop(&mut self) {
        if self.initialized > 0 && std::mem::needs_drop::<T>() {
            for idx in 0..self.initialized {
                // SAFETY: indices below `initialized` were written exactly once
                // by the guarded constructor and have not yet been dropped.
                unsafe {
                    std::ptr::drop_in_place(self.ptr.add(idx));
                }
            }
        }
        if self.layout.size() > 0 {
            use std::alloc::GlobalAlloc;
            // SAFETY: the guard exclusively owns the allocation after a
            // constructor panic and deallocates it with its original layout.
            unsafe {
                mnemosyne::Mnemosyne.dealloc(self.ptr as *mut u8, self.layout);
            }
        }
    }
}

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
        let storage = std::mem::ManuallyDrop::new(Self::allocate_raw(len));
        let mut guard = MnemosyneInitGuard {
            ptr: storage.ptr,
            initialized: 0,
            layout: storage.layout,
        };
        for index in 0..len {
            let value = generate(index);
            // SAFETY: `index < len`; this slot is in the exclusive allocation
            // and has not previously been initialized.
            unsafe {
                guard.ptr.add(index).write(value);
            }
            guard.initialized += 1;
        }

        let initialized = Self {
            ptr: guard.ptr,
            len,
            layout: guard.layout,
        };
        std::mem::forget(guard);
        initialized
    }

    /// Allocate storage and copy elements from a slice.
    pub fn from_slice(slice: &[T]) -> Self
    where
        T: Copy,
    {
        let storage = Self::allocate_raw(slice.len());
        if !storage.ptr.is_null() {
            // SAFETY: source and destination are valid for `slice.len()` non-overlapping elements.
            unsafe {
                std::ptr::copy_nonoverlapping(slice.as_ptr(), storage.ptr, slice.len());
            }
        }
        storage
    }

    /// Allocate storage via Mnemosyne and move elements from a vector.
    pub fn from_vec(vec: Vec<T>) -> Self {
        let len = vec.len();
        let capacity = vec.capacity();
        let storage = Self::allocate_raw(len);
        let mut vec = std::mem::ManuallyDrop::new(vec);
        if !storage.ptr.is_null() && len > 0 {
            // SAFETY: source has `len` initialized elements, destination has
            // room for `len` elements, and the regions do not overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(vec.as_ptr(), storage.ptr, len);
            }
        }

        // SAFETY: the elements were moved into Mnemosyne storage above. The
        // reconstructed vector has length zero, so it releases only capacity.
        unsafe {
            let _ = Vec::from_raw_parts(vec.as_mut_ptr(), 0, capacity);
        }
        storage
    }

    /// Move initialized elements from Mnemosyne storage into a vector.
    pub fn into_vec(self) -> Vec<T> {
        let mut vec = Vec::with_capacity(self.len);
        let storage = std::mem::ManuallyDrop::new(self);
        if !storage.ptr.is_null() && storage.len > 0 {
            // SAFETY: source has `len` initialized elements, destination has
            // capacity for `len` elements, and the regions do not overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(storage.ptr, vec.as_mut_ptr(), storage.len);
                vec.set_len(storage.len);
            }
        }

        if storage.layout.size() > 0 {
            use std::alloc::GlobalAlloc;
            // SAFETY: `storage.ptr` was allocated by Mnemosyne with this layout.
            unsafe {
                mnemosyne::Mnemosyne.dealloc(storage.ptr as *mut u8, storage.layout);
            }
        }

        vec
    }
}

impl<T> Drop for MnemosyneStorage<T> {
    #[inline]
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if std::mem::needs_drop::<T>() {
                for index in 0..self.len {
                    // SAFETY: all public constructors initialize every element.
                    unsafe {
                        std::ptr::drop_in_place(self.ptr.add(index));
                    }
                }
            }
            if self.layout.size() > 0 {
                use std::alloc::GlobalAlloc;
                // SAFETY: `self.ptr` was previously allocated with this layout.
                unsafe {
                    mnemosyne::Mnemosyne.dealloc(self.ptr as *mut u8, self.layout);
                }
            }
        }
    }
}

unsafe impl<T: Send> Send for MnemosyneStorage<T> {}
unsafe impl<T: Sync> Sync for MnemosyneStorage<T> {}

impl<T> Storage<T> for MnemosyneStorage<T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` points to valid memory of `self.len` elements.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl<T> StorageMut<T> for MnemosyneStorage<T> {
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `self.ptr` points to valid mutable memory of `self.len` elements.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_zst_allocations_are_cache_line_aligned() {
        let storage = MnemosyneStorage::<f32>::zeroed(17);
        assert_eq!(storage.as_slice().len(), 17);
        assert_eq!(storage.as_slice().as_ptr() as usize % 64, 0);
        assert!(storage.as_slice().iter().all(|&v| v == 0.0));
    }

    #[test]
    fn zero_len_and_zst_zeroed_do_not_allocate() {
        let empty = MnemosyneStorage::<f64>::zeroed(0);
        assert!(empty.as_slice().is_empty());
        let zst = MnemosyneStorage::<[f32; 0]>::zeroed(8);
        assert_eq!(zst.as_slice().len(), 8);
    }
}
