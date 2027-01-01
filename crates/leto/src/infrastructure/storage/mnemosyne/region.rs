//! Raw storage owns only the allocation. Field drop runs even if slice drop unwinds.
pub(super) struct Region<T> {
    pub(super) ptr: *mut T,
    layout: std::alloc::Layout,
}

impl<T> Region<T> {
    pub(super) fn allocate(len: usize) -> Self {
        use std::alloc::{GlobalAlloc, Layout as AllocLayout};

        let size = len
            .checked_mul(std::mem::size_of::<T>())
            .expect("MnemosyneStorage allocation size overflow");
        let align = std::mem::align_of::<T>();
        let layout = AllocLayout::from_size_align(size, align)
            .expect("Invalid layout construction for MnemosyneStorage");

        if size == 0 {
            return Self {
                ptr: std::ptr::NonNull::<T>::dangling().as_ptr(),
                layout,
            };
        }

        // SAFETY: `layout` is constructible and verified above.
        let ptr = unsafe { mnemosyne::Mnemosyne.alloc(layout) } as *mut T;
        if ptr.is_null() {
            panic!("Mnemosyne allocation failed");
        }

        Self { ptr, layout }
    }
}

impl<T> Drop for Region<T> {
    #[inline]
    fn drop(&mut self) {
        if self.layout.size() != 0 {
            use std::alloc::GlobalAlloc;
            // SAFETY: only allocate creates a region. It retains the original
            // pointer and layout and releases them once, after element drop.
            unsafe { mnemosyne::Mnemosyne.dealloc(self.ptr.cast(), self.layout) }
        }
    }
}
