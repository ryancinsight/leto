//! Scratch follows the enabled owner. Borrowed input stays with its
//! allocator. Initialize the first lane directly rather than zeroing it.
use crate::infrastructure::storage::StorageMut;
use eunomia::FloatElement;

pub(super) fn gather<T: FloatElement>(
    len: usize,
    mut source: impl Iterator<Item = T>,
) -> impl StorageMut<T> {
    let next = || source.next().expect("validated nonempty lane length");
    #[cfg(feature = "mnemosyne-alloc")]
    {
        let mut next = next;
        crate::infrastructure::storage::MnemosyneStorage::from_fn(len, |_| next())
    }
    #[cfg(not(feature = "mnemosyne-alloc"))]
    crate::infrastructure::storage::VecStorage::generate(len, next)
}
