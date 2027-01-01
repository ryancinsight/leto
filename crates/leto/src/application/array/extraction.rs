use super::Array;
use crate::infrastructure::storage::Storage;

impl<T: Clone, S: Storage<T>, const N: usize> Array<T, S, N> {
    /// Canonical C strides at offset zero map row-major index k to k.
    /// Construction proves the prefix fits but permits extra backing elements.
    /// All other layouts follow the logical iterator, including repeated indices.
    #[inline]
    pub(crate) fn into_logical_vec(self, take_prefix: impl FnOnce(S, usize) -> Vec<T>) -> Vec<T> {
        let size = self.layout.size();
        if self.layout.is_c_contiguous() {
            return take_prefix(self.storage, size);
        }
        let mut values = Vec::with_capacity(size);
        values.extend(self.iter().cloned());
        values
    }
}
