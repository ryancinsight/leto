#![cfg(all(feature = "mnemosyne-alloc", panic = "unwind"))]
//! Dedicated binary because Mnemosyne hooks are process-wide.
use leto::{MnemosyneStorage, Storage};
use std::{
    ffi::c_void,
    panic::catch_unwind,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

static ADDRESS: AtomicUsize = AtomicUsize::new(0);
static FREES: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn released(ptr: *mut c_void, _: usize) {
    if ptr.addr() == ADDRESS.load(Relaxed) {
        FREES.fetch_add(1, Relaxed);
    }
}

struct Observe;
impl Drop for Observe {
    fn drop(&mut self) {
        mnemosyne::register_free_hook(None);
    }
}

#[repr(align(128))]
struct Element<'a> {
    drops: &'a AtomicUsize,
    fail: bool,
}

impl Drop for Element<'_> {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Relaxed);
        assert!(!self.fail, "element destructor");
    }
}

#[test]
fn each_element_and_its_region_are_released_on_unwind() {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .without_time()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    let _trace = tracing::subscriber::set_default(subscriber);
    for fail in 0..=3 {
        let _case = tracing::info_span!(
            "MnemosyneStorage::drop",
            fail,
            element = std::any::type_name::<Element>()
        )
        .entered();
        let drops = [const { AtomicUsize::new(0) }; 3];
        let storage = tracing::info_span!("arrange").in_scope(|| {
            let storage = MnemosyneStorage::from_vec(
                drops
                    .iter()
                    .enumerate()
                    .map(|(i, drops)| Element {
                        drops,
                        fail: i == fail,
                    })
                    .collect(),
            );
            ADDRESS.store(storage.as_slice().as_ptr().addr(), Relaxed);
            FREES.store(0, Relaxed);
            storage
        });
        let result = tracing::info_span!("act").in_scope(|| {
            mnemosyne::register_free_hook(Some(released));
            let _observe = Observe;
            catch_unwind(move || drop(storage))
        });
        tracing::info_span!("assert").in_scope(|| {
            assert_eq!(result.is_err(), fail < drops.len());
            if let Err(payload) = result {
                assert_eq!(payload.downcast_ref::<&str>(), Some(&"element destructor"));
            }
            assert_eq!(
                (drops.map(AtomicUsize::into_inner), FREES.load(Relaxed)),
                ([1; 3], 1)
            );
        });
    }
}
