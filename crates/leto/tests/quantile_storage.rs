#![cfg(feature = "mnemosyne-alloc")]
//! Dedicated process for the Mnemosyne hooks.
#![expect(clippy::unwrap_used, reason = "test preconditions")]
use leto::application::reduction::{quantile_all, quantile_axis, Interpolation::*};
use leto::Array2;
use tracing::info_span;
fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

#[test]
fn reuse_one_region_and_release_on_data_error() {
    use std::{
        ffi::c_void,
        sync::atomic::{AtomicUsize, Ordering::Relaxed},
    };
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    static BYTES: AtomicUsize = AtomicUsize::new(0);
    static FREES: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn allocated(_: *mut c_void, n: usize) {
        CALLS.fetch_add(1, Relaxed);
        BYTES.store(n, Relaxed);
    }
    unsafe extern "C" fn released(_: *mut c_void, _: usize) {
        FREES.fetch_add(1, Relaxed);
    }
    struct Observe;
    impl Drop for Observe {
        fn drop(&mut self) {
            mnemosyne::register_alloc_hook(None);
            mnemosyne::register_free_hook(None);
        }
    }
    let _trace = trace();
    let _arrange = info_span!("arrange").entered();
    let a = Array2::from_shape_fn([17, 2049], |[i, j]| (i * 4096 + (j * 17) % 2049) as f64);
    let bad = Array2::from_shape_vec([2, 2], vec![9., 5., f64::NAN, 4.]).unwrap();
    drop(_arrange);
    let _act = info_span!("act").entered();
    mnemosyne::register_alloc_hook(Some(allocated));
    mnemosyne::register_free_hook(Some(released));
    let guard = Observe;
    let counts = || {
        (
            CALLS.load(Relaxed),
            FREES.load(Relaxed),
            BYTES.load(Relaxed),
        )
    };
    let medians = quantile_axis::<_, _, 2, 1>(&a, 1, 0.5, Linear).unwrap();
    let lanes = counts();
    let median = quantile_all(&a, 0.5, Linear).unwrap();
    let global = counts();
    let error = quantile_axis::<_, _, 2, 1>(&bad, 1, 0.5, Linear);
    let failure = counts();
    drop(guard);
    drop(_act);
    let _assert = info_span!("assert").entered();
    for i in 0..17 {
        assert_eq!(medians[[i]], (4096 * i + 1024) as f64);
    }
    assert_eq!(median, 33792.);
    assert!(error.is_err());
    assert_eq!(lanes, (1, 1, 2049 * 8));
    assert_eq!(global, (2, 2, 17 * 2049 * 8));
    assert_eq!(failure, (3, 3, 16));
}
