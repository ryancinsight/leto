use super::*;
use leto::{Layout, Storage};

#[test]
fn kron_into_matches_kron_for_contiguous_and_strided_outputs() {
    let a = Array2::from_shape_vec([2, 2], vec![1.0_f64, 2.0, 0.0, 3.0]).unwrap();
    let b = Array2::from_shape_vec([2, 1], vec![4.0_f64, 5.0]).unwrap();
    let expected = kron(&a.view(), &b.view()).unwrap();

    let mut backing = vec![-1.0_f64; 4 * 4];
    let layout = Layout::try_new([4, 2], [4, 1], 0).unwrap();
    let mut out = ArrayViewMut::try_new(layout, &mut backing).unwrap();
    kron_into(&a.view(), &b.view(), &mut out).unwrap();
    for r in 0..4 {
        assert_eq!(
            &backing[r * 4..r * 4 + 2],
            &[expected[[r, 0]], expected[[r, 1]]]
        );
        assert_eq!(&backing[r * 4 + 2..r * 4 + 4], &[-1.0, -1.0]);
    }
}

#[test]
fn kron_into_rejects_broadcast_and_non_injective_outputs() {
    let a = Array2::from_shape_vec([2, 1], vec![1.0_f64, 2.0]).unwrap();
    let b = Array2::from_shape_vec([1, 2], vec![3.0_f64, 4.0]).unwrap();

    let mut backing_broadcast = vec![0.0_f64; 4];
    let broadcast_layout = Layout::try_new([2, 2], [0, 1], 0).unwrap();
    let mut out_broadcast =
        ArrayViewMut::try_new(broadcast_layout, &mut backing_broadcast).unwrap();
    assert!(matches!(
        kron_into(&a.view(), &b.view(), &mut out_broadcast),
        Err(LetoError::StorageError { .. })
    ));

    let mut backing_alias = vec![0.0_f64; 4];
    let alias_layout = Layout::try_new([2, 2], [1, 1], 0).unwrap();
    let mut out_alias = ArrayViewMut::try_new(alias_layout, &mut backing_alias).unwrap();
    assert!(matches!(
        kron_into(&a.view(), &b.view(), &mut out_alias),
        Err(LetoError::StorageError { .. })
    ));
}

#[test]
fn kron_into_handles_single_row_negative_stride_and_zero_a_entries() {
    let a = Array2::from_shape_vec([1, 2], vec![0.0_f64, 3.0]).unwrap();
    let b = Array2::from_shape_vec([1, 2], vec![4.0_f64, 5.0]).unwrap();
    let mut backing = vec![99.0_f64; 4];
    let layout = Layout::try_new([1, 4], [-1, 1], 0).unwrap();
    let mut out = ArrayViewMut::try_new(layout, &mut backing).unwrap();
    kron_into(&a.view(), &b.view(), &mut out).unwrap();
    assert_eq!(backing, vec![0.0, 0.0, 12.0, 15.0]);
}

#[test]
fn kron_into_handles_broadcast_right_operand_and_layout_guards_overflow() {
    assert!(matches!(
        Layout::try_new([usize::MAX / 2 + 1, 2], [0, 0], 0),
        Err(LetoError::Overflow { .. })
    ));
    let a = Array2::from_shape_vec([1, 2], vec![2.0_f64, 3.0]).unwrap();
    let b_backing = vec![5.0_f64];
    let b_layout = Layout::try_new([2, 2], [0, 0], 0).unwrap();
    let b = ArrayView2::try_new(b_layout, &b_backing).unwrap();
    let mut out_backing = vec![0.0_f64; 8];
    let out_layout = Layout::try_new([2, 4], [4, 1], 0).unwrap();
    let mut out = ArrayViewMut::try_new(out_layout, &mut out_backing).unwrap();
    kron_into(&a.view(), &b, &mut out).unwrap();
    assert_eq!(
        out_backing,
        vec![10.0, 10.0, 15.0, 15.0, 10.0, 10.0, 15.0, 15.0]
    );
}

#[test]
fn kron_and_kron_into_agree_for_strided_inputs() {
    let a_backing = vec![1.0_f64, 99.0, 0.0, 99.0, 2.0, 99.0, 3.0, 99.0];
    let a_layout = Layout::try_new([2, 2], [4, 2], 0).unwrap();
    let a = ArrayView2::try_new(a_layout, &a_backing).unwrap();

    let b_backing = vec![4.0_f64, 5.0, 6.0, 7.0];
    let b_layout = Layout::try_new([2, 2], [1, 2], 0).unwrap();
    let b = ArrayView2::try_new(b_layout, &b_backing).unwrap();

    let via_kron = kron(&a, &b).unwrap();
    let mut out_backing = vec![-7.0_f64; 16];
    let out_layout = Layout::try_new([4, 4], [4, 1], 0).unwrap();
    let mut out = ArrayViewMut::try_new(out_layout, &mut out_backing).unwrap();
    kron_into(&a, &b, &mut out).unwrap();
    assert_eq!(out_backing, via_kron.storage().as_slice());

    // General non-unit-column-stride output also matches.
    let mut general_backing = vec![-9.0_f64; 16];
    let general_layout = Layout::try_new([4, 4], [1, 4], 0).unwrap();
    let mut general_out = ArrayViewMut::try_new(general_layout, &mut general_backing).unwrap();
    kron_into(&a, &b, &mut general_out).unwrap();
    for r in 0..4 {
        for c in 0..4 {
            assert_eq!(general_out[[r, c]], via_kron[[r, c]]);
        }
    }
}
