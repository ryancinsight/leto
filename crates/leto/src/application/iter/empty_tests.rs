//! Safe public API regressions, also exercised by both CI Miri models.
#![forbid(unsafe_code)]

use crate::{ArrayView, ArrayViewMut, AxisIterMut, Layout, RemoveAxis, Result};

fn check_empty<T, const N: usize>(mut view: ArrayViewMut<'_, T, N>) -> Result<()> {
    assert_eq!(view.size(), 0);
    assert_eq!(view.offset(), 0);
    assert!(view.has_exclusive_window());
    assert!(view.data().is_empty());
    assert!(view.data_mut().is_empty());
    assert!(view.as_view().iter().next_back().is_none());
    assert!(view.get_mut([0; N]).is_err());
    assert!(view.reborrow().try_iter_mut()?.next().is_none());
    assert!(view.reborrow().indexed_iter_mut()?.next_back().is_none());
    assert!(view.reborrow().task_partitions_mut(1)?.next().is_none());
    assert!(view.into_slice().is_empty());
    Ok(())
}

#[test]
fn reported_lane_and_perpendicular_axis_keep_both_children() -> Result<()> {
    let mut data = [42_u8];
    let layout = Layout::try_new([0, 2], [1, 1], 1000)?;
    let mut parent = ArrayViewMut::new(layout, &mut data);
    assert_eq!(parent.offset(), 1000);
    let mut lanes = parent.reborrow().lanes_mut::<1>(0)?;
    assert_eq!(lanes.size_hint(), (2, Some(2)));
    let first = lanes.next().expect("first lane");
    assert_eq!(lanes.len(), 1);
    let second = lanes.next().expect("second lane");
    assert!(lanes.next().is_none());
    assert_eq!(first.shape(), [0]);
    assert_eq!(first.strides(), [1]);
    check_empty(first)?;
    check_empty(second)?;

    assert_eq!(parent.reborrow().lanes_mut::<1>(1)?.len(), 0);
    assert_eq!(parent.reborrow().axis_iter_mut::<1>(0)?.len(), 0);
    let mut axes = parent.axis_iter_mut::<1>(1)?;
    let first = axes.next().expect("first axis").into_slice();
    let second = axes.next().expect("second axis").into_slice();
    assert!(first.is_empty() && second.is_empty());
    assert_eq!(axes.len(), 0);
    assert_eq!(data, [42]);
    Ok(())
}

#[test]
fn extreme_empty_geometry_never_steps_a_physical_cursor() -> Result<()> {
    let layout = Layout::try_new([3, 0, 2], [isize::MAX, -7, isize::MIN], usize::MAX)?;
    let mut parent = ArrayViewMut::<u64, 3>::try_new(layout, &mut [])?;
    let mut count = 0;
    for mut plane in parent.reborrow().axis_iter_mut::<2>(0)? {
        assert_eq!(plane.shape(), [0, 2]);
        assert_eq!(plane.strides(), [-7, isize::MIN]);
        for lane in plane.reborrow().lanes_mut::<1>(0)? {
            assert_eq!(lane.strides(), [-7]);
            check_empty(lane)?;
            count += 1;
        }
        check_empty(plane)?;
    }
    assert_eq!(count, 6);
    assert_eq!(parent.reborrow().lanes_mut::<2>(1)?.len(), 6);
    assert!(parent.reborrow().indexed_iter_mut()?.next().is_none());
    assert!(parent.task_partitions_mut(2)?.next_back().is_none());

    let huge = Layout::try_new([0, usize::MAX, 2], [1; 3], 0)?;
    let view = ArrayViewMut::<(), 3>::new(huge, &mut []);
    assert!(view.lanes_mut::<2>(0).is_err());
    Ok(())
}

#[test]
fn empty_readers_do_not_require_an_origin_element() -> Result<()> {
    let layout = Layout::try_new([2, 0], [0, 1], usize::MAX)?;
    let view = ArrayView::<u8, 2>::try_new(layout, &[])?;
    assert!(view.iter().next().is_none());
    assert!(view.indexed_iter().next_back().is_none());
    let mut chunks = view.axis_chunks_iter(0, 1)?;
    assert_eq!(chunks.next_back().expect("last chunk").shape(), [1, 0]);
    assert_eq!(chunks.next().expect("first chunk").offset(), 0);
    assert_eq!(chunks.len(), 0);
    assert_eq!(view.exact_chunks([1, 1])?.len(), 0);
    assert!(view.windows([1, 1]).is_err());

    let wide = Layout::try_new([usize::MAX, 0], [1, 1], 0)?;
    let wide = ArrayView::<u8, 2>::new(wide, &[]);
    let mut lanes = wide.lanes::<1>(1)?;
    assert_eq!(lanes.len(), usize::MAX);
    assert_eq!(lanes.next_back().expect("empty lane").size(), 0);

    let wild = Layout::try_new([2, 0], [isize::MAX, -1], usize::MAX)?;
    let view = ArrayView::<u8, 2>::new(wild, &[]);
    let mut lanes = view.lanes::<1>(1)?;
    assert_eq!(lanes.next_back().expect("last lane").offset(), 0);
    assert_eq!(lanes.next().expect("first lane").offset(), 0);
    assert!(view.axis_iter::<1>(0)?.all(|child| child.offset() == 0));
    Ok(())
}

#[test]
fn scalar_and_reversed_interleaved_windows_keep_their_elements() -> Result<()> {
    let mut data = [0; 6];
    let layout = Layout::try_new([2, 3], [1, -2], 4)?;
    let mut view = ArrayViewMut::try_new(layout, &mut data)?;
    for (i, mut lane) in view.reborrow().lanes_mut::<1>(1)?.enumerate() {
        assert!(!lane.has_exclusive_window());
        assert_eq!(lane.offset(), 4);
        lane[[0]] = i + 1;
    }
    for (i, mut row) in view.axis_iter_mut::<1>(0)?.enumerate() {
        assert!(!row.has_exclusive_window());
        assert_eq!(row[[0]], i + 1);
        for (j, mut scalar) in row.reborrow().axis_iter_mut::<0>(0)?.enumerate() {
            assert_eq!(scalar.data().len(), 1);
            scalar[[]] += j;
        }
    }
    assert_eq!(data, [2, 2, 1, 1, 1, 2]);
    Ok(())
}

#[test]
fn custom_marker_cannot_replace_an_empty_child_with_a_nonempty_one() -> Result<()> {
    struct Incorrect;
    impl RemoveAxis<2> for Incorrect {
        const SMALLER_RANK: usize = 1;
        type SmallerShape = [usize; 1];
        type SmallerStrides = [isize; 1];

        fn remove_shape(&self, _: [usize; 2], _: usize) -> Result<[usize; 1]> {
            Ok([1])
        }

        fn remove_strides(&self, _: [isize; 2], _: usize) -> Result<[isize; 1]> {
            Ok([1])
        }
    }

    let layout = Layout::try_new([0, 2], [1, 1], 1000)?;
    let parent = ArrayViewMut::<u8, 2>::new(layout, &mut []);
    assert!(AxisIterMut::<_, 2, 1>::new(parent, 1, Incorrect).is_err());
    Ok(())
}
