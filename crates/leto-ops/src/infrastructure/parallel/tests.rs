use super::*;
use leto::{Array, ArrayViewMut, Layout, VecStorage};
use moirai::{Moirai, Parallel, Sequential};

fn values<const N: usize>(array: &Array<i32, VecStorage<i32>, N>) -> Vec<i32> {
    array.iter().copied().collect()
}

#[test]
fn sequential_policy_consumes_partitions_in_logical_order() {
    let runtime = Moirai::builder().worker_threads(1).build().unwrap();
    let mut array = Array::from_shape_vec([2, 3], vec![0; 6]).unwrap();
    let partitions = array.task_partitions_mut(2).unwrap();

    for_each_task_partition_mut_with::<Sequential, _, _, _>(&runtime, partitions, |partition| {
        let start = partition.logical_range().start as i32;
        for (offset, value) in partition.into_iter().enumerate() {
            *value = start + offset as i32;
        }
    })
    .unwrap();

    assert_eq!(values(&array), vec![0, 1, 2, 3, 4, 5]);
    runtime.shutdown();
}

#[test]
fn parallel_policy_updates_strided_negative_layout() {
    let runtime = Moirai::builder().worker_threads(2).build().unwrap();
    let mut storage = vec![-1; 6];
    let layout = Layout::try_new([2, 3], [3, -1], 2).expect("invariant: fixture layout is valid");
    let view = ArrayViewMut::try_new(layout, &mut storage).unwrap();
    let partitions = view.task_partitions_mut(2).unwrap();

    for_each_task_partition_mut_with::<Parallel, _, _, _>(&runtime, partitions, |partition| {
        let start = partition.logical_range().start as i32;
        for (offset, value) in partition.into_iter().enumerate() {
            *value = start + offset as i32;
        }
    })
    .unwrap();

    assert_eq!(storage, vec![2, 1, 0, 5, 4, 3]);
    runtime.shutdown();
}

#[test]
fn shutdown_is_reported_before_partition_callback_runs() {
    let runtime = Moirai::builder().worker_threads(1).build().unwrap();
    let mut array = Array::from_shape_vec([4], vec![0; 4]).unwrap();
    let partitions = array.task_partitions_mut(1).unwrap();
    runtime.shutdown();

    let result =
        for_each_task_partition_mut_with::<Parallel, _, _, _>(&runtime, partitions, |_| {
            panic!("shutdown must reject before callback")
        });

    assert!(matches!(result, Err(moirai::ExecutorError::ShuttingDown)));
}
