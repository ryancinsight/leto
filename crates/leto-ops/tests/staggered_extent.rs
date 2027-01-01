//! Staggered finite differences on short and transposed grids.
use leto::{Array3, ArrayView3, ArrayViewMut3, LetoError};
use leto_ops::{Axis, FiniteDifference3D, Spacing3};
use tracing::info_span;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

const AXES: [Axis; 3] = [Axis::X, Axis::Y, Axis::Z];
const STEPS: [f64; 3] = [0.5, 2.0, 0.25];

fn apply(
    op: &FiniteDifference3D<f64>,
    axis: Axis,
    field: ArrayView3<'_, f64>,
    mut dst: ArrayViewMut3<'_, f64>,
) -> leto::Result<()> {
    match axis {
        Axis::X => op.apply_x_into(field, &mut dst),
        Axis::Y => op.apply_y_into(field, &mut dst),
        Axis::Z => op.apply_z_into(field, &mut dst),
    }
}

#[test]
fn short_axis_rejects_before_reducing_shape_or_writing() {
    let _trace = trace();
    for axis in AXES {
        for backward in [false, true] {
            for empty in [false, true] {
                for n in [0, 1] {
                    let _case = info_span!("short", ?axis, n, backward, empty).entered();
                    let (op, field, mut dst) = info_span!("arrange").in_scope(|| {
                        let mut shape = [2, 3, 4];
                        shape[axis.index()] = n;
                        (
                            if backward {
                                FiniteDifference3D::staggered_backward(Spacing3::from_metres_array(
                                    STEPS,
                                ))
                            } else {
                                FiniteDifference3D::staggered_forward(Spacing3::from_metres_array(
                                    STEPS,
                                ))
                            }
                            .expect("valid lengths"),
                            Array3::from_elem(shape, 2.0),
                            Array3::from_elem(
                                if empty {
                                    shape[axis.index()] = 0;
                                    shape
                                } else {
                                    [2, 3, 4]
                                },
                                -7.0,
                            ),
                        )
                    });
                    let err = info_span!("act")
                        .in_scope(|| apply(&op, axis, field.view(), dst.view_mut()))
                        .expect_err("no adjacent pair");
                    let _assert = info_span!("assert").entered();
                    assert!(
                        matches!(err, LetoError::InvalidInput(ref s) if s.contains("at least 2 points")),
                        "{err}"
                    );
                    assert!(dst.iter().all(|&x| x == -7.0));
                }
            }
        }
    }
}

#[test]
fn transposed_adjacent_pairs_match_the_independent_secants() {
    let _trace = trace();
    for axis in AXES {
        for backward in [false, true] {
            for n in [2, 5] {
                let _case = info_span!("sweep", ?axis, backward, n).entered();
                let (op, field, mut dst, axes) = info_span!("arrange").in_scope(|| {
                    let spacing = Spacing3::from_metres_array(STEPS);
                    let op = if backward {
                        FiniteDifference3D::staggered_backward(spacing)
                    } else {
                        FiniteDifference3D::staggered_forward(spacing)
                    }
                    .expect("valid lengths");
                    let field = Array3::from_shape_fn([2, 3, n], |[i, j, k]| {
                        [1.0, -2.0][i] * [1.0, 2.0, 4.0][j] * [0.0, 1.0, 4.0, 9.0, 16.0][k]
                    });
                    let mut axes = [0, 1, 2];
                    axes.swap(axis.index(), 2);
                    (
                        op,
                        field,
                        Array3::from_elem([2, 3, if backward { n } else { n - 1 }], f64::NAN),
                        axes,
                    )
                });
                info_span!("act").in_scope(|| {
                    apply(
                        &op,
                        axis,
                        field.view().transpose(axes).expect("source permutation"),
                        dst.view_mut()
                            .transpose_mut(axes)
                            .expect("destination permutation"),
                    )
                    .expect("valid pair sweep");
                });
                let _assert = info_span!("assert").entered();
                // Δ(k²) = 2k+1. Backward repeats the first face at the left edge.
                for (i, sign) in [1.0, -2.0].into_iter().enumerate() {
                    for (j, scale) in [1.0, 2.0, 4.0].into_iter().enumerate() {
                        for k in 0..dst.shape()[2] {
                            let face = if backward { k.saturating_sub(1) } else { k };
                            assert_eq!(
                                dst[[i, j, k]],
                                sign * scale * [1.0, 3.0, 5.0, 7.0][face] / STEPS[axis.index()]
                            );
                        }
                    }
                }
            }
        }
    }
}
