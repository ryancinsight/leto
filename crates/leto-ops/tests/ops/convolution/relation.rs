//! Every kernel against the definition of convolution, written out as plain
//! loops over scalar indices.

use eunomia::{Bf16, FloatElement, F16};
use leto::{Array, ArrayView, ArrayViewMut, Layout, SliceArg, Storage, VecStorage};
use leto_ops::{
    convolution_backward_accumulate, convolution_forward_into,
    convolution_transposed_backward_accumulate, convolution_transposed_forward_into,
    ConvolutionParameters, Scalar, TransposedConvolutionGradients, TransposedConvolutionParameters,
};

use super::fixtures::array;

/// `[batch, input channels, output channels]` and per-axis
/// `(input extent, kernel, stride, padding, dilation)`.
struct Case<const D: usize> {
    channels: [usize; 3],
    axes: [(usize, usize, usize, usize, usize); D],
}

impl<const D: usize> Case<D> {
    fn per_axis(&self, pick: impl Fn((usize, usize, usize, usize, usize)) -> usize) -> [usize; D] {
        self.axes.map(pick)
    }

    fn output(&self) -> [usize; D] {
        self.per_axis(|(extent, kernel, stride, padding, dilation)| {
            (extent + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1
        })
    }

    fn transposed_output(&self) -> [usize; D] {
        self.per_axis(|(extent, kernel, stride, padding, dilation)| {
            (extent - 1) * stride + dilation * (kernel - 1) + 1 - 2 * padding
        })
    }
}

fn shape<const D: usize, const R: usize>(lead: [usize; 2], spatial: [usize; D]) -> [usize; R] {
    core::array::from_fn(|axis| {
        if axis < 2 {
            lead[axis]
        } else {
            spatial[axis - 2]
        }
    })
}

/// Reproducible values with full mantissas, so that a changed summation order
/// shows in the last bit.
fn values<T: Scalar + FloatElement>(count: usize, seed: u64) -> Vec<T> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            T::from_f64(f64::from(u32::try_from(state >> 40).unwrap()) / f64::from(1 << 24) - 0.5)
        })
        .collect()
}

fn indices<const N: usize>(shape: [usize; N]) -> Vec<[usize; N]> {
    let total: usize = shape.iter().product();
    (0..total)
        .map(|mut flat| {
            let mut index = [0; N];
            for axis in (0..N).rev() {
                index[axis] = flat % shape[axis];
                flat /= shape[axis];
            }
            index
        })
        .collect()
}

/// The large-side position a small-side position and a tap meet at.
fn meet<const D: usize>(
    case: &Case<D>,
    small: [usize; D],
    tap: [usize; D],
    large: [usize; D],
) -> Option<[usize; D]> {
    let mut position = [0; D];
    for axis in 0..D {
        let (_, _, stride, padding, dilation) = case.axes[axis];
        let padded = small[axis] * stride + tap[axis] * dilation;
        if padded < padding || padded - padding >= large[axis] {
            return None;
        }
        position[axis] = padded - padding;
    }
    Some(position)
}

fn at<T: Copy, const D: usize, const R: usize>(
    view: &ArrayView<'_, T, R>,
    lead: [usize; 2],
    spatial: [usize; D],
) -> T {
    view[shape::<D, R>(lead, spatial)]
}

struct Gradients<T, const R: usize> {
    input: Array<T, VecStorage<T>, R>,
    weight: Array<T, VecStorage<T>, R>,
    bias: Array<T, VecStorage<T>, 1>,
}

/// Forward sums and gradients from the definition, with `small` and `large`
/// fixed by `transposed`.
fn reference<T: Scalar + FloatElement, const D: usize, const R: usize>(
    case: &Case<D>,
    transposed: bool,
    input: &ArrayView<'_, T, R>,
    weight: &ArrayView<'_, T, R>,
    bias: &ArrayView<'_, T, 1>,
    grad_output: &ArrayView<'_, T, R>,
) -> (Array<T, VecStorage<T>, R>, Gradients<T, R>) {
    let [batch, inputs, outputs] = case.channels;
    let in_extent = case.per_axis(|axis| axis.0);
    let kernel = case.per_axis(|axis| axis.1);
    let out_extent = if transposed {
        case.transposed_output()
    } else {
        case.output()
    };
    let weight_lead = |i, o| if transposed { [i, o] } else { [o, i] };
    let mut forward = array(
        shape::<D, R>([batch, outputs], out_extent),
        vec![T::ZERO; batch * outputs * out_extent.iter().product::<usize>()],
    );
    let mut gradients = Gradients {
        input: array(input.shape(), vec![T::ONE; input.size()]),
        weight: array(weight.shape(), vec![T::ONE; weight.size()]),
        bias: array([outputs], vec![T::ONE; outputs]),
    };

    // Pairs in the order each pass documents: by output position and tap for
    // a regular convolution, by input position for a transposed one.
    let mut pairs = Vec::new();
    for small in indices(if transposed { in_extent } else { out_extent }) {
        for tap in indices(kernel) {
            let large = if transposed { out_extent } else { in_extent };
            if let Some(large) = meet(case, small, tap, large) {
                pairs.push(if transposed {
                    (small, tap, large)
                } else {
                    (large, tap, small)
                });
            }
        }
    }
    let mut by_position = pairs.clone();
    by_position.sort_by_key(|&(position, tap, _)| (position, tap));
    let mut by_tap = pairs.clone();
    by_tap.sort_by_key(|&(position, tap, _)| (tap, position));

    for b in 0..batch {
        for o in 0..outputs {
            let mut sums = vec![bias[o]; out_extent.iter().product()];
            let flat = |position: [usize; D]| {
                position
                    .iter()
                    .zip(out_extent)
                    .fold(0, |flat, (&at, extent)| flat * extent + at)
            };
            for i in 0..inputs {
                for &(position, tap, target) in &pairs {
                    sums[flat(target)] +=
                        at(input, [b, i], position) * at(weight, weight_lead(i, o), tap);
                }
            }
            for position in indices(out_extent) {
                forward.view_mut()[shape::<D, R>([b, o], position)] = sums[flat(position)];
            }
        }
        for i in 0..inputs {
            for position in indices(in_extent) {
                let first = by_position.partition_point(|pair| pair.0 < position);
                let end = by_position.partition_point(|pair| pair.0 <= position);
                let mut sum = T::ZERO;
                for o in 0..outputs {
                    for &(_, tap, target) in &by_position[first..end] {
                        sum += at(grad_output, [b, o], target) * at(weight, weight_lead(i, o), tap);
                    }
                }
                gradients.input.view_mut()[shape::<D, R>([b, i], position)] += sum;
            }
        }
    }
    for i in 0..inputs {
        for o in 0..outputs {
            for tap in indices(kernel) {
                let first = by_tap.partition_point(|pair| pair.1 < tap);
                let end = by_tap.partition_point(|pair| pair.1 <= tap);
                let mut sum = 0.0;
                for b in 0..batch {
                    for &(position, _, target) in &by_tap[first..end] {
                        sum += at(input, [b, i], position).to_f64()
                            * at(grad_output, [b, o], target).to_f64();
                    }
                }
                gradients.weight.view_mut()[shape::<D, R>(weight_lead(i, o), tap)] +=
                    T::from_f64(sum);
            }
        }
    }
    for o in 0..outputs {
        let mut sum = 0.0;
        for b in 0..batch {
            for position in indices(out_extent) {
                sum += at(grad_output, [b, o], position).to_f64();
            }
        }
        gradients.bias.view_mut()[o] += T::from_f64(sum);
    }
    (forward, gradients)
}

/// Relative room for a sum of `terms` products kept in sixteen lanes, against
/// the same sum in `f64`.
fn assert_close<T: Scalar + FloatElement>(actual: &[T], expected: &[T], terms: usize, eps: f64) {
    let scale = 1.0 + 0.25 * terms as f64;
    let bound = eps * (terms as f64 / 16.0 + 8.0) * scale;
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        eunomia::assert_close!(actual.to_f64(), expected.to_f64(), eunomia::Tol::abs(bound));
    }
}

fn run<T: Scalar + FloatElement, const D: usize, const R: usize>(case: &Case<D>, eps: f64) {
    for transposed in [false, true] {
        let [batch, inputs, outputs] = case.channels;
        let in_extent = case.per_axis(|axis| axis.0);
        let kernel = case.per_axis(|axis| axis.1);
        let (out_extent, weight_lead) = if transposed {
            (case.transposed_output(), [inputs, outputs])
        } else {
            (case.output(), [outputs, inputs])
        };
        let input_shape = shape::<D, R>([batch, inputs], in_extent);
        let weight_shape = shape::<D, R>(weight_lead, kernel);
        let output_shape = shape::<D, R>([batch, outputs], out_extent);
        let count = |shape: [usize; R]| shape.iter().product::<usize>();
        let input = array(input_shape, values::<T>(count(input_shape), 11));
        let weight = array(weight_shape, values::<T>(count(weight_shape), 23));
        let grad_output = array(output_shape, values::<T>(count(output_shape), 37));
        let bias = array([outputs], values::<T>(outputs, 41));
        let (forward, gradients) = reference(
            case,
            transposed,
            &input.view(),
            &weight.view(),
            &bias.view(),
            &grad_output.view(),
        );

        let mut output = array(output_shape, vec![T::ONE; count(output_shape)]);
        let mut grad_input = array(input_shape, vec![T::ONE; count(input_shape)]);
        let mut grad_weight = array(weight_shape, vec![T::ONE; count(weight_shape)]);
        let mut grad_bias = array([outputs], vec![T::ONE; outputs]);
        let stride = case.per_axis(|axis| axis.2);
        let padding = case.per_axis(|axis| axis.3);
        let dilation = case.per_axis(|axis| axis.4);
        if transposed {
            let parameters =
                TransposedConvolutionParameters::new(stride, padding, [0; D], dilation).unwrap();
            convolution_transposed_forward_into(
                &input.view(),
                &weight.view(),
                Some(&bias.view()),
                parameters,
                &mut output.view_mut(),
            )
            .unwrap();
            convolution_transposed_backward_accumulate(
                &input.view(),
                &weight.view(),
                &grad_output.view(),
                parameters,
                TransposedConvolutionGradients::new(
                    Some(&mut grad_input.view_mut()),
                    Some(&mut grad_weight.view_mut()),
                    Some(&mut grad_bias.view_mut()),
                ),
            )
            .unwrap();
        } else {
            let parameters = ConvolutionParameters::new(stride, padding, dilation).unwrap();
            convolution_forward_into(
                &input.view(),
                &weight.view(),
                Some(&bias.view()),
                parameters,
                &mut output.view_mut(),
            )
            .unwrap();
            convolution_backward_accumulate(
                &input.view(),
                &weight.view(),
                &grad_output.view(),
                parameters,
                Some(&mut grad_input.view_mut()),
                Some(&mut grad_weight.view_mut()),
                Some(&mut grad_bias.view_mut()),
            )
            .unwrap();
        }

        assert_eq!(output.storage().as_slice(), forward.storage().as_slice());
        assert_eq!(
            grad_input.storage().as_slice(),
            gradients.input.storage().as_slice()
        );
        let small = if transposed { in_extent } else { out_extent };
        let terms = batch * small.iter().product::<usize>();
        assert_close(
            grad_weight.storage().as_slice(),
            gradients.weight.storage().as_slice(),
            terms,
            eps,
        );
        assert_close(
            grad_bias.storage().as_slice(),
            gradients.bias.storage().as_slice(),
            batch * out_extent.iter().product::<usize>(),
            eps,
        );
    }
}

fn run_all_scalars<const D: usize, const R: usize>(case: &Case<D>) {
    run::<f32, D, R>(case, f64::from(f32::EPSILON));
    run::<f64, D, R>(case, f64::EPSILON);
    run::<F16, D, R>(case, 9.8e-4);
    run::<Bf16, D, R>(case, 7.9e-3);
}

#[test]
fn one_dimensional_kernels_match_the_definition() {
    // Extents on both sides of every tile width, with taps that overhang one
    // or both ends, strides coprime to and sharing a factor with dilation,
    // and a kernel wider than the unpadded input.
    for axis in [
        (1, 1, 1, 0, 1),
        (5, 3, 1, 1, 1),
        (37, 3, 1, 1, 1),
        (71, 5, 1, 2, 1),
        (40, 4, 2, 1, 1),
        (33, 3, 3, 2, 2),
        (29, 4, 4, 3, 2),
        (31, 3, 2, 2, 4),
        (3, 5, 1, 2, 1),
        (9, 2, 5, 0, 3),
    ] {
        run_all_scalars::<1, 3>(&Case {
            channels: [2, 3, 2],
            axes: [axis],
        });
    }
}

#[test]
fn higher_ranks_match_the_definition() {
    run_all_scalars::<2, 4>(&Case {
        channels: [2, 2, 3],
        axes: [(7, 3, 2, 1, 1), (19, 3, 1, 1, 2)],
    });
    run_all_scalars::<3, 5>(&Case {
        channels: [1, 2, 3],
        axes: [(5, 3, 1, 1, 1), (4, 2, 2, 0, 1), (18, 3, 1, 1, 1)],
    });
    run_all_scalars::<3, 5>(&Case {
        channels: [2, 3, 1],
        axes: [(3, 2, 2, 1, 2), (6, 3, 3, 2, 1), (11, 4, 2, 1, 1)],
    });
}

/// A pass large enough to spread over Moirai's workers.
#[test]
fn parallel_passes_match_the_definition() {
    run::<f32, 3, 5>(
        &Case {
            channels: [2, 4, 4],
            axes: [(10, 3, 1, 1, 1), (10, 3, 1, 1, 1), (22, 3, 1, 1, 1)],
        },
        f64::from(f32::EPSILON),
    );
}

/// Reversed, stepped and permuted views address the same elements as dense
/// copies, so results must agree bit for bit.
#[test]
fn strided_views_match_dense_copies() {
    let parameters = ConvolutionParameters::new([2, 1], [1, 2], [1, 2]).unwrap();
    let source = array([2, 2, 14, 50], values::<f32>(2 * 2 * 14 * 50, 5));
    let input = source
        .view()
        .slice_with::<4>(&[
            SliceArg::range(None, None, 1),
            SliceArg::range(None, None, 1),
            SliceArg::range(None, None, -2),
            SliceArg::range(None, None, 2),
        ])
        .unwrap();
    let taps = array([3, 3, 2, 3], values::<f32>(54, 7));
    let weight = taps.view().permute([3, 2, 1, 0]).unwrap();
    let dense_input = input.to_contiguous();
    let dense_weight = weight.to_contiguous();
    let output_shape = [2, 3, 4, 25];
    let grad_output = array(output_shape, values::<f32>(600, 9));

    let mut dense = array(output_shape, vec![0.0_f32; 600]);
    convolution_forward_into(
        &dense_input.view(),
        &dense_weight.view(),
        None,
        parameters,
        &mut dense.view_mut(),
    )
    .unwrap();
    // A target with its axes stored in reverse, so its rows are not slices.
    let layout = Layout::try_new(output_shape, [1, 2, 6, 24], 0).unwrap();
    let mut storage = vec![0.0_f32; 600];
    convolution_forward_into(
        &input,
        &weight,
        None,
        parameters,
        &mut ArrayViewMut::try_new(layout, &mut storage).unwrap(),
    )
    .unwrap();
    let strided = ArrayView::try_new(layout, &storage).unwrap();
    assert_eq!(
        strided.to_contiguous().storage().as_slice(),
        dense.storage().as_slice()
    );

    let gradients = |input: &ArrayView<'_, f32, 4>, weight: &ArrayView<'_, f32, 4>| {
        let mut grad_input = array([2, 2, 7, 25], vec![0.0_f32; 700]);
        let mut grad_weight = array([3, 2, 3, 3], vec![0.0_f32; 54]);
        convolution_backward_accumulate(
            input,
            weight,
            &grad_output.view(),
            parameters,
            Some(&mut grad_input.view_mut()),
            Some(&mut grad_weight.view_mut()),
            None,
        )
        .unwrap();
        (
            grad_input.storage().as_slice().to_vec(),
            grad_weight.storage().as_slice().to_vec(),
        )
    };
    assert_eq!(
        gradients(&input, &weight),
        gradients(&dense_input.view(), &dense_weight.view())
    );
}

/// The kernels address positions with signed offsets, so the plan refuses an
/// extent that has none, and leaves the output alone.
#[test]
fn padding_past_the_signed_range_is_rejected() {
    let input = array([1, 1, 1], vec![1.0_f32]);
    let weight = array([1, 1, 1], vec![1.0_f32]);
    let mut output = array([1, 1, 1], vec![17.0_f32]);
    let parameters = ConvolutionParameters::new([usize::MAX], [usize::MAX / 4], [1]).unwrap();
    convolution_forward_into(
        &input.view(),
        &weight.view(),
        None,
        parameters,
        &mut output.view_mut(),
    )
    .unwrap();
    assert_eq!(output.storage().as_slice(), &[0.0]);

    let parameters = ConvolutionParameters::new([usize::MAX], [usize::MAX / 2], [1]).unwrap();
    convolution_forward_into(
        &input.view(),
        &weight.view(),
        None,
        parameters,
        &mut output.view_mut(),
    )
    .expect_err("the padded extent exceeds isize::MAX");
    assert_eq!(output.storage().as_slice(), &[0.0]);
}

/// A stride or dilation with nothing to step between describes the same
/// convolution whatever its value, up to the largest one.
#[test]
fn steps_between_fewer_than_two_positions_do_not_matter() {
    let input = array([1, 1, 4, 4], values::<f32>(16, 3));
    let forward = |kernel: [usize; 2], dilation: [usize; 2]| {
        let weight = array(
            [1, 1, kernel[0], kernel[1]],
            values::<f32>(kernel[0] * kernel[1], 5),
        );
        let mut output = array([1, 1, 4, 2], vec![0.0_f32; 8]);
        convolution_forward_into(
            &input.view(),
            &weight.view(),
            None,
            ConvolutionParameters::new([1, 1], [0, 0], dilation).unwrap(),
            &mut output.view_mut(),
        )
        .unwrap();
        output.storage().as_slice().to_vec()
    };
    assert_eq!(forward([1, 3], [usize::MAX, 1]), forward([1, 3], [1, 1]));

    let gradients = |stride: [usize; 2]| {
        let weight = array([1, 1, 4, 4], values::<f32>(16, 7));
        let grad_output = array([1, 1, 1, 1], vec![0.75_f32]);
        let mut grad_input = array([1, 1, 4, 4], vec![0.0_f32; 16]);
        let mut grad_weight = array([1, 1, 4, 4], vec![0.0_f32; 16]);
        convolution_backward_accumulate(
            &input.view(),
            &weight.view(),
            &grad_output.view(),
            ConvolutionParameters::new(stride, [0, 0], [1, 1]).unwrap(),
            Some(&mut grad_input.view_mut()),
            Some(&mut grad_weight.view_mut()),
            None,
        )
        .unwrap();
        (
            grad_input.storage().as_slice().to_vec(),
            grad_weight.storage().as_slice().to_vec(),
        )
    };
    assert_eq!(gradients([usize::MAX; 2]), gradients([1; 2]));

    let transposed = |stride: [usize; 2]| {
        let point = array([1, 1, 1, 1], vec![1.5_f32]);
        let mut output = array([1, 1, 4, 4], vec![0.0_f32; 16]);
        convolution_transposed_forward_into(
            &point.view(),
            &input.view(),
            None,
            TransposedConvolutionParameters::new(stride, [0, 0], [0, 0], [1, 1]).unwrap(),
            &mut output.view_mut(),
        )
        .unwrap();
        output.storage().as_slice().to_vec()
    };
    assert_eq!(transposed([usize::MAX; 2]), transposed([1; 2]));
}

/// A dilated kernel past the signed range is refused even when an empty
/// output would leave it unused.
#[test]
fn dilated_kernel_past_the_signed_range_is_rejected() {
    let input = array([1, 1, 4], vec![1.0_f32; 4]);
    let weight = array([1, 1, 3], vec![1.0_f32; 3]);
    let grad_output = array([1, 1, 0], Vec::<f32>::new());
    let mut grad_input = array([1, 1, 4], vec![17.0_f32; 4]);
    convolution_backward_accumulate(
        &input.view(),
        &weight.view(),
        &grad_output.view(),
        ConvolutionParameters::new([1], [0], [1 << 62]).unwrap(),
        Some(&mut grad_input.view_mut()),
        None,
        None,
    )
    .expect_err("the dilated kernel exceeds isize::MAX");
    assert_eq!(grad_input.storage().as_slice(), &[17.0; 4]);
}

/// Partial sums carry on across rows shorter than sixteen, and longer rows
/// start again at the first one. Rows of these lengths therefore put every
/// term in the partial sum that one long row would.
#[test]
fn short_rows_share_the_partial_sums_of_one_long_row() {
    let sum = |rows: usize, columns: usize| {
        let input = array([1, 1, rows, columns], vec![0.0_f32; rows * columns]);
        let weight = array([1, 1, 1, 1], vec![1.0_f32]);
        let grad_output = array([1, 1, rows, columns], vec![0.1_f32; rows * columns]);
        let mut grad_bias = array([1], vec![0.0_f32]);
        convolution_backward_accumulate(
            &input.view(),
            &weight.view(),
            &grad_output.view(),
            ConvolutionParameters::new([1, 1], [0, 0], [1, 1]).unwrap(),
            None,
            None,
            Some(&mut grad_bias.view_mut()),
        )
        .unwrap();
        grad_bias.storage().as_slice()[0]
    };
    let wide = sum(1, 65_536);
    assert!((wide - 6_553.6).abs() < 0.5, "{wide}");
    for columns in [1, 2, 7, 64] {
        assert_eq!(
            sum(65_536 / columns, columns) - sum(1, 65_536 / columns * columns),
            0.0
        );
    }
}
