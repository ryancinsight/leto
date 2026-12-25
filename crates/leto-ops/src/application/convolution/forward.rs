use super::engine::{Gather, Operand};
use super::geometry::ToSmall;
use super::plan::ConvolutionPlan;
use crate::domain::scalar::Scalar;
use leto::{ArrayView, ArrayViewMut, ConvolutionParameters, Result};

/// Compute an N-dimensional cross-correlation into caller-owned storage.
///
/// Inputs use `[batch, input_channels, spatial...]`, weights use
/// `[output_channels, input_channels, kernel...]`, and outputs use
/// `[batch, output_channels, spatial...]`. The implementation is generic over
/// scalar type, tensor rank, and spatial rank; rank-specific call sites
/// monomorphize this single kernel.
///
/// Each output adds the bias first and then its terms by input channel and
/// row-major kernel position. A dense `output` is written on Moirai's workers
/// once the pass moves about one mebibyte, with the same result.
///
/// Validation completes before the first output write. Invalid shape, layout,
/// storage, stride, padding, dilation, or element-count contracts therefore
/// leave `output` unchanged.
///
/// # Errors
///
/// Returns [`leto::LetoError`] when any convolution or storage contract is
/// invalid or dimension arithmetic overflows.
pub fn convolution_forward_into<T: Scalar, const R: usize, const D: usize>(
    input: &ArrayView<'_, T, R>,
    weight: &ArrayView<'_, T, R>,
    bias: Option<&ArrayView<'_, T, 1>>,
    parameters: ConvolutionParameters<D>,
    output: &mut ArrayViewMut<'_, T, R>,
) -> Result<()> {
    let plan = ConvolutionPlan::validate(input, weight, bias, parameters, output)?;
    Gather {
        geometry: plan.geometry,
        read: Operand::new(input),
        weight: Operand::new(weight),
        read_channels: plan.input_channels,
    }
    .assign::<ToSmall, R>(output, |channel| bias.map_or(T::ZERO, |bias| bias[channel]));
    Ok(())
}
