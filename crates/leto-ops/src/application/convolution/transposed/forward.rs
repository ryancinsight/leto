use super::plan::TransposedConvolutionPlan;
use crate::application::convolution::engine::{Gather, Operand};
use crate::application::convolution::geometry::ToLarge;
use crate::domain::scalar::Scalar;
use leto::{ArrayView, ArrayViewMut, Result, TransposedConvolutionParameters};

/// Compute an N-dimensional transposed convolution into caller-owned storage.
///
/// Inputs use `[batch, input_channels, spatial...]`, weights use
/// `[input_channels, output_channels, kernel...]`, and outputs use
/// `[batch, output_channels, spatial...]`. Each input value reaches the output
/// positions selected by stride, padding, and dilation, and each output adds
/// the bias first and then its terms by ascending input position.
/// `output_padding` changes only the validated output shape.
///
/// The generic kernel monomorphizes once per scalar, tensor rank, and spatial
/// rank. It borrows all inputs, writes caller-provided output storage, and uses
/// fixed-size index arrays, so the compute path performs no allocation of its
/// own. A dense `output` is written on Moirai's workers once the pass moves
/// about one mebibyte, with the same result.
///
/// Validation completes before the first output write. Invalid shape, layout,
/// storage, or dimension arithmetic therefore leaves `output` unchanged.
///
/// # Errors
///
/// Returns [`leto::LetoError`] when any transposed-convolution or storage
/// contract is invalid or dimension arithmetic overflows.
pub fn convolution_transposed_forward_into<T: Scalar, const R: usize, const D: usize>(
    input: &ArrayView<'_, T, R>,
    weight: &ArrayView<'_, T, R>,
    bias: Option<&ArrayView<'_, T, 1>>,
    parameters: TransposedConvolutionParameters<D>,
    output: &mut ArrayViewMut<'_, T, R>,
) -> Result<()> {
    let plan = TransposedConvolutionPlan::validate(input, weight, bias, parameters, output)?;

    Gather {
        geometry: plan.geometry,
        read: Operand::new(input),
        weight: Operand::new(weight).swapped(),
        read_channels: plan.input_channels,
    }
    .assign::<ToLarge<true>, R>(output, |channel| bias.map_or(T::ZERO, |bias| bias[channel]));
    Ok(())
}
