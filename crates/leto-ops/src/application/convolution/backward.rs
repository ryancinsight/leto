use super::engine::{accumulate_channel_sums, Gather, Operand, TapGradient};
use super::geometry::ToLarge;
use super::plan::ConvolutionPlan;
use crate::domain::scalar::Scalar;
use leto::{ArrayView, ArrayViewMut, ConvolutionParameters, Result};

/// Accumulate an N-dimensional convolution backward pass into selected gradients.
///
/// `input`, `weight`, and `grad_output` follow the same layouts as
/// [`super::convolution_forward_into`]. Each requested gradient target must
/// exactly match its corresponding source shape. Existing target values are
/// preserved and the computed gradient is added to them.
///
/// Validation of every requested target completes before the first write.
/// The implementation uses fixed-size coordinate arrays and performs no heap
/// allocation of its own after successful validation. A dense target is
/// written on Moirai's workers once the pass moves about one mebibyte, with
/// the same result.
///
/// Weight and bias gradients sum over every batch and position. They keep
/// sixteen partial sums and add those pairwise, which rounds less than one
/// running sum.
///
/// # Errors
///
/// Returns [`leto::LetoError`] when no target is requested, a shape or storage
/// contract is invalid, a mutable target aliases through a zero stride, or
/// dimension arithmetic overflows.
#[allow(clippy::too_many_arguments)]
pub fn convolution_backward_accumulate<T: Scalar, const R: usize, const D: usize>(
    input: &ArrayView<'_, T, R>,
    weight: &ArrayView<'_, T, R>,
    grad_output: &ArrayView<'_, T, R>,
    parameters: ConvolutionParameters<D>,
    mut grad_input: Option<&mut ArrayViewMut<'_, T, R>>,
    mut grad_weight: Option<&mut ArrayViewMut<'_, T, R>>,
    mut grad_bias: Option<&mut ArrayViewMut<'_, T, 1>>,
) -> Result<()> {
    let plan = ConvolutionPlan::validate_backward(
        input,
        weight,
        grad_output,
        parameters,
        grad_input.as_deref(),
        grad_weight.as_deref(),
        grad_bias.as_deref(),
    )?;

    if let Some(target) = grad_input.as_mut() {
        Gather {
            geometry: plan.geometry,
            read: Operand::new(grad_output),
            weight: Operand::new(weight).swapped(),
            read_channels: plan.output_channels,
        }
        .accumulate::<ToLarge<false>, R>(target);
    }
    if let Some(target) = grad_weight.as_mut() {
        TapGradient {
            geometry: plan.geometry,
            small: Operand::new(grad_output),
            large: Operand::new(input),
            batch: plan.batch,
        }
        .accumulate(target);
    }
    if let Some(target) = grad_bias.as_mut() {
        accumulate_channel_sums(grad_output, target);
    }
    Ok(())
}
