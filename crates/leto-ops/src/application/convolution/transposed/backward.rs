use super::plan::TransposedConvolutionPlan;
use crate::application::convolution::engine::{
    accumulate_channel_sums, Gather, Operand, TapGradient,
};
use crate::application::convolution::geometry::ToSmall;
use crate::domain::scalar::Scalar;
use leto::{ArrayView, ArrayViewMut, Result, TransposedConvolutionParameters};

/// Mutable targets selected for a transposed-convolution backward pass.
///
/// Existing target values are preserved and the computed gradients are added
/// to them. At least one target must be present.
pub struct TransposedConvolutionGradients<'target, 'view, T, const R: usize> {
    grad_input: Option<&'target mut ArrayViewMut<'view, T, R>>,
    grad_weight: Option<&'target mut ArrayViewMut<'view, T, R>>,
    grad_bias: Option<&'target mut ArrayViewMut<'view, T, 1>>,
}

impl<'target, 'view, T, const R: usize> TransposedConvolutionGradients<'target, 'view, T, R> {
    /// Construct a selected set of additive gradient targets.
    #[must_use]
    pub const fn new(
        grad_input: Option<&'target mut ArrayViewMut<'view, T, R>>,
        grad_weight: Option<&'target mut ArrayViewMut<'view, T, R>>,
        grad_bias: Option<&'target mut ArrayViewMut<'view, T, 1>>,
    ) -> Self {
        Self {
            grad_input,
            grad_weight,
            grad_bias,
        }
    }
}

/// Accumulate an N-dimensional transposed-convolution backward pass.
///
/// `input`, `weight`, and `grad_output` follow
/// [`super::convolution_transposed_forward_into`]. Each selected target must
/// exactly match its corresponding source shape. The kernel monomorphizes over
/// scalar, tensor rank, and spatial rank and uses fixed-size coordinate arrays,
/// so it performs no heap allocation of its own. A dense target is written on
/// Moirai's workers once the pass moves about one mebibyte, with the same
/// result. Weight and bias gradients keep sixteen partial sums and add those
/// pairwise, which rounds less than one running sum.
///
/// Validation of all selected targets completes before the first write.
///
/// # Errors
///
/// Returns [`leto::LetoError`] when no target is selected, a shape or storage
/// contract is invalid, a mutable target aliases through a zero stride, or
/// dimension arithmetic overflows.
pub fn convolution_transposed_backward_accumulate<T: Scalar, const R: usize, const D: usize>(
    input: &ArrayView<'_, T, R>,
    weight: &ArrayView<'_, T, R>,
    grad_output: &ArrayView<'_, T, R>,
    parameters: TransposedConvolutionParameters<D>,
    mut gradients: TransposedConvolutionGradients<'_, '_, T, R>,
) -> Result<()> {
    let plan = TransposedConvolutionPlan::validate_backward(
        input,
        weight,
        grad_output,
        parameters,
        gradients.grad_input.as_deref(),
        gradients.grad_weight.as_deref(),
        gradients.grad_bias.as_deref(),
    )?;

    if let Some(target) = gradients.grad_input.as_mut() {
        Gather {
            geometry: plan.geometry,
            read: Operand::new(grad_output),
            weight: Operand::new(weight),
            read_channels: plan.output_channels,
        }
        .accumulate::<ToSmall, R>(target);
    }
    if let Some(target) = gradients.grad_weight.as_mut() {
        TapGradient {
            geometry: plan.geometry,
            small: Operand::new(input),
            large: Operand::new(grad_output),
            batch: plan.batch,
        }
        .accumulate(target);
    }
    if let Some(target) = gradients.grad_bias.as_mut() {
        accumulate_channel_sums(grad_output, target);
    }
    Ok(())
}
