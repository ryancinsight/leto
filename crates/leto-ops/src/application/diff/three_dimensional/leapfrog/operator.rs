//! Staggered leapfrog operator type, constructors, and entry points.

use eunomia::{NumericElement, RealField};
use leto::{ArrayView3, ArrayViewMut3, LetoError, Result};

use super::super::super::{InverseSpacing3, Spacing3};
use super::super::coefficients::{staggered_first_derivative_coefficients, TapCoefficients};
use super::kernels;

/// The spatial axis a gradient or divergence differentiates along.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    /// The outermost (slowest-varying) axis of a row-major `Array3`.
    X,
    /// The middle axis.
    Y,
    /// The innermost (contiguous) axis.
    Z,
}

impl Axis {
    /// Position of this axis in a `[nx, ny, nz]` shape.
    #[must_use]
    #[inline]
    pub fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }
}

/// Staggered gradient/divergence pair at accuracy order `2N`.
///
/// Both operators are grid-shaped in and out: the face `i+½` is stored at index
/// `i`, so a velocity field and a pressure field share one allocation shape.
///
/// # Examples
///
/// ```
/// use leto::Array3;
/// use leto_ops::{Axis, StaggeredLeapfrog3D};
///
/// let op = StaggeredLeapfrog3D::<f64>::new(
///     4,
///     leto_ops::Spacing3::from_metres(1.0, 1.0, 1.0),
/// )
/// .unwrap();
/// assert_eq!(op.order(), 4);
/// assert_eq!(op.halo_width(), 2);
///
/// // A constant field has zero gradient everywhere, walls included.
/// let field = Array3::from_elem([6, 6, 6], 2.5);
/// let mut dst = Array3::zeros([6, 6, 6]);
/// op.gradient_into(Axis::Z, field.view(), &mut dst.view_mut()).unwrap();
/// assert!(dst.as_slice().unwrap().iter().all(|&v| v == 0.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaggeredLeapfrog3D<T> {
    coefficients: TapCoefficients<T>,
    spacing: [T; 3],
    /// `1/Δ` per axis, the factor the kernels apply, reduced once here.
    inverse_spacing: [T; 3],
}

impl<T: RealField> StaggeredLeapfrog3D<T> {
    /// Build the pair for an even accuracy `order` on a grid of the given
    /// spacings.
    ///
    /// # Errors
    ///
    /// Returns [`LetoError::InvalidInput`] for an odd or zero order, an order
    /// beyond the coefficient derivation's verified range
    /// ([`MAX_HALF_ORDER`](super::super::coefficients::MAX_HALF_ORDER) tap pairs), and
    /// spacings that are not finite and positive.
    pub fn new(order: usize, spacing: Spacing3<T>) -> Result<Self> {
        if order == 0 || !order.is_multiple_of(2) {
            return Err(LetoError::InvalidInput(format!(
                "StaggeredLeapfrog3D needs an even, non-zero order, got {order}"
            )));
        }
        let spacing = spacing.metres();
        require_finite_positive(spacing, "dx, dy, dz")?;
        Ok(Self {
            coefficients: staggered_first_derivative_coefficients(order / 2)?,
            spacing,
            inverse_spacing: spacing.map(T::recip),
        })
    }

    /// Build the pair from given taps and reciprocal spacings, as an
    /// accelerator parameter block carries them.
    ///
    /// The kernels apply `inverse_spacing` exactly as given, so a reference
    /// evaluating a device's parameters reproduces the device's arithmetic
    /// rather than a round trip through `1/(1/Δ)`; for every operator `op`
    /// from [`Self::new`], `from_parts(*op.coefficients(),` its reciprocal
    /// spacings`)` sweeps bitwise identically. [`Self::spacing`] then reports
    /// the reciprocals of `inverse_spacing`.
    ///
    /// # Errors
    ///
    /// Returns [`LetoError::InvalidInput`] unless every reciprocal spacing is
    /// finite and positive.
    pub fn from_parts(
        coefficients: TapCoefficients<T>,
        inverse_spacing: InverseSpacing3<T>,
    ) -> Result<Self> {
        let inverse_spacing = inverse_spacing.per_metre();
        require_finite_positive(inverse_spacing, "1/dx, 1/dy, 1/dz")?;
        Ok(Self {
            coefficients,
            spacing: inverse_spacing.map(T::recip),
            inverse_spacing,
        })
    }

    /// Accuracy order `2N`.
    #[must_use]
    #[inline]
    pub fn order(&self) -> usize {
        self.coefficients.order()
    }

    /// Half-width of the stencil in cells — the halo a domain decomposition
    /// must exchange for this order.
    #[must_use]
    #[inline]
    pub fn halo_width(&self) -> usize {
        self.coefficients.half_order()
    }

    /// The derived tap coefficients.
    #[must_use]
    #[inline]
    pub fn coefficients(&self) -> &TapCoefficients<T> {
        &self.coefficients
    }

    /// Per-axis grid spacing in metres, named x, y, z.
    #[must_use]
    #[inline]
    pub fn spacing(&self) -> Spacing3<T> {
        let [x, y, z] = self.spacing;
        Spacing3::from_metres(x, y, z)
    }

    /// Courant limit as a multiple of `Δx/c`, for `dimensions` spatial axes.
    ///
    /// # Derivation
    ///
    /// The staggered symbol along one axis is `S(θ) = 2 Σ_n c_n sin((n−½)θ)`,
    /// whose magnitude is bounded by `S_max = 2 Σ_n |c_n|`. Leapfrog stability
    /// needs `(c·Δt/2)·|k_eff| ≤ 1` with `|k_eff| = S_max·√D/Δx` in `D`
    /// dimensions, so
    ///
    /// ```text
    ///   Δt ≤ 2Δx / (c · S_max · √D) = Δx / (c · √D · Σ_n |c_n|)
    /// ```
    ///
    /// At order 2 the sum is 1 and this recovers the familiar `1/√3` in 3-D.
    ///
    /// # Why this differs from the collocated limit
    ///
    /// The collocated central-difference table (`1/√3`, `1/√15`, `1/√27`) is a
    /// different scheme's limit. The two agree at order 2 and diverge
    /// immediately after: at order 4 the staggered limit is 0.495 against the
    /// collocated 0.258. Using the collocated number for a staggered run costs
    /// roughly half the achievable step for no accuracy gain.
    #[must_use]
    pub fn cfl_limit(&self, dimensions: usize) -> T {
        let dimensions = T::from_count(dimensions);
        (dimensions.sqrt() * self.coefficients.absolute_sum()).recip()
    }

    /// Gradient along `axis`: cell-centred `field` to face-centred `dst`, with
    /// face `i+½` stored at index `i`. Both are grid-shaped.
    ///
    /// # Errors
    ///
    /// Returns [`LetoError::InvalidInput`] when `dst` does not have the same
    /// shape as `field`.
    pub fn gradient_into(
        &self,
        axis: Axis,
        field: ArrayView3<'_, T>,
        dst: &mut ArrayViewMut3<'_, T>,
    ) -> Result<()> {
        let shape = field.shape();
        assert_grid_shaped(dst.shape(), shape, "gradient")?;
        kernels::gradient(self, axis, field, dst, shape);
        Ok(())
    }

    /// Divergence along `axis`: face-centred `field` back to cell-centred
    /// `dst`. This is `−Gᵀ` applied directly.
    ///
    /// # Errors
    ///
    /// Returns [`LetoError::InvalidInput`] when `dst` does not have the same
    /// shape as `field`.
    pub fn divergence_into(
        &self,
        axis: Axis,
        field: ArrayView3<'_, T>,
        dst: &mut ArrayViewMut3<'_, T>,
    ) -> Result<()> {
        let shape = field.shape();
        assert_grid_shaped(dst.shape(), shape, "divergence")?;
        kernels::divergence(self, axis, field, dst, shape);
        Ok(())
    }

    /// Axis index, extent along it, and the reciprocal spacing.
    pub(super) fn axis_geometry(&self, axis: Axis, shape: [usize; 3]) -> (usize, isize, T) {
        let index = axis.index();
        let extent = isize::try_from(shape[index]).unwrap_or(isize::MAX);
        (index, extent, self.inverse_spacing[index])
    }
}

/// Reject a spacing triple unless every value is finite and positive; a
/// `NaN` passes a bare `<= 0` test and would poison every swept value.
fn require_finite_positive<T: RealField>(values: [T; 3], names: &str) -> Result<()> {
    let zero = <T as NumericElement>::ZERO;
    if values
        .iter()
        .all(|&value| value.is_finite() && value > zero)
    {
        Ok(())
    } else {
        Err(LetoError::InvalidInput(format!(
            "StaggeredLeapfrog3D: {names} must all be finite and positive"
        )))
    }
}

/// Both operators keep the grid shape; a mismatch is a caller error, reported
/// rather than left to a debug-only assertion that would corrupt in release.
#[inline]
pub(super) fn assert_grid_shaped(
    actual: [usize; 3],
    expected: [usize; 3],
    what: &str,
) -> Result<()> {
    if actual != expected {
        return Err(LetoError::InvalidInput(format!(
            "StaggeredLeapfrog3D {what}: dst shape {actual:?} does not match field shape {expected:?}"
        )));
    }
    Ok(())
}
