//! Scaled modified-Bessel-I integer-order sequences.
use super::modified::{central_anchor, CENTRAL_MIN_SIGMA};

/// Which part of the symmetric scaled Bessel distribution is evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaledBesselISupport {
    /// Orders zero through the requested central order. The omitted
    /// two-sided tail has not been included in the coefficients.
    CentralPrefix,
    /// A finite sequence normalized against its symmetric tail.
    /// The backward termination can reverse adjacent coefficients in
    /// the negligible tail; no relative-accuracy or strict monotonicity
    /// guarantee is made for those individual high orders.
    NormalizedTail,
}

/// Invalid argument or storage shape for a scaled Bessel I sequence.
#[derive(Debug, thiserror::Error)]
pub enum ScaledBesselIError {
    /// The argument must be finite and nonnegative.
    #[error("scaled Bessel I requires a finite, nonnegative argument")]
    InvalidArgument,
    /// The required sequence cannot be represented by an f64 slice.
    #[error("scaled Bessel I sequence length overflow")]
    LengthOverflow,
    /// The supplied slice must have the planned coefficient count.
    #[error("scaled Bessel I requires {expected} coefficients, got {actual}")]
    OutputLength {
        /// Planned length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
}

/// Plan consecutive coefficients `out[n] = exp(-t) I_n(t)`, starting at n=0.
///
/// For finite nonnegative `t`, choose one of two regimes:
/// - If `sqrt(t) >= max(central_order, 1024)`, evaluate only orders zero
///   through `central_order`. Forward recurrence is conditioned on this
///   interval of at most one standard deviation. The unrepresented mass
///   belongs to the caller's boundary/truncation policy; do not normalize
///   this prefix as though it were the full distribution.
/// - Otherwise evaluate the symmetric distribution by backward ratios, with
///   a cutoff of `24 + ceil(10 sqrt(t))`. The identity
///   `I_0 + 2 sum(I_n) = exp(t)` normalizes the evaluated sequence. In this
///   regime the cutoff, not `central_order`, determines the output length.
///
/// The caller checks the coefficient count against its memory budget and
/// supplies storage. Neither planning nor filling allocates. At zero the
/// sequence has coefficient one at order zero and zeros elsewhere. The tail
/// cutoff targets distribution mass, not arbitrary relative accuracy for
/// individual coefficients near the cutoff.
#[derive(Debug, Clone, Copy)]
pub struct ScaledBesselIPlan {
    t: f64,
    sigma: f64,
    count: usize,
    support: ScaledBesselISupport,
}

impl ScaledBesselIPlan {
    /// Determine the coefficient count and numerical regime.
    ///
    /// # Errors
    /// Returns an error for negative/nonfinite arguments or a count that
    /// cannot be represented by an f64 slice on this architecture.
    pub fn new(t: f64, central_order: usize) -> Result<Self, ScaledBesselIError> {
        if !t.is_finite() || t < 0.0 {
            return Err(ScaledBesselIError::InvalidArgument);
        }
        let sigma = t.sqrt();
        let (last, support) = if sigma >= (central_order as f64).max(CENTRAL_MIN_SIGMA) {
            (central_order, ScaledBesselISupport::CentralPrefix)
        } else {
            // A saturating float-to-integer cast cannot wrap the checked
            // addition below even on a narrower architecture.
            let last = ((10.0 * sigma).ceil() as usize)
                .checked_add(24)
                .ok_or(ScaledBesselIError::LengthOverflow)?;
            (last, ScaledBesselISupport::NormalizedTail)
        };
        let count = last
            .checked_add(1)
            .filter(|&n| n <= isize::MAX as usize / std::mem::size_of::<f64>())
            .ok_or(ScaledBesselIError::LengthOverflow)?;
        Ok(Self {
            t,
            sigma,
            count,
            support,
        })
    }

    /// Number of coefficients the caller must supply.
    #[must_use]
    pub const fn coefficient_count(&self) -> usize {
        self.count
    }

    /// Numerical regime and represented support.
    #[must_use]
    pub const fn support(&self) -> ScaledBesselISupport {
        self.support
    }

    /// Fill the exact-sized output slice without allocating.
    ///
    /// # Errors
    /// Returns an error without modifying `out` if its length differs from
    /// the planned coefficient count.
    pub fn fill(&self, out: &mut [f64]) -> Result<(), ScaledBesselIError> {
        if out.len() != self.count {
            return Err(ScaledBesselIError::OutputLength {
                expected: self.count,
                actual: out.len(),
            });
        }
        let last = self.count - 1;
        let t = self.t;
        match self.support {
            ScaledBesselISupport::CentralPrefix => {
                let scale = (0.5 / std::f64::consts::PI).sqrt() / self.sigma;
                out[0] = central_anchor::<false>(t, scale);
                if last >= 1 {
                    out[1] = central_anchor::<true>(t, scale);
                }
                for n in 1..last {
                    out[n + 1] = out[n - 1] - (2.0 * n as f64 / t) * out[n];
                }
            }
            ScaledBesselISupport::NormalizedTail => {
                // r_n = I_n/I_(n-1) avoids overflow from Miller's
                // unnormalized values and division by t. Accumulate the
                // relative one-sided tail and scale the ratios in place.
                let mut ratio = 0.0;
                let mut tail = 0.0;
                for n in (1..=last).rev() {
                    ratio = t / (2.0 * n as f64 + t * ratio);
                    tail = ratio * (1.0 + tail);
                    out[n] = ratio;
                }
                out[0] = 1.0 / (1.0 + 2.0 * tail);
                for n in 1..=last {
                    out[n] *= out[n - 1];
                }
            }
        }
        Ok(())
    }
}
