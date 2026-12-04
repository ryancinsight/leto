//! Which factor sites the derived bounds cover, per format.
//!
//! A factor assertion runs only where its a-priori bound is below `1`
//! (`backward_error::informative`); elsewhere only the a-posteriori
//! certificates apply. [`Coverage`] counts, per format and site, the cases
//! asserted and the cases not, and requires every case not asserted to
//! derive, from its own rounding counts alone, that its bound is at least
//! `1`: a site is recorded vacuous by derivation, never by absence.
//!
//! # Derivation
//!
//! The probabilistic bounds are `γ̃_N` (`backward_error::gamma_tilde`) at the
//! entry's rounding count `N`, composed with nonnegative deterministic
//! factors. Write `E(N) = λ√N·u + N·u²/(1−u)`, so `γ̃_N = exp(E(N)) − 1`,
//! `u = ε/2`. With `d = √m·γ̃_{N_v}` for the accumulated vectors (`m` the
//! factor order) and `1 + η ≥ exp(E(N_r))` for the values:
//!
//! - orthogonality `2d + d² = (1 + d)² − 1`, so it is `≥ 1` exactly when
//!   `2·ln(1 + d) ≥ ln 2`;
//! - the residual `η + (2d + d²)(1 + η) = (1 + η)(1 + d)² − 1` is `≥ 1` when
//!   `E(N_r) + 2·ln(1 + d) ≥ ln 2`, dropping the nonnegative deterministic
//!   factors of `1 + η`.
//!
//! The symmetric QL sites (`backward_error::ql_tilde`,
//! `backward_error::ql_vectors_tilde`) carry no `√m`: `d = γ̃_{N_v}`, the
//! orthogonality bound `2d + d²` is as above, and the residual
//! `η + 2d(1 + η) = (1 + η)(1 + 2d) − 1` is `≥ 1` exactly when
//! `E(N_r) + (m − 1)·ln(1 + ε) + ln(1 + 2d) ≥ ln 2`, the `(m − 1)·ln(1 + ε)`
//! being the deflation floors `ql_tilde` composes with `γ̃_{N_r}`.
//!
//! The test below pins `E` against `gamma_tilde` and the count at which `E`
//! crosses `ln 2`, so the log-domain derivation here is cross-checked
//! against the evaluation the oracle asserts with. The tabulated rows are a
//! regression pin of the scan's seeds; the per-case derivation is the
//! oracle.

use super::backward_error::PROBABILISTIC_LAMBDA;
use eunomia::FloatElement;
use std::collections::BTreeMap;

/// A factor site: the factorization and the quantity asserted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Site {
    SvdResidual,
    SvdOrthogonality,
    SchurResidual,
    SchurOrthogonality,
    SymmetricResidual,
    SymmetricOrthogonality,
}

impl Site {
    /// `d`, the accumulated-vector error of `counts` at this site
    /// (module documentation): `√m·γ̃_{N_v}` for the dense factor sites,
    /// `γ̃_{N_v}` for the symmetric QL.
    fn vector_error(self, counts: Counts, eps: f64) -> f64 {
        let roundings = growth(counts.vectors, eps).exp_m1();
        match self {
            Self::SymmetricResidual | Self::SymmetricOrthogonality => roundings,
            _ => f64::from_count(counts.order).sqrt() * roundings,
        }
    }

    /// The log of the vector factor of the bound: `2·ln(1 + d)`, or
    /// `ln(1 + 2d)` where the residual composes `2d` additively.
    fn vector_log(self, vectors: f64) -> f64 {
        match self {
            Self::SymmetricResidual => (2.0 * vectors).ln_1p(),
            _ => 2.0 * vectors.ln_1p(),
        }
    }

    /// The log of the value factor of the bound: `E(N_r)` at a residual
    /// site, plus the deflation floors of the symmetric QL; `0` at an
    /// orthogonality site.
    fn value_log(self, counts: Counts, eps: f64) -> f64 {
        match self {
            Self::SymmetricResidual => {
                growth(counts.value, eps) + (f64::from_count(counts.order) - 1.0) * eps.ln_1p()
            }
            Self::SvdResidual | Self::SchurResidual => growth(counts.value, eps),
            Self::SvdOrthogonality | Self::SchurOrthogonality | Self::SymmetricOrthogonality => 0.0,
        }
    }
}

/// The cases of one (format, site): asserted, and not asserted with their
/// bound derived to be at least `1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Row {
    pub(super) asserted: usize,
    pub(super) vacuous: usize,
}

impl Row {
    pub(super) const fn new(asserted: usize, vacuous: usize) -> Self {
        Self { asserted, vacuous }
    }
}

/// One case's per-entry rounding counts: `value` along the value path,
/// `vectors` along the accumulated factors, and the factor order `order`.
#[derive(Clone, Copy)]
pub(super) struct Counts {
    pub(super) value: f64,
    pub(super) vectors: f64,
    pub(super) order: usize,
}

/// `E(N) = ln(1 + γ̃_N)`: the log-domain growth of `N` roundings at
/// `u = ε/2`, `λ = λ₇`.
fn growth(roundings: f64, eps: f64) -> f64 {
    let u = eps / 2.0;
    PROBABILISTIC_LAMBDA * roundings.sqrt() * u + roundings * u * u / (1.0 - u)
}

/// Whether `counts` derive a bound of at least `1` at `site`
/// (module documentation).
fn derives_vacuous(site: Site, counts: Counts, eps: f64) -> bool {
    let vectors = site.vector_error(counts, eps);
    site.value_log(counts, eps) + site.vector_log(vectors) >= std::f64::consts::LN_2
}

/// Counts of asserted and vacuous cases, keyed by format precision and site.
#[derive(Default)]
pub(super) struct Coverage {
    rows: BTreeMap<(i32, Site), Row>,
}

impl Coverage {
    /// Records one case of the format with `precision` bits. A case whose
    /// factor assertion did not run must derive its bound `≥ 1` from `counts`.
    pub(super) fn record(
        &mut self,
        precision: i32,
        site: Site,
        asserted: bool,
        counts: Counts,
        eps: f64,
    ) {
        let row = self.rows.entry((precision, site)).or_default();
        if asserted {
            row.asserted += 1;
        } else {
            assert!(
                derives_vacuous(site, counts, eps),
                "p = {precision} {site:?}: bound not below 1, yet counts value {} vectors {} \
                 order {} derive less than 1",
                counts.value,
                counts.vectors,
                counts.order
            );
            row.vacuous += 1;
        }
    }

    /// Requires the recorded rows to equal `expected` exactly.
    pub(super) fn assert_rows(&self, expected: &[(i32, Site, Row)]) {
        let expected: BTreeMap<_, _> = expected
            .iter()
            .map(|&(precision, site, row)| ((precision, site), row))
            .collect();
        assert_eq!(self.rows, expected);
    }
}

#[cfg(test)]
mod growth_counts {
    use super::super::backward_error::gamma_tilde;
    use super::super::format::{epsilon, Format};
    use super::growth;
    use eunomia::{Bf16, F16};

    /// The round trip `ln_1p(exp_m1(E))` and the evaluations' operations
    /// (square root, product, sum, `exp_m1`, `ln_1p`) stay within this many
    /// relative `ε₆₄` of `E`: one rounding per operation, doubled for the
    /// libm functions' own error.
    const ROUND_TRIP_ULPS: f64 = 8.0;

    /// `E(N) = ln(1 + γ̃_N)` at counts spanning the scans' range.
    fn growth_matches_gamma_tilde<T: Format>() {
        let eps = epsilon::<T>();
        for roundings in [1.0, 24.0, 250.0, 624.0, 625.0, 4000.0, 40_000.0] {
            let expected = gamma_tilde(roundings, eps).ln_1p();
            let derived = growth(roundings, eps);
            assert!(
                (derived - expected).abs() <= ROUND_TRIP_ULPS * f64::EPSILON * expected,
                "p = {} N = {roundings}: E {derived:e} vs ln(1 + γ̃) {expected:e}",
                T::PRECISION
            );
        }
    }

    #[test]
    fn growth_is_the_log_of_the_probabilistic_bound_in_every_format() {
        growth_matches_gamma_tilde::<f64>();
        growth_matches_gamma_tilde::<f32>();
        growth_matches_gamma_tilde::<F16>();
        growth_matches_gamma_tilde::<Bf16>();
    }

    /// At `u = 2⁻⁸`, `λ = 7`: `γ̃_k < 1` holds for `k ≤ 624` and fails at
    /// `625`, the exact evaluation (`√k ≈ 25.0` at `E = ln 2`).
    #[test]
    fn growth_crosses_ln_2_at_625_roundings_for_unit_roundoff_2_pow_minus_8() {
        let eps = 2.0_f64.powi(-7);
        assert!(growth(624.0, eps) < std::f64::consts::LN_2);
        assert!(growth(625.0, eps) >= std::f64::consts::LN_2);
    }
}

#[cfg(test)]
mod vacuity_threshold {
    use super::super::format::epsilon;
    use super::{derives_vacuous, Counts, Site};
    use eunomia::Bf16;

    /// Machine epsilon `2⁻⁷` of `Bf16` (8 significand bits), so the unit
    /// roundoff is `u = 2⁻⁸`: every crossing below is derived at this
    /// format.
    fn eps() -> f64 {
        epsilon::<Bf16>()
    }

    const fn counts(value: f64, vectors: f64, order: usize) -> Counts {
        Counts {
            value,
            vectors,
            order,
        }
    }

    /// Residual sites with no vector roundings reduce to `E(N_r) ≥ ln 2`.
    /// At `u = 2⁻⁸`, `λ = 7`, `E(624) < ln 2 ≤ E(625)`.
    #[test]
    fn residual_sites_cross_at_625_value_roundings() {
        for site in [Site::SvdResidual, Site::SchurResidual] {
            assert!(
                !derives_vacuous(site, counts(624.0, 0.0, 1), eps()),
                "{site:?}"
            );
            assert!(
                derives_vacuous(site, counts(625.0, 0.0, 1), eps()),
                "{site:?}"
            );
        }
    }

    /// Orthogonality sites at order `1` reduce to `2E(N_v) ≥ ln 2`:
    /// `E(158) = 0.3461` doubles to `0.6922 < ln 2 = 0.6931`, and
    /// `E(159) = 0.3472` doubles to `0.6944`.
    #[test]
    fn orthogonality_sites_cross_at_159_vector_roundings() {
        for site in [Site::SvdOrthogonality, Site::SchurOrthogonality] {
            assert!(
                !derives_vacuous(site, counts(0.0, 158.0, 1), eps()),
                "{site:?}"
            );
            assert!(
                derives_vacuous(site, counts(0.0, 159.0, 1), eps()),
                "{site:?}"
            );
        }
    }

    /// The value path enters the residual only: `10⁶` value roundings leave
    /// every orthogonality site, symmetric included, below the threshold,
    /// and add to a residual site whose vector path alone is below it.
    #[test]
    fn value_roundings_enter_the_residual_sites_only() {
        assert!(!derives_vacuous(
            Site::SvdOrthogonality,
            counts(1.0e6, 0.0, 1),
            eps()
        ));
        assert!(!derives_vacuous(
            Site::SchurOrthogonality,
            counts(1.0e6, 158.0, 1),
            eps()
        ));
        assert!(!derives_vacuous(
            Site::SymmetricOrthogonality,
            counts(1.0e6, 158.0, 6),
            eps()
        ));
        assert!(!derives_vacuous(
            Site::SvdResidual,
            counts(0.0, 158.0, 1),
            eps()
        ));
        assert!(derives_vacuous(
            Site::SvdResidual,
            counts(1.0, 158.0, 1),
            eps()
        ));
    }

    /// At order `4` the vector term is `d = 2·γ̃_{N_v}`, so the crossing
    /// `d ≥ √2 − 1` needs `E(N_v) ≥ ln(1 + (√2 − 1)/2) = 0.18823`:
    /// `E(47) = 0.18818` falls short and `E(48) = 0.19018` clears it.
    #[test]
    fn the_factor_order_scales_the_vector_term() {
        let site = Site::SvdOrthogonality;
        assert!(!derives_vacuous(site, counts(0.0, 47.0, 4), eps()));
        assert!(derives_vacuous(site, counts(0.0, 48.0, 4), eps()));
    }

    /// Both paths at once, order `1`: `E(N_r) + 2E(N_v)` sums to
    /// `0.6931358 < ln 2` at `(354, 10)` and to `0.6931530 ≥ ln 2` at
    /// `(203, 30)`, so the threshold lies between the two sums: the first is
    /// `1.14e-5` below `ln 2 = 0.6931472`, the second `5.86e-6` above it.
    #[test]
    fn mixed_residual_cases_pin_the_threshold_between_the_pure_crossings() {
        let site = Site::SvdResidual;
        assert!(!derives_vacuous(site, counts(354.0, 10.0, 1), eps()));
        assert!(derives_vacuous(site, counts(203.0, 30.0, 1), eps()));
    }

    /// Symmetric QL orthogonality is `2E(N_v) ≥ ln 2` whatever the order:
    /// the crossing stays at 158/159 at order `6`.
    #[test]
    fn symmetric_orthogonality_ignores_the_order() {
        let site = Site::SymmetricOrthogonality;
        assert!(!derives_vacuous(site, counts(0.0, 158.0, 6), eps()));
        assert!(derives_vacuous(site, counts(0.0, 159.0, 6), eps()));
    }

    /// Symmetric QL residual with no vector roundings is
    /// `E(N_r) + (m − 1)·ln(1 + ε) ≥ ln 2`: at order `1` the floor vanishes
    /// and the crossing is 624/625; at order `6` the floor
    /// `5·ln(1 + 2⁻⁷) = 0.0389` moves it to 557/558.
    #[test]
    fn symmetric_residual_adds_the_deflation_floors_to_the_value_path() {
        let site = Site::SymmetricResidual;
        assert!(!derives_vacuous(site, counts(624.0, 0.0, 1), eps()));
        assert!(derives_vacuous(site, counts(625.0, 0.0, 1), eps()));
        assert!(!derives_vacuous(site, counts(557.0, 0.0, 6), eps()));
        assert!(derives_vacuous(site, counts(558.0, 0.0, 6), eps()));
    }

    /// Symmetric QL residual with no value roundings at order `1` is
    /// `ln(1 + 2γ̃_{N_v}) ≥ ln 2`, that is `E(N_v) ≥ ln(3/2) = 0.405465`:
    /// `E(216)` falls short and `E(217)` clears it. The dense sites compose
    /// `2·ln(1 + γ̃)` instead and are already vacuous at 159.
    #[test]
    fn symmetric_residual_composes_the_vector_error_additively() {
        let site = Site::SymmetricResidual;
        assert!(!derives_vacuous(site, counts(0.0, 216.0, 1), eps()));
        assert!(derives_vacuous(site, counts(0.0, 217.0, 1), eps()));
        let dense = Site::SvdResidual;
        assert!(derives_vacuous(dense, counts(0.0, 159.0, 1), eps()));
    }
}
