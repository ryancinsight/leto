//! Shared fixtures: seeded symmetric matrices, rounding into `T`, and the
//! a-priori and a-posteriori spectrum checks.

use super::super::backward_error::{
    gamma, informative, ql, ql_roundings, ql_tilde, ql_vectors, ql_vectors_roundings,
    ql_vectors_tilde, symmetric_certificate,
};
use super::super::coverage::{Counts, Coverage, Site};
use super::super::format::{epsilon, Format};
use leto::{Array2, Storage};
use leto_ops::{
    take_ql_sweeps, RealScalar, SymmetricEigenDecomposition, SymmetricEigenWorkspace, Xorshift64,
};

/// Round `values` into `T`, returning the `T` matrix and the exact `f64`
/// image of what `T` holds.
pub(super) fn round_into<T: RealScalar>(values: &[f64], n: usize) -> (Array2<T>, Vec<f64>) {
    let narrow: Vec<T> = values.iter().map(|&v| T::from_f64(v)).collect();
    let image = narrow.iter().map(|v| v.to_f64()).collect();
    (Array2::from_shape_vec([n, n], narrow).unwrap(), image)
}

/// Seeded symmetric matrix with entries uniform in `[-1, 1)`.
pub(super) fn random_symmetric(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Xorshift64::new(seed);
    let mut values = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let value = 2.0 * rng.next_unit_f64() - 1.0;
            values[i * n + j] = value;
            values[j * n + i] = value;
        }
    }
    values
}

/// `Q·diag(spectrum)·Qᵀ` with `Q` the Householder reflector of a seeded
/// vector: an exact orthogonal similarity in real arithmetic, so the spectrum
/// is known.
pub(super) fn with_spectrum(spectrum: &[f64], seed: u64) -> Vec<f64> {
    let n = spectrum.len();
    let mut rng = Xorshift64::new(seed);
    let v: Vec<f64> = (0..n).map(|_| rng.next_unit_f64() - 0.5).collect();
    let scale = 2.0 / v.iter().map(|x| x * x).sum::<f64>();
    let q = |i: usize, j: usize| f64::from(u8::from(i == j)) - scale * v[i] * v[j];
    let mut values = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            values[i * n + j] = (0..n).map(|k| q(i, k) * spectrum[k] * q(j, k)).sum();
        }
    }
    // Exact symmetry: the sums above differ in rounding between (i, j) and (j, i).
    for i in 0..n {
        for j in 0..i {
            values[j * n + i] = values[i * n + j];
        }
    }
    values
}

/// Gram matrix `XᵀX` of a seeded `rows × n` matrix: rank `min(rows, n)`.
pub(super) fn random_gram(rows: usize, n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Xorshift64::new(seed);
    let x: Vec<f64> = (0..rows * n).map(|_| rng.next_unit_f64() - 0.5).collect();
    let mut gram = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            gram[i * n + j] = (0..rows).map(|r| x[r * n + i] * x[r * n + j]).sum();
        }
    }
    gram
}

fn frobenius(values: &[f64]) -> f64 {
    let largest = values.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    if largest == 0.0 {
        return 0.0;
    }
    largest
        * values
            .iter()
            .map(|v| (v / largest).powi(2))
            .sum::<f64>()
            .sqrt()
}

/// `(η·‖A‖_F, oracle)`, the derived a-priori eigenvalue bound (module
/// documentation), where informative: deterministic at the sweep cap, else
/// probabilistic at `sweeps` instrumented sweeps.
pub(super) fn backward_bound<T: RealScalar>(
    values: &[f64],
    n: usize,
    sweeps: usize,
) -> Option<(f64, &'static str)> {
    let eps = epsilon::<T>();
    informative(ql(n, eps))
        .map(|eta| (eta, "a-priori"))
        .or_else(|| informative(ql_tilde(n, eps, sweeps)).map(|eta| (eta, "probabilistic")))
        .map(|(eta, tag)| (eta * frobenius(values), tag))
}

/// The a-posteriori radius of a returned decomposition of the order-`n`
/// matrix whose image is `image`: every eigenvalue within it of the matching
/// (ascending) eigenvalue of `image` ([`symmetric_certificate`] on the
/// returned eigenvectors).
pub(super) fn certified<T: RealScalar>(
    image: &[f64],
    eigen: &SymmetricEigenDecomposition<T>,
) -> f64 {
    let n = eigen.eigenvalues.len();
    let values: Vec<f64> = eigen.eigenvalues.iter().map(|v| v.to_f64()).collect();
    let basis: Vec<f64> = eigen
        .eigenvectors
        .storage()
        .as_slice()
        .iter()
        .map(|v| v.to_f64())
        .collect();
    symmetric_certificate(image, &values, &basis, n)
}

/// Decompose `values` in `T`; assert every eigenpair's residual and the
/// eigenvectors' orthonormality against the derived bounds where they are
/// informative; return the eigenvalues as `f64` with their a-posteriori
/// radius: each within it of the matching (ascending) eigenvalue of the
/// image `Â` ([`symmetric_certificate`], measured on the returned pairs).
/// The residual and orthogonality sites are recorded in `coverage`, asserted
/// or vacuous by their rounding counts.
pub(super) fn assert_backward_stable<T: Format>(
    coverage: &mut Coverage,
    values: &[f64],
    n: usize,
) -> (Vec<f64>, f64, usize) {
    let (matrix, image) = round_into::<T>(values, n);
    let mut workspace = SymmetricEigenWorkspace::new();
    workspace.decompose(&matrix.view()).unwrap();
    let sweeps = take_ql_sweeps();
    let eps = epsilon::<T>();
    let (eta, eta_q) = (ql(n, eps), ql_vectors(n, eps));
    let (eta_t, eta_qt) = (ql_tilde(n, eps, sweeps), ql_vectors_tilde(n, eps, sweeps));
    let counts = Counts {
        value: ql_roundings(n, sweeps),
        vectors: ql_vectors_roundings(n, sweeps),
        order: n,
    };
    let vectors: Vec<Vec<f64>> = workspace
        .eigenvectors()
        .map(|v| v.iter().map(|x| x.to_f64()).collect())
        .collect();
    let lambdas: Vec<f64> = workspace.eigenvalues().iter().map(|x| x.to_f64()).collect();
    assert_eq!(vectors.len(), n);
    assert!(lambdas.windows(2).all(|pair| pair[0] <= pair[1]));
    let mut basis = vec![0.0; n * n];
    for (j, v) in vectors.iter().enumerate() {
        for (i, x) in v.iter().enumerate() {
            basis[i * n + j] = *x;
        }
    }
    let radius = symmetric_certificate(&image, &lambdas, &basis, n);
    let residual_eta = informative(eta + 2.0 * eta_q * (1.0 + eta))
        .map(|eta| (eta, "a-priori"))
        .or_else(|| {
            informative(eta_t + 2.0 * eta_qt * (1.0 + eta_t)).map(|eta| (eta, "probabilistic"))
        });
    coverage.record(
        T::PRECISION,
        Site::SymmetricResidual,
        residual_eta.is_some(),
        counts,
        eps,
    );
    if let Some((eta, tag)) = residual_eta {
        let bound = (eta + 2.0 * gamma(n as f64 + 2.0, f64::EPSILON)) * frobenius(&image);
        for (&lambda, v) in lambdas.iter().zip(&vectors) {
            let residual = (0..n)
                .map(|i| {
                    let av: f64 = (0..n).map(|j| image[i * n + j] * v[j]).sum();
                    (av - lambda * v[i]).powi(2)
                })
                .sum::<f64>()
                .sqrt();
            assert!(
                residual <= bound,
                "[{tag} {sweeps}] residual {residual:e} exceeds {bound:e}"
            );
        }
    }
    let orthogonality_eta = informative(2.0 * eta_q + eta_q * eta_q)
        .map(|eta| (eta, "a-priori"))
        .or_else(|| informative(2.0 * eta_qt + eta_qt * eta_qt).map(|eta| (eta, "probabilistic")));
    coverage.record(
        T::PRECISION,
        Site::SymmetricOrthogonality,
        orthogonality_eta.is_some(),
        counts,
        eps,
    );
    if let Some((eta_o, tag)) = orthogonality_eta {
        let orthogonality = eta_o + gamma(n as f64, f64::EPSILON);
        for (a, u) in vectors.iter().enumerate() {
            for (b, w) in vectors.iter().enumerate() {
                let dot: f64 = u.iter().zip(w).map(|(x, y)| x * y).sum();
                let expected = if a == b { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() <= orthogonality,
                    "[{tag} {sweeps}] v{a}·v{b} = {dot}, expected {expected}"
                );
            }
        }
    }
    (lambdas, radius, sweeps)
}

/// Every computed eigenvalue matches `spectrum` (ascending) within its
/// a-posteriori radius, and within the a-priori backward bound where that is
/// informative, plus the rounding of the `f64` matrix into `T`.
pub(super) fn assert_spectrum<T: Format>(
    coverage: &mut Coverage,
    values: &[f64],
    spectrum: &[f64],
) {
    let n = spectrum.len();
    let (computed, radius, sweeps) = assert_backward_stable::<T>(coverage, values, n);
    let rounding = epsilon::<T>() / 2.0 * frobenius(values);
    let a_priori = backward_bound::<T>(values, n, sweeps);
    for (value, expected) in computed.iter().zip(spectrum) {
        assert!(
            (value - expected).abs() <= radius + rounding,
            "{value} vs {expected}, certified {:e}",
            radius + rounding
        );
        if let Some((bound, tag)) = a_priori {
            assert!(
                (value - expected).abs() <= bound + rounding,
                "[{tag} {sweeps}] {value} vs {expected}, bound {:e}",
                bound + rounding
            );
        }
    }
}
