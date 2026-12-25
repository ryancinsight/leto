//! LU unit tests: blocked-vs-unblocked agreement and the spill gate.

use super::decompose::lu_uses_blocked_path;
use super::eliminate::{lu_eliminate_blocked, lu_eliminate_range, lu_eliminate_step};
use crate::domain::real::RealScalar;
use crate::infrastructure::cache::CacheGeometry;
use eunomia::{Bf16, F16};
use leto::{Array1, Array2, Storage};

fn diagonally_dominant(n: usize) -> Vec<f64> {
    let mut data = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            data[i * n + j] = ((i * 7 + j * 13) % 17) as f64 * 0.01 - 0.08;
        }
        data[i * n + i] += n as f64;
    }
    data
}

fn eliminate_unblocked(a: &mut [f64], n: usize, pivots: &mut [usize], sign: &mut i8) {
    for k in 0..n {
        lu_eliminate_step(a, n, k, n, pivots, sign).expect("fixture is nonsingular");
    }
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f64, f64::max)
}

#[test]
fn blocked_path_matches_unblocked_within_rounding() {
    // n = 100: a full 64-wide panel, a partial panel, and two GEMM
    // trailing updates. Same pivot sequence, factors within ~n·ε.
    let n = 100usize;
    let data = diagonally_dominant(n);
    let mut blocked = data.clone();
    let mut blocked_pivots: Vec<usize> = (0..n).collect();
    let mut blocked_sign = 1i8;
    lu_eliminate_blocked(&mut blocked, n, &mut blocked_pivots, &mut blocked_sign)
        .expect("fixture is nonsingular");
    let mut plain = data.clone();
    let mut plain_pivots: Vec<usize> = (0..n).collect();
    let mut plain_sign = 1i8;
    eliminate_unblocked(&mut plain, n, &mut plain_pivots, &mut plain_sign);
    assert_eq!(blocked_pivots, plain_pivots);
    assert_eq!(blocked_sign, plain_sign);
    let err = max_abs_diff(&blocked, &plain);
    assert!(err < 1e-9, "blocked-vs-unblocked max factor diff {err}");
}

#[test]
fn blocked_path_matches_unblocked_for_reduced_width_scalar() {
    // Same n = 100 shape in f32: ~n·ε₃₂ rounding over O(n) entries.
    let n = 100usize;
    let data: Vec<f32> = diagonally_dominant(n).iter().map(|&v| v as f32).collect();
    let mut blocked = data.clone();
    let mut blocked_pivots: Vec<usize> = (0..n).collect();
    let mut blocked_sign = 1i8;
    lu_eliminate_blocked(&mut blocked, n, &mut blocked_pivots, &mut blocked_sign)
        .expect("fixture is nonsingular");
    let mut plain = data.clone();
    let mut plain_pivots: Vec<usize> = (0..n).collect();
    let mut plain_sign = 1i8;
    for k in 0..n {
        lu_eliminate_step(&mut plain, n, k, n, &mut plain_pivots, &mut plain_sign)
            .expect("fixture is nonsingular");
    }
    assert_eq!(blocked_pivots, plain_pivots);
    assert_eq!(blocked_sign, plain_sign);
    let err: f32 = blocked
        .iter()
        .zip(&plain)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(err < 1e-2, "blocked-vs-unblocked max factor diff {err}");
}

#[test]
fn sub_panel_orders_are_bitwise_identical_to_unblocked() {
    // At most one panel and no trailing update: the blocked kernel runs
    // the same step sequence as unblocked elimination, so the factors,
    // pivots, and sign agree bit for bit.
    for n in [1usize, 2, 63, 64] {
        let data = diagonally_dominant(n);
        let mut blocked = data.clone();
        let mut blocked_pivots: Vec<usize> = (0..n).collect();
        let mut blocked_sign = 1i8;
        lu_eliminate_blocked(&mut blocked, n, &mut blocked_pivots, &mut blocked_sign)
            .expect("fixture is nonsingular");
        let mut plain = data.clone();
        let mut plain_pivots: Vec<usize> = (0..n).collect();
        let mut plain_sign = 1i8;
        eliminate_unblocked(&mut plain, n, &mut plain_pivots, &mut plain_sign);
        assert_eq!(blocked, plain, "factors differ at n = {n}");
        assert_eq!(blocked_pivots, plain_pivots, "pivots differ at n = {n}");
        assert_eq!(blocked_sign, plain_sign, "sign differs at n = {n}");
    }
}

/// Pseudorandom entries of magnitude up to one, of which `zeros` in 8 are zero.
/// No diagonal is favored, so most columns exchange rows.
fn scattered(n: usize, zeros: u64) -> Vec<f64> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    (0..n * n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if state % 8 < zeros {
                0.0
            } else {
                (state >> 12) as f64 / (1_u64 << 51) as f64 - 1.0
            }
        })
        .collect()
}

/// Grouped elimination against the one-step reference: equal factors, pivots
/// and sign, or the same singular column.
fn assert_grouped_equals_single<T: RealScalar + core::fmt::Debug>() {
    // Orders around the single-step limit and around whole and partial groups.
    for n in [1usize, 32, 33, 40, 47, 65] {
        for zeros in [0, 6] {
            let data: Vec<T> = scattered(n, zeros).into_iter().map(T::from_f64).collect();
            let mut grouped = data.clone();
            let mut grouped_pivots: Vec<usize> = (0..n).collect();
            let mut grouped_sign = 1i8;
            let grouped_result = lu_eliminate_range(
                &mut grouped,
                n,
                0..n,
                n,
                &mut grouped_pivots,
                &mut grouped_sign,
            );
            let mut single = data;
            let mut single_pivots: Vec<usize> = (0..n).collect();
            let mut single_sign = 1i8;
            let single_result = (0..n).try_for_each(|k| {
                lu_eliminate_step(&mut single, n, k, n, &mut single_pivots, &mut single_sign)
            });
            assert_eq!(
                format!("{grouped_result:?}"),
                format!("{single_result:?}"),
                "n = {n}, zeros = {zeros}"
            );
            assert_eq!(grouped_pivots, single_pivots, "n = {n}, zeros = {zeros}");
            assert_eq!(grouped_sign, single_sign, "n = {n}, zeros = {zeros}");
            if grouped_result.is_ok() {
                assert_eq!(grouped, single, "n = {n}, zeros = {zeros}");
            }
        }
    }
}

#[test]
fn grouped_steps_equal_single_steps() {
    assert_grouped_equals_single::<f64>();
    assert_grouped_equals_single::<f32>();
    assert_grouped_equals_single::<F16>();
    assert_grouped_equals_single::<Bf16>();
}

#[test]
fn partial_second_panel_matches_unblocked() {
    // n = 65: full panel, a 1×1 GEMM update, then a 1-wide panel.
    let n = 65usize;
    let data = diagonally_dominant(n);
    let mut blocked = data.clone();
    let mut blocked_pivots: Vec<usize> = (0..n).collect();
    let mut blocked_sign = 1i8;
    lu_eliminate_blocked(&mut blocked, n, &mut blocked_pivots, &mut blocked_sign)
        .expect("fixture is nonsingular");
    let mut plain = data.clone();
    let mut plain_pivots: Vec<usize> = (0..n).collect();
    let mut plain_sign = 1i8;
    eliminate_unblocked(&mut plain, n, &mut plain_pivots, &mut plain_sign);
    assert_eq!(blocked_pivots, plain_pivots);
    assert_eq!(blocked_sign, plain_sign);
    let err = max_abs_diff(&blocked, &plain);
    assert!(err < 1e-9, "blocked-vs-unblocked max factor diff {err}");
}

#[test]
fn blocked_path_rejects_singular_like_unblocked() {
    // Row 2 = 2 × row 1: rank deficient; both paths report the zero
    // pivot column with the same reason.
    let mut blocked = vec![1.0f64, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 0.0, 1.0];
    let mut pivots: Vec<usize> = (0..3).collect();
    let mut sign = 1i8;
    let blocked_err = lu_eliminate_blocked(&mut blocked, 3, &mut pivots, &mut sign)
        .expect_err("singular matrix must fail");
    assert!(
        format!("{blocked_err:?}").contains("singular"),
        "unexpected error: {blocked_err:?}"
    );
    let mut plain = vec![1.0f64, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 0.0, 1.0];
    let mut pivots: Vec<usize> = (0..3).collect();
    let mut sign = 1i8;
    let plain_err = (0..3)
        .try_for_each(|k| lu_eliminate_step(&mut plain, 3, k, 3, &mut pivots, &mut sign))
        .expect_err("singular matrix must fail");
    assert!(
        format!("{plain_err:?}").contains("singular"),
        "unexpected error: {plain_err:?}"
    );
}

#[test]
fn gate_pins_the_spill_boundary() {
    // Against the 8 MiB fallback LLC: exactly 8 MiB stays unblocked
    // (the gate is `>`, not `>=`), one element over routes blocked.
    let fallback = CacheGeometry::fallback();
    assert!(!lu_uses_blocked_path(fallback, 1024, 8));
    assert!(lu_uses_blocked_path(fallback, 1025, 8));
    assert!(!lu_uses_blocked_path(fallback, 1448, 4));
    assert!(lu_uses_blocked_path(fallback, 1449, 4));
    assert!(!lu_uses_blocked_path(fallback, 0, 8));
    // Saturating arithmetic: absurd sizes route blocked, never wrap.
    assert!(lu_uses_blocked_path(fallback, usize::MAX, 8));
}

// ---------------------------------------------------------------------------
// leto #592: the growth-factor safeguard. Wilkinson's matrix is partial
// pivoting's growth adversary — growth factor 2^(n−1) — while staying well
// conditioned (cond∞ ≈ n), so the default solve used to report success
// with componentwise backward error 0.34 at n = 64 and 0.86 at n = 100
// (fail-first run of the backward-error test below against the pre-fix
// code, 2026-12-25: "n = 64: backward error 3.35e-1"). The safeguard
// re-factors such inputs with complete pivoting inside the factorization;
// these tests pin the safeguarded behavior and the no-op behavior on
// ordinary inputs.
// ---------------------------------------------------------------------------

/// Wilkinson's growth matrix (the gemmstone battery's `wilkinson_growth`):
/// ones on the diagonal, −1 below it, ones in the last column.
fn wilkinson_growth(n: usize) -> Vec<f64> {
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        a[i * n + i] = 1.0;
        for j in 0..i {
            a[i * n + j] = -1.0;
        }
        a[i * n + (n - 1)] = 1.0;
    }
    a
}

/// The battery's known solution: `x = linspace(−1, 1, n)`.
fn linspace_pm1(n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| -1.0 + 2.0 * k as f64 / (n - 1) as f64)
        .collect()
}

fn matvec(a: &[f64], x: &[f64]) -> Vec<f64> {
    let n = x.len();
    (0..n)
        .map(|i| (0..n).map(|j| a[i * n + j] * x[j]).sum())
        .collect()
}

/// Skeel's componentwise backward error of `x` for `A · x = b`:
/// `max_i |b − A·x|_i / (|A|·|x| + |b|)_i`.
fn componentwise_backward_error(a: &[f64], x: &[f64], b: &[f64]) -> f64 {
    let n = x.len();
    let ax = matvec(a, x);
    let mut eta = 0.0f64;
    for i in 0..n {
        let denom: f64 = (0..n).map(|j| a[i * n + j].abs() * x[j].abs()).sum::<f64>() + b[i].abs();
        if denom > 0.0 {
            eta = eta.max((b[i] - ax[i]).abs() / denom);
        }
    }
    eta
}

#[test]
fn wilkinson_growth_solve_is_backward_stable_at_64_and_100() {
    // Regression (leto #592): pre-fix, both entry points reported success
    // with backward error 0.34 (n = 64) / 0.86 (n = 100) on this
    // well-conditioned family. The complete-pivoting route measures
    // ≤ 2e-16 on the same systems, so 1e-12 leaves ample headroom.
    for n in [64usize, 100] {
        let a = wilkinson_growth(n);
        let b = matvec(&a, &linspace_pm1(n));
        let matrix = Array2::from_shape_vec([n, n], a.clone()).expect("square fixture");
        let rhs = Array1::from_shape_vec([n], b.clone()).expect("rhs fixture");

        let x = super::solve(&matrix.view(), &rhs.view()).expect("Wilkinson matrix is nonsingular");
        let eta = componentwise_backward_error(&a, x.storage().as_slice(), &b);
        assert!(
            eta <= 1e-12,
            "n = {n}: one-call solve backward error {eta:e} exceeds 1e-12"
        );

        let lu = super::lu_decompose(&matrix.view()).expect("fixture is nonsingular");
        let x = lu.solve(&rhs.view()).expect("fixture is nonsingular");
        let eta = componentwise_backward_error(&a, x.storage().as_slice(), &b);
        assert!(
            eta <= 1e-12,
            "n = {n}: decomposition solve backward error {eta:e} exceeds 1e-12"
        );
    }
}

#[test]
fn wilkinson_growth_engages_the_complete_pivoting_safeguard() {
    let n = 64usize;
    let a = wilkinson_growth(n);
    let matrix = Array2::from_shape_vec([n, n], a.clone()).expect("square fixture");
    let lu = super::lu_decompose(&matrix.view()).expect("fixture is nonsingular");

    let col_pivots = lu
        .col_pivots()
        .expect("growth 2^63 must engage the safeguard");
    // The returned factorization is the complete-pivoting one: its own
    // growth is O(n) on this family, not 2^(n−1).
    assert!(
        lu.growth_factor() < 100.0,
        "safeguarded growth factor {}",
        lu.growth_factor()
    );

    // Defining identity with both permutations: P·A·Q = L·U.
    let f = lu.factors().storage().as_slice();
    let pivots = lu.pivots();
    let mut max_err = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let mut lu_ij = 0.0f64;
            for k in 0..=i.min(j) {
                let l = if k < i { f[i * n + k] } else { 1.0 };
                lu_ij += l * f[k * n + j];
            }
            max_err = max_err.max((lu_ij - a[pivots[i] * n + col_pivots[j]]).abs());
        }
    }
    assert!(
        max_err < 1e-9,
        "P·A·Q = L·U reconstruction error {max_err:e}"
    );

    // det and inv ride the same safeguarded factors: det agrees with the
    // crate's rank-revealing complete-pivoting factorization, and
    // A · A⁻¹ = I to working precision.
    let reference = crate::application::linalg::full_piv_lu::full_piv_lu(&matrix.view())
        .expect("fixture is nonsingular");
    let (det, expected) = (lu.det(), reference.det());
    assert!(
        (det - expected).abs() <= 1e-9 * expected.abs().max(1.0),
        "det {det} vs full-pivoting det {expected}"
    );
    let inverse = lu.inv().expect("fixture is nonsingular");
    let inverse = inverse.storage().as_slice();
    let mut max_err = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let mut entry = 0.0f64;
            for k in 0..n {
                entry += a[i * n + k] * inverse[k * n + j];
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((entry - expected).abs());
        }
    }
    assert!(max_err < 1e-9, "A·inv(A) error {max_err:e}");
}

#[test]
fn wilkinson_growth_owned_entry_point_is_safeguarded_too() {
    let n = 64usize;
    let a = wilkinson_growth(n);
    let b = matvec(&a, &linspace_pm1(n));
    let matrix = Array2::from_shape_vec([n, n], a.clone()).expect("square fixture");
    let rhs = Array1::from_shape_vec([n], b.clone()).expect("rhs fixture");
    let lu = super::lu_decompose_owned(matrix).expect("fixture is nonsingular");
    assert!(
        lu.col_pivots().is_some(),
        "the owned entry point must engage the safeguard identically"
    );
    let x = lu.solve(&rhs.view()).expect("fixture is nonsingular");
    let eta = componentwise_backward_error(&a, x.storage().as_slice(), &b);
    assert!(
        eta <= 1e-12,
        "owned solve backward error {eta:e} exceeds 1e-12"
    );
}

#[test]
fn safeguard_leaves_ordinary_factorizations_bitwise_untouched() {
    // Growth on ordinary inputs is orders of magnitude under the safeguard
    // limit (measured: diagonally dominant = 1.0; scattered ≤ 9 at these
    // sizes), so the decomposition must be exactly the partial-pivoting
    // one: factors and pivots bit-identical to raw elimination, no column
    // permutation, and a small reported growth factor.
    for n in [33usize, 65, 100] {
        let data = diagonally_dominant(n);
        let matrix = Array2::from_shape_vec([n, n], data.clone()).expect("square fixture");
        let lu = super::lu_decompose(&matrix.view()).expect("fixture is nonsingular");
        assert!(
            lu.col_pivots().is_none(),
            "n = {n}: safeguard must not engage on ordinary inputs"
        );
        assert!(
            lu.growth_factor() < 10.0,
            "n = {n}: growth {}",
            lu.growth_factor()
        );
        let mut raw = data;
        let mut pivots: Vec<usize> = (0..n).collect();
        let mut sign = 1i8;
        lu_eliminate_range(&mut raw, n, 0..n, n, &mut pivots, &mut sign)
            .expect("fixture is nonsingular");
        assert_eq!(lu.factors().storage().as_slice(), raw.as_slice());
        assert_eq!(lu.pivots(), pivots.as_slice());
    }
}
