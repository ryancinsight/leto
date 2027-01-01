//! Native Q qualification. The expensive target
//! runs explicitly in release profile rather than in every debug run.

use super::QrDecomposition;
use leto::Array2;

fn target_factor(m: usize, n: usize) -> (Array2<f32>, QrDecomposition<f32>) {
    // Same near-diagonal matrix family and f32 target as Hephaestus's
    // 70x35 and 2048x129 full-Q contract.
    let a = Array2::from_shape_fn([m, n], |[row, col]| {
        if row == col {
            5.0_f32
        } else {
            0.01 / (1.0 + row.abs_diff(col) as f32)
        }
    });
    let qr = super::super::super::qr_decompose(&a.view()).expect("full-rank QR fixture");
    (a, qr)
}

fn check_qr(m: usize, n: usize, full_gram: bool) {
    let (a, qr) = target_factor(m, n);
    let q = qr.q();
    let r = qr.r();
    assert_eq!(q.shape(), [m, m]);
    assert_eq!(r.shape(), [m, n]);
    let a = a.as_slice().expect("dense input");
    let q = q.as_slice().expect("dense Q");
    let r = r.as_slice().expect("dense R");
    assert!(q.iter().all(|x| x.is_finite()), "{m}x{n}: nonfinite Q");
    assert!(r.iter().all(|x| x.is_finite()), "{m}x{n}: nonfinite R");
    // A well-conditioned near-diagonal fixture; the conservative O(n*eps)
    // budget allows rounding from both factorization and Q formation.
    let tol = 64.0 * n as f64 * f64::from(f32::EPSILON);
    let mut reconstruction_sq = 0.0_f64;
    let mut input_sq = 0.0_f64;
    for row in 0..m {
        for col in 0..n {
            let mut actual = 0.0_f64;
            for k in 0..=col {
                actual += f64::from(q[row * m + k]) * f64::from(r[k * n + col]);
            }
            let expected = f64::from(a[row * n + col]);
            reconstruction_sq += (actual - expected).powi(2);
            input_sq += expected.powi(2);
        }
    }
    let reconstruction = (reconstruction_sq / input_sq).sqrt();
    assert!(
        reconstruction <= tol,
        "{m}x{n}: reconstruction {reconstruction}"
    );

    // Check every column norm; accumulate in f64 independent of Q's f32 path.
    let mut norms = vec![0.0_f64; m];
    for row in q.chunks_exact(m) {
        for (norm, &value) in norms.iter_mut().zip(row) {
            *norm += f64::from(value).powi(2);
        }
    }
    let norm_residual = norms
        .iter()
        .map(|x| (x - 1.0).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        norm_residual <= tol,
        "{m}x{n}: column norms {norm_residual}"
    );

    if full_gram {
        let mut max_residual = 0.0_f64;
        for i in 0..m {
            for j in 0..m {
                let mut dot = 0.0_f64;
                for row in q.chunks_exact(m) {
                    dot += f64::from(row[i]) * f64::from(row[j]);
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                max_residual = max_residual.max((dot - expected).abs());
            }
        }
        assert!(max_residual <= tol, "{m}x{n}: full Gram {max_residual}");
        println!("qr-q {m}x{n} full_gram_max={max_residual:e}");
    } else {
        // Three independent dense probes of (Q^T Q-I)x cover the large
        // target without redundantly materializing or computing m^3 Gram
        // products. This is a projected check, not a full Gram certificate.
        for phase in 0..3 {
            let x: Vec<f64> = (0..m)
                .map(|i| ((i * (17 + 2 * phase) + phase) % 31) as f64 / 15.0 - 1.0)
                .collect();
            let mut roundtrip = vec![0.0_f64; m];
            for row in q.chunks_exact(m) {
                let y: f64 = row.iter().zip(&x).map(|(&a, &b)| f64::from(a) * b).sum();
                for (value, &entry) in roundtrip.iter_mut().zip(row) {
                    *value += y * f64::from(entry);
                }
            }
            let error_sq: f64 = roundtrip
                .iter()
                .zip(&x)
                .map(|(&a, &b)| (a - b).powi(2))
                .sum();
            let x_sq: f64 = x.iter().map(|v| v.powi(2)).sum();
            let residual = (error_sq / x_sq).sqrt();
            assert!(
                residual <= tol,
                "{m}x{n}: projected Gram {phase}: {residual}"
            );
            println!("qr-q {m}x{n} projected_gram_{phase}={residual:e}");
        }
    }
    println!("qr-q {m}x{n} reconstruction={reconstruction:e} column_norm_max={norm_residual:e}");
}

#[test]
fn factored_q_reconstructs_and_is_orthogonal_at_tile_boundaries() {
    for (m, n) in [(63, 5), (64, 5), (65, 5), (70, 35), (129, 7)] {
        check_qr(m, n, true);
    }
}

#[test]
#[ignore = "run separately in release profile; full target Q and reconstruction"]
fn factored_q_large_target_reconstruction_and_projected_orthogonality() {
    check_qr(2048, 129, false);
}
