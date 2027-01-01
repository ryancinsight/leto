//! Independent algebraic checks. No reflector replay or production matmul.
use leto::Array2;
use leto_ops::{qr_decompose, QrDecomposition};

fn check(a: &[f64], q: &[f64], r: &[f64], m: usize, n: usize, tolerance: f64) {
    assert_eq!((a.len(), q.len(), r.len()), (m * n, m * m, m * n));
    let mut residual = 0.0;
    let mut norm = 0.0;
    let mut gram = 0.0;
    for i in 0..m {
        for j in 0..n {
            let actual: f64 = (0..m).map(|k| q[i * m + k] * r[k * n + j]).sum();
            let value = a[i * n + j];
            residual += (actual - value).powi(2);
            norm += value * value;
            if i > j {
                assert_eq!(r[i * n + j], 0.0);
            }
        }
        for j in 0..m {
            let dot: f64 = (0..m).map(|k| q[k * m + i] * q[k * m + j]).sum();
            gram += (dot - f64::from(i == j)).powi(2);
        }
    }
    let relative = (residual / norm).sqrt();
    let defect = (gram / m as f64).sqrt();
    eprintln!("{m}x{n} reconstruction={relative:e} orthogonality={defect:e}");
    assert!(relative <= tolerance && defect <= tolerance);
}

#[test]
fn reconstruct_and_check_all_columns() {
    for (m, n) in [
        (1, 1),
        (7, 7),
        (8, 5),
        (9, 5),
        (31, 9),
        (63, 5),
        (64, 5),
        (65, 5),
        (70, 35),
        (127, 17),
        (128, 32),
        (129, 33),
        (257, 11),
    ] {
        // Dense signed input with a strictly diagonally dominant leading block.
        let a: Vec<_> = (0..m * n)
            .map(|i| {
                let (row, col) = (i / n, i % n);
                let x = (row * 13 + col * 31 + row * col * 7) % 101;
                f64::from(row == col) * 4.0 + (x as f64 - 50.0) / 1024.0
            })
            .collect();
        let matrix = Array2::from_vec([m, n], a.clone()).expect("shape");
        let qr = qr_decompose(&matrix.view()).expect("full rank");
        let q = qr.q();
        let r = qr.r();
        assert_eq!(q.shape(), [m, m]);
        check(
            &a,
            q.as_slice().expect("q"),
            r.as_slice().expect("r"),
            m,
            n,
            64.0 * f64::EPSILON,
        );
        let matrix =
            Array2::from_vec([m, n], a.iter().map(|&x| x as f32).collect()).expect("shape");
        let qr = qr_decompose(&matrix.view()).expect("full rank");
        let widen = |x: Array2<f32>| {
            x.as_slice()
                .expect("dense")
                .iter()
                .copied()
                .map(f64::from)
                .collect::<Vec<_>>()
        };
        check(
            &a,
            &widen(qr.q()),
            &widen(qr.r()),
            m,
            n,
            64.0 * f64::from(f32::EPSILON),
        );
    }
}

#[test]
fn empty_and_inactive_reflectors_leave_identity_bits() {
    for (m, n) in [(0, 0), (5, 0), (129, 2)] {
        let qr = QrDecomposition::from_raw_parts(
            vec![f32::NAN; m * n],
            vec![f32::NAN; n],
            vec![-0.0; n],
            m,
            n,
        );
        let q = qr.q();
        assert_eq!(q.shape(), [m, m]);
        for (i, &x) in q.as_slice().expect("dense").iter().enumerate() {
            assert_eq!(x.to_bits(), f32::from(i / m == i % m).to_bits());
        }
    }
}
