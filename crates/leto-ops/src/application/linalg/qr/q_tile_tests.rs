//! Independent scalar column-order oracle for the cache-tiled Q path.

use super::QrDecomposition;
use crate::domain::real::RealScalar;
use eunomia::{Bf16, F16};

fn column_reference<T: RealScalar>(qr: &QrDecomposition<T>) -> Vec<T> {
    let (m, n) = qr.shape();
    let mut q = vec![T::ZERO; m * m];
    for i in 0..m {
        q[i * m + i] = T::ONE;
    }
    for k in (0..m.min(n)).rev() {
        let beta = qr.betas()[k];
        if beta == T::ZERO {
            continue;
        }
        for col in 0..m {
            let mut dot = qr.heads()[k].mul(q[k * m + col]);
            for r in (k + 1)..m {
                dot = dot.add(qr.packed()[r * n + k].mul(q[r * m + col]));
            }
            let scaled = beta.mul(dot);
            q[k * m + col] = q[k * m + col].sub(scaled.mul(qr.heads()[k]));
            for r in (k + 1)..m {
                q[r * m + col] = q[r * m + col].sub(scaled.mul(qr.packed()[r * n + k]));
            }
        }
    }
    q
}

fn check_tile_boundaries<T: RealScalar>(bits: impl Fn(T) -> u64) {
    // Exact dyadic inputs, a zero-beta reflector and signed zeros exercise
    // skipped reflection, multiple tiles and the final partial tile.
    for (m, n) in [(0, 0), (1, 0), (1, 1), (63, 5), (64, 5), (65, 5), (129, 7)] {
        let packed = (0..m * n)
            .map(|i| {
                T::from_f64(f64::from(u32::try_from(i % 17).expect("small modulus")) / 64.0 - 0.125)
            })
            .collect();
        let heads = (0..n)
            .map(|k| T::from_f64(if k % 2 == 0 { -0.0 } else { 0.5 }))
            .collect();
        let betas = (0..n)
            .map(|k| T::from_f64(if k == 2 { -0.0 } else { 0.25 }))
            .collect();
        let qr = QrDecomposition::from_raw_parts(packed, heads, betas, m, n);
        let expected = column_reference(&qr);
        let actual = qr.q();
        assert_eq!(actual.shape(), [m, m]);
        let actual = actual.as_slice().expect("Q is densely stored");
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(bits(a), bits(e), "Q at {m}x{n}, element {i}");
        }
    }
}

#[test]
fn q_tile_preserves_f32_and_f64_column_order() {
    check_tile_boundaries::<f32>(|x| u64::from(x.to_bits()));
    check_tile_boundaries::<f64>(f64::to_bits);
}

#[test]
fn q_tile_preserves_reduced_precision_column_order() {
    check_tile_boundaries::<F16>(|x| u64::from(x.to_bits()));
    check_tile_boundaries::<Bf16>(|x| u64::from(x.to_bits()));
}

#[path = "q_tile_qualification.rs"]
mod qualification;
