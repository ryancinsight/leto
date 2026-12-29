//! Fixed-storage Kabsch and Umeyama fits, using the same bidiagonal QR
//! iteration as the dynamic SVD. All pairs are (source, target).
use super::rotation::{givens, TransposedFactors};
use super::sweep::{qr_iterate, SweepWindows};
use crate::RealScalar;
use eunomia::RealField;
use leto::FixedMatrix;
use std::array::from_fn;

/// Least-squares map y = scale R x + translation.
#[derive(Clone, Copy, Debug)]
pub struct Alignment3<T> {
    /// Proper rotation acting on column vectors.
    pub rotation: FixedMatrix<T, 3, 3>,
    /// Translation in target coordinates.
    pub translation: [T; 3],
    /// Exactly one for a rigid fit.
    pub scale: T,
    /// Cross covariance rank relative to 3 ε σ_max. Below two the
    /// rotation is not determined uniquely, even for a rigid input.
    pub rank: usize,
}

/// Alignment input or numerical failure.
#[derive(Debug, thiserror::Error)]
pub enum AlignmentError {
    /// At least three corresponding pairs are required.
    #[error("expected at least three matching 3D point pairs")]
    Count,
    /// A coordinate or intermediate was non-finite.
    #[error("non-finite alignment data or result")]
    NonFinite,
    /// Positive similarity scale cannot be determined.
    #[error("undefined or non-positive similarity scale")]
    Scale,
    /// Iteration limit in the shared QR solver.
    #[error(transparent)]
    Svd(#[from] leto::LetoError),
}

/// Fit source to target. Rank-deficient inputs retain proper orthogonal
/// factors. Callers needing a determined pose should inspect the rank.
pub fn kabsch_rigid_arrays<T: RealScalar + RealField>(
    source: &[[T; 3]],
    target: &[[T; 3]],
) -> Result<Alignment3<T>, AlignmentError> {
    if source.len() != target.len() {
        return Err(AlignmentError::Count);
    }
    kabsch_rigid_by(source.len(), |i| (source[i], target[i]))
}

/// Indexed Kabsch for strided clouds or retained correspondences. The
/// accessor must return the same pair on both passes. No point copies
/// are retained and no scratch space scales with the number of points.
pub fn kabsch_rigid_by<T: RealScalar + RealField>(
    n: usize,
    pair: impl Fn(usize) -> ([T; 3], [T; 3]),
) -> Result<Alignment3<T>, AlignmentError> {
    fit::<T, false>(n, pair)
}

/// Fit a positive uniform scale, proper rotation and translation using
/// the reflection-corrected singular trace divided by source variance.
pub fn umeyama_similarity_arrays<T: RealScalar + RealField>(
    source: &[[T; 3]],
    target: &[[T; 3]],
) -> Result<Alignment3<T>, AlignmentError> {
    if source.len() != target.len() {
        return Err(AlignmentError::Count);
    }
    fit::<T, true>(source.len(), |i| (source[i], target[i]))
}

// Centre relative to the first point to reduce cancellation for large
// offsets. Divide out independent cloud scales before forming products.
pub(in crate::application::linalg) fn fit<T: RealScalar + RealField, const SIM: bool>(
    n: usize,
    pair: impl Fn(usize) -> ([T; 3], [T; 3]),
) -> Result<Alignment3<T>, AlignmentError> {
    if n < 3 {
        return Err(AlignmentError::Count);
    }
    let (x0, y0) = pair(0);
    if !x0.iter().chain(&y0).all(|v| v.is_finite()) {
        return Err(AlignmentError::NonFinite);
    }
    let mut sx = [T::ZERO; 3];
    let mut sy = sx;
    let mut mx = T::ZERO;
    let mut my = T::ZERO;
    let mut identical = x0 == y0;
    for i in 1..n {
        let (x, y) = pair(i);
        identical &= x == y;
        for j in 0..3 {
            let dx = x[j] - x0[j];
            let dy = y[j] - y0[j];
            sx[j] += dx;
            sy[j] += dy;
            if dx.abs() > mx {
                mx = dx.abs();
            }
            if dy.abs() > my {
                my = dy.abs();
            }
        }
    }
    if !sx.iter().chain(&sy).all(|v| v.is_finite()) {
        return Err(AlignmentError::NonFinite);
    }
    if mx == T::ZERO {
        mx = T::ONE;
    }
    if my == T::ZERO {
        my = T::ONE;
    }
    let inv = T::from_count_reciprocal(n);
    let dx = sx.map(|x| x * inv);
    let dy = sy.map(|y| y * inv);
    let mut h = [[T::ZERO; 3]; 3];
    let mut energy = T::ZERO;
    for i in 0..n {
        let (x, y) = pair(i);
        let a: [T; 3] = from_fn(|j| ((x[j] - x0[j]) - dx[j]) / mx);
        let b: [T; 3] = from_fn(|j| ((y[j] - y0[j]) - dy[j]) / my);
        for j in 0..3 {
            if SIM {
                energy += a[j] * a[j];
            }
            for (slot, &v) in h[j].iter_mut().zip(&b) {
                *slot += a[j] * v;
            }
        }
    }
    if !h.iter().flatten().all(|v| v.is_finite()) {
        return Err(AlignmentError::NonFinite);
    }
    let (mut r, trace, rank) = proper_factor(h)?;
    let mut scale = T::ONE;
    if SIM {
        if energy == T::ZERO || trace <= T::ZERO {
            return Err(AlignmentError::Scale);
        }
        scale = (trace / energy) * (my / mx);
        if scale <= T::ZERO || !scale.is_finite() {
            return Err(AlignmentError::Scale);
        }
    }
    if identical {
        r = identity();
        scale = T::ONE;
    }
    let translation = from_fn(|j| {
        let mut projected = T::ZERO;
        for k in 0..3 {
            projected += r[j][k] * (x0[k] + dx[k]);
        }
        (y0[j] + dy[j]) - scale * projected
    });
    if !translation.iter().all(|v| v.is_finite()) {
        return Err(AlignmentError::NonFinite);
    }
    Ok(Alignment3 {
        rotation: FixedMatrix::from_rows(r),
        translation,
        scale,
        rank,
    })
}

fn identity<T: RealScalar>() -> [[T; 3]; 3] {
    from_fn(|i| from_fn(|j| if i == j { T::ONE } else { T::ZERO }))
}

// Four plane rotations reduce H to upper bidiagonal form. Left and
// right factors start proper and only receive proper rotations, so the
// orientation information remains entirely in the signed diagonal.
fn proper_factor<T: RealScalar + RealField>(
    mut h: [[T; 3]; 3],
) -> Result<([[T; 3]; 3], T, usize), AlignmentError> {
    let mut ut = identity();
    let mut vt = identity();
    let mut factors = TransposedFactors::new(ut.as_flattened_mut(), 3, vt.as_flattened_mut(), 3);
    let window = SweepWindows::new().rotation;
    for k in 0..2 {
        for i in k + 1..3 {
            let (c, s, r) = givens(h[k][k], h[i][k], window);
            h[k][k] = r;
            h[i][k] = T::ZERO;
            let (top, bottom) = h.split_at_mut(i);
            for (a, b) in top[k].iter_mut().zip(&mut bottom[0]).skip(k + 1) {
                (*a, *b) = (c * *a + s * *b, c * *b - s * *a);
            }
            factors.rotate_left(k, i, c, s);
        }
        if k == 0 {
            let (c, s, r) = givens(h[0][1], h[0][2], window);
            h[0][1] = r;
            h[0][2] = T::ZERO;
            for row in &mut h[1..] {
                let (a, b) = (row[1], row[2]);
                row[1] = c * a + s * b;
                row[2] = c * b - s * a;
            }
            factors.rotate_right(1, 2, c, s);
        }
    }
    let mut d = [h[0][0], h[1][1], h[2][2]];
    let mut e = [h[0][1], h[1][2], T::ZERO];
    let counts = qr_iterate::<T, true>(&mut d, &mut e, 3, &mut factors)?;
    crate::application::linalg::transformation_counts::record_dbdsqr_counts(
        counts.sweeps,
        counts.chases,
    );
    let mut least = 0;
    let mut largest = T::ZERO;
    for i in 0..3 {
        if d[i].abs() < d[least].abs() {
            least = i;
        }
        if d[i].abs() > largest {
            largest = d[i].abs();
        }
    }
    let cutoff = T::from_count(3) * T::EPSILON * largest;
    let rank = d.iter().filter(|v| v.abs() > cutoff).count();
    let mut sign = d.map(|x| if x < T::ZERO { -T::ONE } else { T::ONE });
    // V diag(sign) Uᵀ is proper iff there are an even number of
    // sign flips. Sacrifice only the smallest singular value.
    if sign[0] * sign[1] * sign[2] < T::ZERO {
        sign[least] = -sign[least];
    }
    let trace = d[0] * sign[0] + d[1] * sign[1] + d[2] * sign[2];
    let rotation = from_fn(|i| {
        from_fn(|j| {
            let mut value = T::ZERO;
            for k in 0..3 {
                value += vt[k][i] * sign[k] * ut[k][j];
            }
            value
        })
    });
    Ok((rotation, trace, rank))
}
