//! Closed-form 3-D rigid (Kabsch) and similarity (Umeyama) point-set alignment
//! built on [`svd_decompose`](crate::application::linalg::svd_decompose).

use crate::application::linalg::svd_decompose;
use crate::domain::real::RealScalar;
use eunomia::RealField;
use leto::{Array2, FixedMatrix, LetoError, Result, Vector3};

/// 3-D rigid transform `dst ≈ rotation * src + translation` with `rotation ∈ SO(3)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidTransform3<T: RealField> {
    /// Proper orthonormal rotation matrix (`det = +1`).
    pub rotation: FixedMatrix<T, 3, 3>,
    /// Translation vector.
    pub translation: Vector3<T>,
}

/// 3-D similarity transform `dst ≈ scale * rotation * src + translation` with `rotation ∈ SO(3)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarityTransform3<T: RealField> {
    /// Positive isotropic scale factor.
    pub scale: T,
    /// Proper orthonormal rotation matrix (`det = +1`).
    pub rotation: FixedMatrix<T, 3, 3>,
    /// Translation vector.
    pub translation: Vector3<T>,
}

#[inline]
fn mat3_identity<T: RealField>() -> FixedMatrix<T, 3, 3> {
    let (z, o) = (T::ZERO, T::ONE);
    FixedMatrix::from_rows([[o, z, z], [z, o, z], [z, z, o]])
}

fn validate_point_sets<T: RealScalar + RealField>(
    src: &[Vector3<T>],
    dst: &[Vector3<T>],
) -> Result<()> {
    if src.len() != dst.len() {
        return Err(LetoError::ShapeMismatch {
            lhs: vec![src.len(), 3],
            rhs: vec![dst.len(), 3],
        });
    }
    if src.len() < 3 {
        return Err(LetoError::StorageError {
            reason: format!(
                "rigid/similarity alignment requires at least 3 correspondences, got {}",
                src.len()
            ),
        });
    }
    if src
        .iter()
        .chain(dst.iter())
        .any(|p| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
    {
        return Err(LetoError::StorageError {
            reason: "point-set alignment input contains a non-finite coordinate".to_string(),
        });
    }
    Ok(())
}

struct AlignmentCore<T: RealField> {
    rotation: FixedMatrix<T, 3, 3>,
    mu_s: Vector3<T>,
    mu_d: Vector3<T>,
    trace_ds: T,
    var_s: T,
}

fn compute_alignment_core<T: RealScalar + RealField>(
    src: &[Vector3<T>],
    dst: &[Vector3<T>],
) -> Result<AlignmentCore<T>> {
    let n = T::from_f64(src.len() as f64);
    let inv_n = T::ONE / n;
    let zero_v = Vector3::new(T::ZERO, T::ZERO, T::ZERO);
    let mu_s = src.iter().fold(zero_v, |acc, &p| acc + p) * inv_n;
    let mu_d = dst.iter().fold(zero_v, |acc, &p| acc + p) * inv_n;

    let mut cov = [T::ZERO; 9];
    let mut var_s = T::ZERO;
    for (&s, &d) in src.iter().zip(dst.iter()) {
        let ps = s - mu_s;
        let pd = d - mu_d;
        var_s += ps.norm_squared();
        let outer = [
            pd.x * ps.x,
            pd.x * ps.y,
            pd.x * ps.z,
            pd.y * ps.x,
            pd.y * ps.y,
            pd.y * ps.z,
            pd.z * ps.x,
            pd.z * ps.y,
            pd.z * ps.z,
        ];
        for (slot, val) in cov.iter_mut().zip(outer) {
            *slot += val;
        }
    }
    let h = Array2::from_shape_vec([3, 3], cov.to_vec())?;
    let svd = svd_decompose(&h.view())?;
    let u = FixedMatrix::<T, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| svd.left_singular_vectors[[r, c]])
    }));
    let v = FixedMatrix::<T, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| svd.right_singular_vectors[[r, c]])
    }));
    let vt = v.transpose();
    let sign = if (u * vt).determinant() < T::ZERO {
        -T::ONE
    } else {
        T::ONE
    };
    let s_mat = FixedMatrix::from_rows([
        [T::ONE, T::ZERO, T::ZERO],
        [T::ZERO, T::ONE, T::ZERO],
        [T::ZERO, T::ZERO, sign],
    ]);
    let r = u * s_mat * vt;
    let trace_ds = svd.singular_values[0] + svd.singular_values[1] + sign * svd.singular_values[2];
    Ok(AlignmentCore {
        rotation: r,
        mu_s,
        mu_d,
        trace_ds,
        var_s,
    })
}

/// Optimal 3-D rigid transform (`det R = +1`) minimizing `Σ ‖R sᵢ + t - dᵢ‖²`
/// via Kabsch SVD.
///
/// Identical finite point sets return `(I, 0)` directly.
///
/// # Errors
/// Returns [`LetoError`] if `src.len() != dst.len()`, `src.len() < 3`, any
/// coordinate is non-finite, or SVD fails.
pub fn kabsch_rigid<T: RealScalar + RealField>(
    src: &[Vector3<T>],
    dst: &[Vector3<T>],
) -> Result<RigidTransform3<T>> {
    validate_point_sets(src, dst)?;
    if src == dst {
        return Ok(RigidTransform3 {
            rotation: mat3_identity(),
            translation: Vector3::new(T::ZERO, T::ZERO, T::ZERO),
        });
    }
    let core = compute_alignment_core(src, dst)?;
    let translation = core.mu_d - core.rotation * core.mu_s;
    Ok(RigidTransform3 {
        rotation: core.rotation,
        translation,
    })
}

/// Optimal 3-D similarity transform (`det R = +1`, `s > 0`) minimizing
/// `Σ ‖s R sᵢ + t - dᵢ‖²` via Umeyama's closed-form SVD method.
///
/// Identical finite point sets return `(1, I, 0)` directly.
///
/// # Errors
/// Returns [`LetoError`] if `src.len() != dst.len()`, `src.len() < 3`, any
/// coordinate is non-finite, `src` variance collapses to zero, or SVD fails.
pub fn umeyama_similarity<T: RealScalar + RealField>(
    src: &[Vector3<T>],
    dst: &[Vector3<T>],
) -> Result<SimilarityTransform3<T>> {
    validate_point_sets(src, dst)?;
    if src == dst {
        return Ok(SimilarityTransform3 {
            scale: T::ONE,
            rotation: mat3_identity(),
            translation: Vector3::new(T::ZERO, T::ZERO, T::ZERO),
        });
    }
    let core = compute_alignment_core(src, dst)?;
    if core.var_s <= T::EPSILON {
        return Err(LetoError::StorageError {
            reason: "source point set is degenerate (zero variance)".to_string(),
        });
    }
    let scale = core.trace_ds / core.var_s;
    if !scale.is_finite() || scale <= T::ZERO {
        return Err(LetoError::StorageError {
            reason: "computed similarity scale is non-positive or non-finite".to_string(),
        });
    }
    let translation = core.mu_d - core.rotation * (core.mu_s * scale);
    Ok(SimilarityTransform3 {
        scale,
        rotation: core.rotation,
        translation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use leto::so3_exp;

    #[test]
    fn kabsch_and_umeyama_exact_f64_and_f32() {
        let r_gt = so3_exp(Vector3::new(0.25_f64, -0.4, 0.3));
        let t_gt = Vector3::new(1.5, -2.0, 0.75);
        let s_gt = 2.5_f64;
        let src = [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1.0, 0.2, -0.3),
            Vector3::new(-0.5, 1.3, 0.4),
            Vector3::new(0.2, -0.8, 1.1),
        ];
        let dst_r: Vec<_> = src.iter().map(|&p| r_gt * p + t_gt).collect();
        let est_r = kabsch_rigid(&src, &dst_r).expect("kabsch f64");
        assert!((est_r.rotation.determinant() - 1.0).abs() < 1e-12);
        assert!((est_r.translation - t_gt).norm() < 1e-12);
        for (&s, &d) in src.iter().zip(&dst_r) {
            assert!((est_r.rotation * s + est_r.translation - d).norm() < 1e-12);
        }

        let dst_s: Vec<_> = src.iter().map(|&p| r_gt * (p * s_gt) + t_gt).collect();
        let est_s = umeyama_similarity(&src, &dst_s).expect("umeyama f64");
        assert!((est_s.scale - s_gt).abs() < 1e-12);
        assert!((est_s.rotation.determinant() - 1.0).abs() < 1e-12);
        for (&s, &d) in src.iter().zip(&dst_s) {
            assert!((est_s.rotation * (s * est_s.scale) + est_s.translation - d).norm() < 1e-12);
        }

        // Identical fast path
        let id = kabsch_rigid(&src, &src).expect("identical");
        assert!((id.rotation.trace() - 3.0).abs() < 1e-15);
        assert!(id.translation.norm() < 1e-15);

        // Reflection guard keeps det(R) = +1
        let refl: Vec<_> = src.iter().map(|p| Vector3::new(p.x, p.y, -p.z)).collect();
        let est_refl = kabsch_rigid(&src, &refl).expect("reflection");
        assert!((est_refl.rotation.determinant() - 1.0).abs() < 1e-12);

        // f32 monomorphization
        let r32 = so3_exp(Vector3::new(0.1_f32, -0.2_f32, 0.3_f32));
        let t32 = Vector3::new(1.0_f32, 2.0_f32, -1.0_f32);
        let src32 = [
            Vector3::new(0.0_f32, 0.0, 0.0),
            Vector3::new(1.0_f32, 0.0, 0.0),
            Vector3::new(0.0_f32, 1.0, 0.0),
            Vector3::new(0.0_f32, 0.0, 1.0),
        ];
        let dst32: Vec<_> = src32.iter().map(|&p| r32 * p + t32).collect();
        let est32 = kabsch_rigid(&src32, &dst32).expect("kabsch f32");
        assert!((est32.rotation.determinant() - 1.0_f32).abs() < 1e-5_f32);
        assert!((est32.translation - t32).norm() < 1e-5_f32);
    }

    #[test]
    fn alignment_rejects_invalid_inputs() {
        let p = [Vector3::new(0.0_f64, 0.0, 0.0); 2];
        assert!(kabsch_rigid(&p, &p).is_err());
        let a = [Vector3::new(0.0_f64, 0.0, 0.0); 3];
        let b = [Vector3::new(1.0_f64, 0.0, 0.0); 3];
        assert!(umeyama_similarity(&a, &b).is_err());
        let mut nan = a;
        nan[0].x = f64::NAN;
        assert!(kabsch_rigid(&nan, &b).is_err());
    }
}
