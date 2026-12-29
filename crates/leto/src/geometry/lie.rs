//! Active rotations and rigid motions acting on column vectors.
//! Angles are radians, twists are angular first, translation second.
use super::{Isometry3, Quaternion, RotationBasisError, UnitQuaternion, Vector3};
use crate::FixedMatrix;
use eunomia::RealField;

fn rotation<T: RealField>(w: Vector3<T>, theta: T) -> (Quaternion<T>, T) {
    let half = T::from_f64(0.5);
    let a = theta * half;
    let factor = if theta == T::ZERO {
        half
    } else {
        a.sin() / theta
    };
    let [x, y, z] = (w * factor).into_array();
    (Quaternion::new(a.cos(), x, y, z), factor)
}

/// Exponential of a finite rotation vector, with the zero-angle limit.
pub fn so3_exp<T: RealField>(w: Vector3<T>) -> FixedMatrix<T, 3, 3> {
    rotation(w, w.norm()).0.to_rotation_matrix3()
}

// Pick the principal hemisphere. At a half-turn q and -q are the same
// rotation, so make the largest axis component positive (x wins ties).
#[inline]
fn principal<T: RealField>(mut q: Quaternion<T>) -> (Vector3<T>, T, T) {
    if q.w == T::ZERO {
        let mut pivot = q.x;
        for x in [q.y, q.z] {
            if x.abs() > pivot.abs() {
                pivot = x;
            }
        }
        if pivot < T::ZERO {
            q = -q;
        }
    } else if q.w < T::ZERO {
        q = -q;
    }
    let axis = Vector3::new(q.x, q.y, q.z);
    let sine = axis.norm_squared().sqrt();
    let two = T::ONE + T::ONE;
    let angle = if sine == T::ZERO {
        T::ZERO
    } else {
        two * sine.atan2(q.w)
    };
    let scale = if sine == T::ZERO {
        two / q.w
    } else {
        angle / sine
    };
    (axis * scale, angle, sine)
}

/// Principal rotation vector of a proper rotation. Half-turn signs are
/// canonical for exactly zero scalar quaternion part. Rounded inputs on
/// opposite sides of the cut can legitimately have opposite axis signs.
/// Rejects non-finite, non-orthogonal or reflected bases.
pub fn so3_log<T: RealField>(r: FixedMatrix<T, 3, 3>) -> Result<Vector3<T>, RotationBasisError> {
    let col = |j: usize| Vector3::new(r[(0, j)], r[(1, j)], r[(2, j)]);
    let q = UnitQuaternion::<T>::rotation_numerator(col(0), col(1), col(2), T::EPSILON.sqrt())?;
    Ok(principal(q).0)
}

/// Exponential of `[ω, v]`. The translation is J(ω)v, not v.
/// Returns None when the input, squared angle or result is non-finite.
#[inline]
pub fn se3_exp<T: RealField>(twist: [T; 6]) -> Option<Isometry3<T>> {
    let [x, y, z, a, b, c] = twist;
    let w = Vector3::new(x, y, z);
    let v = Vector3::new(a, b, c);
    let t2 = w.norm_squared();
    if !t2.is_finite() {
        return None;
    }
    if t2 == T::ZERO && w.into_array() == [T::ZERO; 3] {
        return v.iter().all(|x| x.is_finite()).then_some(Isometry3 {
            rotation: UnitQuaternion::identity(),
            translation: v,
        });
    }
    let theta = t2.sqrt();
    let (q, sinc_half) = rotation(w, theta);
    let (linear, quadratic) = if t2 <= T::EPSILON.sqrt() {
        (
            T::from_f64(0.5) - t2 / T::from_count(24) + t2 * t2 / T::from_count(720),
            T::ONE / T::from_count(6) - t2 / T::from_count(120) + t2 * t2 / T::from_count(5040),
        )
    } else {
        // Double-angle identities from the same half-angle evaluation.
        let twice = sinc_half + sinc_half;
        (twice * sinc_half, (T::ONE - twice * q.w) / t2)
    };
    let cross = w.cross(v);
    let translation = v + cross * linear + w.cross(cross) * quadratic;
    let rotation = UnitQuaternion::new_unchecked(q.normalize());
    translation
        .iter()
        .all(|x| x.is_finite())
        .then_some(Isometry3 {
            rotation,
            translation,
        })
}

/// Principal logarithm of a rigid motion, including the inverse left
/// Jacobian. Returns None for non-finite output. As for so3_log, the
/// half-turn convention selects one of two equivalent logarithms.
pub fn se3_log<T: RealField>(pose: Isometry3<T>) -> Option<[T; 6]> {
    let q = pose.rotation.into_inner();
    log_rotation(q, pose.translation)
}

#[inline]
fn log_rotation<T: RealField>(q: Quaternion<T>, t: Vector3<T>) -> Option<[T; 6]> {
    let (w, angle, s) = principal(q);
    log_parts(w, angle, s, q.w.abs(), t)
}

// The inverse left Jacobian only needs the ratio cos(θ/2)/sin(θ/2).
// Both half-angle arguments may therefore carry the same positive scale.
#[inline]
fn log_parts<T: RealField>(w: Vector3<T>, angle: T, s: T, c: T, t: Vector3<T>) -> Option<[T; 6]> {
    let t2 = angle * angle;
    let half = T::from_f64(0.5);
    let coefficient = if t2 <= T::EPSILON.sqrt() {
        T::ONE / T::from_count(12) + t2 / T::from_count(720) + t2 * t2 / T::from_count(30240)
    } else {
        (T::ONE - angle * half * c / s) / t2
    };

    let cross = w.cross(t);
    let v = t - cross * half + w.cross(cross) * coefficient;
    let twist = [w[0], w[1], w[2], v[0], v[1], v[2]];
    twist.iter().all(|x| x.is_finite()).then_some(twist)
}

/// Principal logarithm of a rigid motion supplied as rotation columns and
/// translation. Rejects invalid bases and non-finite output. For rotations
/// close to π use the largest-diagonal quaternion extraction.
#[inline(always)]
pub fn se3_log_columns<T: RealField>(
    x: Vector3<T>,
    y: Vector3<T>,
    z: Vector3<T>,
    t: Vector3<T>,
) -> Option<[T; 6]> {
    let q = UnitQuaternion::rotation_numerator(x, y, z, T::EPSILON.sqrt()).ok()?;
    log_rotation(q, t)
}
