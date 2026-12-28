//! Fixed-size f64 linear algebra: the 2x2 and 3x3 `FixedMatrix`
//! symmetric eigendecompositions and inverses.
//!
//! Split from the parent module so the stack-backed types and their
//! elementwise operators stay one concern and the analytic linear algebra
//! another; the inherent methods remain on the same public types.

use super::{FixedMatrix, FixedVector};
use crate::geometry::Vector3;

impl FixedMatrix<f64, 3, 3> {
    /// Create a 3x3 matrix from row-major storage.
    pub const fn from_row_major(data: [f64; 9]) -> Self {
        Self::from_rows([
            [data[0], data[1], data[2]],
            [data[3], data[4], data[5]],
            [data[6], data[7], data[8]],
        ])
    }

    /// Create a 3x3 matrix from column-major storage.
    pub const fn from_column_major(data: [f64; 9]) -> Self {
        Self::from_rows([
            [data[0], data[3], data[6]],
            [data[1], data[4], data[7]],
            [data[2], data[5], data[8]],
        ])
    }

    /// Return the matrix entries in row-major order.
    pub fn into_row_major(self) -> [f64; 9] {
        [
            self[(0, 0)],
            self[(0, 1)],
            self[(0, 2)],
            self[(1, 0)],
            self[(1, 1)],
            self[(1, 2)],
            self[(2, 0)],
            self[(2, 1)],
            self[(2, 2)],
        ]
    }

    /// Return the matrix entries in column-major order.
    pub fn into_column_major(self) -> [f64; 9] {
        [
            self[(0, 0)],
            self[(1, 0)],
            self[(2, 0)],
            self[(0, 1)],
            self[(1, 1)],
            self[(2, 1)],
            self[(0, 2)],
            self[(1, 2)],
            self[(2, 2)],
        ]
    }

    /// Determinant of a 3x3 matrix.
    pub fn determinant(&self) -> f64 {
        let a = self[(0, 0)];
        let b = self[(0, 1)];
        let c = self[(0, 2)];
        let d = self[(1, 0)];
        let e = self[(1, 1)];
        let f = self[(1, 2)];
        let g = self[(2, 0)];
        let h = self[(2, 1)];
        let i = self[(2, 2)];

        a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    }

    /// Eigendecomposition of a real symmetric 3x3 matrix.
    ///
    /// Uses scale-invariant deviatoric eigenvalues with the trigonometric cubic
    /// formula, anchors the best-separated extremal eigenvalue via the largest
    /// column cross-product of `(B - μI)`, completes an orthonormal complement
    /// basis, and resolves the remaining 2×2 block by an exact Jacobi rotation.
    /// Eigenvalues are sorted descending; eigenvectors form a right-handed
    /// orthonormal matrix `V` satisfying `A V = V Λ` even for repeated or
    /// near-isotropic spectra across arbitrary matrix scales.
    pub fn symmetric_eigen(&self) -> (FixedVector<f64, 3>, Self) {
        let a = self[(0, 0)];
        let b = self[(0, 1)];
        let c = self[(0, 2)];
        let e = self[(1, 1)];
        let f = self[(1, 2)];
        let i = self[(2, 2)];

        let scale = a
            .abs()
            .max(b.abs())
            .max(c.abs())
            .max(e.abs())
            .max(f.abs())
            .max(i.abs());
        if scale == 0.0 || !scale.is_finite() {
            return (FixedVector::new([0.0, 0.0, 0.0]), Self::identity());
        }
        let inv_s = 1.0 / scale;
        let (a_s, b_s, c_s, e_s, f_s, i_s) = (
            a * inv_s,
            b * inv_s,
            c * inv_s,
            e * inv_s,
            f * inv_s,
            i * inv_s,
        );

        let shift = (a_s + e_s + i_s) / 3.0;
        let b00 = a_s - shift;
        let b11 = e_s - shift;
        let b22 = i_s - shift;

        let q_dev =
            (b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * (b_s * b_s + c_s * c_s + f_s * f_s)) / 6.0;
        let p_mag = q_dev.sqrt();
        if p_mag <= f64::EPSILON * 4.0 {
            let val = shift * scale;
            return (FixedVector::new([val, val, val]), Self::identity());
        }

        let inv_p = 1.0 / p_mag;
        let (c00, c11, c22) = (b00 * inv_p, b11 * inv_p, b22 * inv_p);
        let (c01, c02, c12) = (b_s * inv_p, c_s * inv_p, f_s * inv_p);
        let det_c = c00 * (c11 * c22 - c12 * c12) - c01 * (c01 * c22 - c12 * c02)
            + c02 * (c01 * c12 - c11 * c02);
        let phi = (det_c * 0.5).clamp(-1.0, 1.0).acos() / 3.0;
        let two_pi_3 = 2.0943951023931953;

        // Exact descending trace-preserving deviatoric eigenvalues: μ₀ ≥ μ₁ ≥ μ₂, μ₀+μ₁+μ₂ = 0.
        let mu0 = 2.0 * p_mag * phi.cos();
        let mu2 = 2.0 * p_mag * (phi + two_pi_3).cos();
        let mu1 = -(mu0 + mu2);

        // Anchor on the better-separated extremal eigenvalue.
        let anchor_top = (mu0 - mu1) >= (mu1 - mu2);
        let mu_anchor = if anchor_top { mu0 } else { mu2 };
        let v_anchor = eigenvector_3x3(b00, b_s, c_s, b11, f_s, b22, mu_anchor);

        // Complete an orthonormal basis {u1, u2} for the orthogonal complement of v_anchor.
        let helper = if v_anchor[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let mut u1 = cross3(v_anchor, helper);
        normalize3(&mut u1);
        let u2 = cross3(v_anchor, u1);

        // Project scaled deviatoric matrix B onto {u1, u2} and diagonalize via exact 2×2 Jacobi.
        let bu = |v: [f64; 3]| -> [f64; 3] {
            [
                b00 * v[0] + b_s * v[1] + c_s * v[2],
                b_s * v[0] + b11 * v[1] + f_s * v[2],
                c_s * v[0] + f_s * v[1] + b22 * v[2],
            ]
        };
        let bu1 = bu(u1);
        let bu2 = bu(u2);
        let m11 = u1[0] * bu1[0] + u1[1] * bu1[1] + u1[2] * bu1[2];
        let m12 = u1[0] * bu2[0] + u1[1] * bu2[1] + u1[2] * bu2[2];
        let m22 = u2[0] * bu2[0] + u2[1] * bu2[1] + u2[2] * bu2[2];

        let (cs, sn) = if m12.abs() <= p_mag * f64::EPSILON * 4.0 {
            if m11 >= m22 {
                (1.0, 0.0)
            } else {
                (0.0, 1.0)
            }
        } else {
            let tau = (m22 - m11) / (2.0 * m12);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let cs = 1.0 / (1.0 + t * t).sqrt();
            (cs, t * cs)
        };
        let mut w1 = [
            cs * u1[0] - sn * u2[0],
            cs * u1[1] - sn * u2[1],
            cs * u1[2] - sn * u2[2],
        ];
        let mut w2 = [
            sn * u1[0] + cs * u2[0],
            sn * u1[1] + cs * u2[1],
            sn * u1[2] + cs * u2[2],
        ];
        let bw1 = bu(w1);
        let bw2 = bu(w2);
        let lam_w1 = w1[0] * bw1[0] + w1[1] * bw1[1] + w1[2] * bw1[2];
        let lam_w2 = w2[0] * bw2[0] + w2[1] * bw2[1] + w2[2] * bw2[2];
        if lam_w1 < lam_w2 {
            core::mem::swap(&mut w1, &mut w2);
        }

        let (ev0, ev1) = if anchor_top { (v_anchor, w1) } else { (w1, w2) };
        let ev2 = cross3(ev0, ev1);

        // Compute Rayleigh quotients of the scaled original matrix for maximal eigenvalue accuracy.
        let rayleigh = |v: [f64; 3]| -> f64 {
            let mv0 = a_s * v[0] + b_s * v[1] + c_s * v[2];
            let mv1 = b_s * v[0] + e_s * v[1] + f_s * v[2];
            let mv2 = c_s * v[0] + f_s * v[1] + i_s * v[2];
            (v[0] * mv0 + v[1] * mv1 + v[2] * mv2) * scale
        };
        let vals = [rayleigh(ev0), rayleigh(ev1), rayleigh(ev2)];
        let eigenvectors = Self::from_rows([
            [ev0[0], ev1[0], ev2[0]],
            [ev0[1], ev1[1], ev2[1]],
            [ev0[2], ev1[2], ev2[2]],
        ]);

        (FixedVector::new(vals), eigenvectors)
    }

    /// Inverse of a 3x3 matrix using the analytic cofactor formula.
    ///
    /// Returns `None` when the matrix is singular (determinant ≈ 0).
    pub fn try_inverse(&self) -> Option<Self> {
        let a = self[(0, 0)];
        let b = self[(0, 1)];
        let c = self[(0, 2)];
        let d = self[(1, 0)];
        let e = self[(1, 1)];
        let f = self[(1, 2)];
        let g = self[(2, 0)];
        let h = self[(2, 1)];
        let i = self[(2, 2)];

        let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
        if det == 0.0 {
            return None;
        }

        let inv_det = 1.0 / det;
        Some(Self::from_rows([
            [
                (e * i - f * h) * inv_det,
                (c * h - b * i) * inv_det,
                (b * f - c * e) * inv_det,
            ],
            [
                (f * g - d * i) * inv_det,
                (a * i - c * g) * inv_det,
                (c * d - a * f) * inv_det,
            ],
            [
                (d * h - e * g) * inv_det,
                (b * g - a * h) * inv_det,
                (a * e - b * d) * inv_det,
            ],
        ]))
    }

    /// Create a 3x3 diagonal matrix from its three diagonal entries.
    #[inline]
    pub const fn from_diagonal(diag: [f64; 3]) -> Self {
        Self::from_rows([
            [diag[0], 0.0, 0.0],
            [0.0, diag[1], 0.0],
            [0.0, 0.0, diag[2]],
        ])
    }

    /// Create a 3x3 matrix from three column vectors.
    #[inline]
    pub const fn from_column_vectors(cols: [Vector3<f64>; 3]) -> Self {
        let c0 = cols[0].as_array();
        let c1 = cols[1].as_array();
        let c2 = cols[2].as_array();
        Self::from_rows([
            [c0[0], c1[0], c2[0]],
            [c0[1], c1[1], c2[1]],
            [c0[2], c1[2], c2[2]],
        ])
    }

    /// Return column `col` as a [`Vector3<f64>`].
    #[inline]
    pub fn column_vector(&self, col: usize) -> Vector3<f64> {
        Vector3::new(self[(0, col)], self[(1, col)], self[(2, col)])
    }

    /// Return row `row` as a [`Vector3<f64>`].
    #[inline]
    pub fn row_vector(&self, row: usize) -> Vector3<f64> {
        Vector3::new(self[(row, 0)], self[(row, 1)], self[(row, 2)])
    }

    /// Skew-symmetric cross-product matrix `[v]ₓ` such that `[v]ₓ u = v × u`.
    #[inline]
    pub fn cross_matrix(v: Vector3<f64>) -> Self {
        Self::from_rows([[0.0, -v.z, v.y], [v.z, 0.0, -v.x], [-v.y, v.x, 0.0]])
    }

    /// SO(3) rotation matrix from a scaled-axis rotation vector (Rodrigues formula).
    pub fn from_rotation_vector(rotvec: Vector3<f64>) -> Self {
        let theta = rotvec.norm();
        if theta < 1e-12 {
            return Self::identity() + Self::cross_matrix(rotvec);
        }
        let k = Self::cross_matrix(rotvec / theta);
        let (s, c) = theta.sin_cos();
        Self::identity() + k * s + (k * k) * (1.0 - c)
    }

    /// Rotation matrix from extrinsic/intrinsic Euler angles `Rz(yaw) * Ry(pitch) * Rx(roll)`.
    ///
    /// Matches `nalgebra::Rotation3::from_euler_angles(roll, pitch, yaw)`.
    pub fn from_euler_xyz(roll: f64, pitch: f64, yaw: f64) -> Self {
        let (sr, cr) = roll.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let (sy, cy) = yaw.sin_cos();
        let rx = Self::from_rows([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]]);
        let ry = Self::from_rows([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]]);
        let rz = Self::from_rows([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]);
        rz * ry * rx
    }

    /// Outer product `a * bᵀ` of two 3-vectors.
    #[inline]
    pub fn outer_product(a: Vector3<f64>, b: Vector3<f64>) -> Self {
        Self::from_rows([
            [a.x * b.x, a.x * b.y, a.x * b.z],
            [a.y * b.x, a.y * b.y, a.y * b.z],
            [a.z * b.x, a.z * b.y, a.z * b.z],
        ])
    }

    /// Sum of the main diagonal entries.
    #[inline]
    pub fn trace(&self) -> f64 {
        self[(0, 0)] + self[(1, 1)] + self[(2, 2)]
    }

    /// Frobenius norm `√(Σ aᵢⱼ²)`.
    #[inline]
    pub fn frobenius_norm(&self) -> f64 {
        self.iter().map(|v| v * v).sum::<f64>().sqrt()
    }
}

impl<const R: usize, const C: usize> FixedMatrix<f64, R, C> {
    /// Outer product `a * bᵀ` of two fixed-size vectors.
    #[inline]
    pub fn outer(a: FixedVector<f64, R>, b: FixedVector<f64, C>) -> Self {
        Self::from_rows(core::array::from_fn(|r| {
            core::array::from_fn(|c| a[r] * b[c])
        }))
    }
}

impl<const N: usize> FixedMatrix<f64, N, N> {
    /// Solve the symmetric positive-definite linear system `self * x = rhs`
    /// using stack-allocated Cholesky (`L Lᵀ`) factorization.
    ///
    /// Returns `None` if a diagonal pivot is non-positive or non-finite.
    pub fn solve_cholesky(&self, rhs: &FixedVector<f64, N>) -> Option<FixedVector<f64, N>> {
        let mut l = [[0.0_f64; N]; N];
        for i in 0..N {
            for j in 0..=i {
                let mut sum = self[(i, j)];
                for (&lik, &ljk) in l[i][..j].iter().zip(&l[j][..j]) {
                    sum -= lik * ljk;
                }
                if i == j {
                    if !sum.is_finite() || sum <= 0.0 {
                        return None;
                    }
                    l[i][j] = sum.sqrt();
                } else {
                    let diag = l[j][j];
                    let v = sum / diag;
                    if !v.is_finite() {
                        return None;
                    }
                    l[i][j] = v;
                }
            }
        }
        let mut y = [0.0_f64; N];
        for i in 0..N {
            let mut sum = rhs[i];
            for k in 0..i {
                sum -= l[i][k] * y[k];
            }
            let v = sum / l[i][i];
            if !v.is_finite() {
                return None;
            }
            y[i] = v;
        }
        let mut x = [0.0_f64; N];
        for i in (0..N).rev() {
            let mut sum = y[i];
            for k in (i + 1)..N {
                sum -= l[k][i] * x[k];
            }
            let v = sum / l[i][i];
            if !v.is_finite() {
                return None;
            }
            x[i] = v;
        }
        Some(FixedVector::new(x))
    }

    /// Solve the general square linear system `self * x = rhs` using
    /// stack-allocated Gaussian elimination with partial pivoting.
    ///
    /// Returns `None` if the matrix is singular or non-finite.
    pub fn solve_lu(&self, rhs: &FixedVector<f64, N>) -> Option<FixedVector<f64, N>> {
        let mut a = self.into_rows();
        let mut b = rhs.into_array();
        for k in 0..N {
            let mut pivot_row = k;
            let mut pivot_abs = a[k][k].abs();
            for (r, row) in a.iter().enumerate().skip(k + 1) {
                let mag = row[k].abs();
                if mag > pivot_abs {
                    pivot_abs = mag;
                    pivot_row = r;
                }
            }
            if !pivot_abs.is_finite() || pivot_abs <= 1e-15 {
                return None;
            }
            if pivot_row != k {
                a.swap(k, pivot_row);
                b.swap(k, pivot_row);
            }
            let diag = a[k][k];
            let (top, bottom) = a.split_at_mut(k + 1);
            let pivot_row_slice = &top[k];
            let bk = b[k];
            for (row, bi) in bottom.iter_mut().zip(&mut b[k + 1..]) {
                let factor = row[k] / diag;
                row[k] = 0.0;
                for (cell, &pk) in row[k + 1..].iter_mut().zip(&pivot_row_slice[k + 1..]) {
                    *cell -= factor * pk;
                }
                *bi -= factor * bk;
            }
        }
        let mut x = [0.0_f64; N];
        for i in (0..N).rev() {
            let mut sum = b[i];
            for j in (i + 1)..N {
                sum -= a[i][j] * x[j];
            }
            let v = sum / a[i][i];
            if !v.is_finite() {
                return None;
            }
            x[i] = v;
        }
        Some(FixedVector::new(x))
    }
}

impl FixedMatrix<f64, 2, 2> {
    /// Determinant of a 2x2 matrix.
    pub fn determinant(&self) -> f64 {
        self[(0, 0)] * self[(1, 1)] - self[(0, 1)] * self[(1, 0)]
    }

    /// Eigendecomposition of a real symmetric 2x2 matrix.
    ///
    /// Uses the closed-form quadratic formula. Eigenvalues are sorted
    /// descending; eigenvectors are orthonormal columns.
    pub fn symmetric_eigen(&self) -> (FixedVector<f64, 2>, Self) {
        let a = self[(0, 0)];
        let b = self[(0, 1)];
        let _c = self[(1, 0)];
        let d = self[(1, 1)];

        // Eigenvalues of [a b; b d]:  λ = ½[(a+d) ± √((a-d)² + 4b²)]
        let trace = a + d;
        let disc = ((a - d) * (a - d) + 4.0 * b * b).sqrt();
        let lambda1 = (trace + disc) / 2.0;
        let lambda2 = (trace - disc) / 2.0;

        // Eigenvector for λ₁ (larger eigenvalue) using scale-invariant threshold.
        let scale = a.abs().max(b.abs()).max(d.abs());
        let (ev0, ev1) = if scale > 0.0 && b.abs() > scale * f64::EPSILON * 4.0 {
            let r0 = [b, lambda1 - a];
            let r1 = [lambda1 - d, b];
            let n0 = (r0[0] * r0[0] + r0[1] * r0[1]).sqrt();
            let n1 = (r1[0] * r1[0] + r1[1] * r1[1]).sqrt();
            let (v0, norm) = if n0 >= n1 { (r0, n0) } else { (r1, n1) };
            ([v0[0] / norm, v0[1] / norm], [v0[1] / norm, -v0[0] / norm])
        } else {
            // Diagonal: eigenvectors are standard basis, sorted by value
            if a >= d {
                ([1.0, 0.0], [0.0, 1.0])
            } else {
                ([0.0, 1.0], [1.0, 0.0])
            }
        };

        let eigenvectors = Self::from_rows([[ev0[0], ev1[0]], [ev0[1], ev1[1]]]);

        (FixedVector::new([lambda1, lambda2]), eigenvectors)
    }

    /// Inverse of a 2x2 matrix using cofactor formula.
    ///
    /// Returns `None` when the matrix is singular (determinant ≈ 0).
    pub fn try_inverse(&self) -> Option<Self> {
        let det = self.determinant();
        if det == 0.0 {
            return None;
        }
        let inv_det = 1.0 / det;
        Some(Self::from_rows([
            [self[(1, 1)] * inv_det, -self[(0, 1)] * inv_det],
            [-self[(1, 0)] * inv_det, self[(0, 0)] * inv_det],
        ]))
    }
}

// --- 3x3 symmetric eigendecomposition helpers --------------------------------

/// Cross-product of two 3-vectors, routed through [`Vector3::cross`].
#[inline]
fn cross3(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    Vector3::new(u[0], u[1], u[2])
        .cross(Vector3::new(v[0], v[1], v[2]))
        .into_array()
}

/// Normalize a 3-vector in place, routed through [`Vector3::normalize`].
///
/// A zero vector keeps the canonical `+x` direction the analytic eigenvector
/// construction relies on for its fully degenerate fallback, rather than the
/// `0 · ∞` a bare division by the zero norm would produce.
#[inline]
fn normalize3(v: &mut [f64; 3]) {
    let vector = Vector3::new(v[0], v[1], v[2]);
    let norm = vector.norm();
    if norm > 0.0 {
        *v = (vector * norm.recip()).into_array();
    } else {
        *v = [1.0, 0.0, 0.0];
    }
}

/// Compute the unit eigenvector of the 3x3 symmetric matrix `[a b c; b e f; c f i]`
/// for eigenvalue `λ` using the cross-product of two columns of `(A - λI)`.
///
/// Picks the pair whose cross-product has the largest norm for numerical
/// stability. Degenerate (repeated-eigenvalue) cases fall back to `[1,0,0]`.
#[inline]
fn eigenvector_3x3(a: f64, b: f64, c: f64, e: f64, f: f64, i: f64, lambda: f64) -> [f64; 3] {
    let col0 = [a - lambda, b, c];
    let col1 = [b, e - lambda, f];
    let col2 = [c, f, i - lambda];

    let v01 = cross3(col0, col1);
    let v12 = cross3(col1, col2);
    let v20 = cross3(col2, col0);

    let n01 = v01[0] * v01[0] + v01[1] * v01[1] + v01[2] * v01[2];
    let n12 = v12[0] * v12[0] + v12[1] * v12[1] + v12[2] * v12[2];
    let n20 = v20[0] * v20[0] + v20[1] * v20[1] + v20[2] * v20[2];

    let mut best = if n01 >= n12 && n01 >= n20 {
        v01
    } else if n12 >= n01 && n12 >= n20 {
        v12
    } else {
        v20
    };
    normalize3(&mut best);
    best
}

#[cfg(test)]
mod tests {
    use super::FixedMatrix;

    #[test]
    fn fixed_3x3_symmetric_eigen_matches_known_values() {
        let m = FixedMatrix::from_rows([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]]);
        let (vals, vecs) = m.symmetric_eigen();

        // Known eigenvalues: 2±√2, 2+√2≈3.4142, 2, 2-√2≈0.5858
        assert!((vals[0] - (2.0 + 2.0_f64.sqrt())).abs() < 1e-14);
        assert!((vals[1] - 2.0).abs() < 1e-14);
        assert!((vals[2] - (2.0 - 2.0_f64.sqrt())).abs() < 1e-14);

        // A*V = V*Λ (reconstruct and check)
        let lambda = FixedMatrix::from_rows([
            [vals[0], 0.0, 0.0],
            [0.0, vals[1], 0.0],
            [0.0, 0.0, vals[2]],
        ]);
        let av = m * vecs;
        let vd = vecs * lambda;
        for row in 0..3 {
            for col in 0..3 {
                assert!((av[(row, col)] - vd[(row, col)]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn fixed_3x3_symmetric_eigen_nonzero_depressed_constant() {
        // Regression: the `matches_known_values` matrix has eigenvalues symmetric
        // about their mean (q = 0 in the depressed cubic), which masks the sign of
        // the cubic's constant term. These matrices have q ≠ 0 and expose it.

        // Distinct eigenvalues (oracle from leto eigh, descending).
        let m = FixedMatrix::from_rows([[4.0, 1.0, 2.0], [1.0, 5.0, 3.0], [2.0, 3.0, 6.0]]);
        let (vals, _) = m.symmetric_eigen();
        assert!((vals[0] - 9.418_832_675_97).abs() < 1e-9);
        assert!((vals[1] - 3.386_770_156_608).abs() < 1e-9);
        assert!((vals[2] - 2.194_397_167_422).abs() < 1e-9);

        // Degenerate double root (isotropic-like): eigenvalues {3, 1, 1}, q ≠ 0.
        // At a double root the closed-form trig method is ill-conditioned:
        // cos_arg → ±1, and acos(1 − ε) ≈ √(2ε), so a rounding error ε ≈ machine
        // epsilon in cos_arg amplifies to O(√ε) ≈ 1e-8 in the repeated eigenvalue.
        let iso = FixedMatrix::from_rows([[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 1.0]]);
        let (vals, _) = iso.symmetric_eigen();
        assert!((vals[0] - 3.0).abs() < 1e-9);
        assert!((vals[1] - 1.0).abs() < 1e-7);
        assert!((vals[2] - 1.0).abs() < 1e-7);
    }

    #[test]
    fn fixed_3x3_symmetric_eigen_eigenvectors_are_orthonormal() {
        let m = FixedMatrix::from_rows([[4.0, 1.0, 2.0], [1.0, 5.0, 3.0], [2.0, 3.0, 6.0]]);
        let (_, vecs) = m.symmetric_eigen();

        // Columns should be orthonormal: V^T V = I
        let vt = vecs.transpose();
        let product = vt * vecs;
        for row in 0..3 {
            for col in 0..3 {
                let expected = if row == col { 1.0 } else { 0.0 };
                assert!((product[(row, col)] - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn fixed_3x3_symmetric_eigen_identity_matrix() {
        let m: FixedMatrix<f64, 3, 3> = FixedMatrix::identity();
        let (vals, vecs) = m.symmetric_eigen();

        assert!((vals[0] - 1.0).abs() < 1e-15);
        assert!((vals[1] - 1.0).abs() < 1e-15);
        assert!((vals[2] - 1.0).abs() < 1e-15);

        let i: FixedMatrix<f64, 3, 3> = FixedMatrix::identity();
        for row in 0..3 {
            for col in 0..3 {
                assert!((vecs[(row, col)] - i[(row, col)]).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn fixed_2x2_symmetric_eigen_matches_quadratic_formula() {
        let m = FixedMatrix::from_rows([[2.0, 1.0], [1.0, 2.0]]);
        let (vals, vecs) = m.symmetric_eigen();

        assert!((vals[0] - 3.0).abs() < 1e-15);
        assert!((vals[1] - 1.0).abs() < 1e-15);

        // A*V = V*Λ
        let lambda = FixedMatrix::from_rows([[vals[0], 0.0], [0.0, vals[1]]]);
        let av = m * vecs;
        let vd = vecs * lambda;
        for row in 0..2 {
            for col in 0..2 {
                assert!((av[(row, col)] - vd[(row, col)]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn fixed_2x2_symmetric_eigen_eigenvectors_are_orthonormal() {
        let m = FixedMatrix::from_rows([[3.0, 2.0], [2.0, 6.0]]);
        let (_, vecs) = m.symmetric_eigen();

        let vt = vecs.transpose();
        let product = vt * vecs;
        for row in 0..2 {
            for col in 0..2 {
                let expected = if row == col { 1.0 } else { 0.0 };
                assert!((product[(row, col)] - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn rotation_helpers_and_matrix_vector_mul() {
        use crate::geometry::{Quaternion, Vector3};
        let rv = Vector3::new(0.2, -0.35, 0.5);
        let r = FixedMatrix::from_rotation_vector(rv);
        let rt_r = r.transpose() * r;
        for i in 0..3 {
            for j in 0..3 {
                let e = if i == j { 1.0 } else { 0.0 };
                assert!((rt_r[(i, j)] - e).abs() < 1e-12);
            }
        }
        assert!((r.determinant() - 1.0).abs() < 1e-12);
        let axis_check = r * rv;
        assert!(axis_check.distance(rv) < 1e-12);

        let eul = FixedMatrix::from_euler_xyz(0.3, -0.2, 0.7);
        assert!((eul.determinant() - 1.0).abs() < 1e-12);
        let q = Quaternion::new(1.0, 0.2, -0.1, 0.3).normalize();
        let qm = q.to_rotation_matrix3();
        assert!((qm.determinant() - 1.0).abs() < 1e-12);

        let a = Vector3::new(1.0, 2.0, 3.0);
        let b = Vector3::new(-4.0, 5.0, 6.0);
        let cm = FixedMatrix::cross_matrix(a) * b;
        assert!(cm.distance(a.cross(b)) < 1e-12);
    }

    #[test]
    fn solve_cholesky_and_solve_lu() {
        use super::FixedVector;
        let spd2 = FixedMatrix::from_rows([[4.0, 1.0], [1.0, 3.0]]);
        let rhs2 = FixedVector::new([1.0, 2.0]);
        let x2 = spd2.solve_cholesky(&rhs2).expect("spd 2x2");
        let r2 = spd2 * x2 - rhs2;
        assert!(r2.norm() < 1e-12);

        let mut spd6 = FixedMatrix::<f64, 6, 6>::identity() * 5.0;
        for i in 0..5 {
            spd6[(i, i + 1)] = 0.5;
            spd6[(i + 1, i)] = 0.5;
        }
        let rhs6 = FixedVector::new([1.0, -2.0, 3.0, -4.0, 5.0, -6.0]);
        let x6_c = spd6.solve_cholesky(&rhs6).expect("spd 6x6");
        let x6_l = spd6.solve_lu(&rhs6).expect("lu 6x6");
        assert!((spd6 * x6_c - rhs6).norm() < 1e-12);
        assert!((spd6 * x6_l - rhs6).norm() < 1e-12);
        assert!((x6_c - x6_l).norm() < 1e-12);

        let singular = FixedMatrix::from_rows([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]]);
        let rhs3 = FixedVector::new([1.0, 2.0, 3.0]);
        assert!(singular.solve_cholesky(&rhs3).is_none());
        assert!(singular.solve_lu(&rhs3).is_none());
    }

    #[test]
    fn fixed_symmetric_eigen_repeated_near_isotropic_and_scaled() {
        let check_3x3 = |a: FixedMatrix<f64, 3, 3>, expected: [f64; 3], scale: f64| {
            let (vals, vecs) = a.symmetric_eigen();
            // Orthonormality V^T V = I and right-handed det(V) = +1
            let vt_v = vecs.transpose() * vecs;
            for r in 0..3 {
                for c in 0..3 {
                    let id = if r == c { 1.0 } else { 0.0 };
                    assert!(
                        (vt_v[(r, c)] - id).abs() < 1e-12,
                        "non-orthonormal at scale={scale}: {vt_v:?}"
                    );
                }
            }
            assert!((vecs.determinant() - 1.0).abs() < 1e-12);
            // Eigenvalues match descending
            for k in 0..3 {
                assert!(
                    (vals[k] - expected[k]).abs() < 1e-11 * scale,
                    "val[{k}]={} expected={} scale={scale}",
                    vals[k],
                    expected[k]
                );
            }
            // Residual A V = V Λ
            let lam = FixedMatrix::from_rows([
                [vals[0], 0.0, 0.0],
                [0.0, vals[1], 0.0],
                [0.0, 0.0, vals[2]],
            ]);
            let diff = a * vecs - vecs * lam;
            for r in 0..3 {
                for c in 0..3 {
                    assert!(
                        diff[(r, c)].abs() < 1e-11 * scale,
                        "residual ({r},{c})={} at scale={scale}",
                        diff[(r, c)]
                    );
                }
            }
        };

        let rot = FixedMatrix::from_rotation_vector(super::Vector3::new(0.4, -0.7, 0.5));
        for scale in [1e-12_f64, 1e-6, 1.0, 1e6, 1e12] {
            for spec in [
                [4.0, 4.0, 1.0],
                [4.0, 1.0, 1.0],
                [5.0, 5.0, 5.0],
                [1.0 + 1e-6, 1.0, 1.0 - 1e-6],
            ] {
                let d = FixedMatrix::from_rows([
                    [spec[0] * scale, 0.0, 0.0],
                    [0.0, spec[1] * scale, 0.0],
                    [0.0, 0.0, spec[2] * scale],
                ]);
                let m = rot * d * rot.transpose();
                check_3x3(m, spec.map(|v| v * scale), scale);
            }
        }

        // Scale-invariant 2x2 check across 1e-18..1e18
        for scale in [1e-18_f64, 1e-12, 1.0, 1e12, 1e18] {
            let m2 = FixedMatrix::from_rows([[2.0 * scale, scale], [scale, 2.0 * scale]]);
            let (vals, vecs) = m2.symmetric_eigen();
            assert!((vals[0] - 3.0 * scale).abs() < 1e-12 * scale);
            assert!((vals[1] - scale).abs() < 1e-12 * scale);
            let lam2 = FixedMatrix::from_rows([[vals[0], 0.0], [0.0, vals[1]]]);
            let d2 = m2 * vecs - vecs * lam2;
            for r in 0..2 {
                for c in 0..2 {
                    assert!(d2[(r, c)].abs() < 1e-12 * scale);
                }
            }
        }
    }
}
