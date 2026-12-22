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
    /// Uses the analytic cubic formula (trigonometric solution of the depressed
    /// cubic) for eigenvalues and the cross-product of `(A - λI)` columns for
    /// eigenvectors. Eigenvalues are sorted descending; eigenvectors are
    /// orthonormal columns of the returned matrix.
    pub fn symmetric_eigen(&self) -> (FixedVector<f64, 3>, Self) {
        let a = self[(0, 0)];
        let b = self[(0, 1)];
        let c = self[(0, 2)];
        let _d = self[(1, 0)];
        let e = self[(1, 1)];
        let f = self[(1, 2)];
        let _g = self[(2, 0)];
        let _h = self[(2, 1)];
        let i = self[(2, 2)];

        // Characteristic polynomial: λ³ - I₁λ² + I₂λ - I₃ = 0
        let i1 = a + e + i;
        let i2 = a * e + a * i + e * i - b * b - c * c - f * f;
        let i3 = a * e * i + 2.0 * b * c * f - a * f * f - e * c * c - i * b * b;

        // Depressed cubic: μ³ + pμ + q = 0,  λ = μ + I₁/3, obtained by
        // substituting λ = μ + I₁/3 into λ³ − I₁λ² + I₂λ − I₃ = 0.
        let p = i2 - i1 * i1 / 3.0;
        let q = (-2.0 * i1 * i1 * i1 + 9.0 * i1 * i2 - 27.0 * i3) / 27.0;
        let shift = i1 / 3.0;

        if p.abs() < 1e-30 {
            // Isotropic / nearly-equal eigenvalues: identity eigenvectors
            let val = shift;
            return (FixedVector::new([val, val, val]), Self::identity());
        }

        // Trigonometric solution:  μₖ = 2√(-p/3) cos(θ/3 + 2πk/3)
        let sqrt_neg_p3 = (-p / 3.0).sqrt();
        let r = 2.0 * sqrt_neg_p3;
        let cos_arg = (-q / 2.0) / (sqrt_neg_p3 * sqrt_neg_p3 * sqrt_neg_p3);
        let theta = cos_arg.clamp(-1.0, 1.0).acos() / 3.0;

        let two_pi_3 = 2.0943951023931953;
        let four_pi_3 = 4.1887902047863905;

        // Unsorted:  k=0 (θ) largest,  k=2 (θ+4π/3) middle,  k=1 (θ+2π/3) smallest
        let mut vals = [
            r * theta.cos() + shift,
            r * (theta + two_pi_3).cos() + shift,
            r * (theta + four_pi_3).cos() + shift,
        ];

        // Sort descending
        if vals[0] < vals[1] {
            vals.swap(0, 1);
        }
        if vals[0] < vals[2] {
            vals.swap(0, 2);
        }
        if vals[1] < vals[2] {
            vals.swap(1, 2);
        }

        let ev0 = eigenvector_3x3(a, b, c, e, f, i, vals[0]);
        let mut ev1 = eigenvector_3x3(a, b, c, e, f, i, vals[1]);

        // Orthogonalize ev1 against ev0 (the most well-conditioned direction)
        let dot01 = ev0[0] * ev1[0] + ev0[1] * ev1[1] + ev0[2] * ev1[2];
        ev1 = [
            ev1[0] - dot01 * ev0[0],
            ev1[1] - dot01 * ev0[1],
            ev1[2] - dot01 * ev0[2],
        ];
        normalize3(&mut ev1);

        // Third eigenvector = cross of first two → guaranteed orthonormal + right-handed
        let ev2 = cross3(ev0, ev1);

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

        // Eigenvector for λ₁ (larger eigenvalue)
        let (ev0, ev1) = if b.abs() > 1e-30 {
            let v0 = [b, lambda1 - a];
            let norm = (v0[0] * v0[0] + v0[1] * v0[1]).sqrt();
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
}
