//! Rectangular second-order Yee edge/face curl pair.
//!
//! Scalar reference kernel. Grid owners supply geometry; physics owners supply
//! a fixed diagonal edge projection. The same projection must be used in both
//! directions. No electromagnetic policy lives here.
use eunomia::RealField;

/// Edge or face vector component slices in x/y/z order.
pub type Components<'a, T> = [&'a [T]; 3];
/// Mutable component buffers in x/y/z order.
pub type ComponentsMut<'a, T> = [&'a mut [T]; 3];

/// A validated rectangular curl layout.
#[derive(Clone, Copy, Debug)]
pub struct YeeCurl<T> {
    edges: [[usize; 3]; 3],
    faces: [[usize; 3]; 3],
    inv: [T; 3],
}

/// Invalid shape, spacing or buffer length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidYeeLayout;

fn count(s: [usize; 3]) -> Option<usize> {
    s[0].checked_mul(s[1])?.checked_mul(s[2])
}

#[inline]
fn idx(s: [usize; 3], p: [usize; 3]) -> usize {
    (p[0] * s[1] + p[1]) * s[2] + p[2]
}

#[inline]
fn next(mut p: [usize; 3], axis: usize) -> [usize; 3] {
    p[axis] += 1;
    p
}

fn points(s: [usize; 3]) -> impl Iterator<Item = [usize; 3]> {
    (0..s[0]).flat_map(move |i| (0..s[1]).flat_map(move |j| (0..s[2]).map(move |k| [i, j, k])))
}

impl<T: RealField> YeeCurl<T> {
    /// Construct a second-order operator from cell extents and spacings.
    /// # Errors
    /// Rejects zero/overflowing extents and nonfinite/nonpositive spacings.
    pub fn new(cells: [usize; 3], spacing: [T; 3]) -> Result<Self, InvalidYeeLayout> {
        let zero = T::from_f64(0.0);
        if cells.contains(&0) || spacing.iter().any(|s| !s.is_finite() || *s <= zero) {
            return Err(InvalidYeeLayout);
        }
        let [x, y, z] = cells;
        let (xp, yp, zp) = (
            x.checked_add(1).ok_or(InvalidYeeLayout)?,
            y.checked_add(1).ok_or(InvalidYeeLayout)?,
            z.checked_add(1).ok_or(InvalidYeeLayout)?,
        );
        let edges = [[x, yp, zp], [xp, y, zp], [xp, yp, z]];
        let faces = [[xp, y, z], [x, yp, z], [x, y, zp]];
        let inv = spacing.map(T::recip);
        if edges.iter().chain(&faces).any(|s| count(*s).is_none())
            || inv.iter().any(|v| !v.is_finite() || *v <= zero)
        {
            return Err(InvalidYeeLayout);
        }
        Ok(Self { edges, faces, inv })
    }

    /// Edge component extents.
    #[must_use]
    pub const fn edge_shapes(&self) -> [[usize; 3]; 3] {
        self.edges
    }

    /// Face component extents.
    #[must_use]
    pub const fn face_shapes(&self) -> [[usize; 3]; 3] {
        self.faces
    }

    fn valid(&self, e: [usize; 3], f: [usize; 3]) -> bool {
        (0..3).all(|a| count(self.edges[a]) == Some(e[a]) && count(self.faces[a]) == Some(f[a]))
    }

    /// Compute C P e, where P is a caller-defined diagonal edge projection.
    /// # Errors
    /// Rejects inconsistent buffer lengths before writing any output.
    pub fn curl_into<F: Fn(usize, [usize; 3]) -> bool>(
        &self,
        e: Components<'_, T>,
        out: ComponentsMut<'_, T>,
        active: F,
    ) -> Result<(), InvalidYeeLayout> {
        if !self.valid(
            e.each_ref().map(|v| v.len()),
            out.each_ref().map(|v| v.len()),
        ) {
            return Err(InvalidYeeLayout);
        }
        let zero = T::from_f64(0.0);
        let get = |a: usize, p| {
            if active(a, p) {
                e[a][idx(self.edges[a], p)]
            } else {
                zero
            }
        };
        for (a, target) in out.into_iter().enumerate() {
            let b = (a + 1) % 3;
            let c = (a + 2) % 3;
            for p in points(self.faces[a]) {
                target[idx(self.faces[a], p)] = (get(c, next(p, b)) - get(c, p)) * self.inv[b]
                    - (get(b, next(p, c)) - get(b, p)) * self.inv[c];
            }
        }
        Ok(())
    }

    /// Compute P C^T h (positive Euclidean transpose).
    /// # Errors
    /// Rejects inconsistent buffer lengths before writing any output.
    pub fn transpose_into<F: Fn(usize, [usize; 3]) -> bool>(
        &self,
        h: Components<'_, T>,
        out: ComponentsMut<'_, T>,
        active: F,
    ) -> Result<(), InvalidYeeLayout> {
        if !self.valid(
            out.each_ref().map(|v| v.len()),
            h.each_ref().map(|v| v.len()),
        ) {
            return Err(InvalidYeeLayout);
        }
        let zero = T::from_f64(0.0);
        let get = |a: usize, p: [usize; 3]| {
            if (0..3).all(|i| p[i] < self.faces[a][i]) {
                h[a][idx(self.faces[a], p)]
            } else {
                zero
            }
        };
        let dt = |a: usize, axis: usize, p: [usize; 3]| {
            let lo = if p[axis] == 0 {
                zero
            } else {
                let mut q = p;
                q[axis] -= 1;
                get(a, q)
            };
            (lo - get(a, p)) * self.inv[axis]
        };
        for (a, target) in out.into_iter().enumerate() {
            let b = (a + 1) % 3;
            let c = (a + 2) % 3;
            for p in points(self.edges[a]) {
                target[idx(self.edges[a], p)] = if active(a, p) {
                    dt(b, c, p) - dt(c, b, p)
                } else {
                    zero
                };
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zeros(shapes: [[usize; 3]; 3]) -> [Vec<f64>; 3] {
        shapes.map(|s| vec![0.0; s.iter().product()])
    }

    fn fixture(shapes: [[usize; 3]; 3], phase: f64) -> [Vec<f64>; 3] {
        shapes.map(|s| {
            let mut value = phase;
            (0..s.iter().product::<usize>())
                .map(|_| {
                    value += 0.723;
                    value.sin()
                })
                .collect()
        })
    }

    #[test]
    fn projected_adjoint_and_divergence_on_anisotropic_grid() {
        let cells = [7, 6, 5];
        let spacing = [0.3, 0.7, 1.1];
        let op = YeeCurl::new(cells, spacing).expect("valid layout");
        let active =
            |a: usize, p: [usize; 3]| (0..3).all(|d| d == a || (p[d] > 0 && p[d] < cells[d]));
        let e = fixture(op.edge_shapes(), 0.1);
        let h = fixture(op.face_shapes(), 0.9);
        let mut ce = zeros(op.face_shapes());
        let mut cth = zeros(op.edge_shapes());
        op.curl_into(
            e.each_ref().map(Vec::as_slice),
            ce.each_mut().map(Vec::as_mut_slice),
            active,
        )
        .expect("compatible buffers");
        op.transpose_into(
            h.each_ref().map(Vec::as_slice),
            cth.each_mut().map(Vec::as_mut_slice),
            active,
        )
        .expect("compatible buffers");
        let lhs: f64 = ce
            .iter()
            .flatten()
            .zip(h.iter().flatten())
            .map(|(a, b)| a * b)
            .sum();
        let rhs: f64 = e
            .iter()
            .flatten()
            .zip(cth.iter().flatten())
            .map(|(a, b)| a * b)
            .sum();
        assert!((lhs - rhs).abs() < 1.0e-11);
        let shapes = op.face_shapes();
        for p in points(cells) {
            let div: f64 = (0..3)
                .map(|a| {
                    (ce[a][idx(shapes[a], next(p, a))] - ce[a][idx(shapes[a], p)]) / spacing[a]
                })
                .sum();
            assert!(div.abs() < 1.0e-12);
        }
        for a in 0..3 {
            for p in points(shapes[a]) {
                if p[a] == 0 || p[a] == cells[a] {
                    assert!(ce[a][idx(shapes[a], p)].abs() < f64::EPSILON);
                }
            }
        }
    }

    #[test]
    fn rejects_invalid_geometry_and_shapes_without_writing() {
        assert!(YeeCurl::new([0, 1, 1], [1.0_f64; 3]).is_err());
        assert!(YeeCurl::new([usize::MAX, 1, 1], [1.0_f64; 3]).is_err());
        assert!(YeeCurl::new([1, 1, 1], [f64::NAN, 1.0, 1.0]).is_err());
        let op = YeeCurl::new([1, 1, 1], [1.0_f64; 3]).expect("valid layout");
        let e = zeros(op.edge_shapes());
        let mut out = [vec![7.0], vec![7.0], vec![7.0]];
        assert!(op
            .curl_into(
                e.each_ref().map(Vec::as_slice),
                out.each_mut().map(Vec::as_mut_slice),
                |_, _| true
            )
            .is_err());
        assert!(out
            .iter()
            .flatten()
            .all(|v| (*v - 7.0).abs() < f64::EPSILON));
    }
}
