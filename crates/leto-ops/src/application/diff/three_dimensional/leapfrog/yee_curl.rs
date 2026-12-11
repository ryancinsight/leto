//! Rectangular second-order Yee edge/face curl pair.
//!
//! Scalar reference kernel. Grid owners supply geometry; physics owners supply
//! a fixed diagonal edge projection. The same projection must be used in both
//! directions. No electromagnetic policy lives here.
use super::Axis;
use eunomia::RealField;

const AXES: [Axis; 3] = [Axis::X, Axis::Y, Axis::Z];
/// A validated rectangular curl layout.
///
/// Component buffers are in x/y/z order, each flattened with z varying
/// fastest, then y, then x. Both directions use the same fixed projection
/// over edge component and index. The transpose uses the Euclidean inner
/// product, without material or integration weights.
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
    /// Rejects zero/overflowing extents, nonfinite/nonpositive spacings, and
    /// spacing reciprocals that are not positive and representable.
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
        e: [&[T]; 3],
        out: [&mut [T]; 3],
        active: F,
    ) -> Result<(), InvalidYeeLayout> {
        self.curl_terms_into(e, out, active, |_, _, _, term| term)
    }

    /// Apply a caller-owned correction to each directional difference before
    /// the two terms of a face curl are subtracted.
    ///
    /// The callback receives the output face component, derivative axis,
    /// output face index, and the signed difference along the increasing
    /// coordinate (including inverse spacing, excluding the curl sign).
    /// It runs once per term, in positive-then-negative curl order. The
    /// correction owns its state; this operator keeps no term arrays.
    ///
    /// # Errors
    /// Rejects inconsistent buffer lengths before writing or calling the correction.
    pub fn curl_terms_into(
        &self,
        e: [&[T]; 3],
        out: [&mut [T]; 3],
        active: impl Fn(usize, [usize; 3]) -> bool,
        correct: impl FnMut(Axis, Axis, [usize; 3], T) -> T,
    ) -> Result<(), InvalidYeeLayout> {
        let mut out = out;
        self.curl_terms_with(
            e,
            out.each_ref().map(|v| v.len()),
            active,
            correct,
            |component, _, index, value| out[component][index] = value,
        )
    }

    /// Stream final face values in x/y/z component order, z varying fastest.
    ///
    /// The sink receives component ordinal, coordinate, linear buffer index and
    /// value exactly once per destination. The operator allocates no
    /// intermediate outputs. Corrections follow [`Self::curl_terms_into`].
    ///
    /// # Errors
    /// Rejects incorrect lengths before calling any callback or sink.
    pub fn curl_terms_with(
        &self,
        e: [&[T]; 3],
        output_lengths: [usize; 3],
        active: impl Fn(usize, [usize; 3]) -> bool,
        mut correct: impl FnMut(Axis, Axis, [usize; 3], T) -> T,
        mut sink: impl FnMut(usize, [usize; 3], usize, T),
    ) -> Result<(), InvalidYeeLayout> {
        if !self.valid(e.each_ref().map(|v| v.len()), output_lengths) {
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
        for (a, &shape) in self.faces.iter().enumerate() {
            let b = (a + 1) % 3;
            let c = (a + 2) % 3;
            for (index, p) in points(shape).enumerate() {
                let positive = (get(c, next(p, b)) - get(c, p)) * self.inv[b];
                let negative = (get(b, next(p, c)) - get(b, p)) * self.inv[c];
                let value =
                    correct(AXES[a], AXES[b], p, positive) - correct(AXES[a], AXES[c], p, negative);
                sink(a, p, index, value);
            }
        }
        Ok(())
    }

    /// Compute P C^T h (positive Euclidean transpose).
    /// # Errors
    /// Rejects inconsistent buffer lengths before writing any output.
    pub fn transpose_into<F: Fn(usize, [usize; 3]) -> bool>(
        &self,
        h: [&[T]; 3],
        out: [&mut [T]; 3],
        active: F,
    ) -> Result<(), InvalidYeeLayout> {
        self.transpose_terms_into(h, out, active, |_, _, _, term| term)
    }

    /// Apply a caller-owned correction to each directional transpose
    /// difference before subtracting the two terms of an active edge.
    ///
    /// Arguments match [`Self::curl_terms_into`] with the output edge as the
    /// location. The derivative is the positive transpose of the forward
    /// difference (lower minus upper), before the curl sign is applied.
    /// Inactive edges are set to zero without invoking the correction. The
    /// corrected operations are not necessarily adjoint operators: the
    /// caller owns the mathematical pairing of any nonidentity corrections.
    ///
    /// # Errors
    /// Rejects inconsistent buffer lengths before writing or calling the correction.
    pub fn transpose_terms_into(
        &self,
        h: [&[T]; 3],
        out: [&mut [T]; 3],
        active: impl Fn(usize, [usize; 3]) -> bool,
        correct: impl FnMut(Axis, Axis, [usize; 3], T) -> T,
    ) -> Result<(), InvalidYeeLayout> {
        let mut out = out;
        self.transpose_terms_with(
            h,
            out.each_ref().map(|v| v.len()),
            active,
            correct,
            |component, _, index, value| out[component][index] = value,
        )
    }

    /// Stream final edge values in x/y/z component order, z varying fastest.
    ///
    /// The sink receives component ordinal, coordinate, linear buffer index and
    /// value exactly once per destination. A projected-out edge still reaches the sink with zero,
    /// but never invokes a directional correction.
    ///
    /// The operator allocates no
    /// intermediate outputs. Corrections follow [`Self::transpose_terms_into`].
    ///
    /// # Errors
    /// Rejects incorrect lengths before calling any callback or sink.
    pub fn transpose_terms_with(
        &self,
        h: [&[T]; 3],
        output_lengths: [usize; 3],
        active: impl Fn(usize, [usize; 3]) -> bool,
        mut correct: impl FnMut(Axis, Axis, [usize; 3], T) -> T,
        mut sink: impl FnMut(usize, [usize; 3], usize, T),
    ) -> Result<(), InvalidYeeLayout> {
        if !self.valid(output_lengths, h.each_ref().map(|v| v.len())) {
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
        for (a, &shape) in self.edges.iter().enumerate() {
            let b = (a + 1) % 3;
            let c = (a + 2) % 3;
            for (index, p) in points(shape).enumerate() {
                let value = if active(a, p) {
                    correct(AXES[a], AXES[c], p, dt(b, c, p))
                        - correct(AXES[a], AXES[b], p, dt(c, b, p))
                } else {
                    zero
                };
                sink(a, p, index, value);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tracing_subscriber::fmt::format::FmtSpan;

    fn trace() -> tracing::subscriber::DefaultGuard {
        tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_test_writer()
                .with_span_events(FmtSpan::ENTER | FmtSpan::CLOSE)
                .finish(),
        )
    }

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
        let _trace = trace();
        let cells = [7, 6, 5];
        let spacing = [0.3, 0.7, 1.1];
        let arrange = tracing::info_span!("arrange", ?cells, ?spacing).entered();
        let op = YeeCurl::new(cells, spacing).expect("valid layout");
        let active =
            |a: usize, p: [usize; 3]| (0..3).all(|d| d == a || (p[d] > 0 && p[d] < cells[d]));
        let e = fixture(op.edge_shapes(), 0.1);
        let h = fixture(op.face_shapes(), 0.9);
        let mut ce = zeros(op.face_shapes());
        let mut cth = zeros(op.edge_shapes());
        drop(arrange);
        let act = tracing::info_span!("act").entered();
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
        drop(act);
        let _assert = tracing::info_span!("assert", lhs, rhs).entered();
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
        let _trace = trace();
        let arrange = tracing::info_span!("arrange").entered();
        let op = YeeCurl::new([1, 1, 1], [1.0_f64; 3]).expect("valid layout");
        let e = zeros(op.edge_shapes());
        let h = zeros(op.face_shapes());
        let mut out = [[7.0]; 3];
        let mut transposed = [[-9.0]; 3];
        drop(arrange);
        let (geometry, curl, transpose) = {
            let _act = tracing::info_span!("act").entered();
            let geometry = [
                YeeCurl::new([0, 1, 1], [1.0_f64; 3]).err(),
                YeeCurl::new([usize::MAX, 1, 1], [1.0_f64; 3]).err(),
                YeeCurl::new([1, 1, 1], [f64::NAN, 1.0, 1.0]).err(),
            ];
            let curl = op.curl_into(
                e.each_ref().map(Vec::as_slice),
                out.each_mut().map(<[f64; 1]>::as_mut_slice),
                |_, _| true,
            );
            let transpose = op.transpose_into(
                h.each_ref().map(Vec::as_slice),
                transposed.each_mut().map(<[f64; 1]>::as_mut_slice),
                |_, _| true,
            );
            (geometry, curl, transpose)
        };
        let _assert = tracing::info_span!("assert", ?geometry, ?curl, ?transpose).entered();
        assert_eq!(geometry, [Some(InvalidYeeLayout); 3]);
        assert_eq!(curl, Err(InvalidYeeLayout));
        assert_eq!(transpose, Err(InvalidYeeLayout));
        assert_eq!(out, [[7.0]; 3]);
        assert_eq!(transposed, [[-9.0]; 3]);
    }

    #[test]
    fn signed_incidence_with_projected_walls() {
        let _trace = trace();
        let arrange = tracing::info_span!("arrange").entered();
        let op =
            crate::YeeCurl::new([2; 3], [2.0_f64, 4.0, 8.0]).expect("2-cell rectangular lattice");
        let pec = |a, p: [usize; 3]| p.into_iter().enumerate().all(|(i, n)| a == i || n == 1);
        let mut e = [[0.0; 18]; 3];
        e[2][8] = 8.0; // E_z[1,1,0], sole active excitation.
        e[2][2] = 99.0; // E_z[0,1,0], nonzero PEC-wall edge, projected away.
        let mut h = [[0.0; 12]; 3];
        h[0][4] = 3.0; // H_x[1,0,0].
        h[0][0] = 32.0; // Normal flux at the PEC wall, no active edge contribution.
        let mut curl = [[-314.0; 12]; 3];
        let mut transpose = [[-271.0; 18]; 3];
        drop(arrange);
        {
            let _act = tracing::info_span!("act").entered();
            op.curl_into(
                e.each_ref().map(<[f64; 18]>::as_slice),
                curl.each_mut().map(<[f64; 12]>::as_mut_slice),
                pec,
            )
            .expect("edge to face");
            op.transpose_into(
                h.each_ref().map(<[f64; 12]>::as_slice),
                transpose.each_mut().map(<[f64; 18]>::as_mut_slice),
                pec,
            )
            .expect("face to edge");
        }
        let _assert = tracing::info_span!("assert", ?curl, ?transpose).entered();
        assert_eq!(op.edge_shapes(), [[2, 3, 3], [3, 2, 3], [3, 3, 2]]);
        assert_eq!(op.face_shapes(), [[3, 2, 2], [2, 3, 2], [2, 2, 3]]);
        let mut expected = [[0.0; 12]; 3];
        // Right-hand circulation: +d_y(E_z) on x faces, -d_x(E_z) on y faces.
        expected[0][4] = 2.0; // C_x[1,0,0].
        expected[0][6] = -2.0; // C_x[1,1,0].
        expected[1][2] = -4.0; // C_y[0,1,0].
        expected[1][8] = 4.0; // C_y[1,1,0].
        let mut expected_t = [[0.0; 18]; 3];
        // The H_x[1,0,0] row contains +E_z[1,1,0]/dy - E_y[1,0,1]/dz
        // after the two wall edges are removed.
        expected_t[1][7] = -0.375;
        expected_t[2][8] = 0.75;
        assert_eq!((curl, transpose), (expected, expected_t));
    }
}
