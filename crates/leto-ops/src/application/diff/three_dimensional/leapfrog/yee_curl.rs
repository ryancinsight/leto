//! Rectangular second-order Yee edge/face curl pair.
//!
//! Scalar reference kernel. Grid owners supply geometry; physics owners supply
//! a fixed diagonal edge projection. The same projection must be used in both
//! directions. No electromagnetic policy lives here.
use super::Axis;
use eunomia::RealField;

const AXES: [Axis; 3] = [Axis::X, Axis::Y, Axis::Z];
/// A validated second-order Yee curl layout.
///
/// Component buffers are in x/y/z order, with z varying fastest, then y and
/// x. A periodic layout stores one unique sample per cell, per component or
/// vertex, without duplicate seam planes. Both directions use the same
/// caller-supplied edge projection. The transpose is Euclidean, without
/// material or integration weights.
#[derive(Clone, Copy, Debug)]
pub struct YeeCurl<T, const PERIODIC: bool = false> {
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

#[inline]
fn sample_or_zero<T: Copy>(data: &[T], shape: [usize; 3], p: [usize; 3], zero: T) -> T {
    if (0..3).all(|axis| p[axis] < shape[axis]) {
        data[idx(shape, p)]
    } else {
        zero
    }
}

// Positive Euclidean transpose of the rectangular forward directional
// difference. Contributions outside the ordinary incidence array are zero.
#[inline]
fn transpose_difference<T: RealField, const PERIODIC: bool>(
    sample: impl Fn([usize; 3]) -> T,
    p: [usize; 3],
    axis: usize,
    inverse_spacing: T,
    extent: usize,
    zero: T,
) -> T {
    let lo = if p[axis] == 0 {
        if PERIODIC {
            let mut q = p;
            q[axis] = extent - 1;
            sample(q)
        } else {
            zero
        }
    } else {
        let mut q = p;
        q[axis] -= 1;
        sample(q)
    };
    (lo - sample(p)) * inverse_spacing
}

impl<T: RealField> YeeCurl<T> {
    /// Construct a second-order operator from cell extents and spacings.
    /// # Errors
    /// Rejects zero/overflowing extents, nonfinite/nonpositive spacings, and
    /// spacing reciprocals that are not positive and representable.
    pub fn new(cells: [usize; 3], spacing: [T; 3]) -> Result<Self, InvalidYeeLayout> {
        Self::new_layout(cells, spacing)
    }

    /// Construct a fully periodic torus, wrapping each coordinate independently.
    ///
    /// Sample positions retain the usual edge/face staggering. Duplicate
    /// endpoint planes must not be supplied, even for a one-cell axis.
    /// # Errors
    /// Rejects zero/overflowing extents and invalid spacing.
    pub fn new_periodic(
        cells: [usize; 3],
        spacing: [T; 3],
    ) -> Result<YeeCurl<T, true>, InvalidYeeLayout> {
        YeeCurl::new_layout(cells, spacing)
    }
}

impl<T: RealField, const PERIODIC: bool> YeeCurl<T, PERIODIC> {
    fn new_layout(cells: [usize; 3], spacing: [T; 3]) -> Result<Self, InvalidYeeLayout> {
        let zero = T::from_f64(0.0);
        if cells.contains(&0) || spacing.iter().any(|s| !s.is_finite() || *s <= zero) {
            return Err(InvalidYeeLayout);
        }
        let (edges, faces) = if PERIODIC {
            ([cells; 3], [cells; 3])
        } else {
            let [x, y, z] = cells;
            let (xp, yp, zp) = (
                x.checked_add(1).ok_or(InvalidYeeLayout)?,
                y.checked_add(1).ok_or(InvalidYeeLayout)?,
                z.checked_add(1).ok_or(InvalidYeeLayout)?,
            );
            (
                [[x, yp, zp], [xp, y, zp], [xp, yp, z]],
                [[xp, y, z], [x, yp, z], [x, y, zp]],
            )
        };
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

    /// Vertex extents for the dual divergence of the three edge components.
    #[must_use]
    pub const fn vertex_shape(&self) -> [usize; 3] {
        [self.edges[1][0], self.edges[0][1], self.edges[0][2]]
    }

    /// Apply the negative transpose of the vertex-to-edge gradient to
    /// rectangular edge data, writing one divergence value per vertex.
    ///
    /// Each term is (upper edge − lower edge) divided by axis spacing;
    /// on a torus the lower edge wraps, and on a rectangle an absent exterior
    /// edge contributes zero. This is the topological
    /// incidence with uniform spacing factors, not a wall half-volume
    /// correction or a material Hodge star. It annihilates the unprojected
    /// positive curl transpose at every vertex. If a PEC tangential-edge
    /// projection is applied, that identity only holds at strict interior
    /// vertices: the operator reports, rather than discards, wall residuals.
    /// Use edge displacement/flux with the consumer's material and wall
    /// metric policy; no physical boundary closure is selected here.
    ///
    /// # Errors
    /// Rejects incorrect buffer lengths or an unrepresentable vertex count
    /// before writing any output.
    pub fn dual_divergence_into(
        &self,
        edges: [&[T]; 3],
        out: &mut [T],
    ) -> Result<(), InvalidYeeLayout> {
        let vertices = self.vertex_shape();
        if count(vertices) != Some(out.len())
            || !(0..3).all(|axis| count(self.edges[axis]) == Some(edges[axis].len()))
        {
            return Err(InvalidYeeLayout);
        }
        let zero = T::from_f64(0.0);
        let difference = |axis: usize, p| {
            transpose_difference::<T, PERIODIC>(
                |q| sample_or_zero(edges[axis], self.edges[axis], q, zero),
                p,
                axis,
                self.inv[axis],
                self.edges[axis][axis],
                zero,
            )
        };
        for (target, p) in out.iter_mut().zip(points(vertices)) {
            *target = zero - difference(0, p) - difference(1, p) - difference(2, p);
        }
        Ok(())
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
                let advance = |axis| {
                    let mut q = next(p, axis);
                    if PERIODIC && q[axis] == self.faces[a][axis] {
                        q[axis] = 0;
                    }
                    q
                };
                let positive = (get(c, advance(b)) - get(c, p)) * self.inv[b];
                let negative = (get(b, advance(c)) - get(b, p)) * self.inv[c];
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
        let dt = |a: usize, axis: usize, p: [usize; 3]| {
            transpose_difference::<T, PERIODIC>(
                |q| sample_or_zero(h[a], self.faces[a], q, zero),
                p,
                axis,
                self.inv[axis],
                self.faces[a][axis],
                zero,
            )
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
#[path = "yee_curl/tests.rs"]
mod tests;
