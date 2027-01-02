//! Second-order curl pair on the edges and faces of a Cartesian cell complex.

use eunomia::RealField;

/// Location of a vector component parallel to its axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YeeLocation {
    /// Cell edges: centered on the component axis, nodal on transverse axes.
    Edge,
    /// Cell faces: nodal on the component axis, centered on transverse axes.
    Face,
}

/// Construction or application failure for the staggered curl pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YeeCurlError {
    /// Cell counts must be positive and component sizes must fit in `usize`.
    Shape,
    /// Spacing and its inverse must be finite and strictly positive.
    Spacing,
    /// An input component length or output axis does not match the layout.
    Component,
}

#[derive(Clone, Copy, Debug)]
struct Layout {
    shape: [usize; 3],
    strides: [usize; 3],
    len: usize,
}

impl Layout {
    fn new(shape: [usize; 3]) -> Result<Self, YeeCurlError> {
        let plane = shape[0].checked_mul(shape[1]).ok_or(YeeCurlError::Shape)?;
        let len = plane.checked_mul(shape[2]).ok_or(YeeCurlError::Shape)?;
        Ok(Self {
            shape,
            strides: [1, shape[0], plane],
            len,
        })
    }

    #[inline]
    fn index(self, [x, y, z]: [usize; 3]) -> usize {
        x + y * self.strides[1] + z * self.strides[2]
    }
}

/// A matrix-free curl and transpose for the zero-tangential edge subspace.
///
/// Edge-to-face applies the oriented boundary of each face divided by the
/// transverse spacings. Its transpose updates only unconstrained edges.
/// On that subspace, `<Ce,h> = <e,Cᵀh>`; no ghost arrays are required.
#[derive(Clone, Copy, Debug)]
pub struct YeeCurl3D<T> {
    cells: [usize; 3],
    edges: [Layout; 3],
    faces: [Layout; 3],
    inverse_spacing: [T; 3],
}

impl<T: RealField> YeeCurl3D<T> {
    /// Prepare packed x-fastest component layouts and inverse spacings.
    ///
    /// # Errors
    /// Returns a shape or spacing error for invalid or unrepresentable geometry.
    pub fn new(cells: [usize; 3], spacing: [T; 3]) -> Result<Self, YeeCurlError> {
        if cells.contains(&0) || cells.contains(&usize::MAX) {
            return Err(YeeCurlError::Shape);
        }
        let inverse_spacing = spacing.map(|h| T::ONE / h);
        if spacing
            .into_iter()
            .chain(inverse_spacing)
            .any(|v| !v.is_finite() || v <= T::ZERO)
        {
            return Err(YeeCurlError::Spacing);
        }
        let [x, y, z] = cells;
        let edges = [
            Layout::new([x, y + 1, z + 1])?,
            Layout::new([x + 1, y, z + 1])?,
            Layout::new([x + 1, y + 1, z])?,
        ];
        let faces = [
            Layout::new([x + 1, y, z])?,
            Layout::new([x, y + 1, z])?,
            Layout::new([x, y, z + 1])?,
        ];
        Ok(Self {
            cells,
            edges,
            faces,
            inverse_spacing,
        })
    }

    /// Cell counts in x, y, z order.
    #[must_use]
    pub const fn cells(&self) -> [usize; 3] {
        self.cells
    }

    /// Packed array sizes for x, y, z components.
    #[must_use]
    pub fn lengths(&self, location: YeeLocation) -> [usize; 3] {
        self.layouts(location).map(|layout| layout.len)
    }

    /// Component extents for x, y, z components in axis order.
    #[must_use]
    pub fn shapes(&self, location: YeeLocation) -> [[usize; 3]; 3] {
        self.layouts(location).map(|layout| layout.shape)
    }

    /// Packed index of a component sample, or `None` outside the layout.
    #[must_use]
    pub fn index(&self, location: YeeLocation, axis: usize, p: [usize; 3]) -> Option<usize> {
        let layout = *self.layouts(location).get(axis)?;
        p.into_iter()
            .zip(layout.shape)
            .all(|(i, n)| i < n)
            .then(|| layout.index(p))
    }

    /// Whether an edge is tangential to an outer wall.
    #[must_use]
    pub fn is_wall_edge(&self, axis: usize, p: [usize; 3]) -> bool {
        (0..3).any(|i| i != axis && (p[i] == 0 || p[i] == self.cells[i]))
    }

    /// Visit the curl of the edge field on every face of one component.
    ///
    /// # Errors
    /// Returns a component error before visiting any face for invalid extents.
    #[inline]
    pub fn edge_to_face(
        &self,
        edges: [&[T]; 3],
        axis: usize,
        visit: impl FnMut([usize; 3], usize, T),
    ) -> Result<(), YeeCurlError> {
        self.apply::<false>(edges, axis, visit)
    }

    /// Visit the transposed curl of the face field on unconstrained edges.
    ///
    /// # Errors
    /// Returns a component error before visiting any edge for invalid extents.
    #[inline]
    pub fn face_to_edge(
        &self,
        faces: [&[T]; 3],
        axis: usize,
        visit: impl FnMut([usize; 3], usize, T),
    ) -> Result<(), YeeCurlError> {
        self.apply::<true>(faces, axis, visit)
    }

    /// Evaluate the divergence of a face field at a cell center.
    ///
    /// # Errors
    /// Returns a component error for an invalid cell or face field extent.
    #[inline]
    pub fn face_divergence(&self, faces: [&[T]; 3], cell: [usize; 3]) -> Result<T, YeeCurlError> {
        self.validate(faces, YeeLocation::Face)?;
        if !(0..3).all(|axis| cell[axis] < self.cells[axis]) {
            return Err(YeeCurlError::Component);
        }
        let mut div = T::ZERO;
        for (axis, (layout, field)) in self.faces.into_iter().zip(faces).enumerate() {
            let i = layout.index(cell);
            div += (field[i + layout.strides[axis]] - field[i]) * self.inverse_spacing[axis];
        }
        Ok(div)
    }

    fn layouts(&self, location: YeeLocation) -> &[Layout; 3] {
        match location {
            YeeLocation::Edge => &self.edges,
            YeeLocation::Face => &self.faces,
        }
    }

    fn validate(&self, input: [&[T]; 3], location: YeeLocation) -> Result<(), YeeCurlError> {
        if input.map(<[T]>::len) == self.lengths(location) {
            Ok(())
        } else {
            Err(YeeCurlError::Component)
        }
    }

    #[inline]
    fn apply<const TRANSPOSE: bool>(
        &self,
        input: [&[T]; 3],
        axis: usize,
        mut visit: impl FnMut([usize; 3], usize, T),
    ) -> Result<(), YeeCurlError> {
        let (source, target, location) = if TRANSPOSE {
            (&self.faces, &self.edges, YeeLocation::Face)
        } else {
            (&self.edges, &self.faces, YeeLocation::Edge)
        };
        self.validate(input, location)?;
        let output = *target.get(axis).ok_or(YeeCurlError::Component)?;
        let b = (axis + 1) % 3;
        let c = (axis + 2) % 3;
        let from_c = source[c];
        let from_b = source[b];
        let stride_b = from_c.strides[b];
        let stride_c = from_b.strides[c];
        let (field_c, field_b) = (input[c], input[b]);
        let (inv_b, inv_c) = (self.inverse_spacing[b], self.inverse_spacing[c]);
        let start = core::array::from_fn::<_, 3, _>(|i| usize::from(TRANSPOSE && i != axis));
        let end = core::array::from_fn::<_, 3, _>(|i| output.shape[i] - start[i]);

        for z in start[2]..end[2] {
            for y in start[1]..end[1] {
                let p = [0, y, z];
                let row_c = from_c.index(p);
                let row_b = from_b.index(p);
                let row_out = output.index(p);
                for x in start[0]..end[0] {
                    let i = row_c + x;
                    let j = row_b + x;
                    let (d_b, d_c) = if TRANSPOSE {
                        (
                            field_c[i] - field_c[i - stride_b],
                            field_b[j] - field_b[j - stride_c],
                        )
                    } else {
                        (
                            field_c[i + stride_b] - field_c[i],
                            field_b[j + stride_c] - field_b[j],
                        )
                    };
                    visit([x, y, z], row_out + x, d_b * inv_b - d_c * inv_c);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_transpose_matches_inner_product_and_curl_is_solenoidal() -> Result<(), YeeCurlError> {
        let cells = [7, 5, 4];
        let pair = YeeCurl3D::new(cells, [0.17, 0.38, 0.81])?;
        let mut edges = pair.lengths(YeeLocation::Edge).map(|n| vec![0.0; n]);
        let faces = pair.lengths(YeeLocation::Face).map(|n| {
            let mut state = 0.711_f64;
            (0..n)
                .map(|_| {
                    state = (state * 3.73).fract();
                    2.0 * state - 1.0
                })
                .collect::<Vec<_>>()
        });
        for (axis, (shape, field)) in pair
            .shapes(YeeLocation::Edge)
            .into_iter()
            .zip(&mut edges)
            .enumerate()
        {
            for z in 0..shape[2] {
                for y in 0..shape[1] {
                    for x in 0..shape[0] {
                        let p = [x, y, z];
                        if !pair.is_wall_edge(axis, p) {
                            let i = pair
                                .index(YeeLocation::Edge, axis, p)
                                .ok_or(YeeCurlError::Component)?;
                            let arg = [x, y, z, axis]
                                .map(|v| f64::from(u32::try_from(v).unwrap_or_default()));
                            field[i] = (arg[0] + 1.7 * arg[1] + 0.9 * arg[2] + arg[3]).sin();
                        }
                    }
                }
            }
        }
        let mut ce = pair.lengths(YeeLocation::Face).map(|n| vec![0.0; n]);
        let mut projected = 0.0;
        for (axis, values) in ce.iter_mut().enumerate() {
            pair.edge_to_face([&edges[0], &edges[1], &edges[2]], axis, |_, i, v| {
                values[i] = v
            })?;
            pair.face_to_edge([&faces[0], &faces[1], &faces[2]], axis, |_, i, v| {
                projected += edges[axis][i] * v
            })?;
        }
        let primal: f64 = ce
            .iter()
            .zip(faces)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| x * y))
            .sum();
        assert!((primal - projected).abs() < 2e-13);
        for z in 0..cells[2] {
            for y in 0..cells[1] {
                for x in 0..cells[0] {
                    assert!(
                        pair.face_divergence([&ce[0], &ce[1], &ce[2]], [x, y, z])?
                            .abs()
                            < 2e-14
                    );
                }
            }
        }
        Ok(())
    }
}
