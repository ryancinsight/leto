use super::super::super::coefficients::staggered_first_derivative_coefficients;
use super::{count, InvalidYeeLayout, RealField, YeeCurl};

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

    /// Construct a fourth-order periodic torus using Leto's staggered taps.
    ///
    /// At least four unique cells are required on every axis, so no two
    /// taps of one directional difference alias the same periodic sample.
    /// # Errors
    /// Rejects short or overflowing extents and invalid spacing.
    pub fn new_periodic_fourth_order(
        cells: [usize; 3],
        spacing: [T; 3],
    ) -> Result<YeeCurl<T, true, 2>, InvalidYeeLayout> {
        YeeCurl::new_layout(cells, spacing)
    }
}

impl<T: RealField, const PERIODIC: bool, const HALF_ORDER: usize> YeeCurl<T, PERIODIC, HALF_ORDER> {
    fn new_layout(cells: [usize; 3], spacing: [T; 3]) -> Result<Self, InvalidYeeLayout> {
        let zero = T::from_f64(0.0);
        if cells.contains(&0) || spacing.iter().any(|s| !s.is_finite() || *s <= zero) {
            return Err(InvalidYeeLayout);
        }
        let taps = if HALF_ORDER == 1 {
            [T::from_f64(1.0); HALF_ORDER]
        } else {
            if !PERIODIC || HALF_ORDER != 2 || cells.iter().any(|&size| size < 2 * HALF_ORDER) {
                return Err(InvalidYeeLayout);
            }
            let shared = staggered_first_derivative_coefficients::<T>(HALF_ORDER)
                .map_err(|_| InvalidYeeLayout)?;
            shared.taps().try_into().map_err(|_| InvalidYeeLayout)?
        };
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
        Ok(Self {
            edges,
            faces,
            inv,
            taps,
        })
    }
}
