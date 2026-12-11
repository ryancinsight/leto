use eunomia::RealField;

/// Parity of nodal data reflected across one flat wall.
///
/// An odd wall also fixes its nodal plane to zero; an even wall retains the
/// plane. The field owner chooses the parity appropriate to its equations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YeeWall {
    /// Reflect the coordinate and negate the sample; fix the wall node to zero.
    Odd,
    /// Reflect the coordinate without changing the sample's sign.
    Even,
}

impl YeeWall {
    #[inline]
    fn sign<T: RealField>(self, sample: T) -> T {
        match self {
            Self::Odd => T::from_f64(0.0) - sample,
            Self::Even => sample,
        }
    }
}

#[inline]
pub(super) fn forward<T: RealField, const N: usize>(
    taps: &[T; N],
    walls: [YeeWall; 2],
    cells: usize,
    center: usize,
    mut sample: impl FnMut(usize) -> T,
) -> T {
    let zero = T::from_f64(0.0);
    let mut nodal = |q| match q {
        0 if walls[0] == YeeWall::Odd => zero,
        q if q == cells && walls[1] == YeeWall::Odd => zero,
        q => sample(q),
    };
    let mut sum = zero;
    for (r, &tap) in taps.iter().enumerate() {
        let high = if r < cells - center {
            nodal(center + 1 + r)
        } else {
            // Reflect without calculating a potentially overflowing exterior index.
            walls[1].sign(nodal(cells - (r - (cells - center - 1))))
        };
        let low = if center >= r {
            nodal(center - r)
        } else {
            walls[0].sign(nodal(r - center))
        };
        if N == 1 {
            return high - low;
        }
        sum += (high - low) * tap;
    }
    sum
}

#[inline]
pub(super) fn transpose<T: RealField, const N: usize>(
    taps: &[T; N],
    walls: [YeeWall; 2],
    cells: usize,
    node: usize,
    mut sample: impl FnMut(usize) -> T,
) -> T {
    let zero = T::from_f64(0.0);
    let from_upper = cells - node;
    if (node == 0 && walls[0] == YeeWall::Odd) || (from_upper == 0 && walls[1] == YeeWall::Odd) {
        return zero;
    }
    let mut sum = zero;
    for (r, &tap) in taps.iter().enumerate() {
        let left = if node > r { sample(node - r - 1) } else { zero };
        let right = if r < from_upper {
            sample(node + r)
        } else {
            zero
        };
        if N == 1 {
            return left - right;
        }
        let mut difference = left - right;
        // The forward low tap reflected from virtual node -node.
        if node > 0 && node <= r {
            difference -= walls[0].sign(sample(r - node));
        }
        // The forward high tap reflected from virtual node cells + from_upper.
        if from_upper > 0 && from_upper <= r {
            difference += walls[1].sign(sample(cells - (r + 1 - from_upper)));
        }
        sum += difference * tap;
    }
    sum
}
