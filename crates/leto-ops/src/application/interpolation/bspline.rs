//! Local Cox–de Boor rows and direct B-spline interpolation.
use super::{
    search::{check_bounds, validate_nodes},
    Interpolation1D,
};
use crate::application::linalg::banded::{fold, Band, BandLu};
use leto::{LetoError, Result};

/// Boundary rows for interpolation. Derivative pairs are (order, value).
#[derive(Debug, Clone, Copy)]
pub enum SplineBoundary<'a> {
    /// Use not-a-knot interior knots, or exactly the supplied knot vector.
    NotAKnot,
    /// Match derivatives through degree minus one at the seam.
    Periodic,
    /// Specify derivative rows. With the default augmented knots, supply
    /// exactly degree minus one conditions across both ends.
    Ends(&'a [(usize, f64)], &'a [(usize, f64)]),
}

/// Scalar binary64 B-spline. Evaluate componentwise for vector or complex data.
#[derive(Clone, Debug)]
pub struct BSpline {
    knots: Vec<f64>,
    coefficients: Vec<f64>,
    degree: usize,
}

pub(super) fn invalid(msg: &str) -> LetoError {
    LetoError::InvalidInput(msg.into())
}
pub(super) fn dimension(t: &[f64], k: usize) -> Result<usize> {
    if k >= t.len() / 2 || !t.iter().all(|v| v.is_finite()) || t.windows(2).any(|p| p[1] < p[0]) {
        return Err(invalid("invalid knot count, degree or order"));
    }
    let n = t.len() - k - 1;
    if t[k] >= t[n] {
        return Err(invalid("empty spline interval"));
    }
    Ok(n)
}

/// Return the first active coefficient and overwrite k+1 local weights.
/// Differentiate the final nu recurrence levels. Equal knots contribute
/// zero rather than dividing by zero.
pub(super) fn basis(t: &[f64], k: usize, x: f64, nu: usize, w: &mut [f64]) -> usize {
    let n = t.len() - k - 1;
    let mut span = t
        .partition_point(|&v| v <= x)
        .saturating_sub(1)
        .clamp(k, n - 1);
    // A degree-zero interpolant stores a point value at the final knot.
    // Its primitive inherits the extra knot, but must approach the endpoint
    // along the last nonempty span. The same applies to exterior repeats
    // when continuing a polynomial outside the base interval.
    if k > 0 && t[span] == t[span + 1] {
        span = if x < t[k] {
            t.partition_point(|&v| v <= t[k]) - 1
        } else {
            t.partition_point(|&v| v < t[n]) - 1
        };
    }
    w[..=k].fill(0.);
    if nu > k {
        return span - k;
    }
    w[0] = 1.;
    for j in 1..=k {
        for r in (0..=j).rev() {
            let i = span - j + r;
            let a = t[i + j] - t[i];
            let b = t[i + j + 1] - t[i + 1];
            let l = if r == 0 || a == 0. { 0. } else { w[r - 1] / a };
            let h = if r == j || b == 0. { 0. } else { w[r] / b };
            w[r] = if j > k - nu {
                j as f64 * (l - h)
            } else {
                (x - t[i]) * l + (t[i + j + 1] - x) * h
            };
        }
    }
    span - k
}

pub(super) fn default_knots(x: &[f64], k: usize) -> Result<Vec<f64>> {
    let n = x.len();
    if n <= k {
        return Err(invalid("insufficient nodes for degree"));
    }
    if k == 0 {
        let mut t = x.to_vec();
        t.push(x[n - 1]);
        return Ok(t);
    }
    let mut t = Vec::with_capacity(n + k + 1);
    t.resize(k + 1, x[0]);
    let skip = k.div_ceil(2);
    if k % 2 == 1 {
        t.extend_from_slice(&x[skip..n - skip]);
    } else {
        t.extend(
            x.windows(2)
                .skip(skip)
                .take(n - 1 - 2 * skip)
                .map(|p| p[0].midpoint(p[1])),
        );
    }
    t.extend(std::iter::repeat_n(x[n - 1], k + 1));
    Ok(t)
}
pub(super) fn augmented(x: &[f64], k: usize) -> Vec<f64> {
    let mut t = Vec::with_capacity(x.len() + 2 * k);
    t.resize(k, x[0]);
    t.extend_from_slice(x);
    t.extend(std::iter::repeat_n(x[x.len() - 1], k));
    t
}
fn periodic_knots(x: &[f64], k: usize) -> Vec<f64> {
    let m = x.len() - 1;
    let mut t = augmented(x, k);
    if k.is_multiple_of(2) {
        for i in 1..m {
            t[k + i] = x[i - 1].midpoint(x[i]);
        }
    }
    for i in 1..=k {
        let j = (i - 1) % m;
        t[k - i] = t[k - i + 1] - (t[k + m - j] - t[k + m - j - 1]);
        t[k + m + i] = t[k + m + i - 1] + (t[k + j + 1] - t[k + j]);
    }
    t
}

/// Row equilibration keeps high derivative orders from dominating pivoting.
fn put_row(mat: &mut Band<f64>, row: usize, start: usize, w: &[f64], rhs: &mut f64) -> Result<()> {
    let scale = w.iter().map(|a| a.abs()).fold(0., f64::max);
    if scale == 0. || !scale.is_finite() {
        return Err(invalid("empty collocation row"));
    }
    for (j, &v) in w.iter().enumerate() {
        mat.add(row, start + j, v / scale)?;
    }
    *rhs /= scale;
    Ok(())
}
pub(super) fn axis_factor(x: &[f64], t: &[f64], k: usize) -> Result<BandLu<f64>> {
    let mut a = Band::new(x.len(), k)?;
    let mut w = vec![0.; k + 1];
    for (i, &q) in x.iter().enumerate() {
        let start = basis(t, k, q, 0, &mut w);
        for (j, &v) in w.iter().enumerate() {
            a.add(i, start + j, v)?;
        }
    }
    a.factor()
}
fn periodic_fit(x: &[f64], y: &[f64], t: &[f64], k: usize) -> Result<Vec<f64>> {
    let m = x.len() - 1;
    let mut w = vec![0.; k + 1];
    // Periodic translates share coefficients. On a short grid, the two
    // endpoint values may differ by the accepted input tolerance. A constant
    // offset per period preserves all positive derivatives in that case.
    let offset = if m < k { y[m] - y[0] } else { 0. };
    let mut a = Band::new(m, 2 * k)?;
    let mut b = vec![0.; m];
    for i in 0..m {
        let start = basis(t, k, x[i], 0, &mut w);
        let r = fold(i, m);
        b[r] = y[i];
        for (j, &v) in w.iter().enumerate() {
            let col = start + j;
            a.add(r, fold(col % m, m), v)?;
            b[r] -= v * offset * (col / m) as f64;
        }
    }
    a.factor()?.solve(&mut b)?;
    Ok((0..m + k)
        .map(|j| b[fold(j % m, m)] + offset * (j / m) as f64)
        .collect())
}

impl BSpline {
    /// Construct from a full nondecreasing knot vector and exactly n coefficients.
    pub fn new(knots: Vec<f64>, coefficients: Vec<f64>, degree: usize) -> Result<Self> {
        if dimension(&knots, degree)? != coefficients.len()
            || !coefficients.iter().all(|v| v.is_finite())
        {
            return Err(invalid("invalid B-spline coefficients"));
        }
        Ok(Self {
            knots,
            coefficients,
            degree,
        })
    }
    /// Full knot vector, including exterior knots.
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }
    /// Coefficients in increasing basis order.
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }
    /// Polynomial degree.
    pub fn degree(&self) -> usize {
        self.degree
    }
    /// Interpolate paired data using pivoted band LU. A custom vector includes
    /// both exterior knot sets. Periodic data use translated knots and must
    /// agree at the seam to relative tolerance 1e-5 (SciPy compatibility).
    pub fn fit(
        x: &[f64],
        y: &[f64],
        k: usize,
        knots: Option<&[f64]>,
        bc: SplineBoundary<'_>,
    ) -> Result<Self> {
        validate_nodes(x, if k == 0 { 1 } else { 2 })?;
        let n = x.len();
        if n != y.len() || !x.iter().chain(y).all(|v| v.is_finite()) || k > isize::MAX as usize / 32
        {
            return Err(invalid("invalid degree or data"));
        }
        let (left, right) = match bc {
            SplineBoundary::Ends(l, r) => (l, r),
            SplineBoundary::Periodic => {
                if knots.is_some() || (y[0] - y[n - 1]).abs() > 1e-5 * y[n - 1].abs() {
                    return Err(invalid("invalid periodic data or knots"));
                }
                if k > 1 {
                    let t = periodic_knots(x, k);
                    let c = periodic_fit(x, y, &t, k)?;
                    return Self::new(t, c, k);
                }
                (&[][..], &[][..])
            }
            SplineBoundary::NotAKnot => (&[][..], &[][..]),
        };
        let count = left.len() + right.len();
        if (k == 0 && knots.is_some()) || (k < 2 && count > 0) {
            return Err(invalid("unsupported low-degree constraints"));
        }
        let t = if let Some(v) = knots {
            v.to_vec()
        } else if count == 0 {
            default_knots(x, k)?
        } else {
            if count + 1 != k {
                return Err(invalid("incorrect derivative count"));
            }
            augmented(x, k)
        };
        let size = dimension(&t, k)?;
        if size != n + count || x[0] < t[k] || x[n - 1] > t[size] {
            return Err(invalid("inconsistent interpolation knots"));
        }
        if k == 0 {
            return Self::new(t, y.to_vec(), k);
        }
        if count == 0 {
            let mut c = y.to_vec();
            axis_factor(x, &t, k)?.solve(&mut c)?;
            return Self::new(t, c, k);
        }
        let mut a = Band::new(size, k)?;
        let mut b = vec![0.; size];
        let mut w = vec![0.; k + 1];
        let rows = left
            .iter()
            .map(|&(d, v)| (x[0], d, v))
            .chain(x.iter().zip(y).map(|(&q, &v)| (q, 0, v)))
            .chain(right.iter().map(|&(d, v)| (x[n - 1], d, v)));
        for (r, (q, d, v)) in rows.enumerate() {
            if d > k || (d == 0 && (r < left.len() || r >= left.len() + n)) || !v.is_finite() {
                return Err(invalid("invalid derivative order or value"));
            }
            let start = basis(&t, k, q, d, &mut w);
            b[r] = v;
            put_row(&mut a, r, start, &w, &mut b[r])?;
        }
        a.factor()?.solve(&mut b)?;
        Self::new(t, b, k)
    }
    /// Sparse design row for a value or derivative. Returns the first
    /// coefficient index and writes exactly degree+1 local weights.
    /// Supply reusable storage of at least that length.
    pub fn basis_into(&self, x: f64, order: usize, weights: &mut [f64]) -> Result<usize> {
        let (lo, hi) = self.bounds();
        check_bounds(x, lo, hi)?;
        if !x.is_finite() || weights.len() <= self.degree {
            return Err(invalid("invalid basis query or workspace"));
        }
        Ok(basis(&self.knots, self.degree, x, order, weights))
    }
    /// Evaluate the indicated derivative in the base interval.
    pub fn derivative(&self, x: f64, order: usize) -> Result<f64> {
        let (a, b) = self.bounds();
        check_bounds(x, a, b)?;
        self.extrapolate(x, order)
    }
    /// Explicit polynomial continuation using the first or last active piece.
    pub fn extrapolate(&self, x: f64, order: usize) -> Result<f64> {
        if !x.is_finite() {
            return Err(invalid("nonfinite query"));
        }
        let mut stack = [0.; 16];
        let mut heap;
        let w = if self.degree < 16 {
            &mut stack[..=self.degree]
        } else {
            heap = vec![0.; self.degree + 1];
            &mut heap[..]
        };
        let start = basis(&self.knots, self.degree, x, order, w);
        Ok(w.iter()
            .zip(&self.coefficients[start..])
            .map(|(u, v)| u * v)
            .sum())
    }
    /// Raise the degree once, fixing the integration constant to zero on
    /// the left for clamped knots. Differences work for exterior knots too.
    pub fn antiderivative(&self) -> Result<Self> {
        let k = self.degree + 1;
        let t = &self.knots;
        let mut c = vec![0.; self.coefficients.len() + 1];
        for (i, &v) in self.coefficients.iter().enumerate() {
            c[i + 1] = c[i] + v * (t[i + k] - t[i]) / k as f64;
        }
        Self::new(augmented(t, 1), c, k)
    }
    /// Signed definite integral on the base interval.
    pub fn integrate(&self, a: f64, b: f64) -> Result<f64> {
        let p = self.antiderivative()?;
        Ok(p.interpolate(b)? - p.interpolate(a)?)
    }
}
impl Interpolation1D<f64> for BSpline {
    fn interpolate(&self, x: f64) -> Result<f64> {
        self.derivative(x, 0)
    }
    fn bounds(&self) -> (f64, f64) {
        (self.knots[self.degree], self.knots[self.coefficients.len()])
    }
}
