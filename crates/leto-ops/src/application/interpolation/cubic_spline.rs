//! Piecewise cubics. The original constructor retains natural end conditions.
#![cfg_attr(test, allow(clippy::unwrap_used, reason = "test scope"))]
use super::{
    search::{check_bounds, validate_nodes},
    Interpolation1D,
};
use crate::application::linalg::banded::{eliminate, fold, Band};
use eunomia::RealField;
use leto::{LetoError, Result};

// Inspect the three polynomial coefficient buffers in one cache pass.
fn finite_coefficients<T: RealField>(b: &[T], c: &[T], d: &[T]) -> bool {
    b.iter().zip(c).zip(d).fold(true, |ok, ((b, c), d)| {
        ok & b.is_finite() & c.is_finite() & d.is_finite()
    })
}

/// One boundary equation. Periodicity must be selected at both ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CubicEnd<T> {
    /// Zero curvature.
    Natural,
    /// Zero slope.
    Clamped,
    /// Prescribed first derivative.
    First(T),
    /// Prescribed second derivative.
    Second(T),
    /// The two adjacent pieces are one cubic.
    NotAKnot,
    /// Match value, slope and curvature across the seam.
    Periodic,
}

/// A cubic in ascending powers of the offset from each left knot.
#[derive(Debug, Clone)]
pub struct CubicSplineInterpolation<T: RealField> {
    x_data: Vec<T>,
    a: Vec<T>,
    b: Vec<T>,
    c: Vec<T>,
    d: Vec<T>,
}

impl<T: RealField> CubicSplineInterpolation<T> {
    /// Natural spline. Retains the original three-point minimum and arithmetic.
    pub fn new(x_data: Vec<T>, y_data: Vec<T>) -> Result<Self> {
        if x_data.len() < 3 {
            return Err(LetoError::InvalidInput("need at least three nodes".into()));
        }
        Self::construct::<true>(x_data, y_data, CubicEnd::Natural, CubicEnd::Natural)
    }
    /// Construct with explicit end conditions, including two-point data.
    /// Two not-a-knot ends give a line at n=2 and a parabola at n=3.
    pub fn with_ends(
        x_data: Vec<T>,
        a: Vec<T>,
        left: CubicEnd<T>,
        right: CubicEnd<T>,
    ) -> Result<Self> {
        if left == CubicEnd::Natural && right == CubicEnd::Natural {
            return Self::construct::<true>(x_data, a, left, right);
        }
        Self::construct::<false>(x_data, a, left, right)
    }
    fn construct<const NATURAL: bool>(
        x_data: Vec<T>,
        a: Vec<T>,
        left: CubicEnd<T>,
        right: CubicEnd<T>,
    ) -> Result<Self> {
        validate_nodes(&x_data, 2)?;
        let n = x_data.len();
        if n != a.len() || !x_data[0].is_finite() || !x_data[n - 1].is_finite() {
            return Err(LetoError::InvalidInput(
                "expected finite paired data".into(),
            ));
        }
        let two = T::from_f64(2.);
        let three = T::from_f64(3.);
        let mut c = vec![T::ZERO; n];
        let mut b = vec![T::ZERO; n - 1];
        let mut d = vec![T::ZERO; n - 1];
        let h: Vec<_> = if NATURAL {
            vec![]
        } else {
            x_data.windows(2).map(|w| w[1] - w[0]).collect()
        };
        // Independent divisions before the serial recurrence. Multiplying
        // the secant by three after division would change rounding.
        let mut samples_finite = a[n - 1].is_finite();
        for j in 0..n - 1 {
            let width = x_data[j + 1] - x_data[j];
            let delta = a[j + 1] - a[j];
            samples_finite &= a[j].is_finite();
            if NATURAL {
                b[j] = delta / width;
            }
            c[j] = three * delta / width;
        }
        if !samples_finite {
            return Err(LetoError::InvalidInput(
                "expected finite paired data".into(),
            ));
        }
        let mut lower = x_data[1] - x_data[0];
        let mut previous = c[0];
        c[0] = T::ZERO;
        // Stream the natural system into its final buffers. Each diagonal
        // is twice the sum of its widths. Preserve the original arithmetic
        // for both the diagonal and the scaled divided differences.
        let mut reduced = (T::ZERO, T::ZERO);
        for i in 1..n - 1 {
            let upper = x_data[i + 1] - x_data[i];
            let current = c[i];
            let rhs = current - previous;
            if NATURAL {
                let diag = two * (x_data[i + 1] - x_data[i - 1]);
                reduced = eliminate::<T, true>(lower, diag, upper, rhs, reduced, i)?;
                d[i] = reduced.0;
                c[i] = reduced.1;
            } else {
                c[i] = rhs;
            }
            lower = upper;
            previous = current;
        }
        if !NATURAL {
            if left == CubicEnd::Periodic || right == CubicEnd::Periodic {
                let m = n - 1;
                if left != right || (a[0] - a[m]).abs() > T::from_f64(1e-15) * (T::ONE + a[m].abs())
                {
                    return Err(LetoError::InvalidInput("periodic ends must match".into()));
                }
                let mut mat = Band::new(m, 2)?;
                for i in 0..m {
                    let prev = (i + m - 1) % m;
                    let r = fold(i, m);
                    mat.add(r, fold(prev, m), h[prev])?;
                    mat.add(r, r, two * (h[prev] + h[i]))?;
                    mat.add(r, fold((i + 1) % m, m), h[i])?;
                    b[r] = if i == 0 {
                        three * ((a[1] - a[0]) / h[0] - (a[m] - a[prev]) / h[prev])
                    } else {
                        c[i]
                    };
                }
                mat.factor()?.solve(&mut b)?;
                for i in 0..n {
                    c[i] = b[fold(i % m, m)];
                }
            } else if n == 3 && left == CubicEnd::NotAKnot && right == left {
                c.fill(((a[2] - a[1]) / h[1] - (a[1] - a[0]) / h[0]) / (h[0] + h[1]));
            } else if n >= 4 && left == CubicEnd::NotAKnot && right == left {
                // Eliminate the third derivative constraints in slope form.
                // Curvature differences amplify roundoff at a short penultimate interval.
                let slope = |i: usize| (a[i + 1] - a[i]) / h[i];
                let mut mat = Band::new(n, 1)?;
                for i in 1..n - 1 {
                    mat.add(i, i - 1, h[i])?;
                    mat.add(i, i, two * (h[i - 1] + h[i]))?;
                    mat.add(i, i + 1, h[i - 1])?;
                    c[i] = three * (h[i] * slope(i - 1) + h[i - 1] * slope(i));
                }
                for (i, j, p, q) in [(0, 1, 0, 1), (n - 1, n - 2, n - 2, n - 3)] {
                    let span = h[p] + h[q];
                    mat.add(i, i, h[q])?;
                    mat.add(i, j, span)?;
                    c[i] = ((h[p] + two * span) * h[q] * slope(p) + h[p] * h[p] * slope(q)) / span;
                }
                mat.factor()?.solve(&mut c)?;
                for i in 0..n - 1 {
                    b[i] = c[i];
                    let v = (c[i] + c[i + 1] - two * slope(i)) / h[i];
                    d[i] = v / h[i];
                    c[i] = (slope(i) - b[i]) / h[i] - v;
                }
                c.truncate(n - 1);
                if !finite_coefficients(&b, &c, &d) {
                    return Err(LetoError::NumericalBreakdown("nonfinite slope".into()));
                }
                return Ok(Self { x_data, a, b, c, d });
            } else {
                let mut mat = Band::new(n, 2)?;
                for i in 1..n - 1 {
                    mat.add(i, i - 1, h[i - 1])?;
                    mat.add(i, i, two * (h[i - 1] + h[i]))?;
                    mat.add(i, i + 1, h[i])?;
                }
                for (i, j, side) in [(0, 1, left), (n - 1, n - 2, right)] {
                    let step = x_data[j] - x_data[i];
                    let slope = (a[j] - a[i]) / step;
                    match side {
                        CubicEnd::NotAKnot if n >= 3 => {
                            let k = if i == 0 { 2 } else { n - 3 };
                            let next = x_data[k] - x_data[j];
                            mat.add(i, i, next)?;
                            mat.add(i, j, -(step + next))?;
                            mat.add(i, k, step)?;
                        }
                        CubicEnd::Natural | CubicEnd::Second(_) => {
                            mat.add(i, i, T::ONE)?;
                            if let CubicEnd::Second(v) = side {
                                c[i] = v / two;
                            }
                        }
                        _ => {
                            let v = match side {
                                CubicEnd::First(v) => v,
                                CubicEnd::Clamped => T::ZERO,
                                _ => slope,
                            };
                            mat.add(i, i, two * step)?;
                            mat.add(i, j, step)?;
                            c[i] = three * (slope - v);
                        }
                    }
                }
                mat.factor()?.solve(&mut c)?;
            }
        }
        let mut next = T::ZERO;
        let mut coefficients_finite = c[n - 1].is_finite();
        for j in (0..n - 1).rev() {
            if NATURAL {
                next = c[j] - d[j] * next;
                c[j] = next;
            }
            let width = x_data[j + 1] - x_data[j];
            b[j] = (if NATURAL {
                b[j]
            } else {
                (a[j + 1] - a[j]) / width
            }) - width * (c[j + 1] + two * c[j]) / three;
            d[j] = (c[j + 1] - c[j]) / (three * width);
            coefficients_finite &= b[j].is_finite() & c[j].is_finite() & d[j].is_finite();
        }
        if !coefficients_finite {
            return Err(LetoError::NumericalBreakdown(
                "nonfinite spline coefficient".into(),
            ));
        }
        c.truncate(n - 1);
        Ok(Self { x_data, a, b, c, d })
    }
    /// Analytic derivative. Order zero returns the spline itself. At knots
    /// the right piece wins except at the final endpoint.
    pub fn derivative(&self, x: T, order: usize) -> Result<T> {
        let (lo, hi) = self.bounds();
        check_bounds(x, lo, hi)?;
        self.extrapolate(x, order)
    }
    /// Explicit polynomial continuation beyond either end, without wrapping.
    pub fn extrapolate(&self, x: T, order: usize) -> Result<T> {
        if !x.is_finite() {
            return Err(LetoError::InvalidInput("nonfinite query".into()));
        }
        let i = self
            .x_data
            .partition_point(|&v| v <= x)
            .saturating_sub(1)
            .min(self.b.len() - 1);
        let t = x - self.x_data[i];
        Ok(match order {
            0 => self.a[i] + t * (self.b[i] + t * (self.c[i] + t * self.d[i])),
            1 => self.b[i] + t * (T::from_f64(2.) * self.c[i] + t * T::from_f64(3.) * self.d[i]),
            2 => T::from_f64(2.) * self.c[i] + t * T::from_f64(6.) * self.d[i],
            3 => T::from_f64(6.) * self.d[i],
            _ => T::ZERO,
        })
    }
    /// Signed integral over a bounded interval, using a local expansion at
    /// each segment's lower limit to avoid subtracting large primitives.
    pub fn integrate(&self, a: T, b: T) -> Result<T> {
        if b < a {
            return Ok(-self.integrate(b, a)?);
        }
        self.derivative(a, 0)?;
        self.derivative(b, 0)?;
        let mut sum = T::ZERO;
        for (i, w) in self.x_data.windows(2).enumerate() {
            if w[1] <= a {
                continue;
            }
            if w[0] >= b {
                break;
            }
            let lo = if a > w[0] { a } else { w[0] };
            let hi = if b < w[1] { b } else { w[1] };
            let u = lo - w[0];
            let v = hi - w[0];
            sum += (hi - lo)
                * (self.a[i]
                    + self.b[i] * (u + v) / T::from_f64(2.)
                    + self.c[i] * (u * u + u * v + v * v) / T::from_f64(3.)
                    + self.d[i] * (u + v) * (u * u + v * v) / T::from_f64(4.));
        }
        Ok(sum)
    }
}
impl<T: RealField> Interpolation1D<T> for CubicSplineInterpolation<T> {
    fn interpolate(&self, x: T) -> Result<T> {
        self.derivative(x, 0)
    }
    fn bounds(&self) -> (T, T) {
        (self.x_data[0], self.x_data[self.x_data.len() - 1])
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reproduces_linear_function() {
        let xs: Vec<f64> = (0..=5).map(|i| i as f64).collect();
        let ys: Vec<f64> = xs.clone();
        let s = CubicSplineInterpolation::new(xs, ys).unwrap();
        for xi in [0.3_f64, 1.7, 4.5] {
            assert!((s.interpolate(xi).unwrap() - xi).abs() < 1e-10, "x={xi}");
        }
    }

    #[test]
    fn nodes_reproduced_exactly() {
        let xs = vec![0.0_f64, 1.0, 2.0, 3.0];
        let ys = vec![0.0_f64, 1.0, 4.0, 9.0];
        let s = CubicSplineInterpolation::new(xs.clone(), ys.clone()).unwrap();
        for (&xi, &yi) in xs.iter().zip(ys.iter()) {
            assert!((s.interpolate(xi).unwrap() - yi).abs() < 1e-10, "xi={xi}");
        }
    }
}
