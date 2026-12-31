//! Row-streaming QR of the weighted, locally supported design.
use super::{
    bspline::{basis, dimension, invalid},
    BSpline,
};
use crate::application::linalg::scaling::hypot;
use leto::{LetoError, Result};

impl BSpline {
    /// Minimize `sum (w[i] * (s(x[i])-y[i]))²` by orthogonal rotations.
    /// Sorted abscissae may repeat. Zero weights remove samples. An
    /// unsupported or numerically dependent column is a breakdown.
    pub fn least_squares(
        x: &[f64],
        y: &[f64],
        t: &[f64],
        k: usize,
        weights: Option<&[f64]>,
    ) -> Result<Self> {
        let n = dimension(t, k)?;
        if x.len() != y.len()
            || x.len() < n
            || weights.is_some_and(|w| w.len() != x.len())
            || !x
                .iter()
                .chain(y)
                .chain(weights.unwrap_or_default())
                .all(|v| v.is_finite())
            || x.windows(2).any(|p| p[1] < p[0])
            || x[0] < t[k]
            || x[x.len() - 1] > t[n]
        {
            return Err(invalid("invalid least squares observations or weights"));
        }
        let stride = k + 1;
        let mut r = vec![
            0.;
            n.checked_mul(stride)
                .ok_or_else(|| invalid("design too large"))?
        ];
        let mut c = vec![0.; n];
        let mut row = vec![0.; stride];
        let scale = weights.map_or(1., |w| w.iter().map(|v| v.abs()).fold(0., f64::max));
        if scale == 0. {
            return Err(LetoError::NumericalBreakdown(
                "rank deficient at column 0".into(),
            ));
        }
        for (i, &q) in x.iter().enumerate() {
            let start = basis(t, k, q, 0, &mut row);
            let w = weights.map_or(1., |v| v[i] / scale);
            let mut b = w * y[i];
            for v in &mut row {
                *v *= w;
            }
            // Earlier rows end no farther right, so rotations never create
            // fill outside this segment. No dense design or explicit Q.
            for j in 0..stride {
                if row[j] == 0. {
                    continue;
                }
                let col = start + j;
                let u = &mut r[col * stride..(col + 1) * stride];
                let norm = hypot(u[0], row[j]);
                let cos = u[0] / norm;
                let sin = row[j] / norm;
                u[0] = norm;
                for (v, z) in u[1..].iter_mut().zip(&mut row[j + 1..]) {
                    (*v, *z) = (cos.mul_add(*v, sin * *z), cos.mul_add(*z, -sin * *v));
                }
                (c[col], b) = (cos.mul_add(c[col], sin * b), cos.mul_add(b, -sin * c[col]));
            }
        }
        let cutoff =
            f64::EPSILON * (n as f64).sqrt() * r.iter().map(|v| v.abs()).fold(0., f64::max);
        for (i, u) in r.chunks_exact(stride).enumerate() {
            if !u[0].is_finite() || u[0].abs() <= cutoff {
                return Err(LetoError::NumericalBreakdown(format!(
                    "rank deficient at column {i}"
                )));
            }
        }
        for i in (0..n).rev() {
            let u = &r[i * stride..(i + 1) * stride];
            let mut v = c[i];
            for (&a, &b) in u[1..].iter().zip(&c[i + 1..]) {
                v = (-a).mul_add(b, v);
            }
            c[i] = v / u[0];
        }
        Self::new(t.to_vec(), c, k)
    }
}
