//! Natural smoothing via the Euler–Lagrange equations in local coordinates.
//! Unlike a penalty Gram matrix, the system keeps the affine null space
//! explicit even as lambda tends to infinity.
use super::{
    bspline::{augmented, invalid},
    search::validate_nodes,
    BSpline,
};
use crate::application::linalg::banded::Band;
use leto::{LetoError, Result};

struct Problem<'a> {
    h: Vec<f64>,
    w: Vec<f64>,
    y: &'a [f64],
    span: f64,
    weight: f64,
    matrix: Band<f64>,
    tangent: Option<Band<f64>>,
    state: Vec<f64>,
}
impl Problem<'_> {
    // Unknowns per node are value, slope, scaled curvature and scaled right third
    // derivative. Match the Taylor expansions through order two. Stationarity
    // gives w(f-y) + lambda * jump(f''') = 0. Exterior derivatives vanish.
    fn solve(&mut self, lambda: f64, gcv: bool) -> Result<f64> {
        let n = self.y.len();
        let ratio = if lambda == 0. {
            0.
        } else {
            let r = lambda / self.weight / self.span / self.span / self.span;
            if !r.is_finite() || r == 0. {
                (lambda.ln() - self.weight.ln() - 3. * self.span.ln()).exp()
            } else {
                r
            }
        };
        let jump = ratio.min(1.);
        let inv = 1. / ratio.max(1.);
        let mut mat = std::mem::take(&mut self.matrix);
        mat.clear();
        let mut tangent = if gcv { self.tangent.as_mut() } else { None };
        if let Some(d) = &mut tangent {
            d.clear();
        }
        let b = &mut self.state;
        b.fill(0.);
        for i in 0..n {
            let j = 4 * i;
            mat.add(j, j, self.w[i])?;
            b[j] = self.w[i] * self.y[i];
            for (col, v) in [
                (j + 3, jump),
                (j.saturating_sub(1), if i == 0 { 0. } else { -jump }),
            ] {
                mat.add(j, col, v)?;
                if let Some(d) = &mut tangent {
                    d.add(j, col, v)?;
                }
            }
            mat.add(j + 1, j + 2, 1.)?;
            if i > 0 {
                mat.add(j + 1, j - 2, -1.)?;
                mat.add(j + 1, j - 1, -self.h[i - 1])?;
            }
            if i + 1 < n {
                let h = self.h[i];
                let h2 = h * h / 2.;
                for (col, v) in [
                    (j, 1.),
                    (j + 1, h),
                    (j + 2, h2 * inv),
                    (j + 3, h2 * h * inv / 3.),
                    (j + 4, -1.),
                ] {
                    mat.add(j + 2, col, v)?;
                }
                for (col, v) in [
                    (j + 1, 1.),
                    (j + 2, h * inv),
                    (j + 3, h2 * inv),
                    (j + 5, -1.),
                ] {
                    mat.add(j + 3, col, v)?;
                }
            } else {
                mat.add(j + 2, j + 2, 1.)?;
                mat.add(j + 3, j + 3, 1.)?;
            }
        }
        let lu = mat.factor()?;
        lu.solve(b)?;
        let Some(direction) = tangent else {
            for v in b.chunks_exact_mut(4) {
                v[2] *= inv;
            }
            return Ok(0.);
        };
        // Hold the change of variables fixed when differentiating. Only the
        // jump rows vary, so the trace is n - tr(S), without subtracting n.
        let df = lu.log_det_derivative(direction);
        let mut norm = 0_f64;
        for i in 0..n {
            let dq = b[4 * i + 3] - if i == 0 { 0. } else { b[4 * i - 1] };
            let direct = b[4 * i] - self.y[i];
            let residual = if direct.abs() > 1e-5 * self.y[i].abs() {
                direct
            } else {
                jump * dq / self.w[i]
            };
            norm = norm.hypot(residual);
        }
        let score = norm / df;
        if !score.is_finite() || df <= 0. {
            return Err(LetoError::NumericalBreakdown("invalid GCV trace".into()));
        }
        self.matrix = lu.recycle();
        Ok(score)
    }
    // Bounded Brent minimization on [0,n]. Accept a parabola only
    // inside the bracket and when smaller than half the preceding step.
    fn select(&mut self) -> Result<f64> {
        let (mut lo, mut hi) = (0_f64, self.y.len() as f64);
        let golden = (3. - 5_f64.sqrt()) / 2.;
        let mut x = golden * hi;
        let mut fx = self.solve(x, true)?.powi(2);
        let (mut w, mut v, mut fw, mut fv) = (x, x, fx, fx);
        let (mut step, mut span) = (0_f64, 0_f64);
        for _ in 0..128 {
            let mid = lo.midpoint(hi);
            let tol = 1.4832396974191326e-8 * x.abs() + 1e-5 / 3.;
            if (x - mid).abs() <= 2. * tol - (hi - lo) / 2. {
                return Ok(x);
            }
            let mut bisect = true;
            if span.abs() > tol {
                let r = (x - w) * (fx - fv);
                let q = (x - v) * (fx - fw);
                let denom = 2. * (q - r);
                let p = ((x - v) * q - (x - w) * r) / (-denom);
                let limit = span.abs() / 2.;
                span = step;
                if p.abs() < limit && x + p > lo && x + p < hi {
                    step = if (x + p - lo).min(hi - x - p) < 2. * tol {
                        tol.copysign(mid - x)
                    } else {
                        p
                    };
                    bisect = false;
                }
            }
            if bisect {
                span = if x < mid { hi - x } else { lo - x };
                step = golden * span;
            }
            let u = x + step.abs().max(tol).copysign(step);
            let fu = self.solve(u, true)?.powi(2);
            if fu <= fx {
                if u < x {
                    hi = x;
                } else {
                    lo = x;
                }
                (v, fv, w, fw, x, fx) = (w, fw, x, fx, u, fu);
            } else {
                if u < x {
                    lo = u;
                } else {
                    hi = u;
                }
                if fu <= fw || w == x {
                    (v, fv, w, fw) = (w, fw, u, fu);
                } else if fu <= fv || v == x || v == w {
                    (v, fv) = (u, fu);
                }
            }
        }
        Err(LetoError::NumericalBreakdown("GCV iteration limit".into()))
    }
}
impl BSpline {
    /// Natural cubic minimizing `sum w[i]*(y[i]-s(x[i]))²` plus lambda
    /// times the integrated squared curvature. Weights must be positive
    /// and are *not* squared. None selects lambda by generalized cross-
    /// validation on `[0,n]`. Returns the spline and the penalty used.
    pub fn smoothing(
        x: &[f64],
        y: &[f64],
        weights: Option<&[f64]>,
        lambda: Option<f64>,
    ) -> Result<(Self, f64)> {
        validate_nodes(x, 5)?;
        let n = x.len();
        let span = x[n - 1] - x[0];
        if n != y.len()
            || !span.is_finite()
            || !y.iter().all(|v| v.is_finite())
            || weights.is_some_and(|w| w.len() != n || w.iter().any(|v| !v.is_finite() || *v <= 0.))
            || lambda.is_some_and(|l| !l.is_finite() || l < 0.)
        {
            return Err(invalid("invalid smoothing data, weight or penalty"));
        }
        let weight = weights.map_or(1., |w| w.iter().copied().fold(0., f64::max));
        let w = weights.map_or_else(|| vec![1.; n], |v| v.iter().map(|a| a / weight).collect());
        let h = x.windows(2).map(|p| (p[1] - p[0]) / span).collect();
        let mut problem = Problem {
            matrix: Band::new(4 * n, 5)?,
            tangent: if lambda.is_none() {
                Some(Band::new(4 * n, 5)?)
            } else {
                None
            },
            state: vec![0.; 4 * n],
            h,
            w,
            y,
            span,
            weight,
        };
        let penalty = match lambda {
            Some(v) => v,
            None => problem.select()?,
        };
        problem.solve(penalty, false)?;
        let b = &problem.state;
        // Cubic blossom at three consecutive knots about each node. This
        // avoids differencing fitted values across nearly coincident nodes.
        let mut c = Vec::with_capacity(n + 2);
        c.push(b[0]);
        for i in 0..n {
            let l = if i == 0 { 0. } else { problem.h[i - 1] };
            let r = problem.h.get(i).copied().unwrap_or(0.);
            c.push(b[4 * i] + (r - l) * b[4 * i + 1] / 3. - l * r * b[4 * i + 2] / 6.);
        }
        c.push(b[4 * n - 4]);
        Ok((Self::new(augmented(x, 3), c, 3)?, penalty))
    }
}
