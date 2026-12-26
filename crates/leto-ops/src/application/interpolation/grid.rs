//! Rectilinear tensor evaluation in logical C order, last dimension fastest.
use super::bspline::{axis_factor, basis, default_knots, invalid};
use leto::Result;

/// Method on every spatial dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridMethod {
    /// Nearest sample, midpoint ties go to the lower coordinate.
    Nearest,
    /// Multilinear, including singleton axes. First partials use the right interval.
    Linear,
    /// Direct not-a-knot cubic.
    Cubic,
    /// Direct not-a-knot quintic.
    Quintic,
    /// Shape-preserving cubic Hermite interpolation, last axis first.
    Pchip,
}
/// Policy for coordinates outside the closed grid.
#[derive(Clone, Copy, Debug)]
pub enum GridBounds {
    /// Reject out-of-range queries.
    Error,
    /// Fill every channel, including derivative requests, with this value.
    Fill(f64),
    /// Continue the boundary polynomial. Nearest holds the edge.
    Extrapolate,
}
#[derive(Debug)]
struct Axis {
    x: Vec<f64>,
    knots: Vec<f64>,
    stride: usize,
}
/// C-order tensor, with adjacent channels for vectors or real/imaginary pairs.
/// Construction factors each spline axis once and solves all its lines in place.
#[derive(Debug)]
pub struct RegularGrid {
    axes: Vec<Axis>,
    data: Vec<f64>,
    channels: usize,
    method: GridMethod,
    bounds: GridBounds,
}
#[derive(Default, Debug)]
struct Row {
    start: usize,
    len: usize,
    w: [f64; 6],
    interval: usize,
    q: f64,
}
/// Reuse across calls to avoid allocations after the first query.
#[derive(Default, Debug)]
pub struct GridWorkspace {
    rows: Vec<Row>,
}

impl RegularGrid {
    /// Axes must be finite and strictly monotone in either direction.
    /// The final channel count is explicit. No tensor-sized scratch is used.
    pub fn new(
        axes: Vec<Vec<f64>>,
        mut data: Vec<f64>,
        channels: usize,
        method: GridMethod,
        bounds: GridBounds,
    ) -> Result<Self> {
        let size = axes
            .iter()
            .try_fold(channels, |n, x| n.checked_mul(x.len()));
        if axes.is_empty()
            || data.is_empty()
            || size != Some(data.len())
            || !data.iter().all(|v| v.is_finite())
        {
            return Err(invalid("invalid grid shape or samples"));
        }
        let k = match method {
            GridMethod::Cubic => 3,
            GridMethod::Quintic => 5,
            _ => 0,
        };
        let mut stride = data.len();
        let mut grid = Vec::with_capacity(axes.len());
        for mut x in axes {
            let n = x.len();
            if n <= k || (method == GridMethod::Pchip && n < 4) || !x.iter().all(|v| v.is_finite())
            {
                return Err(invalid("insufficient or nonfinite axis"));
            }
            let reverse = x[0] > x[n - 1];
            if reverse {
                x.reverse();
            }
            if x.windows(2).any(|w| w[0] >= w[1]) {
                return Err(invalid("axis must be strictly monotone"));
            }
            stride /= n;
            let mut knots = Vec::new();
            if reverse || k != 0 {
                let factor = if k != 0 {
                    knots = default_knots(&x, k)?;
                    Some(axis_factor(&x, &knots, k)?)
                } else {
                    None
                };
                let mut line = vec![0.; n];
                for block in data.chunks_exact_mut(n * stride) {
                    for offset in 0..stride {
                        for (i, v) in line.iter_mut().enumerate() {
                            let j = if reverse { n - 1 - i } else { i };
                            *v = block[j * stride + offset];
                        }
                        if let Some(lu) = &factor {
                            lu.solve(&mut line)?;
                        }
                        for (i, &v) in line.iter().enumerate() {
                            block[i * stride + offset] = v;
                        }
                    }
                }
            }
            grid.push(Axis { x, knots, stride });
        }
        Ok(Self {
            axes: grid,
            data,
            channels,
            method,
            bounds,
        })
    }
    /// Evaluate one point. Empty orders mean values. Otherwise supply one
    /// order per axis. Nearest and PCHIP support values only.
    pub fn evaluate(&self, point: &[f64], orders: &[usize]) -> Result<Vec<f64>> {
        let mut out = vec![0.; self.channels];
        self.evaluate_into(point, orders, &mut out, &mut GridWorkspace::default())?;
        Ok(out)
    }
    /// Evaluate with reusable storage. NaN coordinates propagate unless
    /// bounds errors are requested. Infinite coordinates obey the fill policy.
    pub fn evaluate_into(
        &self,
        point: &[f64],
        orders: &[usize],
        out: &mut [f64],
        work: &mut GridWorkspace,
    ) -> Result<()> {
        if point.len() != self.axes.len()
            || (!orders.is_empty() && orders.len() != point.len())
            || out.len() != self.channels
        {
            return Err(invalid("grid query shape"));
        }
        if matches!(self.method, GridMethod::Nearest | GridMethod::Pchip)
            && orders.iter().any(|&v| v != 0)
        {
            return Err(invalid("method does not provide partials"));
        }
        let nan = point.iter().any(|q| q.is_nan());
        if nan
            || self
                .axes
                .iter()
                .zip(point)
                .any(|(axis, &q)| q < axis.x[0] || q > axis.x[axis.x.len() - 1])
        {
            match self.bounds {
                GridBounds::Error => return Err(invalid("outside grid")),
                _ if nan => {
                    out.fill(f64::NAN);
                    return Ok(());
                }
                GridBounds::Fill(v) => {
                    out.fill(v);
                    return Ok(());
                }
                GridBounds::Extrapolate => {}
            }
        }
        work.rows.resize_with(point.len(), Row::default);
        for (d, ((axis, &q), row)) in self.axes.iter().zip(point).zip(&mut work.rows).enumerate() {
            let nu = orders.get(d).copied().unwrap_or(0);
            let n = axis.x.len();
            if n == 1 {
                row.start = 0;
                row.len = 1;
                row.w[0] = f64::from(nu == 0);
                continue;
            }
            let i = axis
                .x
                .partition_point(|&v| v <= q)
                .saturating_sub(1)
                .min(n - 2);
            let h = axis.x[i + 1] - axis.x[i];
            let t = (q - axis.x[i]) / h;
            match self.method {
                GridMethod::Nearest => {
                    row.start = i + usize::from(t > 0.5);
                    row.len = 1;
                    row.w[0] = 1.;
                }
                GridMethod::Linear => {
                    row.start = i;
                    row.len = 2;
                    [row.w[0], row.w[1]] = match nu {
                        0 => [1. - t, t],
                        1 => [-1. / h, 1. / h],
                        _ => [0., 0.],
                    };
                }
                GridMethod::Pchip => {
                    row.start = i.saturating_sub(1).min(n - 4);
                    row.interval = i - row.start;
                    row.len = 4;
                    row.q = t;
                }
                GridMethod::Cubic | GridMethod::Quintic => {
                    let k = axis.knots.len() - n - 1;
                    row.start = basis(&axis.knots, k, q, nu, &mut row.w);
                    row.len = k + 1;
                }
            }
        }
        for (c, v) in out.iter_mut().enumerate() {
            *v = self.contract(&work.rows, 0, c);
        }
        Ok(())
    }
    fn contract(&self, rows: &[Row], mut d: usize, mut offset: usize) -> f64 {
        // Skip singleton supports iteratively. Recursion depth is bounded by
        // log2(data.len()), even for arbitrarily many length-one axes.
        while d < rows.len() && rows[d].len == 1 {
            if rows[d].w[0] == 0. {
                return 0.;
            }
            offset += rows[d].start * self.axes[d].stride;
            d += 1;
        }
        if d == rows.len() {
            return self.data[offset];
        }
        let axis = &self.axes[d];
        let r = &rows[d];
        let sample = |j| self.contract(rows, d + 1, offset + (r.start + j) * axis.stride);
        if self.method == GridMethod::Pchip {
            return hermite(
                &axis.x[r.start..r.start + 4],
                std::array::from_fn(sample),
                r.interval,
                r.q,
            );
        }
        (0..r.len).map(|j| r.w[j] * sample(j)).sum()
    }
}

fn hermite(x: &[f64], y: [f64; 4], i: usize, t: f64) -> f64 {
    let h: [f64; 3] = std::array::from_fn(|j| x[j + 1] - x[j]);
    let s: [f64; 3] = std::array::from_fn(|j| (y[j + 1] - y[j]) / h[j]);
    let edge = |a: usize, b: usize| {
        let z = ((2. * h[a] + h[b]) * s[a] - h[a] * s[b]) / (h[a] + h[b]);
        if z.signum() != s[a].signum() || s[a] == 0. {
            0.
        } else if s[a].signum() != s[b].signum() && z.abs() > 3. * s[a].abs() {
            3. * s[a]
        } else {
            z
        }
    };
    let slope = |j| match j {
        0 => edge(0, 1),
        3 => edge(2, 1),
        _ => {
            let (a, b) = (s[j - 1], s[j]);
            if a == 0. || b == 0. || a.signum() != b.signum() {
                0.
            } else {
                let u = 2. * h[j] + h[j - 1];
                let v = h[j] + 2. * h[j - 1];
                (u + v) / (u / a + v / b)
            }
        }
    };
    let a = slope(i);
    let b = slope(i + 1);
    y[i] + h[i] * t * (a + t * (3. * s[i] - 2. * a - b + t * (a + b - 2. * s[i])))
}
