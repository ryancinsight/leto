//! Line protocol for scripts/interpolation_reference.py. Only for trusted fixtures.
use leto_ops::application::interpolation::{
    BSpline, CubicEnd, CubicSplineInterpolation, GridBounds, GridMethod, RegularGrid,
    SplineBoundary,
};
use std::io::BufRead;
fn vals(s: &str) -> Vec<f64> {
    s.split(';')
        .filter(|z| !z.is_empty())
        .map(|z| z.parse().expect("trusted fixture field"))
        .collect()
}
fn opt(v: &[f64]) -> Option<&[f64]> {
    (!v.is_empty()).then_some(v)
}
fn run(s: &str) -> leto::Result<Vec<f64>> {
    let a: Vec<_> = s.split(',').collect();
    if a[0] == "g" {
        let axes = a[1].split('|').map(vals).collect();
        let method = match a[4] {
            "nearest" => GridMethod::Nearest,
            "linear" | "slinear" => GridMethod::Linear,
            "pchip" => GridMethod::Pchip,
            "cubic" | "cubic_legacy" => GridMethod::Cubic,
            "quintic" | "quintic_legacy" => GridMethod::Quintic,
            _ => panic!("unknown grid method"),
        };
        let bounds = match a[5] {
            "none" => GridBounds::Extrapolate,
            z => GridBounds::Fill(z.parse().expect("trusted fixture field")),
        };
        let grid = RegularGrid::new(
            axes,
            vals(a[2]),
            a[3].parse().expect("trusted fixture field"),
            method,
            bounds,
        )?;
        let nu = vals(a[7])
            .into_iter()
            .map(|v| v as usize)
            .collect::<Vec<_>>();
        let mut out = Vec::new();
        for q in a[6].split('|') {
            out.extend(grid.evaluate(&vals(q), &nu)?);
        }
        return Ok(out);
    }
    let x = vals(a[1]);
    let y = vals(a[2]);
    let k: usize = a[3].parse().expect("trusted fixture field");
    let t = vals(a[4]);
    let w = vals(a[5]);
    let q = vals(a[6]);
    let d: usize = a[7].parse().expect("trusted fixture field");
    let mut out = vec![];
    if a[0] == "c" {
        let end = |j: usize| match a[j] {
            "natural" => CubicEnd::Natural,
            "not-a-knot" => CubicEnd::NotAKnot,
            "periodic" => CubicEnd::Periodic,
            "clamped" => CubicEnd::Clamped,
            "d1" => CubicEnd::First(vals(a[j + 1])[0]),
            _ => CubicEnd::Second(vals(a[j + 1])[0]),
        };
        let spl = CubicSplineInterpolation::with_ends(x, y, end(8), end(10))?;
        for nu in 0..=d {
            for &v in &q {
                out.push(spl.extrapolate(v, nu)?);
            }
        }
        return Ok(out);
    }
    let spline = match a[0] {
        "i" => {
            let side = |j: usize| match a[j] {
                "natural" => vec![(2, 0.)],
                "clamped" => vec![(1, 0.)],
                "derivs" => vals(a[j + 1])
                    .iter()
                    .zip(vals(a[j + 2]))
                    .map(|(&n, v)| (n as usize, v))
                    .collect(),
                _ => vec![],
            };
            let l = side(9);
            let r = side(12);
            let bc = match a[8] {
                "periodic" => SplineBoundary::Periodic,
                "ends" => SplineBoundary::Ends(&l, &r),
                _ => SplineBoundary::NotAKnot,
            };
            BSpline::fit(&x, &y, k, opt(&t), bc)?
        }
        "s" => {
            let (spl, p) = BSpline::smoothing(&x, &y, opt(&w), t.first().copied())?;
            out.push(p);
            spl
        }
        "l" => BSpline::least_squares(&x, &y, &t, k, opt(&w))?,
        _ => unreachable!(),
    };
    out.extend_from_slice(spline.knots());
    out.extend_from_slice(spline.coefficients());
    for nu in 0..=d {
        for &v in &q {
            out.push(spline.extrapolate(v, nu)?);
        }
    }
    Ok(out)
}
fn main() {
    for line in std::io::stdin().lock().lines() {
        match run(&line.expect("trusted fixture field")) {
            Ok(v) => println!("{v:?}"),
            Err(e) => println!("ERR {e}"),
        }
    }
}
