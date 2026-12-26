"""Replay tsci-interpolate 0.18.0 SciPy/mpmath fixtures through the Rust example.

Arguments are the unpacked tests/data directory and the built example.
Complex and trailing batch components are independent scalar fits. One
rejected component rejects the whole batch. Only values and first derivatives
are scored for the cubic API. Wrapping and disabled extrapolation are caller
policies. Other splines are scored through each recorded derivative order.
"""

import csv
import math
import subprocess
import sys
from pathlib import Path

import numpy as np


def rows(name):
    with (Path(sys.argv[1]) / (name + ".csv")).open() as stream:
        yield from csv.DictReader(line for line in stream if not line.startswith("#"))


def csvs(v):
    return ";".join(map(str, v))


def send(*args):
    print(",".join(map(str, args)), file=proc.stdin, flush=True)
    line = proc.stdout.readline().strip()
    if line.startswith("ERR"):
        return line
    assert line, args[:2]
    return np.fromstring(line[1:-1], sep=",")


def vec(s):
    return np.fromstring(s, sep=";") if s else np.array([])


eps = np.finfo(float).eps


def basis(t, k, x, d):
    """Magnitude bound via the absolute de Boor recurrence, including extrapolation."""
    if d > k:
        return 0.0
    i = max(k, min(len(t) - k - 2, np.searchsorted(t, x, "right") - 1))
    h = [1.0]
    for j in range(1, k + 1):
        u = [0.0] * (j + 1)
        for r, v in enumerate(h):
            a, b = t[i + r + 1 - j], t[i + r + 1]
            if b > a:
                u[r] += v / (b - a) * (abs(b - x) if j <= k - d else j)
                u[r + 1] += v / (b - a) * (abs(x - a) if j <= k - d else j)
        h = u
    return sum(h)


def ratio(a, b, tol):
    if (
        len(a) != len(b)
        or not np.array_equal(np.isnan(a), np.isnan(b))
        or np.any(np.isinf(a))
        or np.any(np.isinf(b))
    ):
        return np.inf
    return np.max(
        abs(a - b) / np.maximum(tol, 1e-310), initial=0.0, where=np.isfinite(b)
    )


def one(r, f, e, part, batch):
    def v(k):
        return vec(r.get(k, ""))

    def comp(key):
        return v(key + part)[e::batch]

    def field(key):
        return v(key)[e]

    x = v("x")
    y = comp("y")
    q = v("query")
    k = int(r.get("k", 3))
    d = int(r.get("nu_max", 1 if f == "c" else 3) or 0)
    bc = r.get("bc_kind", "")
    extr = r.get("extrapolate")
    if len(x) and (
        (bc == "periodic" and k > 1)
        or extr == "periodic"
        or (extr == "default" and r.get("bc_start") == "periodic")
    ):
        q = x[0] + np.remainder(q - x[0], x[-1] - x[0])
    t = r.get("t_in", r.get("t", r.get("lam", r.get("lam_in", ""))))
    opt = []
    if f == "c":
        opt = [r["bc_start"], csvs(comp("bcs")), r["bc_end"], csvs(comp("bce"))]
    if f == "i":
        opt = [bc]
        for h in ["bcl", "bcr"]:
            opt.extend([r[h + "_kind"], r[h + "_ord"], csvs(comp(h))])
    a = send(f[0], r["x"], csvs(y), k, t, r.get("w", ""), csvs(q), d, *opt)
    if r.get("status") == "error":
        if r["rust_error"] == "none":
            return 0 if not isinstance(a, str) and np.all(np.isfinite(a)) else np.inf
        return 0 if isinstance(a, str) else np.inf
    if isinstance(a, str):
        print(r["id"], a)
        return np.inf
    if f == "c":
        h = np.diff(x)
        c = comp("c").reshape(4, -1)
        sigma = max(
            max(abs(y)) / min(h),
            *[
                max(abs(comp(key)), default=0) * (max(h) if r[tag] == "d2" else 1)
                for key, tag in [("bcs", "bc_start"), ("bce", "bc_end")]
            ],
        )
        bounds = []
        for nu in [0, 1]:
            for z in q:
                i = np.searchsorted(x, z, "right").clip(1, len(h)) - 1
                bounds.append(
                    16
                    * eps
                    * sum(
                        (abs(c[3 - j, i]) + (sigma * h[i] ** (1 - j) if j else 0))
                        * abs(z - x[i]) ** (j - nu)
                        * (j if nu else 1)
                        for j in range(nu, 4)
                    )
                )
        want = np.r_[comp("eval"), comp("d1")]
        if extr == "false":
            a[np.tile((q < x[0]) | (q > x[-1]), 2)] = np.nan
        return ratio(a, want, bounds)
    pen = 0
    if f.startswith("s"):
        pen = a[0]
        a = a[1:]
    if f == "se":
        c = v("out_c")
        score = ratio(
            a[-len(c) :], c, max(abs(c)) * 64 * (len(x) * eps + float(r["sens_c"]))
        )
        if r["lam_tol"]:
            z = send("s", r["x"], r["y"], 3, "", r["w"], "", 0)
            if isinstance(z, str):
                return np.inf
            delta = abs(z[0] - float(r["lam"])) / float(r["lam_tol"])
            if delta > 1:
                print("gcv", r["id"], z[0], r["lam"])
            score = max(score, delta)
        return score
    knots = v("t") if f == "l" else v("out_t")
    c = comp("out_c")
    nt = len(knots)
    nc = len(c)
    score = ratio(a[:nt], knots, 16 * eps * max(abs(knots)))
    if f == "i":
        scale = 16 * eps * float(r["cond1"]) * sum(abs(c))
    if f == "l":
        ref = comp("exact_c")
        cond = float(r["cond2"])
        scale = (
            16
            * eps
            * (
                cond * np.linalg.norm(ref)
                + (field("bnorm") + cond * field("rnorm")) / float(r["smin"])
            )
        )
        rel = max(abs(a[nt : nt + nc] - ref), default=0.0) / max(abs(ref), default=1.0)
        if "ill_" in r["id"]:
            print(r["id"], rel)
        score = max(score, ratio(a[nt : nt + nc], ref, scale))
        scale *= 2
    if f == "s":
        dl = 0
        if not t:
            dl = abs(pen - field("lam_out"))
            tol = 4 * (1.4832396974191326e-8 * field("lam_out") + 1e-5 / 3) + np.sqrt(
                16 * eps * field("gcv_kappa") * field("gcv_f") / field("gcv_curv")
            )
            score = max(score, dl / tol)
            if dl > tol:
                print("gcv", r["id"], pen, field("lam_out"), tol)
        scale = float(r["tamp"]) * (
            16 * eps * field("cond1") * field("c1") + field("dc_dlam1") * dl
        )
    score = max(score, ratio(a[nt : nt + nc], c, scale))
    return max(
        score,
        ratio(
            a[nt + nc :],
            comp("eval"),
            np.array(
                [basis(knots, k, z, nu) * scale for nu in range(d + 1) for z in q]
            ),
        ),
    )


def clustered_qr():
    """Bernstein polynomials give the whole design without a knot recurrence."""
    import mpmath as mp
    from scipy.interpolate import BSpline, make_lsq_spline

    with mp.workdps(100):
        for width in [1e-3, 3e-4, 1e-4]:
            x = np.linspace(0.5 - width / 2, 0.5 + width / 2, 20)
            y = np.cos(4 * x) + np.sin(7 * x)
            knots = np.repeat([0.0, 1.0], 4)
            design = mp.matrix(
                [
                    [
                        mp.binomial(3, j) * (1 - mp.mpf(z)) ** (3 - j) * mp.mpf(z) ** j
                        for j in range(4)
                    ]
                    for z in x
                ]
            )
            exact = np.array(list(map(float, mp.qr_solve(design, mp.matrix(y))[0])))
            scipy = make_lsq_spline(x, y, knots, k=3, method="qr").c
            result = send("l", csvs(x), csvs(y), 3, csvs(knots), "", "", 0)
            assert not isinstance(result, str)
            c = result[len(knots) :]
            cond = np.linalg.cond(BSpline.design_matrix(x, knots, 3).toarray())
            error = max(abs(c - exact)) / max(abs(exact))
            reference_error = max(abs(scipy - exact)) / max(abs(exact))
            print(
                f"cluster cond={cond:.3g} Leto={error:.3g} SciPy={reference_error:.3g}"
            )
            assert error < eps * cond


if __name__ == "__main__":
    if len(sys.argv) != 3 or not __debug__:
        raise SystemExit(
            "Run Python without -O. Supply tests/data and the reference binary."
        )
    proc = subprocess.Popen(
        [sys.argv[2]], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    clustered_qr()
    for f, path in zip(
        ["c", "i", "l", "s", "se"],
        [
            "cubic_spline/cases",
            "bspline/interp",
            "bspline/lsq_qr",
            "bspline/smoothing",
            "bspline/smoothing_exact",
        ],
    ):
        stats = {}
        for r in rows(path):
            batch = int(np.prod(vec(r.get("batch_shape", ""))))
            parts = (
                [""] if f.startswith("s") else ["_re", "_im"] if r["y_im"] else ["_re"]
            )
            assert batch > 0 and r["id"] not in stats
            stats[r["id"]] = (min if r.get("status") == "error" else max)(
                (one(r, f, e, part, batch) for part in parts for e in range(batch)),
                default=0,
            )
        print(
            f,
            len(stats),
            "max",
            max(stats.values()),
            "failures",
            [(name, z) for name, z in stats.items() if z > 1],
        )
        assert len(stats) == {"c": 93, "i": 167, "l": 89, "s": 55, "se": 118}[f]
        assert all(z <= 1 for z in stats.values()), path
    for f in ["cases", "spline"]:
        stats = {}
        for r in rows("regular_grid/" + f):
            v = vec(r["values"])
            vi = vec(r.get("values_im", ""))
            if len(vi):
                v = np.stack([v, vi], axis=-1).ravel()
            batch = len(v) // math.prod(len(vec(ax)) for ax in r["axes"].split("|"))
            a = send(
                "g",
                r["axes"],
                csvs(v),
                batch,
                r["method"],
                r["fill_value"],
                r["xi"],
                r.get("nu", ""),
            )
            m = vec(r["mpmath"])
            s = vec(r["scipy"])
            if isinstance(a, str):
                raise TypeError((r["id"], a))
            bound = (
                vec(r["rounding"]) if "rounding" in r else 2e-13 * np.maximum(1, abs(m))
            )
            z = max(
                ratio(a, m, bound), ratio(a, s, bound * (2 if "rounding" in r else 1))
            )
            stats[r["id"]] = z
            if z > 1:
                print(r["id"], z, a[:4], m[:4])
        print(f, len(stats), max(stats.values()))
        assert len(stats) == (13 if f == "cases" else 83) and all(
            z <= 1 for z in stats.values()
        )
    proc.stdin.close()
    assert proc.wait() == 0
