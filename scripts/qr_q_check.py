"""Numerical oracle and byte comparison for the standalone Q driver."""
import hashlib
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import numpy as np


def numerical(path):
    m, n = 2048, 129
    data = np.fromfile(path, dtype="<f4")
    assert len(data) == m*n + 2*n + m*m
    assert np.isfinite(data).all()
    # Recreate the consumer input independently and widen before every BLAS
    # operation. R lives above the packed diagonal, including the diagonal.
    d = np.abs(np.arange(m)[:, None] - np.arange(n)).astype(np.float32)
    a = np.float32(.01) / (np.float32(1) + d)
    np.fill_diagonal(a, 5)
    a = a.astype(np.float64)
    r = np.triu(data[:n*n].reshape(n, n)).astype(np.float64)
    q = data[-m*m:].reshape(m, m).astype(np.float64)
    residual = np.linalg.norm(q[:, :n] @ r - a) / np.linalg.norm(a)
    gram = q.T @ q - np.eye(m)
    defect = np.linalg.norm(gram) / math.sqrt(m)
    worst = np.max(np.abs(gram))
    print(f"2048x129 relative residual={residual:.9g} normalized Gram={defect:.9g} "
          f"max Gram error={worst:.9g}", flush=True)
    eps = np.finfo(np.float32).eps
    if not (residual <= 64*eps and defect <= 64*eps and worst <= 256*eps):
        raise RuntimeError("large full-Q validation failed")


def run(profile, binaries):
    with tempfile.TemporaryDirectory() as folder:
        for suite in ["small", "boundary", "large"]:
            canonical = None
            timings = [{}, {}]
            for trial in range(4):
                for side in ([0, 1] if trial in (0, 3) else [1, 0]):
                    out = Path(folder) / f"{side}.bin"
                    out.unlink(missing_ok=True)
                    result = subprocess.run([binaries[side], out, suite], check=True,
                                            capture_output=True, text=True, timeout=180)
                    print(f"side={side} trial={trial}\n{result.stdout}", flush=True)
                    raw = out.read_bytes()
                    if not raw or (canonical is not None and raw != canonical):
                        raise RuntimeError(f"{suite} binary parity failure")
                    canonical = raw
                    for line in result.stdout.splitlines():
                        ty, m, n, reps, elapsed, calls, size = line.split()
                        key = ty, int(m), int(n)
                        if suite != "small" and int(reps)*int(elapsed) < 5_000_000:
                            raise RuntimeError("measurement window below 5 ms")
                        timings[side].setdefault(key, []).append(int(elapsed))
                    if suite == "large" and side == 1 and trial == 0:
                        numerical(out)
            print(suite, len(canonical), hashlib.sha256(canonical).hexdigest())
            for key in timings[0]:
                before, after = (statistics.median(t[key]) for t in timings)
                print(key, before, after, f"{before/after:.3f}x")
            if suite == "small":
                continue
            for m, n in ([(2048, 129)] if suite == "large" else
                         [(63, 5), (64, 5), (65, 5), (70, 35)]):
                key = "f32", m, n
                pairs = list(zip(timings[0][key], timings[1][key], strict=True))
                ratio = statistics.median(new/old for old, new in pairs)
                limit = 1.05 if suite == "boundary" else (0.75 if profile == "test" else 0.90)
                print(key, "paired median ratio", ratio, "limit", limit)
                if len(pairs) != 4 or ratio > limit:
                    raise RuntimeError(f"failed timing gate at {key}")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4 or sys.argv[1] not in ("test", "release"):
        raise SystemExit("expected test|release and two binary paths with assertions enabled")
    run(sys.argv[1], sys.argv[2:])
