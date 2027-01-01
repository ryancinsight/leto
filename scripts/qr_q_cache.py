"""Compare Cachegrind data misses for two real, complete release processes."""
from pathlib import Path
import subprocess
import sys
import tempfile


def count(binary, out):
    subprocess.run([
        "valgrind", "--tool=cachegrind", "--cache-sim=yes", "--D1=32768,8,64",
        "--LL=8388608,16,64", f"--cachegrind-out-file={out}",
        binary, "/dev/null", "large",
    ], check=True, timeout=600)
    events = summary = None
    with out.open() as stream:
        for line in stream:
            if line.startswith("events:"):
                events = line.split()[1:]
            elif line.startswith("summary:"):
                summary = list(map(int, line.split()[1:]))
    counters = dict(zip(events, summary, strict=True))
    print(binary, counters, flush=True)
    return counters["D1mr"] + counters["D1mw"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        old, new = [count(binary, Path(folder)/str(i)) for i, binary in enumerate(sys.argv[1:])]
        print(f"simulated whole-process D1 misses: {old} -> {new}")
        if not 0 < new < old:
            raise SystemExit("expected fewer simulated data-cache misses")
