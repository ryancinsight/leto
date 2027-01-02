"""Test normalized Leto archives with a fresh crates.io Eunomia consumer.

Only the two unpublished Leto archives are served from a temporary loopback
registry. All their other dependencies, including Eunomia, resolve normally
from crates.io. No patches or worktree modifications are involved.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import tomllib
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread


def prepare_registry(package_dir, root):
    index_dir = root / "index" / "le" / "to"
    index_dir.mkdir(parents=True)
    archives = root / "archives"
    archives.mkdir()
    stage = package_dir / "tmp-registry" / "index" / "le" / "to"
    names = {"leto", "leto-ops"}
    versions = {}
    for name in sorted(names):
        record = json.loads((stage / name).read_text())
        if record["name"] != name:
            raise RuntimeError(f"Cargo staging index did not match {name}")
        version = record["vers"]
        archive = package_dir / f"{name}-{version}.crate"
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != record["cksum"]:
            raise RuntimeError(f"Cargo staging checksum did not match {name}")
        for dep in record["deps"]:
            if (dep.get("package") or dep["name"]) in names:
                # Both unpublished siblings reside on this same test index.
                dep["registry"] = None
        (index_dir / name).write_text(json.dumps(record) + "\n")
        shutil.copy2(archive, archives / archive.name)
        versions[name] = (version, digest)
    return versions


def run_consumer(root, package_dir, expected, constraint):
    registry_dir = root / "registry"
    versions = prepare_registry(package_dir, registry_dir)
    handler = partial(SimpleHTTPRequestHandler, directory=registry_dir)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        (registry_dir / "index" / "config.json").write_text(
            json.dumps({"dl": url + "/archives/{crate}-{version}.crate"})
        )
        consumer = root / "consumer"
        (consumer / "src").mkdir(parents=True)
        (consumer / ".cargo").mkdir()
        registry = f"sparse+{url}/index/"
        (consumer / ".cargo" / "config.toml").write_text(
            f'[registries.qualification]\nindex = "{registry}"\n'
        )
        ops_version = versions["leto-ops"][0]
        (consumer / "Cargo.toml").write_text(
            '[package]\nname = "leto-complex-consumer"\n'
            'version = "0.0.0"\nedition = "2021"\npublish = false\n\n'
            '[dependencies]\n'
            f'leto = {{ version = "={versions["leto"][0]}", registry = "qualification" }}\n'
            f'leto-ops = {{ version = "={ops_version}", registry = "qualification" }}\n'
            f'eunomia = {{ version = "{constraint}", default-features = false }}\n'
        )
        (consumer / "src" / "lib.rs").write_text(
            """#[cfg(test)]
mod tests {
    use eunomia::Complex;
    use leto_ops::Scalar;

    #[test]
    fn packaged_quantiles_and_fused_arithmetic_agree_with_exact_ticks() {
        use eunomia::{DoubleWord as D, RealElement};
        use leto::application::reduction::{quantile_all, Interpolation::Linear};
        use leto::Array2;
        let t = |n| D::from_f64(f64::from_bits(n));
        let half = D::from_f64(0.5);
        for (a, b) in [(t(3), t(1)), (t(1), t(3))] {
            assert_eq!(D::fused_product_difference([a, b], [half; 2], b), t(2));
            assert_eq!(D::fused_product_sum([a, -b], [half; 2], b), t(2));
        }
        let lane = Array2::from_shape_vec([1, 2], vec![t(6), t(2)]).unwrap();
        for (q, n) in [(0.25, 3), (0.5, 4), (0.75, 5)] {
            assert_eq!(quantile_all(&lane, D::from_f64(q), Linear).unwrap(), t(n));
        }
    }

    #[test]
    fn packaged_scalar_functions_use_native_eunomia() {
        use eunomia::RealField;
        use leto_ops::{bessel_k0, bessel_k1, j0, j1, spherical_bessel_j_sequence};
        // Independently rounded values at the reported crossover and at K's series boundary.
        for (actual, provider, reference) in [
            (j0(8.0), eunomia::cylindrical_j0(8.0), 0.1716508071375539_f64),
            (j1(8.0), eunomia::cylindrical_j1(8.0), 0.23463634685391463),
            (bessel_k0(2.0), 2.0_f64.bessel_k0(), 0.11389387274953344),
            (bessel_k1(2.0), 2.0_f64.bessel_k1(), 0.13986588181652243),
        ] {
            assert_eq!(actual.to_bits(), provider.to_bits());
            assert!((actual / reference - 1.0).abs() <= 1e-13);
        }
        let mut orders = [0.0; 27];
        spherical_bessel_j_sequence(1e-6, &mut orders);
        assert!((orders[26] / 6.331034093497455e-192 - 1.0).abs() <= 1e-12);
    }

    #[test]
    fn provider_and_ops_share_one_complex_type() {
        let a = [Complex::new(4.0_f64, -3.0)];
        let b = [Complex::new(-2.0_f64, 5.0)];
        let mut out = [Complex::new(0.0_f64, 0.0)];
        <Complex<f64> as Scalar>::mul_slice(&a, &b, &mut out);
        assert_eq!(out, [Complex::new(7.0, 26.0)]);
    }
}
"""
        )

        def cargo(*args, **kwargs):
            return subprocess.run(["cargo", *args], cwd=consumer, check=True, **kwargs)

        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            cargo("generate-lockfile")
            # Cargo's lockfile is the resolution witness, independent of the
            # crates' own workspace locks and of the versions on disk.
            packages = tomllib.loads((consumer / "Cargo.lock").read_text())["package"]
            eunomia = [p for p in packages if p["name"] == "eunomia"]
            crates_io = "registry+https://github.com/rust-lang/crates.io-index"
            if len(eunomia) != 1 or (eunomia[0]["version"], eunomia[0]["source"]) != (
                expected, crates_io
            ):
                raise RuntimeError(f"Expected unique crates.io Eunomia {expected}: {eunomia}")
            for name, (version, digest) in versions.items():
                members = [p for p in packages if p["name"] == name]
                if len(members) != 1 or (
                    members[0]["version"], members[0]["source"], members[0]["checksum"]
                ) != (version, registry, digest):
                    raise RuntimeError(f"Expected unique exact {name} archive: {members}")
            print(f"Resolved exact Leto archives and crates.io Eunomia {expected}", flush=True)
            cargo("test", "--locked")
        finally:
            server.shutdown()
            worker.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package_dir", type=Path)
    parser.add_argument("expected")
    parser.add_argument("constraint")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="leto-eunomia-consumer-") as work:
        run_consumer(Path(work), args.package_dir.resolve(), args.expected, args.constraint)


if __name__ == "__main__":
    main()
