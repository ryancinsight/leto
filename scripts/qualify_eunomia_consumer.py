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
            f'leto-ops = {{ version = "={ops_version}", registry = "qualification" }}\n'
            f'eunomia = {{ version = "{constraint}", default-features = false }}\n'
        )
        (consumer / "src" / "lib.rs").write_text(
            """#[cfg(test)]
mod tests {
    use eunomia::Complex;
    use leto_ops::Scalar;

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
