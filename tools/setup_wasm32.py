"""Build Flint's pinned experimental wasm32 Mojo SDK alongside its native toolchain."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
REVISION = "83397341b85f8cdef2a9770f47b7a42aeb239a2b"
ARCHIVE_SHA256 = "057171c09fd7cd53d019c81e5aad1ba972a43df9841930c96f7b2c6b1df1abf6"
PATCH = ROOT / "docs/research/mojo-wasm/upstream-wasm32.patch"


def setup(destination, archive):
    destination.mkdir(parents=True, exist_ok=True)
    version = destination / (REVISION + "-" + hashlib.sha256(PATCH.read_bytes()).hexdigest()[:16])
    source = version / "source"
    with (destination / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        version.mkdir(exist_ok=True)
        if not source.exists():
            with tempfile.TemporaryDirectory(dir=version) as tmp:
                tmp = Path(tmp)
                download = archive
                if download is None:
                    download = tmp / "modular.tar.gz"
                    url = f"https://codeload.github.com/modular/modular/tar.gz/{REVISION}"
                    with urlopen(url, timeout=90) as response, download.open("wb") as output:
                        shutil.copyfileobj(response, output)
                with download.open("rb") as data:
                    if hashlib.file_digest(data, "sha256").hexdigest() != ARCHIVE_SHA256:
                        raise ValueError("Modular source archive SHA-256 mismatch")
                with tarfile.open(download, "r:gz") as bundle:
                    bundle.extractall(tmp, filter="data")
                extracted = tmp / ("modular-" + REVISION)
                subprocess.run(["patch", "-p1", "--batch", "-i", str(PATCH)], cwd=extracted, check=True)
                extracted.rename(source)
        # Bazel's launcher locates the matching stdlib and compiler runfiles.
        # Refresh the build even on a repeat install (the Bazel cache can be cleaned).
        launcher = version / "mojo.next"
        subprocess.run(["./bazelw", "run", "--script_path=" + str(launcher), "//Mojo:mojo"], cwd=source, check=True)
        with tempfile.TemporaryDirectory(dir=version) as tmp:
            obj = Path(tmp) / "probe.o"
            subprocess.run([str(launcher), "build", str(PATCH.parent / "direct_probe.mojo"),
                            "--target-triple", "wasm32-unknown-unknown", "--target-cpu", "generic",
                            "--target-features", "+bulk-memory", "--emit", "object", "-o", str(obj)], check=True)
            if not obj.read_bytes().startswith(b"\0asm\1\0\0\0"):
                raise ValueError("Compiler did not emit a Wasm object")
            runfiles = source / "bazel-bin/Mojo/tools/mojo/mojo-full.runfiles"
            lld, = runfiles.glob("*llvm-project/lld/lld")
            subprocess.run([str(lld), "-flavor", "wasm", "--no-entry", "--fatal-warnings",
                            "--export=checked_item", "--export=update_packet", str(obj),
                            "-o", str(Path(tmp) / "probe.wasm")], check=True)
        os.replace(launcher, version / "mojo")
        current = destination / "mojo.next"
        current.unlink(missing_ok=True)
        current.symlink_to(Path(version.name) / "mojo")
        os.replace(current, destination / "mojo")
    return destination / "mojo"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "build/wasm32-sdk")
    parser.add_argument("--archive", type=Path, help="Use a previously downloaded pinned source archive.")
    args = parser.parse_args()
    print(setup(args.directory.resolve(), args.archive))
