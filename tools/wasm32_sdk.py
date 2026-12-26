"""Package and install the native Mojo compiler, stdlib and LLD used by Flint's wasm32 exporter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile

from setup_wasm32 import ARCHIVE_SHA256, PATCH, REVISION, ROOT, setup


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def host():
    system = {"Linux": "linux", "Darwin": "macos"}[platform.system()]
    arch = {"x86_64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}[platform.machine()]
    return f"{system}-{arch}"


def dependencies(binary):
    if platform.system() == "Darwin":
        rows = subprocess.check_output(["otool", "-L", binary], text=True).splitlines()[1:]
        return [row.strip().split(" (compatibility version")[0] for row in rows]
    output = subprocess.check_output(["readelf", "-d", binary], text=True)
    return re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", output)


def stage(source, dest):
    build_bin = source / "bazel-bin/Mojo/tools/mojo/mojo-full"
    runfiles = build_bin.with_suffix(".runfiles")
    bin_dir, lib_dir = dest / "bin", dest / "lib"
    bin_dir.mkdir(parents=True)
    (lib_dir / "mojo").mkdir(parents=True)
    linker, = runfiles.glob("*llvm-project/lld/lld")
    std = runfiles / "_main/Mojo/stdlib/std/std.mojoc"
    shutil.copy2(std, lib_dir / "mojo/std.mojoc")
    # Resolve only the direct compiler/linker dependency closure, omitting Bazel
    # symlinks, cross toolchains, debugger and GPU plugins.
    libs = {}
    for path in runfiles.glob("_main/_solib_*/*/*"):
        if path.is_file():
            libs.setdefault(path.name, path)
    pending = [(build_bin, bin_dir / "mojo-compiler"), (linker, bin_dir / "lld")]
    while pending:
        src, dst = pending.pop()
        if dst.exists():
            continue
        shutil.copy2(src, dst)
        dst.chmod(0o755)
        edits = []
        for dep in dependencies(src):
            name = Path(dep).name
            if name == src.name or dep.startswith(("/usr/lib/", "/System/Library/")):
                continue
            if name in libs:
                pending.append((libs[name], lib_dir / name))
                edits.extend(["-change", dep, "@loader_path/../lib/" + name])
            elif platform.system() == "Darwin":
                raise ValueError(f"Unresolved dependency of {src.name}: {dep}")
        if platform.system() == "Darwin":
            if dst.parent == lib_dir:
                edits.extend(["-id", "@rpath/" + dst.name])
            if edits:
                subprocess.run(["install_name_tool", *edits, dst], check=True)
                subprocess.run(["codesign", "--force", "--sign", "-", dst], check=True)
    launcher = bin_dir / "mojo"
    launcher.write_text("""#!/bin/sh
set -eu
bin=$(CDPATH= cd -P -- "$(dirname -- "$0")" && pwd)
export MODULAR_MOJO_MAX_IMPORT_PATH="$bin/../lib/mojo"
export MODULAR_CRASH_REPORTING_ENABLED=0
exec "$bin/mojo-compiler" "$@"
""")
    launcher.chmod(0o755)
    licenses = dest / "licenses"
    licenses.mkdir()
    for path in [source / "LICENSE", *(source / "Licenses").glob("*")]:
        if path.is_file() and path.name != "BUILD.bazel":
            shutil.copy2(path, licenses / path.name)
    shutil.copy2(PATCH, dest / PATCH.name)
    meta = {"format": 1, "host": host(), "revision": REVISION, "sourceSha256": ARCHIVE_SHA256,
            "patchSha256": digest(PATCH)}
    (dest / "sdk.json").write_text(json.dumps(meta, indent=2) + "\n")


def smoke(prefix):
    # Run without the developer's Mojo, library paths or Bazel runfiles.
    env = {key: os.environ[key] for key in ("HOME", "TMPDIR", "LANG") if key in os.environ}
    env["PATH"] = "/usr/bin:/bin"
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / "probe.o"
        subprocess.run([prefix / "bin/mojo", "build", PATCH.parent / "direct_probe.mojo",
                        "--target-triple", "wasm32-unknown-unknown", "--target-cpu", "generic",
                        "--target-features", "+bulk-memory", "--emit", "object", "-o", obj],
                       env=env, cwd=tmp, check=True)
        subprocess.run([prefix / "bin/lld", "-flavor", "wasm", "--no-entry", "--export=checked_item",
                        "--fatal-warnings", obj, "-o", obj.with_suffix(".wasm")], env=env, cwd=tmp, check=True)


def package(build, out):
    mojo = setup(build, None)
    source = mojo.resolve().parent / "source"
    out.mkdir(parents=True, exist_ok=True)
    name = f"flint-wasm32-{REVISION[:12]}-{digest(PATCH)[:12]}-{host()}.tar.gz"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        sdk = tmp / "sdk"
        stage(source, sdk)
        smoke(sdk)
        with tarfile.open(tmp / name, "w:gz", compresslevel=4) as archive:
            for path in sorted(sdk.rglob("*")):
                archive.add(path, arcname=str(path.relative_to(sdk)), recursive=False)
        checksum = name + ".sha256"
        (tmp / checksum).write_text(f"{digest(tmp / name)}  {name}\n")
        os.replace(tmp / name, out / name)
        os.replace(tmp / checksum, out / checksum)
    return out / name


def install(archive, dest):
    if dest.exists():
        raise FileExistsError(f"Choose a fresh installation directory: {dest}")
    expected = Path(str(archive) + ".sha256").read_text().split()[0]
    if digest(archive) != expected:
        raise ValueError("SDK archive SHA-256 mismatch")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        sdk = Path(tmp) / "sdk"
        with tarfile.open(archive) as bundle:
            for member in bundle.getmembers():
                if not (member.isdir() or member.isfile()):
                    raise ValueError(f"Unexpected SDK archive entry: {member.name}")
            bundle.extractall(sdk, filter="data")
        meta = json.loads((sdk / "sdk.json").read_text())
        if (meta["format"], meta["host"], meta["revision"], meta["patchSha256"]) != (1, host(), REVISION, digest(PATCH)):
            raise ValueError("SDK does not match the required host and Flint compiler revision")
        smoke(sdk)
        sdk.rename(dest)
    return dest / "bin/mojo"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pack = sub.add_parser("package")
    pack.add_argument("--build", type=Path, default=ROOT / "build/wasm32-sdk")
    pack.add_argument("--out", type=Path, default=ROOT / "build/wasm32-packages")
    get = sub.add_parser("install")
    get.add_argument("archive", type=Path)
    get.add_argument("--prefix", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "package":
        print(package(args.build.resolve(), args.out.resolve()))
    else:
        print(install(args.archive.resolve(), args.prefix.resolve()))
