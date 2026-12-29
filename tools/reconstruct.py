"""Package a calibrated capture from the native solver for authoring and review."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def run(argv, root, resolve, compile_mojo, newest):
    cli = argparse.ArgumentParser(prog="flint unrender reconstruct")
    cli.add_argument("capture", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--images", type=Path, help="Default is the manifest directory")
    cli.add_argument("--cut", action="store_true", help="Cut proposed rectangular openings from this export")
    args = cli.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    exe = root / "build/flint-reconstruct"
    mojo, env = resolve(root)
    ok, _, error, _ = compile_mojo(mojo_bin=mojo, src=root/"tools/reconstruct.mojo", out=exe, opt="-O3",
                                  env=env, src_tree_mtime=newest(root/"src"), tests_tree_mtime=newest(root/"tests"),
                                  root=root, cwd=root, force_build=False, werror=True, deterministic_fp=True)
    if not ok:
        print(error, file=sys.stderr)
        return 1
    cmd = [exe, args.capture.resolve(), out/"patch"]
    if args.cut:
        cmd.append("--cut")
    result = subprocess.run(cmd, cwd=args.images or args.capture.resolve().parent, env=env,
                            text=True, capture_output=True)
    if result.returncode:
        print(result.stderr or result.stdout, file=sys.stderr)
        return 1
    data = json.loads(result.stdout)
    nx, ny = data["shape"]
    data["guidance"] = tips = []
    if data["weak_parallax"] > 0:
        tips.append("Move sideways while keeping overlapping intermediate frames and both edges visible.")
    if data["single_or_missing"]:
        tips.append("Revisit occluded or inconsistent surfaces from a second angle with exposure locked.")
    if any(len(l.split()) == 25 and l.split()[0] == "view" for l in args.capture.read_text().splitlines()):
        tips.append("Four control pairs define a plane exactly. Check independent lengths and camera centres.")
    if data["accepted_depth"] < nx*ny/2:
        tips.append("Keep the low-confidence surface planar or add a measured depth pass.")
    data["cut"] = args.cut
    data["units"] = "metres relative to supplied controls"
    data["origin"] = "upper left, x right, y down, relief toward camera, GLB y flipped"
    text = json.dumps(data, indent=2)
    (out/"capture.json").write_text(text+"\n")
    print(text)
    return 0
