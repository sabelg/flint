"""Optional ACVD reference toolchain and Flint's native mesh preparation commands."""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REVISION = "1a12f0f3dbc92927a746653dfa3f3baa78650394"
IMAGE = "flint-acvd:" + REVISION[:7]

GROUPS = {
    "remeshing": (
        "ACVD",
        "ACVDP",
        "ACVDQ",
        "ACVDQP",
        "AnisotropicRemeshing",
        "AnisotropicRemeshingQ",
        "AnisotropicRemeshingQP",
        "VolumeAnalysis",
    ),
    "editing": (
        "CleanMesh",
        "CheckOrientation",
        "ManifoldSimplification",
        "meshComponents",
        "clipMesh",
        "subdivideMesh",
        "subdivideMesh2",
        "RandomTriangulation",
    ),
    "measurement": ("icp", "meshCurvature", "meshDifference", "sampleMesh"),
    "conversion": ("mesh2obj", "mesh2off", "mesh2ply", "mesh2stl", "mesh2vtk", "vtk2ply", "stl2ply"),
    "inspection": ("viewer", "viewer2", "ExamplevtkSurface"),
    "volume": (
        "img2raw",
        "Minc2Mhd",
        "png2raw",
        "ReadImage",
        "VolumeAnisotropicDiffusion",
        "VolumeCleanLabels",
        "VolumeCrop",
        "VolumeMedian",
        "VolumeOOCSlice",
        "VolumeSlice",
        "VolumeSubsample",
    ),
}
TOOLS = tuple(tool for group in GROUPS.values() for tool in group)
NATIVE = ("remesh", "align", "labels", "qem", "distance", "visual", "envelope", "auto-lod", "panel-cage")


def docker():
    binary = shutil.which("docker")
    if not binary:
        raise ValueError("Install Docker or set FLINT_ACVD_BIN to a directory of upstream binaries.")
    return binary


def container(workdir, display=False):
    folder = str(workdir.resolve(strict=True))
    cmd = [
        docker(),
        "run",
        "--rm",
        "--init",
        "--pull=never",
        "--network=none",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--env",
        "HOME=/tmp",
        "--volume",
        f"{folder}:{folder}",
        "--workdir",
        folder,
    ]
    if display:
        if not os.environ.get("DISPLAY"):
            raise ValueError("--display needs a local X11 display")
        cmd += [
            "--hostname",
            socket.gethostname(),
            "--env",
            "DISPLAY",
            "--volume",
            "/tmp/.X11-unix:/tmp/.X11-unix:ro",
        ]
        auth = Path(os.environ.get("XAUTHORITY") or Path.home() / ".Xauthority")
        if auth.is_file():
            cmd += ["--env", "XAUTHORITY=/tmp/.flint-xauth", "--volume", f"{auth}:/tmp/.flint-xauth:ro"]
    return cmd + [IMAGE]


def reference(args):
    folder = args.workdir.resolve(strict=True)
    bindir = os.environ.get("FLINT_ACVD_BIN")
    if bindir:
        program = Path(bindir).resolve() / args.tool
        if args.tool == "flipToRAS":
            raise ValueError("flipToRAS uses the companion image and its NiBabel environment")
        cmd = [str(program)]
    else:
        display = args.display or args.tool in {
            "viewer",
            "viewer2",
            "ExamplevtkSurface",
            "RandomTriangulation",
        }
        cmd = container(folder, display)
        if args.tool == "flipToRAS":
            cmd += ["python3", "/opt/acvd/source/python/flipToRAS.py"]
        else:
            if not display:
                cmd += ["xvfb-run", "-a"]
            cmd.append(args.tool)
    return subprocess.run(cmd + args.arguments, cwd=folder).returncode


def main(argv):
    parser = argparse.ArgumentParser(prog="flint acvd", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="List reference executables and native workflows as JSON")
    sub.add_parser("setup", help="Build the pinned local reference image")
    sub.add_parser("doctor", help="Check the availability of all 41 upstream executables")
    run = sub.add_parser(
        "run", help="Run an upstream tool with its original arguments in a job directory"
    )
    run.add_argument("--workdir", type=Path, default=Path.cwd())
    run.add_argument(
        "--display", action="store_true", help="Show the upstream interactive viewer on local X11"
    )
    run.add_argument("tool", choices=(*TOOLS, "flipToRAS"))
    run.add_argument("arguments", nargs=argparse.REMAINDER)
    resources = sub.add_parser(
        "resources", help="Export upstream desk action definitions, browser helpers and license"
    )
    resources.add_argument("directory", type=Path)
    batch = sub.add_parser(
        "batch", help="Convert a folder of static meshes, optionally cleaning each surface"
    )
    batch.add_argument("source", type=Path)
    batch.add_argument("--out", type=Path, required=True)
    batch.add_argument("--format", choices=("vtk", "stl", "obj", "ply", "off"), default="ply")
    batch.add_argument("--clean", action="store_true")
    from . import workflows

    workflows.arguments(sub)
    args = parser.parse_args(argv)
    try:
        if args.action == "batch":
            from .batch import execute

            return execute(args, reference)
        if args.action in NATIVE:
            return workflows.execute(args)
        if args.action == "list":
            print(
                json.dumps(
                    dict(
                        revision=REVISION,
                        upstream="ACVD by Sébastien Valette and contributors, CeCILL-B",
                        native=NATIVE,
                        tools=GROUPS,
                        helpers=["batch", "flipToRAS", "resources"],
                    ),
                    indent=2,
                )
            )
        elif args.action == "setup":
            return subprocess.run(
                [docker(), "build", "--build-arg", "ACVD_REV=" + REVISION, "-t", IMAGE, str(HERE)]
            ).returncode
        elif args.action == "run":
            return reference(args)
        elif args.action == "doctor":
            bindir = os.environ.get("FLINT_ACVD_BIN")
            if bindir:
                found = [
                    t
                    for t in TOOLS
                    if (Path(bindir) / t).is_file() and os.access(Path(bindir) / t, os.X_OK)
                ]
            else:
                check = subprocess.run(
                    container(Path.cwd()) + ["ls", "/opt/acvd/build/bin"], capture_output=True, text=True
                )
                found = set(check.stdout.splitlines()) if check.returncode == 0 else set()
                if check.returncode:
                    print(check.stderr.strip(), file=sys.stderr)
            missing = sorted(set(TOOLS) - set(found))
            print(
                json.dumps(dict(available=len(TOOLS) - len(missing), total=len(TOOLS), missing=missing))
            )
            return int(bool(missing))
        else:
            import tempfile

            dest = args.directory.resolve()
            if dest.exists():
                raise ValueError("choose a new directory for resources")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                stage = Path(tmp)
                exported = stage / "resources"
                exported.mkdir()
                files = ["ACVD.js", "ACVD.json", "js/ACVD.js", "python/flipToRAS.py", "LICENSE.txt"]
                cmd = container(stage)
                cmd[cmd.index("--workdir") + 1] = "/opt/acvd/source"
                subprocess.run(cmd + ["cp", "--parents", *files, str(exported)], check=True)
                shutil.copyfile(HERE / "NOTICE", exported / "NOTICE")
                exported.rename(dest)
        return 0
    except (KeyError, IndexError, TypeError, OverflowError, StopIteration, struct.error) as exc:
        print(f"flint acvd: invalid input asset ({exc})", file=sys.stderr)
        return 1
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"flint acvd: {exc}", file=sys.stderr)
        return 1
