"""Run one sealed capture in the workstation's pinned ODX image."""

import fcntl
import filecmp
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from jobs import HERE, OWNER, PROJECT, RUNTIME, lock, publish
from profiles import arguments


class Cancelled(Exception):
    pass


def process(folder, log):
    work = folder / "work"
    work.mkdir(exist_ok=True)
    image = (RUNTIME / "odx-image").read_text().strip()
    if "@sha256:" not in image:
        raise ValueError("Expected an immutable ODX image digest")
    name = "flint-" + folder.name
    profile_path = folder / "profile"
    profile = profile_path.read_text().strip() if profile_path.exists() else "Legacy"
    threads = str(min(10, max(1, len(os.sched_getaffinity(0)) // 2)))
    base = [
        "docker",
        "run",
        "--name",
        name,
        "--rm",
        "--pull",
        "never",
        "--network",
        "none",
        "--cap-drop",
        "ALL",
        "--security-opt=no-new-privileges",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/tmp",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-e",
        f"OMP_NUM_THREADS={threads}",
        "-e",
        "PYTHONPATH=/code",
        "-v",
        f"{HERE}:/scripts:ro",
    ]

    for step in ("prepared", "solved", "exported"):
        checkpoint = work / step
        if checkpoint.exists() and checkpoint.read_text() != image:
            raise ValueError(
                "Processing image changed. Restore the original digest or start a new flight."
            )

    def run(stage, args, container=True):
        if (folder / "cancel").exists():
            raise Cancelled()
        print(stage, file=log, flush=True)
        publish(folder / "stage", stage)
        with subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT) as proc:
            while proc.poll() is None:
                if (folder / "cancel").exists():
                    if container:
                        subprocess.run(
                            ["docker", "stop", "--time", "8", name],
                            stdout=log,
                            stderr=log,
                            check=True,
                        )
                    else:
                        proc.terminate()
                    proc.wait()
                    raise Cancelled()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    continue
            if proc.returncode:
                raise RuntimeError(f"{stage} failed. See the preceding output.")

    source = folder / "images"
    mount = ["-v", f"{work}:/datasets/flight"]
    if not (work / "prepared").exists():
        run(
            "Validating media and selecting views",
            base
            + mount
            + [
                "-v",
                f"{source}:/source:ro",
                "--entrypoint",
                "python3",
                image,
                "/scripts/prepare.py",
            ],
        )
        publish(work / "prepared", image)
    gcp = []
    if (source / "gcp_list.txt").is_file():
        shutil.copyfile(source / "gcp_list.txt", work / "gcp_list.txt")
        gcp = ["--gcp", "/datasets/flight/gcp_list.txt"]
    if not (work / "solved").exists():
        run(
            "Solving cameras, surface and orthophoto",
            base
            + mount
            + [
                image,
                "--project-path",
                "/datasets",
                "flight",
                "--max-concurrency",
                threads,
                *arguments(profile),
            ]
            + gcp,
        )
        publish(work / "solved", image)
    if not (work / "exported").exists():
        run(
            "Building local textured ground",
            base
            + [
                "-v",
                f"{work}:/flight",
                "--entrypoint",
                "python3",
                image,
                "/scripts/terrain_export.py",
                profile,
            ],
        )
        publish(work / "exported", image)
    run(
        "Generating topographic layers",
        [
            str(RUNTIME.parent / "flint-platform-env/bin/python"),
            str(HERE / "cartography.py"),
            str(work),
            str(work),
        ],
        False,
    )
    if (folder / "cancel").exists():
        raise Cancelled()
    layers = folder / "layers"
    layers.mkdir(exist_ok=True)
    if (work / "odm_dem/dsm.tif").is_file() and (
        work / "odm_georeferencing/coords.txt"
    ).is_file():
        try:
            run(
                "Preparing registered point layers",
                [
                    str(RUNTIME.parent / "flint-platform-env/bin/python"),
                    str(HERE / "capture_layers.py"),
                    str(work),
                    str(layers),
                ],
                False,
            )
            if (layers / "frame.json").exists():
                run(
                    "Preserving the surface model",
                    base
                    + [
                        "-v",
                        f"{work}:/flight:ro",
                        "-v",
                        f"{layers}:/layers",
                        "--entrypoint",
                        "python3",
                        image,
                        "/scripts/terrain_export.py",
                        profile,
                        "--surface",
                    ],
                )
                obj = work / "odm_texturing/odm_textured_model_geo.obj"
                if obj.is_file() and not (layers / "surface.glb").exists():
                    run(
                        "Reading full-scene textures",
                        base
                        + [
                            "-v",
                            f"{work}:/flight:ro",
                            "-v",
                            f"{layers}:/layers",
                            "--entrypoint",
                            "python3",
                            image,
                            "-c",
                            "from modules.gltf import obj2glb; obj2glb('/flight/odm_texturing/odm_textured_model_geo.obj', '/layers/source.glb', draco_compression=False)",
                        ],
                    )
                    run(
                        "Indexing supported 3D surfaces",
                        [
                            str(RUNTIME.parent / "flint-platform-env/bin/python"),
                            str(HERE / "support_mesh.py"),
                            str(layers / "source.glb"),
                            str(layers / "dense.bin"),
                            str(layers / "surface.glb"),
                            "0.32",
                        ],
                        False,
                    )
        except RuntimeError as error:
            print("Optional layer unavailable:", error, file=log, flush=True)
    if (folder / "cancel").exists():
        raise Cancelled()
    asset = PROJECT / "assets" / (folder.name + ".glb")
    asset.parent.mkdir(exist_ok=True, parents=True)
    staging = asset.with_suffix(".partial")
    mesh = work / "terrain.glb"
    if mesh.is_symlink() or not mesh.is_file():
        raise ValueError("Invalid terrain mesh")
    if not asset.exists():
        shutil.copyfile(mesh, staging)
        os.link(staging, asset)
        staging.unlink()
    elif not filecmp.cmp(mesh, asset, shallow=False):
        raise ValueError("An existing asset has different contents. It was preserved.")
    print("Terrain published", file=log, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    folder = Path(sys.argv[1])
    if "--managed" in sys.argv:
        lease = (folder / OWNER).open("a+")
        fcntl.flock(lease, fcntl.LOCK_EX)
        if not (folder / "starting").exists():
            sys.exit("Job submission was withdrawn.")
        (folder / "starting").unlink()
    with (folder / "build.log").open("a") as log:
        try:
            while not (gate := lock(folder.parent / ".flint-processor")):
                if (folder / "cancel").exists():
                    raise Cancelled()
                time.sleep(1)
            with gate:
                process(folder, log)
            status = "Ready"
        except Cancelled:
            status = "Cancelled"
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            print(str(error), file=log, flush=True)
            status = "Failed"
        publish(folder / "state", status)
