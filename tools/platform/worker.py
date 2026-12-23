"""Run bounded offline jobs in fresh Linux mount, PID and network namespaces."""

import fcntl
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import store
from .brush_checkpoint import vertex_count

HERE = Path(__file__).resolve().parent
RAM = int(os.getenv("FLINT_JOB_RAM", str(4 << 30)))
DISK = int(os.getenv("FLINT_JOB_DISK", str(1 << 30)))
TIMEOUT = int(os.getenv("FLINT_JOB_SECONDS", str(1800)))
TYPES = {
    ".json": "application/json",
    ".isolines": "application/octet-stream",
    ".mp4": "video/mp4",
    ".sh1": "application/octet-stream",
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".zip": "application/zip",
    ".glb": "model/gltf-binary",
    ".ply": "application/octet-stream",
    ".svg": "image/svg+xml",
    ".geojson": "application/geo+json",
    ".dxf": "application/dxf",
    ".tif": "image/tiff",
    ".splat": "application/octet-stream",
}


def claim():
    with store.db(True) as conn:
        row = conn.execute(
            """SELECT jobs.* FROM jobs LEFT JOIN job_priorities ON job=jobs.id
               WHERE state='queued' ORDER BY coalesce(priority,0) DESC,created LIMIT 1"""
        ).fetchone()
        if not row:
            return None
        attempt = row["attempts"] + 1
        conn.execute(
            "UPDATE jobs SET state='running',stage='staging',attempts=? WHERE id=?",
            (attempt, row["id"]),
        )
        return dict(row) | {"attempts": attempt}


def sandbox(work, inputs, operation):
    gpu = operation in ("gaussian", "dense", "production")
    envroot = Path(sys.prefix)
    cmd = [
        "prlimit",
        f"--as={RAM}",
        f"--fsize={min(DISK, 512 << 20)}",
        "--nofile=512",
        "--",
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/bin",
        "/bin",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--size",
        str((384 if gpu else 64) << 20),
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        str(envroot),
        str(envroot),
        "--ro-bind",
        str(HERE / "pipelines.py"),
        "/engine/pipelines.py",
        "--ro-bind",
        str(HERE / "web/site-elements.json"),
        "/engine/site-elements.json",
        "--ro-bind",
        str(HERE / "aerial.py"),
        "/engine/aerial.py",
        "--ro-bind",
        str(HERE / "dense.py"),
        "/engine/dense.py",
        "--ro-bind",
        str(HERE / "models.py"),
        "/engine/models.py",
        "--ro-bind",
        str(inputs),
        "/inputs",
        "--bind",
        str(work),
        "/work",
        "--chdir",
        "/work",
    ]
    if Path("/lib64").exists():
        cmd += ["--ro-bind", "/lib64", "/lib64"]
    env = {
        "HOME": "/tmp",
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": os.getenv("FLINT_THREADS", "2"),
        "FLINT_THREADS": os.getenv("FLINT_THREADS", "2"),
        "GDAL_PAM_ENABLED": "NO",
        "QT_QPA_PLATFORM": "offscreen",
        "PROJ_NETWORK": "OFF",
        "CUDA_VISIBLE_DEVICES": "",
    }
    if operation == "production":
        package = Path(os.environ["FLINT_NATIVE_DIR"])
        cmd += [
            "--ro-bind",
            str(package / "render"),
            "/engine/render",
            "--ro-bind",
            str(package / "lib"),
            "/native-lib",
            "--ro-bind",
            str(HERE / "production.py"),
            "/engine/production.py",
        ]
        settings = json.loads((work / "input.json").read_text())
        environment = settings["environment"]
        from .install_lighting import ENVIRONMENTS

        if environment not in ENVIRONMENTS:
            raise ValueError("Unknown native environment")
        cmd += [
            "--ro-bind",
            str(store.ROOT / "lighting" / environment),
            "/engine/render.hdr",
        ]
        env["LD_LIBRARY_PATH"] = "/native-lib"
    if gpu:
        # Vulkan reserves a large address space on UMA. Bound resident memory with the service cgroup.
        cmd.remove(f"--as={RAM}")
        if operation == "gaussian":
            cmd += [
                "--ro-bind",
                str(HERE / "brush_checkpoint.py"),
                "/engine/brush_checkpoint.py",
            ]
            for f in ("calibrated_study.py", "gaussian.py", "surface.py"):
                cmd += [
                    "--ro-bind",
                    str(HERE.parent / "automotive" / f),
                    "/engine/" + f,
                ]
            cmd += [
                "--ro-bind",
                str(HERE / "training.py"),
                "/engine/training.py",
                "--ro-bind",
                os.environ["FLINT_BRUSH"],
                "/engine/brush",
            ]
        cmd += [
            "--ro-bind",
            "/sys",
            "/sys",
            "--ro-bind",
            "/etc/ld.so.cache",
            "/etc/ld.so.cache",
        ]
        for node in [
            "/dev/nvidiactl",
            "/dev/nvidia0",
            "/dev/nvidia-uvm",
            "/dev/dri/renderD128",
        ]:
            if Path(node).exists():
                cmd += ["--dev-bind", node, node]
        env.update(
            CUDA_VISIBLE_DEVICES="0" if operation == "dense" else "",
            VK_DRIVER_FILES="/usr/share/vulkan/icd.d/nvidia_icd.json",
            CUBECL_AUTOTUNE_LEVEL="minimal",
            FLINT_GPU_MAX_SPLATS=os.getenv("FLINT_GPU_MAX_SPLATS", "40000"),
            RAYON_NUM_THREADS="2",
            XDG_RUNTIME_DIR="/tmp",
            XDG_CACHE_HOME="/work/cache",
            HOME="/work",
            RUST_LOG="brush_cli=info",
            RUST_BACKTRACE="1",
        )
    if os.getenv("FLINT_COLMAP"):
        binary = Path(os.environ["FLINT_COLMAP"]).resolve()
        prefix = binary.parent.parent
        cmd += ["--ro-bind", str(prefix), str(prefix)]
        env["FLINT_COLMAP"] = str(binary)
    for k, v in env.items():
        cmd += ["--setenv", k, v]
    return cmd + [str(envroot / "bin/python"), "/engine/pipelines.py"]


def save_checkpoint(folder, job_id):
    # Called only after namespace teardown. Reject links and unexpected input types.
    work = folder / "compute"
    if not work.exists() or not stat.S_ISDIR(work.lstat().st_mode):
        return
    with store.db() as conn:
        row = conn.execute(
            "SELECT spec,state FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
    if not row:
        return
    spec = json.loads(row["spec"])
    if spec["operation"] == "dense":
        directory = work / "dense"
        saved = store.ROOT / "dense-resume" / job_id
        if (
            row["state"] != "done"
            and directory.exists()
            and stat.S_ISDIR(directory.lstat().st_mode)
            and not saved.exists()
        ):
            directory.rename(saved)
        return
    if spec["operation"] == "gaussian":
        if row["state"] in ("done", "partial"):
            return
        directory = work / "checkpoints"
        if not directory.exists() or not stat.S_ISDIR(directory.lstat().st_mode):
            return
        candidates = []
        for p in directory.glob("model_*.ply"):
            step = p.stem.removeprefix("model_")
            if step.isdigit() and vertex_count(p):
                candidates.append((int(step), p))
        candidates.sort(reverse=True)
    elif spec["operation"] == "reconstruction":
        candidates = [(stage, work / f"checkpoint-{stage}.db") for stage in (2, 1)]
    else:
        return
    for stage, path in candidates:
        if not path.exists():
            continue
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size > 128 << 20
        ):
            return
        with store.db(True) as conn:
            job = conn.execute(
                "SELECT project FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            if not job:
                return
            existing = conn.execute(
                "SELECT stage FROM checkpoints WHERE job=?", (job_id,)
            ).fetchone()
            if existing and existing[0] >= stage:
                return
            try:
                asset = store.register(
                    conn,
                    job[0],
                    path,
                    f"{job_id}-stage-{stage}{path.suffix}",
                    "application/octet-stream",
                )
            except ValueError:
                return
            conn.execute(
                "INSERT OR REPLACE INTO checkpoints VALUES(?,?,?)",
                (job_id, stage, asset),
            )
        return


def work_bytes(work):
    total = 0
    for path in work.rglob("*"):
        try:
            total += path.lstat().st_size
        except FileNotFoundError:
            continue
    return total


def execute(job):
    key, project, attempt = job["id"], job["project"], job["attempts"]
    folder = store.ROOT / "work" / f"{key}.{attempt}"
    work = folder / "compute"
    inputs = folder / "inputs"
    running = None
    gpu_lock = None
    try:
        work.mkdir(parents=True)
        inputs.mkdir()
        spec = json.loads(job["spec"])
        disk = DISK
        if spec["operation"] == "dense":
            disk = int(os.getenv("FLINT_DENSE_JOB_DISK", str(DISK)))
            saved = store.ROOT / "dense-resume" / key
            if saved.exists() and stat.S_ISDIR(saved.lstat().st_mode):
                saved.rename(work / "dense")
        with store.db() as conn:
            checkpoint = conn.execute(
                "SELECT stage,digest FROM checkpoints JOIN assets ON asset=assets.id WHERE job=? AND project=?",
                (key, project),
            ).fetchone()
            if checkpoint and spec["operation"] == "gaussian":
                target = (
                    spec.get("steps")
                    or {"preview": 500, "standard": 1500, "ultra": 4500}[
                        spec["quality"]
                    ]
                )
                if checkpoint["stage"] < target:
                    src = store.ROOT / "blobs" / checkpoint["digest"]
                    os.link(src, inputs / "brush-resume.ply")
                    spec["start_iter"] = checkpoint["stage"]
                    with src.open("rb") as f:
                        spec["resume_count"] = int(
                            f.read(8192).split(b"element vertex ", 1)[1].splitlines()[0]
                        )
            elif checkpoint:
                os.link(
                    store.ROOT / "blobs" / checkpoint["digest"], inputs / "resume.db"
                )
                spec["checkpoint_stage"] = checkpoint["stage"]
            if "capture" in spec:
                cap = conn.execute(
                    "SELECT manifest FROM captures WHERE project=? AND id=?",
                    (project, spec["capture"]),
                ).fetchone()
                manifest = json.loads(cap[0])
                keys = manifest["assets"]
                spec["capture_manifest"] = manifest
            else:
                keys = (
                    [spec["model"]]
                    if spec["operation"] in ("scale", "production")
                    else ([spec["logo"]] if spec.get("logo") else [])
                )
            spec["inputs"] = []
            for key_id in keys:
                item = dict(
                    conn.execute(
                        "SELECT * FROM assets WHERE project=? AND id=?",
                        (project, key_id),
                    ).fetchone()
                )
                if not (inputs / key_id).exists():
                    os.link(store.ROOT / "blobs" / item["digest"], inputs / key_id)
                spec["inputs"].append(item | {"path": "/inputs/" + key_id})
            if "reconstruction" in spec:
                parent = conn.execute(
                    "SELECT result FROM jobs WHERE project=? AND id=?",
                    (project, spec["reconstruction"]),
                ).fetchone()
                spec["derived"] = {}
                for name in ("capture.json", "cameras.zip"):
                    asset = json.loads(parent[0])["files"][name]
                    sha = conn.execute(
                        "SELECT digest FROM assets WHERE project=? AND id=?",
                        (project, asset),
                    ).fetchone()[0]
                    os.link(store.ROOT / "blobs" / sha, inputs / name)
                    spec["derived"][name] = "/inputs/" + name
            if spec.get("mask_job"):
                mask = json.loads(
                    conn.execute(
                        "SELECT result FROM jobs WHERE project=? AND id=?",
                        (project, spec["mask_job"]),
                    ).fetchone()[0]
                )["files"]
                for item in spec["inputs"]:
                    if item["media"] not in ("image/jpeg", "image/png"):
                        continue
                    name = "mask-" + item["id"] + ".png"
                    sha = conn.execute(
                        "SELECT digest FROM assets WHERE project=? AND id=?",
                        (project, mask[name]),
                    ).fetchone()[0]
                    os.link(store.ROOT / "blobs" / sha, inputs / name)
            if spec.get("survey"):
                parent = json.loads(
                    conn.execute(
                        "SELECT result FROM jobs WHERE id=? AND project=?",
                        (spec["survey"], project),
                    ).fetchone()[0]
                )
                key_id = parent["files"]["survey.glb"]
                sha = conn.execute(
                    "SELECT digest FROM assets WHERE id=? AND project=?",
                    (key_id, project),
                ).fetchone()[0]
                os.link(store.ROOT / "blobs" / sha, inputs / "survey.glb")
                spec["survey_path"] = "/inputs/survey.glb"
                geo = parent["metrics"].get("georeferencing", parent["metrics"])
                spec["survey_evidence"] = {
                    k: geo[k]
                    for k in (
                        "crs",
                        "vertical_reference",
                        "supported_cell_fraction",
                        "ground_checkpoints",
                        "camera_gps_vertical_rmse_m",
                        "camera_gps_horizontal_rmse_m",
                    )
                    if k in geo
                }
            if spec.get("resume_job") and not spec.get("start_iter"):
                previous = json.loads(
                    conn.execute(
                        "SELECT result FROM jobs WHERE project=? AND id=?",
                        (project, spec["resume_job"]),
                    ).fetchone()[0]
                )
                key_id = previous["files"]["checkpoint.ply"]
                sha = conn.execute(
                    "SELECT digest FROM assets WHERE project=? AND id=?",
                    (project, key_id),
                ).fetchone()[0]
                os.link(store.ROOT / "blobs" / sha, inputs / "brush-resume.ply")
                spec["start_iter"] = previous["metrics"]["steps"]
                spec["resume_count"] = previous["metrics"]["count"]
        (work / "input.json").write_text(json.dumps(spec))
        started = time.monotonic()
        with (folder / "run.log").open("wb") as log:
            if spec["operation"] in ("gaussian", "dense", "production"):
                gpu_lock = (store.ROOT / "gpu.lock").open("a")
                fcntl.flock(gpu_lock, fcntl.LOCK_EX)
            running = subprocess.Popen(
                sandbox(work, inputs, spec["operation"]),
                stdout=log,
                stderr=log,
            )
            while running.poll() is None:
                time.sleep(0.4)
                with store.db() as conn:
                    row = conn.execute(
                        "SELECT state,attempts FROM jobs WHERE id=?", (key,)
                    ).fetchone()
                    if row["state"] != "running" or row["attempts"] != attempt:
                        return
                if time.monotonic() - started > TIMEOUT:
                    raise ValueError("Processing time limit reached")
                if (
                    shutil.disk_usage(folder).free < store.FREE_RESERVE
                    or work_bytes(work) > disk
                ):
                    raise ValueError("Processing storage limit reached")
                with (folder / "run.log").open("rb") as progress:
                    progress.seek(max(0, progress.seek(0, 2) - 512))
                    lines = progress.read().decode(errors="replace").splitlines()
                if lines and lines[-1] in (
                    "SIFT features",
                    "Matching views",
                    "Triangulating",
                    "Training Gaussian splats",
                    "Rectifying registered cameras",
                    "Estimating multi-view depth",
                    "Fusing depth maps",
                ):
                    with store.db() as conn:
                        conn.execute(
                            "UPDATE jobs SET stage=? WHERE id=? AND state='running' AND attempts=?",
                            (lines[-1], key, attempt),
                        )
        if running.returncode:
            with (folder / "run.log").open("rb") as log:
                log.seek(max(0, log.seek(0, 2) - 2048))
                lines = log.read().decode(errors="replace").splitlines()
            raise ValueError(
                lines[-1][:240] if lines else "Worker exited without a result"
            )
        output = work / "output"
        if not stat.S_ISDIR(output.lstat().st_mode):
            raise ValueError("Invalid output directory")
        files = {}
        with store.db(True) as conn:
            row = conn.execute(
                "SELECT state,attempts FROM jobs WHERE id=?", (key,)
            ).fetchone()
            if row["state"] != "running" or row["attempts"] != attempt:
                return
            for path in output.iterdir():
                st = path.lstat()
                if (
                    not stat.S_ISREG(st.st_mode)
                    or st.st_nlink != 1
                    or path.suffix not in TYPES
                ):
                    raise ValueError("Invalid worker artifact")
                files[path.name] = store.register(
                    conn, project, path, path.name, TYPES[path.suffix]
                )
            metrics_file = output / "metrics.json"
            if metrics_file.stat().st_size > 1 << 20:
                raise ValueError("Oversized metrics")
            result = {
                "version": 1,
                "files": files,
                "metrics": json.loads(metrics_file.read_text()),
            }
            partial = result["metrics"].get("trainer_exit", 0) != 0
            conn.execute(
                "UPDATE jobs SET state=?,stage=?,result=?,error=? WHERE id=?",
                (
                    "partial" if partial else "done",
                    "last complete checkpoint" if partial else "complete",
                    json.dumps(result),
                    f"Trainer exited with {result['metrics']['termination']} after the last saved checkpoint"
                    if partial
                    else None,
                    key,
                ),
            )
    except Exception as exc:  # noqa: BLE001 - persist failures at the job boundary
        with store.db() as conn:
            conn.execute(
                """UPDATE jobs SET state='failed',stage='failed',error=?
                         WHERE id=? AND state='running' AND attempts=?""",
                (str(exc)[:300], key, attempt),
            )
    finally:
        if running and running.poll() is None:
            running.kill()
            running.wait()
        if gpu_lock:
            gpu_lock.close()
        save_checkpoint(folder, key)
        shutil.rmtree(folder, ignore_errors=True)


def main():
    store.init()
    slots = max(1, min(int(os.getenv("FLINT_WORKERS", "1")), 4))
    with (store.ROOT / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with store.db() as conn:
            conn.execute(
                "UPDATE jobs SET state='queued',stage='recovered after restart' WHERE state='running'"
            )
        # This directory contains disposable per-attempt intermediates only.
        for item in (store.ROOT / "work").iterdir():
            if item.is_dir():
                save_checkpoint(item, item.name.split(".")[0])
                shutil.rmtree(item)
        with ThreadPoolExecutor(max_workers=slots) as pool:
            active = []
            while True:
                active = [f for f in active if not f.done()]
                if len(active) < slots:
                    job = claim()
                    if job:
                        active.append(pool.submit(execute, job))
                        continue
                time.sleep(0.35)


if __name__ == "__main__":
    main()
