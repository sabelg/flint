"""Atomic job state and process-owned locks survive the SSH session."""

import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = Path.home()
ROOT = Path(os.getenv("FLINT_FLIGHTS", HOME / "DroneFlights"))
PROJECT = Path(os.getenv("FLINT_PROJECT", HOME / "DroneTerrain"))
RUNTIME = Path(os.getenv("FLINT_REMOTE", HOME / ".local/share/flint-remote"))
OWNER = "capture.lock"


def publish(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(value)
    os.replace(pending, path)


def lock(path):
    file = path.open("a+")
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        file.close()
        return None
    return file


def state(folder):
    path = folder / "state"
    status = path.read_text().strip() if path.exists() else "Uploading"
    if status == "Processing" and (folder / OWNER).exists():
        lease = lock(folder / OWNER)
        if lease:
            lease.close()
            marker = folder / "starting"
            if not marker.exists() or time.time() - marker.stat().st_mtime > 10:
                return "Interrupted"
    return status


def start(folder, profile="Balanced"):
    lease = lock(folder / OWNER)
    if not lease:
        raise ValueError("This flight is running.")
    with lease:
        status = state_before_lock(folder)
        if status not in ("Uploading", "Failed", "Cancelled", "Processing"):
            raise ValueError("This flight is already published.")
        if status == "Uploading":
            publish(folder / "profile", profile)
        (folder / "cancel").unlink(missing_ok=True)
        publish(folder / "stage", "Queued")
        (folder / "started").touch()
        command = [sys.executable, str(HERE / "worker.py"), str(folder)]
        managed = os.getenv("FLINT_MANAGED_JOBS") == "1"
        if managed:
            (folder / "starting").touch()
        publish(folder / "state", "Processing")
        try:
            if managed:
                # The user manager owns the process even after the SSH scope exits.
                subprocess.run(
                    [
                        "systemd-run",
                        "--user",
                        "--quiet",
                        "--collect",
                        "--service-type=exec",
                        "--setenv=FLINT_PROJECT=" + str(PROJECT),
                        "--setenv=FLINT_REMOTE=" + str(RUNTIME),
                        "--setenv=PYTHONDONTWRITEBYTECODE=1",
                        *command,
                        "--managed",
                    ],
                    check=True,
                    timeout=8,
                )
            else:
                subprocess.Popen(
                    command,
                    pass_fds=(lease.fileno(),),
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        except (OSError, subprocess.SubprocessError) as error:
            (folder / "starting").unlink(missing_ok=True)
            publish(folder / "state", "Failed")
            raise ValueError("Could not launch the background processor.") from error


def state_before_lock(folder):
    return (
        (folder / "state").read_text().strip()
        if (folder / "state").is_file()
        else "Uploading"
    )
