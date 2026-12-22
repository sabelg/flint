"""Atomic job state and process-owned locks survive the SSH session."""

import fcntl
import os
import subprocess
import sys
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
            return "Interrupted"
    return status


def start(folder):
    gate = lock(folder.parent / ".flint-processor")
    if not gate:
        raise ValueError("Another flight is running.")
    with gate:
        lease = lock(folder / OWNER)
        if not lease:
            raise ValueError("This flight is running.")
        with lease:
            if state_before_lock(folder) not in (
                "Uploading",
                "Failed",
                "Cancelled",
                "Processing",
            ):
                raise ValueError("This flight is already published.")
            (folder / "cancel").unlink(missing_ok=True)
            publish(folder / "state", "Processing")
            try:
                subprocess.Popen(
                    [sys.executable, str(HERE / "worker.py"), str(folder)],
                    pass_fds=(lease.fileno(), gate.fileno()),
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                publish(folder / "state", "Failed")
                raise


def state_before_lock(folder):
    return (
        (folder / "state").read_text().strip()
        if (folder / "state").is_file()
        else "Uploading"
    )
