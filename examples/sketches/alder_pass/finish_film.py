"""Finish an existing Alder Pass PNG sequence and encode the review film."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("finisher", type=Path, help="compiled finish_overlook Mojo program")
    parser.add_argument("native", type=Path, help="render-sequence output with render.json and frames")
    parser.add_argument("output", type=Path, help="new destination directory")
    parser.add_argument("--job", type=Path, help="render job used for the native sequence")
    parser.add_argument("--look", choices=[*(str(i) for i in range(10)), "sunbreak", "woodland", "morning", "natural"], help="cinematic finish")
    parser.add_argument("--frame-range", nargs=2, type=int, metavar=("FIRST", "LAST"),
                        help="finish an inclusive contiguous sample in original sequence time")
    args = parser.parse_args()
    home = Path(__file__).resolve().parent
    executable = args.finisher.resolve(strict=True)
    receipt = json.loads((args.native / "render.json").read_text())
    job_path = (args.job or home / "overlook.json").resolve(strict=True)
    asset_root = job_path.parent
    job = json.loads(job_path.read_text())
    hashes = {key: digest((asset_root / job[key]).resolve()) for key in ("scene", "sequence", "environment")}
    sequence = json.loads((asset_root / job["sequence"]).read_text())
    count = round(sequence["fps"] * sequence["duration_sec"])
    first, last = args.frame_range or (0, count - 1)
    if not 0 <= first <= last < count:
        raise ValueError("frame range outside the camera sequence")
    if receipt["source_hashes"] != hashes or receipt["frames"] != list(range(first, last + 1)):
        raise ValueError("native frames or input hashes do not match the requested shot")
    count = last - first + 1
    for key in ("sun", "mood", "exposure", "width", "height"):
        if job[key] != receipt[key]:
            raise ValueError(f"native render uses a different {key}")
    for key in ("placements", "bindings"):
        if receipt.get(key, []) != job.get(key, []):
            raise ValueError(f"native render uses different {key}")
    if receipt["fps"] != sequence["fps"]:
        raise ValueError("native capture rate differs from the camera sequence")
    encoder = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not encoder:
        raise ValueError("set FFMPEG or install ffmpeg with libx264")
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".overlook-", dir=out.parent) as temp:
        folder = Path(temp) / "result"
        frames = folder / "frames"
        frames.mkdir(parents=True)
        workers = min(4, os.cpu_count() or 1, count)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = []
            for i in range(workers):
                start, stop = first + count * i // workers, first + count * (i + 1) // workers
                command = [executable, asset_root / job["scene"], asset_root / job["sequence"],
                           args.native.resolve() / "frames", frames, str(start), str(stop - 1)]
                if args.look is not None:
                    command.append(str(args.look))
                jobs.append(pool.submit(subprocess.run, command, check=True))
            for result in jobs:
                result.result()
        if len(list(frames.glob("*.png"))) != count:
            raise ValueError("missing finished frames")
        film = folder / "preview.mp4"
        subprocess.run([encoder, "-v", "error", "-nostdin", "-framerate", str(receipt["fps"]),
                        "-start_number", str(first), "-i", frames / "%d.png", "-frames:v", str(count), "-c:v", "libx264",
                        "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", film], check=True)
        subprocess.run([encoder, "-v", "error", "-xerror", "-i", film, "-f", "null", "-"], check=True)
        receipt["finishing"] = {"source": "finish_overlook.mojo", "source_sha256": digest(home / "finish_overlook.mojo"),
                                "executable_sha256": digest(executable), "film_sha256": digest(film)}
        if args.look is not None:
            receipt["finishing"]["look"] = int(args.look) if args.look.isdigit() else args.look
        (folder / "render.json").write_text(json.dumps(receipt, indent=2) + "\n")
        folder.rename(out)
    print(out / "preview.mp4")


if __name__ == "__main__":
    main()
