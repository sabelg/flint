"""Prepare a calibrated offline Brush experiment from a completed SfM API job."""

import argparse
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

import cv2

from tools.automotive.calibrated_study import prepare, rectify

from .client import Flint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("job")
    parser.add_argument("dest", type=Path)
    parser.add_argument("--resolution", type=int, default=640)
    args = parser.parse_args()
    url = os.environ["FLINT_URL"].rstrip("/")
    key = Path(os.environ["FLINT_KEY_FILE"]).read_text().strip()
    client = Flint(url, key)
    base = "/v1/projects/" + args.project

    def download(asset):
        with urlopen(
            Request(
                url + base + "/assets/" + asset,
                headers={"Authorization": "Bearer " + key},
            ),
            timeout=60,
        ) as r:
            return r.read()

    job = client.request(base + "/jobs/" + args.job)
    if job["state"] != "done" or job["spec"]["operation"] != "reconstruction":
        raise ValueError("Completed photographic reconstruction required")
    files = job["result"]["files"]
    destination = args.dest.resolve()
    manifest = rectify(
        json.loads(download(files["capture.json"])),
        download(files["cameras.zip"]),
        download,
        destination,
        args.resolution,
    )
    (destination / "provenance.json").write_text(
        json.dumps(
            {
                "project": args.project,
                "job": args.job,
                "capture": job["spec"]["capture"],
                "calibration": "bundle adjustment across registered views",
                "source_files": files,
            },
            indent=2,
        )
    )
    cv2.setNumThreads(1)
    prepare(manifest, destination / "study", args.resolution)


if __name__ == "__main__":
    main()
