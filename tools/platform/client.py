"""Standalone Python 3 client. Only the standard library is required."""

import argparse
import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class Flint:
    def __init__(self, url, key):
        self.url = url.rstrip("/")
        self.key = key

    def request(self, path, body=None, *, raw=None):
        headers = {"Authorization": "Bearer " + self.key}
        data = None
        if raw is not None:
            data = raw
            headers["Content-Type"] = "application/octet-stream"
        elif body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        with urlopen(
            Request(self.url + path, data=data, headers=headers), timeout=120
        ) as result:
            return json.load(result)

    def project(self, name):
        return self.request("/v1/projects", {"name": name})["id"]

    def upload(self, project, path):
        return self.request(
            f"/v1/projects/{project}/assets?" + urlencode({"name": path.name}),
            raw=path.read_bytes(),
        )["id"]

    def capture(self, project, paths, **metadata):
        files = [self.upload(project, path) for path in paths]
        return self.request(
            f"/v1/projects/{project}/captures", dict(assets=files, **metadata)
        )["id"]

    def wait(self, project, job):
        failures = 0
        while True:
            try:
                info = self.request(f"/v1/projects/{project}/jobs/{job}")
                failures = 0
            except (URLError, TimeoutError) as exc:
                if (
                    isinstance(exc, HTTPError) and exc.code not in (502, 503, 504)
                ) or failures >= 4:
                    raise
                failures += 1
                time.sleep(min(8, 2 ** (failures - 1)))
                continue
            if info["state"] in ("done", "partial", "failed", "cancelled"):
                return info
            time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument(
        "--kind",
        choices=["object", "automotive", "terrain", "architecture"],
        default="object",
    )
    args = parser.parse_args()
    c = Flint(
        os.environ["FLINT_URL"], Path(os.environ["FLINT_KEY_FILE"]).read_text().strip()
    )
    project = c.project(args.name)
    files = sorted(
        p
        for p in args.folder.iterdir()
        if p.suffix.lower() in (".jpeg", ".jpg", ".png")
    )
    cap = c.capture(
        project, files, kind=args.kind, source=args.source, license=args.license
    )
    base = f"/v1/projects/{project}"
    job = c.request(base + "/reconstructions", {"capture": cap, "profile": "standard"})
    print(json.dumps(c.wait(project, job["id"]), indent=2))
