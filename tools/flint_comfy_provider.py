#!/usr/bin/env python3
"""Optional localhost ComfyUI adapter for the native Flint Studio job protocol."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import urlencode, quote
from urllib.request import Request, urlopen
from uuid import uuid4


def render(request, directory, config_path):
    config = json.loads(config_path.read_text())
    options = request["options"]
    workflow = config["workflows"][options["workflow"]]
    graph = json.loads((config_path.parent / workflow["graph"]).read_text())
    client = uuid4().hex
    port = int(config.get("port", 8188))
    if not 1 <= port <= 65535:
        raise ValueError("Invalid local ComfyUI port")
    base = f"http://127.0.0.1:{port}"

    def bind(field, value):
        node, socket = workflow["bindings"][field]
        if socket not in graph[node]["inputs"]:
            raise ValueError(f"Workflow has no input {node}.{socket}")
        graph[node]["inputs"][socket] = value

    for key in ("prompt", "seed"):
        if key in options:
            bind(key, options[key])
    if options.get("image"):
        path = (Path.cwd() / options["image"]).resolve()
        if not path.is_relative_to(Path.cwd()) or path.suffix.lower() != ".png":
            raise ValueError("Choose a project PNG for the reference")
        boundary = uuid4().hex
        name = f"flint-{client}.png"
        body = (
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
                "Content-Type: image/png\r\n\r\n"
            ).encode()
            + path.read_bytes()
            + f"\r\n--{boundary}--\r\n".encode()
        )
        with urlopen(
            Request(
                base + "/upload/image",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            ),
            timeout=60,
        ) as response:
            bind("image", json.load(response)["name"])
    (directory / "workflow.json").write_text(json.dumps(graph, indent=2))
    with urlopen(
        Request(
            base + "/prompt",
            data=json.dumps({"prompt": graph, "client_id": client}).encode(),
            headers={"Content-Type": "application/json"},
        ),
        timeout=30,
    ) as response:
        job = json.load(response)["prompt_id"]
    (directory / "provider-job.json").write_text(
        json.dumps({"prompt_id": job, "workflow": options["workflow"]})
    )
    deadline = time.monotonic() + int(config.get("timeout_seconds", 1800))
    while time.monotonic() < deadline:
        with urlopen(base + "/history/" + quote(job, safe=""), timeout=30) as response:
            record = json.load(response).get(job)
        if record:
            if record["status"]["status_str"] != "success":
                raise ValueError(
                    "ComfyUI generation failed: "
                    + str(record["status"].get("messages", []))[:500]
                )
            node, group = workflow["output"]
            outputs = record["outputs"][node][group]
            if len(outputs) != 1:
                raise ValueError("Configure one output per job")
            item = outputs[0]
            suffix = Path(item["filename"]).suffix.lower()
            if suffix not in (
                ".png",
                ".jpg",
                ".webp",
                ".wav",
                ".flac",
                ".mp3",
                ".mp4",
                ".webm",
                ".gif",
                ".glb",
                ".hdr",
                ".exr",
            ):
                raise ValueError("Unsupported output format")
            dest = directory / (
                "preview.png" if suffix == ".png" else "generated" + suffix
            )
            query = urlencode({k: item[k] for k in ("filename", "subfolder", "type")})
            with urlopen(
                base + "/view?" + query, timeout=120
            ) as response, dest.with_suffix(".part").open("xb") as output:
                shutil.copyfileobj(response, output)
            if not dest.with_suffix(".part").stat().st_size:
                raise ValueError("Empty provider output")
            dest.with_suffix(".part").rename(dest)
            with dest.open("rb") as output:
                sha = hashlib.file_digest(output, "sha256").hexdigest()
            (directory / "output.json").write_text(
                json.dumps({"artifact": dest.name, "sha256": sha, "prompt_id": job})
            )
            return
        time.sleep(1)
    raise TimeoutError(f"Local generation timed out. ComfyUI prompt ID {job}")


if __name__ == "__main__":
    render(
        json.loads(Path(sys.argv[1]).read_text()),
        Path(sys.argv[2]),
        Path(os.environ["FLINT_COMFY_CONFIG"]),
    )
