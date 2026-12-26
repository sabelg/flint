"""Run independent trial requests on a temporary, offline, loopback llama.cpp server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import secrets
import socket
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


def run(args):
    requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    done = set()
    if args.answers.exists():
        done = {
            json.loads(line)["id"] for line in args.answers.read_text().splitlines()
        }
    requests = [r for r in requests if r["id"] not in done]
    if not requests:
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    key = secrets.token_urlsafe()
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    cmd = [
        str(args.server),
        "-m",
        str(args.model),
        "--offline",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--api-key",
        key,
        "--no-webui",
        "--reasoning",
        "off",
        "--parallel",
        str(args.batch),
        "--ctx-size",
        str(args.batch * 8192),
        "--threads",
        str(args.threads),
        "--threads-batch",
        str(args.threads),
        "--gpu-layers",
        str(args.gpu_layers),
    ]
    with args.answers.with_suffix(".server.log").open("w") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(180):
                if server.poll() is not None:
                    raise RuntimeError(
                        f"llama.cpp exited during startup; see {log.name}"
                    )
                try:
                    with urlopen(
                        Request(base + "/health", headers=headers), timeout=1
                    ) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    time.sleep(1)
            else:
                raise RuntimeError("llama.cpp startup timed out")

            def generate(row):
                body = dict(
                    messages=row["messages"],
                    temperature=0,
                    seed=3641,
                    max_tokens=256,
                    chat_template_kwargs={"enable_thinking": False},
                    cache_prompt=False,
                )
                req = Request(
                    base + "/v1/chat/completions",
                    headers=headers,
                    data=json.dumps(body).encode(),
                )
                started = time.monotonic()
                with urlopen(req, timeout=900) as response:
                    data = json.load(response)
                message = data["choices"][0]
                return dict(
                    id=row["id"],
                    text=message["message"]["content"],
                    finish_reason=message["finish_reason"],
                    input_tokens=data["usage"]["prompt_tokens"],
                    output_tokens=data["usage"]["completion_tokens"],
                    inference_ms=(time.monotonic() - started) * 1000,
                )

            with (
                ThreadPoolExecutor(args.batch) as pool,
                args.answers.open("a", buffering=1) as output,
            ):
                for i, answer in enumerate(pool.map(generate, requests), 1):
                    output.write(json.dumps(answer) + "\n")
                    if i % 10 == 0 or i == len(requests):
                        print(f"{i}/{len(requests)} local completions", flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "model", "requests", "answers"):
        p.add_argument(name, type=Path)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--gpu-layers", type=int, default=0)
    run(p.parse_args())
