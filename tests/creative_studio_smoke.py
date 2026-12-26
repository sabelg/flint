"""Exercise the native Studio executable, project run library and localhost provider."""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests/e2e_studio/common"))
from mcp_client import McpStdioClient, tool_payload


def smoke(binary, project):
    def run(key, options, success=True, env=None):
        cmd = [
            binary,
            "--project",
            str(project),
            "--creative",
            key,
            "--creative-options",
            json.dumps(options),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=env)
        assert (proc.returncode == 0) == success, (key, proc.stdout, proc.stderr)
        path = next(
            Path(line)
            for line in proc.stdout.splitlines()
            if line.endswith("/run.json")
        )
        receipt = json.loads(path.read_text())
        assert receipt["state"] == ("complete" if success else "failed"), receipt
        return path.parent / receipt["detail"] if success else path

    assert (
        run("image", {"width": 128, "height": 96}).read_bytes().startswith(b"\x89PNG")
    )
    run("text-video", {"prompt": ""}, success=False)
    run("text-video", {"prompt": "roll", "guide_steps": 1}, success=False)
    run("text-video", {"prompt": "roll", "motion_guide": ""}, success=False)
    run("text-video", {"prompt": "roll", "motion_guide": "../outside.png"}, success=False)
    run("text-video", {"prompt": "roll", "model_variant": "typo"}, success=False)
    run("text-video", {"prompt": "roll", "fps": 0}, success=False)
    run("text-video", {"prompt": "roll", "guidance_scale": 9}, success=False)
    run("text-video", {"prompt": "roll", "negative_prompt": "still"}, success=False)
    mesh = run("mesh", {"preset": "arch_bay", "seed": 1})
    assert mesh.read_bytes().startswith(b"glTF")
    assert run("environment", {"width": 64}).read_bytes().startswith(b"#?")
    material = run("material", {"size": 32})
    assert material.is_file() and (material.parent / "normal_gl.png").is_file()
    audio = run("audio", {"duration": 1})
    with wave.open(str(audio)) as clip:
        assert clip.getnframes() == clip.getframerate()
    run("film", {"shots": [{"image": "../missing.png", "frames": 2}]}, success=False)
    recipe = {
        "steps": [
            {"id": "sound", "workflow": "audio", "options": {"duration": 1}},
            {
                "id": "edit",
                "workflow": "film",
                "options": {
                    "width": 128,
                    "height": 96,
                    "audio": "@sound",
                    "shots": [{"preset": "beat_kinetic_card", "frames": 3}],
                },
            },
        ]
    }
    (project / "production.json").write_text(json.dumps(recipe))
    film = run("production", {"recipe": "production.json"})
    data = film.read_bytes()
    assert all(box in data for box in (b"ftyp", b"avc1", b"vide", b"soun"))
    assert json.loads((film.parent / "step.json").read_text())["state"] == "complete"

    # Run the actual adapter through Studio against a deterministic local HTTP fixture.
    png = (material.parent / "preview.png").read_bytes()

    class ComfyFixture(BaseHTTPRequestHandler):
        def reply(self, data):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                data if isinstance(data, bytes) else json.dumps(data).encode()
            )

        def do_POST(self):
            graph = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert (
                self.path == "/prompt"
                and graph["prompt"]["6"]["inputs"]["text"] == "cobalt"
            )
            self.reply({"prompt_id": "proof"})

        def do_GET(self):
            if self.path == "/history/proof":
                self.reply(
                    {
                        "proof": {
                            "status": {"status_str": "success"},
                            "outputs": {
                                "9": {
                                    "images": [
                                        {
                                            "filename": "out.png",
                                            "subfolder": "",
                                            "type": "output",
                                        }
                                    ]
                                }
                            },
                        }
                    }
                )
            elif self.path.startswith("/view?"):
                self.reply(png)
            else:
                self.send_error(404)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), ComfyFixture) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        config = {
            "port": server.server_port,
            "workflows": {
                "fixture": {
                    "graph": "graph.json",
                    "bindings": {"prompt": ["6", "text"]},
                    "output": ["9", "images"],
                }
            },
        }
        (project / "config.json").write_text(json.dumps(config))
        (project / "graph.json").write_text(json.dumps({"6": {"inputs": {"text": ""}}}))
        try:
            result = run(
                "model",
                {"workflow": "fixture", "prompt": "cobalt"},
                env={
                    **os.environ,
                    "FLINT_CREATIVE_PROVIDER": str(
                        ROOT / "tools/flint_comfy_provider.py"
                    ),
                    "FLINT_COMFY_CONFIG": str(project / "config.json"),
                },
            )
            assert result.read_bytes() == png
            assert (
                json.loads((result.parent / "output.json").read_text())["sha256"]
                == hashlib.sha256(png).hexdigest()
            )
        finally:
            server.shutdown()
            thread.join()

    with McpStdioClient(
        [binary, "--mcp-stdio", "--project", str(project)], allow_stderr=True
    ) as client:
        names = {tool["name"] for tool in client.list_tools()}
        for name in ("workflows", "history", "run", "place"):
            assert "creative." + name in names

        def call(name, args):
            response = client.request(
                "tools/call", {"name": "creative." + name, "arguments": args}
            )
            assert "error" not in response and not response["result"].get(
                "isError"
            ), response
            return tool_payload(response["result"])

        placed = client.call_tool("creative.place", {"id": mesh.parent.name})
        entity = placed["entity_id"]
        assert entity >= 0
        assigned = client.call_tool(
            "creative.place", {"id": material.parent.name, "entity_id": entity}
        )
        assert assigned["entity_id"] == entity
        client.call_tool_expect_error("creative.place", {"id": "../missing"})
        workflows = call("workflows", {})
        assert "production" in json.dumps(workflows)
        receipt = call(
            "run",
            {
                "workflow": "audio",
                "title": "MCP soundtrack",
                "options": {"duration": 1},
            },
        )
        assert "sound.wav" in json.dumps(receipt)
        assert "MCP soundtrack" in json.dumps(call("history", {}))
    print(
        "Creative Studio CLI, project recipes, local provider protocol and MCP passed."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studio", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="flint-creative-test-") as work:
        smoke(str(args.studio.resolve()), Path(work))
