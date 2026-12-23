"""Capture a private deployed viewer through a full orbit, zoom and reset."""

import argparse
import json
import os
import time
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

from .client import Flint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cases", type=Path, help="JSON mapping display names to [project,job]"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--hardware",
        action="store_true",
        help="Require a physical OpenGL adapter on the local display",
    )
    parser.add_argument(
        "--webgpu",
        action="store_true",
        help="Enable Chromium Vulkan for testing WebGPU photographic meshes",
    )
    args = parser.parse_args()
    if args.webgpu and not args.hardware:
        parser.error("--webgpu requires --hardware")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    origin = os.environ["FLINT_URL"]
    client = Flint(origin, Path(os.environ["FLINT_KEY_FILE"]).read_text().strip())
    report_path = args.output / "results.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROME_BIN", "/usr/bin/google-chrome"),
            headless=not args.hardware,
            args=(
                [
                    "--use-gl=angle",
                    "--use-angle=gl",
                    "--ozone-platform=x11",
                    "--enable-gpu",
                    "--ignore-gpu-blocklist",
                    "--window-position=-1600,0",
                ]
                if args.hardware
                else ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
            )
            + (
                ["--enable-features=Vulkan", "--enable-unsafe-webgpu"]
                if args.webgpu
                else []
            ),
        )
        for name, (project, job, *_) in json.loads(args.cases.read_text()).items():
            folder = args.output / name
            folder.mkdir(exist_ok=True)
            page = browser.new_page(viewport={"width": 860, "height": 560})
            try:
                url = client.request(
                    f"/v1/projects/{project}/jobs/{job}/viewer-ticket", {}
                )["viewer"]
                start = time.monotonic()
                page.goto(urljoin(origin, url))
                page.wait_for_function(
                    "document.body.dataset.ready || document.body.dataset.error",
                    timeout=45000,
                )
                if page.locator("body").get_attribute("data-error"):
                    raise ValueError(page.locator("#label").inner_text())
                latency = time.monotonic() - start
                nested = page.locator("main iframe").count() > 0
                surface = (
                    (page.frame_locator("main iframe") if nested else page)
                    .locator("canvas")
                    .first
                )
                renderer = surface.evaluate(
                    """c=>{if(c.dataset.renderBackend==='WebGPU')return 'WebGPU '+c.dataset.adapter;const g=c.getContext('webgl2'); const e=g?.getExtension('WEBGL_debug_renderer_info');return e?g.getParameter(e.UNMASKED_RENDERER_WEBGL):'unknown'}"""
                )
                if args.hardware and (
                    renderer == "unknown"
                    or any(
                        x in renderer.lower()
                        for x in ("swiftshader", "llvmpipe", "software")
                    )
                ):
                    raise RuntimeError("Expected hardware rendering: " + renderer)
                manifest = page.evaluate(
                    """async ([path,ticket])=>(await fetch(path,{headers:{"X-Flint-Viewer":ticket}})).json()""",
                    [f"/v1/view/{project}/{job}", url.split("#")[-1]],
                )
                profile = (
                    manifest["presentation"].get("scene_profile")
                    or page.locator("#look").input_value()
                )
                frames = []

                def shot(
                    index,
                    page=page,
                    folder=folder,
                    frames=frames,
                    surface=surface,
                    nested=nested,
                ):
                    page.screenshot(path=folder / f"{index}.png")
                    if index in ("home", "orbit-3", "zoom", "reset"):
                        if nested:
                            surface.screenshot(path=folder / f"{index}-canvas.png")
                        else:
                            page.screenshot(
                                path=folder / f"{index}-canvas.png",
                                style="main > :not(canvas){visibility:hidden!important}",
                            )
                    with Image.open(folder / f"{index}.png") as img:
                        frames.append(img.convert("RGB").resize((516, 336)))

                def command(key, value, page=page, url=url):
                    page.evaluate(
                        "m=>window.postMessage(m,location.origin)",
                        {"ticket": url.split("#")[-1], "command": key, "value": value},
                    )
                    page.evaluate(
                        "()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))"
                    )

                shot("home")
                for i in range(1, 9):
                    command("orbit", 45)
                    shot(f"orbit-{i}")
                command("zoom", 0.68)
                shot("zoom")
                command("frame", 0)
                shot("reset")
                samples = page.evaluate(
                    """()=>new Promise(done=>{let a=[],last=performance.now();function tick(t){a.push(t-last);last=t;if(a.length<25)requestAnimationFrame(tick);else done(a.slice(1))}requestAnimationFrame(tick)})"""
                )
                motion = page.evaluate(
                    """ticket=>new Promise(done=>{let last=0,samples=[];function tick(t){if(last)samples.push(t-last);last=t;window.postMessage({ticket,command:'orbit',value:5},location.origin);if(samples.length<36)requestAnimationFrame(tick);else done(samples)}requestAnimationFrame(tick)})""",
                    url.split("#")[-1],
                )
                report[name] = {
                    "orbit_raf_ms_p95": round(float(np.percentile(motion, 95)), 2),
                    "orbit_raf_fps_median": round(float(1000 / np.median(motion)), 2),
                    "job": job,
                    "load_s": round(latency, 3),
                    "idle_raf_ms_median": round(float(np.median(samples)), 2),
                    "orbit_image_mean_difference": float(
                        np.abs(
                            np.asarray(frames[0], float) - np.asarray(frames[3], float)
                        ).mean()
                    ),
                    "browser": renderer,
                    "resolution": [860, 560],
                    "renderer_profile": manifest["presentation"].get("scene_profile")
                    or profile,
                    "resource_version": manifest["version"],
                    "visual_assets": manifest["files"],
                    "opening_camera": manifest["presentation"].get("opening_view")
                    or manifest["metrics"].get("opening_view"),
                    "browser_version": browser.version,
                    "pixel_ratio": page.evaluate("devicePixelRatio"),
                }
                frames[0].save(
                    folder / "orbit.webp",
                    save_all=True,
                    append_images=frames[1:],
                    duration=280,
                    loop=0,
                )
                strip = Image.new("RGB", (516 * 3, 360))
                draw = ImageDraw.Draw(strip)
                for k, (label, im) in enumerate(
                    [(name, frames[0]), ("135°", frames[3]), ("Zoom", frames[-2])]
                ):
                    strip.paste(im, (k * 516, 24))
                    draw.text((k * 516 + 6, 5), label, fill="white")
                strip.save(folder / "comparison.jpg")
            except Exception as exc:  # noqa: BLE001 - record individual failed views
                report[name] = {"error": str(exc)}
            finally:
                page.close()
            print(
                name,
                {
                    k: v
                    for k, v in report[name].items()
                    if k not in {"visual_assets", "opening_camera"}
                },
                flush=True,
            )
            (args.output / "results.json").write_text(json.dumps(report, indent=2))
        browser.close()
    if any("error" in item for item in report.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
