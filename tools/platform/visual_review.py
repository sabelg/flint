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
    args = parser.parse_args()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    origin = os.environ["FLINT_URL"]
    client = Flint(origin, Path(os.environ["FLINT_KEY_FILE"]).read_text().strip())
    report_path = args.output / "results.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROME_BIN", "/usr/bin/google-chrome"),
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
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
                frames = []

                def shot(index, page=page, folder=folder, frames=frames):
                    page.screenshot(path=folder / f"{index}.png")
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
                    "browser": "Chromium SwiftShader",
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
            print(name, report[name], flush=True)
            (args.output / "results.json").write_text(json.dumps(report, indent=2))
        browser.close()
    if any("error" in item for item in report.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
