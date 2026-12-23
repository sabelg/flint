"""Compare the archived Yokohama renderer and a private viewer at identical shots on hardware."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from skimage.metrics import structural_similarity

from .client import Flint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "original", help="Loopback HTTP URL serving the original web-yokohama build"
    )
    parser.add_argument("project")
    parser.add_argument("job")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    origin = os.environ["FLINT_URL"]
    client = Flint(origin, Path(os.environ["FLINT_KEY_FILE"]).read_text().strip())
    scores = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROME_BIN", "/usr/bin/google-chrome"),
            headless=False,
            args=[
                "--use-gl=angle",
                "--use-angle=gl",
                "--ozone-platform=x11",
                "--ignore-gpu-blocklist",
                "--window-position=-1600,0",
            ],
        )
        for mode in ("original", "studio"):
            p = browser.new_page(
                viewport={"width": 960, "height": 540}, device_scale_factor=1
            )
            if mode == "original":
                p.add_init_script(
                    "window.testTime=400;const raf=window.requestAnimationFrame;window.requestAnimationFrame=cb=>raf.call(window,()=>cb(window.testTime));"
                )
                p.goto(args.original)
                p.wait_for_function(
                    "document.getElementById('stat').textContent.includes('149k')"
                )
                p.evaluate("document.getElementById('playBtn').click()")
            else:
                t = client.request(
                    f"/v1/projects/{args.project}/jobs/{args.job}/viewer-ticket", {}
                )["viewer"]
                p.goto(urljoin(origin, t))
                p.wait_for_selector("body[data-ready=true]", state="attached")
            p.add_style_tag(
                content="body *:not(main):not(canvas){visibility:hidden!important}"
            )
            adapter = p.locator("canvas").first.evaluate(
                """c=>{let g=c.getContext('webgl2'),e=g.getExtension('WEBGL_debug_renderer_info');return e?g.getParameter(e.UNMASKED_RENDERER_WEBGL):''}"""
            )
            if not adapter or any(
                sw in adapter.lower() for sw in ("swiftshader", "llvmpipe", "software")
            ):
                raise ValueError("Physical GPU required")
            for i, seconds in enumerate((0.4, 8, 15.5, 24.5)):
                mood = "dusk" if i % 2 else "sunset"
                if mode == "original":
                    p.evaluate(
                        """([i,t,m])=>{window.testTime=t*1000;document.getElementById('shot'+i).click();document.getElementById(m==='dusk'?'mDusk':'mSunset').click()}""",
                        [i, seconds, mood],
                    )
                else:
                    p.locator("#angle").select_option(str(seconds), force=True)
                    p.locator("#look").select_option(mood, force=True)
                p.evaluate(
                    "()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>requestAnimationFrame(done))))"
                )
                p.screenshot(path=args.output / f"{mode}-{i}.png")
            if mode == "studio":
                with p.expect_download(timeout=90000) as download:
                    p.evaluate("document.getElementById('btn4k').click()")
                png = args.output / "yokohama-4k.png"
                download.value.save_as(png)
                with Image.open(png) as image:
                    if image.size != (3840, 2160):
                        raise ValueError("Incorrect production raster")
            p.close()
        browser.close()
    for i in range(4):
        a, b = [
            np.array(Image.open(args.output / f"{mode}-{i}.png").convert("RGB"))
            for mode in ("original", "studio")
        ]
        scores[str(i)] = {
            "ssim": float(structural_similarity(a, b, channel_axis=2, data_range=255)),
            "rmse": float(np.mean((a.astype(float) - b) ** 2) ** 0.5),
        }
    result = {"gpu": adapter, "resolution": [960, 540], "shots": scores}
    (args.output / "parity.json").write_text(json.dumps(result, indent=2))
    print(result)
    if min(m["ssim"] for m in scores.values()) < 0.995:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
