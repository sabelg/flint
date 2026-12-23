"""Compare the same model composition across wide and portrait Studio canvases."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from skimage.metrics import structural_similarity

from .client import Flint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("job", help="Reference calibrated to 860:560")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    origin = os.environ["FLINT_URL"]
    client = Flint(origin, Path(os.environ["FLINT_KEY_FILE"]).read_text().strip())
    viewer = client.request(
        f"/v1/projects/{args.project}/jobs/{args.job}/viewer-ticket", {}
    )["viewer"]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROME_BIN", "/usr/bin/google-chrome"),
            headless=False,
            args=[
                "--use-gl=angle",
                "--use-angle=gl",
                "--ozone-platform=x11",
                "--window-position=-1600,0",
            ],
        )
        page = browser.new_page(
            viewport={"width": 860, "height": 560}, device_scale_factor=1
        )
        page.goto(origin.rstrip("/") + viewer)
        page.locator("body[data-ready=true]").wait_for(state="attached")
        style = "main>:not(canvas){visibility:hidden!important}"
        for name, width, height in (
            ("desktop", 860, 560),
            ("wide", 390, 254),
            ("portrait", 390, 700),
        ):
            page.set_viewport_size({"width": width, "height": height})
            page.wait_for_function(
                "([w,h])=>{const c=document.querySelector('canvas');return c.width===w&&c.height===h}",
                arg=[width, height],
            )
            img = Image.open(io.BytesIO(page.screenshot(style=style))).convert("RGB")
            img.save(args.output / (name + ".png"))
        browser.close()
    with (
        Image.open(args.output / "wide.png") as wide,
        Image.open(args.output / "portrait.png") as portrait,
    ):
        h = wide.height
        y = (portrait.height - h) // 2
        reference = np.asarray(wide)
        measured = np.asarray(portrait.crop((0, y, portrait.width, y + h)))
    score = structural_similarity(reference, measured, channel_axis=2, data_range=255)
    result = {
        "portrait_center_ssim": float(score),
        "passed": bool(score >= 0.97 and reference.std(axis=(0, 1)).mean() > 3),
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
