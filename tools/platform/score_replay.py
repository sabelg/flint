"""Score the actual browser shader at held-out calibrated cameras, without a server."""

import argparse
import base64
import json
import os
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

DRAW = """f => {
  const m=f.transform_matrix, column=(i,s=1)=>m.slice(0,3).map(row=>s*row[i]);
  layer.drawCalibrated({eye:column(3),right:column(0),up:column(1),forward:column(2,-1),
    width:f.w,height:f.h,fx:f.fl_x,fy:f.fl_y,cx:f.cx,cy:f.cy});
  const canvas=document.createElement('canvas');canvas.width=f.w;canvas.height=f.h;
  const ctx=canvas.getContext('2d');ctx.fillStyle='black';ctx.fillRect(0,0,f.w,f.h);
  ctx.drawImage(layer.canvas,0,0);return canvas.toDataURL('image/png').split(',')[1];
}"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splat", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--shader",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "flint_splats.js",
    )
    p.add_argument("--sh1", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    frames = json.loads(args.manifest.read_text())["frames"]
    result = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.environ.get("CHROME_BIN", "/usr/bin/google-chrome"),
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        page = browser.new_page()
        origin = "http://127.0.0.1"
        page.route(
            origin + "/",
            lambda r: r.fulfill(
                content_type="text/html", body='<canvas id="base"></canvas>'
            ),
        )
        page.route(
            origin + "/model.splat",
            lambda r: r.fulfill(
                content_type="application/octet-stream", path=args.splat
            ),
        )
        if args.sh1:
            page.route(
                origin + "/model.sh1",
                lambda r: r.fulfill(
                    content_type="application/octet-stream", path=args.sh1
                ),
            )
        page.goto(origin + "/")
        page.add_script_tag(path=args.shader)
        page.evaluate(
            """async(sh)=>{window.layer=await FlintSplats.attach({canvas:document.querySelector('canvas'),url:'/model.splat',shData:sh?await (await fetch('/model.sh1')).arrayBuffer():null,viewer:{getCameraState:()=>null}})}""",
            bool(args.sh1),
        )
        for f in frames:
            raw = base64.b64decode(page.evaluate(DRAW, f))
            name = Path(f["file_path"]).name
            (args.output / name).write_bytes(raw)
            with (
                Image.open(BytesIO(raw)) as im,
                Image.open(args.manifest.parent / f["file_path"]) as ref,
            ):
                actual = np.array(im.convert("RGB"))
                expected = np.array(ref.convert("RGB"))
            result.append(
                {
                    "frame": name,
                    "psnr": peak_signal_noise_ratio(expected, actual, data_range=255),
                    "ssim": structural_similarity(
                        expected, actual, data_range=255, channel_axis=2
                    ),
                }
            )
        browser.close()
    report = json.dumps(result, indent=2)
    (args.output / "report.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
