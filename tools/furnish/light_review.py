"""Matched material review under warm, cool, and moving point lights in Flint."""
import json
from pathlib import Path
import tempfile
from . import GALLERY
from .jobs import write_json
from .review_render import browser, open_plate, set_camera, load, screenshot, projected_box


def save_sweep_pair(authored, edited, boxes, path):
    from PIL import Image

    left, top, right, bottom = [
        fn(b[i] for b in boxes.values()) for i, fn in enumerate((min, min, max, max))
    ]
    crop = (left - 16, top - 16, right + 16, bottom + 16)
    frames = []
    for a, b in zip(authored, edited, strict=True):
        a, b = a.crop(crop), b.crop(crop)
        frame = Image.new("RGB", (2 * a.width, a.height))
        frame.paste(a, (0, 0))
        frame.paste(b, (a.width, 0))
        frames.append(frame)
    frames[0].save(
        path, lossless=True, save_all=True, append_images=frames[1:], duration=135, loop=0
    )


def run(args):
    from PIL import ImageChops, ImageStat
    from statistics import mean

    scene = args.project
    p = json.loads((scene / "project.json").read_text())
    source = scene / next(a["mesh"] for a in p["assets"] if a["id"] == "lantern")
    cam = dict(eye=[0, 2.47, 0.67], target=[0, 2.30, -1.16])
    rigs = {
        "warm": [([0.48, 2.56, -0.65], [1, 0.57, 0.24])],
        "cool": [([0.48, 2.56, -0.65], [0.54, 0.79, 1])],
        "sweep": [([x / 5, 2.48, -0.58], [1, 0.94, 0.83]) for x in range(-4, 5)],
    }
    finishes = {"authored": None, "polished": ("brass", 0.12, 0.96), "frosted": ("glass", 0.85, 0)}
    if args.out.exists():
        raise ValueError("Choose a new light review directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp, browser(scene) as (c, url):
        dest = Path(tmp) / "lights"
        dest.mkdir()
        open_plate(c, url, p["environment"]["desktop"]["page"], 640, 420)
        set_camera(c, cam)
        boxes = {}
        for name, x in (("control", 0.38), ("test", -0.38)):
            load(c, source, [x, 2, -1.16], name)
            boxes[name] = projected_box(c, 640, 420, 0)
        records = []
        for rig, samples in rigs.items():
            series = {k: [] for k in finishes}
            for i, (position, color) in enumerate(samples):
                c.evaluate(
                    f"window.keyLight=v.addPlacementLight(...{json.dumps(position)},...{json.dumps(color)},6,3);tick()"
                )
                for name, finish in finishes.items():
                    c.evaluate("subject.setFinish('brass');subject.setFinish('glass');tick()")
                    if finish:
                        material, rough, metal = finish
                        c.evaluate(
                            f"subject.setFinish('{material}',{{roughness:{rough},metallic:{metal}}});tick()"
                        )
                    series[name].append(screenshot(c))
                c.evaluate("keyLight.remove();tick()")
                for name in ("polished", "frosted"):
                    diff = ImageChops.difference(series["authored"][i], series[name][i])
                    control = mean(ImageStat.Stat(diff.crop(boxes["control"])).mean)
                    changed = mean(ImageStat.Stat(diff.crop(boxes["test"])).mean)
                    records.append(
                        dict(
                            rig=rig,
                            sample=i,
                            finish=name,
                            controlMeanDelta=round(control, 4),
                            testMeanDelta=round(changed, 4),
                        )
                    )
                    if control > 1 or changed <= control + 0.1:
                        raise ValueError(
                            f"Material response or control failed: {rig} {name} {control} {changed}"
                        )
            for name, images in series.items():
                frames = images + images[-2:0:-1] if len(images) > 1 else images
                frames[0].save(
                    dest / f"{rig}-{name}.webp",
                    lossless=True,
                    save_all=len(frames) > 1,
                    append_images=frames[1:],
                    duration=135,
                    loop=0,
                )
            if rig == "sweep":
                for name in ("polished", "frosted"):
                    forward = series["authored"]
                    edited = series[name]
                    save_sweep_pair(
                        forward + forward[-2:0:-1],
                        edited + edited[-2:0:-1],
                        boxes,
                        dest / f"sweep-pair-{name}.webp",
                    )
                sweep_change = mean(
                    ImageStat.Stat(
                        ImageChops.difference(series["polished"][0], series["polished"][-1]).crop(
                            boxes["test"]
                        )
                    ).mean
                )
                if sweep_change <= 0.5:
                    raise ValueError("The sweep produced no measurable response")
        write_json(
            dest / "report.json",
            dict(
                camera=cam,
                rigs=rigs,
                crops=boxes,
                records=records,
                sweepMeanDelta=round(sweep_change, 3),
                viewport=[640, 420],
                pointPower=6,
                pointRadius=3,
            ),
        )
        dest.rename(args.out)


def add_command(subs):
    p = subs.add_parser("light-study", help="Render matched lantern materials and a light sweep")
    p.add_argument("--project", default=GALLERY, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.set_defaults(run=run)
