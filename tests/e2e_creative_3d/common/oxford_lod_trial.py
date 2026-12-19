"""Evaluate three Oxford LOD budgets with native geometry checks and matched WebGL renders."""
import argparse
import base64
import gzip
from io import BytesIO
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from acvd.scene import Scene
from oxford_walk_browser import _launch_chrome, exercise

EMBED = re.compile(r'(<script type="application/json" id="embedded">)(.*?)(</script>)', re.S)
# Installed only in the measurement page. Uses the actual gallery shader, draw call and material.
HOOK = """
  window.flintTrialPart = (x,y) => {
    const r=canvas.getBoundingClientRect(),pixel=new Uint8Array(4);
    draw([2*(x-r.left)/r.width-1,1-2*(y-r.top)/r.height]);
    gl.readPixels(0,0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,pixel);gl.bindFramebuffer(gl.FRAMEBUFFER,null);
    const part=hits[pixel[0]+256*pixel[1]+65536*pixel[2]]?.control;
    return part?.name;
  };
  window.flintTrialFloor = () => {
    const model=models.find(m=>m.label===sites[0].id);
    const group=model.groups.find(g=>g.parts.some(p=>p.name==="floor_0"));
    if(!group)throw Error("missing floor");
    const mesh=model.asset.doc.meshes[model.asset.doc.nodes[group.nodes[0]].mesh].primitives[0];
    const box=model.asset.doc.accessors[mesh.attributes.POSITION];
    walking=false;pitch=1.38;yaw=.08;
    target=box.min.map((v,i)=>(box.max[i]+v)/2);
    radius=Math.max(box.max[0]-box.min[0],box.max[2]-box.min[2])*2.1;
    models=[{...model,groups:[group]}];draw();
  };
  window.flintTrialTiming = () => {
    const samples=[],p=new Uint8Array(4);
    for(let i=0;i<30;i++){
      const now=performance.now();draw();
      gl.readPixels(canvas.width>>1,canvas.height>>1,1,1,gl.RGBA,gl.UNSIGNED_BYTE,p);
      if(i>=6)samples.push(performance.now()-now);
    }
    return samples;
  };
"""


def cli(*args, allow_fail=False):
    p = subprocess.run(
        [sys.executable, str(ROOT / "tools/flint_cli.py"), "acvd", *map(str, args)],
        capture_output=True,
        text=True,
    )
    if p.returncode and not (allow_fail and p.returncode == 2):
        raise RuntimeError(p.stderr)
    return json.loads(p.stdout)


def html_with(html, asset):
    def replace(m):
        resources = json.loads(m[2])
        path = next(k for k in resources if k.endswith("/b0/building.glb"))
        resources[path] = base64.b64encode(asset.read_bytes()).decode()
        return m[1] + json.dumps(resources, separators=(",", ":")) + m[3]

    return EMBED.sub(replace, html, count=1)


def capture(html, dest, chrome):
    dest.mkdir()
    (dest / "street").mkdir()
    (dest / "floor").mkdir()
    anchor = "new ResizeObserver(redraw).observe(canvas);"
    if html.count(anchor) != 1:
        raise ValueError("unexpected Oxford gallery entry point")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "review.html"
        page.write_text(html.replace(anchor, HOOK + anchor))
        with _launch_chrome(chrome, Path(tmp)) as b:
            b.call("Page.enable")
            b.call("Runtime.enable")
            b.call(
                "Emulation.setDeviceMetricsOverride",
                width=390,
                height=844,
                deviceScaleFactor=1,
                mobile=True,
            )
            b.call("Page.navigate", url=page.as_uri())
            limit = time.monotonic() + 40
            while b.evaluate("document.querySelector('canvas')?.dataset.ready") != "yes":
                if time.monotonic() > limit:
                    raise RuntimeError("Oxford failed to load")
                time.sleep(0.1)
            b.evaluate("document.querySelector('#walk').click()")

            def screenshot():
                b.evaluate("new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))")
                return Image.open(
                    BytesIO(base64.b64decode(b.call("Page.captureScreenshot", format="png")["data"]))
                ).convert("RGB")

            picks = b.evaluate("({door:flintTrialPart(195,435),window:flintTrialPart(345,428)})")
            if not all(picks.get(k) for k in ("door", "window")):
                raise ValueError("test could not pick both moving panels")
            for pose in [0, 50, 100]:
                b.evaluate(
                    f"(()=>{{const s=document.querySelector('#pose');s.value={pose};s.dispatchEvent(new Event('input'));}})()"
                )
                screenshot().crop((0, 300, 390, 572)).save(dest / "street" / f"pose-{pose}.png")
            times = b.evaluate("flintTrialTiming()")
            b.evaluate("flintTrialFloor()")
            screenshot().crop((0, 150, 390, 690)).save(dest / "floor" / "plan.png")
            if b.exceptions:
                raise RuntimeError(str(b.exceptions))
            return dict(
                picked=picks,
                frames=len(times),
                median_ms=statistics.median(times),
                p95_ms=sorted(times)[math.ceil(0.95 * len(times)) - 1],
            )


def measure_candidate(candidate, stage, out, regions, chrome):
    row = {}
    row["timing"] = capture(candidate, stage / "render", chrome)
    worst = []
    for k, extra in [("street", regions), ("floor", [])]:
        result = cli(
            "visual",
            out / "reference" / k,
            stage / "render" / k,
            "--out",
            stage / (k + "-errors"),
            *extra,
        )
        worst.append(dict(**result["worst"], view=k))
    row["worst"] = max(worst, key=lambda r: r["mean"])
    row["gzip_bytes"] = len(gzip.compress(candidate.encode(), mtime=0))
    row["html_bytes"] = len(candidate.encode())
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--auto-lod", action="store_true", help="Evaluate independent per-part budget selection"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chrome", default="/usr/bin/google-chrome")
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    html = (ROOT / "examples/art_gallery/oxford-district/index.html").read_text()
    resources = json.loads(EMBED.search(html)[2])
    key = next(k for k in resources if k.endswith("/b0/building.glb"))
    src = out / "source.glb"
    src.write_bytes(base64.b64decode(resources[key]))
    scene = Scene.read(src)
    nodes = scene.doc["nodes"]
    tolerances = {"floor": 0.1, "door": 0.002, "window": 0.002}
    regions = [
        "--region",
        "door=169,96,221,178",
        "--region",
        "glass=318,90,366,133",
        "--region",
        "frame=302,72,382,90",
    ]
    baseline = html_with(html, src)
    report = {
        "limits": {"worst_region_mean_flip": 0.02, "mesh_local_tolerances": tolerances},
        "measurement": "390x844 Chromium SwiftShader. 24 timed draws with pixel readback after 6 warm-up draws. Sizes include the embedded district.",
        "source_bytes": len(baseline.encode()),
        "source_gzip_bytes": len(gzip.compress(baseline.encode(), mtime=0)),
        "source_timing": capture(baseline, out / "reference", args.chrome),
        "candidates": [],
    }
    parts = {
        "floor": "floor_0/shape",
        **{k: name + "/shape" for k, name in report["source_timing"]["picked"].items()},
    }
    ids = {
        k: next(i for i, n in enumerate(nodes) if n.get("name") == name) for k, name in parts.items()
    }
    if args.auto_lod:
        plan = {}
        for part, node in ids.items():
            prim = scene.select(str(nodes[node]["mesh"]), 0)
            opts = dict(tolerance=tolerances[part], ratios=[0.45, 0.65, 0.85])
            if part == "door":
                xyz = scene.rows(prim["attributes"]["POSITION"])
                left = min(v[0] for v in xyz)
                opts["pin"] = [i for i, v in enumerate(xyz) if v[0] == left]
            plan[f"{node}:0"] = opts
        (out / "plan.json").write_text(json.dumps(plan))
        stage = out / "auto"
        cli("auto-lod", src, "--plan", out / "plan.json", "--out", stage)
        selection = json.loads((stage / "report.json").read_text())
        assembled = Scene.read(stage / "scene.glb")
        assert len(scene.doc["animations"]) == len(assembled.doc["animations"])
        for orig, final in zip(scene.doc["animations"], assembled.doc["animations"]):
            assert orig["channels"] == final["channels"]
            assert len(orig["samplers"]) == len(final["samplers"])
            for a, b in zip(orig["samplers"], final["samplers"]):
                for field in ("input", "output"):
                    assert scene.rows(a[field]) == assembled.rows(b[field])
        score = measure_candidate(
            html_with(html, stage / "scene.glb"), stage, out, regions, args.chrome
        )
        worst = score["worst"]
        region_parts = {"door": "door", "glass": "window", "frame": "window"}
        affected = "floor" if worst["view"] == "floor" else region_parts.get(worst["region"])
        if affected:
            worst.update(part=affected, node=ids[affected], primitive=0)
        report.update(selection=selection, assembled=score, passed=score["worst"]["mean"] <= 0.02)
        assert selection["triangles_saved"] > 0, "Oxford floor should admit a smaller passing budget"
        # If several nearby parts occupy a failing crop, measure each edit in isolation.
        if not report["passed"]:
            report["part_attribution"] = {}
            for part, node in ids.items():
                trial = out / ("only-" + part)
                key = f"{node}:0"
                if not selection["parts"][key]["budget"]:
                    continue
                single = out / ("plan-" + part + ".json")
                single.write_text(json.dumps({key: plan[key]}))
                cli("auto-lod", src, "--plan", single, "--out", trial)
                measured = measure_candidate(
                    html_with(html, trial / "scene.glb"), trial, out, regions, args.chrome
                )
                report["part_attribution"][part] = dict(node=node, primitive=0, worst=measured["worst"])
        (out / "report.json").write_text(json.dumps(report, indent=2))
        print(
            json.dumps(
                dict(
                    passed=report["passed"],
                    triangles_saved=selection["triangles_saved"],
                    worst=score["worst"],
                    report=str(out / "report.json"),
                )
            )
        )
        if not report["passed"]:
            raise SystemExit(2)
        return
    best = (report["source_gzip_bytes"], "original", baseline, src)
    packed_dir = out / "full-detail"
    packed_dir.mkdir()
    packed = Scene.read(src)
    if not packed.doc.get("extensionsUsed"):
        packed.compact()
    full_file = packed_dir / "full.glb"
    full_file.write_bytes(packed.encode())
    full_html = html_with(html, full_file)
    full_report = measure_candidate(full_html, packed_dir, out, regions, args.chrome)
    assert full_report["worst"]["mean"] == 0.0
    for part, node in ids.items():
        mesh = str(nodes[node]["mesh"])
        assert cli(
            "envelope",
            src,
            full_file,
            "--mesh",
            mesh,
            "--target-mesh",
            mesh,
            "--tolerance",
            tolerances[part],
        )["ok"]
    report["repacked_full_detail"] = full_report
    if full_report["gzip_bytes"] < best[0]:
        best = (full_report["gzip_bytes"], "full-detail", full_html, full_file)
    for ratio in (0.85, 0.65, 0.45):
        stage = out / f"lod-{round(100*ratio)}"
        stage.mkdir()
        source = src
        row = {"budget_ratio": ratio, "parts": {}}
        for part, node in ids.items():
            mesh = str(nodes[node]["mesh"])
            prim = scene.select(mesh, 0)
            faces = scene.entry("accessors", prim["indices"])["count"] // 3
            dest = stage / (part + ".glb")
            pins = []
            if part == "door":
                xyz = scene.rows(prim["attributes"]["POSITION"])
                pins = [
                    arg
                    for i, v in enumerate(xyz)
                    if v[0] == min(p[0] for p in xyz)
                    for arg in ("--pin", i)
                ]
            stat = cli(
                "qem",
                source,
                "--scene",
                "--mesh",
                mesh,
                "--node",
                node,
                "--faces",
                max(1, round(faces * ratio)),
                *pins,
                "--out",
                dest,
            )
            selected = Scene.read(dest).doc["nodes"][node]["mesh"]
            geom = cli(
                "envelope",
                src,
                dest,
                "--mesh",
                mesh,
                "--target-mesh",
                selected,
                "--tolerance",
                tolerances[part],
                "--depth",
                10,
                allow_fail=True,
            )
            row["parts"][part] = dict(
                requested=stat["requested_faces"], actual=stat["triangles"], envelope=geom
            )
            source = dest
        candidate = html_with(html, source)
        row.update(measure_candidate(candidate, stage, out, regions, args.chrome))
        row["passed"] = (
            all(v["envelope"]["ok"] for v in row["parts"].values()) and row["worst"]["mean"] <= 0.02
        )
        if row["passed"] and row["gzip_bytes"] < best[0]:
            best = (row["gzip_bytes"], stage.name, candidate, source)
        (stage / "index.html").write_text(candidate)
        report["candidates"].append(row)
        (out / "report.json").write_text(json.dumps(report, indent=2))
    report["selected"] = best[1]
    page = out / "index.html"
    page.write_text(best[2])
    selected = Scene.read(best[3])

    def tracks(s):
        return [
            (c, s.rows(sampler["input"]), s.rows(sampler["output"]))
            for anim in s.doc["animations"]
            for c in anim["channels"]
            for sampler in [anim["samplers"][c["sampler"]]]
        ]

    assert tracks(scene) == tracks(selected)
    report["preserved_channels"] = len(tracks(scene))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, _launch_chrome(
        args.chrome, Path(tmp)
    ) as b:
        exercise(b, page.as_uri())
    report["touch_walk_passed"] = True
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
