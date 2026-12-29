"""Produce the self-contained tour and an HTTPS-ready static bundle."""
import base64
import json
import mimetypes
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "build/golf"
SITE = OUT / "site"

def data_url(path):
    mime = {".wgsl": "text/plain", ".gz": "application/octet-stream"}.get(path.suffix)
    mime = mime or mimetypes.guess_type(path)[0] or "application/octet-stream"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")

def package():
    files = [SITE / name for name in ["runtime.wasm", "benchmark.js", "scene.gz", "grade.wgsl", "landscape.wgsl",
        "trees.png", "survey.png", "planting.png", "rough_wood.jpg", "rock_face.jpg",
        "aerial_grass_rock.jpg", "grass_path_2.jpg", "morning.gz", "sunset.gz",
        "floor.jpg", "floor_n.jpg", "wood_n.jpg", "rock_n.jpg", "brick.jpg", "prints.jpg", "cover.png", "field.bin", "detail.bin"]]
    data = {p.name: data_url(p) for p in files}
    index, controls, game = [SITE / n for n in ("index.html", "sketch_walk.js", "app.js")]
    with ZipFile(OUT / "Aspen-Golf-WebGPU.zip", "w", ZIP_DEFLATED, compresslevel=9) as archive:
        for path in [index, controls, SITE / "reflections.js", SITE / "field_tiles.js", SITE / "webgpu_pacing.js", SITE / "runtime.js", game, *files]:
            archive.write(path, path.name)
    source = game.read_text()
    page = index.read_text()
    scripts = '<script src="sketch_walk.js"></script><script src="reflections.js"></script><script src="field_tiles.js"></script><script src="webgpu_pacing.js"></script><script src="runtime.js"></script><script src="app.js"></script>'
    if page.count(scripts) != 1 or source.count("await fetch(path)") != 1 or source.count("baseMap.src='survey.png'") != 1:
        raise RuntimeError("Update the offline entry points to match the WebGPU host")
    source = source.replace("await fetch(path)", "await fetch(embedded[path])")
    source = source.replace("baseMap.src='survey.png'", "baseMap.src=embedded['survey.png']")
    code = "<script>const embedded=" + json.dumps(data) + ";</script>\n" + \
           "<script>" + controls.read_text() + "\n" + (SITE / "reflections.js").read_text() + "\n" + (SITE / "field_tiles.js").read_text() + "\n" + (SITE / "webgpu_pacing.js").read_text() + "\n" + (SITE / "runtime.js").read_text() + "</script>\n<script>" + source + "</script>"
    (OUT / "Aspen-Golf.html").write_text(page.replace(scripts, code))
    with ZipFile(OUT / "Aspen-Golf-source.zip", "w", ZIP_DEFLATED, compresslevel=9) as archive:
        for p in [*sorted(HERE.glob("*")), *sorted((HERE / "art").glob("*"))]:
            if p.is_file() and not p.name.startswith("."):
                archive.write(p, p.relative_to(HERE.parents[1]))
        for path in ["tools/sketch_walk.js", "tools/webgpu_pacing.js", "src/flint/render/draw_ranges.mojo",
                     "tests/test_flint_v5_draw_ranges.mojo", "tests/js/test_webgpu_pacing.cjs"]:
            archive.write(HERE.parents[1] / path, path)

if __name__ == "__main__":
    package()
