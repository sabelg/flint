#!/usr/bin/env bash
# PHASES: m1
set -euo pipefail
source "$(dirname "$0")/../common/creative_helpers.sh"
make_isolated_tmp flint_web_preview
cd "$TMPD"
bash "$ROOT/tools/flint.sh" sketch "$ROOT/examples/sketches/orrery_of_tides.mojo" --web-preview --frames 3 --fps 12 --out take.html
cat > tile.mojo <<'MOJO'
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.procedural.textures import TexCanvas, mat_pbr
from flint.sketch import Stage3D

def paint(mut stage: Stage3D, dt: Float32):
    var frame = stage.state_get("frame")
    if frame == 1:
        _ = stage.paint_region("tile", 0, 0, TexCanvas(4, 8, 0xFF00FF00))
    stage.state_set("frame", frame+1)

def main():
    var stage = Stage3D("Tile")
    var tile = TexCanvas(8, 8, 0xFFFF0000)
    tile.fill_rect(4, 0, 4, 8, 0xFF0000FF)
    var slot = stage.create_paint_texture("tile", tile)
    var mat = mat_pbr(Vec3(1,1,1), 0.8, albedo_tex=slot, normal_tex=TexCanvas(8,8,0xFF8080FF), rough_tex=TexCanvas(8,8,0xFFFF8000))
    mat.asset.clearcoat = 0.2
    mat.asset.clearcoat_roughness = 0.15
    mat.asset.emissive = Vec3(0.4,0.4,0.4)
    _ = stage.add(box(2.4,1.8,0.04), mat)
    stage.set_camera(Vec3(0,0,4), Vec3(), 40)
    stage.set_background(Vec3())
    stage.set_environment_intensity(0.4)
    stage.sun(0, 10, Vec3(1,0.8,0.5), 2)
    _ = stage.point_light(Vec3(1,1,2), Vec3(0.2,0.5,1), intensity=4, radius=4)
    stage.on_frame(paint)
    stage.run()
MOJO
bash "$ROOT/tools/flint.sh" sketch tile.mojo --web-preview --frames 3 --fps 12 --out tile.html
python3 - <<'PY'
import base64
import re
import struct
import zlib
from pathlib import Path

def read_take(path):
    html = Path(path).read_text()
    assert 'getContext("webgl2"' in html and "Reset view" in html
    raw = zlib.decompress(base64.b64decode(re.search(r'<script id="take"[^>]*>(.*?)</script>', html, re.S).group(1)))
    assert struct.unpack_from("<III", raw) == (7, 12, 3)
    cursor = 44
    def read(fmt):
        nonlocal cursor
        value = struct.unpack_from('<'+fmt, raw, cursor)
        cursor += struct.calcsize('<'+fmt)
        return value
    def u32():
        return read('I')[0]
    meshes = []
    for _ in range(u32()):
        flags = u32()
        pos = read(f'{u32()}f')
        normals_raw = read(f'{u32()}{"h" if (flags & 1) else "f"}')
        if flags & 1:
            normals = []
            for i in range(0, len(normals_raw), 2):
                ox = normals_raw[i] / 32767.0
                oy = normals_raw[i + 1] / 32767.0
                oz = 1.0 - abs(ox) - abs(oy)
                if oz < 0.0:
                    ox, oy = (1.0 - abs(oy)) * (-1.0 if ox < 0.0 else 1.0), (1.0 - abs(ox)) * (-1.0 if oy < 0.0 else 1.0)
                normals.extend((ox, oy, oz))
        else:
            normals = normals_raw
        uv = read(f'{u32()}{"e" if (flags & 2) else "f"}')
        colors = read(f'{u32()}s')[0]
        idx_cnt = u32()
        indices = read(f'{idx_cnt}{"H" if (flags & 4) else "I"}')
        if (flags & 4) and (idx_cnt & 1):
            read('H')
        uv1 = read(f'{u32()}{"e" if (flags & 2) else "f"}')
        assert len(uv1) in (0, 2*len(pos)//3)
        assert len(normals) in (0,len(pos))
        assert len(uv) in (0, 2*len(pos)//3)
        assert len(colors) in (0, 4*len(pos)//3)
        assert max(indices,default=0) < len(pos)//3
        meshes.append(uv)
    textures = {}
    for tex in range(1, u32()+1):
        w,h=read('2I')
        textures[tex] = read(f'{4*w*h}s')[0]
    assert u32() == 0  # neither sketch authors a panorama
    frames = []
    for _ in range(3):
        sun, radiance, env = read('3f'), read('3f'), read('2f')
        sky = read('2I')
        assert u32() == 0  # default environment
        lights = [read('16f') for _ in range(u32())]
        draws = []
        for _ in range(u32()):
            owner,path_id=read("2I")
            mesh = u32()
            assert u32() in (0,1)  # casts shadows
            assert mesh < len(meshes)
            xf = read('16f')
            material = read('14f')
            blend = u32()
            maps = read('4I')
            assert u32() == 0  # This sketch uses the default UV set.
            read('5f')  # dielectric specular, sheen RGB and roughness
            u32()       # Scene v7 customShaderId
            assert all(m == 0 or m in textures for m in maps)
            draws.append((xf, material, maps))
        frames.append((radiance, env, lights, draws))
    for _ in range(u32()):
        read(f"{u32()}s")[0].decode("utf-8")
    for _ in range(u32()):
        read("2I")
    assert cursor == len(raw)
    return meshes, textures, frames

meshes, _, frames = read_take('take.html')
assert len(meshes) > 1
a,b,c = [frame[3] for frame in frames]
assert len(a) == 10 and a != b != c
meshes, textures, frames = read_take('tile.html')
assert any(uv and min(uv) == 0 and max(uv) == 1 for uv in meshes)
assert all(abs(a-b)<1e-6 for a,b in zip(frames[0][3][0][1][-2:], (.2,.15)))
assert len(textures) == 4  # Original and patched paint, plus the normal and ORM maps.
first, second, third = [frame[3][0][2] for frame in frames]
assert first != second == third and all(first[:3])
def pixels(tex):
    rgba=textures[tex]
    return {tuple(rgba[i:i+4]) for i in range(0,len(rgba),4)}
assert pixels(first[0]) == {(255,0,0,255),(0,0,255,255)}
assert pixels(second[0]) == {(0,255,0,255),(0,0,255,255)}
assert pixels(first[1]) == {(128,128,255,255)}
assert pixels(first[2]) == {(255,128,0,255)}
radiance, env, lights, _ = frames[0]
assert all(abs(a-b)<1e-5 for a,b in zip(radiance,(2,1.6,1)))
assert abs(env[0]-.4)<1e-5 and any(light[:4] == (1,1,2,4) for light in lights)
PY
record_case_pass animated_capture_with_shared_geometry
record_case_pass portable_paint_updates_uvs_material_maps_and_lights
browser="${FLINT_BROWSER:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [[ -n "$browser" ]]; then
    "$browser" --headless --no-sandbox --disable-dev-shm-usage --use-angle=swiftshader --enable-unsafe-swiftshader \
        --force-prefers-reduced-motion --window-size=720,640 --user-data-dir="$TMPD/chrome" --virtual-time-budget=1500 \
        --screenshot="$TMPD/browser.png" "file://$TMPD/tile.html" >"$TMPD/chrome.log" 2>&1
    python3 - "$CREATIVE_COMMON_DIR" <<'PY'
import sys
sys.path.insert(0,sys.argv[1])
from png_inspect import decode_and_validate_png
result = decode_and_validate_png('browser.png')
rgba = result['rgba']
w,h = result['width'],result['height']
def swatch(x,y):
    i = 4*(round(y*h)*w+round(x*w))
    return tuple(rgba[i:i+3])
# Reference swatches were sampled at the same camera-space coordinates in the
# native Vulkan capture. The tolerance allows for the WebGL lighting approximation.
blue_swatch, red_swatch = swatch(.32,.5), swatch(.68,.5)
for measured, expected in ((blue_swatch,(59,49,190)), (red_swatch,(204,32,0))):
    assert all(abs(a-b)<=32 for a,b in zip(measured,expected)), (measured,expected)
red = sum(r>110 and r>g*1.6 and r>b*1.6 for r,g,b in zip(rgba[0::4],rgba[1::4],rgba[2::4]))
blue = sum(b>110 and b>g*1.6 and b>r*1.6 for r,g,b in zip(rgba[0::4],rgba[1::4],rgba[2::4]))
assert min(red,blue)>1000, (red,blue)
print(f"WebGL painted tile: {red} red and {blue} blue pixels, left {blue_swatch}, right {red_swatch}")
PY
    record_case_pass chrome_renders_painted_surface
elif [[ "${FLINT_REQUIRE_BROWSER:-0}" == 1 ]]; then
    record_case_fail chrome_renders_painted_surface "Chrome or Chromium is required"
fi
print_creative_summary
