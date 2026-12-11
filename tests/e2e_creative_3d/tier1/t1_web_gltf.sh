#!/usr/bin/env bash
# PHASES: m1
set -euo pipefail
source "$(dirname "$0")/../common/creative_helpers.sh"
browser="${FLINT_BROWSER:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if command -v node >/dev/null; then
    node "$CREATIVE_COMMON_DIR/web_renderer_improvements_test.mjs"
    record_case_pass meshopt_quality_and_scenery_detail
    node "$CREATIVE_COMMON_DIR/web_multiweight_glb_test.mjs"
    record_case_pass multiweight_glb_skinning
    node "$CREATIVE_COMMON_DIR/web_skin_clips_test.mjs"
    record_case_pass independent_skin_clip_transitions
    FLINT_BROWSER="$browser" node "$CREATIVE_COMMON_DIR/web_mixed_clips_test.mjs"
    record_case_pass mixed_model_clip_export
fi
make_isolated_tmp flint_web_gltf
cd "$TMPD"
mkdir model
python3 - <<'PY'
import base64, json, struct, zlib
from pathlib import Path
root = Path("model")
# A quad with two UV sets, each sampling a different half of the image.
pos = struct.pack("<12f", -.54,-.7,0, .54,-.7,0, .54,.7,0, -.54,.7,0)
idx = struct.pack("<6H", 0,1,2, 2,3,0)
coords = struct.pack("<16f", *((.25,.5)*4 + (.75,.5)*4))
(root/"quad data.bin").write_bytes(pos+idx)
def chunk(kind, data):
    return struct.pack(">I",len(data))+kind+data+struct.pack(">I", zlib.crc32(kind+data))
scanline = bytes([0])+bytes([255,0,0])*4+bytes([0,0,255])*4
png = (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", struct.pack(">2I5B",8,8,8,2,0,0,0))
       +chunk(b"IDAT",zlib.compress(scanline*8))+chunk(b"IEND",b""))
(root/"swatches.png").write_bytes(png)
model = {
    "asset":{"version":"2.0"},
    "buffers":[{"uri":"quad%20data.bin","byteLength":len(pos+idx)},
               {"uri":"data:application/octet-stream;base64,"+base64.b64encode(coords).decode(),"byteLength":len(coords)}],
    "bufferViews":[{"buffer":0,"byteLength":48},{"buffer":0,"byteOffset":48,"byteLength":12},
                   {"buffer":1,"byteLength":32},{"buffer":1,"byteOffset":32,"byteLength":32}],
    "accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[-.54,-.7,0],"max":[.54,.7,0]},
                 {"bufferView":1,"componentType":5123,"count":6,"type":"SCALAR"},
                 *[{"bufferView":i,"componentType":5126,"count":4,"type":"VEC2"} for i in (2,3)]],
    "images":[{"uri":"swatches.png"}], "textures":[{"source":0}],
    "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0,"texCoord":i},"metallicFactor":0}} for i in (0,1)],
    "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":2,"TEXCOORD_1":3},"indices":1,"material":i}]} for i in (0,1)],
    "nodes":[{"mesh":0,"translation":[-.6,0,0]},{"mesh":1,"translation":[.6,0,0]}], "scenes":[{"nodes":[0,1]}],"scene":0,
}
(root/"swatches.gltf").write_text(json.dumps(model))
PY
cat > swatches.mojo <<'MOJO'
from flint.core.math import Vec3
from flint.sketch import Stage3D

def main():
    var stage = Stage3D("glTF UV swatches")
    _ = stage.load_model("model/swatches.gltf")
    stage.set_camera(Vec3(0,0,3), Vec3(), 40)
    stage.set_background(Vec3())
    stage.set_environment_intensity(4)
    stage.run()
MOJO
bash "$ROOT/tools/flint.sh" sketch swatches.mojo --web-preview --frames 1 --out swatches.html
if [[ -n "$browser" ]]; then
    python3 "$CREATIVE_COMMON_DIR/web_model_lifetime_check.py" swatches.html --browser "$browser"
    record_case_pass browser_resource_lifetimes_and_scan_preview
    python3 "$CREATIVE_COMMON_DIR/web_glb_occlusion_check.py" swatches.html --browser "$browser"
    record_case_pass browser_ambient_occlusion_uv_strength
fi
python3 - <<'PY'
import base64, re, struct, zlib
from pathlib import Path
html = Path('swatches.html').read_text()
raw = zlib.decompress(base64.b64decode(re.search(r'<script id="take"[^>]*>(.*?)</script>', html, re.S)[1]))
assert struct.unpack_from('<I',raw)[0] == 7
cursor = 44
def read(fmt):
    global cursor
    result = struct.unpack_from('<'+fmt, raw, cursor)
    cursor += struct.calcsize('<'+fmt)
    return result
def count():
    return read('I')[0]
assert count() == 1, "mesh should be shared by both materials"
flags = count()
assert count() == 12
read('12f')
assert count() == (8 if (flags & 1) else 12)
read('8h' if (flags & 1) else '12f')
assert count() == 8
read('8e' if (flags & 2) else '8f')
read(f'{count()}s')
idx_cnt = count()
read(f'{idx_cnt}H' if (flags & 4) else f'{idx_cnt}I')
if (flags & 4) and (idx_cnt & 1):
    read('H')
uv1_cnt = count()
assert read(f'{uv1_cnt}{"e" if (flags & 2) else "f"}') == (.75,.5)*4
for _ in range(count()):
    w,h = read('2I')
    read(f'{4*w*h}s')
assert count() == 0  # no authored environment map
read('8f3I')
for _ in range(count()):
    read('16f')
assert count()==2
selectors = set()
for _ in range(2):
    read('4I30fI')
    assert read('4I')[0]>0
    selectors.add(count())
    read('5fI')  # dielectric specular, sheen RGB, roughness, and customShaderId
assert selectors == {0,1}
PY
record_case_pass external_buffers_image_data_uri_and_material_selectors

if [[ -n "$browser" ]]; then
    python3 - "$CREATIVE_COMMON_DIR" "$browser" <<'PY'
import base64
from pathlib import Path
import sys
import time
sys.path.insert(0, sys.argv[1])
from png_inspect import decode_and_validate_png
from web_runtime_check import chrome

with chrome(sys.argv[2]) as browser:
    browser.call("Page.enable")
    browser.call("Emulation.setDeviceMetricsOverride", width=720, height=640, deviceScaleFactor=1, mobile=False)
    browser.call("Page.navigate", url=Path("swatches.html").resolve().as_uri())
    deadline = time.monotonic()+20
    while time.monotonic() < deadline:
        error = browser.evaluate('document.querySelector("#error")?.textContent')
        assert not error, error
        image = browser.call("Page.captureScreenshot", format="png", clip={"x":238,"y":320,"width":245,"height":1,"scale":1})
        Path("stripe.png").write_bytes(base64.b64decode(image["data"]))
        rgba = decode_and_validate_png("stripe.png")["rgba"]
        samples = (tuple(rgba[:3]), tuple(rgba[-4:-1]))
        if (any(r>65 and r>2*max(g,b) for r,g,b in samples)
                and any(b>65 and b>2*max(g,r) for r,g,b in samples)):
            print("WebGL external glTF UV swatches", samples)
            break
        time.sleep(.1)
    else:
        raise AssertionError(f"Expected one red and one blue patch, sampled {samples}")
PY
    record_case_pass chrome_distinguishes_material_uv_sets
    if command -v node >/dev/null; then
        python3 "$CREATIVE_COMMON_DIR/web_scan_acting_check.py" swatches.html --browser "$browser"
        record_case_pass scanner_bound_figure_plays_acting
    fi
elif [[ "${FLINT_REQUIRE_BROWSER:-0}" == 1 ]]; then
    record_case_fail chrome_distinguishes_material_uv_sets "Chrome or Chromium is required"
fi
bash "$ROOT/tools/flint.sh" pack --cook model workspace.flpk --cache-dir cache
pack="$ROOT/build/flint-pack"
"$pack" --cook model workspace.flpk --cache-dir cache >cache-hit.log
grep -q 'cooked=0, cache_hits=2' cache-hit.log
python3 - <<'PY'
from pathlib import Path
import struct
path = Path("model/quad data.bin")
data = bytearray(path.read_bytes())
struct.pack_into("<f", data, 0, -.5)
path.write_bytes(data)
PY
"$pack" --cook model workspace.flpk --cache-dir cache >cache-change.log
grep -q 'cooked=1, cache_hits=1' cache-change.log
record_case_pass sidecar_content_invalidates_only_its_model

python3 - <<'PY'
import json, math
from pathlib import Path
path = Path("model/swatches.gltf")
doc = json.loads(path.read_text())
doc["extensionsRequired"] = ["KHR_texture_transform"]
doc["extensionsUsed"] = ["KHR_texture_transform"]
doc["materials"][1]["pbrMetallicRoughness"]["baseColorTexture"] = {
    "index":0, "texCoord":0, "extensions":{"KHR_texture_transform":{
        "texCoord":1, "scale":[.5,.25], "rotation":math.pi/2, "offset":[.5,.125],
    }}
}
path.write_text(json.dumps(doc))
PY
"$pack" model.flpk model/swatches.gltf
mv model loose
FLINT_ASSET_PACK="$TMPD/model.flpk" bash "$ROOT/tools/flint.sh" sketch swatches.mojo --web-preview --frames 1 --out packed.html
python3 - <<'PY'
import base64, re, struct, zlib
from pathlib import Path
raw = zlib.decompress(base64.b64decode(re.search(
    r'<script id="take"[^>]*>(.*?)</script>', Path("packed.html").read_text(), re.S)[1]))
# Both materials use the same original geometry. Only the second one rotates
# UV1, so it must retain a distinct geometry after the static transform is baked.
assert struct.unpack_from("<IIIf",raw,44) == (2,7,12,-.5)
cursor = 48
uvs = []
for _ in range(2):
    flags = struct.unpack_from("<I",raw,cursor)[0]
    cursor += 4
    fmts = (
        "f",
        "h" if (flags & 1) else "f",
        "e" if (flags & 2) else "f",
        "B",
        "H" if (flags & 4) else "I",
        "e" if (flags & 2) else "f",
    )
    for col_idx, fmt in enumerate(fmts):
        n = struct.unpack_from("<I",raw,cursor)[0]
        values = struct.unpack_from(f"<{n}{fmt}",raw,cursor+4)
        cursor += 4+struct.calcsize(fmt)*n
        if col_idx == 4 and (flags & 4) and (n & 1):
            cursor += 2
    uvs.append(values[:2])
assert sorted((round(u,6),round(v,6)) for u,v in uvs) == [(.375,.5),(.75,.5)], uvs
PY
record_case_pass packed_model_preserves_uv_transform_without_external_files

python3 - <<'PY'
import json
from pathlib import Path
path = Path("loose/swatches.gltf")
doc = json.loads(path.read_text())
doc["extensionsRequired"] = ["KHR_xmp_json_ld"]
Path("loose/required.gltf").write_text(json.dumps(doc))
PY
if "$pack" rejected.flpk loose/required.gltf >required.log 2>&1; then
    echo "Expected failure for an unsupported required extension" >&2
    exit 1
fi
grep -q 'Unsupported required glTF extension: KHR_xmp_json_ld' required.log
mv "loose/quad data.bin" "loose/unavailable.bin"
if "$pack" rejected.flpk loose/swatches.gltf >missing.log 2>&1; then
    echo "Expected failure for a missing buffer" >&2
    exit 1
fi
grep -q 'Missing or unreadable glTF resource: quad%20data.bin' missing.log
record_case_pass missing_resource_and_required_extension_diagnostics
print_creative_summary
