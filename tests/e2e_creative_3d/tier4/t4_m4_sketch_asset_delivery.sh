#!/usr/bin/env bash
# PHASES: m4
# A packaged-only sketch and a live guest both load the same authored GLB and image.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "$root/tests/e2e_creative_3d/common/creative_helpers.sh"
make_isolated_tmp flint_sketch_delivery
mkdir -p "$TMPD/project/src" "$TMPD/project/assets"
cd "$TMPD/project"
cat > flint.toml <<'TOML'
[project]
name = "gallery"
version = "0.1"
entry = "src/main.mojo"
[assets]
pack_output = "build/gallery.flpk"
TOML
cp "$root/tests/fixtures/animation/morph_weights.glb" assets/hero.glb
python3 - <<'PY'
import json, pathlib, struct, zlib
def png_pixel(rgb):
    def chunk(tag, body):
        return struct.pack('>I',len(body))+tag+body+struct.pack('>I',zlib.crc32(tag+body))
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR', struct.pack('>2I5B',8,8,8,2,0,0,0))+
            chunk(b'IDAT',zlib.compress((b'\0'+bytes(rgb)*8)*8))+chunk(b'IEND',b''))
pathlib.Path('assets/ink.png').write_bytes(png_pixel([255,40,20]))
pathlib.Path('blue.png').write_bytes(png_pixel([20,40,255]))
source=pathlib.Path('assets/hero.glb').read_bytes()
end=20+struct.unpack_from('<I',source,12)[0]
doc=json.loads(source[20:end])
def encode(j):
    body=json.dumps(j,separators=(',',':')).encode()
    body+=b' '*(-len(body)%4)
    data=struct.pack('<I4s',len(body),b'JSON')+body+source[end:]
    return struct.pack('<4sII',b'glTF',2,len(data)+12)+data
doc['nodes'][0]['name']='EditedFace'
doc['nodes'][0]['translation']=[0.8,0,0]
pathlib.Path('edited.glb').write_bytes(encode(doc))
doc.pop('skins')
doc.pop('animations')
doc['nodes'][0].pop('skin')
pathlib.Path('assets/static.glb').write_bytes(encode(doc))
PY
cat > src/main.mojo <<'MOJO'
from std.ffi import external_call
from flint.core.math import Vec3
from flint.platform.os import env_flag, write_bytes
from flint.procedural.shapes import box
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D


def inspect_scene(mut stage: Stage3D, dt: Float32):
    if stage.state_get("capture") == 0:
        return
    stage.state_set("capture", 0)
    var model = stage.find("assets/hero.glb")
    var generation = Int(stage.state_get("build"))
    var shot = "frame" + String(generation)
    var line = String(external_call["getpid", Int32]()) + " " + String(stage.clip_time(model)) + " " + String(stage.model_node(model, "EditedFace") >= 0)
    _ = stage.capture_shot(shot + ".png")
    var b = List[UInt8](line.as_bytes())
    _ = write_bytes(shot + ".txt", b)


def main():
    var stage = Stage3D("Delivery", width=192, height=128, headless=True)
    var model = stage.load_model("assets/hero.glb")
    var slot = stage.load_texture("assets/ink.png")
    if model < 0 or (stage.uses_vulkan() and slot < 0) or (env_flag("FLINT_REQUIRE_GPU") and not stage.uses_vulkan()):
        external_call["exit", NoneType](Int32(7))
    var still = stage.load_model("assets/static.glb")
    if stage.model_node(still, "EditedFace") < 0 or not stage.play_clip(model, "Smile"):
        external_call["exit", NoneType](Int32(8))
    _ = stage.set_visible(still, False)
    _ = stage.add(box(1.4, 0.8, 0.1), mat_pbr(Vec3(1, 1, 1), albedo_tex=slot), pos=Vec3(-0.8, 0, 0))
    stage.set_camera(Vec3(0, 0, 4), Vec3(0, 0, 0))
    if stage.state_get("build") == 0:
        _ = stage.seek_clip(model, 0.375)
        _ = stage.pause_clip(model)
    stage.state_set("build", stage.state_get("build") + 1)
    stage.state_set("capture", 1)
    if env_flag("DELIVERY_CAPTURE"):
        if not stage.capture_shot("packed.png"):
            external_call["exit", NoneType](Int32(9))
        return
    stage.on_frame(inspect_scene)
    stage.run()
MOJO
bash "$root/tools/flint.sh" package --out "$TMPD/build-output"
mv "$TMPD/build-output" "$TMPD/moved"
test -s "$TMPD/moved/gallery.flpk"
test ! -f "$TMPD/moved/assets/hero.glb"
test ! -f "$TMPD/moved/assets/ink.png"
(cd / && DELIVERY_CAPTURE=1 "$TMPD/moved/run.sh")
validate_png_non_blank "$TMPD/moved/packed.png" 192 128 3 --ignore-alpha >/dev/null
# The same release binary, run from the source directory, uses its loose inputs.
DELIVERY_CAPTURE=1 LD_LIBRARY_PATH="$TMPD/moved/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$TMPD/moved/bin/gallery"
python3 - "$root" "$TMPD/moved/packed.png" packed.png <<'PYCOMPARE'
import sys
sys.path.insert(0, sys.argv[1]+'/tests/e2e_creative_3d/common')
from png_inspect import decode_and_validate_png
a, b = [decode_and_validate_png(p)['rgba'] for p in sys.argv[2:]]
assert len(a) == len(b)
error = sum(abs(x-y) for i,(x,y) in enumerate(zip(a,b)) if i%4 != 3)/(len(a)*0.75)
assert error < 2.0, f'packed/loose mean RGB error {error}'
print(f"Packed/loose mean RGB error: {error:.3f}/255")
PYCOMPARE
record_case_pass packed_scene_and_texture_survive_relocation

# Start a real persistent host and edit the inputs without touching Mojo source.
setsid bash "$root/tools/flint.sh" sketch src/main.mojo --headless >"$TMPD/live.log" 2>&1 &
pid=$!
cleanup_live() {
    kill -TERM -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    _e2e_cleanup_tmp
}
trap cleanup_live EXIT
wait_marker() {
    for _ in {1..1800}; do
        if [[ -s "$1" ]]; then return; fi
        if ! kill -0 "$pid" 2>/dev/null; then cat "$TMPD/live.log"; return 1; fi
        sleep 0.1
    done
    cat "$TMPD/live.log"; return 1
}
wait_marker frame1.txt
cp blue.png assets/new.png
mv assets/new.png assets/ink.png
wait_marker frame2.txt
# A half-written GLB keeps the previous good generation visible.
printf 'incomplete' > assets/hero.glb
sleep 0.4
test ! -e frame3.txt
cp edited.glb assets/new.glb
mv assets/new.glb assets/hero.glb
wait_marker frame3.txt
python3 - <<'PY'
from pathlib import Path
rows=[Path(f'frame{i}.txt').read_text().split() for i in (1,2,3)]
assert len({row[0] for row in rows})==1, rows
assert all(abs(float(row[1])-0.375)<0.001 for row in rows), rows
assert [row[2] for row in rows]==['False','False','True'], rows
PY
if [[ "${FLINT_REQUIRE_GPU:-0}" = 1 ]]; then
    validate_png_diff frame1.png frame2.png 0.01 --ignore-alpha >/dev/null
fi
validate_png_diff frame2.png frame3.png 0.01 --ignore-alpha >/dev/null
record_case_pass live_texture_and_model_edits_preserve_clip_and_host
print_creative_summary
