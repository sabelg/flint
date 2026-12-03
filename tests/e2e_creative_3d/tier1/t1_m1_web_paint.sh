#!/usr/bin/env bash
# PHASES: m1
set -euo pipefail
source "$(dirname "$0")/../common/creative_helpers.sh"
make_isolated_tmp flint_web_paint
cd "$TMPD"

cat > scene.mojo <<'MOJO'
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.procedural.textures import TexCanvas, mat_pbr
from flint.sketch import Stage3D

def main():
    var stage = Stage3D("Paint study")
    var swatch = stage.create_paint_texture("swatch", TexCanvas(8, 8, 0xFF00FF00))
    var paint = mat_pbr(Vec3(1, 1, 1), albedo_tex=swatch)
    stage.set_camera(Vec3(0, 0, 5), Vec3(), 45)
    stage.set_background(Vec3())
    stage.set_environment_intensity(0)
    stage.sun(0, 45, Vec3(1, 1, 1), 0)
    _ = stage.add(box(1.2, 1.2, 0.1), paint, pos=Vec3(1, 0, 0))
    _ = stage.add(box(1.2, 1.2, 0.1), paint, pos=Vec3(-1, 0, 0))
    stage.run()
MOJO

cat > score.mojo <<'MOJO'
from flint.sketch.browser import key_down, set_emission, state_get_int, state_set_int
from flint.sketch.browser_geometry import mesh_vertex_count, set_uv
from flint.sketch.browser_textures import (
    clone_albedo_texture, create_texture, fill_texture_rect, remove_texture, set_albedo_texture,
    set_texture_pixel, texture_height, texture_width, write_texture_region,
)

@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    var tex = state_get_int(0)
    if tex == 0:
        tex = clone_albedo_texture(0)
        if tex < 1 or texture_width(tex) != 8 or texture_height(tex) != 8:
            return
        state_set_int(0, tex)
        for draw in range(2):
            set_emission(draw, 1, 1, 1)
            for v in range(mesh_vertex_count(draw)):
                _ = set_uv(draw, v, 0.5625, 0.4375)
    if key_down(66):
        var pixels = Array[UInt32, 6](fill=0xFFFFFFFF)
        pixels[5] = 0xFF0000FF
        _ = write_texture_region(tex, 2, 2, 3, 2, pixels)
    elif key_down(82):
        _ = set_texture_pixel(tex, 4, 3, 0xFFFF0000)
    elif key_down(70):
        _ = fill_texture_rect(tex, 3, 3, 2, 2, 0xFF0000FF)
    elif key_down(78) and state_get_int(1) == 0:
        var shared = create_texture(2, 4, 0xFFFF0000)
        if shared > 0 and set_albedo_texture(0, shared) and set_albedo_texture(1, shared):
            state_set_int(1, shared)
    elif key_down(88) and state_get_int(1) > 0:
        _ = remove_texture(state_get_int(1))
MOJO

bash "$ROOT/tools/flint.sh" sketch scene.mojo --web-runtime score.mojo --out paint.html --release
record_case_pass compiled_browser_texture_painting
browser="${FLINT_BROWSER:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [[ -n "$browser" ]]; then
    python3 "$CREATIVE_COMMON_DIR/web_paint_check.py" paint.html "$browser"
    record_case_pass captured_albedo_clone_and_wasm_patch_reach_pixels
    record_case_pass shared_map_removal_and_stale_handle_protection
    record_case_pass batched_dirty_rectangle_and_mipmap_upload
elif [[ "${FLINT_REQUIRE_BROWSER:-0}" == 1 ]]; then
    record_case_fail offline_texture_pixels "Chrome or Chromium is required"
fi
print_creative_summary
