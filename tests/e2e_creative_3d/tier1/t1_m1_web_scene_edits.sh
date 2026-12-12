#!/usr/bin/env bash
# PHASES: m1
set -euo pipefail
source "$(dirname "$0")/../common/creative_helpers.sh"
make_isolated_tmp flint_web_scene_edits
cd "$TMPD"

cat > empty.mojo <<'MOJO'
from flint.core.math import Vec3
from flint.sketch import Stage3D

def main():
    var stage = Stage3D("Runtime scene")
    stage.set_camera(Vec3(0, 0, 5), Vec3(), 45)
    stage.sun(0, 45, Vec3(1, 1, 1), 0)
    stage.set_environment_intensity(0)
    stage.set_background(Vec3())
    stage.run()
MOJO

cat > frame.mojo <<'MOJO'
from flint.sketch.browser import key_down, set_emission, set_surface, state_get_int, state_set_int
from flint.sketch.browser_geometry import create_mesh, mesh_vertex_count, set_positions, set_triangles, set_vertex, vertex_x
from flint.sketch.browser_lights import add_point_light, set_point_light

@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    if state_get_int(0) == 0:
        var mesh = create_mesh(4, 2)
        var lamp = add_point_light(0, 0, 3, 1, 0, 0, 12, 8)
        if mesh < 0 or lamp < 0:
            return
        var tris: Array[UInt32, 6] = [0, 1, 2, 0, 2, 3]
        var xyz: Array[Float32, 12] = [-1, -0.8, 0, 1, -0.8, 0, 1, 0.8, 0, -1, 0.8, 0]
        if not set_triangles(mesh, 0, Span(tris)) or not set_positions(mesh, 0, Span(xyz)):
            return
        set_surface(mesh, 0.8, 0)
        state_set_int(1, mesh)
        state_set_int(2, lamp)
        state_set_int(0, 16777217)
    if state_get_int(0) != 16777217:
        return
    var draw = state_get_int(1)
    var light = state_get_int(2)
    if mesh_vertex_count(draw) != 4 or vertex_x(draw, 3) != -1:
        return
    var top: Float32 = 0.1 if key_down(71) else 0.8
    _ = set_vertex(draw, 2, 1, top, 0)
    _ = set_vertex(draw, 3, -1, top, 0)
    var blue: Float32 = 1 if key_down(76) else 0
    var brightness: Float32 = 0 if key_down(69) else 12
    _ = set_point_light(light, 0, 0, 3, 1-blue, 0, blue, brightness, 8)
    var glow: Float32 = 1 if key_down(69) else 0
    set_emission(draw, 0, glow, 0)
MOJO

bash "$ROOT/tools/flint.sh" sketch empty.mojo --web-runtime frame.mojo --out scene.html --release
python3 "$CREATIVE_COMMON_DIR/web_runtime_check.py" scene.html
record_case_pass export_camera_only_scene_with_runtime_geometry

cat > material.mojo <<'MOJO'
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.procedural.textures import TexCanvas, mat_pbr
from flint.sketch import Stage3D

def main():
    var stage = Stage3D("Copied texture")
    var tile = TexCanvas(8, 8, 0xFFFF0000)
    tile.fill_rect(4, 0, 4, 8, 0xFF0000FF)
    var slot = stage.create_paint_texture("swatch", tile)
    var mat = mat_pbr(Vec3(1, 1, 1), 0.8, albedo_tex=slot)
    _ = stage.add(box(1, 1, 1), mat, pos=Vec3(100, 0, 0))
    stage.set_camera(Vec3(0, 0, 5), Vec3(), 45)
    stage.sun(0, 45, Vec3(1, 1, 1), 0)
    stage.set_environment_intensity(0)
    stage.set_background(Vec3())
    stage.run()
MOJO

cat > attributes.mojo <<'MOJO'
from flint.sketch.browser import copy_material, key_down, set_emission, state_get_int, state_set_int
from flint.sketch.browser_geometry import create_mesh, set_triangle, set_uvs, set_vertex, set_vertex_colors

@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    var draw = state_get_int(0)
    if draw == 0:
        draw = create_mesh(3, 1)
        if draw < 0:
            return
        set_emission(0, 1, 1, 1)
        _ = copy_material(draw, 0)
        set_emission(0, 0, 0, 0)
        _ = set_vertex(draw, 0, -1, -1, 0)
        _ = set_vertex(draw, 1, 1, -1, 0)
        _ = set_vertex(draw, 2, 0, 1, 0)
        _ = set_triangle(draw, 0, 0, 1, 2)
        state_set_int(0, draw)
    var u: Float32 = 0.75 if key_down(85) else 0.25
    var tint: UInt8 = 0 if key_down(67) else 255
    var coords: Array[Float32, 6] = [u, 0.5, u, 0.5, u, 0.5]
    var colors = Array[UInt8, 12](fill=tint)
    for i in range(3):
        colors[4*i+3] = 255
    _ = set_uvs(draw, 0, Span(coords))
    _ = set_vertex_colors(draw, 0, Span(colors))
MOJO
bash "$ROOT/tools/flint.sh" sketch material.mojo --web-runtime attributes.mojo --out textured.html --release
record_case_pass export_generated_mesh_with_authored_material
browser="${FLINT_BROWSER:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [[ -n "$browser" ]]; then
    python3 "$CREATIVE_COMMON_DIR/web_scene_edits_check.py" scene.html "$browser"
    record_case_pass runtime_topology_deformation_light_and_emission_pixels
    python3 "$CREATIVE_COMMON_DIR/web_scene_edits_check.py" textured.html "$browser" --texture
    record_case_pass runtime_copied_texture_uvs_and_vertex_colors_reach_pixels
elif [[ "${FLINT_REQUIRE_BROWSER:-0}" == 1 ]]; then
    record_case_fail runtime_topology_deformation_light_and_emission_pixels "Chrome or Chromium is required"
fi
print_creative_summary
