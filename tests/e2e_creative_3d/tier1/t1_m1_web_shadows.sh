#!/usr/bin/env bash
# PHASES: m1
set -euo pipefail
source "$(dirname "$0")/../common/creative_helpers.sh"
make_isolated_tmp flint_web_shadows
cd "$TMPD"

cat > scene.mojo <<'MOJO'
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.procedural.textures import TexCanvas, mat_pbr
from flint.sketch import Stage3D

def main():
    var stage = Stage3D("Sun shadows")
    stage.set_background(Vec3())
    stage.set_camera(Vec3(0, 8, 0.001), Vec3(), 45)
    _ = stage.set_orthographic(6)
    stage.set_environment_intensity(0)
    stage.sun(90, 45, Vec3(1, 1, 1), 4)
    _ = stage.add(box(8, 0.2, 5), mat_pbr(Vec3(1, 1, 1)), pos=Vec3(0, -0.1, 0))
    _ = stage.add(box(0.8, 0.4, 0.8), mat_pbr(Vec3(1, 0, 0)), pos=Vec3(0, 1.5, -0.9))
    var transparent = TexCanvas(4, 4, 0x00FFFFFF)
    var cutout = mat_pbr(Vec3(1, 0, 0), albedo_tex=transparent)
    cutout.asset.alpha_cutoff = 0.5
    _ = stage.add(box(0.8, 0.4, 0.8), cutout, pos=Vec3(0, 1.5, 0.9))
    stage.run()
MOJO

cat > score.mojo <<'MOJO'
from flint.sketch.browser import key_down, set_position
from flint.sketch.browser_lights import set_sun_shadow

@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    var strength: Float32 = 1 if key_down(83) else 0
    _ = set_sun_shadow(0, 0.75, 0, 6, strength)
    var z: Float32 = 0.9 if key_down(77) else -0.9
    set_position(1, 0, 1.5, z)
MOJO

bash "$ROOT/tools/flint.sh" sketch scene.mojo --web-runtime score.mojo --out shadows.html --release
python3 "$CREATIVE_COMMON_DIR/web_runtime_check.py" shadows.html
record_case_pass sun_shadow_callback_compiles_to_wasm
browser="${FLINT_BROWSER:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [[ -n "$browser" ]]; then
    python3 "$CREATIVE_COMMON_DIR/web_shadow_check.py" shadows.html "$browser"
    record_case_pass directional_shadow_toggle_on_separate_floor
    record_case_pass moving_caster_and_alpha_cutout_shadow
elif [[ "${FLINT_REQUIRE_BROWSER:-0}" == 1 ]]; then
    record_case_fail sunlight_shadow_pixels "Chrome or Chromium is required"
fi
print_creative_summary
