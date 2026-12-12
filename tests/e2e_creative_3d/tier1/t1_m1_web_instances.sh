#!/usr/bin/env bash
# PHASES: m1
set -euo pipefail
source "$(dirname "$0")/../common/creative_helpers.sh"
make_isolated_tmp flint_web_instances
cd "$TMPD"
cat > grid.mojo <<'MOJO'
from flint.core.math import Mat4, Vec3
from flint.procedural.shapes import box
from flint.sketch import Stage3D, mat_pbr

def main():
    var stage = Stage3D("Instance grid", width=512, height=512)
    var transforms = List[Mat4](capacity=10000)
    for i in range(10000):
        var m = Mat4()
        m.set(0, 3, Float32(i % 100) - 49.5)
        m.set(1, 3, Float32(i // 100) - 49.5)
        transforms.append(m^)
    var group = stage.instances(box(0.8, 0.8, 0.1), mat_pbr(Vec3(0.1,0.6,0.2)), transforms)
    _ = stage.set_name(group, "grid")
    stage.set_camera(Vec3(0,0,10), Vec3(), 45)
    _ = stage.set_orthographic(104)
    stage.run()
MOJO
cat > grid.web.html <<'HTML'
<script>
let gridDirty = true, edit = "";
window.setGridMode = mode => {
  flintPresentation.instancing = mode !== "reference";
  edit = mode;
  gridDirty = true;
};
window.flintPresentation = {mount() {return {
  needsRender: () => gridDirty, update() {gridDirty = false;},
  draw(draw,handle) {
    if (handle !== 5050) return draw;
    if (edit === "tint") return {...draw,color:[1,0,0],emission:[1,0,0]};
    if (edit === "hide") return null;
    if (edit === "move") {
      const matrix = draw.matrix.slice();
      matrix[12] += 200;
      return {...draw,matrix};
    }
    return draw;
  }
};}};
</script>
HTML
bash "$ROOT/tools/flint.sh" sketch grid.mojo --web-preview --frames 1 --out grid.html
record_case_pass captured_10000_instance_members
browser="${FLINT_BROWSER:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [[ -n "$browser" ]]; then
    python3 "$CREATIVE_COMMON_DIR/web_instances_check.py" "$browser" grid.html
    record_case_pass instanced_draws_pixels_member_edits_picks_context_recovery
elif [[ "${FLINT_REQUIRE_BROWSER:-0}" == 1 ]]; then
    record_case_fail web_instances "Chrome or Chromium is required"
fi
print_creative_summary
