#!/usr/bin/env bash
# PHASES: m1
set -euo pipefail
source "$(dirname "$0")/../common/creative_helpers.sh"
make_isolated_tmp flint_work_light
cd "$ROOT"
bash tools/flint.sh sketch examples/sketches/learn/work_light/main.mojo --web --release --out "$TMPD/workbench.html"
cd "$TMPD"
browser="${FLINT_BROWSER:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
python3 "$CREATIVE_COMMON_DIR/web_work_light_check.py" workbench.html "$browser"
record_case_pass filtered_hdr_and_physical_material_take
if [[ -n "$browser" ]]; then
    record_case_pass reflected_environment_cloth_sheen_and_moving_spotlight_pixels
    python3 "$CREATIVE_COMMON_DIR/web_startup_context_check.py" workbench.html --browser "$browser"
    record_case_pass graphics_reset_during_wasm_startup
elif [[ "${FLINT_REQUIRE_BROWSER:-0}" == 1 ]]; then
    record_case_fail workbench_pixels "Chrome or Chromium is required"
fi
print_creative_summary
