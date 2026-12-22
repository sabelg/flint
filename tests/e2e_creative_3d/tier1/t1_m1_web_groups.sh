#!/usr/bin/env bash
# PHASES: m1
set -euo pipefail
source "$(dirname "$0")/../common/creative_helpers.sh"
make_isolated_tmp flint_web_groups
cd "$TMPD"

sample="$ROOT/examples/sketches/learn/group_controls/main.mojo"
bash "$ROOT/tools/flint.sh" sketch "$sample" --web --out runtime.html
python3 "$CREATIVE_COMMON_DIR/web_runtime_check.py" runtime.html
cat > controls.html <<'HTML'
<fieldset class="flint-group-controls">
  <legend>Controls</legend>
  <button data-flint-visible="Housing">Show housing</button>
  <label>Cover opacity <input type="range" min="0" max="1" step=".01" value="1" data-flint-opacity="Cover"></label>
</fieldset>
HTML
bash "$ROOT/tools/flint.sh" sketch "$sample" --web-preview --frames 2 --web-ui controls.html --out captured.html
record_case_pass mojo_and_html_group_control_exports

browser="${FLINT_BROWSER:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [[ -n "$browser" ]]; then
    python3 "$CREATIVE_COMMON_DIR/web_groups_check.py" "$browser" runtime.html captured.html
    record_case_pass nested_visibility_opacity_and_restore_on_mobile
elif [[ "${FLINT_REQUIRE_BROWSER:-0}" == 1 ]]; then
    record_case_fail nested_visibility_opacity_and_restore_on_mobile "Chrome or Chromium is required"
fi
print_creative_summary
