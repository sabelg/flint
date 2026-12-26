#!/usr/bin/env bash
# PHASES: m1
set -euo pipefail
source "$(dirname "$0")/../common/creative_helpers.sh"
make_isolated_tmp flint_hosted
cd "$TMPD"
if command -v node >/dev/null; then
    node "$CREATIVE_COMMON_DIR/web_scene_edits_test.mjs"
    record_case_pass portable_edits
fi
cp "$ROOT/examples/art_gallery/embed.html" "$ROOT/tools/flint-viewer.mjs" .
bash "$ROOT/examples/sketches/sunset_farm/build.sh" "$PWD/sunset-farm.html" --web-hosted
bash "$ROOT/tools/flint.sh" sketch "$ROOT/examples/sketches/learn/group_controls/main.mojo" --web --out group-controls.html
test -s sunset-farm.html && test -d sunset-farm.assets
record_case_pass staged_farm_export
browser="${FLINT_BROWSER:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [[ -n "$browser" ]]; then
    python3 "$CREATIVE_COMMON_DIR/web_hosted_check.py" . --browser "$browser"
    record_case_pass independent_viewers_and_full_detail_measurement
elif [[ "${FLINT_REQUIRE_BROWSER:-0}" == 1 ]]; then
    record_case_fail hosted_viewers "Chrome or Chromium is required"
fi
print_creative_summary
