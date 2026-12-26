#!/usr/bin/env bash
# PHASES: m1
set -euo pipefail
source "$(dirname "$0")/../common/creative_helpers.sh"
make_isolated_tmp flint_glade
cd "$ROOT"
if ! resolve_mojo_env; then
    record_case_fail glade_native_mill "Mojo compiler is required"
    print_creative_summary
fi
"$MOJO_BIN" build -I src -I examples/sketches/maroon_glade --fp-mode contract=off --Werror \
    examples/sketches/maroon_glade/test_mill.mojo -o "$TMPD/test-mill"
"$TMPD/test-mill"
record_case_pass glade_native_mill
bash tools/flint.sh sketch examples/sketches/maroon_glade/main.mojo --web --release --out "$TMPD/glade.html"
record_case_pass glade_release_export
if command -v node >/dev/null; then
    node "$CREATIVE_COMMON_DIR/glade_motion_contacts.mjs" "$TMPD/glade.html"
    record_case_pass glade_dynamic_contacts_and_stride
fi
browser="${FLINT_BROWSER:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [[ -n "$browser" ]] && command -v node >/dev/null; then
    node "$CREATIVE_COMMON_DIR/glade_report_test.mjs"
    record_case_pass glade_release_report_validation
    python3 "$CREATIVE_COMMON_DIR/spatial_audio_check.py" --browser "$browser"
    record_case_pass glade_surface_audio_and_moving_emitters
    python3 "$CREATIVE_COMMON_DIR/glade_import_check.py" "$TMPD/glade.html" --browser "$browser"
    record_case_pass glade_runtime_glb_and_prop_contacts
    python3 "$CREATIVE_COMMON_DIR/glade_focus_check.py" "$TMPD/glade.html" --browser "$browser"
    record_case_pass glade_prop_target_grip_and_weight
    python3 "$CREATIVE_COMMON_DIR/glade_crossing_check.py" "$TMPD/glade.html" --browser "$browser"
    record_case_pass glade_bell_crossing_and_saved_remix
    python3 "$CREATIVE_COMMON_DIR/glade_scan_handoff_check.py" "$TMPD/glade.html" --browser "$browser"
    record_case_pass scanner_and_acting_handoff
    python3 "$CREATIVE_COMMON_DIR/glade_keyboard_check.py" "$TMPD/glade.html" --browser "$browser"
    record_case_pass short_keyboard_jumps
    python3 "$CREATIVE_COMMON_DIR/web_clip_streaming_check.py" "$TMPD/glade.html" --browser "$browser"
    record_case_pass animated_texture_streaming
elif [[ "${FLINT_REQUIRE_BROWSER:-0}" == 1 ]]; then
    record_case_fail glade_runtime_glb_and_prop_contacts "Chrome or Chromium and Node are required"
fi
print_creative_summary
