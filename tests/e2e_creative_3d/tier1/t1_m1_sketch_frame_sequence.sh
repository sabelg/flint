#!/usr/bin/env bash
# PHASES: m1
# Check the public sketch CLI, including on_frame dispatch during TSR accumulation.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "$root/tests/e2e_creative_3d/common/creative_helpers.sh"
make_isolated_tmp flint_capture_sequence
cd "$TMPD"

cat > sequence.mojo <<'MOJO'
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D


def animate(mut stage: Stage3D, dt: Float32):
    print("sample", stage.time_sec, dt)
    stage.set_pos(stage.find("cube"), Vec3(4 * stage.time_sec - 1, 0, 0))


def main():
    var stage = Stage3D("Frame sequence", width=240, height=160, mood="overcast_studio")
    print("Vulkan", stage.uses_vulkan())
    _ = stage.add(box(0.9, 0.9, 0.9), mat_pbr(Vec3(0.85, 0.19, 0.08)), name="cube")
    stage.set_camera(Vec3(0, 0, 4), Vec3())
    stage.on_frame(animate)
    stage.run()
MOJO

sketch=(bash "$root/tools/flint.sh" sketch sequence.mojo --release)
# Both a missing destination and a pre-created empty directory are valid.
mkdir "second take"
for take in "first take" "second take"; do
    if ! "${sketch[@]}" --frames 3 --fps=4 --out "$take/" >"$take.log" 2>&1; then
        cat "$take.log"
        exit 1
    fi
    python3 - "$take" <<'PY'
import pathlib
import sys

take = pathlib.Path(sys.argv[1])
actual = sorted(p.name for p in take.iterdir())
assert actual == [f"frame-{i:06d}.png" for i in range(3)], actual
lines = pathlib.Path(f"{take}.log").read_text().splitlines()
samples = [tuple(map(float, line.split()[1:])) for line in lines if line.startswith("sample ")]
assert samples == [(0, 0), (0.25, 0.25), (0.5, 0.25)], samples
PY
    validate_png_non_blank "$take/frame-000000.png" 240 160 3 --ignore-alpha >/dev/null
    validate_png_diff "$take/frame-000000.png" "$take/frame-000002.png" 0.01 --ignore-alpha >/dev/null
done
for frame in "first take"/*.png; do
    cmp "$frame" "second take/${frame##*/}"
done
record_case_pass fixed_rate_callbacks_and_repeatable_frames

"${sketch[@]}" --frames=2 >default.log 2>&1
[[ -f build/shots/flint_sketch_frames/frame-000001.png ]]
"${sketch[@]}" --shots --out still.png >still.log 2>&1
[[ -f still.png ]]
python3 - <<'PYCODE'
from math import isclose
from pathlib import Path

for name, expected in [("default", [(0, 0), (1/24, 1/24)]), ("still", [(1/60, 1/60)])]:
    rows = [line.split()[1:] for line in Path(f"{name}.log").read_text().splitlines() if line.startswith("sample ")]
    assert len(rows) == len(expected), rows
    for row, sample in zip(rows, expected):
        assert all(isclose(float(value), want, rel_tol=1e-6) for value, want in zip(row, sample)), row
PYCODE
record_case_pass default_frame_rate_and_still_timing

expect_failure() {
    if "${sketch[@]}" "$@" >reject.log 2>&1; then
        echo "Unexpected success for $*"
        exit 1
    fi
    grep -q 'ERROR:' reject.log
}
expect_failure --frames 0
expect_failure --frames -1
expect_failure --fps 24
expect_failure --frames 3 --fps=0
expect_failure --frames 2 --shots
expect_failure --frames 1 --out "first take"
cmp "first take/frame-000000.png" "second take/frame-000000.png"
record_case_pass rejects_invalid_rates_and_preserves_existing_take
# A raw plugin can return an error after one successful frame. The partial take must
# stay unpublished so a corrected sketch can retry using the same output directory.
cat > failing.mojo <<'MOJO'
from flint.sketch.guest import _GUEST_PLUGIN_API_VERSION


@export("flint_plugin_api_version")
def flint_plugin_api_version() abi("C") -> UInt32:
    return _GUEST_PLUGIN_API_VERSION


@export("flint_plugin_on_step")
def flint_plugin_on_step(_api: Int, _world: Int, _resources: Int, dt: Float32) abi("C") -> Int32:
    return -7 if dt > 0 else 0
MOJO
if bash "$root/tools/flint.sh" sketch failing.mojo --frames=3 --out incomplete >failure.log 2>&1; then
    echo "Callback failure should abort the export"
    exit 1
fi
grep -q 'Guest frame callback returned -7' failure.log
[[ ! -e incomplete ]]
if compgen -G '.flint-frames-*' >/dev/null; then
    echo "A failed export left staging files behind"
    exit 1
fi
record_case_pass discards_incomplete_capture_on_callback_error
print_creative_summary
