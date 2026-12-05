#!/usr/bin/env bash
# Embed the geospatial survey and locator in a single offline page.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
property="${FLINT_FARM_PROPERTY:-$here}"
if [[ "${1:-}" == --property ]]; then
    property="${2:?missing property directory}"
    shift 2
fi
FLINT_FARM_PROPERTY="$(cd -- "$property" && pwd)"
export FLINT_FARM_PROPERTY
unset FLINT_FARM_SCENARIO
out=build/web/sunset-farm.html
if [[ $# -gt 0 && "$1" != --* ]]; then
    out="$1"
    shift
fi
cd "$here/../../.."
ui="$(mktemp)"
trap 'rm -f "$ui"' EXIT
python3 - "$FLINT_FARM_PROPERTY" "$ui" "$here/controls.html" <<'PY'
import base64
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
survey = json.loads((root / "survey.json").read_text())
for field, asset in [("heights", "heights.bin"), ("photo", "locator.jpg")]:
    data = base64.b64encode((root / asset).read_bytes()).decode("ascii")
    survey[field] = ("data:image/jpeg;base64," if field == "photo" else "") + data
ui = Path(sys.argv[3]).read_text().replace("/* SURVEY_DATA */", "const farmData=" + json.dumps(survey, separators=(",", ":")).replace("<", "\\u003c") + ";")
Path(sys.argv[2]).write_text(ui)
PY
bash tools/flint.sh sketch examples/sketches/sunset_farm/main.mojo --web --release --web-ui "$ui" --out "$out" "$@"
