#!/usr/bin/env bash
# Embed the geospatial survey and locator in a single offline page.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../../.."
ui="$(mktemp)"
trap 'rm -f "$ui"' EXIT
python3 - "$here" "$ui" <<'PY'
import base64
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
survey = json.loads((root / "survey.json").read_text())
for field, asset in [("heights", "heights.bin"), ("photo", "locator.jpg")]:
    data = base64.b64encode((root / asset).read_bytes()).decode("ascii")
    survey[field] = ("data:image/jpeg;base64," if field == "photo" else "") + data
ui = (root / "controls.html").read_text().replace("/* SURVEY_DATA */", "const farmData=" + json.dumps(survey, separators=(",", ":")) + ";")
Path(sys.argv[2]).write_text(ui)
PY
bash tools/flint.sh sketch examples/sketches/sunset_farm/main.mojo --web --release --web-ui "$ui" --out "${1:-build/web/sunset-farm.html}"
