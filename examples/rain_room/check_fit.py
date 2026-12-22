"""Verify reference edits do not leak into fitting, even when the validation fails."""
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
original = json.loads((out/'study/solution.json').read_text())
bad = json.loads((out/'negative/solution.json').read_text())
assert original['summary']['checks'] == 12
assert original['summary']['inliers'] == 36
assert original['summary']['check_rms_px'] < 1.1
assert original['summary']['check_max_px'] < 2.25
assert bad['summary']['check_max_px'] > 100
assert original['cameras'] == bad['cameras']
for name, fit in original['landmarks'].items():
    assert fit['xyz'] == bad['landmarks'][name]['xyz']
    assert fit['views'] == bad['landmarks'][name]['views']
print('PASS independent reference edit leaves all fitted positions and camera poses unchanged')
