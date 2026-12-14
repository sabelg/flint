#!/usr/bin/env bash
# Run from an authorized Mac working copy of the Auto Genial research client.
set -euo pipefail
src=${1:?supply the client project directory}
host=${2:?supply the ThinkStation SSH destination}
cd "$src"
paths=()
for path in public/visuals/realcar public/visuals/flint/car-concept-neutral.glb experiments/realcar/2024_09_26_09_10_53 experiments/capture-honda experiments/gaussian-honda; do
  [[ ! -e "$path" ]] || paths+=("$path")
done
(( ${#paths[@]} )) || { echo 'No matching Honda research directories in this checkout' >&2;exit 1; }
ssh "$host" 'umask 077; mkdir -p ~/.local/share/flint-honda-transfer'
rsync -artR --safe-links --partial --checksum --itemize-changes --exclude '.git/' "${paths[@]}" "$host:.local/share/flint-honda-transfer/"
# Record the producing machine's digests of the display derivatives lacking a published baseline.
python3 - <<'PY' | ssh "$host" 'umask 077; cat > ~/.local/share/flint-honda-transfer/display-hashes.json.new && mv ~/.local/share/flint-honda-transfer/display-hashes.json.new ~/.local/share/flint-honda-transfer/display-hashes.json'
import hashlib,json
from pathlib import Path
root=Path('public/visuals/realcar')
hashes={}
for name in ('scan.glb','photo.glb','blind.glb','rgbd.glb','honda.splat'):
    p=root/name
    if p.is_file() and not p.is_symlink():
        h=hashlib.sha256()
        with p.open('rb') as f:
            for data in iter(lambda:f.read(1048576),b''):h.update(data)
        hashes[str(p)]=h.hexdigest()
print(json.dumps(hashes))
PY
