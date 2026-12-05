#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
out=build/first-prop/index.html
bash tools/flint.sh sketch examples/sketches/learn/first_prop/main.mojo --release --web --out "$out"
if [[ $# -eq 1 ]]; then
    scp -- "$out" "$1"
fi
