#!/usr/bin/env bash
# Build a self-contained Flint scene and its example-specific inspector.
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$dir/../../.." && pwd)"
out="${1:-$root/build/web/v12-studio.html}"
exec bash "$root/tools/flint.sh" sketch "$dir/main.mojo" --web --release --out "$out"
