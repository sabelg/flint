#!/usr/bin/env bash
# Package a trusted Flint build for read-only mounts inside the isolated worker.
set -euo pipefail
umask 077
binary=${1:?Pass the path of the locally built flint-render-sequence executable}
pkg=${FLINT_NATIVE_DIR:-$HOME/.local/share/flint-platform-render}
test -x "$binary"
mkdir -p "$pkg/lib"
ldd "$binary" | awk '$3 ~ /\.pixi\// {print $3}' | while IFS= read -r library; do
  install -m 0700 "$library" "$pkg/lib/$(basename "$library")"
done
install -m 0700 "$binary" "$pkg/render.new"
mv "$pkg/render.new" "$pkg/render"
sha256sum "$pkg/render" > "$pkg/binary.sha256"
