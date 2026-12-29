#!/usr/bin/env bash
set -euo pipefail
scene_dir=$(cd -- "$(dirname -- "$0")" && pwd)
engine_dir=$(cd -- "$scene_dir/../../.." && pwd)
if [[ "$#" == 2 && "$1" == --verify ]]; then
    mkdir -p -- "$2"
    set -- --verify "$(cd -- "$2" && pwd)"
fi
cd "$engine_dir"
binary=build/kidsroom-sam-work/kidsroom
if [[ ! -x "$binary" || "$scene_dir/main.mojo" -nt "$binary" ]]; then
    mkdir -p build/kidsroom-sam-work
    pixi_bin=$(command -v pixi || true)
    if [[ -z "$pixi_bin" ]]; then pixi_bin="$HOME/.pixi/bin/pixi"; fi
    "$pixi_bin" run --locked env mojo build "$scene_dir/main.mojo" -o "$binary" \
        -I src -I tests -O3 --fp-mode contract=off --Werror
fi
exec "$binary" "$scene_dir/assets" "$@"
