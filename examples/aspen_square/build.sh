#!/usr/bin/env bash
set -euo pipefail
d="$(cd "$(dirname "$0")" && pwd)"
here="$PWD"
cd "$d/../.."
out="${ASPEN_OUT:-$PWD/build/aspen}"
mkdir -p "$out"
export PATH="$PWD/.pixi/envs/default/bin:$PATH" MODULAR_HOME="$PWD/.pixi/envs/default/share/max" LD_LIBRARY_PATH="$PWD/.pixi/envs/default/lib:${LD_LIBRARY_PATH:-}"
compile(){ mojo build -I src -I tests -I "$d" -O3 --fp-mode contract=off --Werror "$d/$1.mojo" -o "$out/$1"; }
if [[ ${1:-} == --compare ]];then compile compare; cd "$here"; node "$d/compare.cjs" "$out" "$2" "${3:-3}";exit;fi
if [[ ${1:-} == --audit ]];then
    for test in audit_interiors audit_architecture;do compile "$test"; "$out/$test";done
    exit
fi
if [[ ${1:-} == --native ]];then compile native; "$out/native" "$out"; exit;fi
if [[ ${1:-} != --web ]];then
    compile main
    "$out/main" "$out/aspen.bin"
fi
if [[ ! -f "$out/walk.wasm" || "$d/candidates.mojo" -nt "$out/walk.wasm" || "$d/walk.mojo" -nt "$out/walk.wasm" || "$d/build_walk.py" -nt "$out/walk.wasm" || src/flint/render/frame_delivery.mojo -nt "$out/walk.wasm" || src/flint/wasm/frame_delivery.mojo -nt "$out/walk.wasm" ]];then python3 "$d/build_walk.py" "$out";fi
python3 "$d/bundle.py" "$out"
if [[ ${1:-} == --verify ]];then node "$d/verify.cjs" "$out";fi
