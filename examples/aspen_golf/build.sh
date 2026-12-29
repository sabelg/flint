#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$PWD/.pixi/envs/default/bin:$PATH" MODULAR_HOME="$PWD/.pixi/envs/default/share/max" LD_LIBRARY_PATH="$PWD/.pixi/envs/default/lib:${LD_LIBRARY_PATH:-}"
d=examples/aspen_golf
o=build/golf
mkdir -p "$o/site"
if [[ ${1:-} != --web ]];then
    mojo build -I src -I tests -I "$d" -O3 --fp-mode contract=off --Werror "$d/main.mojo" -o "$o/assemble"
    "$o/assemble" "$o/scene.bin"
    gzip -9nc "$o/scene.bin" > "$o/site/scene.gz"
fi
if [[ -f $d/index.html ]];then
    python3 "$d/build_runtime.py" "$o/site"
    cp "$d"/{index.html,app.js,runtime.js,benchmark.js,reflections.js,field_tiles.js,landscape.wgsl,grade.wgsl} tools/sketch_walk.js tools/webgpu_pacing.js "$o/site/"
    cp "$d"/art/{cover.png,field.bin,detail.bin,survey.png,trees.png,planting.png,rough_wood.jpg,rock_face.jpg,aerial_grass_rock.jpg,grass_path_2.jpg,morning.gz,sunset.gz,floor.jpg,floor_n.jpg,wood_n.jpg,rock_n.jpg,brick.jpg,prints.jpg} "$o/site/"
fi

python3 "$d/package.py"
