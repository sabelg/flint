#!/usr/bin/env bash
# Supply the original portable Aspen Square and an installed Three.js module directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
aspen=${1:?Provide an absolute path to AspenSquare.html}
three=${2:?Provide an absolute path to the Three.js package}
target=build/park
mkdir -p "$target"
for path in "$target"/{scenes,three,villa}; do
    if [[ -e "$path" ]]; then
        echo "Preserving existing files in $path. Use a fresh worktree." >&2
        exit 1
    fi
done
mkdir "$target"/{scenes,three}
cp "$aspen" "$target/scenes/aspen.html"
python3 examples/nature_villa/package_web.py --out "$target/villa" --standalone "$target/scenes/villa.html"
out="$PWD/$target/three"
cd "$three"
cp --parents LICENSE build/three.{module,core}.js examples/jsm/{lines/LineMaterial,lines/LineSegmentsGeometry,lines/LineSegments2,controls/OrbitControls,controls/TransformControls,loaders/GLTFLoader,loaders/DRACOLoader,loaders/HDRLoader,exporters/GLTFExporter,utils/BufferGeometryUtils,utils/SkeletonUtils}.js "$out"
cp --parents examples/jsm/libs/draco/gltf/{draco_decoder.wasm,draco_wasm_wrapper.js,draco_decoder.js} "$out"
