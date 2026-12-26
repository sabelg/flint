#!/usr/bin/env bash
# Build the optional native model executables from their pinned Flint source revision.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
source_repo=${FLINT_MODEL_SOURCE_REPO:-$root}
revision=a3f9f91891035a2f7ae26b3e1c269b47707086a1
destination=${FLINT_CREATIVE_MODELS:-$HOME/flint-models}/_build
if ! git -C "$source_repo" cat-file -e "$revision^{commit}" 2>/dev/null; then
    echo "Set FLINT_MODEL_SOURCE_REPO to a Flint clone containing $revision." >&2
    exit 1
fi
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
if [[ ${1:-} == --install-music ]]; then
    target=${2:?Provide a persistent weights directory}
    git -C "$source_repo" archive "$revision" tools/magenta_rt | tar -x -C "$tmp"
    python3 -m venv "$tmp/convert"
    "$tmp/convert/bin/python" -m pip install numpy ai-edge-litert tflite sentencepiece safetensors
    bash "$tmp/tools/magenta_rt/fetch.sh" "$target" "$tmp/convert/bin/python"
    exit 0
fi
git -C "$source_repo" archive "$revision" src examples/{materials,upscale,triposg,kokoro,magenta_rt} | tar -x -C "$tmp"
# The pinned extractor defaults to positive-inside fields. Select the checkpoint's
# negative-inside convention before normals, previews and rigs are generated.
(cd "$tmp" && git apply - <<'PATCH'
--- a/examples/triposg/main.mojo
+++ b/examples/triposg/main.mojo
@@ -9,4 +9,5 @@
 `--rig` pipes the mesh into UniRig (graphs from `tools/unirig/export.py`) and writes a skinned GLB.
 """
+from creative_reconstruction import cut_opening
 from std.sys import argv
 from std.time import perf_counter_ns
@@ -35,4 +36,5 @@
     var guidance: Float32 = 7.0
     var seed = 42
+    var opening = String("")
     var res = 512
     var noise_file = String("")
@@ -70,4 +72,7 @@
             elif s == "--latents":
                 latents_file = v
+                i += 1
+            elif s == "--opening-z":
+                opening = v
                 i += 1
             elif s == "--preview":
@@ -110,5 +115,8 @@
     print("[triposg] SDF grid", grid.res, "^3:", grid.queried, "decoder queries in", _secs(t0), "s")
     t0 = perf_counter_ns()
-    var mesh = marching_cubes(grid.values, grid.res + 1, -TG_BOUND, 2.0 * TG_BOUND / Float32(grid.res))
+    if opening:
+        cut_opening(grid, opening)
+    # TripoSG is positive outside the solid.
+    var mesh = marching_cubes(grid.values, grid.res + 1, -TG_BOUND, 2.0 * TG_BOUND / Float32(grid.res), flip=True)
     print("[triposg] marching cubes:", mesh.vertex_count(), "vertices,", mesh.triangle_count(), "triangles in",
           _secs(t0), "s; open edges:", boundary_edges(mesh))
PATCH
)
cp "$root/tools/creative_reconstruction.mojo" "$tmp/examples/triposg/"
mojo=${MOJO:-$root/.pixi/envs/default/bin/mojo}
export MODULAR_HOME=${MODULAR_HOME:-$root/.pixi/envs/default/share/max}
export LD_LIBRARY_PATH="$root/.pixi/envs/default/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
version=$("$mojo" --version | head -1 | tr -cd 'a-zA-Z0-9.+ _-')
cat > "$tmp/src/flint/core/build_stamp.mojo" <<STAMP
comptime BUILD_COMMIT: String = "$revision"
comptime BUILD_DIRTY: Bool = False
comptime BUILD_MOJO: String = "$version"
STAMP
build_worker() {
    local example=$1 group=$2 filename=$3
    mkdir -p "$destination/$group"
    "$mojo" build -I "$tmp/src" -O3 --fp-mode contract=off --Werror "$tmp/examples/$example/main.mojo" -o "$tmp/$filename"
    local staging
    staging=$(mktemp "$destination/$group/.$filename.XXXXXX")
    install -m 755 "$tmp/$filename" "$staging"
    mv -f -- "$staging" "$destination/$group/$filename"
}
mkdir -p "$tmp/examples/creative_layout"
cp "$root/tools/creative_layout.mojo" "$tmp/examples/creative_layout/main.mojo"
build_worker creative_layout llm creative_layout
build_worker upscale images upscale
build_worker materials images materials
build_worker triposg rigging3d triposg
build_worker kokoro audio ex_kokoro
build_worker magenta_rt audio ex_magenta_rt
