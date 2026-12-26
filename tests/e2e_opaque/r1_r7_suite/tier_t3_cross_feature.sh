#!/usr/bin/env bash
# Tier 3 Cross-Feature Combinations (all 8 pairwise combinations across R1-R7).

_T3_SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_T3_HARNESS_SRC="${_T3_SUITE_DIR}/harness_t3_t4_combos.mojo"
_T3_HARNESS_BIN="${ROOT}/build/e2e_opaque_r1_r7/harness_t3_t4_combos"
_T3_TMPD=""
_T3_HDR=""
_T3_HARNESS_BUILT=0

_t3_pick_hdr() {
    local candidate
    for candidate in \
        "${ROOT}/build/crown-surfaces/belfast_sunset_puresky.hdr" \
        "${ROOT}/build/alder-pass/overlook/sky.hdr" \
        "${ROOT}/build/crown-surfaces/industrial_sunset_02_puresky.hdr"; do
        if [[ -f "$candidate" ]]; then
            echo "$candidate"
            return 0
        fi
    done
    find "${ROOT}/build" -maxdepth 4 -type f -name "*.hdr" 2>/dev/null | head -n 1
}

_t3_ensure_env() {
    if [[ -z "${_T3_TMPD}" ]]; then
        _T3_TMPD="$(r1_r7_make_tmpdir)" || return 1
    fi
    return 0
}

_t3_ensure_hdr() {
    if [[ -z "${_T3_HDR}" ]]; then
        _T3_HDR="$(_t3_pick_hdr)" || return 1
        if [[ -z "${_T3_HDR}" || ! -f "${_T3_HDR}" ]]; then
            echo "[tier_t3_cross_feature] ERROR: No .hdr file found under ${ROOT}/build" >&2
            _T3_HDR=""
            return 1
        fi
    fi
    return 0
}

_t3_ensure_harness() {
    _t3_ensure_env || return 1
    if [[ "${_T3_HARNESS_BUILT}" -eq 0 ]]; then
        r1_r7_build_mojo "${_T3_HARNESS_SRC}" "harness_t3_t4_combos" || return 1
        _T3_HARNESS_BUILT=1
    fi
    return 0
}

_t3_cleanup_env() {
    if [[ -n "${_T3_TMPD:-}" && -d "${_T3_TMPD}" ]]; then
        rm -rf "${_T3_TMPD}"
    fi
    _T3_TMPD=""
}

_t3_c1_b3dm_tileset() {
    _t3_ensure_harness || return 1
    local tdir="${_T3_TMPD}/t3_c1_tiles"
    python3 "${PY_VERIFY}" gen-tileset "$tdir" \
        --from-manifest "${ROOT}/tests/fixtures/yokohama/manifest.json" || return 1
    "$_T3_HARNESS_BIN" t3_c1_b3dm_tileset "${tdir}/tileset.json" \
        "${_T3_TMPD}/c1_near.png" "${_T3_TMPD}/c1_far.png" || return 1
    python3 "${PY_VERIFY}" png-check "${_T3_TMPD}/c1_near.png" --min-nonblack-frac 0.10 --min-std 1.5 || return 1
    python3 "${PY_VERIFY}" png-check "${_T3_TMPD}/c1_far.png" --min-nonblack-frac 0.10 --min-std 1.5 || return 1
    python3 "${PY_VERIFY}" png-diff "${_T3_TMPD}/c1_near.png" "${_T3_TMPD}/c1_far.png" --min-mean-abs-diff 0.25
}

_t3_c2_b3dm_r2() {
    _t3_ensure_harness || return 1
    _t3_ensure_hdr || return 1
    "$_T3_HARNESS_BIN" t3_c2_b3dm_r2 "${ROOT}/tests/fixtures/yokohama/b3dm/naka_data713.b3dm" "$_T3_HDR" \
        "${_T3_TMPD}/c2_raster.png" "${_T3_TMPD}/c2_pt.png" || return 1
    python3 "${PY_VERIFY}" png-check "${_T3_TMPD}/c2_raster.png" --min-nonblack-frac 0.15 --min-std 1.5 || return 1
    python3 "${PY_VERIFY}" png-check "${_T3_TMPD}/c2_pt.png" --min-nonblack-frac 0.15 --min-std 1.5 || return 1
    python3 "${PY_VERIFY}" png-diff "${_T3_TMPD}/c2_raster.png" "${_T3_TMPD}/c2_pt.png" --min-mean-abs-diff 0.25
}

_t3_c3_stream_r2() {
    _t3_ensure_harness || return 1
    _t3_ensure_hdr || return 1
    local tdir="${_T3_TMPD}/t3_c3_tiles"
    python3 "${PY_VERIFY}" gen-tileset "$tdir" \
        --tile-a "${ROOT}/tests/fixtures/yokohama/b3dm/naka_data660.b3dm" \
        --tile-b "${ROOT}/tests/fixtures/yokohama/b3dm/naka_data713.b3dm" || return 1
    "$_T3_HARNESS_BIN" t3_c3_stream_r2 "${tdir}/tileset.json" "${_T3_TMPD}/c3_mesh.flvm" "$_T3_HDR" "${_T3_TMPD}/c3_out.png" || return 1
    python3 "${PY_VERIFY}" png-check "${_T3_TMPD}/c3_out.png" --min-nonblack-frac 0.15 --min-std 1.5
}

_t3_c4_web_parity_3dgs() {
    _t3_ensure_env || return 1
    local html="${_T3_TMPD}/c4_parity.html"
    bash "${ROOT}/tools/flint.sh" sketch "${_T3_SUITE_DIR}/sketch_r4_r6_parity.mojo" --web-hosted --out "$html" || return 1
    node --check "${ROOT}/tools/sketch_webgpu.js" || return 1
    python3 "${PY_VERIFY}" chrome-check "$html" --backend auto --screenshot "${_T3_TMPD}/c4_auto.png" --wait-ms 1500 --check-spline || return 1
    python3 "${PY_VERIFY}" png-check "${_T3_TMPD}/c4_auto.png" --min-nonblack-frac 0.05 --min-std 2.0 || return 1
    python3 "${PY_VERIFY}" chrome-check "$html" --backend webgl2 --screenshot "${_T3_TMPD}/c4_webgl2.png" --wait-ms 1500 --check-spline || return 1
    python3 "${PY_VERIFY}" png-check "${_T3_TMPD}/c4_webgl2.png" --min-nonblack-frac 0.05 --min-std 2.0
}

_t3_c5_hdri_stage_mp4() {
    _t3_ensure_harness || return 1
    _t3_ensure_hdr || return 1
    local no_ext="${_T3_TMPD}/no_ext_bin_c5"
    r1_r7_make_no_external_path_bin_dir "$no_ext" || return 1
    PATH="${no_ext}:${PATH}" "$_T3_HARNESS_BIN" t3_c5_hdri_stage_mp4 "$_T3_HDR" "${_T3_TMPD}/c5_hdri.mp4" || return 1
    python3 "${PY_VERIFY}" mp4-check "${_T3_TMPD}/c5_hdri.mp4" --min-bytes 1024 --max-bytes 15000000 --min-frames 12
}

_t3_c6_hero_r2() {
    _t3_ensure_harness || return 1
    _t3_ensure_hdr || return 1
    "$_T3_HARNESS_BIN" t3_c6_hero_r2 "$_T3_HDR" "${_T3_TMPD}/c6_hero.png" || return 1
    python3 "${PY_VERIFY}" png-check "${_T3_TMPD}/c6_hero.png" --min-nonblack-frac 0.15 --min-std 1.5
}

_t3_c7_b3dm_shader_spline_web() {
    _t3_ensure_env || return 1
    local b3dm="${ROOT}/tests/fixtures/yokohama/b3dm/naka_data660.b3dm"
    local sketch="${_T3_TMPD}/c7_b3dm_web.mojo"
    cat >"$sketch" <<EOF || return 1
from flint.assets.city_gis import parse_b3dm_glb_payload
from flint.camera.spline_sequencer import DroneKeyframe, DroneSplinePath
from flint.core.math import Vec3
from flint.platform.os import read_bytes
from flint.render.shader_dsl import ShaderDsl, sin_f
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.sketch import Stage3D, StageMaterial


def _city_shader(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var pulse = Float32(0.5) + Float32(0.5) * sin_f(inp.world_pos.y() * Float32(0.2) + inp.time)
    return SurfaceShaderOutputs(
        base_color=dsl.vec3_const(0.65, 0.70, 0.78),
        roughness=dsl.f32(0.45),
        emissive=dsl.vec3_const(0.18, 0.28, 0.45) * pulse,
    )


def main():
    var stage = Stage3D("T3 C7 B3DM Web Parity", mood="golden_hour")
    var parsed = parse_b3dm_glb_payload(read_bytes("${b3dm}"), "${b3dm}")
    var mat = StageMaterial.surface_shader(SurfaceShader("city_facade", _city_shader))
    if parsed[0]:
        for mi in range(len(parsed[1].meshes)):
            _ = stage.add(parsed[1].meshes[mi], mat)
    var sp = DroneSplinePath("c7_b3dm_orbit")
    sp.keyframes.append(DroneKeyframe(0.0, Vec3(0.0, 45.0, 95.0), Vec3(0.0, 10.0, 0.0), 0.0, 55.0))
    sp.keyframes.append(DroneKeyframe(3.0, Vec3(75.0, 60.0, 55.0), Vec3(0.0, 10.0, 0.0), -3.0, 55.0))
    _ = stage.set_camera_spline(sp, duration_s=Float32(3.0), loop=True)
    stage.frame_all()
    stage.run()
EOF
    local html="${_T3_TMPD}/c7_b3dm.html"
    bash "${ROOT}/tools/flint.sh" sketch "$sketch" --web-hosted --out "$html" || return 1
    python3 "${PY_VERIFY}" chrome-check "$html" --backend auto --screenshot "${_T3_TMPD}/c7_auto.png" --wait-ms 1500 --check-spline || return 1
    python3 "${PY_VERIFY}" png-check "${_T3_TMPD}/c7_auto.png" --min-nonblack-frac 0.05 --min-std 1.5
}

_t3_c8_city_mp4_orphans() {
    _t3_ensure_harness || return 1
    local no_ext="${_T3_TMPD}/no_ext_bin_c8"
    r1_r7_make_no_external_path_bin_dir "$no_ext" || return 1
    PATH="${no_ext}:${PATH}" "$_T3_HARNESS_BIN" t3_c8_city_mp4 \
        "${ROOT}/tests/fixtures/yokohama/b3dm/naka_data660.b3dm" \
        "${_T3_TMPD}/c8_city.mp4" "${_T3_TMPD}/c8_city.y4m" || return 1
    python3 "${PY_VERIFY}" mp4-check "${_T3_TMPD}/c8_city.mp4" --min-bytes 512 --min-frames 16 --compare-y4m "${_T3_TMPD}/c8_city.y4m" || return 1
    bash "${ROOT}/tools/flint.sh" test --check-orphans
}

run_tier3_tests() {
    r1_r7_run_case "T3-01" "R1+R3: Real .b3dm + OGC 3D Tiles SSE streaming" \
        _t3_c1_b3dm_tileset
    r1_r7_run_case "T3-02" "R1+R2: Real .b3dm + HDRI IBL + Clouds + Water + Path Tracer" \
        _t3_c2_b3dm_r2
    r1_r7_run_case "T3-03" "R2+R3: OGC 3D Tiles / vmesh streaming + HDRI + Clouds + Path Tracer" \
        _t3_c3_stream_r2
    r1_r7_run_case "T3-04" "R4+R6: ShaderDsl WPO + ImageEffect + Spline + Water + Bloom + 3DGS Web" \
        _t3_c4_web_parity_3dgs
    r1_r7_run_case "T3-05" "R2+R5: Headless Stage3D HDRI Scene -> Native .mp4 (zero ffmpeg)" \
        _t3_c5_hdri_stage_mp4
    r1_r7_run_case "T3-06" "R2+R6: Studio CC0 Hero Library + Stage3D HDRI + Clouds + Water" \
        _t3_c6_hero_r2
    r1_r7_run_case "T3-07" "R1+R4: Real .b3dm Model + ShaderDsl + DroneSplinePath -> --web-hosted" \
        _t3_c7_b3dm_shader_spline_web
    r1_r7_run_case "T3-08" "R1+R5+R7: City flyover -> Native .mp4 + --check-orphans" \
        _t3_c8_city_mp4_orphans
    _t3_cleanup_env
}
