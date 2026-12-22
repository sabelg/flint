#!/usr/bin/env bash
# Tier 1 & Tier 2 E2E tests for R2: HDRI .hdr/.exr + GGX IBL, 3D Volumetric Clouds, Offline Path Tracer.

_R2_SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_R2_HARNESS_SRC="${_R2_SUITE_DIR}/harness_r2_render.mojo"
_R2_HARNESS_BIN="${ROOT}/build/e2e_opaque_r1_r7/harness_r2_render"
_R2_TMPD=""
_R2_HDR=""
_R2_HARNESS_BUILT=0

_r2_pick_hdr() {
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

_r2_ensure_env() {
    if [[ -z "${_R2_TMPD}" ]]; then
        _R2_TMPD="$(r1_r7_make_tmpdir)" || return 1
    fi
    return 0
}

_r2_ensure_hdr() {
    if [[ -z "${_R2_HDR}" ]]; then
        _R2_HDR="$(_r2_pick_hdr)" || return 1
        if [[ -z "${_R2_HDR}" || ! -f "${_R2_HDR}" ]]; then
            echo "[tier_r2_render] ERROR: No .hdr file found under ${ROOT}/build" >&2
            _R2_HDR=""
            return 1
        fi
    fi
    return 0
}

_r2_ensure_harness() {
    _r2_ensure_env || return 1
    if [[ "${_R2_HARNESS_BUILT}" -eq 0 ]]; then
        r1_r7_build_mojo "${_R2_HARNESS_SRC}" "harness_r2_render" || return 1
        _R2_HARNESS_BUILT=1
    fi
    return 0
}

_r2_cleanup_env() {
    if [[ -n "${_R2_TMPD:-}" && -d "${_R2_TMPD}" ]]; then
        rm -rf "${_R2_TMPD}"
    fi
    _R2_TMPD=""
}

_r2_t1_hdri() {
    _r2_ensure_harness || return 1
    _r2_ensure_hdr || return 1
    "$_R2_HARNESS_BIN" t1_hdri "$_R2_HDR" "${_R2_TMPD}/t1_hdri.png" || return 1
    python3 "${PY_VERIFY}" png-check "${_R2_TMPD}/t1_hdri.png" --min-nonblack-frac 0.20 --min-std 2.0
}

_r2_t1_exr() {
    _r2_ensure_harness || return 1
    python3 "${PY_VERIFY}" gen-exr "${_R2_TMPD}/test_sky.exr" --width 64 --height 32 || return 1
    "$_R2_HARNESS_BIN" t1_exr "${_R2_TMPD}/test_sky.exr" "${_R2_TMPD}/t1_exr.png" || return 1
    python3 "${PY_VERIFY}" png-check "${_R2_TMPD}/t1_exr.png" --min-nonblack-frac 0.15 --min-std 1.5
}

_r2_t1_hdri_rot_int() {
    _r2_ensure_harness || return 1
    _r2_ensure_hdr || return 1
    "$_R2_HARNESS_BIN" t1_hdri_rot_int "$_R2_HDR" "${_R2_TMPD}/rot_0.png" "${_R2_TMPD}/rot_180_3x.png" || return 1
    python3 "${PY_VERIFY}" png-check "${_R2_TMPD}/rot_0.png" --min-nonblack-frac 0.20 --min-std 2.0 || return 1
    python3 "${PY_VERIFY}" png-check "${_R2_TMPD}/rot_180_3x.png" --min-nonblack-frac 0.20 --min-std 2.0 || return 1
    python3 "${PY_VERIFY}" png-diff "${_R2_TMPD}/rot_0.png" "${_R2_TMPD}/rot_180_3x.png" --min-mean-abs-diff 1.5
}

_r2_t1_clouds_water_glass() {
    _r2_ensure_harness || return 1
    _r2_ensure_hdr || return 1
    "$_R2_HARNESS_BIN" t1_clouds_water_glass "$_R2_HDR" "${_R2_TMPD}/clouds_off.png" "${_R2_TMPD}/clouds_on.png" || return 1
    python3 "${PY_VERIFY}" png-check "${_R2_TMPD}/clouds_off.png" --min-nonblack-frac 0.20 --min-std 2.0 || return 1
    python3 "${PY_VERIFY}" png-check "${_R2_TMPD}/clouds_on.png" --min-nonblack-frac 0.20 --min-std 2.0 || return 1
    python3 "${PY_VERIFY}" png-diff "${_R2_TMPD}/clouds_off.png" "${_R2_TMPD}/clouds_on.png" --min-mean-abs-diff 0.25
}

_r2_t1_pathtrace_dof_shutter() {
    _r2_ensure_harness || return 1
    _r2_ensure_hdr || return 1
    "$_R2_HARNESS_BIN" t1_pathtrace_dof_shutter "$_R2_HDR" \
        "${_R2_TMPD}/pt_raster.png" "${_R2_TMPD}/pt_16spp.png" \
        "${_R2_TMPD}/pt_dof_wide.png" "${_R2_TMPD}/pt_dof_narrow.png" \
        "${_R2_TMPD}/pt_shutter.png" "${_R2_TMPD}/pt_shutter_zero.png" || return 1
    python3 "${PY_VERIFY}" png-check "${_R2_TMPD}/pt_raster.png" --min-nonblack-frac 0.15 --min-std 1.5 || return 1
    python3 "${PY_VERIFY}" png-check "${_R2_TMPD}/pt_16spp.png" --min-nonblack-frac 0.15 --min-std 1.5 || return 1
    python3 "${PY_VERIFY}" png-check "${_R2_TMPD}/pt_dof_wide.png" --min-nonblack-frac 0.15 --min-std 1.5 || return 1
    python3 "${PY_VERIFY}" png-check "${_R2_TMPD}/pt_dof_narrow.png" --min-nonblack-frac 0.15 --min-std 1.5 || return 1
    python3 "${PY_VERIFY}" png-check "${_R2_TMPD}/pt_shutter_zero.png" --min-nonblack-frac 0.15 --min-std 1.5 || return 1
    python3 "${PY_VERIFY}" png-check "${_R2_TMPD}/pt_shutter.png" --min-nonblack-frac 0.15 --min-std 1.5 || return 1
    python3 "${PY_VERIFY}" png-diff "${_R2_TMPD}/pt_raster.png" "${_R2_TMPD}/pt_16spp.png" --min-mean-abs-diff 0.5 || return 1
    python3 "${PY_VERIFY}" png-diff "${_R2_TMPD}/pt_dof_wide.png" "${_R2_TMPD}/pt_dof_narrow.png" --min-mean-abs-diff 0.3 || return 1
    python3 "${PY_VERIFY}" png-diff "${_R2_TMPD}/pt_shutter_zero.png" "${_R2_TMPD}/pt_shutter.png" --min-mean-abs-diff 0.3
}

_r2_t2_cloud_bounds() {
    _r2_ensure_harness || return 1
    _r2_ensure_hdr || return 1
    "$_R2_HARNESS_BIN" t2_cloud_bounds "$_R2_HDR"
}

_r2_t2_hdri_zero_wrap() {
    _r2_ensure_harness || return 1
    _r2_ensure_hdr || return 1
    "$_R2_HARNESS_BIN" t2_hdri_zero_wrap "$_R2_HDR"
}

_r2_t2_pt_boundary() {
    _r2_ensure_harness || return 1
    _r2_ensure_hdr || return 1
    "$_R2_HARNESS_BIN" t2_pt_boundary "$_R2_HDR"
}

_r2_t2_invalid_hdri() {
    _r2_ensure_harness || return 1
    "$_R2_HARNESS_BIN" t2_invalid_hdri "$_R2_TMPD"
}

_r2_t2_invalid_clouds_pt() {
    _r2_ensure_harness || return 1
    _r2_ensure_hdr || return 1
    "$_R2_HARNESS_BIN" t2_invalid_clouds_pt "$_R2_HDR"
}

run_tier_r2_tests() {
    local tier="$1"
    if [[ "$tier" == "1" ]]; then
        r1_r7_run_case "R2-T1-01" "Native .hdr HDRI skydome + GGX IBL render" \
            _r2_t1_hdri
        r1_r7_run_case "R2-T1-02" "Native .exr HDRI parsing & Stage3D.set_hdri render" \
            _r2_t1_exr
        r1_r7_run_case "R2-T1-03" "HDRI rotation_deg (0 vs 180) & intensity (1.0 vs 3.0) pixel delta" \
            _r2_t1_hdri_rot_int
        r1_r7_run_case "R2-T1-04" "3D volumetric clouds reflected in water_plane and glass" \
            _r2_t1_clouds_water_glass
        r1_r7_run_case "R2-T1-05" "Offline Path Tracer vs raster, physical DOF & shutter accumulation" \
            _r2_t1_pathtrace_dof_shutter
    elif [[ "$tier" == "2" ]]; then
        r1_r7_run_case "R2-T2-01" "Cloud coverage bounds (0.0, 1.0) & high wind finite pixels" \
            _r2_t2_cloud_bounds
        r1_r7_run_case "R2-T2-02" "HDRI intensity=0.0 & rotation_deg=360.0 wraparound parity" \
            _r2_t2_hdri_zero_wrap
        r1_r7_run_case "R2-T2-03" "Path tracer boundary (spp=1, bounces=1, focus=0.5m)" \
            _r2_t2_pt_boundary
        r1_r7_run_case "R2-T2-04" "Missing & corrupt .hdr/.exr to set_hdri returns False gracefully" \
            _r2_t2_invalid_hdri
        r1_r7_run_case "R2-T2-05" "Negative/NaN cloud coverage & zero/negative path tracer args" \
            _r2_t2_invalid_clouds_pt
    else
        echo "[tier_r2_render] Unknown tier: $tier" >&2
        _r2_cleanup_env
        return 1
    fi
    _r2_cleanup_env
}
