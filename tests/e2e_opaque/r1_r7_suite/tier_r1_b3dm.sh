#!/usr/bin/env bash
# R1 Tier 1 & Tier 2 E2E Suite: Pure-Mojo .b3dm Ingestion (Draco, KHR_mesh_quantization, WebP VP8/VP8L, CESIUM_RTC)

R1_SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R1_PY_VERIFY="${R1_SUITE_DIR}/py_verify.py"
R1_HARNESS_SRC="${R1_SUITE_DIR}/harness_r1_b3dm.mojo"
R1_HARNESS_BIN="${ROOT}/build/e2e_opaque_r1_r7/harness_r1_b3dm"
R1_TMPD=""
R1_STUB_DIR=""
R1_VP8L_PATH=""
R1_VP8L_ALPHA_PATH=""
R1_HARNESS_BUILT=0

_r1_ensure_env() {
    if [[ -z "$R1_TMPD" ]]; then
        R1_TMPD="$(r1_r7_make_tmpdir)" || return 1
        R1_STUB_DIR="${R1_TMPD}/no_ext_bin"
        r1_r7_make_no_external_path_bin_dir "$R1_STUB_DIR" || return 1
        R1_VP8L_PATH="${R1_TMPD}/synthetic_16x16.webp"
        R1_VP8L_ALPHA_PATH="${R1_TMPD}/synthetic_7x5_alpha.webp"
        python3 "$R1_PY_VERIFY" gen-webp-vp8l "$R1_VP8L_PATH" --width 16 --height 16 >/dev/null || return 1
        python3 "$R1_PY_VERIFY" gen-webp-vp8l "$R1_VP8L_ALPHA_PATH" --width 7 --height 5 --alpha >/dev/null || return 1
    fi
}

_r1_ensure_harness() {
    _r1_ensure_env || return 1
    if [[ "$R1_HARNESS_BUILT" -eq 0 ]]; then
        r1_r7_build_mojo "$R1_HARNESS_SRC" "harness_r1_b3dm" || return 1
        R1_HARNESS_BUILT=1
    fi
    return 0
}

_r1_cleanup_env() {
    if [[ -n "${R1_TMPD:-}" && -d "${R1_TMPD}" ]]; then
        rm -rf "${R1_TMPD}"
    fi
    R1_TMPD=""
}

_r1_run_harness_case() {
    local tier_num="$1"
    local case_id="$2"
    _r1_ensure_harness || return 1
    local out
    out="$(
        cd "$ROOT" && \
        PATH="${R1_STUB_DIR}:${PATH}" \
        "$R1_HARNESS_BIN" \
            --tier "$tier_num" \
            --filter "$case_id" \
            --tmp "$R1_TMPD" \
            --vp8l "$R1_VP8L_PATH" \
            --vp8l-alpha "$R1_VP8L_ALPHA_PATH" 2>&1
    )" || {
        echo "$out" >&2
        return 1
    }
    echo "$out" | grep -q "^\[PASS\] ${case_id}"
}

_r1_case_cli_import_gis_naka660() {
    _r1_ensure_env || return 1
    local b3dm="${ROOT}/tests/fixtures/yokohama/b3dm/naka_data660.b3dm"
    [[ -f "$b3dm" ]] || { echo "Missing fixture: $b3dm" >&2; return 1; }
    local out_glb="${R1_TMPD}/naka660.glb"

    # Build/invoke via flint_cli.py first (ensures build/flint-city is fresh), then re-run binary under no-ext PATH
    local cli_out
    cli_out="$(cd "$ROOT" && python3 "${ROOT}/tools/flint_cli.py" city import-gis "$b3dm" --glb "$out_glb")" || return 1
    python3 - "$cli_out" "$out_glb" <<'PY' || return 1
import json, pathlib, sys
doc = json.loads(sys.argv[1].strip().splitlines()[-1])
assert doc.get("ok") is True, doc
assert doc.get("format") == "b3dm", doc
assert int(doc.get("meshes", 0)) >= 1, doc
assert int(doc.get("vertices", 0)) > 0, doc
assert int(doc.get("triangles", 0)) > 0, doc
assert doc.get("wrote_glb") is True, doc
raw = pathlib.Path(sys.argv[2]).read_bytes()
assert len(raw) > 20 and raw[:4] == b"glTF", "Invalid output GLB"
PY

    local city_bin="${ROOT}/build/flint-city"
    [[ -x "$city_bin" ]] || { echo "Missing build/flint-city" >&2; return 1; }
    local out_glb_noext="${R1_TMPD}/naka660_noext.glb"
    local bin_out
    bin_out="$(cd "$ROOT" && PATH="${R1_STUB_DIR}:${PATH}" "$city_bin" import-gis "$b3dm" --glb "$out_glb_noext")" || return 1
    python3 - "$bin_out" <<'PY'
import json, sys
doc = json.loads(sys.argv[1].strip().splitlines()[-1])
assert doc.get("ok") is True and doc.get("vertices", 0) > 0, doc
PY
}

_r1_case_cli_city_flag_value_alias() {
    _r1_ensure_env || return 1
    local b3dm="${ROOT}/tests/fixtures/yokohama/b3dm/naka_data660.b3dm"
    [[ -f "$b3dm" ]] || { echo "Missing fixture: $b3dm" >&2; return 1; }

    local glb_alias="${R1_TMPD}/--origin-lat"
    local html_1="${R1_TMPD}/city_alias1.html"
    local html_2="${R1_TMPD}/city_alias2.html"
    rm -f "$glb_alias" "$html_1" "$html_2"

    # Build/invoke via flint_cli.py first so build/flint-city is fresh
    local out_gis
    out_gis="$(cd "$ROOT" && python3 "${ROOT}/tools/flint_cli.py" city import-gis "$b3dm" --glb "$glb_alias")" || return 1
    python3 - "$out_gis" "$glb_alias" <<'PY' || return 1
import json, pathlib, sys
doc = json.loads(sys.argv[1].strip().splitlines()[-1])
assert doc.get("ok") is True, doc
assert doc.get("wrote_glb") is True, doc
raw = pathlib.Path(sys.argv[2]).read_bytes()
assert len(raw) > 20 and raw[:4] == b"glTF", "Missing/invalid output GLB at flag-like path"
PY

    local city_bin="${ROOT}/build/flint-city"
    [[ -x "$city_bin" ]] || { echo "Missing build/flint-city" >&2; return 1; }

    local out_web1
    out_web1="$(cd "$ROOT" && "$city_bin" web-export --buildings 8 --title --buildings --out "$html_1")" || return 1
    python3 - "$out_web1" "$html_1" <<'PY' || return 1
import json, pathlib, sys
doc = json.loads(sys.argv[1].strip().splitlines()[-1])
assert doc.get("ok") is True, doc
assert int(doc.get("buildings", 0)) == 8, doc
p = pathlib.Path(sys.argv[2])
assert p.is_file() and p.stat().st_size > 1024, f"Missing/empty HTML: {p}"
PY

    local out_web2
    out_web2="$(cd "$ROOT" && "$city_bin" web-export --title --buildings --out "$html_2")" || return 1
    python3 - "$out_web2" "$html_2" <<'PY'
import json, pathlib, sys
doc = json.loads(sys.argv[1].strip().splitlines()[-1])
assert doc.get("ok") is True, doc
p = pathlib.Path(sys.argv[2])
assert p.is_file() and p.stat().st_size > 1024, f"Missing/empty HTML: {p}"
PY
}

_r1_case_naka713_draco_webp() { _r1_run_harness_case 1 "r1_t1_naka713_draco_webp_no_ext"; }
_r1_case_vp8l_lossless()      { _r1_run_harness_case 1 "r1_t1_vp8l_lossless_webp"; }
_r1_case_cesium_rtc()         { _r1_run_harness_case 1 "r1_t1_cesium_rtc_ecef_enu"; }
_r1_case_khr_quant()          { _r1_run_harness_case 1 "r1_t1_khr_mesh_quantization_and_stage3d_load_model"; }

_r1_case_t2_nishi_data7()     { _r1_run_harness_case 2 "r1_t2_large_nishi_data7_finite"; }
_r1_case_t2_vp8l_alpha()      { _r1_run_harness_case 2 "r1_t2_vp8l_alpha_odd_dims"; }
_r1_case_t2_pole_antimer()    { _r1_run_harness_case 2 "r1_t2_cesium_rtc_pole_antimeridian"; }
_r1_case_t2_corrupt_b3dm() {
    _r1_run_harness_case 2 "r1_t2_corrupt_truncated_b3dm_graceful" || return 1
    local bad_file="${R1_TMPD}/corrupt.b3dm"
    printf 'xxxxbad_b3dm_payload_0123456789' >"$bad_file"
    if cd "$ROOT" && python3 "${ROOT}/tools/flint_cli.py" city import-gis "$bad_file" >/dev/null 2>&1; then
        echo "Expected flint city import-gis to fail on corrupt .b3dm" >&2
        return 1
    fi
    return 0
}
_r1_case_t2_corrupt_webp_ext() { _r1_run_harness_case 2 "r1_t2_corrupt_webp_and_unsupported_ext_reject"; }

run_tier_r1_tests() {
    local tier="$1"
    if [[ "$tier" == "1" ]]; then
        r1_r7_run_case "r1_t1_cli_import_gis_naka660" "flint city import-gis naka_data660.b3dm (Draco+RTC, zero ext tools)" _r1_case_cli_import_gis_naka660
        r1_r7_run_case "r1_t1_cli_city_flag_value_alias" "flint city flag-like string values (--title --buildings, --glb --origin-lat)" _r1_case_cli_city_flag_value_alias
        r1_r7_run_case "r1_t1_naka713_draco_webp_no_ext" "naka_data713.b3dm Draco+VP8 WebP+CESIUM_RTC under blocked PATH" _r1_case_naka713_draco_webp
        r1_r7_run_case "r1_t1_vp8l_lossless_webp" "Synthetic VP8L lossless WebP via decode_webp & decode_image_auto" _r1_case_vp8l_lossless
        r1_r7_run_case "r1_t1_cesium_rtc_ecef_enu" "CESIUM_RTC ecef_to_enu_pos/dir & glTF (x,-z,y) local ENU transform" _r1_case_cesium_rtc
        r1_r7_run_case "r1_t1_khr_mesh_quantization_and_stage3d_load_model" "KHR_mesh_quantization GLB & Stage3D.load_model(.b3dm)" _r1_case_khr_quant
    elif [[ "$tier" == "2" ]]; then
        r1_r7_run_case "r1_t2_large_nishi_data7_finite" "Large real 4.99MB nishi_data7.b3dm finite geometry & textures" _r1_case_t2_nishi_data7
        r1_r7_run_case "r1_t2_vp8l_alpha_odd_dims" "VP8L alpha channel & odd dimensions (7x5)" _r1_case_t2_vp8l_alpha
        r1_r7_run_case "r1_t2_cesium_rtc_pole_antimeridian" "CESIUM_RTC ECEF->ENU at poles & antimeridian" _r1_case_t2_pole_antimer
        r1_r7_run_case "r1_t2_corrupt_truncated_b3dm_graceful" "Truncated/corrupt .b3dm graceful failure in API & CLI" _r1_case_t2_corrupt_b3dm
        r1_r7_run_case "r1_t2_corrupt_webp_and_unsupported_ext_reject" "Corrupt WebP & unsupported glTF extension graceful rejection" _r1_case_t2_corrupt_webp_ext
    fi
    _r1_cleanup_env
}
