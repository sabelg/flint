#!/usr/bin/env bash
# Tier 1 & Tier 2 E2E tests for R4: flint sketch --web-hosted Shader, Spline & Lookdev Parity.

_R4_SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_R4_HARNESS_SRC="${_R4_SUITE_DIR}/harness_r4_web.mojo"
_R4_HARNESS_BIN="${ROOT}/build/e2e_opaque_r1_r7/harness_r4_web"
_R4_TMPD=""
_R4_PARITY_READY=0
_R4_HARNESS_BUILT=0

_r4_ensure_env() {
    if [[ -z "${_R4_TMPD}" ]]; then
        _R4_TMPD="$(r1_r7_make_tmpdir)" || return 1
    fi
    return 0
}

_r4_ensure_harness() {
    _r4_ensure_env || return 1
    if [[ "${_R4_HARNESS_BUILT}" -eq 0 ]]; then
        r1_r7_build_mojo "${_R4_HARNESS_SRC}" "harness_r4_web" || return 1
        _R4_HARNESS_BUILT=1
    fi
    return 0
}

_r4_cleanup_env() {
    if [[ -n "${_R4_TMPD:-}" && -d "${_R4_TMPD}" ]]; then
        rm -rf "${_R4_TMPD}"
    fi
    _R4_TMPD=""
    _R4_PARITY_READY=0
}

_r4_export_parity_html() {
    local html_out="$1"
    if [[ "${_R4_PARITY_READY:-0}" -eq 1 && -s "$html_out" ]]; then
        return 0
    fi
    local base_name assets_name out_dir stage_dir staged_html
    base_name="$(basename "$html_out")"
    assets_name="${base_name%.html}.assets"
    out_dir="$(dirname "$html_out")"
    stage_dir="${out_dir}/_parity_stage.$$"
    staged_html="${stage_dir}/${base_name}"
    rm -rf "$stage_dir"
    mkdir -p "$stage_dir" || return 1
    bash "${ROOT}/tools/flint.sh" sketch "${_R4_SUITE_DIR}/sketch_r4_r6_parity.mojo" \
        --web-hosted --out "$staged_html" || { rm -rf "$stage_dir"; return 1; }
    [[ -s "$staged_html" ]] || { rm -rf "$stage_dir"; return 1; }
    rm -rf "${out_dir}/${assets_name}"
    if [[ -d "${stage_dir}/${assets_name}" ]]; then
        mv -f "${stage_dir}/${assets_name}" "${out_dir}/${assets_name}" || { rm -rf "$stage_dir"; return 1; }
    fi
    mv -f "$staged_html" "$html_out" || { rm -rf "$stage_dir"; return 1; }
    rm -rf "$stage_dir"
    _R4_PARITY_READY=1
    return 0
}

_r4_check_meta_json() {
    local html_path="$1"
    python3 - "$html_path" <<'PY'
import json
import re
import sys

html = open(sys.argv[1], "r", encoding="utf-8").read()
m = re.search(r'<script\b[^>]*id=["\']flint-meta["\'][^>]*>(.*?)</script>', html, re.S)
assert m, "missing <script id='flint-meta'> in web-hosted HTML"
meta = json.loads(m.group(1))

custom_shaders = meta.get("custom_shaders") or []
assert len(custom_shaders) >= 2, f"expected >=2 custom_shaders, got {len(custom_shaders)}"
for cs in custom_shaders:
    assert cs.get("wgsl"), f"missing wgsl on custom_shader {cs.get('name')}"
    assert cs.get("glsl_es300"), f"missing glsl_es300 on custom_shader {cs.get('name')}"

image_effects = meta.get("image_effects") or []
assert len(image_effects) >= 1, f"expected >=1 image_effects in .meta.json, got {image_effects}"

cam_spline = meta.get("camera_spline")
assert cam_spline and len(cam_spline.get("keyframes", [])) >= 2, f"missing camera_spline in .meta.json: {cam_spline}"

lookdev = meta.get("lookdev") or {}
assert (lookdev.get("water") or {}).get("enabled") is True, f"lookdev.water not enabled: {lookdev.get('water')}"
assert (lookdev.get("bloom") or {}).get("enabled") is True, f"lookdev.bloom not enabled: {lookdev.get('bloom')}"
downgrades = meta.get("downgrades") or []
bad_dg = [d.get("feature") for d in downgrades if d.get("feature") in ("water", "bloom")]
assert not bad_dg, f"unexpected approximated downgrades for water/bloom: {downgrades}"
print("[r4] .meta.json verified:", len(custom_shaders), "shaders,", len(image_effects), "effects, spline kfs=", len(cam_spline.get("keyframes", [])))
PY
}

_r4_t1_surface_wpo() {
    _r4_ensure_harness || return 1
    "$_R4_HARNESS_BIN" t1_surface_wpo
}

_r4_t1_image_effect() {
    _r4_ensure_harness || return 1
    "$_R4_HARNESS_BIN" t1_image_effect
}

_r4_t1_spline_and_meta() {
    _r4_ensure_harness || return 1
    "$_R4_HARNESS_BIN" t1_spline_stage || return 1
    _r4_export_parity_html "${_R4_TMPD}/parity.html" || return 1
    _r4_check_meta_json "${_R4_TMPD}/parity.html"
}

_r4_t1_node_js_check() {
    _r4_ensure_env || return 1
    _r4_export_parity_html "${_R4_TMPD}/parity.html" || return 1
    node --check "${ROOT}/tools/sketch_webgpu.js" || return 1
    python3 - "${_R4_TMPD}/parity.html" "${_R4_TMPD}/inline_check.mjs" <<'PY' || return 1
import re
import sys

html = open(sys.argv[1], "r", encoding="utf-8").read()
scripts = re.findall(r'<script(?![^>]*\btype=["\']application/json["\'])(?![^>]*\bid=["\'](?:take|flint-meta|flint-tweaks|flint-wasm|flint-behavior)["\'])[^>]*>(.*?)</script>', html, re.S)
assert scripts, "no executable inline <script> blocks found in exported HTML"
with open(sys.argv[2], "w", encoding="utf-8") as out:
    for idx, block in enumerate(scripts):
        out.write(f"// --- script block {idx} ---\n{block}\n")
PY
    node --check "${_R4_TMPD}/inline_check.mjs"
}

_r4_t1_chrome_dual_backend() {
    _r4_ensure_env || return 1
    _r4_export_parity_html "${_R4_TMPD}/parity.html" || return 1
    python3 "${PY_VERIFY}" chrome-check "${_R4_TMPD}/parity.html" \
        --backend auto --screenshot "${_R4_TMPD}/chrome_auto.png" --wait-ms 1500 --check-spline || return 1
    python3 "${PY_VERIFY}" png-check "${_R4_TMPD}/chrome_auto.png" --min-nonblack-frac 0.05 --min-std 2.0 || return 1

    python3 "${PY_VERIFY}" chrome-check "${_R4_TMPD}/parity.html" \
        --backend webgl2 --screenshot "${_R4_TMPD}/chrome_webgl2.png" --wait-ms 1500 --check-spline || return 1
    python3 "${PY_VERIFY}" png-check "${_R4_TMPD}/chrome_webgl2.png" --min-nonblack-frac 0.05 --min-std 2.0
}

_r4_t2_multi_shader_and_meta() {
    _r4_ensure_harness || return 1
    "$_R4_HARNESS_BIN" t2_multi_shader || return 1
    _r4_export_parity_html "${_R4_TMPD}/parity.html" || return 1
    _r4_check_meta_json "${_R4_TMPD}/parity.html"
}

_r4_t2_spline_bounds() {
    _r4_ensure_harness || return 1
    "$_R4_HARNESS_BIN" t2_spline_bounds
}

_r4_t2_water_bloom_extremes() {
    _r4_ensure_harness || return 1
    "$_R4_HARNESS_BIN" t2_water_bloom_extremes
}

_r4_t2_cli_invalid() {
    _r4_ensure_env || return 1
    if bash "${ROOT}/tools/flint.sh" sketch "${_R4_TMPD}/nonexistent_r4_sketch.mojo" --web-hosted --out "${_R4_TMPD}/bad.html" >/dev/null 2>&1; then
        echo "[tier_r4_web] Expected non-zero exit for missing sketch file" >&2
        return 1
    fi
    if bash "${ROOT}/tools/flint.sh" sketch "${_R4_SUITE_DIR}/sketch_r4_r6_parity.mojo" --web-live --shots >/dev/null 2>&1; then
        echo "[tier_r4_web] Expected non-zero exit for conflicting flags --web-live --shots" >&2
        return 1
    fi
    return 0
}

_r4_t2_image_effect_nonvulkan() {
    _r4_ensure_harness || return 1
    "$_R4_HARNESS_BIN" t2_image_effect_nonvulkan
}

_r4_t2_detail_slot_vs_emissive() {
    _r4_ensure_env || return 1
    local sk_src="${_R4_TMPD}/sketch_r4_detail_probe.mojo"
    local out_html="${_R4_TMPD}/detail_probe.html"
    cat >"$sk_src" <<'MOJO'
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.render.shader_dsl import ShaderDsl
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.sketch import Stage3D, StageMaterial


def _detail_probe_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var out_col = dsl.var_vec3(dsl.vec3_const(1.0, 0.0, 0.0))
    dsl.if_then(inp.has_detail_tex)
    var s = inp.sample_slot_grad(inp.detail_tex, inp.uv)
    out_col.set(dsl.vec3(s.x(), s.y(), s.z()))
    dsl.end_if()
    return SurfaceShaderOutputs(
        base_color=out_col.get(),
        roughness=dsl.f32(0.5),
        emissive=out_col.get(),
    )


def main():
    var stage = Stage3D("R4 Detail Probe", mood="void_gallery")
    var px_blue = List[UInt32](length=16, fill=UInt32(0xFF0000FF))
    var px_green = List[UInt32](length=16, fill=UInt32(0xFF00FF00))
    var det_slot = stage.upload_procedural_texture(px_blue, 4, 4, 0, srgb=False)
    var emi_slot = stage.upload_procedural_texture(px_green, 4, 4, 0, srgb=False)

    var sh = SurfaceShader("r4_detail_probe", _detail_probe_eval)
    var mat_det = StageMaterial.surface_shader(sh)
    mat_det.asset.set_detail_normal_slot(det_slot)

    var mat_emi = StageMaterial.surface_shader(sh)
    mat_emi.asset.set_emissive_slot(emi_slot)

    _ = stage.add(box(1.5, 1.5, 1.5), mat_det, pos=Vec3(-1.4, 0.0, 0.0), name="detail_only")
    _ = stage.add(box(1.5, 1.5, 1.5), mat_emi, pos=Vec3(1.4, 0.0, 0.0), name="emissive_only")
    stage.water_plane(y=-3.0, wave_scale=0.3, foam=0.1)
    _ = stage.set_bloom(Float32(0.5), threshold=Float32(1.0))
    stage.set_camera(Vec3(0.0, 0.2, 4.8), Vec3(0.0, 0.0, 0.0), fov_deg=50.0)
    stage.run()
MOJO
    bash "${ROOT}/tools/flint.sh" sketch "$sk_src" --web-hosted --out "$out_html" || return 1
    [[ -s "$out_html" ]] || return 1
    python3 - "$out_html" <<'PY' || return 1
import json
import re
import sys

html = open(sys.argv[1], "r", encoding="utf-8").read()
m = re.search(r'<script\b[^>]*id=["\']flint-meta["\'][^>]*>(.*?)</script>', html, re.S)
assert m, "missing flint-meta"
meta = json.loads(m.group(1))
downgrades = meta.get("downgrades") or []
bad_dg = [d.get("feature") for d in downgrades if d.get("feature") in ("water", "bloom")]
assert not bad_dg, f"unexpected downgrades for water/bloom: {downgrades}"
ddm = meta.get("draw_detail_maps")
assert isinstance(ddm, list) and len(ddm) >= 2, f"expected draw_detail_maps >= 2, got {ddm}"
# detail_only (draw 0) has non-zero detail map; emissive_only (draw 1) and water (draw 2) have 0
assert ddm[0] > 0, f"expected detail_only draw_detail_maps[0] > 0, got {ddm}"
assert ddm[1] == 0, f"expected emissive_only draw_detail_maps[1] == 0, got {ddm}"
print("[r4] detail_slot_vs_emissive meta verified: draw_detail_maps=", ddm)
PY
    python3 "${PY_VERIFY}" chrome-check "$out_html" \
        --backend webgl2 --screenshot "${_R4_TMPD}/detail_probe_gl2.png" --wait-ms 1500 || return 1
    python3 - "${_R4_TMPD}/detail_probe_gl2.png" <<'PY' || return 1
import struct
import sys
import zlib

def read_png_rgb(path):
    raw = open(path, "rb").read()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    off = 8
    w = h = 0
    idat = bytearray()
    while off + 8 <= len(raw):
        ln = struct.unpack(">I", raw[off:off+4])[0]
        tag = raw[off+4:off+8]
        pay = raw[off+8:off+8+ln]
        off += 12 + ln
        if tag == b"IHDR":
            w, h = struct.unpack(">II", pay[:8])
        elif tag == b"IDAT":
            idat.extend(pay)
        elif tag == b"IEND":
            break
    data = zlib.decompress(bytes(idat))
    bpp = 4 if len(data) == h * (1 + w * 4) else 3
    stride = 1 + w * bpp
    rows = []
    prev = bytearray(w * bpp)
    for y in range(h):
        ft = data[y * stride]
        row = bytearray(data[y * stride + 1:(y + 1) * stride])
        if ft == 1:
            for i in range(bpp, len(row)):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ft == 2:
            for i in range(len(row)):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ft == 3:
            for i in range(len(row)):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ft == 4:
            for i in range(len(row)):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        rows.append(row)
        prev = row
    return w, h, bpp, rows

w, h, bpp, rows = read_png_rgb(sys.argv[1])
def avg_box(x0, x1, y0, y1):
    rs = gs = bs = n = 0
    for y in range(y0, y1):
        row = rows[y]
        for x in range(x0, x1):
            rs += row[x * bpp + 0]
            gs += row[x * bpp + 1]
            bs += row[x * bpp + 2]
            n += 1
    return rs / n, gs / n, bs / n

l_r, l_g, l_b = avg_box(int(w * 0.28), int(w * 0.36), int(h * 0.45), int(h * 0.55))
r_r, r_g, r_b = avg_box(int(w * 0.64), int(w * 0.72), int(h * 0.45), int(h * 0.55))
print(f"[r4] detail_probe pixels: left(emissive_only)=({l_r:.1f},{l_g:.1f},{l_b:.1f}) right(detail_only)=({r_r:.1f},{r_g:.1f},{r_b:.1f})")
assert l_r > l_g + 30 and l_r > l_b + 30, f"emissive_only box (left, +X in world_up_cross_forward) must be red, got ({l_r:.1f},{l_g:.1f},{l_b:.1f})"
assert r_b > r_r + 30 and r_b > r_g + 30, f"detail_only box (right, -X in world_up_cross_forward) must be blue, got ({r_r:.1f},{r_g:.1f},{r_b:.1f})"
PY
}

run_tier_r4_tests() {
    local tier="$1"
    if [[ "$tier" == "1" ]]; then
        r1_r7_run_case "R4-T1-01" "SurfaceShader with WPO transpiles to valid WGSL & GLSL ES 3.00" \
            _r4_t1_surface_wpo
        r1_r7_run_case "R4-T1-02" "ImageEffectFn -> ShaderIrGraph -> valid WGSL & GLSL ES 3.00" \
            _r4_t1_image_effect
        r1_r7_run_case "R4-T1-03" "DroneSplinePath + Stage3D.set_camera_spline + --web-hosted .meta.json" \
            _r4_t1_spline_and_meta
        r1_r7_run_case "R4-T1-04" "flint sketch --web-hosted JS syntax check (node --check)" \
            _r4_t1_node_js_check
        r1_r7_run_case "R4-T1-05" "Headless Chrome CDP render (auto & webgl2) + spline progression" \
            _r4_t1_chrome_dual_backend
    elif [[ "$tier" == "2" ]]; then
        r1_r7_run_case "R4-T2-01" "Multiple distinct customShaderId materials in one scene & .meta.json" \
            _r4_t2_multi_shader_and_meta
        r1_r7_run_case "R4-T2-02" "set_camera_spline boundaries (duration_s=0, 1 keyframe, loop=False, empty)" \
            _r4_t2_spline_bounds
        r1_r7_run_case "R4-T2-03" "Water & bloom lookdev extremes (intensity=0 vs high bloom)" \
            _r4_t2_water_bloom_extremes
        r1_r7_run_case "R4-T2-04" "flint sketch --web-hosted negative CLI (missing file & conflicting flags)" \
            _r4_t2_cli_invalid
        r1_r7_run_case "R4-T2-05" "Stage3D.add_image_effect graceful handling on Tier-0 non-Vulkan" \
            _r4_t2_image_effect_nonvulkan
        r1_r7_run_case "R4-T2-06" "detail_normal_slot vs emissive_slot web export & Chrome WebGL2 parity" \
            _r4_t2_detail_slot_vs_emissive
    else
        echo "[tier_r4_web] Unknown tier: $tier" >&2
        _r4_cleanup_env
        return 1
    fi
    _r4_cleanup_env
}
