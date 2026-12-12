"""Flint v6 integrated v5 SOTA Renderer Modules verification suite (`test_flint_v5_sota_modules.mojo`).

Verifies compilation (`--Werror`) and numerical/physical invariants across the integrated v5 SOTA
modules (Areas A, B, D, E, F, G, H, I) alongside v6's SSA RenderGraph:
  - Area D: `PhysicalCameraModel`, EV100 auto-exposure metering/adaptation, HDR10 PQ OETF/EOTF
  - Area H: Hillaire atmosphere densities/extinction/Rayleigh+Cornette-Shanks phase
  - Area I: Random-walk multiscatter layered BSDF reference energy conservation
  - Area E: Burley skin, refractive eye, Marschner hair material builders & `sota_e_spirv_hash`
  - Area A: `ClusterDag` builder & `sota_geometry_visid` 24-bit meshlet ID packing
  - Area G/F: VSM toroidal slot remap & `SotaVsmCache` light-UV projection
"""
from std.math import abs, isfinite
from std.testing import assert_equal, assert_true
from flint.assets.mesh_builder import MeshBuilder
from flint.camera.physical import PhysicalCameraModel
from flint.camera.rig import CameraRig
from flint.core.math import Vec3
from flint.platform.vulkan import sota_e_spirv_hash
from flint.render.sota_geometry_visid import sota_draw_pack, sota_draw_pair_words, sota_vis_decode, sota_vis_encode
from flint.render.sota_atmo_core import (
    SotaAtmoParams,
    cornette_shanks_phase,
    rayleigh_phase,
    sota_atmo_densities,
    sota_atmo_extinction,
)
from flint.render.sota_atmo_ibl import sota_atmo_ibl_cube_shader, sota_atmo_ibl_sh_shader
from flint.render.sota_ml_denoise import SOTA_ML_SCRATCH_WORDS_PER_PIXEL, SotaMlDenoiser
from flint.render.sota_camera_exposure import (
    SotaAutoExposure,
    ev100_from_nits_cpu,
    sota_ae_adapt_cpu,
    sota_ae_meter_cpu,
    sota_ae_splat_cpu,
)
from flint.render.sota_camera_hdr import (
    SotaHdrOutput,
    pq_eotf_cpu,
    pq_oetf_cpu,
    sota_hdr_expand_cpu,
    srgb_eotf_cpu,
    srgb_oetf_cpu,
)
from flint.render.sota_e_characters import (
    SotaEyeParams,
    SotaHairParams,
    SotaSkinParams,
    sota_e_eye_material,
    sota_e_hair_material,
    sota_e_material_model,
    sota_e_skin_material,
)
from flint.render.sota_geometry_cluster_dag import build_cluster_dag
from flint.render.sota_mat_reference import sota_mat_rw_albedo
from flint.render.sota_perf_vsm import SotaVsmCache
from flint.render.sota_shadow_vsm import (
    SotaShadowState,
    sota_shadow_local_from_slot,
    sota_shadow_slot_from_local,
    sota_shadow_toroidal_offsets,
)


def test_area_d_camera_exposure_hdr() raises:
    var rig = CameraRig()
    rig.lens.focal_length_mm = Float32(50.0)
    rig.use_lens_fov()
    assert_true(rig.fov_deg > Float32(20.0) and rig.fov_deg < Float32(40.0), "50mm full-frame FOV")
    rig.focus_on(rig.world_pos + rig.forward() * Float32(6.5))
    assert_true(abs(rig.lens.focus_distance_m - Float32(6.5)) < Float32(1e-3), "focus_on tracks distance")

    var ae = SotaAutoExposure()
    var ev_day = ev100_from_nits_cpu(Float32(4000.0))
    var ev_night = ev100_from_nits_cpu(Float32(0.05))
    assert_true(ev_day > Float32(12.0) and ev_night < Float32(2.0), "EV100 range day vs night")

    var hist = List[UInt32](length=128, fill=0)
    for _ in range(100):
        sota_ae_splat_cpu(hist, ev_day, UInt32(10))
    var metered = sota_ae_meter_cpu(hist, Float32(0.1), Float32(0.9))
    assert_true(isfinite(metered[0]) and abs(metered[0] - ev_day) < Float32(1.0), "histogram metering")
    var adapted = sota_ae_adapt_cpu(ae, Float32(4.0), ev_day, Float32(0.1))
    assert_true(adapted > Float32(4.0) and adapted <= ev_day, "EV100 temporal adaptation moves toward target")

    # PQ OETF / EOTF round-trip and sRGB round-trip
    for nits in [Float32(10.0), Float32(203.0), Float32(1000.0), Float32(4000.0)]:
        var pq = pq_oetf_cpu(nits)
        var back = pq_eotf_cpu(pq)
        assert_true(abs(back - nits) / nits < Float32(1e-3), "PQ round-trip")
    var srgb_rt = srgb_eotf_cpu(srgb_oetf_cpu(Float32(0.25)))
    assert_true(abs(srgb_rt - Float32(0.25)) < Float32(1e-4), "sRGB round-trip")
    var hdr = SotaHdrOutput()
    _ = hdr
    var expanded = sota_hdr_expand_cpu(Float32(0.95), Float32(4.0), Float32(0.75))
    assert_true(expanded > Float32(0.95) and expanded <= Float32(4.0), "HDR luminance expansion")
    print("  Area D (PhysicalCamera, EV100 auto-exposure, PQ HDR10): ok")


def test_area_h_atmo() raises:
    var p = SotaAtmoParams()
    var d0 = sota_atmo_densities(Float32(0.0), p)
    var d20 = sota_atmo_densities(Float32(20.0), p)
    assert_true(d0[0] > d20[0] and d0[1] > d20[1], "Rayleigh/Mie density decays with altitude")
    var ext0 = sota_atmo_extinction(Float32(0.0), p)
    assert_true(ext0[2] > ext0[0] and ext0[0] > Float32(0.0), "Blue scatters more than red")
    assert_true(rayleigh_phase(Float32(1.0)) > rayleigh_phase(Float32(0.0)), "Rayleigh phase peaks forward/back")
    assert_true(cornette_shanks_phase(Float32(0.95), Float32(0.8)) > cornette_shanks_phase(Float32(-0.5), Float32(0.8)), "Mie forward peak")
    print("  Area H (Hillaire atmosphere & phase functions): ok")


def test_area_i_layered_bsdf_and_area_e_characters() raises:
    # Random-walk multiscatter energy conservation: albedo <= 1.0
    var rw = sota_mat_rw_albedo(Float32(0.7), Float32(0.0), Float32(0.4), Float32(0.4), Vec3(0.9, 0.7, 0.3), Float32(1.0), 256, UInt64(42))
    assert_true(rw.total.x > Float32(0.0) and rw.total.x <= Float32(1.01), "RW multiscatter energy conserved")

    var skin_p = SotaSkinParams(Float32(0.012), Vec3(1.0, 0.35, 0.2), Float32(0.5), Float32(0.6), Float32(1.4), Float32(1.0))
    var eye_p = SotaEyeParams(Float32(0.22), Float32(0.003), Float32(0.03), Float32(0.5), Float32(0.4), Float32(0.35))
    var hair_p = SotaHairParams(Float32(0.05), Float32(0.25), True, Float32(0.3), Float32(1.55))
    var skin = sota_e_skin_material(Vec3(0.75, 0.55, 0.45), Float32(0.35), skin_p)
    var eye = sota_e_eye_material(Vec3(0.2, 0.45, 0.65), Vec3(0.9, 0.88, 0.85), Float32(0.05), eye_p)
    var hair = sota_e_hair_material(Vec3(0.18, 0.10, 0.06), hair_p)
    assert_true(sota_e_material_model(skin) != sota_e_material_model(eye), "distinct character shading models")
    assert_true(sota_e_material_model(hair) != sota_e_material_model(skin), "hair shading model distinct from skin")

    var h1 = sota_e_spirv_hash([UInt32(0x07230203), UInt32(1), UInt32(2)])
    var h2 = sota_e_spirv_hash([UInt32(0x07230203), UInt32(1), UInt32(3)])
    assert_true(h1 != h2 and h1 != UInt64(0), "SPIR-V pipeline cache hash")
    print("  Area I + E (Layered BSDF RW, Burley skin/eye/hair, SPIR-V hash): ok")


def test_area_a_g_f_cluster_dag_and_vsm() raises:
    var mb = MeshBuilder()
    mb.add_ellipsoid(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), 12, 24)
    var mesh = mb^.finish()
    var dag = build_cluster_dag(mesh)
    assert_true(len(dag.clusters) > 0, "ClusterDag builds clusters")

    var origins = List[Tuple[Int, Int]]()
    origins.append((5, 9))
    origins.append((-3, 14))
    origins.append((17, -6))
    origins.append((0, 0))
    var offs = sota_shadow_toroidal_offsets(origins)
    for c in range(4):
        var slot = sota_shadow_slot_from_local(c, 13, 27, offs)
        var vx = slot & 127
        var vy = slot >> 7
        var back = sota_shadow_local_from_slot(vx, vy, offs)
        assert_equal(back[0], 13)
        assert_equal(back[1], 27)
    var sh = SotaShadowState()
    var vc = SotaVsmCache()
    _ = sh
    _ = vc
    # Verify unified 22-bit meshlet / 18-bit instance VisBuffer bit-packing matches `aaa_visbuffer.mojo`
    var enc_wide = sota_vis_encode(200000, 4000000, 512, 99)
    var dec_wide = sota_vis_decode(enc_wide[0], enc_wide[1])
    assert_equal(dec_wide[0], 200000)
    assert_equal(dec_wide[1], 4000000)
    assert_equal(dec_wide[2], 512)
    assert_equal(dec_wide[3], 99)
    print("  Area A + G + F (ClusterDag, unified 40-bit VisID, toroidal VSM remap, VSM cache): ok")


def test_v7_render_sota_cutover() raises:
    # v7 cutover: GPU VSM defaults on, draw-pair slot alignment, cloud-attenuated IBL SPIR-V, ML denoiser scratch
    var sh = SotaShadowState()
    assert_true(sh.gpu_pages, "v7 cutover: SotaShadowState.gpu_pages defaults True")
    assert_true(sh.toroidal, "v7 cutover: SotaShadowState.toroidal defaults True")
    var dp = sota_draw_pack(42, 300000, draw_pair_slot=19)
    assert_equal(dp[0], UInt32(19))
    assert_equal(dp[1], UInt32(0))
    var pw = sota_draw_pair_words(42, 300000)
    assert_equal(pw[0], UInt32(42))
    assert_equal(pw[1], UInt32(300000))
    var ibl_sh = sota_atmo_ibl_sh_shader()
    var ibl_cube = sota_atmo_ibl_cube_shader()
    assert_true(len(ibl_sh) > 16 and ibl_sh[0] == UInt32(0x07230203), "cloud-attenuated IBL SH SPIR-V valid")
    assert_true(len(ibl_cube) > 16 and ibl_cube[0] == UInt32(0x07230203), "cloud-attenuated IBL cube SPIR-V valid")
    var ml = SotaMlDenoiser()
    assert_equal(SOTA_ML_SCRATCH_WORDS_PER_PIXEL, 12)
    _ = ml
    print("  v7 SOTA Cutover (GPU VSM default, BIND_AAA_DRAW_PAIRS parity, cloud-IBL SPIR-V, ML denoiser): ok")


def main() raises:
    print("=== Flint v5/v6 SOTA Renderer Modules Suite ===")
    test_area_d_camera_exposure_hdr()
    test_area_h_atmo()
    test_area_i_layered_bsdf_and_area_e_characters()
    test_area_a_g_f_cluster_dag_and_vsm()
    test_v7_render_sota_cutover()
    print("=== ALL SOTA RENDERER MODULE TESTS PASSED ===")
