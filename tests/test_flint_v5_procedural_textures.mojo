"""Flint v5 Milestone 3 Test Suite: `flint.procedural.textures`, `TexCanvas`, PBR baking, bindless budget & `mat_*` presets."""
from std.collections import List
from std.ffi import external_call
from std.math import abs, isfinite
from std.testing import assert_equal, assert_false, assert_true
from flint.assets.image import decode_png
from flint.assets.model import NativeMesh
from flint.core.detmath import infinity, quiet_nan
from flint.core.math import Vec2, Vec3
from flint.platform.os import env_flag, read_bytes, remove_file
from flint.platform.vulkan import VulkanImage
from flint.render.aaa_visbuffer import AAA_MAX_BINDLESS
from flint.procedural import (
    TEX_KIND_ALBEDO,
    TEX_KIND_NORMAL,
    TEX_KIND_ORM,
    BakedPbrMaps,
    TexCanvas,
    bake_pbr_maps,
    box,
    cylinder,
    displace,
    height_to_normal,
    icosahedron,
    lathe,
    mat_clay,
    mat_clearcoat,
    mat_emissive,
    mat_glass,
    mat_iridescent,
    mat_pbr,
    mat_subsurface,
    mat_toon,
    recompute_normals,
    ridged,
    simplex2d,
    sphere,
    torus,
    torus_knot,
)
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD, ScalableRenderer
from flint.sketch import (
    STAGE_MAT_CEL,
    STAGE_MAT_GLASS,
    STAGE_MAT_PBR,
    Stage3D,
    StageMaterial,
)


def _count_distinct(pixels: List[UInt32], cap: Int = 32) -> Int:
    var seen = List[UInt32](capacity=cap)
    for i in range(len(pixels)):
        var p = pixels[i]
        var found = False
        for j in range(len(seen)):
            if seen[j] == p:
                found = True
                break
        if not found:
            seen.append(p)
            if len(seen) >= cap:
                return len(seen)
    return len(seen)


def _pixels_equal(a: List[UInt32], b: List[UInt32]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _stone_disp(pos: Vec3, nrm: Vec3) -> Vec3:
    return pos + nrm * ((ridged(pos.x * Float32(2.4), pos.z * Float32(2.4) + pos.y, octaves=3) - Float32(0.45)) * Float32(0.12))


def _leaf_disp(pos: Vec3, nrm: Vec3) -> Vec3:
    return pos + nrm * (simplex2d(pos.x * Float32(3.1) + pos.y, pos.z * Float32(3.1) - pos.y) * Float32(0.11))


def test_texcanvas_noise_and_patterns_determinism() raises:
    # Dimension clamping & non-PoT
    var c0 = TexCanvas(0, 0)
    assert_true(c0.width >= 1 and c0.height >= 1)
    assert_equal(len(c0.pixels), c0.width * c0.height)

    var cneg = TexCanvas(-8, -16)
    assert_true(cneg.width >= 1 and cneg.height >= 1)
    cneg.checker(4)

    var c1 = TexCanvas(1, 1)
    assert_equal(c1.width, 1)
    assert_equal(c1.height, 1)
    c1.simplex2d(scale=4.0, seed=7)
    c1.voronoi(scale=4.0, seed=7)
    c1.gradient(0xFF000000, 0xFFFFFFFF)

    var cnpot = TexCanvas(127, 65)
    assert_equal(cnpot.width, 127)
    assert_equal(cnpot.height, 65)
    assert_equal(len(cnpot.pixels), 127 * 65)
    assert_equal(len(cnpot.heights), 127 * 65)

    # All 11 generators & determinism
    var chk1 = TexCanvas(128, 128)
    chk1.checker(16)
    var chk2 = TexCanvas(128, 128)
    chk2.checker(16)
    assert_true(_pixels_equal(chk1.pixels, chk2.pixels), "checker must be deterministic")
    assert_true(_count_distinct(chk1.pixels) >= 2)

    var brk = TexCanvas(128, 128)
    brk.brick(rows=6, cols=4, mortar=0.08)
    var brk2 = TexCanvas(128, 128)
    brk2.brick(rows=6, cols=4, mortar=0.08)
    assert_true(_pixels_equal(brk.pixels, brk2.pixels), "brick must be deterministic")

    var wood = TexCanvas(128, 128)
    wood.wood_grain(scale=6.0, rings=14.0, seed=11)
    var wood_frac = TexCanvas(128, 128)
    wood_frac.wood_grain(Float32(6.0), Float32(0.35), 42)
    var marb = TexCanvas(128, 128)
    marb.marble(scale=5.0, octaves=4, seed=29)
    var grad_u = TexCanvas(128, 128)
    grad_u.gradient(0xFF182848, 0xFF4B6CB7, True)
    var grad_v = TexCanvas(128, 128)
    grad_v.gradient(Vec3(0.45, 0.45, 0.45), Vec3(0.55, 0.55, 0.55), vertical=False)
    var s2 = TexCanvas(128, 128)
    s2.simplex2d(scale=4.0, seed=7)
    var s3 = TexCanvas(128, 128)
    s3.simplex3d()
    var fbm_c = TexCanvas(128, 128)
    fbm_c.fbm(Float32(4.0), 4, Float32(0.5), Float32(2.0), 77)
    var rdg = TexCanvas(128, 128)
    rdg.ridged(Float32(4.0), 4, 55)
    var vor = TexCanvas(128, 128)
    vor.voronoi(Float32(6.0), 33)
    var wor = TexCanvas(128, 128)
    wor.worley()

    assert_true(_count_distinct(brk.pixels) >= 2)
    assert_true(_count_distinct(wood.pixels) >= 8)
    assert_true(_count_distinct(wood_frac.pixels) >= 8)
    assert_true(_count_distinct(marb.pixels) >= 8)
    assert_true(_count_distinct(grad_u.pixels) >= 8)
    assert_true(_count_distinct(grad_v.pixels) >= 8)
    assert_true(_count_distinct(s2.pixels) >= 8)
    assert_true(_count_distinct(s3.pixels) >= 8)
    assert_true(_count_distinct(fbm_c.pixels) >= 8)
    assert_true(_count_distinct(rdg.pixels) >= 8)
    assert_true(_count_distinct(vor.pixels) >= 8)
    assert_true(_count_distinct(wor.pixels) >= 8)

    assert_false(_pixels_equal(chk1.pixels, brk.pixels))
    assert_false(_pixels_equal(wood.pixels, marb.pixels))
    assert_false(_pixels_equal(fbm_c.pixels, vor.pixels))
    assert_false(_pixels_equal(vor.pixels, wor.pixels))

    # Alpha 0xFF and blend
    for i in range(0, len(fbm_c.pixels), 64):
        assert_equal((fbm_c.pixels[i] >> UInt32(24)) & UInt32(0xFF), UInt32(0xFF))
    var blend_test = brk.copy()
    blend_test.fbm(scale=5.0, seed=23, blend=0.0)
    assert_true(_pixels_equal(blend_test.pixels, brk.pixels), "blend=0 must preserve canvas")
    blend_test.fbm(scale=5.0, seed=23, blend=0.35)
    assert_false(_pixels_equal(blend_test.pixels, brk.pixels), "blend=0.35 must modify canvas")


def test_texcanvas_2d_drawing_and_blur() raises:
    var canvas = TexCanvas(64, 64)
    var bg = canvas.pixels[0]
    canvas.fill_rect(8, 8, 20, 20, 0xFFFF2020)
    canvas.fill_circle(44, 44, 12, 0xFF20FF20)
    canvas.stroke_line(4, 60, 60, 4, 0xFF2020FF, width=2)
    canvas.stroke_line(0, 10, 63, 10, color=0xFFE0E0E0, thickness=1)

    assert_equal(canvas.pixels[18 * 64 + 18], UInt32(0xFFFF2020))
    assert_equal(canvas.pixels[44 * 64 + 44], UInt32(0xFF20FF20))
    assert_equal(canvas.pixels[32 * 64 + 32], UInt32(0xFF2020FF))
    assert_equal(canvas.pixels[10 * 64 + 50], UInt32(0xFFE0E0E0))
    assert_true(canvas.pixels[0] == bg)

    # OOB & degenerate guards
    canvas.fill_rect(-100, -100, 50, 50, 0xFFFFFFFF)
    canvas.fill_rect(50, 50, -10, -10, 0xFFFFFFFF)
    canvas.fill_circle(-10, -10, -5, 0xFFFFFFFF)
    canvas.fill_circle(500, 500, 12, 0xFFFFFFFF)
    canvas.stroke_line(-20, 12, 100, 12, 0xFF00FFFF, width=0)
    assert_equal(len(canvas.pixels), 64 * 64)

    var before_blur = canvas.pixels.copy()
    canvas.blur(radius=0)
    assert_true(_pixels_equal(before_blur, canvas.pixels), "blur(0) must be no-op")
    canvas.blur(radius=-5)
    assert_true(_pixels_equal(before_blur, canvas.pixels), "blur(-5) must be no-op")
    canvas.blur(radius=2)
    assert_false(_pixels_equal(before_blur, canvas.pixels), "blur(2) must soften sharp edges")
    canvas.blur(radius=256)
    assert_equal(len(canvas.pixels), 64 * 64)


def test_height_to_normal_and_bake_pbr_maps() raises:
    var h = TexCanvas(128, 128)
    h.brick()
    assert_equal(h.map_kind, TEX_KIND_ALBEDO)

    var nrm_free = height_to_normal(h, strength=2.0)
    var nrm_meth = h.height_to_normal(strength=2.0)
    assert_equal(nrm_free.map_kind, TEX_KIND_NORMAL)
    assert_equal(nrm_meth.map_kind, TEX_KIND_NORMAL)
    assert_true(_pixels_equal(nrm_free.pixels, nrm_meth.pixels))
    assert_equal(nrm_free.width, 128)
    assert_equal(nrm_free.height, 128)

    var z_sum = Int64(0)
    var x_dev = 0
    for i in range(len(nrm_free.pixels)):
        var p = nrm_free.pixels[i]
        var r = Int((p >> UInt32(16)) & UInt32(0xFF))
        var b = Int(p & UInt32(0xFF))
        z_sum += Int64(b)
        if abs(r - 128) > 4:
            x_dev += 1
    assert_true(Float64(z_sum) / Float64(len(nrm_free.pixels)) > 128.0)
    assert_true(x_dev > 100, "brick edges should produce tangent X/Y slopes")

    var n_flat = height_to_normal(h, strength=0.0)
    var n_neg = height_to_normal(h, strength=-4.0)
    assert_equal(n_flat.pixels[0], UInt32(0xFF8080FF))
    assert_equal(n_neg.pixels[0], UInt32(0xFF8080FF))

    var n_1x1 = height_to_normal(TexCanvas(1, 1), strength=1000.0)
    assert_equal(n_1x1.width, 1)

    var baked: BakedPbrMaps = bake_pbr_maps(h, strength=2.0)
    assert_equal(baked.normal.map_kind, TEX_KIND_NORMAL)
    assert_equal(baked.roughness.map_kind, TEX_KIND_ORM)
    assert_equal(baked.orm.map_kind, TEX_KIND_ORM)
    assert_true(_count_distinct(baked.roughness.pixels) >= 2)
    # Default metallic=1.0 -> B channel == 255
    assert_equal(baked.orm.pixels[0] & UInt32(0xFF), UInt32(255))

    var orm_meth = h.bake_pbr_maps(roughness_base=0.58, roughness_range=0.22, metallic=0.0)
    assert_equal(orm_meth.map_kind, TEX_KIND_ORM)
    assert_equal(orm_meth.pixels[0] & UInt32(0xFF), UInt32(0))


def test_bindless_gpu_upload_budget_and_invalidation() raises:
    # Tier-0 fallback returns -1 cleanly
    var t0 = ScalableRenderer(tier=RENDER_TIER_0_HEADLESS_SIMD, width=64, height=64)
    var tex = TexCanvas(64, 64)
    tex.checker(8)
    assert_equal(tex.upload(t0), -1)
    assert_equal(tex.upload_albedo(t0), -1)
    assert_equal(tex.upload_normal(t0), -1)
    assert_equal(tex.upload_orm(t0), -1)

    # Vulkan Stage3D upload caching, mutation invalidation, and cross-stage isolation
    var stage_a = Stage3D("Tex Budget A", width=160, height=120, headless=True)
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage_a.uses_vulkan(), "FLINT_REQUIRE_GPU=1 expects Vulkan")

    var nrm = tex.height_to_normal(strength=2.0)
    var baked = bake_pbr_maps(tex, strength=2.0)
    var s1 = tex.upload(stage_a)
    var s2 = tex.upload(stage_a)
    var s_nrm = nrm.upload(stage_a)
    var s_baked_nrm = baked.upload_normal(stage_a)
    var s_baked_orm = baked.upload_orm(stage_a)

    if stage_a.uses_vulkan():
        assert_true(s1 >= 0 and s1 <= 254)
        assert_equal(s1, s2, "repeated upload of unchanged TexCanvas must return cached slot")
        assert_true(s_nrm >= 0 and s_nrm <= 254 and s_nrm != s1)
        assert_true(s_baked_nrm >= 0 and s_baked_nrm <= 254)
        assert_true(s_baked_orm >= 0 and s_baked_orm <= 254)

        # Mutating canvas must invalidate cache & allocate new distinct slot
        tex.fill_rect(4, 4, 16, 16, 0xFF10E050)
        var s3 = tex.upload(stage_a)
        assert_true(s3 >= 0 and s3 <= 254 and s3 != s1, "mutated canvas must get new slot")
    else:
        assert_equal(s1, -1)
        assert_equal(s2, -1)

    # Verify 16-bit bindless slots (>= 255) work and saturate full `AAA_MAX_BINDLESS` (4096) budget
    var ren_ptr = stage_a.app.resources.get_ptr_mut[ScalableRenderer]()
    assert_true(Bool(ren_ptr))
    ref ren = ren_ptr.value()[unsafe_offset=0]
    var on_vk = ren.uses_vulkan()
    if on_vk:
        while len(ren.gpu_slot[0].bindless_images) < 255:
            ren.gpu_slot[0].bindless_images.append(VulkanImage())
            ren.gpu_slot[0]._ensure_bindless_meta(len(ren.gpu_slot[0].bindless_images) - 1)
        var c255 = TexCanvas(4, 4)
        c255.fill_rect(0, 0, 4, 4, 0xFF33AA77)
        var s255 = c255.upload(stage_a)
        assert_equal(s255, 255, "16-bit bindless table must accept slot 255")
        while len(ren.gpu_slot[0].bindless_images) < AAA_MAX_BINDLESS - 12:
            ren.gpu_slot[0].bindless_images.append(VulkanImage())
            ren.gpu_slot[0]._ensure_bindless_meta(len(ren.gpu_slot[0].bindless_images) - 1)
    var accepted = 0
    var rejected = 0
    for i in range(24):
        var c = TexCanvas(4, 4)
        var r = UInt32(((i + 1) * 41) & 0xFF)
        var g = UInt32((((i + 1) * 83) ^ ((i + 1) >> 8)) & 0xFF)
        var b = UInt32((((i + 1) * 19) + ((i + 1) // 16)) & 0xFF)
        var col = UInt32(0xFF000000) | (r << 16) | (g << 8) | b
        c.fill_rect(0, 0, 4, 4, col)
        var slot = c.upload(stage_a)
        if slot >= 0:
            assert_true(slot < AAA_MAX_BINDLESS)
            accepted += 1
        else:
            rejected += 1
    if on_vk:
        assert_equal(len(ren.gpu_slot[0].bindless_images), AAA_MAX_BINDLESS)
        assert_equal(accepted, 12)
        assert_equal(rejected, 12)
        # -1 must NEVER be cached
        var overflow = TexCanvas(4, 4)
        overflow.fill_rect(0, 0, 4, 4, 0xFF123456)
        assert_equal(overflow.upload(stage_a), -1)
    assert_true(stage_a.step(Float32(1.0 / 60.0)))
    stage_a.app.shutdown()

    # Cross-stage upload must not return stale slot from stage_a
    var stage_b = Stage3D("Tex Budget B", width=160, height=120, headless=True)
    var s_b = tex.upload(stage_b)
    if stage_b.uses_vulkan():
        assert_true(s_b >= 0 and s_b < AAA_MAX_BINDLESS)
    else:
        assert_equal(s_b, -1)
    stage_b.app.shutdown()


def test_all_eight_mat_presets_and_bounds() raises:
    var nan32 = quiet_nan()
    var inf32 = infinity()

    var alb = TexCanvas(64, 64)
    alb.checker(8)
    var nrm = alb.height_to_normal(2.0)
    var orm = alb.bake_pbr_maps()

    var m_pbr_slot = mat_pbr(Vec3(0.8, 0.5, 0.3), roughness=0.4, metallic=0.2, albedo_tex=3, normal_tex=4, rough_tex=5)
    var m_pbr_orm = mat_pbr(Vec3(0.8, 0.5, 0.3), roughness=0.4, metallic=0.2, orm_tex=6)
    var m_pbr_tex = mat_pbr(Vec3(1.0, 1.0, 1.0), roughness=0.5, metallic=0.1, albedo_tex=alb, normal_tex=nrm, rough_tex=orm)
    assert_equal(m_pbr_slot.kind, STAGE_MAT_PBR)
    assert_equal(Int(m_pbr_slot.asset.albedo_slot), 3)
    assert_equal(Int(m_pbr_slot.asset.normal_slot), 4)
    assert_equal(Int(m_pbr_slot.asset.orm_slot), 5)
    assert_equal(Int(m_pbr_orm.asset.orm_slot), 6)
    assert_equal(m_pbr_tex.pending_albedo_w, 64)
    assert_equal(m_pbr_tex.pending_normal_w, 64)
    assert_equal(m_pbr_tex.pending_orm_w, 64)

    var m_bad = mat_pbr(color=Vec3(-1.0, 5.0, nan32), roughness=-0.5, metallic=2.5, albedo_tex=300)
    assert_true(m_bad.asset.roughness >= Float32(0.04) and m_bad.asset.roughness <= Float32(1.0))
    assert_true(m_bad.asset.metallic >= Float32(0.0) and m_bad.asset.metallic <= Float32(1.0))
    assert_equal(Int(m_bad.asset.albedo_slot), 0xFFFF)

    var m_nan = mat_pbr(roughness=nan32, metallic=inf32)
    assert_true(isfinite(m_nan.asset.roughness) and isfinite(m_nan.asset.metallic))

    var m_emi = mat_emissive(Vec3(0.2, 0.9, 1.0), intensity=-5.0)
    assert_equal(m_emi.kind, STAGE_MAT_PBR)
    assert_true(m_emi.asset.emissive.x >= Float32(0.0))

    var m_emi_huge = mat_emissive(Vec3(Float32(1e20), Float32(1e20), Float32(1e20)), Float32(1e20))
    assert_true(
        isfinite(m_emi_huge.asset.emissive.x)
        and isfinite(m_emi_huge.asset.emissive.y)
        and isfinite(m_emi_huge.asset.emissive.z),
        "extreme finite emissive inputs must clamp cleanly without +Inf overflow",
    )
    assert_true(
        m_emi_huge.asset.emissive.x > Float32(0.0)
        and m_emi_huge.asset.emissive.y > Float32(0.0)
        and m_emi_huge.asset.emissive.z > Float32(0.0)
    )

    var m_glass = mat_glass(Vec3(2.0, -1.0, 0.5), roughness=0.0, ior=0.2, thickness=-1.0)
    assert_equal(m_glass.kind, STAGE_MAT_GLASS)
    assert_true(m_glass.glass_params.ior >= Float32(1.0) and m_glass.glass_params.ior <= Float32(3.0))
    assert_true(m_glass.glass_params.roughness >= Float32(0.02))

    var m_toon = mat_toon(Vec3(0.9, 0.4, 0.2), Vec3(0.2, 0.1, 0.3), Vec3(1.0, 1.0, 1.0), outline_px=-3.0)
    assert_equal(m_toon.kind, STAGE_MAT_CEL)
    assert_true(m_toon.cel_params.outline_width_px >= Float32(0.0))

    var m_sss_tex = mat_subsurface(Vec3(0.4, 0.8, 0.3), sss_color=Vec3(0.6, 0.9, 0.2), strength=5.0, albedo_tex=alb)
    assert_true(m_sss_tex.asset.subsurface_amount > Float32(0.0) and m_sss_tex.asset.subsurface_amount <= Float32(1.0))
    assert_equal(m_sss_tex.pending_albedo_w, 64)

    var m_irid = mat_iridescent(Vec3(0.2, 0.6, 0.9), roughness=-0.2, strength=2.0)
    assert_true(m_irid.asset.iridescence > Float32(0.0) and m_irid.asset.iridescence <= Float32(1.0))
    assert_true(m_irid.asset.roughness >= Float32(0.04))

    var m_cc = mat_clearcoat(Vec3(0.8, 0.1, 0.1), roughness=-0.1, clearcoat=3.0)
    assert_true(m_cc.asset.clearcoat >= Float32(0.0) and m_cc.asset.clearcoat <= Float32(1.0))
    assert_true(m_cc.asset.roughness >= Float32(0.04))

    var m_clay = mat_clay(Vec3(0.7, 0.65, 0.6), roughness=2.0)
    assert_true(m_clay.asset.roughness >= Float32(0.04) and m_clay.asset.roughness <= Float32(1.0))

    var stage = Stage3D("Test All 8 Mats", width=160, height=120, headless=True)
    var id_a = stage.register_material(m_pbr_tex)
    var m_pbr_tex_dup = mat_pbr(Vec3(1.0, 1.0, 1.0), roughness=0.5, metallic=0.1, albedo_tex=alb, normal_tex=nrm, rough_tex=orm)
    var id_b = stage.register_material(m_pbr_tex_dup)
    assert_equal(id_a, id_b, "identical deferred-texture StageMaterial should cache")

    var b_mesh = box(0.6, 0.6, 0.6, bevel=0.04)
    _ = stage.add(b_mesh, m_pbr_tex, pos=Vec3(-3.0, 0.0, 0.0))
    _ = stage.add(b_mesh, m_emi, pos=Vec3(-2.0, 0.0, 0.0))
    _ = stage.add(b_mesh, m_glass, pos=Vec3(-1.0, 0.0, 0.0))
    _ = stage.add(b_mesh, m_toon, pos=Vec3(0.0, 0.0, 0.0))
    _ = stage.add(b_mesh, m_sss_tex, pos=Vec3(1.0, 0.0, 0.0))
    _ = stage.add(b_mesh, m_irid, pos=Vec3(2.0, 0.0, 0.0))
    _ = stage.add(b_mesh, m_cc, pos=Vec3(3.0, 0.0, 0.0))
    _ = stage.add(b_mesh, m_clay, pos=Vec3(4.0, 0.0, 0.0))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    stage.app.shutdown()


def test_painted_glass_surface() raises:
    var map = TexCanvas(48, 16)
    map.fill_rect(0, 0, 16, 16, 0xFFFF0000)
    map.fill_rect(32, 0, 16, 16, 0xFF0000FF)
    var glass = mat_glass(tint=Vec3(1, 1, 1), ior=1.0, thickness=0, opacity=0,
                          emission=Vec3(2, 3, 2), surface_tex=map)
    var slot_glass = mat_glass(emission=Vec3(-1, quiet_nan(), 2), surface_tex=17)
    assert_equal(Int(slot_glass.asset.albedo_slot), 17)
    assert_equal(slot_glass.asset.emissive.x + slot_glass.asset.emissive.y, Float32(0))
    var cpu = Stage3D(width=64, height=64, headless=True, tier=0)
    var id = cpu.register_material(glass)
    assert_true(id >= 0)
    var cpu_glow = cpu.app.resources.get_ptr[ScalableRenderer]().value()[].materials[id].emissive
    assert_true(abs(cpu_glow.x - Float32(2.0 / 3.0)) < 0.001)
    assert_equal(cpu_glow.y, Float32(0))
    assert_true(abs(cpu_glow.z - cpu_glow.x) < 0.001)
    glass.glass_params.ior = 1.2
    assert_true(cpu.update_material(glass))
    assert_equal(cpu.app.resources.get_ptr[ScalableRenderer]().value()[].cpu_material_glass[id].ior, Float32(1.2))
    cpu.app.shutdown()

    glass.glass_params.ior = 1.0
    var stage = Stage3D(width=192, height=128, headless=True, mood="void_gallery")
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU requires painted glass on Vulkan")
    if stage.uses_vulkan():
        var registered = stage.register_material(glass)
        assert_true(registered >= 0)
        var pane = stage.add(box(3, 2, 0.6), glass)
        assert_true(pane >= 0)
        _ = stage.add(box(4, 3, 0.1), mat_emissive(Vec3(0, 1, 0), 0.6), pos=Vec3(0, 0, -0.4))
        stage.set_camera(Vec3(0, 0, 4), Vec3(), 45)
        _ = stage.set_bloom(0)
        var path = "/tmp/flint_painted_glass_" + String(external_call["getpid", Int32]()) + ".png"
        assert_true(stage.capture_shot(path))
        var img = decode_png(read_bytes(path))
        var red = 0
        var blue = 0
        var green = 0
        for y in range(48, 80):
            for x in range(50, 142):
                var c = img.pixels[y * img.width + x]
                var r = Int((c >> 16) & 255)
                var g = Int((c >> 8) & 255)
                var b = Int(c & 255)
                red += Int(r > b + 30 and r > g + 15)
                blue += Int(b > r + 30 and b > g + 15)
                green += Int(g > r + 15 and g > b + 15)
        assert_true(red > 100 and blue > 100, "both painted colors must emit on the same glass mesh")
        if stage.app.resources.get_ptr[ScalableRenderer]().value()[].gpu_slot[0].vk.has_ray_query:
            assert_true(green > 100, "the green object must show through unpainted glass")
        glass.asset.emissive = Vec3()
        assert_true(stage.update_material(glass))
        assert_equal(stage.register_material(glass), registered)
        assert_true(stage.capture_shot(path))
        var dimmed = decode_png(read_bytes(path))
        var brighter_before = 0
        for y in range(48, 80):
            for x in range(50, 142):
                var i = y * img.width + x
                var before = img.pixels[i]
                var after = dimmed.pixels[i]
                var red_loss = Int((before >> 16) & 255) - Int((after >> 16) & 255)
                var blue_loss = Int(before & 255) - Int(after & 255)
                brighter_before += Int(red_loss > 30 or blue_loss > 30)
        assert_true(brighter_before > 200, "editing registered glass must dim its existing painted mesh")
        if stage.app.resources.get_ptr[ScalableRenderer]().value()[].gpu_slot[0].vk.has_ray_query:
            # A single-sided card floats entirely between the pane's front and back faces.
            # A ray that incorrectly steps through the card cannot catch its back face.
            var card = NativeMesh()
            card.positions.extend([-0.36, -0.3, 0, 0.36, -0.3, 0, 0.36, 0.3, 0, -0.36, 0.3, 0])
            card.indices.extend([0, 1, 2, 0, 2, 3])
            _ = stage.add(card, mat_emissive(Vec3(1, 0, 0), 1.2))
            assert_true(stage.capture_shot(path))
            var embedded = decode_png(read_bytes(path))
            var seen = 0
            for y in range(57, 71):
                for x in range(88, 104):
                    var i = y * img.width + x
                    var c = embedded.pixels[i]
                    var prev = dimmed.pixels[i]
                    var r = Int((c >> 16) & 255)
                    var g = Int((c >> 8) & 255)
                    seen += Int(r > g + 40 and r > Int((prev >> 16) & 255) + 40)
            assert_true(seen > 100, "an opaque inclusion must appear ahead of the glass exit and the backing object")
        _ = remove_file(path)
    stage.app.shutdown()


def test_phase3_showcase_gpu_render_and_visual_diff() raises:
    var stage = Stage3D("Test P3 Showcase", width=320, height=180, mood="overcast_studio", headless=True)
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU=1 requires Vulkan")

    var wall_c = TexCanvas(128, 128)
    wall_c.checker(16)
    var wood_c = TexCanvas(128, 128)
    wood_c.wood_grain(scale=7.0, rings=14.0, seed=11)
    var wood_b = bake_pbr_maps(wood_c, strength=2.2, roughness_base=0.56, roughness_range=0.22, metallic=0.0)
    var stone_c = TexCanvas(128, 128)
    stone_c.brick(rows=6, cols=4, mortar=0.08)
    stone_c.fbm(scale=5.0, octaves=4, seed=23, blend=0.35)
    var stone_b = bake_pbr_maps(stone_c, strength=3.0, roughness_base=0.84, roughness_range=0.14, metallic=0.0)
    var metal_c = TexCanvas(128, 128)
    metal_c.gradient(Vec3(0.45, 0.46, 0.48), Vec3(0.58, 0.60, 0.64), vertical=False)
    for y in range(0, 128, 3):
        metal_c.stroke_line(0, y, 127, y, color=0xFFC2C6CE, thickness=1)
    var metal_b = bake_pbr_maps(metal_c, strength=1.2, roughness_base=0.22, roughness_range=0.10, metallic=0.95)
    var leaf_c = TexCanvas(128, 128)
    leaf_c.voronoi(scale=7.0, seed=77)

    var m_wall = mat_pbr(Vec3(0.88, 0.88, 0.90), roughness=0.65, albedo_tex=wall_c.upload(stage))
    var m_wood = mat_pbr(Vec3(0.66, 0.42, 0.22), roughness=0.58, metallic=0.0, albedo_tex=wood_c.upload(stage), normal_tex=wood_b.normal.upload(stage), rough_tex=wood_b.roughness.upload(stage))
    var m_stone = mat_pbr(Vec3(0.56, 0.54, 0.50), roughness=0.84, metallic=0.0, albedo_tex=stone_c.upload(stage), normal_tex=stone_b.normal.upload(stage), rough_tex=stone_b.roughness.upload(stage))
    var m_metal = mat_pbr(Vec3(0.82, 0.84, 0.88), roughness=0.22, metallic=0.95, albedo_tex=metal_c.upload(stage), normal_tex=metal_b.normal.upload(stage), rough_tex=metal_b.roughness.upload(stage))
    var m_glass = mat_glass(tint=Vec3(0.82, 0.94, 0.99), roughness=0.24, ior=1.52, thickness=0.38)
    var m_foliage = mat_subsurface(color=Vec3(0.24, 0.64, 0.26), sss_color=Vec3(0.58, 0.92, 0.22), strength=0.72, albedo_tex=leaf_c.upload(stage))

    var vessel_prof: List[Vec2] = [Vec2(0.0, 0.0), Vec2(0.42, 0.0), Vec2(0.22, 0.38), Vec2(0.48, 0.88), Vec2(0.36, 1.25), Vec2(0.0, 1.28)]
    _ = stage.add(box(13.0, 0.2, 7.0, bevel=0.04), mat_clay(Vec3(0.7, 0.69, 0.67)), pos=Vec3(0.0, -0.1, 0.0))
    _ = stage.add(box(12.0, 3.4, 0.2, bevel=0.04), m_wall, pos=Vec3(0.0, 1.6, -2.0))
    _ = stage.add(lathe(vessel_prof, segs=24, smooth=True), m_wood, pos=Vec3(-3.6, 0.0, 0.0))
    _ = stage.add(recompute_normals(displace(icosahedron(0.60, detail=2, smooth=False), _stone_disp), angle_deg=38.0), m_stone, pos=Vec3(-1.8, 0.64, 0.0))
    _ = stage.add(torus_knot(2, 3, major_r=0.48, minor_r=0.14, segs=64, sides=12, smooth=True), m_metal, pos=Vec3(0.0, 0.66, 0.0))
    _ = stage.add(sphere(0.64, segs=24, smooth=True), m_glass, pos=Vec3(1.8, 0.64, 0.0))
    _ = stage.add(displace(icosahedron(0.58, detail=2, smooth=True), _leaf_disp), m_foliage, pos=Vec3(3.6, 0.66, 0.0))

    stage.set_camera(Vec3(0.0, 2.2, 7.4), Vec3(0.0, 0.8, -0.2), fov_deg=44.0)
    var p_studio = "/tmp/test_flint_v5_p3_studio.png"
    var p_golden = "/tmp/test_flint_v5_p3_golden.png"
    assert_true(stage.capture_shot(p_studio))
    stage.mood("golden_hour")
    assert_true(stage.capture_shot(p_golden))
    stage.app.shutdown()

    var b_studio = read_bytes(p_studio)
    var b_golden = read_bytes(p_golden)
    assert_true(len(b_studio) > 100 and len(b_golden) > 100)
    var d_studio = decode_png(b_studio)
    var d_golden = decode_png(b_golden)
    assert_equal(d_studio.width, 320)
    assert_equal(d_studio.height, 180)
    assert_true(_count_distinct(d_studio.pixels, cap=32) >= 16)

    var diff_mood = 0
    for i in range(len(d_studio.pixels)):
        if d_studio.pixels[i] != d_golden.pixels[i]:
            diff_mood += 1
    assert_true(diff_mood > 500, "overcast_studio vs golden_hour must differ visually")

    _ = remove_file(p_studio)
    _ = remove_file(p_golden)


def test_aba_eviction_reuse_and_cross_stage_material_isolation() raises:
    var red_c = TexCanvas(16, 16)
    red_c.fill_rect(0, 0, 16, 16, 0xFFE82020)
    var blue_c = TexCanvas(16, 16)
    blue_c.fill_rect(0, 0, 16, 16, 0xFF1840F0)

    # 1. Immediate pre-step eviction + 255-slot saturation + GPU pixel verification
    var stage_imm = Stage3D("ABA Immediate", width=256, height=192, mood="overcast_studio", headless=True)
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage_imm.uses_vulkan(), "FLINT_REQUIRE_GPU=1 requires Vulkan")
    if stage_imm.uses_vulkan():
        var s_red = red_c.upload_albedo(stage_imm)
        assert_true(s_red >= 2 and s_red <= 254)

        var ren_ptr = stage_imm.app.resources.get_ptr_mut[ScalableRenderer]()
        assert_true(Bool(ren_ptr))
        ref ren = ren_ptr.value()[unsafe_offset=0]
        var idx = 0
        while len(ren.gpu_slot[0].bindless_images) < 16 and idx < 32:
            var filler = TexCanvas(4, 4)
            var r = UInt32(((idx * 37) + 13) & 0xFF)
            var g = UInt32(((idx * 73) + 29) & 0xFF)
            var b = UInt32(((idx * 19) + 53) & 0xFF)
            filler.fill_rect(0, 0, 4, 4, UInt32(0xFF000000) | (r << 16) | (g << 8) | b)
            _ = filler.upload_albedo(stage_imm)
            idx += 1
        while len(ren.gpu_slot[0].bindless_images) < AAA_MAX_BINDLESS:
            ren.gpu_slot[0].bindless_images.append(VulkanImage())
            ren.gpu_slot[0]._ensure_bindless_meta(len(ren.gpu_slot[0].bindless_images) - 1)
        assert_equal(len(ren.gpu_slot[0].bindless_images), AAA_MAX_BINDLESS)
        assert_equal(len(ren.gpu_slot[0].bindless_slot_generations), AAA_MAX_BINDLESS)

        ren.gpu_slot[0].evict_bindless_texture_slot(s_red)
        assert_equal(ren.gpu_slot[0].bindless_slot_generations[s_red], UInt64(0))

        var s_blue = blue_c.upload_albedo(stage_imm)
        assert_equal(s_blue, s_red, "blue_c should reuse evicted slot s_red")
        assert_true(ren.gpu_slot[0].bindless_slot_generations[s_blue] != UInt64(0))

        # With all AAA_MAX_BINDLESS slots occupied, re-uploading evicted red_c must return -1 (not alias s_blue)
        var s_red_sat = red_c.upload_albedo(stage_imm)
        assert_equal(s_red_sat, -1, "evicted red_c must not alias reused slot when saturated")

        # Evict a different slot and re-upload red_c -> must get a slot distinct from s_blue
        var s_other = 3 if s_blue != 3 else 4
        ren.gpu_slot[0].evict_bindless_texture_slot(s_other)
        var s_red_again = red_c.upload_albedo(stage_imm)
        assert_true(s_red_again >= 2 and s_red_again < AAA_MAX_BINDLESS and s_red_again != s_blue)
        assert_equal(len(ren.gpu_slot[0].bindless_images), len(ren.gpu_slot[0].bindless_slot_generations))

        var p_imm = "/tmp/test_flint_v5_aba_imm.png"
        _ = stage_imm.add(
            sphere(0.8, segs=24, smooth=True),
            mat_pbr(Vec3(1.0, 1.0, 1.0), roughness=0.45, albedo_tex=s_red_again),
            pos=Vec3(0.0, 0.0, 0.0),
        )
        stage_imm.set_camera(Vec3(0.0, 0.0, 2.4), Vec3(0.0, 0.0, 0.0), fov_deg=42.0)
        # Illuminate the sampled texel with the same neutral key light in both eviction paths.
        _ = stage_imm.point_light(Vec3(1.0, 1.0, 2.4), Vec3(1.0, 1.0, 1.0), intensity=8.0)
        assert_true(stage_imm.capture_shot(p_imm))
        var d_imm = decode_png(read_bytes(p_imm))
        var px_imm = d_imm.pixels[(d_imm.height // 2) * d_imm.width + (d_imm.width // 2)]
        var r_imm = Int((px_imm >> UInt32(16)) & UInt32(0xFF))
        var b_imm = Int(px_imm & UInt32(0xFF))
        assert_true(r_imm > b_imm + 30, "sphere must render red, not aliased blue")
        _ = remove_file(p_imm)
    stage_imm.app.shutdown()

    # 2. Deferred post-step eviction + slot reuse + GPU pixel verification
    var stage_def = Stage3D("ABA Deferred", width=256, height=192, mood="overcast_studio", headless=True)
    if stage_def.uses_vulkan():
        var s1 = red_c.upload_albedo(stage_def)
        assert_true(s1 >= 2 and s1 <= 254)
        for _ in range(3):
            assert_true(stage_def.step(Float32(1.0 / 60.0)))

        var ren_def_ptr = stage_def.app.resources.get_ptr_mut[ScalableRenderer]()
        assert_true(Bool(ren_def_ptr))
        ref ren_def = ren_def_ptr.value()[unsafe_offset=0]
        ren_def.gpu_slot[0].evict_bindless_texture_slot(s1)
        assert_equal(ren_def.gpu_slot[0].bindless_slot_generations[s1], UInt64(0))

        var s2 = blue_c.upload_albedo(stage_def)
        assert_equal(s2, s1)
        var s1_re = red_c.upload_albedo(stage_def)
        assert_true(s1_re >= 2 and s1_re <= 254 and s1_re != s2)

        var p_def = "/tmp/test_flint_v5_aba_def.png"
        _ = stage_def.add(
            sphere(0.8, segs=24, smooth=True),
            mat_pbr(Vec3(1.0, 1.0, 1.0), roughness=0.45, albedo_tex=red_c.upload_albedo(stage_def)),
            pos=Vec3(0.0, 0.0, 0.0),
        )
        stage_def.set_camera(Vec3(0.0, 0.0, 2.4), Vec3(0.0, 0.0, 0.0), fov_deg=42.0)
        # Illuminate the sampled texel with the same neutral key light in both eviction paths.
        _ = stage_def.point_light(Vec3(1.0, 1.0, 2.4), Vec3(1.0, 1.0, 1.0), intensity=8.0)
        assert_true(stage_def.capture_shot(p_def))
        var d_def = decode_png(read_bytes(p_def))
        var px_def = d_def.pixels[(d_def.height // 2) * d_def.width + (d_def.width // 2)]
        var r_def = Int((px_def >> UInt32(16)) & UInt32(0xFF))
        var b_def = Int(px_def & UInt32(0xFF))
        assert_true(r_def > b_def + 30, "post-step deferred eviction sphere must render red, not blue")
        _ = remove_file(p_def)
    stage_def.app.shutdown()

    # 3. Cross-stage StageMaterial register_material isolation
    var st_a = Stage3D("Cross Stage A", width=160, height=120, headless=True)
    var st_b = Stage3D("Cross Stage B", width=160, height=120, headless=True)
    var m_d1 = mat_clay(Vec3(0.15, 0.15, 0.15))
    var m_d2 = mat_clay(Vec3(0.25, 0.25, 0.25))
    _ = st_a.register_material(m_d1)
    _ = st_a.register_material(m_d2)

    var m_shared = mat_pbr(Vec3(0.9, 0.3, 0.2), roughness=0.4, albedo_tex=red_c)
    var id_on_a = st_a.register_material(m_shared)
    assert_true(id_on_a >= 2)
    assert_true(m_shared.mat_stage_uid != UInt64(0))

    _ = st_b.add(box(0.6, 0.6, 0.6), m_shared, pos=Vec3(0.0, 0.0, 0.0))
    var ren_b_ptr = st_b.app.resources.get_ptr_mut[ScalableRenderer]()
    assert_true(Bool(ren_b_ptr))
    assert_equal(len(ren_b_ptr.value()[unsafe_offset=0].materials), 1)
    var id_on_b = st_b.register_material(m_shared)
    assert_equal(id_on_b, 0)
    assert_true(st_a.step(Float32(1.0 / 60.0)))
    assert_true(st_b.step(Float32(1.0 / 60.0)))
    st_a.app.shutdown()
    st_b.app.shutdown()


def main() raises:
    test_texcanvas_noise_and_patterns_determinism()
    test_texcanvas_2d_drawing_and_blur()
    test_height_to_normal_and_bake_pbr_maps()
    test_bindless_gpu_upload_budget_and_invalidation()
    test_all_eight_mat_presets_and_bounds()
    test_painted_glass_surface()
    test_phase3_showcase_gpu_render_and_visual_diff()
    test_aba_eviction_reuse_and_cross_stage_material_isolation()
    print("[PASS] test_flint_v5_procedural_textures")
