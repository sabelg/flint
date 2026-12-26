"""Unit & Studio integration tests for Milestone M6A: CC0 Hero Prop, Foliage & Material Library."""

from std.collections import Dict
from std.ffi import external_call
from std.math import isfinite
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.platform.input import InputState
from flint.platform.os import make_dirs, remove_file
from flint.procedural.pbr_atlas import verify_pbr_set
from flint.render.material_graph import MAT_FLAG_ALPHA_MASKED, MAT_FLAG_DOUBLE_SIDED, MAT_FLAG_EMISSIVE_BLOOM
from flint.render.plugin import MaterialOverrideComponent, MeshRendererComponent
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD, ScalableRenderer
from flint.studio.hero_library import (
    HeroAssetEntry,
    find_hero_asset,
    instantiate_hero_asset,
    instantiate_hero_foliage,
    instantiate_hero_material,
    instantiate_hero_prop,
    list_hero_library,
    search_hero_library,
)
from flint.studio.palette_registry import PAL_CMD_OPEN_HERO_LIBRARY
from flint.studio.studio_app import FlintStudioState
from flint.ui.context import hash_ui_id


def _assert_mesh_valid(mesh: NativeMesh, label: String) raises:
    var vc = mesh.vertex_count()
    assert_true(vc > 0, label + " must have vertices > 0")
    assert_true(len(mesh.indices) > 0, label + " must have indices > 0")
    assert_true(len(mesh.normals) == vc * 3, label + " normals length matches vertex count")
    assert_true(isfinite(mesh.bounds_center.x) and isfinite(mesh.bounds_center.y) and isfinite(mesh.bounds_center.z), label + " bounds_center finite")
    assert_true(isfinite(mesh.bounds_radius) and mesh.bounds_radius > Float32(0.0), label + " bounds_radius > 0")
    var check_n = min(vc, 64)
    for i in range(check_n):
        assert_true(isfinite(mesh.positions[i * 3 + 0]) and isfinite(mesh.positions[i * 3 + 1]) and isfinite(mesh.positions[i * 3 + 2]), label + " positions finite")
        assert_true(isfinite(mesh.normals[i * 3 + 0]) and isfinite(mesh.normals[i * 3 + 1]) and isfinite(mesh.normals[i * 3 + 2]), label + " normals finite")


def _count_frame_stats(pixels: List[UInt32], bg: UInt32) -> Tuple[Int, Int]:
    var non_bg = 0
    var luma_sum = 0
    for i in range(len(pixels)):
        var p = pixels[i]
        if p != bg:
            non_bg += 1
        var r = Int((p >> UInt32(16)) & UInt32(0xFF))
        var g = Int((p >> UInt32(8)) & UInt32(0xFF))
        var b = Int(p & UInt32(0xFF))
        luma_sum += (r * 213 + g * 715 + b * 72) // 1000
    return (non_bg, luma_sum)


def _count_pixel_diffs(a: List[UInt32], b: List[UInt32]) -> Int:
    var n = min(len(a), len(b))
    var diff = 0
    for i in range(n):
        if a[i] != b[i]:
            diff += 1
    return diff


def test_hero_library_catalog_and_search() raises:
    var all_items = list_hero_library()
    assert_true(len(all_items) >= 75, "library should include curated props, foliage, and all 50 materials")

    var seen_ids = Dict[String, Bool]()
    var seen_uris = Dict[String, Bool]()
    var n_props = 0
    var n_foliage = 0
    var n_materials = 0

    for i in range(len(all_items)):
        ref it = all_items[i]
        assert_true(it.id.byte_length() > 0)
        assert_equal(it.uri, "cc0://" + it.id)
        assert_equal(it.license, "CC0")
        assert_true(it.name.byte_length() > 0)
        assert_true(it.builder_key.byte_length() > 0)
        assert_false(Bool(seen_ids.get(it.id)), "duplicate id: " + it.id)
        assert_false(Bool(seen_uris.get(it.uri)), "duplicate uri: " + it.uri)
        seen_ids[it.id] = True
        seen_uris[it.uri] = True

        if it.category == "prop":
            n_props += 1
        elif it.category == "foliage":
            n_foliage += 1
        elif it.category == "material":
            n_materials += 1
        else:
            assert_true(False, "unexpected category: " + it.category)

    assert_true(n_props >= 18, "expected >= 18 hero props")
    assert_true(n_foliage >= 10, "expected >= 10 foliage entries")
    assert_equal(n_materials, 50, "expected all 50 pbr_atlas materials")

    # Search filtering across categories & keywords
    assert_equal(len(search_hero_library("all", "")), len(all_items))
    assert_equal(len(search_hero_library("props", "")), n_props)
    assert_equal(len(search_hero_library("foliage", "")), n_foliage)
    assert_equal(len(search_hero_library("materials", "")), 50)

    var marble_hits = search_hero_library("material", "MARBLE")
    assert_true(len(marble_hits) >= 2)
    var found_calacatta = False
    for i in range(len(marble_hits)):
        assert_equal(marble_hits[i].category, "material")
        if marble_hits[i].builder_key == "calacatta_gold_marble":
            found_calacatta = True
    assert_true(found_calacatta)

    var oak_hits = search_hero_library("foliage", "oak")
    assert_true(len(oak_hits) >= 1 and oak_hits[0].id == "foliage/botanical_oak")

    var sdf_hits = search_hero_library("prop", "lantern")
    assert_true(len(sdf_hits) >= 1 and sdf_hits[0].id == "prop/sdf_stone_lantern")

    var f1 = find_hero_asset("cc0://prop/colonnade_bay")
    assert_true(f1[0] and f1[1].id == "prop/colonnade_bay")
    var f2 = find_hero_asset("foliage/reference_fern")
    assert_true(f2[0] and f2[1].uri == "cc0://foliage/reference_fern")
    var f3 = find_hero_asset("nero_marquina_marble")
    assert_true(f3[0] and f3[1].id == "material/nero_marquina_marble")
    var f4 = find_hero_asset("cc0://does/not/exist")
    assert_false(f4[0])


def test_hero_procedural_instantiation_all_backends() raises:
    # 1. ArchKit (single + multi-part + 512x512 cyber billboard texture)
    var col = instantiate_hero_prop("colonnade_bay")
    assert_equal(len(col), 1)
    _assert_mesh_valid(col[0].mesh, "colonnade_bay")

    var helipad = instantiate_hero_prop("prop/vtol_helipad")
    assert_equal(len(helipad), 2)
    _assert_mesh_valid(helipad[0].mesh, "vtol_helipad.deck")
    _assert_mesh_valid(helipad[1].mesh, "vtol_helipad.hdr_beacons")
    assert_true(helipad[1].mesh.emissive_strength > Float32(1.0))

    var bb = instantiate_hero_prop("cyber_billboard", seed=3)
    assert_equal(len(bb), 2)
    _assert_mesh_valid(bb[0].mesh, "cyber_billboard.frame")
    _assert_mesh_valid(bb[1].mesh, "cyber_billboard.screen")
    assert_equal(bb[1].tex_width, 512)
    assert_equal(bb[1].tex_height, 512)
    assert_equal(len(bb[1].albedo_pixels), 512 * 512)

    # 2. SubD Showcase + creased_subdivide orb/torus
    var car = instantiate_hero_prop("subd_supercar")
    assert_equal(len(car), 2)
    _assert_mesh_valid(car[0].mesh, "subd_supercar.body")
    _assert_mesh_valid(car[1].mesh, "subd_supercar.glass")

    var orb = instantiate_hero_prop("material_orb")
    assert_equal(len(orb), 1)
    _assert_mesh_valid(orb[0].mesh, "material_orb")

    var torus = instantiate_hero_prop("catmull_torus")
    assert_equal(len(torus), 1)
    _assert_mesh_valid(torus[0].mesh, "catmull_torus")

    # 3. Inline ModelRecipe + SDF Dual Contouring
    var lantern = instantiate_hero_prop("sdf_stone_lantern")
    assert_equal(len(lantern), 1)
    _assert_mesh_valid(lantern[0].mesh, "sdf_stone_lantern")

    var plinth = instantiate_hero_prop("sdf_pedestal_plinth")
    assert_equal(len(plinth), 1)
    _assert_mesh_valid(plinth[0].mesh, "sdf_pedestal_plinth")

    var arch = instantiate_hero_prop("sdf_arch_monolith")
    assert_equal(len(arch), 1)
    _assert_mesh_valid(arch[0].mesh, "sdf_arch_monolith")

    # 4. Foliage (trees + understory + botany + reference_fern)
    var oak = instantiate_hero_foliage("botanical_oak", seed=5)
    assert_equal(len(oak), 2)
    _assert_mesh_valid(oak[0].mesh, "oak.trunk")
    _assert_mesh_valid(oak[1].mesh, "oak.canopy")
    assert_equal(oak[0].tex_width, 256)
    assert_equal(len(oak[0].albedo_pixels), 256 * 256)
    assert_equal(oak[1].tex_width, 512)
    assert_equal(len(oak[1].albedo_pixels), 512 * 512)
    assert_equal(oak[1].mesh.alpha_mode, 1)
    assert_true(oak[1].mesh.double_sided)

    var bush = instantiate_hero_foliage("flowering_bush", seed=9)
    assert_equal(len(bush), 1)
    _assert_mesh_valid(bush[0].mesh, "flowering_bush")

    var botany_tree = instantiate_hero_foliage("botany_living_tree", seed=12)
    assert_true(len(botany_tree) >= 1)
    _assert_mesh_valid(botany_tree[0].mesh, "botany_living_tree.branches")
    if len(botany_tree) > 1:
        _assert_mesh_valid(botany_tree[1].mesh, "botany_living_tree.canopy")

    var vines = instantiate_hero_foliage("botany_climbing_vines", seed=17)
    assert_true(len(vines) >= 1)
    _assert_mesh_valid(vines[0].mesh, "botany_climbing_vines")

    var fern = instantiate_hero_foliage("reference_fern", seed=4)
    assert_equal(len(fern), 1)
    _assert_mesh_valid(fern[0].mesh, "reference_fern")
    assert_equal(fern[0].tex_width, 4)
    assert_equal(fern[0].tex_height, 16)
    assert_equal(len(fern[0].albedo_pixels), 64)

    # 5. Calibrated PBR Materials (pbr_atlas)
    var marble = instantiate_hero_material("calacatta_gold_marble", resolution=64)
    assert_equal(marble.spec.id, "calacatta_gold_marble")
    assert_equal(marble.pbr.albedo.width, 64)
    assert_equal(len(marble.pbr.albedo.pixels), 64 * 64)
    assert_equal(len(marble.stage_mat.pending_albedo_px), 64 * 64)
    assert_equal(len(marble.stage_mat.pending_normal_px), 64 * 64)
    assert_equal(len(marble.stage_mat.pending_orm_px), 64 * 64)
    var rep_m = verify_pbr_set(marble.pbr)
    assert_true(rep_m.passed, "calacatta_gold_marble failed verify_pbr_set")

    var tread = instantiate_hero_material("diamond_tread_plate", resolution=64)
    var rep_t = verify_pbr_set(tread.pbr)
    assert_true(rep_t.passed, "diamond_tread_plate failed verify_pbr_set")

    # 6. Unified entrypoint
    var u_res = instantiate_hero_asset("cc0://prop/subd_spinner_hovercar")
    assert_true(u_res.ok)
    assert_equal(u_res.entry.category, "prop")
    assert_equal(len(u_res.parts), 2)
    _assert_mesh_valid(u_res.parts[0].mesh, "unified.spinner.hull")


def test_studio_asset_browser_and_spawn_assign() raises:
    var pid = Int(external_call["getpid", Int32]())
    var tmp_dir = "/tmp/flint_test_m6a_studio_" + String(pid)
    _ = make_dirs(tmp_dir)

    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=1280,
        height=720,
        worker_threads=0,
        project_root=tmp_dir,
    )
    # 1. Empty project keeps scan_asset_browser() == 0 (no pollution!)
    assert_equal(studio.scan_asset_browser(tmp_dir), 0)
    assert_equal(len(studio.asset_browser_entries), 0)

    # 2. Switch to CC0 Library via UI pill click & Palette command, then render UI draw list
    var root_seed = UInt64(0xCBF29CE484222325)
    var ab_dock = hash_ui_id(root_seed, "dock:AssetBrowser")
    var ab_bar = hash_ui_id(ab_dock, "ab_toolbar")
    var inp = InputState()
    for _ in range(2):
        inp.begin_frame()
        studio.render_editor_frame(1280, 720, input=inp)
    var lib_pill_opt = studio.ui_ctx.cached_rects.get(hash_ui_id(ab_bar, "ab_src_library"))
    assert_true(Bool(lib_pill_opt))
    var lib_pill = lib_pill_opt.value()
    for down in [True, False]:
        inp.begin_frame()
        inp.move_mouse(lib_pill.center_x(), lib_pill.center_y())
        inp.set_mouse(0, down)
        studio.render_editor_frame(1280, 720, input=inp)
    assert_equal(studio.asset_browser_state.source_tab, 1)

    studio.asset_browser_state.source_tab = 0
    assert_true(studio.execute_palette_command(PAL_CMD_OPEN_HERO_LIBRARY))
    assert_equal(studio.asset_browser_state.source_tab, 1)

    inp.begin_frame()
    studio.render_editor_frame(1280, 720, input=inp)
    assert_true(len(studio.ui_ctx.draw_list.prims) > 0, "CC0 Library UI must emit draw primitives")

    var ab_cats = hash_ui_id(ab_dock, "ab_hero_cats")
    var ab_scroll = hash_ui_id(ab_dock, "ab_entries_scroll")
    assert_true(Bool(studio.ui_ctx.cached_rects.get(hash_ui_id(ab_cats, "ab_hero_cat_prop"))))
    assert_true(Bool(studio.ui_ctx.cached_rects.get(hash_ui_id(ab_cats, "ab_hero_cat_foliage"))))
    assert_true(Bool(studio.ui_ctx.cached_rects.get(hash_ui_id(ab_cats, "ab_hero_cat_material"))))
    assert_true(Bool(studio.ui_ctx.cached_rects.get(hash_ui_id(ab_scroll, "ab_hero_item_0"))))

    # Switch back to Project tab and verify scan_asset_browser count stays 0
    studio.asset_browser_state.source_tab = 0
    studio.render_editor_frame(1280, 720, input=inp)
    assert_equal(len(studio.asset_browser_entries), 0)

    # 3. 1-click spawn of multi-part prop (helipad) + multi-part foliage (oak) + SDF + fern
    var helipad_eid = studio.activate_asset_entry("cc0://prop/vtol_helipad", drop_pos=Vec3(0.0, 0.0, 0.0))
    assert_true(helipad_eid >= 0 and studio.is_alive_id(helipad_eid))
    assert_equal(studio.live_entity_count(), 2, "helipad spawns root + hdr_beacons child")
    var ch_heli = studio.children_of(helipad_eid)
    assert_equal(len(ch_heli), 1)

    # Verify MaterialOverrideComponent is disabled so emissive bloom & material flags survive
    var beacon_e = studio.resolve_entity(ch_heli[0])
    var beacon_mr = studio.app.world.get_ptr[MeshRendererComponent](beacon_e).value()[].copy()
    var beacon_mo = studio.app.world.get_ptr[MaterialOverrideComponent](beacon_e).value()[].copy()
    assert_false(beacon_mo.enabled)
    ref rend = studio.app.resources.get_ptr_mut[ScalableRenderer]().value()[unsafe_offset=0]
    assert_true(beacon_mr.mesh_id >= 0 and beacon_mr.mesh_id < len(rend.cpu_meshes))
    assert_true(beacon_mr.material_id >= 0 and beacon_mr.material_id < len(rend.materials))
    assert_true((rend.materials[beacon_mr.material_id].flags & MAT_FLAG_EMISSIVE_BLOOM) != 0)

    var oak_eid = studio.activate_asset_entry("cc0://foliage/botanical_oak", drop_pos=Vec3(3.5, 0.0, 2.0))
    assert_true(oak_eid >= 0 and studio.is_alive_id(oak_eid))
    var ch_oak = studio.children_of(oak_eid)
    assert_equal(len(ch_oak), 1)
    var canopy_mr = studio.app.world.get_ptr[MeshRendererComponent](studio.resolve_entity(ch_oak[0])).value()[].copy()
    assert_true((rend.materials[canopy_mr.material_id].flags & MAT_FLAG_ALPHA_MASKED) != 0)
    assert_true((rend.materials[canopy_mr.material_id].flags & MAT_FLAG_DOUBLE_SIDED) != 0)

    var lantern_eid = studio.activate_asset_entry("cc0://prop/sdf_stone_lantern", drop_pos=Vec3(-2.5, 0.0, 0.0))
    assert_true(lantern_eid >= 0 and studio.is_alive_id(lantern_eid))

    var fern_eid = studio.activate_asset_entry("cc0://foliage/reference_fern", drop_pos=Vec3(1.5, 0.0, -1.5))
    assert_true(fern_eid >= 0 and studio.is_alive_id(fern_eid))

    # Undo & redo of multi-part spawn
    var count_before_undo = studio.live_entity_count()
    assert_true(studio.undo())
    assert_equal(studio.live_entity_count(), count_before_undo - 1)
    assert_true(studio.redo())
    assert_equal(studio.live_entity_count(), count_before_undo)

    # 4. 1-click material assignment with NO target -> spawns HeroMat preview orb safely (no hardcoded mesh_id=1 crash)
    var bare_studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
    )
    bare_studio.look_at(Vec3(0.0, 1.4, -3.2), Vec3(0.0, 0.4, 0.0))
    var preview_eid = bare_studio.activate_asset_entry("cc0://material/calacatta_gold_marble", target_entity_id=-1, drop_pos=Vec3(0.0, 0.4, 0.0))
    assert_true(preview_eid >= 0 and bare_studio.is_alive_id(preview_eid))
    assert_true(bare_studio.entities[preview_eid].name == "HeroMat_calacatta_gold_marble")
    assert_true(Bool(bare_studio.proc_materials.get("cc0://material/calacatta_gold_marble")))

    var cap_calacatta = bare_studio.render_viewport_capture(160, 120, suppress_stdio=True)
    assert_equal(cap_calacatta[0], 160)
    assert_equal(cap_calacatta[1], 120)
    var st_cal = _count_frame_stats(cap_calacatta[2], cap_calacatta[2][0])
    assert_true(st_cal[0] > 40, "rendered preview orb must produce non-blank pixels")

    # 5. 1-click material assignment ONTO selected entity -> updates material, renders contrasting frame, and supports undo/redo
    var prev_mat_id = bare_studio.entities[preview_eid].material_id
    var assigned = bare_studio.activate_asset_entry("cc0://material/nero_marquina_marble", target_entity_id=preview_eid)
    assert_equal(assigned, preview_eid)
    assert_true(bare_studio.entities[preview_eid].material_id != prev_mat_id)
    assert_true(Bool(bare_studio.proc_materials.get("cc0://material/nero_marquina_marble")))

    var cap_nero = bare_studio.render_viewport_capture(160, 120, suppress_stdio=True)
    assert_true(_count_pixel_diffs(cap_calacatta[2], cap_nero[2]) > 40, "contrasting CC0 materials must produce visibly distinct renders")

    assert_true(bare_studio.undo())
    assert_equal(bare_studio.entities[preview_eid].material_id, prev_mat_id)
    assert_true(bare_studio.redo())
    assert_true(bare_studio.entities[preview_eid].material_id != prev_mat_id)

    bare_studio.shutdown()
    studio.shutdown()


def test_studio_all_79_hero_assets_and_undo_redo_hash() raises:
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
    )
    var all_entries = list_hero_library()
    assert_equal(len(all_entries), 79)
    for i in range(len(all_entries)):
        var eid = studio.instantiate_hero_asset(all_entries[i].id, resolution=32)
        assert_true(eid >= 0, "Studio failed to instantiate hero entry: " + all_entries[i].id)

    assert_equal(studio.instantiate_hero_asset("cc0://prop/nonexistent_xyz"), -1)

    var h0 = studio.state_hash()
    var dup_a = studio.instantiate_hero_asset("cc0://prop/sdf_stone_lantern", drop_pos=Vec3(1.0, 0.0, 0.0), resolution=32)
    var h1 = studio.state_hash()
    var dup_b = studio.instantiate_hero_asset("cc0://prop/sdf_stone_lantern", drop_pos=Vec3(2.0, 0.0, 0.0), resolution=32)
    var h2 = studio.state_hash()
    assert_true(dup_a >= 0 and dup_b >= 0 and dup_a != dup_b)
    assert_true(h1 != h0 and h2 != h1)
    assert_true(studio.undo())
    assert_equal(studio.state_hash(), h1)
    assert_true(studio.redo())
    assert_equal(studio.state_hash(), h2)
    studio.shutdown()


def main() raises:
    test_hero_library_catalog_and_search()
    print("[PASS] test_hero_library_catalog_and_search")
    test_hero_procedural_instantiation_all_backends()
    print("[PASS] test_hero_procedural_instantiation_all_backends")
    test_studio_asset_browser_and_spawn_assign()
    print("[PASS] test_studio_asset_browser_and_spawn_assign")
    test_studio_all_79_hero_assets_and_undo_redo_hash()
    print("[PASS] test_studio_all_79_hero_assets_and_undo_redo_hash")
    print("[PASS] test_flint_v5_r6_hero_library: all M6A checks passed")
