from std.collections import List
from std.math import abs
from std.sys import argv
from flint.anim.flanim_ecs import save_flanim_bytes
from flint.anim.flrig import FrigJointDef, FrigRigDef, FrigSocketDef, RagdollBoneConfig, RagdollChain, load_flrig_file, save_flrig_file
from flint.anim.graph import AnimGraphDef, StateDef
from flint.anim.plugin import AnimAssetCache, AnimPlugin, AnimatorComponent, RigComponent, SkeletonComponent, register_anim_codecs
from flint.anim.pose import SkeletonInstance
from flint.anim.sync import ClipInfo
from flint.app.engine_app import AppConfig, EngineApp
from flint.assets.asset_plugin import AssetPlugin
from flint.assets.asset_ref import AssetRef
from flint.assets.flmat import FlmatAsset, MAT_SHADING_PBR, load_flmat_file, save_flmat_file
from flint.assets.flpk_v3 import ASSET_KIND_RAW, AssetUuid
from flint.assets.model import NativeAnimation, NativeChannel, NativeMesh, NativeModel, NativeNode, NativeSkin
from flint.core.math import Vec3
from flint.core.transform import Quat
from flint.render.material_graph import MaterialAsset
from flint.render.plugin import MaterialOverrideComponent, MeshRendererComponent, RenderPlugin, RenderPluginStateResource, register_render_codecs
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD, ScalableRenderer
from flint.scene.scene import ComponentRegistry, Scene
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform, PrevGlobalTransform, TransformPlugin
from e2e_studio.common.studio_test_utils import write_bytes

def _build_rigged_model() -> NativeModel:
    var model = NativeModel()
    var n0 = NativeNode(); n0.name = "Root"; n0.children.append(1); n0.mesh = 0
    model.nodes.append(n0^)
    var n1 = NativeNode(); n1.name = "Spine"; n1.translation = Vec3(0.0, 1.0, 0.0); n1.base_translation = Vec3(0.0, 1.0, 0.0); n1.children.append(2)
    model.nodes.append(n1^)
    var n2 = NativeNode(); n2.name = "Hand.R"; n2.translation = Vec3(0.5, 0.4, 0.0); n2.base_translation = Vec3(0.5, 0.4, 0.0)
    model.nodes.append(n2^)
    model.roots.append(0)
    var skin = NativeSkin()
    skin.joints.append(0); skin.joints.append(1); skin.joints.append(2)
    for _ in range(3):
        skin.inverse_bind.append(1.0); skin.inverse_bind.append(0.0); skin.inverse_bind.append(0.0); skin.inverse_bind.append(0.0)
        skin.inverse_bind.append(0.0); skin.inverse_bind.append(1.0); skin.inverse_bind.append(0.0); skin.inverse_bind.append(0.0)
        skin.inverse_bind.append(0.0); skin.inverse_bind.append(0.0); skin.inverse_bind.append(1.0); skin.inverse_bind.append(0.0)
        skin.inverse_bind.append(0.0); skin.inverse_bind.append(0.0); skin.inverse_bind.append(0.0); skin.inverse_bind.append(1.0)
    model.skins.append(skin^)
    var mesh = NativeMesh()
    mesh.skin = 0
    mesh.positions.append(0.0); mesh.positions.append(0.0); mesh.positions.append(0.0)
    mesh.positions.append(0.5); mesh.positions.append(0.0); mesh.positions.append(0.0)
    mesh.positions.append(0.0); mesh.positions.append(1.0); mesh.positions.append(0.0)
    for _ in range(3):
        mesh.normals.append(0.0); mesh.normals.append(0.0); mesh.normals.append(1.0)
        mesh.texcoords.append(0.0); mesh.texcoords.append(0.0)
        mesh.joints.append(0); mesh.joints.append(1); mesh.joints.append(2); mesh.joints.append(0)
        mesh.weights.append(0.5); mesh.weights.append(0.3); mesh.weights.append(0.2); mesh.weights.append(0.0)
    mesh.indices.append(0); mesh.indices.append(1); mesh.indices.append(2)
    model.meshes.append(mesh^)
    var idle_anim = NativeAnimation()
    idle_anim.name = "Idle"
    idle_anim.duration = Float32(1.0)
    var ch = NativeChannel()
    ch.node = 2; ch.path = 0
    ch.times.append(Float32(0.0)); ch.times.append(Float32(1.0))
    ch.values.append(Float32(0.5)); ch.values.append(Float32(0.4)); ch.values.append(Float32(0.0))
    ch.values.append(Float32(0.5)); ch.values.append(Float32(0.45)); ch.values.append(Float32(0.0))
    idle_anim.channels.append(ch^)
    model.animations.append(idle_anim^)
    return model^

def main() raises:
    var args = argv()
    if len(args) < 3:
        raise Error("usage: s2_content_probe <proj_dir> <scene_out.flscn>")
    var proj_dir = String(args[1])
    var scene_out = String(args[2])

    # 1. Build genuine FRIG (.flrig) + .flanim + .flmat
    var rig = FrigRigDef("HeroRig")
    rig.joints.append(FrigJointDef("Root", -1, Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
    rig.joints.append(FrigJointDef("Spine", 0, Vec3(0.0, 1.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
    rig.joints.append(FrigJointDef("Hand.R", 1, Vec3(0.5, 0.4, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
    var chain = RagdollChain("RightArm")
    chain.bones.append(RagdollBoneConfig("Spine", Float32(0.18), Float32(0.45), Float32(8.0)))
    chain.bones.append(RagdollBoneConfig("Hand.R", Float32(0.08), Float32(0.25), Float32(2.0)))
    rig.ragdoll_chains.append(chain^)
    rig.sockets.append(FrigSocketDef("WeaponSocket", "Hand.R", Vec3(0.0, 0.1, 0.25), Quat(), Vec3(1.0, 1.0, 1.0)))
    var flrig_path = proj_dir + "/assets/chars/hero.flrig"
    if not save_flrig_file(flrig_path, rig):
        raise Error("save_flrig_file failed")
    var rig_loaded = load_flrig_file(flrig_path)
    if len(rig_loaded.joints) != 3 or len(rig_loaded.sockets) != 1:
        raise Error("loaded hero.flrig missing joints or sockets")

    var g = AnimGraphDef()
    g.name = "HeroLocomotion"
    var st_idle = StateDef()
    st_idle.name = "Idle"
    st_idle.clip = 0
    g.states.append(st_idle^)
    var flanim_bytes = save_flanim_bytes(g)
    if not write_bytes(proj_dir + "/assets/chars/hero.flanim", flanim_bytes):
        raise Error("failed writing hero.flanim")
    var clips = List[ClipInfo]()
    clips.append(ClipInfo("Idle", Float32(1.0), True, Float32(1.0)))

    var mat_asset = FlmatAsset("HeroArmor")
    mat_asset.shading_mode = MAT_SHADING_PBR
    mat_asset.base_color = Vec3(0.2, 0.45, 0.85)
    mat_asset.roughness = Float32(0.3)
    mat_asset.metallic = Float32(0.7)
    mat_asset.clearcoat = Float32(0.6)
    _ = save_flmat_file(proj_dir + "/assets/materials/hero_armor.flmat", mat_asset)
    var mat_loaded = load_flmat_file(proj_dir + "/assets/materials/hero_armor.flmat")

    # 2. Run EngineApp with AnimPlugin + AssetPlugin + RenderPlugin, verify skinned idle + MaterialOverrideComponent isolation
    var reg = ComponentRegistry.with_builtins()
    register_render_codecs(reg)
    register_anim_codecs(reg)

    var app = EngineApp(AppConfig(title="s2_skinned_mat", headless=True, worker_threads=0, fixed_hz=60.0))
    app.add_plugin(TransformPlugin())
    app.add_plugin(AssetPlugin(loose_root=proj_dir, enable_watcher=False))
    app.add_plugin(AnimPlugin())
    app.add_plugin(RenderPlugin(tier=RENDER_TIER_0_HEADLESS_SIMD, width=160, height=120))
    reg.ensure_registered_in_world(app.world)
    app.startup()

    var rend_ptr = app.resources.get_ptr_mut[ScalableRenderer]()
    var acache_ptr = app.resources.get_ptr_mut[AnimAssetCache]()
    if not rend_ptr or not acache_ptr:
        raise Error("missing ScalableRenderer or AnimAssetCache")
    var shared_mat_id = rend_ptr.value()[unsafe_offset=0].register_material(
        MaterialAsset(base_color=mat_loaded.base_color, roughness=mat_loaded.roughness, metallic=mat_loaded.metallic)
    )
    acache_ptr.value()[unsafe_offset=0].register_model(UInt64(101), _build_rigged_model())
    acache_ptr.value()[unsafe_offset=0].register_graph(UInt64(201), g^, clips^)

    var e_hero = app.world.spawn()
    _ = app.world.insert[LocalTransform](e_hero, LocalTransform(Vec3(0.0, 0.0, -3.0)))
    _ = app.world.insert[GlobalTransform](e_hero, GlobalTransform())
    _ = app.world.insert[PrevGlobalTransform](e_hero, PrevGlobalTransform())
    var rc = RigComponent()
    rc.rig_ref = AssetRef(AssetUuid.from_path("assets/chars/hero.flrig"), "assets/chars/hero.flrig", ASSET_KIND_RAW)
    _ = app.world.insert[RigComponent](e_hero, rc^)
    _ = app.world.insert[SkeletonComponent](e_hero, SkeletonComponent(UInt64(101), SkeletonInstance(3), True))
    _ = app.world.insert[AnimatorComponent](e_hero, AnimatorComponent(UInt64(201)))
    _ = app.world.insert[MeshRendererComponent](e_hero, MeshRendererComponent(0, shared_mat_id))
    var ov = MaterialOverrideComponent(-1, Vec3(0.95, 0.25, 0.15), 0.2, 0.85, Vec3(), True, opacity=0.9, clearcoat=0.7)
    ov.material_ref = AssetRef(AssetUuid.from_path("assets/materials/hero_armor.flmat"), "assets/materials/hero_armor.flmat", ASSET_KIND_RAW)
    _ = app.world.insert[MaterialOverrideComponent](e_hero, ov^)

    var e_comp = app.world.spawn()
    _ = app.world.insert[LocalTransform](e_comp, LocalTransform(Vec3(2.0, 0.0, -3.0)))
    _ = app.world.insert[GlobalTransform](e_comp, GlobalTransform())
    _ = app.world.insert[PrevGlobalTransform](e_comp, PrevGlobalTransform())
    _ = app.world.insert[MeshRendererComponent](e_comp, MeshRendererComponent(0, shared_mat_id))

    for _ in range(5):
        app.step_one_frame(Float32(1.0 / 60.0))

    var state_idle = app.world.get_ptr[AnimatorComponent](e_hero).value()[].animator.state_name()
    var bones_n = len(app.world.get_ptr[SkeletonComponent](e_hero).value()[].skeleton.world_matrices)
    var rps = app.resources.get_ptr[RenderPluginStateResource]()
    if state_idle != "Idle" or bones_n != 3 or not rps or rps.value()[unsafe_offset=0].skinned_sync_count < 1:
        raise Error("skinned Idle playback failed: state=" + state_idle + " bones=" + String(bones_n))
    # Shared material must remain untouched by e_hero's MaterialOverrideComponent
    if abs(rend_ptr.value()[unsafe_offset=0].materials[shared_mat_id].base_color.x - Float32(0.2)) > Float32(1.0e-4):
        raise Error("MaterialOverrideComponent clobbered shared material slot")

    var sc = Scene("S2Content")
    if not sc.save_flscn_file(scene_out, app.world, reg):
        raise Error("S2 scene save failed")
    app.shutdown()

    # 3. Restart fresh app and reload scene
    var app2 = EngineApp(AppConfig(title="s2_skinned_reload", headless=True, worker_threads=0, fixed_hz=60.0))
    app2.add_plugin(TransformPlugin())
    app2.add_plugin(AssetPlugin(loose_root=proj_dir, enable_watcher=False))
    app2.add_plugin(AnimPlugin())
    app2.add_plugin(RenderPlugin(tier=RENDER_TIER_0_HEADLESS_SIMD, width=160, height=120))
    reg.ensure_registered_in_world(app2.world)
    app2.startup()
    var sc2 = Scene()
    var ents2 = sc2.load_flscn_file(scene_out, app2.world, reg)
    if len(ents2) != 2:
        raise Error("S2 scene reload entity count mismatch: " + String(len(ents2)))
    if not app2.world.has[RigComponent](ents2[0]) or not app2.world.has[MaterialOverrideComponent](ents2[0]) or app2.world.has[MaterialOverrideComponent](ents2[1]):
        raise Error("S2 reload lost RigComponent or MaterialOverrideComponent per-entity isolation")
    app2.shutdown()
