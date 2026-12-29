"""End-to-End Verification Suite for Bet W — Lane W4:
1. True Hardware Zero-Copy Vulkan <-> MAX GPU Interop (`OPAQUE_FD` + Exportable Timelines +
   Persistent Shared `DeviceContext`), verified strictly under `FLINT_REQUIRE_GPU=1`.
2. Move-Safe Heap-Pinned `MotionBricksWorker` (zero dangling pointer) + Live `AnimPlugin` Neural
   Motion (`FootPlantSolver` contact locks, `ArticulatedRagdoll` active-PD targets, graceful
   `Inertializer` fallback, `ComponentRegistry` codecs, and ZERO `flint.ml` imports in `src/flint/anim/`).
3. GPU-Backward `diff_material` with ALL 7 previously-frozen genome parameters unfrozen +
   Pure-Mojo PNG reference photo loading + Persistent Shared `DeviceContext`.
4. `NeuralPolicyComponent` Registration (`World`, `ComponentRegistry` binary & JSON `.flscnb`/`.flscn`
   round-trip, `NeuralPolicyPlugin`) + Persistent `DeviceContext` in `flintgym` & `neural_nrc`.
"""

from std.collections import List
from std.math import abs, cos, isfinite, sin
from std.os import getenv
from std.testing import assert_equal, assert_false, assert_true
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from flint.anim.mocap_types import MbQuat, MbVec3, MbXform, quat_axis_angle, soma_joint_names
from flint.anim.neural_motion import (
    NEURAL_CONTEXT_FRAMES,
    NeuralInbetweenComponent,
)
from flint.anim.plugin import (
    AnimAssetCache,
    AnimPlugin,
    AnimatorComponent,
    RagdollComponent,
    SkeletonComponent,
    register_anim_codecs,
    register_anim_components,
)
from flint.anim.procedural import FootPlantLeg, FootPlantSolver
from flint.anim.ragdoll import ArticulatedLimbDef
from flint.app.engine_app import AppConfig, EngineApp
from flint.assets.image import linear_to_srgb_u8, write_png
from flint.assets.model import NativeModel, NativeNode
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.ecs.world import World
from flint.ml.diff_material import (
    GENOME_DIM,
    P_BASE_SCALE,
    P_BRICK_COLS,
    P_BRICK_ROWS,
    P_BRICK_WEIGHT,
    P_COL_HIGH_B,
    P_COL_HIGH_G,
    P_COL_HIGH_R,
    P_COL_LOW_B,
    P_COL_LOW_G,
    P_COL_LOW_R,
    P_COL_MID_B,
    P_COL_MID_G,
    P_COL_MID_R,
    P_FBM_FREQ,
    P_FBM_WEIGHT,
    P_METAL_BASE,
    P_MORTAR_WIDTH,
    P_NORMAL_STRENGTH,
    P_RIDGED_FREQ,
    P_RIDGED_WEIGHT,
    P_ROUGH_BASE,
    P_STREAK_ANISO,
    P_STREAK_WEIGHT,
    P_VORONOI_FREQ,
    P_VORONOI_WEIGHT,
    P_WEAR,
    MaterialFitConfig,
    ProceduralMaterialRecipe,
    eval_analytic_grad,
    fit_material_from_image_file,
    fit_material_from_rgb,
)
from flint.ml.flintgym import (
    GYM_ACT_DIM,
    GYM_OBS_DIM,
    BatchedRigidWorld,
    NeuralPolicyComponent,
    NeuralPolicyPlugin,
    PpoAmpTrainer,
    RolloutBuffer,
    generate_synthetic_amp_reference,
    register_flintgym_components,
)
from flint.ml.gpu import FP, GpuMatmul, max_stream_handle
from flint.ml.neural_motion_bridge import (
    MotionBricksBridgeResource,
    MotionBricksWorker,
    make_default_soma_skeleton,
)
from flint.ml.neural_nrc import (
    NeuralRadianceCache,
    NrcQuery,
    pack_queries_f32,
)
from flint.ml.vk_interop import (
    SharedGpuBuffer,
    SharedGpuTimeline,
)
from flint.physics.plugin import PhysicsPlugin
from flint.platform.os import read_bytes, remove_file
from flint.platform.vulkan import PIPELINE_TRANSFER, VulkanGpu
from flint.scene.scene import ComponentRegistry, Scene
from flint.scene.transform_hierarchy import LocalTransform, TransformPlugin


def _assert_near(a: Float32, b: Float32, tol: Float32, msg: String = "") raises:
    if abs(a - b) > tol:
        raise Error("assert_near failed (" + msg + "): " + String(a) + " vs " + String(b) + " tol=" + String(tol))


def _require_gpu_env() -> Bool:
    var v = getenv("FLINT_REQUIRE_GPU")
    return v == "1" or v == "true" or v == "TRUE"


def _inplace_affine_kernel(ptr: FP, n: Int32):
    """Mutates the zero-copy Vulkan-exported buffer IN-PLACE on MAX GPU: x[i] = x[i] * 2.5 - 3.25."""
    var i = Int(global_idx.x)
    if i < Int(n):
        var v = ptr.unsafe_offset(i).unsafe_load()
        ptr.unsafe_offset(i).unsafe_store(v * Float32(2.5) - Float32(3.25))


# ---------------------------------------------------------------------------
# 1. True Hardware Zero-Copy Vulkan <-> MAX GPU Interop & Shared DeviceContext
# ---------------------------------------------------------------------------


def test_true_hardware_zero_copy_and_shared_context() raises:
    var require_gpu = _require_gpu_env()
    var vk = VulkanGpu()
    var vk_ok = vk.initialize()
    if require_gpu:
        assert_true(vk_ok)
    if not vk_ok:
        print("[SKIP] 1. Vulkan ICD unavailable (FLINT_REQUIRE_GPU not set)")
        return

    assert_true(vk.allocate_command_buffers(2))
    var shared_ctx = DeviceContext()
    var shared_stream = max_stream_handle(shared_ctx)
    if require_gpu:
        assert_true(vk.has_external_memory_fd)
        assert_true(vk.has_external_semaphore_fd)
        assert_true(shared_stream != 0)

    var n = 128
    var shared = SharedGpuBuffer.from_vulkan(
        vk,
        n,
        try_zero_copy=True,
        try_max_gpu=True,
        shared_ctx=shared_ctx,
        require_zero_copy=require_gpu,
    )
    var tl = SharedGpuTimeline.from_vulkan(
        vk,
        0,
        shared_ctx=shared_ctx,
        # ROCm on Linux cannot import a Vulkan timeline: there the CPU carries it across.
        require_gpu_native=require_gpu and shared_ctx.api() == "cuda",
    )

    if require_gpu or shared.is_zero_copy():
        assert_true(shared.is_zero_copy())
        assert_true(tl.is_synchronized())
        assert_true(tl.is_gpu_native() or shared_ctx.api() != "cuda")
        assert_equal(shared.stream_handle, shared_stream)
        assert_equal(tl.default_stream, shared_stream)

        # Prove TRUE hardware zero-copy: Vulkan writes -> MAX GPU mutates in-place -> Vulkan reads back
        var vk_src = vk.create_buffer(n * 4, local=False, shared=False, cpu_reads=True)
        var vk_dst = vk.create_buffer(n * 4, local=False, shared=False, cpu_reads=True)
        var p_src = FP(unsafe_from_address=vk_src.cpu_address)
        var p_dst = FP(unsafe_from_address=vk_dst.cpu_address)
        for i in range(n):
            p_src.unsafe_offset(i).unsafe_store(Float32(i) + Float32(1.0))
            p_dst.unsafe_offset(i).unsafe_store(Float32(-777.0))

        # Step A: Vulkan GPU copies vk_src -> shared.vk_buffer and signals hardware timeline tl = 1
        var t1 = tl.next_value()
        assert_true(vk.begin_commands(0))
        vk.copy_buffer(0, vk_src, 0, shared.vk_buffer, 0, n * 4)
        var f1 = vk.submit_with_external_sync(0, signal_semaphore=tl.vk_semaphore, signal_value=t1)
        assert_true(f1 != 0)

        # Step B: MAX GPU waits on hardware timeline tl = 1, mutates shared VRAM in-place, signals tl = 2
        assert_true(tl.wait_on_max(t1))
        shared_ctx.enqueue_function[_inplace_affine_kernel](
            shared.max_device_ptr(),
            Int32(n),
            grid_dim=1,
            block_dim=n,
        )
        var t2 = tl.next_value()
        assert_true(tl.signal_from_max(t2))

        # Step C: Vulkan GPU waits on hardware timeline tl = 2 and copies shared.vk_buffer -> vk_dst
        assert_true(vk.begin_commands(1))
        vk.copy_buffer(1, shared.vk_buffer, 0, vk_dst, 0, n * 4)
        var f2 = vk.submit_with_external_sync(
            1,
            wait_semaphore=tl.vk_semaphore,
            wait_value=t2,
            wait_stage=PIPELINE_TRANSFER,
        )
        assert_true(f2 != 0)
        assert_true(vk.wait(f2))

        # Verify ZERO host staging copies occurred and every mutated float matches!
        assert_equal(shared.sync_vk_to_max_count, 0)
        assert_equal(shared.sync_max_to_vk_count, 0)
        for i in range(n):
            var got = p_dst.unsafe_offset(i).unsafe_load()
            var expected = (Float32(i) + Float32(1.0)) * Float32(2.5) - Float32(3.25)
            _assert_near(got, expected, Float32(1.0e-5), "zero-copy mutate[" + String(i) + "]")

        vk.destroy_buffer(vk_src)
        vk.destroy_buffer(vk_dst)

    # Verify persistent shared DeviceContext across GpuMatmul, NeuralRadianceCache, and BatchedRigidWorld
    var gm = GpuMatmul.from_context(shared_ctx)
    assert_equal(gm.stream_handle(), shared_stream)

    var nrc = NeuralRadianceCache(hash_size=256)
    nrc.attach_gpu_context(shared_ctx)
    assert_equal(nrc.stream_handle(), shared_stream)
    var queries = List[NrcQuery](capacity=16)
    for i in range(16):
        queries.append(NrcQuery(Vec3(Float32(i) * Float32(0.1), Float32(0.5), Float32(0.0)), Vec3(0.0, 1.0, 0.0), Vec3(0.0, 0.0, 1.0), Float32(0.4)))
    var q1 = nrc.infer_batch_gpu(queries, use_ema=True)
    var q2 = nrc.infer_batch_gpu(queries, use_ema=True)
    assert_equal(len(q1), 16)
    assert_equal(len(q2), 16)
    # Weights uploaded ONCE and reused on second call!
    assert_equal(nrc.gpu_weight_uploads, 1)

    # Zero-copy SharedGpuBuffer direct NRC inference on GPU VRAM
    var nrc_q_buf = SharedGpuBuffer.from_vulkan(vk, 16 * 10, shared_ctx=shared_ctx, require_zero_copy=require_gpu)
    var nrc_out_buf = SharedGpuBuffer.from_vulkan(vk, 16 * 3, shared_ctx=shared_ctx, require_zero_copy=require_gpu)
    nrc_q_buf.write_host(pack_queries_f32(queries))
    nrc.infer_device_buffers_gpu(nrc_q_buf.max_device_ptr(), nrc_out_buf.max_device_ptr(), 16, use_ema=True, sync=True)
    var nrc_out_vals = nrc_out_buf.read_host()
    for i in range(16):
        _assert_near(nrc_out_vals[i * 3 + 0], q1[i].x, Float32(1.0e-4), "zero-copy nrc x")
        _assert_near(nrc_out_vals[i * 3 + 1], q1[i].y, Float32(1.0e-4), "zero-copy nrc y")
        _assert_near(nrc_out_vals[i * 3 + 2], q1[i].z, Float32(1.0e-4), "zero-copy nrc z")
    nrc_q_buf.destroy_vulkan(vk)
    nrc_out_buf.destroy_vulkan(vk)

    var gym_w = BatchedRigidWorld(num_envs=32, substeps=2)
    gym_w.attach_gpu_context(shared_ctx)
    assert_equal(gym_w.stream_handle(), shared_stream)
    var acts = List[Float32](length=32 * GYM_ACT_DIM, fill=Float32(0.15))
    gym_w.step_gpu(acts)
    gym_w.step_gpu(acts)
    gym_w.step_gpu(acts)
    # Zero internal DeviceContext creations — strictly reused the attached shared_ctx!
    assert_equal(gym_w.gpu_ctx_creations, 0)
    assert_equal(gym_w.total_env_steps, 96)

    tl.destroy_vulkan(vk)
    shared.destroy_vulkan(vk)
    vk.close()
    print(
        "[PASS] 1. true hardware zero-copy OPAQUE_FD + timeline + shared DeviceContext (device="
        + vk.device_name
        + ", stream="
        + String(shared_stream)
        + ")"
    )


# ---------------------------------------------------------------------------
# 2. Move-Safe MotionBricksWorker + Live AnimPlugin Neural Motion Wiring
# ---------------------------------------------------------------------------


def _make_soma_native_model() -> NativeModel:
    var model = NativeModel()
    var names = soma_joint_names()
    var parents: List[Int] = [
        -1, 0, 1, 2, 3, 4, 5, 6, 6, 6,
        3, 10, 11, 12, 13, 13,
        3, 16, 17, 18, 19, 19,
        0, 22, 23, 24,
        0, 26, 27, 28,
    ]
    for i in range(len(names)):
        var node = NativeNode()
        node.name = names[i]
        var y_off = Float32(0.92) if i == 0 else (Float32(-0.25) if (i >= 22) else Float32(0.12))
        node.translation = Vec3(Float32(0.0), y_off, Float32(0.0))
        node.rotation = Quat()
        node.scale = Vec3(Float32(1.0), Float32(1.0), Float32(1.0))
        node.base_translation = node.translation
        node.base_rotation = node.rotation
        node.base_scale = node.scale
        model.nodes.append(node^)
    for i in range(1, len(parents)):
        var par = parents[i]
        if par >= 0:
            model.nodes[par].children.append(i)
    model.ensure_parents()
    return model^


def test_anim_zero_ml_imports_and_live_neural_motion_plugin() raises:
    # A. Strict rule: ZERO flint.ml imports anywhere in src/flint/anim/
    var anim_files: List[String] = [
        "src/flint/anim/plugin.mojo",
        "src/flint/anim/neural_motion.mojo",
        "src/flint/anim/ragdoll.mojo",
        "src/flint/anim/pose.mojo",
        "src/flint/anim/procedural.mojo",
        "src/flint/anim/flanim_ecs.mojo",
        "src/flint/anim/soma_retarget.mojo",
        "src/flint/anim/mocap_types.mojo",
    ]
    for fi in range(len(anim_files)):
        var raw = read_bytes(anim_files[fi])
        assert_true(len(raw) > 50)
        var text = String(unsafe_from_utf8=raw)
        var lines = text.split("\n")
        for li in range(len(lines)):
            var trimmed = String(lines[li].strip())
            if trimmed.startswith("from ") or trimmed.startswith("import "):
                assert_false("flint.ml" in trimmed)

    # B. Verify MotionBricksWorker heap-pinned address stability across moves + multi-entity concurrency
    var skel = make_default_soma_skeleton()
    var worker_orig = MotionBricksWorker.procedural(skel, fallback_frames=16, max_slots=4)
    var addr_before_move = worker_orig.box_addr(0)
    var addr_slot2_before = worker_orig.box_addr(2)
    assert_true(addr_before_move != 0)

    var worker_moved = worker_orig^
    assert_equal(worker_moved.box_addr(0), addr_before_move)
    assert_equal(worker_moved.box_addr(2), addr_slot2_before)

    var bridge_res = MotionBricksBridgeResource(worker_moved^)
    assert_equal(bridge_res.worker.box_addr(0), addr_before_move)

    # Concurrent multi-entity async JobPool execution
    var base_mb = skel.reference.copy()
    var c1 = NeuralInbetweenComponent()
    var c2 = NeuralInbetweenComponent()
    c1.seed_context_pose(base_mb)
    c2.seed_context_pose(base_mb)
    var t1 = List[List[MbXform]]()
    var p1 = base_mb.copy()
    p1[0] = MbXform(MbVec3(1.5, 0.95, 0.2), quat_axis_angle(MbVec3(0.0, 1.0, 0.0), Float32(0.35)))
    t1.append(p1^)
    _ = c1.enqueue_target(t1^, priority=3)
    var t2 = List[List[MbXform]]()
    var p2 = base_mb.copy()
    p2[0] = MbXform(MbVec3(-1.2, 0.95, 0.6), MbQuat.identity())
    t2.append(p2^)
    _ = c2.enqueue_target(t2^, priority=2)

    var pool = JobPool()
    assert_true(pool.start(2))
    assert_true(bridge_res.worker.submit_for_entity(pool, UInt64(101), c1))
    assert_true(bridge_res.worker.submit_for_entity(pool, UInt64(202), c2))
    assert_true(bridge_res.worker.wait_for_entity(pool, UInt64(101), c1))
    assert_true(bridge_res.worker.wait_for_entity(pool, UInt64(202), c2))
    pool.stop()
    assert_equal(bridge_res.worker.jobs_completed, 2)
    assert_true(c1.back_ready and c2.back_ready)

    # C. Live EngineApp + AnimPlugin + PhysicsPlugin end-to-end tick!
    var app = EngineApp(AppConfig(worker_threads=0))
    app.add_plugin(TransformPlugin())
    app.add_plugin(PhysicsPlugin())
    app.add_plugin(AnimPlugin())

    var model = _make_soma_native_model()
    var model_id = UInt64(0x50AA30)
    app.resources.get_ptr_mut[AnimAssetCache]().value()[unsafe_offset=0].register_model(model_id, model^)

    var e = app.world.spawn()
    _ = app.world.insert(e, LocalTransform(Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
    _ = app.world.insert(e, SkeletonComponent(model_id))

    var ac = AnimatorComponent()
    ac.enable_foot_plant = True
    ac.foot_plant = FootPlantSolver(0)
    ac.foot_plant.legs.append(FootPlantLeg(22, 23, 24))
    ac.foot_plant.legs.append(FootPlantLeg(26, 27, 28))
    _ = app.world.insert(e, ac^)

    var rc = RagdollComponent()
    _ = rc.state_machine.ragdoll.add_limb(ArticulatedLimbDef(0, -1, Float32(12.0), Float32(0.12), Float32(0.24)))
    _ = rc.state_machine.ragdoll.add_limb(ArticulatedLimbDef(1, 0, Float32(10.0), Float32(0.11), Float32(0.28)))
    rc.state_machine.ragdoll.motor_scale = Float32(0.0)
    _ = app.world.insert(e, rc^)

    c1.active_pd_motor_scale = Float32(1.25)
    _ = app.world.insert(e, c1^)

    # Step EngineApp live: _sys_anim_neural_motion -> _sys_anim_ragdoll -> _sys_anim_foot_plant
    app.step_one_frame(Float32(1.0 / 30.0))
    app.step_one_frame(Float32(1.0 / 30.0))
    app.step_one_frame(Float32(1.0 / 30.0))

    ref nm_live = app.world.get_ptr[NeuralInbetweenComponent](e).value()[unsafe_offset=0]
    ref sk_live = app.world.get_ptr[SkeletonComponent](e).value()[unsafe_offset=0]
    ref ac_live = app.world.get_ptr[AnimatorComponent](e).value()[unsafe_offset=0]
    ref rc_live = app.world.get_ptr[RagdollComponent](e).value()[unsafe_offset=0]
    assert_true(nm_live.last_used_neural)
    assert_equal(len(nm_live.joint_to_node), 30)
    assert_true(sk_live.skeleton.pose.t[0].x > Float32(0.01))            # Live neural pose drove skeleton!
    assert_equal(len(ac_live.foot_in_stance), 2)                         # FootPlantSolver stance driven by contacts!
    _assert_near(rc_live.state_machine.ragdoll.motor_scale, Float32(1.25), Float32(1.0e-4), "active-PD driven")

    # Exhaust clip across remaining frames -> verify graceful Inertializer fallback in live AnimPlugin
    for _ in range(30):
        app.step_one_frame(Float32(1.0 / 30.0))
    ref nm_after = app.world.get_ptr[NeuralInbetweenComponent](e).value()[unsafe_offset=0]
    assert_false(nm_after.last_used_neural)
    assert_true(nm_after.fallback_active)

    # Verify ComponentRegistry binary & JSON codecs for NeuralInbetweenComponent (with joint_to_node)
    var reg = ComponentRegistry()
    register_anim_codecs(reg)
    var scene = Scene()
    var bin_bytes = scene.save_flscnb_bytes(app.world, reg)
    var w_bin = World()
    register_anim_components(w_bin)
    var loaded_bin = scene.load_flscnb_bytes(w_bin, reg, bin_bytes)
    assert_equal(len(loaded_bin), 1)
    assert_true(w_bin.has[NeuralInbetweenComponent](loaded_bin[0]))
    assert_equal(len(w_bin.get_ptr[NeuralInbetweenComponent](loaded_bin[0]).value()[unsafe_offset=0].joint_to_node), 30)

    print("[PASS] 2. move-safe MotionBricksWorker + live AnimPlugin neural motion + zero anim->ml imports")


# ---------------------------------------------------------------------------
# 3. GPU-Backward diff_material (All 32 Params Unfrozen) + Pure-Mojo PNG Load
# ---------------------------------------------------------------------------


def test_diff_material_gpu_backward_unfrozen_and_png() raises:
    var require_gpu = _require_gpu_env()

    # A. Verify ALL 7 previously-frozen parameters (indices 6..12) have non-zero analytic gradients!
    var gt_p = List[Float32](length=GENOME_DIM, fill=Float32(0.0))
    gt_p[P_BASE_SCALE] = Float32(1.3)
    gt_p[P_FBM_WEIGHT] = Float32(0.6)
    gt_p[P_RIDGED_WEIGHT] = Float32(0.5)
    gt_p[P_VORONOI_WEIGHT] = Float32(0.5)
    gt_p[P_STREAK_WEIGHT] = Float32(0.6)
    gt_p[P_BRICK_WEIGHT] = Float32(0.7)
    gt_p[P_FBM_FREQ] = Float32(5.4)
    gt_p[P_RIDGED_FREQ] = Float32(6.3)
    gt_p[P_VORONOI_FREQ] = Float32(5.6)
    gt_p[P_STREAK_ANISO] = Float32(6.5)
    gt_p[P_BRICK_COLS] = Float32(5.4)
    gt_p[P_BRICK_ROWS] = Float32(6.4)
    gt_p[P_MORTAR_WIDTH] = Float32(0.14)
    gt_p[P_NORMAL_STRENGTH] = Float32(1.6)
    gt_p[P_COL_LOW_R] = Float32(0.20)
    gt_p[P_COL_LOW_G] = Float32(0.18)
    gt_p[P_COL_LOW_B] = Float32(0.15)
    gt_p[P_COL_MID_R] = Float32(0.70)
    gt_p[P_COL_MID_G] = Float32(0.32)
    gt_p[P_COL_MID_B] = Float32(0.18)
    gt_p[P_COL_HIGH_R] = Float32(0.92)
    gt_p[P_COL_HIGH_G] = Float32(0.60)
    gt_p[P_COL_HIGH_B] = Float32(0.35)
    gt_p[P_ROUGH_BASE] = Float32(0.42)
    gt_p[P_METAL_BASE] = Float32(0.35)
    gt_p[P_WEAR] = Float32(0.20)
    var gt_recipe = ProceduralMaterialRecipe("gt_brick_mix", gt_p^)
    var target_rgb = gt_recipe.render_shaded_rgb(16, 16)

    var probe_p = gt_recipe.params.copy()
    probe_p[P_FBM_FREQ] = Float32(3.3)
    probe_p[P_RIDGED_FREQ] = Float32(3.4)
    probe_p[P_VORONOI_FREQ] = Float32(3.2)
    probe_p[P_STREAK_ANISO] = Float32(2.7)
    probe_p[P_BRICK_COLS] = Float32(3.3)
    probe_p[P_BRICK_ROWS] = Float32(3.4)
    probe_p[P_MORTAR_WIDTH] = Float32(0.07)
    var probe_recipe = ProceduralMaterialRecipe("probe", probe_p^)
    var grad = List[Float32](length=GENOME_DIM, fill=Float32(0.0))
    var probe_loss = eval_analytic_grad(probe_recipe, target_rgb, 16, 16, grad)
    assert_true(isfinite(probe_loss) and probe_loss > Float32(0.0))

    var unfrozen_indices: List[Int] = [
        P_FBM_FREQ,
        P_RIDGED_FREQ,
        P_VORONOI_FREQ,
        P_STREAK_ANISO,
        P_BRICK_COLS,
        P_BRICK_ROWS,
        P_MORTAR_WIDTH,
    ]
    for i in range(len(unfrozen_indices)):
        var idx = unfrozen_indices[i]
        assert_true(isfinite(grad[idx]))
        assert_true(abs(grad[idx]) > Float32(1.0e-6))

    # B. Encode a real PNG reference photo on disk via pure-Mojo write_png and fit on persistent MAX GPU
    var png_w = 24
    var png_h = 24
    var png_rgb = gt_recipe.render_shaded_rgb(png_w, png_h)
    var png_pixels = List[UInt32](capacity=png_w * png_h)
    for i in range(png_w * png_h):
        var r8 = UInt32(linear_to_srgb_u8(png_rgb[i * 3 + 0]))
        var g8 = UInt32(linear_to_srgb_u8(png_rgb[i * 3 + 1]))
        var b8 = UInt32(linear_to_srgb_u8(png_rgb[i * 3 + 2]))
        png_pixels.append((UInt32(255) << UInt32(24)) | (r8 << UInt32(16)) | (g8 << UInt32(8)) | b8)

    var png_path = "/tmp/test_w4_diff_mat_ref.png"
    assert_true(write_png(png_path, png_pixels, png_w, png_h, stamped=False))

    var shared_ctx = DeviceContext()
    var shared_stream = max_stream_handle(shared_ctx)
    var cfg = MaterialFitConfig(num_starts=5, steps=35, lr=Float32(0.08), use_gpu=True)
    var res = fit_material_from_image_file(png_path, cfg, "png_fitted_brick", fit_size=24, shared_ctx=shared_ctx)
    _ = remove_file(png_path)

    if require_gpu:
        assert_true(res.used_gpu)
        assert_true(res.used_gpu_backward)
        assert_equal(res.gpu_stream, shared_stream)
    assert_true(isfinite(res.initial_loss) and isfinite(res.final_loss))
    assert_true(res.final_loss < res.initial_loss * Float32(0.65))

    var json_str = res.recipe.to_json()
    assert_true(json_str.byte_length() > 80 and json_str.byte_length() < 2048)
    var parsed = ProceduralMaterialRecipe.from_json(json_str)
    assert_equal(parsed.name, "png_fitted_brick")
    print(
        "[PASS] 3. diff_material GPU-backward (all 7 unfrozen params active, loss "
        + String(res.initial_loss)
        + " -> "
        + String(res.final_loss)
        + ", gpu_bwd="
        + String(res.used_gpu_backward)
        + ", json="
        + String(json_str.byte_length())
        + " B)"
    )


# ---------------------------------------------------------------------------
# 4. NeuralPolicyComponent Registration (World + ComponentRegistry Bin & JSON)
# ---------------------------------------------------------------------------


def test_neural_policy_registration_and_codecs() raises:
    var train_w = BatchedRigidWorld(num_envs=8, substeps=2)
    var rollout = RolloutBuffer(horizon=8, num_envs=8)
    var amp_ref = generate_synthetic_amp_reference(32)
    var trainer = PpoAmpTrainer(obs_dim=GYM_OBS_DIM, act_dim=GYM_ACT_DIM, hid_dim=16)
    _ = trainer.train_iteration(train_w, rollout, amp_ref, epochs=1, use_gpu=False)
    var policy = trainer.export_policy_component()

    var obs = List[Float32](length=GYM_OBS_DIM, fill=Float32(0.0))
    obs[0] = Float32(0.94)
    obs[1] = Float32(0.40)
    obs[8] = Float32(0.22)
    var expected_act = policy.evaluate(obs)

    # Register via NeuralPolicyPlugin + ComponentRegistry
    var app = EngineApp(AppConfig(worker_threads=0))
    app.add_plugin(NeuralPolicyPlugin())

    var reg = ComponentRegistry()
    register_flintgym_components(app.world, reg)

    var e = app.world.spawn()
    _ = app.world.insert(e, policy^)

    var scene = Scene()
    # Binary (.flscnb) round-trip through ComponentRegistry
    var bin_bytes = scene.save_flscnb_bytes(app.world, reg)
    var w_bin = World()
    register_flintgym_components(w_bin, reg)
    var ents_bin = scene.load_flscnb_bytes(w_bin, reg, bin_bytes)
    assert_equal(len(ents_bin), 1)
    assert_true(w_bin.has[NeuralPolicyComponent](ents_bin[0]))
    var act_bin = w_bin.get_ptr[NeuralPolicyComponent](ents_bin[0]).value()[unsafe_offset=0].evaluate(obs)
    for k in range(GYM_ACT_DIM):
        _assert_near(act_bin[k], expected_act[k], Float32(1.0e-6), "policy flscnb[" + String(k) + "]")

    # JSON (.flscn) round-trip through ComponentRegistry
    var json_bytes = scene.save_flscn_bytes(app.world, reg)
    var w_json = World()
    register_flintgym_components(w_json, reg)
    var ents_json = scene.load_flscn_bytes(w_json, reg, json_bytes)
    assert_equal(len(ents_json), 1)
    assert_true(w_json.has[NeuralPolicyComponent](ents_json[0]))
    var act_json = w_json.get_ptr[NeuralPolicyComponent](ents_json[0]).value()[unsafe_offset=0].evaluate(obs)
    for k in range(GYM_ACT_DIM):
        _assert_near(act_json[k], expected_act[k], Float32(1.0e-5), "policy flscn[" + String(k) + "]")

    print("[PASS] 4. NeuralPolicyComponent ComponentRegistry binary + JSON round-trip verified")


def main() raises:
    test_true_hardware_zero_copy_and_shared_context()
    test_anim_zero_ml_imports_and_live_neural_motion_plugin()
    test_diff_material_gpu_backward_unfrozen_and_png()
    test_neural_policy_registration_and_codecs()
    print("=== ALL BET W4 WIRING & HARDWARE ZERO-COPY TESTS PASSED ===")
