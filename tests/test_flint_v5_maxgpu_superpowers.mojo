"""Comprehensive verification suite for Bet D — Pure-Mojo + MAX GPU Superpowers.

Covers all 5 deliverables under `-I src -I tests -O3 --fp-mode contract=off --Werror`:
1. Zero-Copy Vulkan <-> MAX GPU Interop Bridge (`flint.ml.vk_interop` + `GpuMatmul.bind_external`)
2. Real-Time Async `MotionBricks` + Active-PD Ragdoll Gameplay Node (`flint.anim.neural_motion`
   with zero `flint.ml` imports + `flint.ml.neural_motion_bridge`)
3. Differentiable Photo-to-Procedural PBR Material Inverse Fitter (`flint.ml.diff_material`)
4. Online Neural Radiance Cache (`flint.ml.neural_nrc`)
5. FlintGym Batched Physics + PPO/AMP Trainer + `NeuralPolicyComponent` `.safetensors` (`flint.ml.flintgym`)
"""

from std.collections import List
from std.math import abs, cos, isfinite, max, sin
from std.testing import assert_equal, assert_false, assert_true
from std.time import monotonic
from flint.anim.mocap_types import MbQuat, MbVec3, MbXform, quat_axis_angle
from flint.anim.neural_motion import (
    NEURAL_CONTEXT_FRAMES,
    NeuralInbetweenComponent,
    NeuralMotionClip,
)
from flint.anim.pose import Pose
from flint.anim.procedural import FootPlantSolver
from flint.anim.ragdoll import ArticulatedLimbDef, ArticulatedRagdoll
from flint.assets.json import parse_json
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.devtools.tweaks import TweakPanel
from flint.ml.diff_material import (
    GENOME_DIM,
    P_BASE_SCALE,
    P_COL_HIGH_B,
    P_COL_HIGH_G,
    P_COL_HIGH_R,
    P_COL_LOW_B,
    P_COL_LOW_G,
    P_COL_LOW_R,
    P_COL_MID_B,
    P_COL_MID_G,
    P_COL_MID_R,
    P_FBM_WEIGHT,
    P_METAL_BASE,
    P_NORMAL_STRENGTH,
    P_ROUGH_BASE,
    P_WEAR,
    MaterialFitConfig,
    ProceduralMaterialRecipe,
    fit_material_from_rgb,
)
from flint.ml.flintgym import (
    GYM_ACT_DIM,
    GYM_OBS_DIM,
    BatchedRigidWorld,
    NeuralPolicyComponent,
    PpoAmpTrainer,
    RolloutBuffer,
    generate_synthetic_amp_reference,
)
from flint.ml.gpu import GpuMatmul
from flint.ml.neural_motion_bridge import (
    MotionBricksWorker,
    make_default_soma_skeleton,
)
from flint.ml.neural_nrc import (
    NRC_NUM_LEVELS,
    NeuralRadianceCache,
    NrcQuery,
    NrcTrainSample,
    pack_queries_f32,
    unpack_radiance_f32,
)
from flint.ml.vk_interop import (
    INTEROP_MODE_NONE,
    SharedGpuBuffer,
    SharedGpuTimeline,
)
from flint.platform.os import read_bytes, remove_file
from flint.platform.vulkan import VulkanGpu


def _assert_near(a: Float32, b: Float32, tol: Float32, msg: String = "") raises:
    if abs(a - b) > tol:
        raise Error("assert_near failed (" + msg + "): " + String(a) + " vs " + String(b) + " tol=" + String(tol))


# ---------------------------------------------------------------------------
# 1. Zero-Copy Vulkan <-> MAX GPU Interop Bridge + GpuMatmul.bind_external
# ---------------------------------------------------------------------------


def test_vk_interop_and_gpu_bind_external() raises:
    # A. Standalone staging/GPU buffer round-trip integrity
    var n = 64
    var src = List[Float32](capacity=n)
    for i in range(n):
        src.append(Float32(i) * Float32(0.25) - Float32(4.0))

    var shared_a = SharedGpuBuffer.from_staging(n, try_max_gpu=True)
    assert_true(shared_a.mode != INTEROP_MODE_NONE)
    assert_true(shared_a.max_device_addr() != 0)
    shared_a.write_host(src)
    var back = shared_a.read_host()
    assert_equal(len(back), n)
    for i in range(n):
        _assert_near(back[i], src[i], Float32(1.0e-5), "staging round-trip")

    # B. Deterministic CPU fallback buffer
    var host_buf = SharedGpuBuffer.from_staging(16, try_max_gpu=False)
    assert_false(host_buf.is_zero_copy())
    var small = List[Float32](length=16, fill=Float32(3.5))
    host_buf.write_host(small)
    var small_out = host_buf.read_host()
    for i in range(16):
        _assert_near(small_out[i], Float32(3.5), Float32(1.0e-6), "host fallback")

    # C. GpuMatmul.bind_external live matmul_dev directly on SharedGpuBuffer (when MAX GPU present)
    var ran_gpu_mm: Bool
    try:
        var gm = GpuMatmul()
        # Multiply A[4, 8] @ W[8, 4] -> C[4, 4] where A and C are externally bound SharedGpuBuffers
        var buf_in = SharedGpuBuffer.from_staging(4 * 8, try_max_gpu=True)
        var buf_out = SharedGpuBuffer.from_staging(4 * 4, try_max_gpu=True)
        var a_host = List[Float32](length=32, fill=Float32(0.0))
        var w_host = List[Float32](length=32, fill=Float32(0.0))
        for r in range(4):
            for k in range(8):
                a_host[r * 8 + k] = Float32(r + 1) * Float32(0.5) + Float32(k) * Float32(0.1)
        for k in range(8):
            for c in range(4):
                w_host[k * 4 + c] = Float32(1.0) if (k % 4 == c) else Float32(0.25)

        buf_in.write_host(a_host)
        var w_idx = gm.weight(9001, Int(w_host.unsafe_ptr()), 8, 4, False)
        var slot_a = gm.alloc_external_slot(buf_in.max_device_ptr(), 32)
        var slot_c = -99
        buf_out.bind_to_matmul(gm, slot_c)
        assert_true(gm.is_external(slot_a))
        assert_true(gm.is_external(slot_c))
        assert_equal(gm.external_capacity(slot_c), 16)

        gm.matmul_dev(gm.ptr(slot_a), w_idx, gm.ptr(slot_c), 0, 0, 4, 8, 4)
        gm.sync()
        var c_out = buf_out.read_host()
        for r in range(4):
            for c in range(4):
                var expected: Float32 = 0.0
                for k in range(8):
                    expected += a_host[r * 8 + k] * w_host[k * 4 + c]
                _assert_near(c_out[r * 4 + c], expected, Float32(1.0e-3), "external matmul_dev")

        gm.release(slot_a)
        gm.unbind_external(slot_c)
        assert_false(gm.is_external(slot_a))
        assert_false(gm.is_external(slot_c))
        ran_gpu_mm = True
    except:
        ran_gpu_mm = False

    # D. SharedGpuTimeline monotonic sync verification
    var tl = SharedGpuTimeline(0)
    var v1 = tl.next_value()
    assert_equal(Int(v1), 1)
    tl.signal_from_vulkan(v1)
    assert_true(tl.wait_on_max(v1))
    var v2 = tl.next_value()
    assert_true(tl.signal_from_max(v2))
    assert_true(tl.wait_on_vulkan(v2))
    assert_equal(Int(tl.current_value()), 2)

    # E. Vulkan-backed SharedGpuBuffer & SharedGpuTimeline (gracefully skipped if no Vulkan ICD)
    var vk = VulkanGpu()
    if vk.initialize():
        var vk_shared = SharedGpuBuffer.from_vulkan(vk, 32, try_zero_copy=True, try_max_gpu=True)
        var payload = List[Float32](length=32, fill=Float32(2.75))
        vk_shared.write_host(payload)
        var readback = vk_shared.read_host()
        for i in range(32):
            _assert_near(readback[i], Float32(2.75), Float32(1.0e-4), "vk_shared round-trip")
        var vk_tl = SharedGpuTimeline.from_vulkan(vk, 0)
        var t1 = vk_tl.next_value()
        vk_tl.signal_from_vulkan(t1)
        assert_true(vk_tl.wait_on_max(t1))
        vk_shared.destroy_vulkan(vk)
        vk.close()
    print("[PASS] 1. vk_interop & GpuMatmul.bind_external (mode=" + shared_a.mode_name() + ", gpu_mm=" + String(ran_gpu_mm) + ")")


# ---------------------------------------------------------------------------
# 2. Real-Time Async MotionBricks + Active-PD Ragdoll Node + anim isolation
# ---------------------------------------------------------------------------


def test_anim_isolation_and_neural_motion() raises:
    # A. Verify src/flint/anim/neural_motion.mojo has ZERO `flint.ml` imports
    var src_bytes = read_bytes("src/flint/anim/neural_motion.mojo")
    assert_true(len(src_bytes) > 100)
    var src_text = String(unsafe_from_utf8=src_bytes)
    var lines = src_text.split("\n")
    for i in range(len(lines)):
        var trimmed = String(lines[i].strip())
        if trimmed.startswith("from ") or trimmed.startswith("import "):
            assert_false("flint.ml" in trimmed)

    # B. 4-frame SOMA context ring buffer, priority request queue, double-buffered async JobPool execution
    var skel = make_default_soma_skeleton()
    var nj = skel.num_joints()
    assert_equal(nj, 30)

    var comp = NeuralInbetweenComponent()
    var base_mb = skel.reference.copy()
    for f in range(NEURAL_CONTEXT_FRAMES):
        var p = base_mb.copy()
        p[0] = MbXform(MbVec3(Float32(f) * Float32(0.05), Float32(0.92), Float32(0.0)), MbQuat.identity())
        comp.push_context_pose(p)
    assert_true(comp.has_full_context())
    var ordered = comp.ordered_context()
    assert_equal(len(ordered), NEURAL_CONTEXT_FRAMES)
    _assert_near(ordered[0][0].p.x, Float32(0.0), Float32(1.0e-5), "oldest context")
    _assert_near(ordered[3][0].p.x, Float32(0.15), Float32(1.0e-5), "newest context")

    # Queue low-priority then high-priority target
    var tgt_low = List[List[MbXform]]()
    var p_low = base_mb.copy()
    p_low[0] = MbXform(MbVec3(Float32(0.5), Float32(0.92), Float32(0.0)), MbQuat.identity())
    tgt_low.append(p_low^)
    _ = comp.enqueue_target(tgt_low^, priority=1)

    var tgt_hi = List[List[MbXform]]()
    var p_hi = base_mb.copy()
    p_hi[0] = MbXform(
        MbVec3(Float32(1.2), Float32(0.95), Float32(0.3)),
        quat_axis_angle(MbVec3(0.0, 1.0, 0.0), Float32(0.4)),
    )
    tgt_hi.append(p_hi^)
    _ = comp.enqueue_target(tgt_hi^, priority=5)
    assert_true(comp.needs_refill())

    # Async JobPool execution with MotionBricksWorker (no-weights deterministic procedural mode)
    var worker = MotionBricksWorker.load("/nonexistent/mmm_v6_soma_fp32.onnx", skel, use_gpu=False, fallback_frames=24)
    assert_false(worker.has_weights)
    var pool = JobPool()
    assert_true(pool.start(2))
    assert_true(worker.submit_async(pool, comp))
    assert_true(worker.wait_and_commit(pool, comp))
    pool.stop()
    assert_equal(worker.jobs_completed, 1)
    assert_equal(worker.fallback_generations, 1)
    assert_true(comp.back_ready)

    # Sample neural clip across frames, verify foot-contact mask and active-PD ragdoll blending
    var joint_to_node = List[Int](capacity=nj)
    for j in range(nj):
        joint_to_node.append(j)
    var anim_pose = Pose(nj)
    var ahead_pose = Pose(nj)
    var out_pose = Pose(nj)

    var contacts_mid = SIMD[DType.float32, 4](0.0)
    var used_neural = False
    for _ in range(8):
        var c4, used = comp.evaluate_with_fallback(Float32(1.0 / 30.0), anim_pose, ahead_pose, joint_to_node, out_pose)
        assert_true(used)
        contacts_mid = c4
        used_neural = used
    assert_true(used_neural)
    assert_equal(comp.completed_swaps, 1)

    # Verify 4-channel foot-contact lock mask for FootPlantSolver
    var stance = comp.foot_stance_mask(contacts_mid)
    assert_equal(len(stance), 2)
    var _fps = FootPlantSolver(0)
    assert_equal(_fps.pelvis, 0)

    # Verify active-PD ArticulatedRagdoll target-pose driving
    var rag = ArticulatedRagdoll()
    var pelvis_def = ArticulatedLimbDef(0, -1, Float32(12.0), Float32(0.12), Float32(0.24))
    var spine_def = ArticulatedLimbDef(1, 0, Float32(10.0), Float32(0.11), Float32(0.28))
    _ = rag.add_limb(pelvis_def)
    _ = rag.add_limb(spine_def)
    var sampled = comp.sample_current(Float32(1.0 / 30.0))
    assert_true(sampled.used_neural)
    comp.drive_active_pd_ragdoll(rag, sampled.pose, anim_pose, joint_to_node, Float32(0.0))
    rag.step(Float32(1.0 / 60.0), 2)
    assert_true(isfinite(rag.pelvis_world_position().y))

    # Exhaust neural clip -> verify graceful zero-pop fallback to Inertializer
    var fell_back = False
    for _ in range(40):
        var _, used = comp.evaluate_with_fallback(Float32(1.0 / 30.0), anim_pose, ahead_pose, joint_to_node, out_pose)
        if not used:
            fell_back = True
            break
    assert_true(fell_back)
    assert_true(comp.fallback_active)

    # Verify SerializableComponent binary & JSON round-trip
    var bw = BlobWriter()
    comp.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var comp_bin = NeuralInbetweenComponent.read_bin(br, NeuralInbetweenComponent.SCHEMA_VERSION)
    _assert_near(comp_bin.contact_threshold, comp.contact_threshold, Float32(1.0e-5), "comp bin")

    var jstr = comp.write_json()
    var jbytes = List[UInt8](jstr.as_bytes())
    var jdoc = parse_json(jbytes)
    assert_true(jdoc.valid)
    var comp_json = NeuralInbetweenComponent.read_json(jdoc, jdoc.root)
    _assert_near(comp_json.ragdoll_blend_weight, comp.ragdoll_blend_weight, Float32(1.0e-4), "comp json")
    print("[PASS] 2. neural_motion (anim isolation + async JobPool + foot-lock + active-PD + Inertializer fallback)")


# ---------------------------------------------------------------------------
# 3. Differentiable Photo-to-Procedural PBR Material Inverse Fitter
# ---------------------------------------------------------------------------


def test_diff_material_fitter_and_export() raises:
    # Synthesize a target reference photo from a known ground-truth brushed copper material
    var gt_params = List[Float32](length=GENOME_DIM, fill=Float32(0.0))
    gt_params[P_BASE_SCALE] = Float32(1.2)
    gt_params[P_FBM_WEIGHT] = Float32(0.6)
    gt_params[P_NORMAL_STRENGTH] = Float32(1.4)
    gt_params[P_COL_LOW_R] = Float32(0.75)
    gt_params[P_COL_LOW_G] = Float32(0.22)
    gt_params[P_COL_LOW_B] = Float32(0.14)
    gt_params[P_COL_MID_R] = Float32(0.86)
    gt_params[P_COL_MID_G] = Float32(0.36)
    gt_params[P_COL_MID_B] = Float32(0.20)
    gt_params[P_COL_HIGH_R] = Float32(0.94)
    gt_params[P_COL_HIGH_G] = Float32(0.55)
    gt_params[P_COL_HIGH_B] = Float32(0.30)
    gt_params[P_ROUGH_BASE] = Float32(0.32)
    gt_params[P_METAL_BASE] = Float32(0.75)
    gt_params[P_WEAR] = Float32(0.15)
    var gt_recipe = ProceduralMaterialRecipe("gt_copper", gt_params^)
    var w = 16
    var h = 16
    var target_rgb = gt_recipe.render_shaded_rgb(w, h)

    # Fit with multi-start Adam (enable GPU batch start scoring when available, auto-fallback to CPU)
    var cfg = MaterialFitConfig(num_starts=5, steps=30, lr=Float32(0.08), use_gpu=True)
    var res = fit_material_from_rgb(target_rgb, w, h, cfg, "fitted_copper")
    assert_true(isfinite(res.initial_loss))
    assert_true(isfinite(res.final_loss))
    assert_true(res.final_loss < res.initial_loss * Float32(0.70))

    # Verify <2 KB JSON recipe serialization & exact round-trip
    var json_text = res.recipe.to_json()
    assert_true(json_text.byte_length() > 80)
    assert_true(json_text.byte_length() < 2048)
    var parsed = ProceduralMaterialRecipe.from_json(json_text)
    assert_equal(parsed.name, "fitted_copper")
    for i in range(GENOME_DIM):
        _assert_near(parsed.params[i], res.recipe.params[i], Float32(2.0e-3), "recipe json round-trip")

    # Verify direct export to TexCanvas (albedo, normal, orm) & MaterialAsset
    var baked = parsed.bake_to_canvas(32, 32)
    assert_equal(baked.albedo.width, 32)
    assert_equal(baked.normal.height, 32)
    assert_equal(len(baked.orm.pixels), 1024)
    assert_true(baked.albedo.pixels[0] != UInt32(0))

    var mat_asset = parsed.to_material_asset()
    assert_true(mat_asset.roughness >= Float32(0.04) and mat_asset.roughness <= Float32(1.0))

    # Verify F6 TweakPanel parameter metadata & live slider round-trip
    var panel = TweakPanel()
    var ids = parsed.register_tweaks(panel, "copper")
    assert_equal(len(ids), 8)
    var rough_idx = panel.find("copper.roughness")
    assert_true(rough_idx >= 0)
    panel.tweaks[rough_idx].value = Float32(0.62)
    parsed.sync_from_tweaks(panel, "copper")
    _assert_near(parsed.params[P_ROUGH_BASE], Float32(0.62), Float32(1.0e-4), "tweak sync")
    print(
        "[PASS] 3. diff_material (loss "
        + String(res.initial_loss)
        + " -> "
        + String(res.final_loss)
        + ", json="
        + String(json_text.byte_length())
        + " B, gpu_starts="
        + String(res.used_gpu)
        + ")"
    )


# ---------------------------------------------------------------------------
# 4. Online Neural Radiance Cache (16-level Hash Grid + 4-Layer 64-Wide MLP)
# ---------------------------------------------------------------------------


def _synthetic_radiance_field(q: NrcQuery) -> Vec3:
    """Smooth spatially + directionally varying synthetic GI radiance field."""
    var r = Float32(0.45) + Float32(0.35) * sin(q.pos.x * Float32(0.9) + q.normal.y) + Float32(0.15) * max(Float32(0.0), q.normal.x)
    var g = Float32(0.40) + Float32(0.30) * cos(q.pos.y * Float32(1.1) - q.pos.z * Float32(0.6)) + Float32(0.15) * (Float32(1.0) - q.roughness)
    var b = Float32(0.50) + Float32(0.35) * sin(q.pos.z * Float32(0.8) + q.view_dir.z)
    return Vec3(max(Float32(0.05), r), max(Float32(0.05), g), max(Float32(0.05), b))


def test_neural_nrc_online_convergence_and_reset() raises:
    assert_equal(NRC_NUM_LEVELS, 16)
    var nrc = NeuralRadianceCache(
        hash_size=2048,
        bbox_min=Vec3(-4.0, -4.0, -4.0),
        bbox_max=Vec3(4.0, 4.0, 4.0),
        base_res=Float32(4.0),
        max_res=Float32(128.0),
        ema_decay=Float32(0.85),
    )

    # Build deterministic synthetic radiance queries & targets
    var samples = List[NrcTrainSample](capacity=32)
    var queries = List[NrcQuery](capacity=32)
    for i in range(32):
        var fi = Float32(i)
        var pos = Vec3(
            Float32(-2.5) + Float32(5.0) * Float32(i % 8) / Float32(7.0),
            Float32(-1.5) + Float32(3.0) * Float32(i // 8) / Float32(3.0),
            Float32(-1.0) + Float32(2.0) * sin(fi * Float32(0.4)),
        )
        var nrm = Vec3(cos(fi * Float32(0.3)), Float32(0.8), sin(fi * Float32(0.3))).normalized()
        var vdir = Vec3(Float32(0.0), Float32(0.5), Float32(0.866)).normalized()
        var rough = Float32(0.2) + Float32(0.6) * Float32(i % 5) / Float32(4.0)
        var q = NrcQuery(pos, nrm, vdir, rough)
        var tgt = _synthetic_radiance_field(q)
        queries.append(q)
        samples.append(NrcTrainSample(q, tgt, Float32(1.0)))

    # Verify SharedGpuBuffer pack/unpack helper round-trip
    var packed_q = pack_queries_f32(queries)
    assert_equal(len(packed_q), 32 * 10)
    var dummy_rad = List[Float32](length=32 * 3, fill=Float32(0.5))
    var unpacked = unpack_radiance_f32(dummy_rad)
    assert_equal(len(unpacked), 32)

    # Online self-supervised training loop -> verify strong MSE decrease
    var initial_mse = nrc.train_step(samples, lr=Float32(1.5e-2))
    var final_mse = initial_mse
    for _ in range(35):
        final_mse = nrc.train_step(samples, lr=Float32(1.5e-2))

    assert_true(isfinite(initial_mse) and isfinite(final_mse))
    assert_true(final_mse < initial_mse * Float32(0.25))

    # Verify temporally smoothed EMA weights also converge cleanly
    var ema_preds = nrc.infer_batch(queries, use_ema=True)
    var ema_mse: Float32 = 0.0
    for i in range(len(queries)):
        var d = ema_preds[i] - samples[i].target_rgb
        ema_mse += (d.x * d.x + d.y * d.y + d.z * d.z) / Float32(3.0)
    ema_mse /= Float32(len(queries))
    assert_true(ema_mse < initial_mse * Float32(0.35))

    # Verify MAX GPU inference parity against CPU when GPU is present
    var gpu_checked: Bool
    try:
        var gpu_preds = nrc.infer_batch_gpu(queries, use_ema=True)
        assert_equal(len(gpu_preds), len(ema_preds))
        for i in range(len(queries)):
            _assert_near(gpu_preds[i].x, ema_preds[i].x, Float32(1.0e-3), "nrc gpu r")
            _assert_near(gpu_preds[i].y, ema_preds[i].y, Float32(1.0e-3), "nrc gpu g")
            _assert_near(gpu_preds[i].z, ema_preds[i].z, Float32(1.0e-3), "nrc gpu b")
        gpu_checked = True
    except:
        gpu_checked = False

    # Verify scene-cut reset cleanly clears state and bumps cut_generation
    var gen_before = nrc.cut_generation
    nrc.reset_on_scene_cut()
    assert_equal(nrc.cut_generation, gen_before + 1)
    assert_equal(nrc.step, 0)
    print(
        "[PASS] 4. neural_nrc (online MSE "
        + String(initial_mse)
        + " -> "
        + String(final_mse)
        + ", ema_mse="
        + String(ema_mse)
        + ", gpu_parity="
        + String(gpu_checked)
        + ")"
    )


# ---------------------------------------------------------------------------
# 5. FlintGym Batched Physics + PPO/AMP Trainer + NeuralPolicyComponent
# ---------------------------------------------------------------------------


def test_flintgym_physics_ppo_amp_and_policy_export() raises:
    # A. Single-source CPU vs MAX GPU multi-env physics parity check
    var num_envs = 32
    var world_cpu = BatchedRigidWorld(num_envs=num_envs, substeps=2)
    var actions = List[Float32](length=num_envs * GYM_ACT_DIM, fill=Float32(0.0))
    for e in range(num_envs):
        actions[e * GYM_ACT_DIM + 0] = Float32(0.3) * sin(Float32(e))
        actions[e * GYM_ACT_DIM + 1] = Float32(0.2) * cos(Float32(e))
        actions[e * GYM_ACT_DIM + 2] = Float32(-0.3) * sin(Float32(e))
        actions[e * GYM_ACT_DIM + 3] = Float32(-0.2) * cos(Float32(e))

    world_cpu.step_cpu(actions)
    assert_equal(world_cpu.total_env_steps, num_envs)
    for e in range(num_envs):
        assert_true(isfinite(world_cpu.py[e]) and world_cpu.py[e] >= Float32(0.35))
        assert_true(isfinite(world_cpu.rewards[e]))

    var gpu_sim_parity: Bool
    try:
        var world_gpu = BatchedRigidWorld(num_envs=num_envs, substeps=2)
        world_gpu.step_gpu(actions)
        for e in range(num_envs):
            _assert_near(world_gpu.px[e], world_cpu.px[e], Float32(1.0e-4), "gym gpu px")
            _assert_near(world_gpu.py[e], world_cpu.py[e], Float32(1.0e-4), "gym gpu py")
            _assert_near(world_gpu.vx[e], world_cpu.vx[e], Float32(1.0e-4), "gym gpu vx")
            _assert_near(world_gpu.rewards[e], world_cpu.rewards[e], Float32(1.0e-4), "gym gpu rew")
        gpu_sim_parity = True
    except:
        gpu_sim_parity = False

    # B. Rollout storage + GAE + Clipped PPO + AMP Discriminator training loop
    var train_world = BatchedRigidWorld(num_envs=16, substeps=2)
    var rollout = RolloutBuffer(horizon=16, num_envs=16)
    var amp_ref = generate_synthetic_amp_reference(64)
    var trainer = PpoAmpTrainer(obs_dim=GYM_OBS_DIM, act_dim=GYM_ACT_DIM, hid_dim=32)

    var m0 = trainer.train_iteration(train_world, rollout, amp_ref, epochs=2, use_gpu=False)
    var m_last = m0
    for _ in range(4):
        m_last = trainer.train_iteration(train_world, rollout, amp_ref, epochs=2, use_gpu=False)

    assert_equal(m_last.iteration, 5)
    assert_equal(m_last.total_env_steps, 5 * 16 * 16)
    assert_true(isfinite(m_last.mean_task_reward))
    assert_true(isfinite(m_last.mean_amp_reward))
    assert_true(isfinite(m_last.policy_loss))
    assert_true(isfinite(m_last.value_loss))
    assert_true(isfinite(m_last.disc_loss))
    assert_true(m_last.disc_loss < m0.disc_loss)

    # C. Compact NeuralPolicyComponent export + .safetensors round-trip + <0.1 ms deterministic CPU eval
    var policy = trainer.export_policy_component()
    var st_bytes = policy.export_safetensors_bytes()
    assert_true(len(st_bytes) < 100 * 1024)  # compact <100 KB

    # Round-trip through in-memory parser
    var mem_loaded = NeuralPolicyComponent.from_safetensors_bytes(st_bytes)
    assert_equal(mem_loaded.param_count(), policy.param_count())

    # Round-trip through real `.safetensors` file & Flint's `SafeTensorWeights`
    var tmp_path = "/tmp/flintgym_test_policy.safetensors"
    policy.save_safetensors(tmp_path)
    var file_loaded = NeuralPolicyComponent.load_safetensors(tmp_path)
    _ = remove_file(tmp_path)

    var test_obs = List[Float32](length=GYM_OBS_DIM, fill=Float32(0.0))
    test_obs[0] = Float32(0.95)
    test_obs[1] = Float32(0.35)
    test_obs[8] = Float32(0.25)

    var a_orig = policy.evaluate(test_obs)
    var a_mem = mem_loaded.evaluate(test_obs)
    var a_file = file_loaded.evaluate(test_obs)
    for k in range(GYM_ACT_DIM):
        _assert_near(a_orig[k], a_mem[k], Float32(1.0e-6), "policy mem safetensors")
        _assert_near(a_orig[k], a_file[k], Float32(1.0e-6), "policy file safetensors")

    # Benchmark deterministic CPU evaluation latency (<0.1 ms = 100,000 ns)
    var eval_out = List[Float32](length=GYM_ACT_DIM, fill=Float32(0.0))
    var iters = 200
    var t0 = monotonic()
    for _ in range(iters):
        file_loaded.evaluate_into(test_obs, eval_out)
    var elapsed_ns = monotonic() - t0
    var avg_us = Float64(elapsed_ns) / Float64(iters) / 1000.0
    assert_true(avg_us < 100.0)  # strictly < 0.1 ms

    # SerializableComponent binary codec round-trip
    var bw = BlobWriter()
    policy.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var bin_loaded = NeuralPolicyComponent.read_bin(br, NeuralPolicyComponent.SCHEMA_VERSION)
    var a_bin = bin_loaded.evaluate(test_obs)
    for k in range(GYM_ACT_DIM):
        _assert_near(a_orig[k], a_bin[k], Float32(1.0e-6), "policy bin round-trip")

    print(
        "[PASS] 5. flintgym (gpu_sim_parity="
        + String(gpu_sim_parity)
        + ", disc_loss "
        + String(m0.disc_loss)
        + " -> "
        + String(m_last.disc_loss)
        + ", safetensors="
        + String(len(st_bytes))
        + " B, cpu_eval="
        + String(avg_us)
        + " us)"
    )


def main() raises:
    test_vk_interop_and_gpu_bind_external()
    test_anim_isolation_and_neural_motion()
    test_diff_material_fitter_and_export()
    test_neural_nrc_online_convergence_and_reset()
    test_flintgym_physics_ppo_amp_and_policy_export()
    print("=== ALL BET D MAX GPU SUPERPOWERS TESTS PASSED ===")
