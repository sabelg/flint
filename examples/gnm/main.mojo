"""Flint Engine v5 — Full Google GNM on Mojo MAX Demo & GB10 GPU Benchmark (`examples/gnm/main.mojo`).

Demonstrates the complete Pure-Mojo 1.3 + MAX GPU GNM Ecosystem:
  1. Parametric GNM v4.0 Head (18,528 vertices, 5 control joints + neck_twist helper joint,
     UDIM tiles 1001..1007, 729 dense facial + intraoral landmarks).
  2. Live MAX GPU vs CPU throughput benchmark for batched Blendshape + LBS + Normals +
     2D Landmark Projection on NVIDIA GB10 (or CPU fallback).
  3. CVAE semantic Identity & Expression sampling + OpenXR-68 <-> Flint ARKit-52 bridge.
  4. End-to-end 4-frame monocular video First-Order Fitter with shared identity, PnP
     warm-start, Huber robustifier, temporal smoothness, and MAX GPU adjoint gradients.
"""

from std.collections import List
from std.math import abs, cos, sin
from std.time import perf_counter_ns
from flint.ml.gnm_gpu import max_gpu_available
from flint.ml.gnm_openxr import (
    OPENXR_COUNT,
    OpenXRConversion,
    XR_EYES_LOOK_LEFT_L,
    XR_JAW_DROP,
    XR_LIP_CORNER_PULLER_L,
    openxr68_to_arkit52,
)
from flint.ml.gnm_predict import (
    Dense2DLandmarks,
    FaceRoi,
    FitterConfig,
    GnmCamera,
    GnmPipeline,
    UncertaintyRoiTracker,
)
from flint.ml.gnm_shape import (
    ETHNICITY_ASIAN,
    EXPR_HAPPY,
    EXPR_SURPRISE,
    ExpressionSampler,
    GENDER_FEMALE,
    GnmHeadModel,
    IdentitySampler,
)


def main() raises:
    print("=== Flint Engine v5 — Full Google GNM on Mojo MAX ===")
    print("MAX GPU available:", max_gpu_available())

    # 1. Realistic GNM Head scale (~18.5K vertices, 64 id dims, 64 expr dims, 729 landmarks)
    var head = GnmHeadModel.create_synthetic(
        rings=128,
        sectors=144,
        identity_dim=64,
        expression_dim=64,
        num_landmarks=729,
        with_helper_twist=True,
    )
    var gpu_ok = head.init_gpu(max_batch=64)
    print(
        "GNM Head v" + head.version
        + " (" + head.variant + "): V=" + String(head.num_vertices)
        + ", T=" + String(head.num_triangles())
        + ", J=" + String(head.num_joints)
        + ", L=" + String(head.num_landmarks())
        + ", GPU=" + String(gpu_ok)
    )

    # 2. Batched CPU vs MAX GPU benchmark (batch = 32 heads)
    var batch = 32
    var ids = List[Float32](capacity=batch * head.identity_dim)
    var exs = List[Float32](capacity=batch * head.expression_dim)
    var rots = List[Float32](capacity=batch * head.num_joints * 3)
    var trans = List[Float32](capacity=batch * 3)
    for b in range(batch):
        for i in range(head.identity_dim):
            ids.append(Float32(0.25) * sin(Float32(b + i + 1)))
        for e in range(head.expression_dim):
            exs.append(Float32(0.35) * cos(Float32(b * 3 + e + 1)))
        for j in range(head.num_joints):
            rots.append(Float32(0.08) * sin(Float32(b + j)))
            rots.append(Float32(0.12) * cos(Float32(b + j)))
            rots.append(Float32(0.04) * sin(Float32(b * 2 + j)))
        trans.append(Float32(0.01) * Float32(b % 3 - 1))
        trans.append(0.0)
        trans.append(0.0)

    var t0_cpu = perf_counter_ns()
    var v_cpu = head.eval_batch_world(batch, ids, exs, rots, trans, use_gpu=False)
    var cpu_ms = Float64(perf_counter_ns() - t0_cpu) / 1e6

    if gpu_ok:
        # Warmup GPU kernels once
        _ = head.eval_batch_world(batch, ids, exs, rots, trans, use_gpu=True)
        var t0_gpu = perf_counter_ns()
        var v_gpu = head.eval_batch_world(batch, ids, exs, rots, trans, use_gpu=True)
        var gpu_ms = Float64(perf_counter_ns() - t0_gpu) / 1e6

        var max_diff: Float32 = 0.0
        for i in range(len(v_cpu)):
            var d = abs(v_cpu[i] - v_gpu[i])
            if d > max_diff:
                max_diff = d
        var normals_gpu = head.gpu.value().compute_normals_from_world(batch)
        print(
            "Batch=" + String(batch) + " (" + String(head.num_vertices) + " verts/head):"
            + " CPU=" + String(cpu_ms) + " ms"
            + " | MAX GPU=" + String(gpu_ms) + " ms"
            + " | Speedup=" + String(cpu_ms / max(gpu_ms, 0.001)) + "x"
            + " | Max |CPU-GPU|=" + String(max_diff)
            + " | GPU normals=" + String(len(normals_gpu) // 3)
        )

    # 3. CVAE Semantic Samplers + OpenXR-68 <-> ARKit-52
    var id_sampler = IdentitySampler.create_synthetic(32)
    var ex_sampler = ExpressionSampler.create_synthetic(32)
    var sampled_id = id_sampler.sample_identity(GENDER_FEMALE, ETHNICITY_ASIAN, 777)
    var sampled_ex = ex_sampler.sample_expression(EXPR_HAPPY, 888)
    var xr_conv = OpenXRConversion.create_synthetic(32)
    var xr68 = xr_conv.pca_to_openxr(
        sampled_ex,
        left_eye_aa=(Float32(0.0), Float32(0.25), Float32(0.0)),
        right_eye_aa=(Float32(0.0), Float32(0.25), Float32(0.0)),
    )
    var ar52 = openxr68_to_arkit52(xr68)
    print(
        "CVAE sampled id[0]=" + String(sampled_id[0])
        + " | OpenXR eyes_look_left_l=" + String(xr68[XR_EYES_LOOK_LEFT_L])
        + " | ARKit-52 dims=" + String(len(ar52))
    )

    # 4. End-to-end 4-frame monocular video First-Order Fitter on MAX GPU
    var fit_head = GnmHeadModel.create_synthetic(
        rings=24, sectors=32, identity_dim=16, expression_dim=16, num_landmarks=120
    )
    _ = fit_head.init_gpu(max_batch=8)
    var gt_id = List[Float32]()
    for i in range(16):
        gt_id.append(Float32(0.8) if i == 0 else (Float32(-0.6) if i == 1 else Float32(0.0)))

    var cam = GnmCamera(fx=800.0, fy=800.0, cx=320.0, cy=240.0, pos_z=-0.65)
    var targets = List[Dense2DLandmarks]()
    var cams = List[GnmCamera]()
    var tracker = UncertaintyRoiTracker()
    var roi = FaceRoi(320.0, 240.0, 260.0, 260.0)
    for f in range(4):
        var gt_ex = List[Float32]()
        for e in range(16):
            gt_ex.append(Float32(0.4 + 0.2 * Float32(f)) if e == 0 else Float32(0.0))
        var gt_rot = List[Float32]()
        for _ in range(fit_head.num_joints * 3):
            gt_rot.append(0.0)
        gt_rot[1] = Float32(0.08 * Float32(f - 1))
        var vl = fit_head.vertices_and_landmarks_cpu(
            gt_id, gt_ex, gt_rot, Float32(0.015 * Float32(f - 1)), 0.005, 0.02
        )
        var lm2d_img = cam.project_batch(vl[1])
        var roi_coords = List[Float32](capacity=len(lm2d_img))
        var sigmas = List[Float32](capacity=fit_head.num_landmarks())
        for l in range(fit_head.num_landmarks()):
            var rpt = roi.image_to_roi(lm2d_img[l * 2 + 0], lm2d_img[l * 2 + 1])
            roi_coords.append(rpt[0])
            roi_coords.append(rpt[1])
            sigmas.append(Float32(0.8))
        var obs = Dense2DLandmarks(fit_head.num_landmarks(), roi_coords^, sigmas^, roi.copy())
        roi = tracker.update(obs)
        targets.append(obs^)
        cams.append(cam.copy())

    var pipe = GnmPipeline(
        fit_head^, OpenXRConversion.create_synthetic(16), FitterConfig(stage2_iters=35, stage3_iters=35)
    )
    var t0_fit = perf_counter_ns()
    var res = pipe.run_from_landmarks(targets, cams)
    var fit_ms = Float64(perf_counter_ns() - t0_fit) / 1e6
    print(
        "4-Frame Video Fitter (" + String(res[0].iterations_run) + " iters, GPU="
        + String(res[0].used_gpu) + "): "
        + String(res[0].initial_reproj_px) + " px -> "
        + String(res[0].final_reproj_px) + " px in " + String(fit_ms) + " ms"
    )
    print(
        "Pipeline output frames=" + String(len(res[1]))
        + " | OpenXR-68=" + String(len(res[1][0].openxr_68))
        + " | ARKit-52=" + String(len(res[1][0].arkit_52))
    )
