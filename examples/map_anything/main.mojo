"""Flint Engine v5 — Full Meta/CMU MapAnything on Mojo MAX Demo & GB10 GPU Benchmark (`examples/map_anything/main.mojo`).

Demonstrates universal feed-forward metric 3D reconstruction in 100% Pure Mojo 1.2 + MAX GPU:
  1. Multi-view DINOv2 + Alternating-Attention Transformer (AAT) with 2D RoPE, QK-Norm &
     Global Metric Scale Token running GPU-resident on NVIDIA GB10.
  2. Live MAX GPU vs CPU benchmark & numerical parity verification across 4-view scenes.
  3. Multi-modal tasks with ONE model: Uncalibrated SfM, Calibrated MVS, Sparse Depth
     Completion, and Camera Localization.
  4. Direct export to Flint `sfm_io.SfmScene`, COLMAP (`cameras.txt`/`images.txt`/`points3D.txt`),
     and ASCII `.ply` point cloud ready for 3DGS / Flint Studio.
"""

from std.collections import List
from std.math import abs, cos, max, sin
from std.time import perf_counter_ns
from flint.ml.map_anything_geom import (
    MaIntrinsics,
    MaPose,
    export_colmap_bundle,
    export_pointcloud_ply,
)
from flint.ml.map_anything_net import (
    MapAnythingConfig,
    MapAnythingModel,
    MapAnythingViewInput,
)


def _make_synthetic_rgb(w: Int, h: Int, view_idx: Int) -> List[Float32]:
    var hw = w * h
    var rgb = List[Float32](capacity=3 * hw)
    for c in range(3):
        for y in range(h):
            for x in range(w):
                var u = Float32(x) / Float32(w)
                var v = Float32(y) / Float32(h)
                var val = Float32(0.5) + Float32(0.4) * sin(
                    u * Float32(6.0 + Float32(view_idx + c)) + v * Float32(5.0)
                )
                rgb.append(val)
    return rgb^


def main() raises:
    print("=== Flint Engine v5 — Full MapAnything on Mojo MAX ===")

    # Realistic multi-view ViT + AAT configuration (D=384, 6 heads, 2 enc + 6 AAT layers, 4 views @ 224x224)
    var cfg = MapAnythingConfig(
        patch_size=14,
        embed_dim=384,
        num_heads=6,
        enc_depth=2,
        aat_depth=6,
        mlp_ratio=4,
        use_rope=True,
        use_qknorm=True,
    )
    var model = MapAnythingModel(cfg^)
    var gpu_ok = model.init_gpu()
    print(
        "MapAnything (D=" + String(model.cfg.embed_dim)
        + ", enc=" + String(model.cfg.enc_depth)
        + ", aat=" + String(model.cfg.aat_depth)
        + ", heads=" + String(model.cfg.num_heads)
        + "): MAX GPU=" + String(gpu_ok)
    )

    # 1. 4-View Uncalibrated SfM Benchmark (4 x 224x224 = 1,024 spatial tokens + 1 scale token)
    var w = 224
    var h = 224
    var views_sfm = List[MapAnythingViewInput]()
    var rgb_list = List[List[Float32]]()
    for v in range(4):
        var rgb = _make_synthetic_rgb(w, h, v)
        rgb_list.append(rgb.copy())
        views_sfm.append(MapAnythingViewInput(w, h, rgb^))

    var t0_cpu = perf_counter_ns()
    var out_cpu = model.infer_multiview(views_sfm, use_gpu=False)
    var cpu_ms = Float64(perf_counter_ns() - t0_cpu) / 1e6

    if gpu_ok:
        # Warmup once so PTX JIT compilation is excluded from steady-state timing
        _ = model.infer_multiview(views_sfm, use_gpu=True)
        var t0_gpu = perf_counter_ns()
        var out_gpu = model.infer_multiview(views_sfm, use_gpu=True)
        var gpu_ms = Float64(perf_counter_ns() - t0_gpu) / 1e6

        var max_diff: Float32 = 0.0
        for v in range(4):
            for i in range(len(out_cpu.views[v].pts3d_world)):
                var d = abs(out_cpu.views[v].pts3d_world[i] - out_gpu.views[v].pts3d_world[i])
                if d > max_diff:
                    max_diff = d
        print(
            "4-View Uncalibrated SfM (4x 224x224, 1025 AAT tokens): "
            + "CPU=" + String(cpu_ms) + " ms"
            + " | MAX GPU=" + String(gpu_ms) + " ms"
            + " | Speedup=" + String(cpu_ms / max(gpu_ms, 0.001)) + "x"
            + " | Max |CPU-GPU|=" + String(max_diff)
            + " | Dispatches=" + String(out_gpu.gpu_dispatches)
        )

        # Export to Flint SfmScene, COLMAP & PLY
        var scene = out_gpu.to_sfm_scene(rgb_list, point_stride=16, convert_to_flint_yup=True)
        var colmap = export_colmap_bundle(scene)
        var ply = export_pointcloud_ply(scene)
        print(
            "Exported SfmScene: cameras=" + String(len(scene.cameras))
            + ", poses=" + String(len(scene.poses))
            + ", points3D=" + String(len(scene.points))
            + ", metric_scale=" + String(out_gpu.metric_scaling_factor)
            + ", COLMAP bytes=" + String(colmap[0].byte_length() + colmap[1].byte_length() + colmap[2].byte_length())
            + ", PLY bytes=" + String(ply.byte_length())
        )

    # 2. Multi-Modal Depth Completion + Calibrated MVS + Camera Localization (2 views)
    var views_mm = List[MapAnythingViewInput]()
    var k0 = MaIntrinsics(220.0, 220.0, 112.0, 112.0, w, h)
    var sparse_d = List[Float32](length=w * h, fill=Float32(0.0))
    for i in range(0, w * h, 17):
        sparse_d[i] = Float32(2.4) + Float32(0.1) * cos(Float32(i))
    views_mm.append(
        MapAnythingViewInput(
            w, h, _make_synthetic_rgb(w, h, 0),
            has_intrinsics=True, intrinsics=k0.copy(),
            has_depth=True, depth_z=sparse_d^,
            has_pose=True, pose_c2w=MaPose.identity(),
            is_metric_scale=True,
        )
    )
    views_mm.append(
        MapAnythingViewInput(
            w, h, _make_synthetic_rgb(w, h, 1),
            has_intrinsics=True, intrinsics=k0.copy(),
            has_pose=False,
        )
    )
    var out_loc = model.infer_multiview(views_mm, use_gpu=gpu_ok)
    print(
        "Multi-Modal Localization + Depth Completion: view0 depth[0]="
        + String(out_loc.views[0].depth_z[0])
        + " m | localized view1 pose t=("
        + String(out_loc.views[1].pose_c2w.tx) + ", "
        + String(out_loc.views[1].pose_c2w.ty) + ", "
        + String(out_loc.views[1].pose_c2w.tz) + ")"
    )
