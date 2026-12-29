"""Flint v5 — MAX 26.8 GPU REST3D Parallel CEM Scene Stabilization Verification Suite."""

from std.collections import List
from std.testing import assert_true
from flint.physics.rest3d_gpu import (
    SceneObjectSpec,
    export_scene_urdf,
    optimize_scene_cem_gpu,
)


def test_rest3d_cem_gpu_stabilization() raises:
    # Unstable single-image 3D living room with floating mug, penetrating table/sofa, & detached wall frame!
    var objs = List[SceneObjectSpec]()
    # 0: Velvet Sofa (sinking into floor by -0.06m!)
    objs.append(SceneObjectSpec("sofa", -1, 0.0, 0.36, -0.85, 0.95, 0.42, 0.42, 38.0))
    # 1: Oak Coffee Table (penetrating into front of sofa by 0.14m and floating +0.05m!)
    objs.append(SceneObjectSpec("coffee_table", -1, 0.05, 0.30, -0.35, 0.52, 0.25, 0.30, 16.0))
    # 2: Ceramic Mug (floating +0.18m above table and overhanging edge!)
    objs.append(SceneObjectSpec("mug", 1, 0.62, 0.78, -0.35, 0.06, 0.07, 0.06, 0.35))
    # 3: Table Lamp (penetrating into mug and sunk -0.04m into table!)
    objs.append(SceneObjectSpec("lamp", 1, 0.48, 0.62, -0.35, 0.11, 0.18, 0.11, 1.8))
    # 4: Art Book Stack (floating +0.09m above table)
    objs.append(SceneObjectSpec("books", 1, -0.20, 0.68, -0.34, 0.14, 0.05, 0.11, 1.2))
    # 5: Wall Painting (floating 0.24m off the back wall!)
    objs.append(SceneObjectSpec("wall_frame", -2, 0.0, 1.48, -1.32, 0.55, 0.38, 0.04, 2.5))

    var rep = optimize_scene_cem_gpu(objs, wall_z=-1.60, cem_rounds=10, batch_size=512)
    print(
        "[MAX 26.8 GPU REST3D CEM] GPU=", rep.used_gpu,
        " evals=", rep.cem_rounds * rep.candidates_per_round,
        " pen:", rep.init_penetration_m, "->", rep.final_penetration_m, "m",
        " gap:", rep.init_support_gap_m, "->", rep.final_support_gap_m, "m",
        " drop_drift=", rep.post_drop_max_drift_m, "m",
    )
    assert_true(rep.used_gpu, "Expected NVIDIA GB10 MAX 26.8 GPU CEM execution")
    assert_true(rep.init_penetration_m > Float32(0.10), "Initial raw scene must contain real penetrations")
    assert_true(rep.final_penetration_m < Float32(0.005), "REST3D CEM must eliminate inter-object penetrations")
    assert_true(rep.final_support_gap_m < Float32(0.005), "REST3D CEM must eliminate floating support gaps")
    assert_true(rep.post_drop_max_drift_m < Float32(0.002), "Post-drop drift must be near 0.0 m")

    var urdf = export_scene_urdf(objs)
    assert_true(Bool(urdf.find('<robot name="flint_rest3d_scene">')))
    assert_true(Bool(urdf.find("coffee_table")))


def main() raises:
    test_rest3d_cem_gpu_stabilization()
    print("[PASS] Flint REST3D MAX 26.8 GPU CEM Scene Stabilizer Verified!")
