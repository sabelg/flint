"""Flint v5 Test — Native MAX 26.8 GPU 4-Domain Physika (`flint.physics.physika_gpu`)."""

from std.testing import assert_equal, assert_true
from flint.physics.physika_gpu import run_physika_gpu_suite


def main() raises:
    var s = run_physika_gpu_suite()
    print(
        "[MAX 26.8 GPU Physika] GPU=" + String(s.used_gpu)
        + " frames=" + String(s.baked_frames)
        + " rigid=" + String(s.rigid_count) + "(err=" + String(s.rigid_max_err) + ",pen=" + String(s.floor_penetrations) + ")"
        + " fracture=" + String(s.shattered_cells) + "/" + String(s.fracture_cells) + "(mis=" + String(s.fracture_mismatches) + ")"
        + " cloth=" + String(s.cloth_nodes) + "(err=" + String(s.cloth_max_err) + ",pen=" + String(s.cloth_penetrations) + ")"
        + " fluid=" + String(s.fluid_particles) + "(err=" + String(s.fluid_max_err) + ",esc=" + String(s.tank_escapes) + ")"
    )

    assert_equal(Int(s.floor_penetrations), 0)
    assert_equal(Int(s.fracture_mismatches), 0)
    assert_equal(Int(s.cloth_penetrations), 0)
    assert_equal(Int(s.tank_escapes), 0)
    assert_true(s.rigid_max_err < Float32(1e-4))
    assert_true(s.cloth_max_err < Float32(1e-4))
    assert_true(s.fluid_max_err < Float32(1e-4))
    assert_true(Int(s.shattered_cells) > 80)
    print("[MAX 26.8 GPU Physika] 4-Domain Multi-Physics (3,840 bodies/nodes/particles) PASS")
