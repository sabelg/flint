"""Flint v5 Test — Native MAX 26.8 GPU Apple FLiTo (`flint.ml.flito_gpu`)."""

from std.testing import assert_true
from flint.ml.flito_gpu import run_flito_gpu_suite


def main() raises:
    var s = run_flito_gpu_suite()
    print(
        "[MAX 26.8 GPU FLiTo] GPU=" + String(s.used_gpu)
        + " tokens=" + String(s.token_count) + "x" + String(s.token_dim)
        + " 1step_err=" + String(s.flow_1step_err)
        + " 4step_err=" + String(s.flow_4step_err)
        + " 3dgs=" + String(s.gaussian_count) + "(err=" + String(s.gs_max_err) + ",op_ok=" + String(s.valid_opacity_ratio) + ")"
        + " sdf=" + String(s.sdf_voxels) + "(err=" + String(s.sdf_max_err) + ",inside=" + String(s.surface_voxels) + ")"
    )

    assert_true(s.flow_1step_err < Float32(1e-5))
    assert_true(s.flow_4step_err < Float32(1e-5))
    assert_true(s.gs_max_err < Float32(1e-5))
    assert_true(s.sdf_max_err < Float32(1e-5))
    assert_true(s.valid_opacity_ratio == Float32(1.0))
    assert_true(Int(s.surface_voxels) > 1000)
    print("[MAX 26.8 GPU FLiTo] 1-Step & 4-Step Flow + 8,192 3DGS + 32^3 SDF+PBR PASS")
