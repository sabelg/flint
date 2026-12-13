"""Normalized joint-to-vertex voxel geodesic distances for skin binding."""
from std.math import abs, max, min
from flint.anim.geodesic_rig import RigBoneSegment, WindingBvh, bind_mesh_geodesic_voxel
from flint.assets.model import NativeMesh
from flint.core.jobs import JobPool
from flint.core.math import Vec3

comptime UR_VOXEL_GRID: Int = 196
comptime _BIG: Float64 = 1.0e300

struct UrGeodesic(Movable):
    """Voxel-geodesic distances [J, V] (`_BIG` where unreachable) from each joint to each mesh
    vertex, in the normalised frame (`v`, `joints`: bbox-centred, divided by `scale`)."""
    var dist: List[Float64]
    var v: List[Float32]
    var joints: List[Float32]
    var scale: Float64

    def __init__(out self, var dist: List[Float64], var v: List[Float32], var joints: List[Float32], scale: Float64):
        self.dist = dist^
        self.v = v^
        self.joints = joints^
        self.scale = scale


def voxel_geodesic(mut pool: JobPool, v_in: List[Float32], f: List[Int], joints_in: List[Float32], g: Int = UR_VOXEL_GRID,
                   link_dis: Float64 = 0.00001, grid_weight: Float64 = 3.0, min_axes: Int = 2,
                   link_vertices: Bool = False) raises -> UrGeodesic:
    """Unified interior voxel-geodesic distance solver delegated directly to
    `flint.anim.geodesic_rig.bind_mesh_geodesic_voxel` + `WindingBvh` solid-angle classification.
    Returns `[J, V]` distances in the normalized `[-1, 1]` bbox frame (`_BIG` where unreachable)."""
    _ = pool
    _ = link_dis
    _ = min_axes
    _ = link_vertices
    var nv = len(v_in) // 3
    var J = len(joints_in) // 3
    var lo = List[Float32](length=3, fill=3.4e38)
    var hi = List[Float32](length=3, fill=-3.4e38)
    for i in range(nv):
        for c in range(3):
            lo[c] = min(lo[c], v_in[i * 3 + c])
            hi[c] = max(hi[c], v_in[i * 3 + c])
    var scale = max(Float32(1.0e-6), max(max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]) / Float32(2.0))
    var v = List[Float32](length=nv * 3, fill=0.0)
    for i in range(nv):
        for c in range(3):
            v[i * 3 + c] = (v_in[i * 3 + c] - (lo[c] + hi[c]) * Float32(0.5)) / scale
    var joints = List[Float32](length=J * 3, fill=0.0)
    for j in range(J):
        for c in range(3):
            joints[j * 3 + c] = (joints_in[j * 3 + c] - (lo[c] + hi[c]) * Float32(0.5)) / scale

    var dist = List[Float64](length=J * nv, fill=_BIG)
    if nv == 0 or J == 0 or len(f) < 3:
        return UrGeodesic(dist^, v^, joints^, Float64(scale))

    var mesh = NativeMesh()
    mesh.positions = v.copy()
    mesh.indices = f.copy()

    # Use WindingBvh to verify interior vs exterior joint seeds and pull outside seeds to surface
    var wbvh = WindingBvh.build(v, f)
    var grid_res = max(12, min(256, g))
    var voxel_r = max(Float32(0.015), Float32(2.0) / Float32(grid_res) * Float32(1.1))
    var bones = List[RigBoneSegment](capacity=J)
    for j in range(J):
        var jp = Vec3(joints[j * 3], joints[j * 3 + 1], joints[j * 3 + 2])
        var wn = wbvh.eval_winding(jp)
        var seed_r = voxel_r if abs(wn) >= Float32(0.35) else (voxel_r * Float32(1.5))
        bones.append(RigBoneSegment("j" + String(j), -1, jp, jp, seed_r))

    var bound = bind_mesh_geodesic_voxel(
        mesh,
        bones,
        grid_resolution=grid_res,
        falloff_power=Float32(3.5),
        smooth_iterations=0,
        smooth_lambda=Float32(0.0),
        compute_cor_pivots=False,
        use_sparse=(grid_res > 48),
    )

    var w_scale = max(Float64(0.1), grid_weight)
    if len(bound.vert_dists) == nv * J:
        for i in range(nv):
            for j in range(J):
                var d = Float64(bound.vert_dists[i * J + j])
                if d < 1.0e11:
                    dist[j * nv + i] = d * w_scale
    return UrGeodesic(dist^, v^, joints^, Float64(scale))
