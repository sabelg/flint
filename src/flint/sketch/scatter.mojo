"""Surface scatter placement & Stage3D instancing facade (`flint.sketch.scatter`)."""
from flint.assets.model import NativeMesh
from flint.sketch._scatter_sampler import ScatterPlacement, sample_surface_scatter
from flint.sketch.stage import Stage3D, StageMaterial


def scatter(
    mut stage: Stage3D,
    mesh_proto: NativeMesh,
    mat: StageMaterial,
    surface_mesh: NativeMesh,
    count: Int = 64,
    min_dist: Float32 = 1.0,
    seed: Int = 1,
    yaw_jitter: Float32 = 180.0,
    scale_min: Float32 = 0.85,
    scale_max: Float32 = 1.15,
    tilt_max_deg: Float32 = 0.0,
    noise_mask_threshold: Float32 = 0.0,
    align_normal: Bool = True,
    parent: Int = -1,
    cast_shadows: Bool = True,
) -> List[Int]:
    """Scatters `mesh_proto` instances over `surface_mesh` on `stage` and returns spawned handle IDs."""
    return stage.scatter(
        mesh_proto,
        mat,
        surface_mesh,
        count=count,
        min_dist=min_dist,
        seed=seed,
        yaw_jitter=yaw_jitter,
        scale_min=scale_min,
        scale_max=scale_max,
        tilt_max_deg=tilt_max_deg,
        noise_mask_threshold=noise_mask_threshold,
        align_normal=align_normal,
        parent=parent,
        cast_shadows=cast_shadows,
    )
