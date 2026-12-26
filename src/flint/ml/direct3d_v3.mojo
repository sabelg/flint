"""Commercial-Safe Direct3D-V3 Coarse-to-Fine Native Voxel Diffusion Pipeline (`flint.ml.direct3d_v3`).

100% Pure Mojo 1.2 (MIT-only, zero Qwen non-commercial deps, zero C++/CUDA wrappers):
  - Accepts ANY coarse Flint mesh (`model_recipe`, `subd`, `arch_kit`, `sdf`, `hi3d`, `trellis2`)
    + image/normal conditioning tokens,
  - Voxelizes coarse geometry into sparse SDF patches (`voxelize_mesh_to_patches`),
  - Runs latent-free `SparseDiT` + `PixelAttentionDecoder` x0-prediction sampling (`sample_x0`),
  - Extracts an edge-deduplicated watertight high-detail mesh (`sparse_marching_cubes`),
  - Closes any residual boundary holes (`fill_mesh_holes`),
  - Optionally runs Flint's `retopo_mesh` + `bake_maps` (`flint.assets.retopo_bake`) in one call
    to produce a game-ready low-poly mesh with baked tangent-space Normal + AO maps!
"""
from std.collections import List
from flint.assets.model import NativeMesh
from flint.assets.retopo_bake import (
    BakeConfig,
    BakedMaps,
    MeshTopologyStats,
    RetopoConfig,
    bake_maps,
    inspect_mesh_topology,
    retopo_mesh,
)
from flint.ml.direct3d_v3_dit import (
    Direct3DV3Config,
    GpuSparseDiTRunner,
    SparseDiTWeights,
    sample_x0,
    sample_x0_gpu,
    sparse_dit_forward,
    sparse_dit_forward_gpu,
)
from flint.ml.direct3d_v3_sparse import (
    PatchCoord,
    WindowPartition,
    calc_window_partition,
    fill_mesh_holes,
    sparse_marching_cubes,
    voxelize_mesh_to_patches,
)


struct Direct3DRefineOptions(Copyable, Movable):
    var steps: Int
    var guidance_scale: Float32
    var cfg_low: Float32
    var cfg_high: Float32
    var max_tokens: Int
    var mc_threshold: Float32
    var fill_holes: Bool
    var seed: UInt64
    var target_game_faces: Int
    var bake_normal_ao: Bool
    var bake_size: Int

    def __init__(
        out self,
        steps: Int = 15,
        guidance_scale: Float32 = 4.0,
        cfg_low: Float32 = 0.0,
        cfg_high: Float32 = 1.0,
        max_tokens: Int = 150000,
        mc_threshold: Float32 = 0.0,
        fill_holes: Bool = True,
        seed: UInt64 = 2026,
        target_game_faces: Int = 0,
        bake_normal_ao: Bool = False,
        bake_size: Int = 128,
    ):
        self.steps = steps
        self.guidance_scale = guidance_scale
        self.cfg_low = cfg_low
        self.cfg_high = cfg_high
        self.max_tokens = max_tokens
        self.mc_threshold = mc_threshold
        self.fill_holes = fill_holes
        self.seed = seed
        self.target_game_faces = target_game_faces
        self.bake_normal_ao = bake_normal_ao
        self.bake_size = bake_size


struct Direct3DRefineResult(Copyable, Movable):
    var patch_count: Int
    var holes_filled_tris: Int
    var high_poly_mesh: NativeMesh
    var high_poly_stats: MeshTopologyStats
    var game_mesh: NativeMesh
    var baked_maps: BakedMaps

    def __init__(out self):
        self.patch_count = 0
        self.holes_filled_tris = 0
        self.high_poly_mesh = NativeMesh()
        self.high_poly_stats = MeshTopologyStats()
        self.game_mesh = NativeMesh()
        self.baked_maps = BakedMaps()

    def to_json(self, compact: Bool = True) -> String:
        var wt = "true" if self.high_poly_stats.watertight else "false"
        if compact:
            return (
                "{\"patches\":"
                + String(self.patch_count)
                + ",\"hi_faces\":"
                + String(self.high_poly_stats.faces)
                + ",\"game_faces\":"
                + String(len(self.game_mesh.indices) // 3)
                + ",\"watertight\":"
                + wt
                + "}"
            )
        return (
            "{\"patches\":"
            + String(self.patch_count)
            + ",\"hi_verts\":"
            + String(self.high_poly_stats.vertices)
            + ",\"hi_faces\":"
            + String(self.high_poly_stats.faces)
            + ",\"holes_filled\":"
            + String(self.holes_filled_tris)
            + ",\"watertight\":"
            + wt
            + ",\"game_faces\":"
            + String(len(self.game_mesh.indices) // 3)
            + ",\"baked\":"
            + self.baked_maps.to_json()
            + "}"
        )


def refine_coarse_mesh(
    coarse: NativeMesh,
    image_tokens: List[Float32],
    n_image_tokens: Int,
    weights: SparseDiTWeights,
    opts: Direct3DRefineOptions = Direct3DRefineOptions(),
) -> Direct3DRefineResult:
    """Runs the end-to-end commercial-safe Direct3D-V3 refinement pipeline:
    coarse mesh -> sparse patch voxelization -> x0 SparseDiT diffusion ->
    sparse marching cubes -> hole filling -> optional QEM retopo & Normal/AO bake."""
    var res = Direct3DRefineResult()
    var cfg = weights.cfg
    var patches = voxelize_mesh_to_patches(coarse, cfg.resolution, cfg.patch_size, opts.max_tokens)
    res.patch_count = len(patches)
    if res.patch_count == 0:
        return res^

    var runner = GpuSparseDiTRunner(use_gpu=True)
    var sdf_patches = sample_x0_gpu(
        runner,
        weights,
        patches,
        image_tokens,
        n_image_tokens,
        steps=opts.steps,
        guidance_scale=opts.guidance_scale,
        cfg_low=opts.cfg_low,
        cfg_high=opts.cfg_high,
        seed=opts.seed,
    )
    var hi = sparse_marching_cubes(sdf_patches, patches, cfg.resolution, cfg.patch_size, opts.mc_threshold)
    if opts.fill_holes and len(hi.indices) > 0:
        res.holes_filled_tris = fill_mesh_holes(hi)

    res.high_poly_stats = inspect_mesh_topology(hi)

    if opts.target_game_faces > 0 and res.high_poly_stats.faces > opts.target_game_faces:
        var r_out = retopo_mesh(hi, RetopoConfig(target_faces=opts.target_game_faces, preserve_skin=False))
        res.game_mesh = r_out.mesh.copy()
    else:
        res.game_mesh = hi.copy()

    if opts.bake_normal_ao and len(res.game_mesh.texcoords) >= (len(res.game_mesh.positions) // 3) * 2:
        res.baked_maps = bake_maps(
            hi,
            res.game_mesh,
            BakeConfig(size=opts.bake_size, cage_distance=0.12, ao_samples=8, pad_px=2),
        )

    res.high_poly_mesh = hi^
    return res^
