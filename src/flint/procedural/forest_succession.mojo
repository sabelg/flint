"""8-Biome Seed-Dispersal & Ecological Forest Succession Simulator (`flint.procedural.forest_succession`).

100% Pure Mojo 1.2 (MIT clean-room adaptation of `SamG-Coder/SmartImposter` `biome.rs` + `world.rs`):
  - 8 climate biome presets (`temperate`, `boreal`, `rainforest`, `savanna`, `desert`,
    `tundra`, `mediterranean`, `alpine`) parameterized by elevation treeline, riparian affinity,
    minimum spacing, tree scale, and species succession roles.
  - Multi-generation seed-dispersal & canopy succession simulator driven by eroded terrain
    elevation, slope, and river-bank proximity (pioneer -> riparian -> climax -> understory).
  - Outputs instanced `(x, y, z, scale, yaw, species_role, lod_state)` plant records plus a
    crown-derived forest-floor blend mask ready for `octa_impostor` & `biome_scatter`.
"""
from std.collections import List
from std.math import cos, floor, max, min, sin, sqrt

from flint.core.math import Vec3
from flint.procedural.fluvial_erosion import ErodedTerrain


comptime ROLE_CLIMAX: Int = 0
comptime ROLE_RIPARIAN: Int = 1
comptime ROLE_PIONEER: Int = 2
comptime ROLE_UNDERSTORY: Int = 3

comptime PLANT_LOD_IMPOSTOR: Int = 0
comptime PLANT_LOD_DISSOLVE: Int = 1
comptime PLANT_LOD_MESH: Int = 2


struct BiomePreset(Copyable, Movable):
    var name: String
    var forest_density: Float32
    var riparian_density: Float32
    var min_spacing_m: Float32
    var tree_scale: Float32
    var treeline_frac: Float32
    var max_slope: Float32
    var understory_density: Float32

    def __init__(
        out self,
        name: String,
        forest_density: Float32,
        riparian_density: Float32,
        min_spacing_m: Float32,
        tree_scale: Float32,
        treeline_frac: Float32,
        max_slope: Float32,
        understory_density: Float32,
    ):
        self.name = name
        self.forest_density = forest_density
        self.riparian_density = riparian_density
        self.min_spacing_m = min_spacing_m
        self.tree_scale = tree_scale
        self.treeline_frac = treeline_frac
        self.max_slope = max_slope
        self.understory_density = understory_density


def biome_preset_names() -> List[String]:
    var out = List[String]()
    out.append("temperate")
    out.append("boreal")
    out.append("rainforest")
    out.append("savanna")
    out.append("desert")
    out.append("tundra")
    out.append("mediterranean")
    out.append("alpine")
    return out^


def biome_preset_by_name(name: String) -> BiomePreset:
    if name == "boreal":
        return BiomePreset("boreal", 0.78, 0.70, 9.0, 0.92, 0.62, 0.52, 0.35)
    if name == "rainforest":
        return BiomePreset("rainforest", 0.96, 0.95, 7.0, 1.30, 0.80, 0.60, 0.85)
    if name == "savanna":
        return BiomePreset("savanna", 0.24, 0.75, 22.0, 0.95, 0.72, 0.45, 0.20)
    if name == "desert":
        return BiomePreset("desert", 0.04, 0.65, 32.0, 0.70, 0.65, 0.40, 0.12)
    if name == "tundra":
        return BiomePreset("tundra", 0.14, 0.40, 18.0, 0.42, 0.45, 0.45, 0.30)
    if name == "mediterranean":
        return BiomePreset("mediterranean", 0.46, 0.72, 14.0, 0.85, 0.70, 0.55, 0.45)
    if name == "alpine":
        return BiomePreset("alpine", 0.38, 0.55, 11.0, 0.78, 0.52, 0.62, 0.25)
    return BiomePreset("temperate", 0.82, 0.88, 10.0, 1.05, 0.72, 0.55, 0.55)


@fieldwise_init
struct PlantInstance(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var z: Float32
    var scale: Float32
    var yaw_rad: Float32
    var species_role: Int
    var generation: Int
    var lod_state: Int


struct ForestSuccessionResult(Copyable, Movable):
    var biome_name: String
    var plants: List[PlantInstance]
    var role_climax_count: Int
    var role_riparian_count: Int
    var role_pioneer_count: Int
    var role_understory_count: Int
    var canopy_cover_ratio: Float32
    var crown_mask_dim: Int
    var crown_density_mask: List[Float32]

    def __init__(out self, biome_name: String = "temperate", mask_dim: Int = 32):
        self.biome_name = biome_name
        self.plants = List[PlantInstance]()
        self.role_climax_count = 0
        self.role_riparian_count = 0
        self.role_pioneer_count = 0
        self.role_understory_count = 0
        self.canopy_cover_ratio = Float32(0.0)
        self.crown_mask_dim = max(8, mask_dim)
        self.crown_density_mask = List[Float32](length=self.crown_mask_dim * self.crown_mask_dim, fill=Float32(0.0))


@always_inline
def _rng_next(mut state: UInt32) -> Float32:
    state ^= state << 13
    state ^= state >> 17
    state ^= state << 5
    return Float32(state & UInt32(0x00FFFFFF)) / Float32(16777215.0)


def _sample_terrain_props(terrain: ErodedTerrain, wx: Float32, wz: Float32) -> Tuple[Float32, Float32, Float32]:
    """Returns `(height_m, slope, riparian_prox)` at world `(wx, wz)`."""
    var gn = terrain.grid_n
    var gx = max(0, min(gn - 1, Int(floor(wx / max(Float32(1e-3), terrain.cell_size_m)))))
    var gz = max(0, min(gn - 1, Int(floor(wz / max(Float32(1e-3), terrain.cell_size_m)))))
    var h = terrain.heights[gz * gn + gx]
    var hl = terrain.heights[gz * gn + max(0, gx - 1)]
    var hr = terrain.heights[gz * gn + min(gn - 1, gx + 1)]
    var hd = terrain.heights[max(0, gz - 1) * gn + gx]
    var hu = terrain.heights[min(gn - 1, gz + 1) * gn + gx]
    var dhx = (hr - hl) / max(Float32(1.0), Float32(2.0) * terrain.cell_size_m)
    var dhz = (hu - hd) / max(Float32(1.0), Float32(2.0) * terrain.cell_size_m)
    var slope = sqrt(dhx * dhx + dhz * dhz)

    # Check 5x5 grid neighbourhood for river bank proximity
    var best_d2 = Float32(100.0)
    for dz in range(-2, 3):
        var nz = gz + dz
        if nz < 0 or nz >= gn:
            continue
        for dx in range(-2, 3):
            var nx = gx + dx
            if nx < 0 or nx >= gn:
                continue
            if terrain.river_mask[nz * gn + nx]:
                var d2 = Float32(dx * dx + dz * dz)
                if d2 < best_d2:
                    best_d2 = d2
    var rip = max(Float32(0.0), Float32(1.0) - sqrt(best_d2) / Float32(3.0)) if best_d2 < Float32(10.0) else Float32(0.0)
    return (h, slope, rip)


def _too_close(
    wx: Float32,
    wz: Float32,
    min_sp: Float32,
    cell_sz: Float32,
    grid_dim: Int,
    buckets: List[List[Int]],
    plants: List[PlantInstance],
) -> Bool:
    var cx = max(0, min(grid_dim - 1, Int(floor(wx / cell_sz))))
    var cz = max(0, min(grid_dim - 1, Int(floor(wz / cell_sz))))
    var min_d2 = min_sp * min_sp
    for dz in range(-1, 2):
        var nz = cz + dz
        if nz < 0 or nz >= grid_dim:
            continue
        for dx in range(-1, 2):
            var nx = cx + dx
            if nx < 0 or nx >= grid_dim:
                continue
            ref b = buckets[nz * grid_dim + nx]
            for bi in range(len(b)):
                ref p = plants[b[bi]]
                var ddx = p.x - wx
                var ddz = p.z - wz
                if ddx * ddx + ddz * ddz < min_d2:
                    return True
    return False


def simulate_forest_succession(
    terrain: ErodedTerrain,
    biome_name: String = "temperate",
    generations: Int = 4,
    max_plants: Int = 1500,
    seed: UInt32 = 42,
) -> ForestSuccessionResult:
    """Runs multi-generation ecological seed dispersal & succession on eroded terrain."""
    var preset = biome_preset_by_name(biome_name)
    var res = ForestSuccessionResult(preset.name, 32)
    var ws = max(Float32(10.0), terrain.world_size_m)
    var max_h = max(Float32(1.0), terrain.max_elevation_m)
    var treeline_m = max_h * preset.treeline_frac
    var rng = seed if seed != 0 else UInt32(1)

    var sp_cell = max(Float32(4.0), preset.min_spacing_m)
    var gdim = max(8, min(96, Int(ws / sp_cell) + 1))
    var buckets = List[List[Int]](capacity=gdim * gdim)
    for _ in range(gdim * gdim):
        buckets.append(List[Int]())

    # Generation 0: Initial pioneer & riparian seed colonization
    var init_trials = max(60, max_plants // 3)
    for _ in range(init_trials):
        if len(res.plants) >= max_plants:
            break
        var wx = _rng_next(rng) * ws
        var wz = _rng_next(rng) * ws
        var tp = _sample_terrain_props(terrain, wx, wz)
        var h = tp[0]; var sl = tp[1]; var rip = tp[2]
        if h <= Float32(2.0) or h > treeline_m or sl > preset.max_slope:
            continue
        var prob = max(preset.forest_density * Float32(0.45), rip * preset.riparian_density)
        if _rng_next(rng) > prob:
            continue
        if _too_close(wx, wz, preset.min_spacing_m, sp_cell, gdim, buckets, res.plants):
            continue
        var role = ROLE_RIPARIAN if rip > Float32(0.35) else ROLE_PIONEER
        var sc = preset.tree_scale * (Float32(0.75) + Float32(0.55) * _rng_next(rng))
        var idx = len(res.plants)
        res.plants.append(PlantInstance(wx, h, wz, sc, _rng_next(rng) * Float32(6.2831853), role, 0, PLANT_LOD_IMPOSTOR))
        var bx = max(0, min(gdim - 1, Int(floor(wx / sp_cell))))
        var bz = max(0, min(gdim - 1, Int(floor(wz / sp_cell))))
        buckets[bz * gdim + bx].append(idx)

    # Generations 1..G: Seed dispersal around parent stands & climax succession
    for gen in range(1, max(1, generations) + 1):
        var parent_count = len(res.plants)
        if parent_count == 0 or parent_count >= max_plants:
            break
        for pi in range(parent_count):
            if len(res.plants) >= max_plants:
                break
            var parent = res.plants[pi]
            # 2 dispersed seeds per parent per generation
            for _ in range(2):
                if len(res.plants) >= max_plants:
                    break
                var ang = _rng_next(rng) * Float32(6.2831853)
                var dist = preset.min_spacing_m * (Float32(1.1) + Float32(3.2) * _rng_next(rng))
                var wx = parent.x + cos(ang) * dist
                var wz = parent.z + sin(ang) * dist
                if wx < Float32(0.0) or wx >= ws or wz < Float32(0.0) or wz >= ws:
                    continue
                var tp = _sample_terrain_props(terrain, wx, wz)
                var h = tp[0]; var sl = tp[1]; var rip = tp[2]
                if h <= Float32(2.0) or h > treeline_m or sl > preset.max_slope:
                    continue
                var prob = max(preset.forest_density, rip * preset.riparian_density)
                if _rng_next(rng) > prob:
                    continue
                var is_under = _rng_next(rng) < preset.understory_density * Float32(0.35)
                var sp_req = preset.min_spacing_m * (Float32(0.45) if is_under else Float32(1.0))
                if _too_close(wx, wz, sp_req, sp_cell, gdim, buckets, res.plants):
                    continue
                var role = ROLE_UNDERSTORY if is_under else (ROLE_RIPARIAN if rip > Float32(0.45) else (ROLE_CLIMAX if gen >= 2 else ROLE_PIONEER))
                var sc = preset.tree_scale * (Float32(0.35) if is_under else (Float32(0.8) + Float32(0.6) * _rng_next(rng)))
                var idx = len(res.plants)
                res.plants.append(PlantInstance(wx, h, wz, sc, _rng_next(rng) * Float32(6.2831853), role, gen, PLANT_LOD_IMPOSTOR))
                var bx = max(0, min(gdim - 1, Int(floor(wx / sp_cell))))
                var bz = max(0, min(gdim - 1, Int(floor(wz / sp_cell))))
                buckets[bz * gdim + bx].append(idx)

    # Tally role counts and accumulate crown-derived forest-floor blend mask
    var md = res.crown_mask_dim
    for i in range(len(res.plants)):
        ref p = res.plants[i]
        if p.species_role == ROLE_CLIMAX:
            res.role_climax_count += 1
        elif p.species_role == ROLE_RIPARIAN:
            res.role_riparian_count += 1
        elif p.species_role == ROLE_PIONEER:
            res.role_pioneer_count += 1
        else:
            res.role_understory_count += 1
        var mx = max(0, min(md - 1, Int(floor(p.x / ws * Float32(md)))))
        var mz = max(0, min(md - 1, Int(floor(p.z / ws * Float32(md)))))
        res.crown_density_mask[mz * md + mx] = min(Float32(1.0), res.crown_density_mask[mz * md + mx] + Float32(0.25) * p.scale)

    var cov_sum = Float32(0.0)
    for i in range(md * md):
        cov_sum += res.crown_density_mask[i]
    res.canopy_cover_ratio = cov_sum / Float32(md * md)
    return res^


def classify_forest_lods(
    mut forest: ForestSuccessionResult,
    cam_pos: Vec3,
    mesh_dist_m: Float32 = Float32(80.0),
    dissolve_dist_m: Float32 = Float32(120.0),
) -> Tuple[Int, Int, Int]:
    """Classifies every plant into `MESH`, `DISSOLVE` (dual mesh+impostor), or `IMPOSTOR`."""
    var n_mesh = 0
    var n_diss = 0
    var n_imp = 0
    for i in range(len(forest.plants)):
        ref p = forest.plants[i]
        var dx = p.x - cam_pos.x
        var dy = p.y - cam_pos.y
        var dz = p.z - cam_pos.z
        var d = sqrt(dx * dx + dy * dy + dz * dz)
        if d <= mesh_dist_m:
            forest.plants[i].lod_state = PLANT_LOD_MESH
            n_mesh += 1
        elif d <= dissolve_dist_m:
            forest.plants[i].lod_state = PLANT_LOD_DISSOLVE
            n_diss += 1
        else:
            forest.plants[i].lod_state = PLANT_LOD_IMPOSTOR
            n_imp += 1
    return (n_mesh, n_diss, n_imp)
