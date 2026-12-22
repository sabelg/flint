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
from std.math import cos, exp, floor, max, min, sin, sqrt

from flint.core.math import Vec3
from flint.procedural.botany import species_profile_for_biome_role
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


struct PlantInstance(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var z: Float32
    var scale: Float32
    var yaw_rad: Float32
    var species_role: Int
    var generation: Int
    var lod_state: Int
    var age_years: Float32
    var canopy_radius: Float32
    var light_exposure: Float32
    var species_id: Int

    def __init__(
        out self,
        x: Float32,
        y: Float32,
        z: Float32,
        scale: Float32,
        yaw_rad: Float32,
        species_role: Int,
        generation: Int,
        lod_state: Int,
        age_years: Float32 = Float32(10.0),
        canopy_radius: Float32 = Float32(2.5),
        light_exposure: Float32 = Float32(1.0),
        species_id: Int = 0,
    ):
        self.x = x
        self.y = y
        self.z = z
        self.scale = scale
        self.yaw_rad = yaw_rad
        self.species_role = species_role
        self.generation = generation
        self.lod_state = lod_state
        self.age_years = age_years
        self.canopy_radius = canopy_radius
        self.light_exposure = light_exposure
        self.species_id = species_id


struct ForestSuccessionResult(Copyable, Movable):
    var biome_name: String
    var plants: List[PlantInstance]
    var role_climax_count: Int
    var role_riparian_count: Int
    var role_pioneer_count: Int
    var role_understory_count: Int
    var mortality_count: Int
    var decades_simulated: Int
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
        self.mortality_count = 0
        self.decades_simulated = 0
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
    ox: Float32 = Float32(0.0),
    oz: Float32 = Float32(0.0),
) -> Bool:
    var cx = max(0, min(grid_dim - 1, Int(floor((wx - ox) / cell_sz))))
    var cz = max(0, min(grid_dim - 1, Int(floor((wz - oz) / cell_sz))))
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


def _accumulate_canopy_lai(
    plants: List[PlantInstance],
    alive: List[Bool],
    ox: Float32,
    oz: Float32,
    ws_x: Float32,
    ws_z: Float32,
    md: Int,
    mut lai_grid: List[Float32],
):
    """Rasterizes living tree crowns onto a `(md x md)` leaf-area-index (LAI) shade grid."""
    for i in range(md * md):
        lai_grid[i] = Float32(0.0)
    var inv_x = Float32(md) / max(Float32(1.0), ws_x)
    var inv_z = Float32(md) / max(Float32(1.0), ws_z)
    var cell_m = max(ws_x, ws_z) / Float32(md)
    for i in range(len(plants)):
        if not alive[i]:
            continue
        ref p = plants[i]
        var cx = Int(floor((p.x - ox) * inv_x))
        var cz = Int(floor((p.z - oz) * inv_z))
        var r_cells = max(0, min(3, Int(floor(p.canopy_radius / max(Float32(1.0), cell_m)))))
        var crown_lai = Float32(0.55) * p.scale * (Float32(0.5) if p.species_role == ROLE_UNDERSTORY else Float32(1.15))
        for dz in range(-r_cells, r_cells + 1):
            var gz = cz + dz
            if gz < 0 or gz >= md:
                continue
            for dx in range(-r_cells, r_cells + 1):
                var gx = cx + dx
                if gx < 0 or gx >= md:
                    continue
                var falloff = Float32(1.0) / (Float32(1.0) + Float32(dx * dx + dz * dz))
                lai_grid[gz * md + gx] += crown_lai * falloff


@always_inline
def _beer_lambert_light(
    lai_grid: List[Float32],
    md: Int,
    wx: Float32,
    wz: Float32,
    ox: Float32,
    oz: Float32,
    ws_x: Float32,
    ws_z: Float32,
) -> Float32:
    """Computes Beer-Lambert canopy light transmittance `I = exp(-0.75 * LAI)` in `(0, 1]`."""
    var mx = max(0, min(md - 1, Int(floor((wx - ox) / max(Float32(1.0), ws_x) * Float32(md)))))
    var mz = max(0, min(md - 1, Int(floor((wz - oz) / max(Float32(1.0), ws_z) * Float32(md)))))
    return exp(Float32(-0.75) * lai_grid[mz * md + mx])


def _run_competitive_succession_core(
    biome_name: String,
    generations: Int,
    max_plants: Int,
    seed: UInt32,
    ox: Float32,
    oz: Float32,
    ws_x: Float32,
    ws_z: Float32,
    min_h: Float32,
    max_h: Float32,
    # Grid samplers (either ErodedTerrain or arbitrary heightfield)
    grid_nx: Int,
    grid_nz: Int,
    cell_m: Float32,
    heights: List[Float32],
    moisture_grid: List[Float32],
) -> ForestSuccessionResult:
    """Core multi-decade competitive light-competition & self-thinning ecology solver."""
    var preset = biome_preset_by_name(biome_name)
    var md = 48
    var res = ForestSuccessionResult(preset.name, md)
    var rng = seed if seed != 0 else UInt32(1)
    var h_span = max(Float32(1.0), max_h - min_h)
    var treeline_m = min_h + h_span * preset.treeline_frac
    var floor_m = min_h + Float32(0.005) * h_span

    # Pre-fetch physiological parameters from BotanySpeciesProfile for all 4 roles
    var prof_climax = species_profile_for_biome_role(preset.name, ROLE_CLIMAX)
    var prof_riparian = species_profile_for_biome_role(preset.name, ROLE_RIPARIAN)
    var prof_pioneer = species_profile_for_biome_role(preset.name, ROLE_PIONEER)
    var prof_under = species_profile_for_biome_role(preset.name, ROLE_UNDERSTORY)

    var sp_cell = max(Float32(3.0), preset.min_spacing_m)
    var gdim = max(8, min(96, Int(max(ws_x, ws_z) / sp_cell) + 1))
    var buckets = List[List[Int]](capacity=gdim * gdim)
    for _ in range(gdim * gdim):
        buckets.append(List[Int]())

    var raw_plants = List[PlantInstance]()
    var alive = List[Bool]()
    var lai_grid = List[Float32](length=md * md, fill=Float32(0.0))

    # Inline terrain sampler helper values
    var inv_cm = Float32(1.0) / max(Float32(1.0e-3), cell_m)

    # Generation 0 (Decade 0): Pioneer & riparian colonization on open sunlit terrain
    var init_trials = max(80, max_plants // 2)
    for _ in range(init_trials):
        if len(raw_plants) >= max_plants:
            break
        var wx = ox + _rng_next(rng) * ws_x
        var wz = oz + _rng_next(rng) * ws_z
        var gx = max(0, min(grid_nx - 1, Int(floor((wx - ox) * inv_cm))))
        var gz = max(0, min(grid_nz - 1, Int(floor((wz - oz) * inv_cm))))
        var idx_g = gz * grid_nx + gx
        var h = heights[idx_g]
        var hl = heights[gz * grid_nx + max(0, gx - 1)]
        var hr = heights[gz * grid_nx + min(grid_nx - 1, gx + 1)]
        var hd = heights[max(0, gz - 1) * grid_nx + gx]
        var hu = heights[min(grid_nz - 1, gz + 1) * grid_nx + gx]
        var dhx = (hr - hl) * (Float32(0.5) * inv_cm)
        var dhz = (hu - hd) * (Float32(0.5) * inv_cm)
        var sl = sqrt(dhx * dhx + dhz * dhz)
        var moist = moisture_grid[idx_g]
        if h <= floor_m or h > treeline_m or sl > preset.max_slope:
            continue
        var prob = max(preset.forest_density * Float32(0.50), moist * preset.riparian_density)
        if _rng_next(rng) > prob:
            continue
        if _too_close(wx, wz, preset.min_spacing_m * Float32(0.85), sp_cell, gdim, buckets, raw_plants, ox, oz):
            continue
        var role = ROLE_RIPARIAN if moist > Float32(0.45) else ROLE_PIONEER
        var age0 = Float32(8.0) + _rng_next(rng) * Float32(12.0)
        var sc = preset.tree_scale * (Float32(0.55) + Float32(0.35) * _rng_next(rng))
        var cr = (prof_riparian.crown_radius_at_age(age0, Float32(1.0)) if role == ROLE_RIPARIAN else prof_pioneer.crown_radius_at_age(age0, Float32(1.0))) * sc
        var sid = prof_riparian.species_id if role == ROLE_RIPARIAN else prof_pioneer.species_id
        var pid = len(raw_plants)
        raw_plants.append(
            PlantInstance(
                wx, h, wz, sc, _rng_next(rng) * Float32(6.2831853),
                role, 0, PLANT_LOD_IMPOSTOR, age0, cr, Float32(1.0), sid
            )
        )
        alive.append(True)
        var bx = max(0, min(gdim - 1, Int(floor((wx - ox) / sp_cell))))
        var bz = max(0, min(gdim - 1, Int(floor((wz - oz) / sp_cell))))
        buckets[bz * gdim + bx].append(pid)

    var n_gens = max(1, generations)
    for gen in range(1, n_gens + 1):
        # 1. Update dynamic canopy LAI shade grid from currently living individuals
        _accumulate_canopy_lai(raw_plants, alive, ox, oz, ws_x, ws_z, md, lai_grid)

        # 2. Age living trees, grow crowns, and apply Beer-Lambert competitive self-thinning mortality
        var living_parents = List[Int]()
        for pi in range(len(raw_plants)):
            if not alive[pi]:
                continue
            var p = raw_plants[pi]
            var light = _beer_lambert_light(lai_grid, md, p.x, p.z, ox, oz, ws_x, ws_z)
            # Taller mature trees experience top-of-canopy light; smaller trees suffer full understory shade
            var canopy_bonus = min(Float32(0.55), (p.age_years / Float32(90.0)) * Float32(0.45))
            var eff_light = min(Float32(1.0), light + (canopy_bonus if p.species_role != ROLE_UNDERSTORY else Float32(0.0)))
            var shade_tol = prof_climax.shade_tolerance
            var max_age = prof_climax.max_age_years
            if p.species_role == ROLE_RIPARIAN:
                shade_tol = prof_riparian.shade_tolerance
                max_age = prof_riparian.max_age_years
            elif p.species_role == ROLE_PIONEER:
                shade_tol = prof_pioneer.shade_tolerance
                max_age = prof_pioneer.max_age_years
            elif p.species_role == ROLE_UNDERSTORY:
                shade_tol = prof_under.shade_tolerance
                max_age = prof_under.max_age_years

            # Light-starvation & senescence mortality: shade-intolerant pioneers thin out under closed canopy
            var min_light_req = Float32(1.0) - shade_tol
            if eff_light < min_light_req * Float32(0.85) or p.age_years > max_age * Float32(1.15):
                var die_prob = Float32(0.55) if eff_light < min_light_req * Float32(0.65) else Float32(0.28)
                if _rng_next(rng) < die_prob:
                    alive[pi] = False
                    res.mortality_count += 1
                    continue

            # Surviving plant grows by +10 years (1 decade) proportional to light availability
            var new_age = p.age_years + Float32(10.0)
            var growth_mul = Float32(1.0) + Float32(0.10) * eff_light
            var new_scale = min(preset.tree_scale * Float32(1.65), p.scale * growth_mul)
            var new_cr = p.canopy_radius * (Float32(1.0) + Float32(0.08) * eff_light)
            raw_plants[pi].age_years = new_age
            raw_plants[pi].scale = new_scale
            raw_plants[pi].canopy_radius = new_cr
            raw_plants[pi].light_exposure = eff_light
            living_parents.append(pi)

        # 3. Seed dispersal & niche-filtered recruitment around living parents
        var n_par = len(living_parents)
        if n_par == 0:
            break
        var active_count = n_par
        for k_par in range(n_par):
            if active_count >= max_plants:
                break
            var parent = raw_plants[living_parents[k_par]]
            for _ in range(2):
                if active_count >= max_plants:
                    break
                var ang = _rng_next(rng) * Float32(6.2831853)
                var dist = preset.min_spacing_m * (Float32(0.95) + Float32(2.8) * _rng_next(rng))
                var wx = parent.x + cos(ang) * dist
                var wz = parent.z + sin(ang) * dist
                if wx < ox or wx >= ox + ws_x or wz < oz or wz >= oz + ws_z:
                    continue
                var gx = max(0, min(grid_nx - 1, Int(floor((wx - ox) * inv_cm))))
                var gz = max(0, min(grid_nz - 1, Int(floor((wz - oz) * inv_cm))))
                var idx_g = gz * grid_nx + gx
                var h = heights[idx_g]
                var hl = heights[gz * grid_nx + max(0, gx - 1)]
                var hr = heights[gz * grid_nx + min(grid_nx - 1, gx + 1)]
                var hd = heights[max(0, gz - 1) * grid_nx + gx]
                var hu = heights[min(grid_nz - 1, gz + 1) * grid_nx + gx]
                var dhx = (hr - hl) * (Float32(0.5) * inv_cm)
                var dhz = (hu - hd) * (Float32(0.5) * inv_cm)
                var sl = sqrt(dhx * dhx + dhz * dhz)
                var moist = moisture_grid[idx_g]
                if h <= floor_m or h > treeline_m or sl > preset.max_slope:
                    continue

                var light = _beer_lambert_light(lai_grid, md, wx, wz, ox, oz, ws_x, ws_z)
                var prob = max(preset.forest_density, moist * preset.riparian_density)
                if _rng_next(rng) > prob:
                    continue

                # Ecological niche selection driven by light & moisture:
                # - Wet riverbanks -> riparian
                # - Deep canopy shade (`light < 0.55`) -> shade-tolerant climax or understory
                # - Open sunlit gap (`light >= 0.72`) -> pioneer (or climax in late succession)
                var role = ROLE_PIONEER
                if moist > Float32(0.48):
                    role = ROLE_RIPARIAN
                elif light < Float32(0.52):
                    if _rng_next(rng) < preset.understory_density * Float32(0.55):
                        role = ROLE_UNDERSTORY
                    else:
                        role = ROLE_CLIMAX
                elif gen >= 2 and light < Float32(0.82):
                    role = ROLE_CLIMAX
                elif _rng_next(rng) < preset.understory_density * Float32(0.25):
                    role = ROLE_UNDERSTORY

                var is_under = role == ROLE_UNDERSTORY
                var sp_req = preset.min_spacing_m * (Float32(0.45) if is_under else Float32(0.95))
                if _too_close(wx, wz, sp_req, sp_cell, gdim, buckets, raw_plants, ox, oz):
                    continue

                var age_init = Float32(6.0) + _rng_next(rng) * Float32(10.0)
                var sc = preset.tree_scale * (
                    Float32(0.38) if is_under else (Float32(0.65) + Float32(0.55) * _rng_next(rng))
                )
                var sid = prof_climax.species_id
                var cr = prof_climax.crown_radius_at_age(age_init, light) * sc
                if role == ROLE_RIPARIAN:
                    sid = prof_riparian.species_id
                    cr = prof_riparian.crown_radius_at_age(age_init, light) * sc
                elif role == ROLE_PIONEER:
                    sid = prof_pioneer.species_id
                    cr = prof_pioneer.crown_radius_at_age(age_init, light) * sc
                elif role == ROLE_UNDERSTORY:
                    sid = prof_under.species_id
                    cr = prof_under.crown_radius_at_age(age_init, light) * sc

                var pid = len(raw_plants)
                raw_plants.append(
                    PlantInstance(
                        wx, h, wz, sc, _rng_next(rng) * Float32(6.2831853),
                        role, gen, PLANT_LOD_IMPOSTOR, age_init, cr, light, sid
                    )
                )
                alive.append(True)
                var bx = max(0, min(gdim - 1, Int(floor((wx - ox) / sp_cell))))
                var bz = max(0, min(gdim - 1, Int(floor((wz - oz) / sp_cell))))
                buckets[bz * gdim + bx].append(pid)
                active_count += 1

    # Compact surviving plants, recompute final crown mask & role counts
    for i in range(len(raw_plants)):
        if not alive[i]:
            continue
        var p = raw_plants[i]
        res.plants.append(p)
        if p.species_role == ROLE_CLIMAX:
            res.role_climax_count += 1
        elif p.species_role == ROLE_RIPARIAN:
            res.role_riparian_count += 1
        elif p.species_role == ROLE_PIONEER:
            res.role_pioneer_count += 1
        else:
            res.role_understory_count += 1

    res.decades_simulated = n_gens
    var final_alive = List[Bool](length=len(res.plants), fill=True)
    _accumulate_canopy_lai(res.plants, final_alive, ox, oz, ws_x, ws_z, md, res.crown_density_mask)
    var cov_sum = Float32(0.0)
    for i in range(md * md):
        var c_frac = Float32(1.0) - exp(Float32(-0.85) * res.crown_density_mask[i])
        res.crown_density_mask[i] = c_frac
        cov_sum += c_frac
    res.canopy_cover_ratio = cov_sum / Float32(md * md)
    return res^


def simulate_forest_succession(
    terrain: ErodedTerrain,
    biome_name: String = "temperate",
    generations: Int = 4,
    max_plants: Int = 1500,
    seed: UInt32 = 42,
) -> ForestSuccessionResult:
    """Runs multi-decade competitive light-competition & self-thinning succession on `ErodedTerrain`."""
    var gn = terrain.grid_n
    var ws = max(Float32(10.0), terrain.world_size_m)
    var moisture = List[Float32](length=gn * gn, fill=Float32(0.25))
    # Derive soil moisture from river-bank proximity + drainage area
    for gz in range(gn):
        for gx in range(gn):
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
            moisture[gz * gn + gx] = max(Float32(0.18), rip)

    return _run_competitive_succession_core(
        biome_name,
        generations,
        max_plants,
        seed,
        Float32(0.0),
        Float32(0.0),
        ws,
        ws,
        Float32(0.0),
        max(Float32(1.0), terrain.max_elevation_m),
        gn,
        gn,
        terrain.cell_size_m,
        terrain.heights,
        moisture,
    )


def simulate_competitive_succession_on_heightfield(
    heights: List[Float32],
    wetness: List[Float32],
    nx: Int,
    nz: Int,
    cell_size: Float32,
    origin: Vec3 = Vec3(),
    biome_name: String = "temperate",
    generations: Int = 5,
    max_plants: Int = 800,
    seed: UInt32 = 42,
) -> ForestSuccessionResult:
    """Runs competitive multi-decade forest succession directly on any `(nx x nz)` heightfield."""
    var n2 = nx * nz
    if nx < 2 or nz < 2 or len(heights) < n2:
        return ForestSuccessionResult(biome_name, 32)
    var lo = heights[0]
    var hi = heights[0]
    for i in range(n2):
        if heights[i] < lo:
            lo = heights[i]
        if heights[i] > hi:
            hi = heights[i]
    var moist = List[Float32](length=n2, fill=Float32(0.35))
    if len(wetness) >= n2:
        for i in range(n2):
            moist[i] = max(Float32(0.05), min(Float32(1.0), wetness[i]))
    var ws_x = Float32(nx - 1) * max(Float32(0.1), cell_size)
    var ws_z = Float32(nz - 1) * max(Float32(0.1), cell_size)
    return _run_competitive_succession_core(
        biome_name,
        generations,
        max_plants,
        seed,
        origin.x,
        origin.z,
        ws_x,
        ws_z,
        lo - Float32(1.0),
        max(lo + Float32(1.0), hi),
        nx,
        nz,
        cell_size,
        heights,
        moist,
    )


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
