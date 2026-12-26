"""Pure-Mojo 1.2 Hierarchical Rule-Driven Biome Scatter PCG Graph (`flint.procedural.biome_scatter`).

Implements a deterministic multi-layer biome ecosystem solver (`BiomeScatterGraph`) supporting:
  - Altitude, slope, compass aspect, moisture/FBM noise, waterline, and discrete mean curvature masks
  - Spatial exclusion zones (disc/sphere, AABB footprints, road/path corridors)
  - Per-layer Poisson-disk `exclusion_radius` and cross-layer trunk/obstacle clearance
  - Multi-tier parent-child ecological clustering (e.g. canopy trees -> shaded ferns/mushrooms -> moss/pebbles)
  - Reproducible instance transforms (`pos`, `rot`, `scale`, `species_id`, `tint`, `normal`, `parent_index`)
    with direct `Mat4` / `ScatterPlacement` adapters for `Stage3D.scatter` and GPU instancing.
"""
from std.collections import Dict, List
from std.math import abs, floor, isfinite, max, min, sqrt
from flint.assets.model import NativeMesh
from flint.core.detmath import PI, det_atan2, det_cos, det_sin
from flint.core.math import Mat4, Quat, Vec3
from flint.core.rng import DetRng
from flint.core.transform import trs
from flint.procedural.botany import BotanySpeciesProfile, species_profile_for_biome_role
from flint.procedural.forest_succession import (
    ForestSuccessionResult,
    ROLE_CLIMAX,
    ROLE_PIONEER,
    ROLE_RIPARIAN,
    ROLE_UNDERSTORY,
    simulate_competitive_succession_on_heightfield,
)
from flint.procedural.noise import fbm2d
from flint.procedural.weathering import compute_vertex_mean_curvature
from flint.procedural._scatter_sampler import ScatterPlacement

comptime _DEG_TO_RAD: Float32 = Float32(0.017453292519943295)
comptime _RAD_TO_DEG: Float32 = Float32(57.29577951308232)
comptime _MAX_LAYER_INSTANCES: Int = 65536

comptime EXCLUSION_DISC_XZ: Int = 0
comptime EXCLUSION_SPHERE: Int = 1
comptime EXCLUSION_AABB: Int = 2
comptime EXCLUSION_CORRIDOR_XZ: Int = 3


@always_inline
def _clamp01(v: Float32) -> Float32:
    if not isfinite(v):
        return Float32(0.0)
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _is_finite_v3(v: Vec3) -> Bool:
    return isfinite(v.x) and isfinite(v.y) and isfinite(v.z)


@always_inline
def _cell_key_3d(ix: Int, iy: Int, iz: Int) -> UInt64:
    var h = UInt64(ix) * UInt64(0x9E3779B97F4A7C15)
    h ^= UInt64(iy) * UInt64(0xBF58476D1CE4E5B9)
    h ^= UInt64(iz) * UInt64(0x94D049BB133111EB)
    h ^= h >> 30
    return h


@always_inline
def _cell_key_2d(ix: Int, iz: Int) -> UInt64:
    var h = UInt64(ix) * UInt64(0x9E3779B97F4A7C15)
    h ^= UInt64(iz) * UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 30
    return h


@always_inline
def _shortest_arc_from_up(n: Vec3) -> Quat:
    var d = n.y
    if d > Float32(0.9999):
        return Quat.identity()
    if d < Float32(-0.9999):
        return Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), PI)
    return Quat(n.z, Float32(0.0), -n.x, Float32(1.0) + d).normalized()


@always_inline
def _point_seg_dist2_xz(px: Float32, pz: Float32, ax: Float32, az: Float32, bx: Float32, bz: Float32) -> Float32:
    var abx = bx - ax
    var abz = bz - az
    var denom = abx * abx + abz * abz
    var t = Float32(0.0)
    if denom > Float32(1e-10):
        t = _clamp01(((px - ax) * abx + (pz - az) * abz) / denom)
    var dx = px - (ax + abx * t)
    var dz = pz - (az + abz * t)
    return dx * dx + dz * dz


@fieldwise_init
struct BiomeExclusionZone(Copyable, Movable):
    """Spatial exclusion volume (disc, sphere, AABB footprint, or XZ road/path corridor)."""
    var kind: Int
    var a: Vec3
    var b: Vec3
    var radius: Float32

    @staticmethod
    def disc_xz(center: Vec3, radius: Float32) -> Self:
        return Self(EXCLUSION_DISC_XZ, center, center, max(Float32(0.0), radius))

    @staticmethod
    def sphere(center: Vec3, radius: Float32) -> Self:
        return Self(EXCLUSION_SPHERE, center, center, max(Float32(0.0), radius))

    @staticmethod
    def aabb(box_min: Vec3, box_max: Vec3) -> Self:
        return Self(
            EXCLUSION_AABB,
            Vec3(min(box_min.x, box_max.x), min(box_min.y, box_max.y), min(box_min.z, box_max.z)),
            Vec3(max(box_min.x, box_max.x), max(box_min.y, box_max.y), max(box_min.z, box_max.z)),
            Float32(0.0),
        )

    @staticmethod
    def corridor_xz(start: Vec3, end: Vec3, half_width: Float32) -> Self:
        return Self(EXCLUSION_CORRIDOR_XZ, start, end, max(Float32(0.0), half_width))

    def contains(self, p: Vec3, extra_pad: Float32 = 0.0) -> Bool:
        var r = self.radius + max(Float32(0.0), extra_pad)
        if self.kind == EXCLUSION_DISC_XZ:
            var dx = p.x - self.a.x
            var dz = p.z - self.a.z
            return dx * dx + dz * dz <= r * r
        elif self.kind == EXCLUSION_SPHERE:
            return (p - self.a).length_squared() <= r * r
        elif self.kind == EXCLUSION_AABB:
            var pad = max(Float32(0.0), extra_pad)
            return (
                p.x >= self.a.x - pad
                and p.x <= self.b.x + pad
                and p.y >= self.a.y - pad
                and p.y <= self.b.y + pad
                and p.z >= self.a.z - pad
                and p.z <= self.b.z + pad
            )
        elif self.kind == EXCLUSION_CORRIDOR_XZ:
            return _point_seg_dist2_xz(p.x, p.z, self.a.x, self.a.z, self.b.x, self.b.z) <= r * r
        return False


@fieldwise_init
struct BiomeLayerRule(Copyable, Movable):
    """Declarative ecological rule for one layer inside `BiomeScatterGraph`."""
    var name: String
    var species_id: Int
    var target_count: Int
    var parent_layer_id: Int
    var children_per_parent_min: Int
    var children_per_parent_max: Int
    var cluster_radius_min: Float32
    var cluster_radius_max: Float32
    var require_parent_shade: Bool
    var exclusion_radius: Float32
    var canopy_radius: Float32
    var blocks_other_layers: Bool
    var min_altitude: Float32
    var max_altitude: Float32
    var min_slope_deg: Float32
    var max_slope_deg: Float32
    var use_aspect_mask: Bool
    var preferred_aspect_deg: Float32
    var aspect_tolerance_deg: Float32
    var moisture_min: Float32
    var moisture_max: Float32
    var noise_scale: Float32
    var noise_octaves: Int
    var noise_seed_offset: Int
    var min_curvature: Float32
    var max_curvature: Float32
    var align_normal: Bool
    var normal_align_strength: Float32
    var yaw_jitter_deg: Float32
    var tilt_max_deg: Float32
    var scale_min: Float32
    var scale_max: Float32
    var vertical_scale_jitter: Float32
    var tint_min: Vec3
    var tint_max: Vec3

    @staticmethod
    def make(
        name: String,
        species_id: Int,
        target_count: Int = 64,
        exclusion_radius: Float32 = 1.0,
    ) -> Self:
        return Self(
            name=name,
            species_id=species_id,
            target_count=max(0, min(target_count, _MAX_LAYER_INSTANCES)),
            parent_layer_id=-1,
            children_per_parent_min=2,
            children_per_parent_max=5,
            cluster_radius_min=Float32(0.5),
            cluster_radius_max=Float32(3.0),
            require_parent_shade=False,
            exclusion_radius=max(Float32(0.0), exclusion_radius),
            canopy_radius=Float32(0.0),
            blocks_other_layers=False,
            min_altitude=Float32(-1e6),
            max_altitude=Float32(1e6),
            min_slope_deg=Float32(0.0),
            max_slope_deg=Float32(90.0),
            use_aspect_mask=False,
            preferred_aspect_deg=Float32(0.0),
            aspect_tolerance_deg=Float32(90.0),
            moisture_min=Float32(0.0),
            moisture_max=Float32(1.0),
            noise_scale=Float32(0.05),
            noise_octaves=4,
            noise_seed_offset=0,
            min_curvature=Float32(-1e6),
            max_curvature=Float32(1e6),
            align_normal=True,
            normal_align_strength=Float32(1.0),
            yaw_jitter_deg=Float32(180.0),
            tilt_max_deg=Float32(5.0),
            scale_min=Float32(0.85),
            scale_max=Float32(1.15),
            vertical_scale_jitter=Float32(0.08),
            tint_min=Vec3(0.88, 0.90, 0.85),
            tint_max=Vec3(1.0, 1.0, 1.0),
        )


struct BiomeInstance(Copyable, Movable):
    """Single deterministic scattered ecosystem instance transform & ecological phenotype metadata."""
    var pos: Vec3
    var rot: Quat
    var scale: Vec3
    var species_id: Int
    var layer_id: Int
    var parent_index: Int
    var tint: Vec3
    var normal: Vec3
    var age_years: Float32
    var canopy_radius: Float32
    var light_exposure: Float32
    var species_role: Int

    def __init__(
        out self,
        pos: Vec3,
        rot: Quat,
        scale: Vec3,
        species_id: Int,
        layer_id: Int,
        parent_index: Int,
        tint: Vec3,
        normal: Vec3,
        age_years: Float32 = Float32(35.0),
        canopy_radius: Float32 = Float32(2.5),
        light_exposure: Float32 = Float32(1.0),
        species_role: Int = ROLE_CLIMAX,
    ):
        self.pos = pos
        self.rot = rot
        self.scale = scale
        self.species_id = species_id
        self.layer_id = layer_id
        self.parent_index = parent_index
        self.tint = tint
        self.normal = normal
        self.age_years = age_years
        self.canopy_radius = canopy_radius
        self.light_exposure = light_exposure
        self.species_role = species_role

    def to_mat4(self) -> Mat4:
        return trs(self.pos, self.rot, self.scale)


struct BiomeScatterResult(Copyable, Movable):
    """Output of `BiomeScatterGraph.evaluate` ready for `Stage3D.scatter` and GPU instancing."""
    var instances: List[BiomeInstance]
    var layer_counts: List[Int]

    def __init__(out self, layer_count: Int = 0):
        self.instances = List[BiomeInstance]()
        self.layer_counts = List[Int](length=layer_count, fill=0)

    def total_count(self) -> Int:
        return len(self.instances)

    def instances_for_layer(self, layer_id: Int) -> List[BiomeInstance]:
        var out = List[BiomeInstance]()
        for i in range(len(self.instances)):
            if self.instances[i].layer_id == layer_id:
                out.append(self.instances[i].copy())
        return out^

    def instances_for_species(self, species_id: Int) -> List[BiomeInstance]:
        var out = List[BiomeInstance]()
        for i in range(len(self.instances)):
            if self.instances[i].species_id == species_id:
                out.append(self.instances[i].copy())
        return out^

    def to_instance_matrices(self, species_id: Int = -1) -> List[Mat4]:
        """Returns `Mat4` instance transforms for `species_id` (or all species if `< 0`)."""
        var out = List[Mat4]()
        for i in range(len(self.instances)):
            if species_id < 0 or self.instances[i].species_id == species_id:
                out.append(self.instances[i].to_mat4())
        return out^

    def to_scatter_placements(self, species_id: Int = -1) -> List[ScatterPlacement]:
        """Adapts biome instances to `ScatterPlacement` for `Stage3D.scatter` compatibility."""
        var out = List[ScatterPlacement]()
        for i in range(len(self.instances)):
            if species_id < 0 or self.instances[i].species_id == species_id:
                ref inst = self.instances[i]
                var avg_scale = (inst.scale.x + inst.scale.y + inst.scale.z) * Float32(1.0 / 3.0)
                out.append(ScatterPlacement(inst.pos, inst.rot, avg_scale, inst.normal))
        return out^


@fieldwise_init
struct _SurfaceSample(Copyable, ImplicitlyCopyable, Movable):
    var valid: Bool
    var pos: Vec3
    var normal: Vec3
    var curvature: Float32


struct _SpatialObstacleHash(Movable):
    var cell_size: Float64
    var inv_cell: Float64
    var max_inserted_radius: Float32
    var positions: List[Vec3]
    var radii: List[Float32]
    var owner_tags: List[Int]
    var grid: Dict[UInt64, List[Int]]

    def __init__(out self, cell_size: Float32):
        self.cell_size = max(0.25, Float64(cell_size))
        self.inv_cell = 1.0 / self.cell_size
        self.max_inserted_radius = Float32(0.0)
        self.positions = List[Vec3]()
        self.radii = List[Float32]()
        self.owner_tags = List[Int]()
        self.grid = Dict[UInt64, List[Int]]()

    def _coord(self, v: Float32) -> Int:
        var f = Float64(v) * self.inv_cell
        return Int(floor(max(-4.0e18, min(4.0e18, f)))) if isfinite(f) else 0

    def is_blocked(self, p: Vec3, query_radius: Float32, ignore_tag: Int = -1) -> Bool:
        if len(self.positions) == 0:
            return False
        var ix = self._coord(p.x)
        var iy = self._coord(p.y)
        var iz = self._coord(p.z)
        var reach = max(Float32(0.0), query_radius) + self.max_inserted_radius
        var span = max(1, Int(floor(Float64(reach) * self.inv_cell)) + 1)
        var clamped_span = min(span, 12)
        for dz in range(-clamped_span, clamped_span + 1):
            for dy in range(-clamped_span, clamped_span + 1):
                for dx in range(-clamped_span, clamped_span + 1):
                    var k = _cell_key_3d(ix + dx, iy + dy, iz + dz)
                    if k in self.grid:
                        try:
                            ref bucket = self.grid[k]
                            for bi in range(len(bucket)):
                                var idx = bucket[bi]
                                if ignore_tag >= 0 and self.owner_tags[idx] == ignore_tag:
                                    continue
                                var min_d = Float64(query_radius + self.radii[idx])
                                var ddx = Float64(p.x) - Float64(self.positions[idx].x)
                                var ddy = Float64(p.y) - Float64(self.positions[idx].y)
                                var ddz = Float64(p.z) - Float64(self.positions[idx].z)
                                if ddx * ddx + ddy * ddy + ddz * ddz < min_d * min_d:
                                    return True
                        except:
                            pass
        return False

    def insert(mut self, p: Vec3, radius: Float32, owner_tag: Int = -1):
        var idx = len(self.positions)
        var r = max(Float32(0.0), radius)
        if r > self.max_inserted_radius:
            self.max_inserted_radius = r
        self.positions.append(p)
        self.radii.append(r)
        self.owner_tags.append(owner_tag)
        var k = _cell_key_3d(self._coord(p.x), self._coord(p.y), self._coord(p.z))
        if k in self.grid:
            try:
                self.grid[k].append(idx)
            except:
                pass
        else:
            var nl = List[Int]()
            nl.append(idx)
            self.grid[k] = nl^


struct _SurfaceTriangleIndex(Movable):
    """Area-weighted triangle CDF plus XZ spatial lookup grid for fast parent-anchored child snapping."""
    var tri_i0: List[Int]
    var tri_i1: List[Int]
    var tri_i2: List[Int]
    var tri_fn: List[Vec3]
    var cdf: List[Float64]
    var curvatures: List[Float32]
    var has_normals: Bool
    var xz_inv_cell: Float64
    var xz_grid: Dict[UInt64, List[Int]]

    def __init__(out self, mesh: NativeMesh):
        self.tri_i0 = List[Int]()
        self.tri_i1 = List[Int]()
        self.tri_i2 = List[Int]()
        self.tri_fn = List[Vec3]()
        self.cdf = List[Float64]()
        self.curvatures = compute_vertex_mean_curvature(mesh)
        var vc = mesh.vertex_count()
        var tc = mesh.triangle_count()
        self.has_normals = len(mesh.normals) >= vc * 3
        self.xz_inv_cell = 0.5
        self.xz_grid = Dict[UInt64, List[Int]]()

        if vc < 3 or tc <= 0:
            return

        var has_idx = len(mesh.indices) >= tc * 3
        var total_area = 0.0
        var min_x = Float32(1e30)
        var max_x = Float32(-1e30)
        var min_z = Float32(1e30)
        var max_z = Float32(-1e30)

        for ti in range(tc):
            var i0 = mesh.indices[ti * 3] if has_idx else ti * 3
            var i1 = mesh.indices[ti * 3 + 1] if has_idx else ti * 3 + 1
            var i2 = mesh.indices[ti * 3 + 2] if has_idx else ti * 3 + 2
            if i0 < 0 or i0 >= vc or i1 < 0 or i1 >= vc or i2 < 0 or i2 >= vc:
                continue
            var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
            var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
            var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
            if not (_is_finite_v3(p0) and _is_finite_v3(p1) and _is_finite_v3(p2)):
                continue
            var cr = (p1 - p0).cross(p2 - p0)
            var l2 = cr.length_squared()
            if not isfinite(l2) or l2 <= Float32(1e-16):
                continue
            var clen = sqrt(l2)
            total_area += 0.5 * Float64(clen)
            self.tri_i0.append(i0)
            self.tri_i1.append(i1)
            self.tri_i2.append(i2)
            self.tri_fn.append(cr * (Float32(1.0) / clen))
            self.cdf.append(total_area)
            min_x = min(min_x, min(p0.x, min(p1.x, p2.x)))
            max_x = max(max_x, max(p0.x, max(p1.x, p2.x)))
            min_z = min(min_z, min(p0.z, min(p1.z, p2.z)))
            max_z = max(max_z, max(p0.z, max(p1.z, p2.z)))

        var valid_n = len(self.cdf)
        if valid_n == 0 or total_area <= 1e-10:
            return
        var inv_tot = 1.0 / total_area
        for i in range(valid_n):
            self.cdf[i] *= inv_tot
        self.cdf[valid_n - 1] = 1.0

        # Build XZ spatial grid over triangles for fast height snapping of child clusters
        var span_xz = max(Float32(1.0), max(max_x - min_x, max_z - min_z))
        var cell = max(0.5, Float64(span_xz) / 24.0)
        self.xz_inv_cell = 1.0 / cell
        for ti in range(valid_n):
            var i0 = self.tri_i0[ti]
            var i1 = self.tri_i1[ti]
            var i2 = self.tri_i2[ti]
            var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
            var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
            var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
            var x0 = Int(floor(Float64(min(p0.x, min(p1.x, p2.x))) * self.xz_inv_cell))
            var x1 = Int(floor(Float64(max(p0.x, max(p1.x, p2.x))) * self.xz_inv_cell))
            var z0 = Int(floor(Float64(min(p0.z, min(p1.z, p2.z))) * self.xz_inv_cell))
            var z1 = Int(floor(Float64(max(p0.z, max(p1.z, p2.z))) * self.xz_inv_cell))
            for gx in range(x0, min(x0 + 64, x1 + 1)):
                for gz in range(z0, min(z0 + 64, z1 + 1)):
                    var k = _cell_key_2d(gx, gz)
                    if k in self.xz_grid:
                        try:
                            self.xz_grid[k].append(ti)
                        except:
                            pass
                    else:
                        var nl = List[Int]()
                        nl.append(ti)
                        self.xz_grid[k] = nl^

    def sample_random(self, mesh: NativeMesh, mut rng: DetRng) -> _SurfaceSample:
        var n_tris = len(self.cdf)
        if n_tris == 0:
            return _SurfaceSample(False, Vec3(), Vec3(0.0, 1.0, 0.0), Float32(0.0))
        var u = Float64(rng.next_f32())
        var lo = 0
        var hi = n_tris - 1
        while lo < hi:
            var mid = (lo + hi) >> 1
            if self.cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        var ti = lo
        var r1 = sqrt(rng.next_f32())
        var r2 = rng.next_f32()
        var w0 = Float32(1.0) - r1
        var w1 = r1 * (Float32(1.0) - r2)
        var w2 = r1 * r2
        return self._eval_bary(mesh, ti, w0, w1, w2)

    def _eval_bary(self, mesh: NativeMesh, ti: Int, w0: Float32, w1: Float32, w2: Float32) -> _SurfaceSample:
        var i0 = self.tri_i0[ti]
        var i1 = self.tri_i1[ti]
        var i2 = self.tri_i2[ti]
        var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
        var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
        var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
        var pos = p0 * w0 + p1 * w1 + p2 * w2
        var n = self.tri_fn[ti]
        if self.has_normals:
            var n0 = Vec3(mesh.normals[i0 * 3], mesh.normals[i0 * 3 + 1], mesh.normals[i0 * 3 + 2])
            var n1 = Vec3(mesh.normals[i1 * 3], mesh.normals[i1 * 3 + 1], mesh.normals[i1 * 3 + 2])
            var n2 = Vec3(mesh.normals[i2 * 3], mesh.normals[i2 * 3 + 1], mesh.normals[i2 * 3 + 2])
            var ni = n0 * w0 + n1 * w1 + n2 * w2
            if _is_finite_v3(ni) and ni.length_squared() > Float32(1e-8):
                n = ni.normalized()
        var curv = self.curvatures[i0] * w0 + self.curvatures[i1] * w1 + self.curvatures[i2] * w2
        return _SurfaceSample(True, pos, n, curv)

    def project_xz(self, mesh: NativeMesh, x: Float32, z: Float32, ref_y: Float32) -> _SurfaceSample:
        """Projects `(x, z)` onto the triangle whose XZ footprint contains `(x, z)` nearest to `ref_y`."""
        var gx = Int(floor(Float64(x) * self.xz_inv_cell))
        var gz = Int(floor(Float64(z) * self.xz_inv_cell))
        var best = _SurfaceSample(False, Vec3(), Vec3(0.0, 1.0, 0.0), Float32(0.0))
        var best_dy = Float32(1e30)

        var k = _cell_key_2d(gx, gz)
        var opt = self.xz_grid.get(k)
        if not opt:
            return best
        var bucket = opt.value().copy()
        for bi in range(len(bucket)):
            var ti = bucket[bi]
            var i0 = self.tri_i0[ti]
            var i1 = self.tri_i1[ti]
            var i2 = self.tri_i2[ti]
            var ax = mesh.positions[i0 * 3]; var az = mesh.positions[i0 * 3 + 2]
            var bx = mesh.positions[i1 * 3]; var bz = mesh.positions[i1 * 3 + 2]
            var cx = mesh.positions[i2 * 3]; var cz = mesh.positions[i2 * 3 + 2]

            var v0x = bx - ax; var v0z = bz - az
            var v1x = cx - ax; var v1z = cz - az
            var v2x = x - ax; var v2z = z - az
            var det = v0x * v1z - v1x * v0z
            if abs(det) < Float32(1e-8):
                continue
            var inv_det = Float32(1.0) / det
            var u = (v2x * v1z - v1x * v2z) * inv_det
            var v = (v0x * v2z - v2x * v0z) * inv_det
            var w = Float32(1.0) - u - v
            if u >= Float32(-1e-4) and v >= Float32(-1e-4) and w >= Float32(-1e-4):
                var s = self._eval_bary(mesh, ti, _clamp01(w), _clamp01(u), _clamp01(v))
                var dy = abs(s.pos.y - ref_y)
                if dy < best_dy:
                    best_dy = dy
                    best = s
        return best


def _eval_moisture(pos: Vec3, rule: BiomeLayerRule, seed: Int) -> Float32:
    var freq = max(Float32(1e-5), rule.noise_scale)
    var oct = max(1, min(8, rule.noise_octaves))
    var nv = fbm2d(pos.x * freq, pos.z * freq, octaves=oct, seed=seed + rule.noise_seed_offset)
    return _clamp01(Float32(0.5) + Float32(0.5) * nv)


def _passes_environment_masks(
    sample: _SurfaceSample,
    rule: BiomeLayerRule,
    exclusions: List[BiomeExclusionZone],
    seed: Int,
) -> Tuple[Bool, Float32]:
    """Evaluates altitude, slope, aspect, curvature, moisture/noise, and exclusion zones. Returns `(ok, moisture)`."""
    if not sample.valid or not _is_finite_v3(sample.pos):
        return (False, Float32(0.0))

    # 1. Altitude band
    if sample.pos.y < rule.min_altitude or sample.pos.y > rule.max_altitude:
        return (False, Float32(0.0))

    # 2. Slope angle (0 deg = flat upward normal.y=1; 90 deg = vertical normal.y=0)
    var min_slope = max(Float32(0.0), min(Float32(90.0), rule.min_slope_deg))
    var max_slope = max(min_slope, min(Float32(90.0), rule.max_slope_deg))
    var min_ny = det_cos(max_slope * _DEG_TO_RAD)
    var max_ny = det_cos(min_slope * _DEG_TO_RAD)
    if sample.normal.y < min_ny - Float32(1e-4) or sample.normal.y > max_ny + Float32(1e-4):
        return (False, Float32(0.0))

    # 3. Aspect mask (compass direction on XZ plane: 0=+Z north, 90=+X east, 180=-Z south, 270=-X west)
    if rule.use_aspect_mask:
        var horiz_len = sqrt(sample.normal.x * sample.normal.x + sample.normal.z * sample.normal.z)
        if horiz_len > Float32(1e-3):
            var az_rad = det_atan2(sample.normal.x, sample.normal.z)
            var az_deg = az_rad * _RAD_TO_DEG
            if az_deg < Float32(0.0):
                az_deg += Float32(360.0)
            var pref = rule.preferred_aspect_deg
            while pref < Float32(0.0):
                pref += Float32(360.0)
            while pref >= Float32(360.0):
                pref -= Float32(360.0)
            var diff = abs(az_deg - pref)
            if diff > Float32(180.0):
                diff = Float32(360.0) - diff
            if diff > max(Float32(0.0), rule.aspect_tolerance_deg):
                return (False, Float32(0.0))

    # 4. Discrete mean curvature mask
    if sample.curvature < rule.min_curvature or sample.curvature > rule.max_curvature:
        return (False, Float32(0.0))

    # 5. Exclusion zones (roads, rivers, plazas, buildings)
    for zi in range(len(exclusions)):
        if exclusions[zi].contains(sample.pos, rule.exclusion_radius * Float32(0.5)):
            return (False, Float32(0.0))

    # 6. Moisture / FBM noise mask
    var moisture = _eval_moisture(sample.pos, rule, seed)
    if moisture < rule.moisture_min or moisture > rule.moisture_max:
        return (False, moisture)

    return (True, moisture)


def _make_biome_instance(
    sample: _SurfaceSample,
    rule: BiomeLayerRule,
    layer_id: Int,
    parent_index: Int,
    moisture: Float32,
    mut rng: DetRng,
) -> BiomeInstance:
    var q_align = Quat.identity()
    if rule.align_normal:
        var full_align = _shortest_arc_from_up(sample.normal)
        var s = _clamp01(rule.normal_align_strength)
        q_align = Quat.identity().nlerp(full_align, s) if s < Float32(0.999) else full_align

    var eff_yaw = max(Float32(0.0), rule.yaw_jitter_deg)
    var yaw_rad = (rng.next_f32() * Float32(2.0) - Float32(1.0)) * eff_yaw * _DEG_TO_RAD
    var q_yaw = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), yaw_rad)

    var q_tilt = Quat.identity()
    var eff_tilt = max(Float32(0.0), min(Float32(85.0), rule.tilt_max_deg))
    if eff_tilt > Float32(0.0):
        var phi = rng.next_f32() * (Float32(2.0) * PI)
        var tilt_rad = rng.next_f32() * eff_tilt * _DEG_TO_RAD
        q_tilt = Quat.from_axis_angle(Vec3(det_cos(phi), Float32(0.0), det_sin(phi)), tilt_rad)

    var rot = (q_align * q_yaw * q_tilt).normalized()
    var s_lo = max(Float32(0.01), min(rule.scale_min, rule.scale_max))
    var s_hi = max(s_lo, max(rule.scale_min, rule.scale_max))
    var base_s = s_lo + (s_hi - s_lo) * rng.next_f32()
    var v_jit = max(Float32(0.0), rule.vertical_scale_jitter)
    var sy = base_s * (Float32(1.0) + (rng.next_f32() * Float32(2.0) - Float32(1.0)) * v_jit)
    var scale = Vec3(base_s, max(Float32(0.01), sy), base_s)

    var tint_t = _clamp01(Float32(0.6) * moisture + Float32(0.4) * rng.next_f32())
    var tint = rule.tint_min * (Float32(1.0) - tint_t) + rule.tint_max * tint_t
    return BiomeInstance(
        pos=sample.pos,
        rot=rot,
        scale=scale,
        species_id=rule.species_id,
        layer_id=layer_id,
        parent_index=parent_index,
        tint=tint,
        normal=sample.normal,
    )


struct BiomeScatterGraph(Copyable, Movable):
    """Hierarchical deterministic PCG biome scatter graph executed in layer priority order."""
    var layers: List[BiomeLayerRule]
    var exclusions: List[BiomeExclusionZone]
    var seed: Int

    def __init__(out self, seed: Int = 104729):
        self.layers = List[BiomeLayerRule]()
        self.exclusions = List[BiomeExclusionZone]()
        self.seed = seed

    def add_layer(mut self, var rule: BiomeLayerRule) -> Int:
        var idx = len(self.layers)
        self.layers.append(rule^)
        return idx

    def add_exclusion(mut self, zone: BiomeExclusionZone):
        self.exclusions.append(zone.copy())

    def layer_count(self) -> Int:
        return len(self.layers)

    def evaluate(self, surface_mesh: NativeMesh) -> BiomeScatterResult:
        """Executes all layers in priority order, returning reproducible transforms and parent links."""
        var n_layers = len(self.layers)
        var result = BiomeScatterResult(n_layers)
        if n_layers == 0 or surface_mesh.triangle_count() <= 0:
            return result^

        var surf = _SurfaceTriangleIndex(surface_mesh)
        if len(surf.cdf) == 0:
            return result^

        # Track placed global indices per layer for parent-child clustering
        var layer_instance_indices = List[List[Int]](capacity=n_layers)
        for _ in range(n_layers):
            layer_instance_indices.append(List[Int]())

        # Shared cross-layer obstacle hash (trunks/boulders with `blocks_other_layers=True`)
        var global_obstacles = _SpatialObstacleHash(Float32(1.5))

        for li in range(n_layers):
            ref rule = self.layers[li]
            if rule.target_count <= 0:
                continue

            var layer_seed = UInt64(self.seed) ^ (UInt64(li + 1) * UInt64(0x9E3779B97F4A7C15))
            var rng = DetRng(layer_seed, UInt64(0xBF58476D1CE4E5B9))
            var own_hash = _SpatialObstacleHash(max(Float32(0.5), rule.exclusion_radius))
            var placed_in_layer = 0

            var is_child = rule.parent_layer_id >= 0 and rule.parent_layer_id < li
            if is_child:
                # Hierarchical parent-anchored ecological clustering (e.g. canopy -> ferns -> moss/pebbles)
                ref parent_indices = layer_instance_indices[rule.parent_layer_id]
                var parent_canopy = self.layers[rule.parent_layer_id].canopy_radius
                var parent_trunk = self.layers[rule.parent_layer_id].exclusion_radius
                var r_min = max(Float32(0.05), rule.cluster_radius_min)
                var r_max = max(r_min + Float32(0.05), rule.cluster_radius_max)
                if rule.require_parent_shade and parent_canopy > r_min:
                    r_max = min(r_max, parent_canopy)
                    r_min = min(r_min, r_max * Float32(0.8))

                var c_min = max(0, rule.children_per_parent_min)
                var c_max = max(c_min, rule.children_per_parent_max)

                for pi in range(len(parent_indices)):
                    if placed_in_layer >= rule.target_count:
                        break
                    var parent_global_idx = parent_indices[pi]
                    var parent_pos = result.instances[parent_global_idx].pos
                    var want = c_min + (Int(rng.next_u32()) % (c_max - c_min + 1))
                    var placed_for_parent = 0
                    var attempts = max(want * 12, 16)

                    for _ in range(attempts):
                        if placed_for_parent >= want or placed_in_layer >= rule.target_count:
                            break
                        var angle = rng.next_f32() * (Float32(2.0) * PI)
                        # Uniform area sampling in annulus [r_min, r_max]
                        var u_r = rng.next_f32()
                        var rad = sqrt(r_min * r_min + u_r * (r_max * r_max - r_min * r_min))
                        var cx = parent_pos.x + det_cos(angle) * rad
                        var cz = parent_pos.z + det_sin(angle) * rad

                        var sample = surf.project_xz(surface_mesh, cx, cz, parent_pos.y)
                        if not sample.valid:
                            continue

                        # Respect parent trunk clearance if parent blocks lower layers
                        if self.layers[rule.parent_layer_id].blocks_other_layers:
                            var d_p = (sample.pos - parent_pos).length()
                            if d_p < parent_trunk * Float32(0.35) + rule.exclusion_radius * Float32(0.25):
                                continue

                        var mask_res = _passes_environment_masks(sample, rule, self.exclusions, self.seed)
                        if not mask_res[0]:
                            continue

                        if rule.exclusion_radius > Float32(0.0):
                            if own_hash.is_blocked(sample.pos, rule.exclusion_radius * Float32(0.5)):
                                continue
                        # Exclude this child's own parent trunk from global_obstacles so the tighter
                        # parent trunk clearance check above is not silently overridden.
                        if global_obstacles.is_blocked(
                            sample.pos, rule.exclusion_radius * Float32(0.5), ignore_tag=parent_global_idx
                        ):
                            continue

                        var inst = _make_biome_instance(
                            sample, rule, li, parent_global_idx, mask_res[1], rng
                        )
                        var out_idx = len(result.instances)
                        result.instances.append(inst^)
                        layer_instance_indices[li].append(out_idx)
                        if rule.exclusion_radius > Float32(0.0):
                            own_hash.insert(sample.pos, rule.exclusion_radius * Float32(0.5), owner_tag=out_idx)
                        if rule.blocks_other_layers and rule.exclusion_radius > Float32(0.0):
                            global_obstacles.insert(sample.pos, rule.exclusion_radius * Float32(0.5), owner_tag=out_idx)
                        placed_for_parent += 1
                        placed_in_layer += 1
            else:
                # Independent root layer: area-weighted surface sampling + environmental masks + Poisson spacing
                var max_attempts = min(max(rule.target_count * 40, 512), 524288)
                for _ in range(max_attempts):
                    if placed_in_layer >= rule.target_count:
                        break
                    var sample = surf.sample_random(surface_mesh, rng)
                    var mask_res = _passes_environment_masks(sample, rule, self.exclusions, self.seed)
                    if not mask_res[0]:
                        continue
                    if rule.exclusion_radius > Float32(0.0):
                        if own_hash.is_blocked(sample.pos, rule.exclusion_radius * Float32(0.5)):
                            continue
                    if global_obstacles.is_blocked(sample.pos, rule.exclusion_radius * Float32(0.5)):
                        continue

                    var inst = _make_biome_instance(sample, rule, li, -1, mask_res[1], rng)
                    var out_idx = len(result.instances)
                    result.instances.append(inst^)
                    layer_instance_indices[li].append(out_idx)
                    if rule.exclusion_radius > Float32(0.0):
                        own_hash.insert(sample.pos, rule.exclusion_radius * Float32(0.5), owner_tag=out_idx)
                    if rule.blocks_other_layers and rule.exclusion_radius > Float32(0.0):
                        global_obstacles.insert(sample.pos, rule.exclusion_radius * Float32(0.5), owner_tag=out_idx)
                    placed_in_layer += 1

            result.layer_counts[li] = placed_in_layer

        return result^

    def evaluate_from_succession(
        self,
        surface_mesh: NativeMesh,
        succession: ForestSuccessionResult,
    ) -> BiomeScatterResult:
        """Converts competitive `ForestSuccessionResult` plants into surface-projected `BiomeScatterResult`
        instances driven by `BotanySpeciesProfile` (species ID, age, canopy radius, light exposure & tint),
        respecting all `self.exclusions` corridors/footprints."""
        var result = BiomeScatterResult(4)
        var n_plants = len(succession.plants)
        if n_plants == 0:
            return result^
        var surf = _SurfaceTriangleIndex(surface_mesh)
        var has_surf = len(surf.cdf) > 0

        var profs = List[BotanySpeciesProfile]()
        profs.append(species_profile_for_biome_role(succession.biome_name, ROLE_CLIMAX))
        profs.append(species_profile_for_biome_role(succession.biome_name, ROLE_RIPARIAN))
        profs.append(species_profile_for_biome_role(succession.biome_name, ROLE_PIONEER))
        profs.append(species_profile_for_biome_role(succession.biome_name, ROLE_UNDERSTORY))

        for pi in range(n_plants):
            var p = succession.plants[pi]
            var pos = Vec3(p.x, p.y, p.z)
            var nrm = Vec3(0.0, 1.0, 0.0)
            if has_surf:
                var proj = surf.project_xz(surface_mesh, p.x, p.z, p.y)
                if proj.valid:
                    pos = proj.pos
                    nrm = proj.normal
            # Check exclusion zones (roads, rivers, plazas, buildings)
            var excluded = False
            for zi in range(len(self.exclusions)):
                if self.exclusions[zi].contains(pos, p.canopy_radius * Float32(0.25)):
                    excluded = True
                    break
            if excluded:
                continue

            var role = max(0, min(3, p.species_role))
            ref prof = profs[role]
            var q_align = Quat.identity().nlerp(_shortest_arc_from_up(nrm), Float32(0.25))
            var q_yaw = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), p.yaw_rad)
            var rot = (q_align * q_yaw).normalized()
            var sc = max(Float32(0.2), p.scale)
            var light = max(Float32(0.05), min(Float32(1.0), p.light_exposure))
            var tint = prof.leaf_inner_color * (Float32(1.0) - light) + prof.leaf_outer_color * light
            var inst = BiomeInstance(
                pos=pos,
                rot=rot,
                scale=Vec3(sc, sc, sc),
                species_id=prof.species_id,
                layer_id=role,
                parent_index=-1,
                tint=tint,
                normal=nrm,
                age_years=p.age_years,
                canopy_radius=p.canopy_radius,
                light_exposure=light,
                species_role=role,
            )
            result.instances.append(inst^)
            result.layer_counts[role] += 1

        return result^

    def evaluate_with_succession(
        self,
        surface_mesh: NativeMesh,
        biome_name: String = "temperate",
        generations: Int = 5,
        max_plants: Int = 512,
        grid_res: Int = 32,
        moisture_nx: Int = 0,
        moisture_nz: Int = 0,
        moisture_origin: Vec3 = Vec3(),
        moisture_cell_size: Float32 = Float32(1.0),
        terrain_wetness: List[Float32] = List[Float32](),
        terrain_river_mask: List[Float32] = List[Float32](),
    ) -> Tuple[BiomeScatterResult, ForestSuccessionResult]:
        """Samples `surface_mesh` onto an ecological height+moisture grid, deriving real soil moisture
        from upstream `TerrainField` `wetness`/`river_mask` (with topographic concavity/drainage
        diffusion when a terrain grid is provided or fallback concavity estimation), runs competitive
        multi-decade `forest_succession`, and emits species-profiled `BiomeScatterResult` instances."""
        var gn = max(8, min(96, grid_res))
        var surf = _SurfaceTriangleIndex(surface_mesh)
        if len(surf.cdf) == 0:
            return (BiomeScatterResult(4), ForestSuccessionResult(biome_name, 32))

        var min_x = Float32(1.0e9); var max_x = Float32(-1.0e9)
        var min_z = Float32(1.0e9); var max_z = Float32(-1.0e9)
        var vc = surface_mesh.vertex_count()
        for vi in range(vc):
            var vx = surface_mesh.positions[vi * 3]
            var vz = surface_mesh.positions[vi * 3 + 2]
            if vx < min_x: min_x = vx
            if vx > max_x: max_x = vx
            if vz < min_z: min_z = vz
            if vz > max_z: max_z = vz

        var span_x = max(Float32(4.0), max_x - min_x)
        var span_z = max(Float32(4.0), max_z - min_z)
        var cell_m = max(span_x, span_z) / Float32(gn - 1)
        var heights = List[Float32](length=gn * gn, fill=Float32(0.0))
        var wetness = List[Float32](length=gn * gn, fill=Float32(0.25))
        var has_real_moisture = (
            moisture_nx > 1
            and moisture_nz > 1
            and moisture_cell_size > Float32(1.0e-5)
            and (len(terrain_wetness) >= moisture_nx * moisture_nz or len(terrain_river_mask) >= moisture_nx * moisture_nz)
        )
        var inv_mc = Float32(1.0) / max(Float32(1.0e-5), moisture_cell_size)

        for gz in range(gn):
            var wz = min_z + Float32(gz) * (span_z / Float32(gn - 1))
            for gx in range(gn):
                var wx = min_x + Float32(gx) * (span_x / Float32(gn - 1))
                var proj = surf.project_xz(surface_mesh, wx, wz, Float32(0.0))
                var idx = gz * gn + gx
                if proj.valid:
                    heights[idx] = proj.pos.y
                if has_real_moisture:
                    var fx = max(Float32(0.0), min(Float32(moisture_nx - 1), (wx - moisture_origin.x) * inv_mc))
                    var fz = max(Float32(0.0), min(Float32(moisture_nz - 1), (wz - moisture_origin.z) * inv_mc))
                    var x0 = min(moisture_nx - 1, Int(floor(fx)))
                    var z0 = min(moisture_nz - 1, Int(floor(fz)))
                    var x1 = min(moisture_nx - 1, x0 + 1)
                    var z1 = min(moisture_nz - 1, z0 + 1)
                    var tx = fx - Float32(x0)
                    var tz = fz - Float32(z0)
                    var w_val = Float32(0.0)
                    if len(terrain_wetness) >= moisture_nx * moisture_nz:
                        var w00 = terrain_wetness[z0 * moisture_nx + x0]
                        var w10 = terrain_wetness[z0 * moisture_nx + x1]
                        var w01 = terrain_wetness[z1 * moisture_nx + x0]
                        var w11 = terrain_wetness[z1 * moisture_nx + x1]
                        w_val = (w00 + (w10 - w00) * tx) * (Float32(1.0) - tz) + (w01 + (w11 - w01) * tx) * tz
                    var r_val = Float32(0.0)
                    if len(terrain_river_mask) >= moisture_nx * moisture_nz:
                        var r00 = terrain_river_mask[z0 * moisture_nx + x0]
                        var r10 = terrain_river_mask[z0 * moisture_nx + x1]
                        var r01 = terrain_river_mask[z1 * moisture_nx + x0]
                        var r11 = terrain_river_mask[z1 * moisture_nx + x1]
                        r_val = (r00 + (r10 - r00) * tx) * (Float32(1.0) - tz) + (r01 + (r11 - r01) * tx) * tz
                    wetness[idx] = _clamp01(max(w_val, r_val * Float32(0.95)) + Float32(0.12))

        # Topographic drainage concavity augmentation (valley floors collect runoff; ridges shed moisture)
        for gz in range(1, gn - 1):
            for gx in range(1, gn - 1):
                var idx = gz * gn + gx
                var hc = heights[idx]
                var avg_nb = Float32(0.25) * (
                    heights[idx - 1] + heights[idx + 1] + heights[idx - gn] + heights[idx + gn]
                )
                var concavity = _clamp01((avg_nb - hc) / max(Float32(0.5), cell_m * Float32(0.25)) + Float32(0.5))
                if has_real_moisture:
                    wetness[idx] = _clamp01(wetness[idx] * Float32(0.82) + concavity * Float32(0.18))
                else:
                    wetness[idx] = _clamp01(Float32(0.15) + concavity * Float32(0.75))

        var succ = simulate_competitive_succession_on_heightfield(
            heights,
            wetness,
            gn,
            gn,
            cell_m,
            Vec3(min_x, Float32(0.0), min_z),
            biome_name,
            generations,
            max_plants,
            UInt32(max(1, self.seed)),
        )
        var scatter = self.evaluate_from_succession(surface_mesh, succ)
        return (scatter^, succ^)

