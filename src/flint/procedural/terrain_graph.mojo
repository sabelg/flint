"""Deterministic Terrain Erosion & Catmull-Rom Spline Road/River/Bridge Graph (`flint.procedural.terrain_graph`).

Pure-Mojo 1.2 non-destructive terrain synthesis, erosion, and spline carving:
  - `TerrainField`: multi-channel `(nx x nz)` terrain grid (`heights`, `sediment`,
    `flow_accumulation`, `wetness`, `road_mask`, `river_mask`, `exclusion_mask`,
    and 24-bit VisBuffer `splat_u24` weights).
  - Deterministic particle-based hydraulic erosion (`erode_hydraulic`) with strict
    mass conservation (eroded soil is deposited along slopes and settled before exit).
  - Deterministic thermal talus erosion (`erode_thermal`) with strict mass conservation
    and talus fan sediment accumulation.
  - `SplineNetworkGraph`: Catmull-Rom road/river splines that grade cut-and-fill roadbeds,
    carve incised rivers, auto-spawn arched bridges over river/ravine crossings via
    `sweep_profile_rmf_banked`, emit `BiomeExclusionZone.corridor_xz` masks, and export
    1:1 `HeightfieldCollider` + `NativeMesh`.
"""
from std.collections import List
from std.math import abs, ceil, exp, floor, isfinite, max, min, sqrt
from flint.core.math import Vec2, Vec3
from flint.core.detmath import det_cos, det_sin
from flint.core.rng import DetRng
from flint.assets.model import NativeMesh
from flint.procedural.noise import fbm2d, ridged2d
from flint.procedural.loft_bevel import sweep_profile_rmf_banked
from flint.procedural.biome_scatter import BiomeExclusionZone
from flint.procedural.shapes import merge
from flint.physics.shapes_v5 import HeightfieldCollider

comptime SPLINE_KIND_ROAD: Int = 0
comptime SPLINE_KIND_RIVER: Int = 1

comptime _DEG_TO_RAD: Float32 = 0.01745329252


@always_inline
def _clamp_f32(v: Float32, lo: Float32, hi: Float32, fallback: Float32) -> Float32:
    if not isfinite(v):
        return fallback
    return max(lo, min(hi, v))


@always_inline
def _smoothstep(edge0: Float32, edge1: Float32, x: Float32) -> Float32:
    var span = edge1 - edge0
    if abs(span) < Float32(1.0e-7):
        return Float32(1.0) if x >= edge1 else Float32(0.0)
    var t = max(Float32(0.0), min(Float32(1.0), (x - edge0) / span))
    return t * t * (Float32(3.0) - Float32(2.0) * t)


@always_inline
def _pack_u24(w0: Float32, w1: Float32, w2: Float32, w3: Float32) -> UInt32:
    """Packs normalized 4-layer splat weights into 24-bit `(w1, w2, w3)` matching `MeshletStore.append_splat_mesh`."""
    var a0 = max(Float32(0.0), w0)
    var a1 = max(Float32(0.0), w1)
    var a2 = max(Float32(0.0), w2)
    var a3 = max(Float32(0.0), w3)
    var s = a0 + a1 + a2 + a3
    if s <= Float32(1.0e-6):
        return UInt32(0)
    var inv = Float32(255.0) / s
    var b1 = UInt32(max(0, min(255, Int(a1 * inv + Float32(0.5)))))
    var b2 = UInt32(max(0, min(255, Int(a2 * inv + Float32(0.5)))))
    var b3 = UInt32(max(0, min(255, Int(a3 * inv + Float32(0.5)))))
    return b1 | (b2 << UInt32(8)) | (b3 << UInt32(16))


@fieldwise_init
struct HydraulicErosionConfig(Copyable, ImplicitlyCopyable, Movable):
    """Parameters for deterministic particle-based hydraulic erosion."""
    var num_droplets: Int
    var max_lifetime: Int
    var inertia: Float32
    var sediment_capacity_factor: Float32
    var min_sediment_capacity: Float32
    var erode_speed: Float32
    var deposit_speed: Float32
    var evaporate_speed: Float32
    var gravity: Float32
    var initial_water: Float32
    var initial_speed: Float32
    var seed: Int

    def __init__(out self):
        self.num_droplets = 4000
        self.max_lifetime = 48
        self.inertia = 0.08
        self.sediment_capacity_factor = 4.0
        self.min_sediment_capacity = 0.01
        self.erode_speed = 0.25
        self.deposit_speed = 0.28
        self.evaporate_speed = 0.025
        self.gravity = 4.0
        self.initial_water = 1.0
        self.initial_speed = 1.0
        self.seed = 202607


@fieldwise_init
struct ThermalErosionConfig(Copyable, ImplicitlyCopyable, Movable):
    """Parameters for mass-conserving talus-angle thermal erosion."""
    var iterations: Int
    var talus_angle_deg: Float32
    var transfer_rate: Float32

    def __init__(out self):
        self.iterations = 16
        self.talus_angle_deg = 36.0
        self.transfer_rate = 0.4


@fieldwise_init
struct ErosionStats(Copyable, ImplicitlyCopyable, Movable):
    """Diagnostic mass-balance statistics returned by hydraulic/thermal erosion."""
    var steps_executed: Int
    var total_eroded: Float64
    var total_deposited: Float64
    var mass_before: Float64
    var mass_after: Float64
    var mass_delta: Float64

    def __init__(out self):
        self.steps_executed = 0
        self.total_eroded = 0.0
        self.total_deposited = 0.0
        self.mass_before = 0.0
        self.mass_after = 0.0
        self.mass_delta = 0.0


struct TerrainField(Copyable, Movable):
    """Multi-channel procedural terrain heightfield supporting erosion, spline carving,
    4-layer VisBuffer splatting, and 1:1 `HeightfieldCollider` + `NativeMesh` export."""
    var nx: Int
    var nz: Int
    var origin: Vec3
    var cell_size: Float32
    var heights: List[Float32]
    var sediment: List[Float32]
    var flow_accumulation: List[Float32]
    var wetness: List[Float32]
    var road_mask: List[Float32]
    var river_mask: List[Float32]
    var exclusion_mask: List[Float32]
    var splat_u24: List[UInt32]

    def __init__(
        out self,
        nx: Int = 32,
        nz: Int = 32,
        cell_size: Float32 = 2.0,
        origin: Vec3 = Vec3(),
    ):
        var safe_nx = max(4, min(2048, nx))
        var safe_nz = max(4, min(2048, nz))
        var n = safe_nx * safe_nz
        self.nx = safe_nx
        self.nz = safe_nz
        self.origin = origin if (isfinite(origin.x) and isfinite(origin.y) and isfinite(origin.z)) else Vec3()
        self.cell_size = _clamp_f32(cell_size, 0.05, 1000.0, 2.0)
        self.heights = List[Float32](length=n, fill=Float32(0.0))
        self.sediment = List[Float32](length=n, fill=Float32(0.0))
        self.flow_accumulation = List[Float32](length=n, fill=Float32(0.0))
        self.wetness = List[Float32](length=n, fill=Float32(0.0))
        self.road_mask = List[Float32](length=n, fill=Float32(0.0))
        self.river_mask = List[Float32](length=n, fill=Float32(0.0))
        self.exclusion_mask = List[Float32](length=n, fill=Float32(0.0))
        self.splat_u24 = List[UInt32](length=n, fill=UInt32(0))

    @staticmethod
    def from_procedural_noise(
        nx: Int,
        nz: Int,
        cell_size: Float32 = 2.0,
        height_scale: Float32 = 16.0,
        frequency: Float32 = 0.025,
        ridge_weight: Float32 = 0.35,
        seed: Int = 1337,
        origin: Vec3 = Vec3(),
    ) -> Self:
        var tf = Self(nx, nz, cell_size, origin)
        var hs = _clamp_f32(height_scale, 0.0, 500.0, 16.0)
        var freq = _clamp_f32(frequency, 1.0e-4, 10.0, 0.025)
        var rw = _clamp_f32(ridge_weight, 0.0, 1.0, 0.35)
        var ox = Float32(seed % 1024) * Float32(1.73)
        var oz = Float32((seed // 17) % 1024) * Float32(2.19)
        for iz in range(tf.nz):
            var wz = tf.origin.z + Float32(iz) * tf.cell_size
            for ix in range(tf.nx):
                var wx = tf.origin.x + Float32(ix) * tf.cell_size
                var n_fbm = fbm2d(wx * freq + ox, wz * freq + oz, 4)
                var n_ridge = ridged2d(wx * freq * Float32(0.8) - oz, wz * freq * Float32(0.8) + ox, 3)
                var h = tf.origin.y + (n_fbm * (Float32(1.0) - rw) + n_ridge * rw) * hs
                tf.heights[iz * tf.nx + ix] = h if isfinite(h) else tf.origin.y
        tf.compute_splat_weights_u24()
        return tf^

    @always_inline
    def idx(self, ix: Int, iz: Int) -> Int:
        var cx = max(0, min(self.nx - 1, ix))
        var cz = max(0, min(self.nz - 1, iz))
        return cz * self.nx + cx

    @always_inline
    def world_x(self, ix: Int) -> Float32:
        return self.origin.x + Float32(ix) * self.cell_size

    @always_inline
    def world_z(self, iz: Int) -> Float32:
        return self.origin.z + Float32(iz) * self.cell_size

    def total_mass(self) -> Float64:
        """Exact Float64 sum of terrain heights for conservation invariants."""
        var acc = Float64(0.0)
        for i in range(len(self.heights)):
            acc += Float64(self.heights[i])
        return acc

    def sample_height_grid(self, gx: Float32, gz: Float32) -> Float32:
        """Bilinear height sample in continuous grid coordinates `[0..nx-1] x [0..nz-1]`."""
        var fx = _clamp_f32(gx, 0.0, Float32(self.nx - 1) - Float32(1.0e-4), 0.0)
        var fz = _clamp_f32(gz, 0.0, Float32(self.nz - 1) - Float32(1.0e-4), 0.0)
        var x0 = Int(floor(fx))
        var z0 = Int(floor(fz))
        var x1 = min(self.nx - 1, x0 + 1)
        var z1 = min(self.nz - 1, z0 + 1)
        var u = fx - Float32(x0)
        var v = fz - Float32(z0)
        var h00 = self.heights[z0 * self.nx + x0]
        var h10 = self.heights[z0 * self.nx + x1]
        var h01 = self.heights[z1 * self.nx + x0]
        var h11 = self.heights[z1 * self.nx + x1]
        var hx0 = h00 + (h10 - h00) * u
        var hx1 = h01 + (h11 - h01) * u
        return hx0 + (hx1 - hx0) * v

    def sample_height(self, wx: Float32, wz: Float32) -> Float32:
        """Bilinear height sample in world XZ coordinates."""
        var gx = (wx - self.origin.x) / self.cell_size
        var gz = (wz - self.origin.z) / self.cell_size
        return self.sample_height_grid(gx, gz)

    def sample_gradient_grid(self, gx: Float32, gz: Float32) -> Tuple[Float32, Float32, Float32]:
        """Returns `(height, dh_dx, dh_dz)` in grid space using bilinear partial derivatives."""
        var fx = _clamp_f32(gx, 0.0, Float32(self.nx - 1) - Float32(1.0e-4), 0.0)
        var fz = _clamp_f32(gz, 0.0, Float32(self.nz - 1) - Float32(1.0e-4), 0.0)
        var x0 = Int(floor(fx))
        var z0 = Int(floor(fz))
        var x1 = min(self.nx - 1, x0 + 1)
        var z1 = min(self.nz - 1, z0 + 1)
        var u = fx - Float32(x0)
        var v = fz - Float32(z0)
        var h00 = self.heights[z0 * self.nx + x0]
        var h10 = self.heights[z0 * self.nx + x1]
        var h01 = self.heights[z1 * self.nx + x0]
        var h11 = self.heights[z1 * self.nx + x1]
        var grad_x = (h10 - h00) * (Float32(1.0) - v) + (h11 - h01) * v
        var grad_z = (h01 - h00) * (Float32(1.0) - u) + (h11 - h10) * u
        var h = (h00 * (Float32(1.0) - u) + h10 * u) * (Float32(1.0) - v) + (h01 * (Float32(1.0) - u) + h11 * u) * v
        return (h, grad_x, grad_z)

    def sample_normal(self, wx: Float32, wz: Float32) -> Vec3:
        var gx = (wx - self.origin.x) / self.cell_size
        var gz = (wz - self.origin.z) / self.cell_size
        var g = self.sample_gradient_grid(gx, gz)
        var inv_cs = Float32(1.0) / self.cell_size
        return Vec3(-g[1] * inv_cs, Float32(1.0), -g[2] * inv_cs).normalized()

    def sample_slope(self, wx: Float32, wz: Float32) -> Float32:
        """Returns terrain slope magnitude `sqrt((dh/dx)^2 + (dh/dz)^2)` at world `(wx, wz)`."""
        var gx = (wx - self.origin.x) / self.cell_size
        var gz = (wz - self.origin.z) / self.cell_size
        var g = self.sample_gradient_grid(gx, gz)
        var inv_cs = Float32(1.0) / self.cell_size
        var sx = g[1] * inv_cs
        var sz = g[2] * inv_cs
        return sqrt(sx * sx + sz * sz)

    def sample_exclusion(self, wx: Float32, wz: Float32) -> Float32:
        """Bilinear sample of `exclusion_mask` (`>0` on carved roads/rivers) in world XZ coordinates."""
        if len(self.exclusion_mask) < self.nx * self.nz:
            return Float32(0.0)
        var gx = (wx - self.origin.x) / self.cell_size
        var gz = (wz - self.origin.z) / self.cell_size
        if gx < Float32(0.0) or gz < Float32(0.0) or gx > Float32(self.nx - 1) or gz > Float32(self.nz - 1):
            return Float32(0.0)
        var fx = _clamp_f32(gx, 0.0, Float32(self.nx - 1) - Float32(1.0e-4), 0.0)
        var fz = _clamp_f32(gz, 0.0, Float32(self.nz - 1) - Float32(1.0e-4), 0.0)
        var x0 = Int(floor(fx))
        var z0 = Int(floor(fz))
        var x1 = min(self.nx - 1, x0 + 1)
        var z1 = min(self.nz - 1, z0 + 1)
        var u = fx - Float32(x0)
        var v = fz - Float32(z0)
        var e00 = self.exclusion_mask[z0 * self.nx + x0]
        var e10 = self.exclusion_mask[z0 * self.nx + x1]
        var e01 = self.exclusion_mask[z1 * self.nx + x0]
        var e11 = self.exclusion_mask[z1 * self.nx + x1]
        var ex0 = e00 + (e10 - e00) * u
        var ex1 = e01 + (e11 - e01) * u
        return ex0 + (ex1 - ex0) * v

    def _deposit_bilinear(mut self, x0: Int, z0: Int, u: Float32, v: Float32, amount: Float32):
        var x1 = min(self.nx - 1, x0 + 1)
        var z1 = min(self.nz - 1, z0 + 1)
        var w00 = (Float32(1.0) - u) * (Float32(1.0) - v)
        var w10 = u * (Float32(1.0) - v)
        var w01 = (Float32(1.0) - u) * v
        var w11 = u * v
        var i00 = z0 * self.nx + x0
        var i10 = z0 * self.nx + x1
        var i01 = z1 * self.nx + x0
        var i11 = z1 * self.nx + x1
        self.heights[i00] += amount * w00
        self.heights[i10] += amount * w10
        self.heights[i01] += amount * w01
        self.heights[i11] += amount * w11
        if amount > Float32(0.0):
            self.sediment[i00] += amount * w00
            self.sediment[i10] += amount * w10
            self.sediment[i01] += amount * w01
            self.sediment[i11] += amount * w11

    def erode_hydraulic(mut self, cfg: HydraulicErosionConfig) -> ErosionStats:
        """Deterministic particle-based hydraulic erosion with strict mass conservation.

        Every unit of soil lifted into a droplet's carried sediment is returned to the
        heightfield along gentle slopes or settled before droplet termination/exit.
        """
        var stats = ErosionStats()
        stats.mass_before = self.total_mass()
        if self.nx < 4 or self.nz < 4 or cfg.num_droplets <= 0:
            stats.mass_after = stats.mass_before
            return stats

        var rng = DetRng(UInt64(cfg.seed if cfg.seed != 0 else 1))
        var inertia = _clamp_f32(cfg.inertia, 0.0, 0.98, 0.08)
        var cap_fac = _clamp_f32(cfg.sediment_capacity_factor, 0.1, 32.0, 4.0)
        var min_cap = _clamp_f32(cfg.min_sediment_capacity, 1.0e-4, 1.0, 0.01)
        var erode_spd = _clamp_f32(cfg.erode_speed, 0.01, 1.0, 0.25)
        var dep_spd = _clamp_f32(cfg.deposit_speed, 0.01, 1.0, 0.28)
        var evap_spd = _clamp_f32(cfg.evaporate_speed, 0.001, 0.5, 0.025)
        var grav = _clamp_f32(cfg.gravity, 0.1, 40.0, 4.0)
        var max_life = max(1, min(256, cfg.max_lifetime))
        var max_x = Float32(self.nx - 2)
        var max_z = Float32(self.nz - 2)

        for _ in range(cfg.num_droplets):
            var px = Float32(1.0) + rng.next_f32() * max(Float32(0.01), max_x - Float32(1.0))
            var pz = Float32(1.0) + rng.next_f32() * max(Float32(0.01), max_z - Float32(1.0))
            var dir_x = Float32(0.0)
            var dir_z = Float32(0.0)
            var speed = max(Float32(0.1), _clamp_f32(cfg.initial_speed, 0.1, 20.0, 1.0))
            var water = max(Float32(0.1), _clamp_f32(cfg.initial_water, 0.1, 20.0, 1.0))
            var carried = Float32(0.0)

            var last_x0 = Int(floor(px))
            var last_z0 = Int(floor(pz))
            var last_u = px - Float32(last_x0)
            var last_v = pz - Float32(last_z0)

            for _ in range(max_life):
                var x0 = max(0, min(self.nx - 2, Int(floor(px))))
                var z0 = max(0, min(self.nz - 2, Int(floor(pz))))
                var u = max(Float32(0.0), min(Float32(1.0), px - Float32(x0)))
                var v = max(Float32(0.0), min(Float32(1.0), pz - Float32(z0)))
                last_x0 = x0
                last_z0 = z0
                last_u = u
                last_v = v

                var hg = self.sample_gradient_grid(px, pz)
                var h_old = hg[0]
                var gx = hg[1]
                var gz = hg[2]

                dir_x = dir_x * inertia - gx * (Float32(1.0) - inertia)
                dir_z = dir_z * inertia - gz * (Float32(1.0) - inertia)
                var dlen = sqrt(dir_x * dir_x + dir_z * dir_z)
                if dlen < Float32(1.0e-5):
                    var ang = rng.next_f32() * Float32(6.2831853)
                    dir_x = det_cos(ang)
                    dir_z = det_sin(ang)
                else:
                    dir_x /= dlen
                    dir_z /= dlen

                var nx_p = px + dir_x
                var nz_p = pz + dir_z
                if nx_p < Float32(1.0) or nx_p >= max_x or nz_p < Float32(1.0) or nz_p >= max_z:
                    break

                var h_new = self.sample_height_grid(nx_p, nz_p)
                var delta_h = h_new - h_old
                var capacity = max(-delta_h * speed * water * cap_fac, min_cap)

                if carried > capacity or delta_h > Float32(0.0):
                    var dep = (
                        min(delta_h, carried)
                        if delta_h > Float32(0.0)
                        else (carried - capacity) * dep_spd
                    )
                    dep = max(Float32(0.0), min(carried, dep))
                    carried -= dep
                    self._deposit_bilinear(x0, z0, u, v, dep)
                    stats.total_deposited += Float64(dep)
                else:
                    var er = min((capacity - carried) * erode_spd, max(Float32(0.0), -delta_h))
                    er = max(Float32(0.0), er)
                    carried += er
                    self._deposit_bilinear(x0, z0, u, v, -er)
                    stats.total_eroded += Float64(er)

                var cell_i = z0 * self.nx + x0
                self.flow_accumulation[cell_i] += water * Float32(0.05)
                self.wetness[cell_i] = min(Float32(1.0), self.wetness[cell_i] + water * Float32(0.015))

                var v2 = max(Float32(0.01), speed * speed + max(Float32(-0.5), -delta_h) * grav)
                speed = min(Float32(16.0), sqrt(v2))
                water *= (Float32(1.0) - evap_spd)
                px = nx_p
                pz = nz_p
                stats.steps_executed += 1
                if water < Float32(0.01):
                    break

            # Settle remaining suspended sediment at final interior cell so mass is strictly conserved
            if carried > Float32(0.0):
                self._deposit_bilinear(last_x0, last_z0, last_u, last_v, carried)
                stats.total_deposited += Float64(carried)

        self.compute_splat_weights_u24()
        stats.mass_after = self.total_mass()
        stats.mass_delta = stats.mass_after - stats.mass_before
        return stats

    def erode_thermal(mut self, cfg: ThermalErosionConfig) -> ErosionStats:
        """Mass-conserving 8-neighbor talus slope relaxation."""
        var stats = ErosionStats()
        stats.mass_before = self.total_mass()
        if self.nx < 3 or self.nz < 3 or cfg.iterations <= 0:
            stats.mass_after = stats.mass_before
            return stats

        var angle_rad = _clamp_f32(cfg.talus_angle_deg, 5.0, 80.0, 36.0) * _DEG_TO_RAD
        var tan_ang = det_sin(angle_rad) / max(Float32(1.0e-4), det_cos(angle_rad))
        var talus_h = self.cell_size * max(Float32(0.05), tan_ang)
        var rate = _clamp_f32(cfg.transfer_rate, 0.01, 0.5, 0.4)
        var n = self.nx * self.nz
        var delta = List[Float32](length=n, fill=Float32(0.0))

        var dx_off = Array[Int, 8](fill=0)
        dx_off[0] = 1; dx_off[1] = -1; dx_off[2] = 0; dx_off[3] = 0
        dx_off[4] = 1; dx_off[5] = -1; dx_off[6] = 1; dx_off[7] = -1
        var dz_off = Array[Int, 8](fill=0)
        dz_off[0] = 0; dz_off[1] = 0; dz_off[2] = 1; dz_off[3] = -1
        dz_off[4] = 1; dz_off[5] = 1; dz_off[6] = -1; dz_off[7] = -1
        var dist_mul = Array[Float32, 8](fill=Float32(1.0))
        dist_mul[4] = Float32(1.4142135); dist_mul[5] = Float32(1.4142135)
        dist_mul[6] = Float32(1.4142135); dist_mul[7] = Float32(1.4142135)

        for _ in range(cfg.iterations):
            for i in range(n):
                delta[i] = Float32(0.0)
            for iz in range(1, self.nz - 1):
                for ix in range(1, self.nx - 1):
                    var ci = iz * self.nx + ix
                    var hc = self.heights[ci]
                    var max_excess = Float32(0.0)
                    var sum_excess = Float32(0.0)
                    var excesses = Array[Float32, 8](fill=Float32(0.0))
                    for k in range(8):
                        var ni = (iz + dz_off[k]) * self.nx + (ix + dx_off[k])
                        var diff = hc - self.heights[ni]
                        var thresh = talus_h * dist_mul[k]
                        if diff > thresh:
                            var ex = diff - thresh
                            excesses[k] = ex
                            sum_excess += ex
                            if ex > max_excess:
                                max_excess = ex
                    if sum_excess > Float32(1.0e-6):
                        var move_total = rate * Float32(0.5) * max_excess
                        delta[ci] -= move_total
                        stats.total_eroded += Float64(move_total)
                        var inv_sum = move_total / sum_excess
                        for k in range(8):
                            if excesses[k] > Float32(0.0):
                                var ni = (iz + dz_off[k]) * self.nx + (ix + dx_off[k])
                                var share = excesses[k] * inv_sum
                                delta[ni] += share
                                self.sediment[ni] += share
                                stats.total_deposited += Float64(share)
            for i in range(n):
                self.heights[i] += delta[i]
            stats.steps_executed += 1

        self.compute_splat_weights_u24()
        stats.mass_after = self.total_mass()
        stats.mass_delta = stats.mass_after - stats.mass_before
        return stats

    def compute_splat_weights_u24(mut self):
        """Derives 4-layer VisBuffer splat weights: (0: grass, 1: cliff rock, 2: alluvial sediment/road, 3: wet bank)."""
        var inv_2cs = Float32(0.5) / self.cell_size
        for iz in range(self.nz):
            var zm = max(0, iz - 1)
            var zp = min(self.nz - 1, iz + 1)
            for ix in range(self.nx):
                var xm = max(0, ix - 1)
                var xp = min(self.nx - 1, ix + 1)
                var i = iz * self.nx + ix
                var dhdx = (self.heights[iz * self.nx + xp] - self.heights[iz * self.nx + xm]) * inv_2cs
                var dhdz = (self.heights[zp * self.nx + ix] - self.heights[zm * self.nx + ix]) * inv_2cs
                var slope = sqrt(dhdx * dhdx + dhdz * dhdz)
                var w_rock = _smoothstep(Float32(0.35), Float32(0.95), slope)
                var w_sed = min(Float32(1.0), self.sediment[i] * Float32(2.5) + self.road_mask[i])
                var w_wet = min(Float32(1.0), self.wetness[i] + self.river_mask[i])
                var w_grass = max(Float32(0.05), Float32(1.0) - max(w_rock, max(w_sed, w_wet)))
                self.splat_u24[i] = _pack_u24(w_grass, w_rock, w_sed, w_wet)

    def to_heightfield_collider(self, material_id: UInt16 = 0) -> HeightfieldCollider:
        """Builds a 1:1 quantized `HeightfieldCollider` matching this terrain grid."""
        return HeightfieldCollider.build(
            self.heights, self.nx, self.nz, self.origin, self.cell_size, material_id
        )

    def to_native_mesh(self) -> NativeMesh:
        """Exports a triangle-diagonal-matched `NativeMesh` with normals, UVs, and splat preview colors."""
        var m = NativeMesh()
        var n = self.nx * self.nz
        m.positions.reserve(n * 3)
        m.normals.reserve(n * 3)
        m.texcoords.reserve(n * 2)
        m.colors.reserve(n * 4)
        m.ao.reserve(n)

        var inv_nx = Float32(1.0) / Float32(max(1, self.nx - 1))
        var inv_nz = Float32(1.0) / Float32(max(1, self.nz - 1))
        var inv_2cs = Float32(0.5) / self.cell_size
        for iz in range(self.nz):
            var wz = self.world_z(iz)
            var zm = max(0, iz - 1)
            var zp = min(self.nz - 1, iz + 1)
            for ix in range(self.nx):
                var wx = self.world_x(ix)
                var xm = max(0, ix - 1)
                var xp = min(self.nx - 1, ix + 1)
                var i = iz * self.nx + ix
                var dhdx = (self.heights[iz * self.nx + xp] - self.heights[iz * self.nx + xm]) * inv_2cs
                var dhdz = (self.heights[zp * self.nx + ix] - self.heights[zm * self.nx + ix]) * inv_2cs
                var nrm = Vec3(-dhdx, Float32(1.0), -dhdz).normalized()
                m.positions.append(wx)
                m.positions.append(self.heights[i])
                m.positions.append(wz)
                m.normals.append(nrm.x)
                m.normals.append(nrm.y)
                m.normals.append(nrm.z)
                m.texcoords.append(Float32(ix) * inv_nx)
                m.texcoords.append(Float32(iz) * inv_nz)
                var sp = self.splat_u24[i]
                var w_rock = Float32(sp & UInt32(0xFF)) * Float32(1.0 / 255.0)
                var w_sed = Float32((sp >> UInt32(8)) & UInt32(0xFF)) * Float32(1.0 / 255.0)
                var w_wet = Float32((sp >> UInt32(16)) & UInt32(0xFF)) * Float32(1.0 / 255.0)
                var w_grass = max(Float32(0.0), Float32(1.0) - min(Float32(1.0), w_rock + w_sed + w_wet))
                # Natural biome albedo & slope/wetness AO (never neon-RGB debug splats!)
                var slope_val = sqrt(dhdx * dhdx + dhdz * dhdz)
                var ao_f = max(Float32(0.55), Float32(1.0) - self.wetness[i] * Float32(0.24) - min(Float32(0.22), slope_val * Float32(0.14)))
                var al_r = (
                    w_grass * Float32(0.25)
                    + w_rock * Float32(0.43)
                    + w_sed * Float32(0.51)
                    + w_wet * Float32(0.18)
                ) * ao_f
                var al_g = (
                    w_grass * Float32(0.37)
                    + w_rock * Float32(0.41)
                    + w_sed * Float32(0.43)
                    + w_wet * Float32(0.23)
                ) * ao_f
                var al_b = (
                    w_grass * Float32(0.17)
                    + w_rock * Float32(0.38)
                    + w_sed * Float32(0.31)
                    + w_wet * Float32(0.19)
                ) * ao_f
                m.colors.append(UInt8(max(0, min(255, Int(al_r * Float32(255.0) + Float32(0.5))))))
                m.colors.append(UInt8(max(0, min(255, Int(al_g * Float32(255.0) + Float32(0.5))))))
                m.colors.append(UInt8(max(0, min(255, Int(al_b * Float32(255.0) + Float32(0.5))))))
                m.colors.append(UInt8(255))
                m.ao.append(UInt8(max(135, min(255, Int(ao_f * Float32(255.0) + Float32(0.5))))))

        var n_cells = (self.nx - 1) * (self.nz - 1)
        m.indices.reserve(n_cells * 6)
        for iz in range(self.nz - 1):
            for ix in range(self.nx - 1):
                var i00 = iz * self.nx + ix
                var i10 = iz * self.nx + (ix + 1)
                var i01 = (iz + 1) * self.nx + ix
                var i11 = (iz + 1) * self.nx + (ix + 1)
                m.indices.append(i00)
                m.indices.append(i01)
                m.indices.append(i10)
                m.indices.append(i10)
                m.indices.append(i01)
                m.indices.append(i11)

        m.ensure_bounds()
        return m^


# ---------------------------------------------------------------------------
# Catmull-Rom Spline Road / River / Bridge Carver
# ---------------------------------------------------------------------------


def eval_catmull_rom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t_in: Float32) -> Vec3:
    """Evaluates uniform Catmull-Rom spline segment between `p1` and `p2` at `t in [0, 1]`."""
    var t = _clamp_f32(t_in, 0.0, 1.0, 0.0)
    var t2 = t * t
    var t3 = t2 * t
    var c0 = p1 * Float32(2.0)
    var c1 = p2 - p0
    var c2 = p0 * Float32(2.0) - p1 * Float32(5.0) + p2 * Float32(4.0) - p3
    var c3 = p1 * Float32(3.0) - p0 - p2 * Float32(3.0) + p3
    return (c0 + c1 * t + c2 * t2 + c3 * t3) * Float32(0.5)


def sample_catmull_rom_polyline(control_points: List[Vec3], steps_per_segment: Int = 8) -> List[Vec3]:
    """Samples a smooth Catmull-Rom polyline through `control_points`."""
    var out = List[Vec3]()
    var n = len(control_points)
    if n < 2:
        for i in range(n):
            out.append(control_points[i])
        return out^
    var steps = max(2, min(64, steps_per_segment))
    for seg in range(n - 1):
        var p0 = control_points[max(0, seg - 1)]
        var p1 = control_points[seg]
        var p2 = control_points[seg + 1]
        var p3 = control_points[min(n - 1, seg + 2)]
        var count = steps + (1 if seg == n - 2 else 0)
        for s in range(count):
            var t = Float32(s) / Float32(steps)
            out.append(eval_catmull_rom(p0, p1, p2, p3, t))
    return out^


@fieldwise_init
struct TerrainSpline(Copyable, Movable):
    """Parametric Catmull-Rom road or river spline specification."""
    var id: Int
    var kind: Int
    var control_points: List[Vec3]
    var half_width: Float32
    var shoulder_width: Float32
    var carve_depth: Float32
    var bank_angle_rad: Float32
    var bridge_clearance: Float32
    var subdivisions: Int

    @staticmethod
    def road(
        id: Int,
        var control_points: List[Vec3],
        half_width: Float32 = 2.5,
        shoulder_width: Float32 = 2.0,
        bridge_clearance: Float32 = 1.4,
    ) -> Self:
        return Self(
            id=id,
            kind=SPLINE_KIND_ROAD,
            control_points=control_points^,
            half_width=max(Float32(0.5), half_width),
            shoulder_width=max(Float32(0.5), shoulder_width),
            carve_depth=Float32(0.0),
            bank_angle_rad=Float32(0.0),
            bridge_clearance=max(Float32(0.3), bridge_clearance),
            subdivisions=10,
        )

    @staticmethod
    def river(
        id: Int,
        var control_points: List[Vec3],
        half_width: Float32 = 3.0,
        shoulder_width: Float32 = 2.5,
        carve_depth: Float32 = 2.2,
    ) -> Self:
        return Self(
            id=id,
            kind=SPLINE_KIND_RIVER,
            control_points=control_points^,
            half_width=max(Float32(0.5), half_width),
            shoulder_width=max(Float32(0.5), shoulder_width),
            carve_depth=max(Float32(0.2), carve_depth),
            bank_angle_rad=Float32(0.0),
            bridge_clearance=Float32(0.0),
            subdivisions=10,
        )


struct SplineCarveResult(Copyable, Movable):
    """Combined geometry, biome exclusion masks, and collider produced by `SplineNetworkGraph.carve`."""
    var road_mesh: NativeMesh
    var river_water_mesh: NativeMesh
    var bridge_mesh: NativeMesh
    var bridge_count: Int
    var road_sample_count: Int
    var river_sample_count: Int
    var exclusion_zones: List[BiomeExclusionZone]
    var heightfield: HeightfieldCollider

    def __init__(out self):
        self.road_mesh = NativeMesh()
        self.river_water_mesh = NativeMesh()
        self.bridge_mesh = NativeMesh()
        self.bridge_count = 0
        self.road_sample_count = 0
        self.river_sample_count = 0
        self.exclusion_zones = List[BiomeExclusionZone]()
        self.heightfield = HeightfieldCollider()


def _closest_dist_to_segment_xz(px: Float32, pz: Float32, a: Vec3, b: Vec3) -> Tuple[Float32, Float32]:
    """Returns `(distance_xz, t_clamped)` from `(px, pz)` to segment `(a, b)` in XZ."""
    var dx = b.x - a.x
    var dz = b.z - a.z
    var l2 = dx * dx + dz * dz
    if l2 <= Float32(1.0e-8):
        var ex = px - a.x
        var ez = pz - a.z
        return (sqrt(ex * ex + ez * ez), Float32(0.0))
    var t = max(Float32(0.0), min(Float32(1.0), ((px - a.x) * dx + (pz - a.z) * dz) / l2))
    var qx = a.x + dx * t
    var qz = a.z + dz * t
    var ex = px - qx
    var ez = pz - qz
    return (sqrt(ex * ex + ez * ez), t)


def _build_ribbon_profile(half_width: Float32, thickness: Float32, parapet_h: Float32 = 0.0) -> List[Vec2]:
    """Builds a closed 2D cross-section `(x=right, y=up)` for road, water, or bridge decks."""
    var p = List[Vec2]()
    if parapet_h > Float32(0.01):
        var wall_w = min(Float32(0.35), half_width * Float32(0.18))
        p.append(Vec2(-half_width, -thickness))
        p.append(Vec2(half_width, -thickness))
        p.append(Vec2(half_width, parapet_h))
        p.append(Vec2(half_width - wall_w, parapet_h))
        p.append(Vec2(half_width - wall_w, Float32(0.0)))
        p.append(Vec2(-half_width + wall_w, Float32(0.0)))
        p.append(Vec2(-half_width + wall_w, parapet_h))
        p.append(Vec2(-half_width, parapet_h))
    else:
        p.append(Vec2(-half_width, -thickness))
        p.append(Vec2(half_width, -thickness))
        p.append(Vec2(half_width, Float32(0.0)))
        p.append(Vec2(-half_width, Float32(0.0)))
    return p^


struct SplineNetworkGraph(Copyable, Movable):
    """Collection of Catmull-Rom road and river splines carved deterministically into a `TerrainField`."""
    var splines: List[TerrainSpline]

    def __init__(out self):
        self.splines = List[TerrainSpline]()

    def add_spline(mut self, var spline: TerrainSpline) -> Int:
        var idx = len(self.splines)
        self.splines.append(spline^)
        return idx

    def carve(self, mut terrain: TerrainField) -> SplineCarveResult:
        """Grades terrain for rivers and roads, auto-generates arched bridges over crossings,
        outputs water/road/bridge meshes, emits `BiomeExclusionZone`s, and builds `HeightfieldCollider`."""
        var res = SplineCarveResult()
        var road_meshes = List[NativeMesh]()
        var river_meshes = List[NativeMesh]()
        var bridge_meshes = List[NativeMesh]()

        # Pass 1: Carve rivers first so roads can detect river crossings and spawn bridges
        for s_idx in range(len(self.splines)):
            ref sp = self.splines[s_idx]
            if sp.kind != SPLINE_KIND_RIVER or len(sp.control_points) < 2:
                continue
            var pts = sample_catmull_rom_polyline(sp.control_points, sp.subdivisions)
            if len(pts) < 2:
                continue
            res.river_sample_count += len(pts)

            # Enforce monotonic downhill / terrain-conforming river bed profile
            var water_pts = List[Vec3](capacity=len(pts))
            var running_y = terrain.sample_height(pts[0].x, pts[0].z)
            for k in range(len(pts)):
                var ty = terrain.sample_height(pts[k].x, pts[k].z)
                if ty < running_y:
                    running_y = ty
                var bed_y = running_y - sp.carve_depth
                water_pts.append(Vec3(pts[k].x, bed_y + sp.carve_depth * Float32(0.68), pts[k].z))
                pts[k] = Vec3(pts[k].x, bed_y, pts[k].z)

            # Stamp river channel into TerrainField
            var total_r = sp.half_width + sp.shoulder_width
            for k in range(len(pts) - 1):
                var a = pts[k]
                var b = pts[k + 1]
                res.exclusion_zones.append(BiomeExclusionZone.corridor_xz(a, b, sp.half_width + sp.shoulder_width * Float32(0.5)))
                var min_x = max(0, Int(floor((min(a.x, b.x) - total_r - terrain.origin.x) / terrain.cell_size)))
                var max_x = min(terrain.nx - 1, Int(ceil((max(a.x, b.x) + total_r - terrain.origin.x) / terrain.cell_size)))
                var min_z = max(0, Int(floor((min(a.z, b.z) - total_r - terrain.origin.z) / terrain.cell_size)))
                var max_z = min(terrain.nz - 1, Int(ceil((max(a.z, b.z) + total_r - terrain.origin.z) / terrain.cell_size)))
                for iz in range(min_z, max_z + 1):
                    var wz = terrain.world_z(iz)
                    for ix in range(min_x, max_x + 1):
                        var wx = terrain.world_x(ix)
                        var dt = _closest_dist_to_segment_xz(wx, wz, a, b)
                        var d = dt[0]
                        if d <= total_r:
                            var t = dt[1]
                            var target_bed = a.y + (b.y - a.y) * t
                            var w = Float32(1.0) - _smoothstep(sp.half_width * Float32(0.4), total_r, d)
                            var ci = iz * terrain.nx + ix
                            var cur_h = terrain.heights[ci]
                            var new_h = min(cur_h, cur_h + (target_bed - cur_h) * w)
                            terrain.heights[ci] = new_h
                            terrain.river_mask[ci] = max(terrain.river_mask[ci], w)
                            terrain.wetness[ci] = max(terrain.wetness[ci], min(Float32(1.0), w * Float32(1.3)))
                            terrain.exclusion_mask[ci] = max(terrain.exclusion_mask[ci], w)

            # Sweep river water ribbon mesh
            var banks = List[Float32](length=len(water_pts), fill=Float32(0.0))
            var prof = _build_ribbon_profile(sp.half_width * Float32(0.92), Float32(0.18))
            var rmesh = sweep_profile_rmf_banked(
                water_pts, prof, banks, False, True, Vec3(0.0, 1.0, 0.0), 0.25, 0.25, True, 0xFFCC7733
            )
            if rmesh.vertex_count() > 0:
                river_meshes.append(rmesh^)

        # Pass 2: Carve roads & detect river/ravine bridge spans
        for s_idx in range(len(self.splines)):
            ref sp = self.splines[s_idx]
            if sp.kind != SPLINE_KIND_ROAD or len(sp.control_points) < 2:
                continue
            var pts = sample_catmull_rom_polyline(sp.control_points, sp.subdivisions)
            if len(pts) < 2:
                continue
            res.road_sample_count += len(pts)

            # Sample baseline terrain elevations along road and flag bridge samples over rivers/ravines
            var is_bridge = List[Bool](length=len(pts), fill=False)
            var road_pts = List[Vec3](capacity=len(pts))
            for k in range(len(pts)):
                var gx = max(0, min(terrain.nx - 1, Int(floor((pts[k].x - terrain.origin.x) / terrain.cell_size + Float32(0.5)))))
                var gz = max(0, min(terrain.nz - 1, Int(floor((pts[k].z - terrain.origin.z) / terrain.cell_size + Float32(0.5)))))
                var ci = gz * terrain.nx + gx
                var ty = terrain.sample_height(pts[k].x, pts[k].z)
                var over_river = terrain.river_mask[ci] > Float32(0.25)
                var over_ravine = (pts[k].y - ty) > sp.bridge_clearance and abs(pts[k].y) > Float32(1.0e-4)
                is_bridge[k] = over_river or over_ravine
                var ry = pts[k].y if over_ravine else (ty + Float32(0.08))
                road_pts.append(Vec3(pts[k].x, ry, pts[k].z))

            # Smooth non-bridge road elevations & lift bridge spans cleanly into gentle arches
            var k = 0
            while k < len(road_pts):
                if is_bridge[k]:
                    var start_b = k
                    while k < len(road_pts) and is_bridge[k]:
                        k += 1
                    var end_b = k - 1
                    var a_idx = max(0, start_b - 1)
                    var b_idx = min(len(road_pts) - 1, end_b + 1)
                    var y_start = road_pts[a_idx].y
                    var y_end = road_pts[b_idx].y
                    var span_len = max(1, b_idx - a_idx)
                    var arch_pts = List[Vec3]()
                    for j in range(a_idx, b_idx + 1):
                        var u = Float32(j - a_idx) / Float32(span_len)
                        var arch = Float32(4.0) * u * (Float32(1.0) - u) * sp.bridge_clearance
                        var by = y_start + (y_end - y_start) * u + arch + Float32(0.35)
                        road_pts[j] = Vec3(road_pts[j].x, by, road_pts[j].z)
                        arch_pts.append(road_pts[j])
                    if len(arch_pts) >= 2:
                        var b_banks = List[Float32](length=len(arch_pts), fill=Float32(0.0))
                        var b_prof = _build_ribbon_profile(sp.half_width * Float32(1.05), Float32(0.45), Float32(0.85))
                        var bmesh = sweep_profile_rmf_banked(
                            arch_pts, b_prof, b_banks, False, True, Vec3(0.0, 1.0, 0.0), 0.3, 0.3, True, 0xFF888480
                        )
                        if bmesh.vertex_count() > 0:
                            bridge_meshes.append(bmesh^)
                            res.bridge_count += 1
                else:
                    k += 1

            # Grade non-bridge road segments into terrain & emit biome exclusions
            var total_r = sp.half_width + sp.shoulder_width
            for seg in range(len(road_pts) - 1):
                var a = road_pts[seg]
                var b = road_pts[seg + 1]
                res.exclusion_zones.append(BiomeExclusionZone.corridor_xz(a, b, sp.half_width + sp.shoulder_width * Float32(0.5)))
                if is_bridge[seg] and is_bridge[seg + 1]:
                    continue
                var min_x = max(0, Int(floor((min(a.x, b.x) - total_r - terrain.origin.x) / terrain.cell_size)))
                var max_x = min(terrain.nx - 1, Int(ceil((max(a.x, b.x) + total_r - terrain.origin.x) / terrain.cell_size)))
                var min_z = max(0, Int(floor((min(a.z, b.z) - total_r - terrain.origin.z) / terrain.cell_size)))
                var max_z = min(terrain.nz - 1, Int(ceil((max(a.z, b.z) + total_r - terrain.origin.z) / terrain.cell_size)))
                for iz in range(min_z, max_z + 1):
                    var wz = terrain.world_z(iz)
                    for ix in range(min_x, max_x + 1):
                        var wx = terrain.world_x(ix)
                        var dt = _closest_dist_to_segment_xz(wx, wz, a, b)
                        var d = dt[0]
                        if d <= total_r:
                            var t = dt[1]
                            var target_y = a.y + (b.y - a.y) * t - Float32(0.05)
                            var w = Float32(1.0) - _smoothstep(sp.half_width, total_r, d)
                            var ci = iz * terrain.nx + ix
                            if terrain.river_mask[ci] < Float32(0.2):
                                terrain.heights[ci] = terrain.heights[ci] + (target_y - terrain.heights[ci]) * w
                                terrain.road_mask[ci] = max(terrain.road_mask[ci], w)
                            terrain.exclusion_mask[ci] = max(terrain.exclusion_mask[ci], w)

            # Sweep road surface mesh
            var r_banks = List[Float32](length=len(road_pts), fill=sp.bank_angle_rad)
            var r_prof = _build_ribbon_profile(sp.half_width, Float32(0.14))
            var rd_mesh = sweep_profile_rmf_banked(
                road_pts, r_prof, r_banks, False, True, Vec3(0.0, 1.0, 0.0), 0.3, 0.3, True, 0xFF666666
            )
            if rd_mesh.vertex_count() > 0:
                road_meshes.append(rd_mesh^)

        if len(road_meshes) > 0:
            res.road_mesh = merge(road_meshes)
        if len(river_meshes) > 0:
            res.river_water_mesh = merge(river_meshes)
        if len(bridge_meshes) > 0:
            res.bridge_mesh = merge(bridge_meshes)

        terrain.compute_splat_weights_u24()
        res.heightfield = terrain.to_heightfield_collider()
        return res^
