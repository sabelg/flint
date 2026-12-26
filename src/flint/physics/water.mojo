"""Water physics (v4): 8-wave Golden-Angle Beaufort spectrum matching `aaa_water.mojo`,
Archimedes submerged sphere/box buoyancy, metacentric righting torque, and quadratic drag.

Preserves flat-water helpers (`NO_WATER`, `WATER_DENSITY`, `WATER_DRAG`, `floats`,
`submerged_fraction`, `buoyant_acceleration`) for legacy voxel/field callers while
providing SI Beaufort wave kinematics and rigid-body hydrodynamics.
"""
from std.collections import List
from std.math import abs, floor, isfinite, max, min, sqrt
from flint.core.math import Vec3, Quat
from flint.core.detmath import det_sin, det_cos, PI
from flint.physics.narrowphase import ConvexHull

comptime NO_WATER: Float32 = -1000
comptime WATER_DENSITY: Float32 = 1.6
comptime WATER_DRAG: Float32 = 2.4
comptime RHO_SEAWATER_SI: Float32 = 1025.0
comptime RHO_FRESHWATER_SI: Float32 = 1000.0
# Strict upper bound on sum of the 8 Beaufort wave amplitudes (0.1594 m)
comptime MAX_BEAUFORT_WAVE_AMP: Float32 = 0.165


def floats(material_density: Float32) -> Bool:
    if not isfinite(material_density):
        return False
    return material_density > 0 and material_density < WATER_DENSITY


def submerged_fraction(bottom: Float32, height: Float32, water_level: Float32) -> Float32:
    if not (isfinite(bottom) and isfinite(height) and isfinite(water_level)):
        return Float32(0.0)
    if water_level <= NO_WATER + 1 or height <= 0:
        return Float32(0.0)
    var ratio = (Float64(water_level) - Float64(bottom)) / Float64(height)
    if not isfinite(ratio):
        return Float32(0.0)
    return Float32(max(0.0, min(1.0, ratio)))


def buoyant_acceleration(fraction: Float32, material_density: Float32, gravity: Float32) -> Float32:
    """Upward acceleration from displaced water (Archimedes)."""
    if not (isfinite(fraction) and isfinite(material_density) and isfinite(gravity)):
        return Float32(0.0)
    if fraction <= 0 or material_density <= 0:
        return Float32(0.0)
    var res = gravity * fraction * (WATER_DENSITY / material_density)
    return res if isfinite(res) else Float32(0.0)


def eval_beaufort_wave(
    wx: Float32,
    wz: Float32,
    time_s: Float32,
    water_y: Float32 = 0.0,
    shallow_damp: Float32 = 1.0,
) -> Tuple[Float32, Vec3, Vec3]:
    """Evaluates the 8-wave irrational Golden-Angle Beaufort spectrum matching `aaa_water.mojo`.

    Returns `(eta, normal, orbital_vel)`:
      - `eta`: instantaneous surface elevation (m) around `water_y`
      - `normal`: unit surface normal `normalize(-d_eta/dx, 1, -d_eta/dz)`
      - `orbital_vel`: Airy deep-water wave particle velocity `(vx, vy, vz)` (m/s)
    """
    if not (
        isfinite(wx)
        and isfinite(wz)
        and isfinite(time_s)
        and isfinite(water_y)
        and isfinite(shallow_damp)
    ):
        var safe_y = water_y if isfinite(water_y) else Float32(0.0)
        return (safe_y, Vec3(0.0, 1.0, 0.0), Vec3(0.0, 0.0, 0.0))

    var k_arr = [
        Float32(0.42), Float32(0.71), Float32(1.18), Float32(1.95),
        Float32(3.15), Float32(4.85), Float32(6.90), Float32(9.20),
    ]
    var amp_arr = [
        Float32(0.052), Float32(0.038), Float32(0.026), Float32(0.017),
        Float32(0.011), Float32(0.0072), Float32(0.0048), Float32(0.0034),
    ]

    var crest_h = Float32(0.0)
    var dx_w = Float32(0.0)
    var dz_w = Float32(0.0)
    var orb_x = Float32(0.0)
    var orb_y = Float32(0.0)
    var orb_z = Float32(0.0)

    for wi in range(8):
        var kf = k_arr[wi]
        var a_eff = amp_arr[wi] * shallow_damp
        var ang = Float32(wi) * Float32(2.39996323) + Float32(0.37)
        var dir_x = det_cos(ang)
        var dir_z = det_sin(ang)
        var kx = dir_x * kf
        var kz = dir_z * kf
        var om = sqrt(Float32(9.81) * kf)
        var ph = wx * kx + wz * kz + time_s * om
        if not isfinite(ph):
            continue
        var s_ph = det_sin(ph)
        var c_ph = det_cos(ph)

        crest_h += a_eff * s_ph
        var cs = c_ph * a_eff
        dx_w += cs * kx
        dz_w += cs * kz

        # Deep-water Airy orbital velocity for eta = A * sin(kx*x + kz*z + om*t)
        var v_amp = a_eff * om
        orb_x -= dir_x * (v_amp * s_ph)
        orb_z -= dir_z * (v_amp * s_ph)
        orb_y += v_amp * c_ph

    var eta = water_y + crest_h
    var normal = Vec3(-dx_w, Float32(1.0), -dz_w).normalized()
    if not (
        isfinite(eta)
        and isfinite(normal.x) and isfinite(normal.y) and isfinite(normal.z)
        and isfinite(orb_x) and isfinite(orb_y) and isfinite(orb_z)
    ):
        return (water_y, Vec3(0.0, 1.0, 0.0), Vec3(0.0, 0.0, 0.0))
    return (eta, normal, Vec3(orb_x, orb_y, orb_z))


@fieldwise_init
struct BuoyancyWrench(Copyable, ImplicitlyCopyable, Movable):
    var force: Vec3
    var torque: Vec3
    var submerged_volume: Float32
    var submerged_fraction: Float32
    var surface_eta: Float32

    def __init__(out self):
        self.force = Vec3()
        self.torque = Vec3()
        self.submerged_volume = 0.0
        self.submerged_fraction = 0.0
        self.surface_eta = 0.0


@always_inline
def _clamp_vec3_f64(x: Float64, y: Float64, z: Float64, max_mag: Float64 = 1.0e35) -> Vec3:
    if not (isfinite(x) and isfinite(y) and isfinite(z)):
        return Vec3()
    var mag = sqrt(x * x + y * y + z * z)
    if not isfinite(mag):
        return Vec3()
    if mag > max_mag and mag > 0.0:
        var s = max_mag / mag
        return Vec3(Float32(x * s), Float32(y * s), Float32(z * s))
    return Vec3(Float32(x), Float32(y), Float32(z))


def eval_sphere_buoyancy_drag(
    center: Vec3,
    radius: Float32,
    linear_vel: Vec3,
    angular_vel: Vec3,
    time_s: Float32,
    water_y: Float32 = 0.0,
    fluid_density: Float32 = RHO_SEAWATER_SI,
    gravity: Float32 = 9.81,
    cd: Float32 = 0.47,
    use_waves: Bool = True,
) -> BuoyancyWrench:
    """Computes exact spherical-cap Archimedes buoyancy and quadratic drag in Beaufort waves."""
    if not (
        isfinite(center.x) and isfinite(center.y) and isfinite(center.z)
        and isfinite(radius) and isfinite(water_y)
    ):
        return BuoyancyWrench(Vec3(), Vec3(), Float32(0.0), Float32(0.0), Float32(0.0))
    var r = max(Float32(1.0e-4), min(Float32(1.0e6), radius))
    var max_surface = water_y + (MAX_BEAUFORT_WAVE_AMP if use_waves else Float32(0.0))
    if center.y - r >= max_surface:
        return BuoyancyWrench(Vec3(), Vec3(), Float32(0.0), Float32(0.0), water_y)
    var safe_t = time_s if isfinite(time_s) else Float32(0.0)
    var safe_rho = max(Float32(0.0), fluid_density) if isfinite(fluid_density) else RHO_SEAWATER_SI
    var safe_g = gravity if isfinite(gravity) else Float32(9.81)
    var safe_cd = max(Float32(0.0), cd) if isfinite(cd) else Float32(0.47)
    var safe_lv = Vec3(
        linear_vel.x if isfinite(linear_vel.x) else Float32(0.0),
        linear_vel.y if isfinite(linear_vel.y) else Float32(0.0),
        linear_vel.z if isfinite(linear_vel.z) else Float32(0.0),
    )
    var safe_av = Vec3(
        angular_vel.x if isfinite(angular_vel.x) else Float32(0.0),
        angular_vel.y if isfinite(angular_vel.y) else Float32(0.0),
        angular_vel.z if isfinite(angular_vel.z) else Float32(0.0),
    )
    var eta = water_y
    var orb_vel = Vec3()
    if use_waves:
        var w = eval_beaufort_wave(center.x, center.z, safe_t, water_y)
        eta = w[0]
        orb_vel = w[2]

    var h_sub = max(Float32(0.0), min(Float32(2.0) * r, eta - (center.y - r)))
    if h_sub <= Float32(0.0):
        return BuoyancyWrench(Vec3(), Vec3(), Float32(0.0), Float32(0.0), eta)

    # Exact Archimedes spherical cap volume: V = (pi * h^2 / 3) * (3R - h)
    var v_full = (Float32(4.0) / Float32(3.0)) * PI * r * r * r
    var v_sub = (PI * h_sub * h_sub / Float32(3.0)) * (Float32(3.0) * r - h_sub)
    var frac = max(Float32(0.0), min(Float32(1.0), v_sub / v_full))

    var f_buoy = Vec3(0.0, safe_rho * v_sub * safe_g, 0.0)
    var v_rel = safe_lv - orb_vel
    var vx64 = Float64(v_rel.x)
    var vy64 = Float64(v_rel.y)
    var vz64 = Float64(v_rel.z)
    var rel_spd64 = sqrt(vx64 * vx64 + vy64 * vy64 + vz64 * vz64)
    var area_wet64 = Float64(PI) * Float64(r) * Float64(r) * Float64(frac)
    var drag_k64 = 0.5 * Float64(safe_rho) * Float64(safe_cd) * area_wet64 * rel_spd64
    var f_drag = _clamp_vec3_f64(-vx64 * drag_k64, -vy64 * drag_k64, -vz64 * drag_k64)
    var tau_k64 = Float64(safe_rho) * Float64(r) * Float64(r) * Float64(v_sub) * 0.8
    var tau_drag = _clamp_vec3_f64(-Float64(safe_av.x) * tau_k64, -Float64(safe_av.y) * tau_k64, -Float64(safe_av.z) * tau_k64)

    return BuoyancyWrench(f_buoy + f_drag, tau_drag, v_sub, frac, eta)


def eval_box_buoyancy_drag(
    center: Vec3,
    rot: Quat,
    half_extents: Vec3,
    linear_vel: Vec3,
    angular_vel: Vec3,
    time_s: Float32,
    water_y: Float32 = 0.0,
    fluid_density: Float32 = RHO_SEAWATER_SI,
    gravity: Float32 = 9.81,
    cd: Float32 = 1.05,
    use_waves: Bool = True,
) -> BuoyancyWrench:
    """Evaluates 27-subcell Archimedes buoyancy, metacentric righting torque, and quadratic
    hydrodynamic drag on an oriented 3D box in Beaufort waves."""
    if not (
        isfinite(center.x) and isfinite(center.y) and isfinite(center.z)
        and isfinite(rot.x) and isfinite(rot.y) and isfinite(rot.z) and isfinite(rot.w)
        and isfinite(half_extents.x) and isfinite(half_extents.y) and isfinite(half_extents.z)
        and isfinite(water_y)
    ):
        return BuoyancyWrench(Vec3(), Vec3(), Float32(0.0), Float32(0.0), Float32(0.0))
    var hx = max(Float32(1.0e-4), min(Float32(1.0e5), half_extents.x))
    var hy = max(Float32(1.0e-4), min(Float32(1.0e5), half_extents.y))
    var hz = max(Float32(1.0e-4), min(Float32(1.0e5), half_extents.z))
    var safe_t = time_s if isfinite(time_s) else Float32(0.0)
    var safe_rho = max(Float32(0.0), fluid_density) if isfinite(fluid_density) else RHO_SEAWATER_SI
    var safe_g = gravity if isfinite(gravity) else Float32(9.81)
    var safe_cd = max(Float32(0.0), cd) if isfinite(cd) else Float32(1.05)
    var safe_lv = Vec3(
        linear_vel.x if isfinite(linear_vel.x) else Float32(0.0),
        linear_vel.y if isfinite(linear_vel.y) else Float32(0.0),
        linear_vel.z if isfinite(linear_vel.z) else Float32(0.0),
    )
    var safe_av = Vec3(
        angular_vel.x if isfinite(angular_vel.x) else Float32(0.0),
        angular_vel.y if isfinite(angular_vel.y) else Float32(0.0),
        angular_vel.z if isfinite(angular_vel.z) else Float32(0.0),
    )
    var v_full = Float32(8.0) * hx * hy * hz
    var v_cell = v_full * Float32(1.0 / 27.0)

    # Vertical span of the rotated box and of a 1/3 subcell
    var u0 = rot.rotate(Vec3(1, 0, 0))
    var u1 = rot.rotate(Vec3(0, 1, 0))
    var u2 = rot.rotate(Vec3(0, 0, 1))
    var box_hy = abs(u0.y) * hx + abs(u1.y) * hy + abs(u2.y) * hz
    var max_surface = water_y + (MAX_BEAUFORT_WAVE_AMP if use_waves else Float32(0.0))
    if center.y - box_hy >= max_surface:
        return BuoyancyWrench(Vec3(), Vec3(), Float32(0.0), Float32(0.0), water_y)

    var cell_hy = max(Float32(1.0e-4), box_hy * Float32(2.0 / 3.0))
    var cell_area = (Float32(4.0) * (hx * hy + hy * hz + hz * hx) * Float32(1.0 / 3.0)) * Float32(1.0 / 9.0)

    var center_eta = water_y
    if use_waves:
        center_eta = eval_beaufort_wave(center.x, center.z, safe_t, water_y)[0]

    var total_fx64 = 0.0
    var total_fy64 = 0.0
    var total_fz64 = 0.0
    var total_tx64 = 0.0
    var total_ty64 = 0.0
    var total_tz64 = 0.0
    var v_sub_sum = Float32(0.0)

    var coords = [Float32(-2.0 / 3.0), Float32(0.0), Float32(2.0 / 3.0)]
    for ix in range(3):
        var lx = coords[ix] * hx
        for iy in range(3):
            var ly = coords[iy] * hy
            for iz in range(3):
                var lz = coords[iz] * hz
                var r_arm = rot.rotate(Vec3(lx, ly, lz))
                var p_cell = center + r_arm
                var eta = water_y
                var orb = Vec3()
                if use_waves:
                    var w = eval_beaufort_wave(p_cell.x, p_cell.z, safe_t, water_y)
                    eta = w[0]
                    orb = w[2]

                var sub_f = max(
                    Float32(0.0),
                    min(Float32(1.0), (eta - (p_cell.y - Float32(0.5) * cell_hy)) / cell_hy),
                )
                if sub_f <= Float32(0.0):
                    continue

                var dv_vol = v_cell * sub_f
                v_sub_sum += dv_vol
                var fy_b = Float64(safe_rho) * Float64(dv_vol) * Float64(safe_g)

                var v_pt = safe_lv + safe_av.cross(r_arm) - orb
                var vpx64 = Float64(v_pt.x)
                var vpy64 = Float64(v_pt.y)
                var vpz64 = Float64(v_pt.z)
                var spd64 = sqrt(vpx64 * vpx64 + vpy64 * vpy64 + vpz64 * vpz64)
                var dk64 = 0.5 * Float64(safe_rho) * Float64(safe_cd) * Float64(cell_area) * Float64(sub_f) * spd64
                var fx_c = -vpx64 * dk64
                var fy_c = fy_b - vpy64 * dk64
                var fz_c = -vpz64 * dk64

                total_fx64 += fx_c
                total_fy64 += fy_c
                total_fz64 += fz_c
                total_tx64 += Float64(r_arm.y) * fz_c - Float64(r_arm.z) * fy_c
                total_ty64 += Float64(r_arm.z) * fx_c - Float64(r_arm.x) * fz_c
                total_tz64 += Float64(r_arm.x) * fy_c - Float64(r_arm.y) * fx_c

    var frac = max(Float32(0.0), min(Float32(1.0), v_sub_sum / v_full))
    if frac > Float32(0.0):
        var max_h = max(hx, max(hy, hz))
        var ang_k64 = Float64(safe_rho) * Float64(max_h) * Float64(max_h) * Float64(v_sub_sum) * 0.4
        total_tx64 -= Float64(safe_av.x) * ang_k64
        total_ty64 -= Float64(safe_av.y) * ang_k64
        total_tz64 -= Float64(safe_av.z) * ang_k64

    return BuoyancyWrench(
        _clamp_vec3_f64(total_fx64, total_fy64, total_fz64),
        _clamp_vec3_f64(total_tx64, total_ty64, total_tz64),
        v_sub_sum,
        frac,
        center_eta,
    )


# =========================================================================
# 2D Shallow-Water Heightfield Solver (`ShallowWaterGrid`)
# =========================================================================

struct ShallowWaterGrid(Copyable, Movable):
    """2D shallow-water heightfield solver propagating dynamic ripples, boat wakes,
    splashes, and wind-driven river/ocean currents over an arbitrary terrain bed."""
    var nx: Int
    var nz: Int
    var cell_size: Float32
    var origin_x: Float32
    var origin_z: Float32
    var base_level: Float32
    var gravity: Float32
    var damping: Float32
    var bed: List[Float32]       # bed elevation b(x, z)
    var depth: List[Float32]     # water column depth h(x, z) >= 0; surface eta = b + h
    var vel_x: List[Float32]     # depth-averaged flow u(x, z)
    var vel_z: List[Float32]     # depth-averaged flow w(x, z)
    var _scratch_h: List[Float32]
    var _scratch_u: List[Float32]
    var _scratch_w: List[Float32]
    var gpu_dirty: Bool
    var steps_run: Int

    def __init__(
        out self,
        nx: Int = 32,
        nz: Int = 32,
        cell_size: Float32 = 1.0,
        origin_x: Float32 = -16.0,
        origin_z: Float32 = -16.0,
        base_level: Float32 = 0.0,
        bed_depth: Float32 = 3.0,
    ):
        self.nx = max(4, nx)
        self.nz = max(4, nz)
        self.cell_size = max(Float32(0.1), cell_size)
        self.origin_x = origin_x
        self.origin_z = origin_z
        self.base_level = base_level
        self.gravity = Float32(9.81)
        self.damping = Float32(0.35)
        var total = self.nx * self.nz
        var d0 = max(Float32(0.05), bed_depth)
        self.bed = List[Float32](length=total, fill=base_level - d0)
        self.depth = List[Float32](length=total, fill=d0)
        self.vel_x = List[Float32](length=total, fill=Float32(0.0))
        self.vel_z = List[Float32](length=total, fill=Float32(0.0))
        self._scratch_h = List[Float32](length=total, fill=Float32(0.0))
        self._scratch_u = List[Float32](length=total, fill=Float32(0.0))
        self._scratch_w = List[Float32](length=total, fill=Float32(0.0))
        self.gpu_dirty = True
        self.steps_run = 0

    @always_inline
    def idx(self, ix: Int, iz: Int) -> Int:
        var cx = max(0, min(self.nx - 1, ix))
        var cz = max(0, min(self.nz - 1, iz))
        return cz * self.nx + cx

    def surface_at_cell(self, ix: Int, iz: Int) -> Float32:
        var k = self.idx(ix, iz)
        return self.bed[k] + self.depth[k]

    def set_uniform_current(mut self, vx: Float32, vz: Float32):
        for i in range(len(self.vel_x)):
            self.vel_x[i] = vx
            self.vel_z[i] = vz
        self.gpu_dirty = True

    def add_splash(mut self, world_x: Float32, world_z: Float32, radius: Float32, delta_h: Float32):
        """Injects a localized Gaussian surface displacement (splash/drop) into the heightfield."""
        var r = max(self.cell_size * Float32(0.5), radius)
        var inv_2r2 = Float32(0.5) / (r * r)
        var cx = (world_x - self.origin_x) / self.cell_size
        var cz = (world_z - self.origin_z) / self.cell_size
        var rad_cells = Int(r / self.cell_size) + 2
        var x0 = max(0, Int(floor(cx)) - rad_cells)
        var x1 = min(self.nx - 1, Int(floor(cx)) + rad_cells)
        var z0 = max(0, Int(floor(cz)) - rad_cells)
        var z1 = min(self.nz - 1, Int(floor(cz)) + rad_cells)
        for iz in range(z0, z1 + 1):
            var wz = self.origin_z + (Float32(iz) + Float32(0.5)) * self.cell_size
            var dz = wz - world_z
            for ix in range(x0, x1 + 1):
                var wx = self.origin_x + (Float32(ix) + Float32(0.5)) * self.cell_size
                var dx = wx - world_x
                var d2 = dx * dx + dz * dz
                if d2 <= r * r * Float32(4.0):
                    var w = Float32(1.0) / (Float32(1.0) + d2 * inv_2r2 * Float32(4.0))
                    var k = iz * self.nx + ix
                    self.depth[k] = max(Float32(0.01), self.depth[k] + delta_h * w)
        self.gpu_dirty = True

    def add_wake_impulse(
        mut self,
        world_x: Float32,
        world_z: Float32,
        body_vel: Vec3,
        radius: Float32 = 1.5,
        strength: Float32 = 0.25,
    ):
        """Couples a moving hull/body into the shallow-water grid, creating a bow crest,
        stern trough, and horizontal wake velocity."""
        var speed_xz = sqrt(body_vel.x * body_vel.x + body_vel.z * body_vel.z)
        var r = max(self.cell_size, radius)
        var cx = (world_x - self.origin_x) / self.cell_size
        var cz = (world_z - self.origin_z) / self.cell_size
        var rad_cells = Int(r / self.cell_size) + 2
        var x0 = max(0, Int(floor(cx)) - rad_cells)
        var x1 = min(self.nx - 1, Int(floor(cx)) + rad_cells)
        var z0 = max(0, Int(floor(cz)) - rad_cells)
        var z1 = min(self.nz - 1, Int(floor(cz)) + rad_cells)
        var r2 = r * r
        for iz in range(z0, z1 + 1):
            var wz = self.origin_z + (Float32(iz) + Float32(0.5)) * self.cell_size
            var dz = wz - world_z
            for ix in range(x0, x1 + 1):
                var wx = self.origin_x + (Float32(ix) + Float32(0.5)) * self.cell_size
                var dx = wx - world_x
                var d2 = dx * dx + dz * dz
                if d2 > r2:
                    continue
                var falloff = Float32(1.0) - sqrt(d2) / r
                var k = iz * self.nx + ix
                # Push horizontal wake velocity & bow/stern dipole elevation
                self.vel_x[k] = max(Float32(-12.0), min(Float32(12.0), self.vel_x[k] + body_vel.x * strength * falloff))
                self.vel_z[k] = max(Float32(-12.0), min(Float32(12.0), self.vel_z[k] + body_vel.z * strength * falloff))
                if speed_xz > Float32(1.0e-3):
                    var align = (dx * body_vel.x + dz * body_vel.z) / (r * speed_xz)
                    var dh = align * min(Float32(0.35), speed_xz * Float32(0.04)) * strength * falloff
                    self.depth[k] = max(Float32(0.01), self.depth[k] + dh)
                elif abs(body_vel.y) > Float32(0.1):
                    var dh = max(Float32(-0.35), min(Float32(0.35), -body_vel.y * Float32(0.04) * strength * falloff))
                    self.depth[k] = max(Float32(0.01), self.depth[k] + dh)
        self.gpu_dirty = True

    def step(
        mut self,
        dt: Float32,
        wind_vel: Vec3 = Vec3(),
        substeps: Int = 2,
        wind_cell_x: List[Float32] = List[Float32](),
        wind_cell_z: List[Float32] = List[Float32](),
    ):
        """Advances the 2D shallow-water equations (continuity + momentum with CFL safety,
        per-cell or uniform wind surface stress, and absorbing boundary damping)."""
        if not isfinite(dt) or dt <= Float32(1.0e-6):
            return
        var n_sub = max(1, min(16, substeps))
        var h_dt = min(dt, Float32(0.05)) / Float32(n_sub)
        var inv_dx = Float32(1.0) / self.cell_size
        var total = self.nx * self.nz
        if len(self._scratch_h) != total:
            self._scratch_h = List[Float32](length=total, fill=Float32(0.0))
        if len(self._scratch_u) != total:
            self._scratch_u = List[Float32](length=total, fill=Float32(0.0))
        if len(self._scratch_w) != total:
            self._scratch_w = List[Float32](length=total, fill=Float32(0.0))
        var wind_k = Float32(0.015) * h_dt
        var has_cell_wind = len(wind_cell_x) == total and len(wind_cell_z) == total

        for _ in range(n_sub):
            var damp = max(Float32(0.0), Float32(1.0) - self.damping * h_dt)
            for iz in range(self.nz):
                var iz_m = max(0, iz - 1)
                var iz_p = min(self.nz - 1, iz + 1)
                for ix in range(self.nx):
                    var ix_m = max(0, ix - 1)
                    var ix_p = min(self.nx - 1, ix + 1)
                    var k = iz * self.nx + ix
                    var k_l = iz * self.nx + ix_m
                    var k_r = iz * self.nx + ix_p
                    var k_d = iz_m * self.nx + ix
                    var k_u = iz_p * self.nx + ix

                    var eta_l = self.bed[k_l] + self.depth[k_l]
                    var eta_r = self.bed[k_r] + self.depth[k_r]
                    var eta_d = self.bed[k_d] + self.depth[k_d]
                    var eta_u = self.bed[k_u] + self.depth[k_u]

                    # Momentum update: du/dt = -g * d(eta)/dx + wind_stress - damping * u
                    var deta_dx = (eta_r - eta_l) * Float32(0.5) * inv_dx
                    var deta_dz = (eta_u - eta_d) * Float32(0.5) * inv_dx
                    var u_avg = Float32(0.25) * (self.vel_x[k_l] + self.vel_x[k_r] + self.vel_x[k_d] + self.vel_x[k_u])
                    var w_avg = Float32(0.25) * (self.vel_z[k_l] + self.vel_z[k_r] + self.vel_z[k_d] + self.vel_z[k_u])
                    var u_new = (Float32(0.92) * self.vel_x[k] + Float32(0.08) * u_avg - self.gravity * deta_dx * h_dt) * damp
                    var w_new = (Float32(0.92) * self.vel_z[k] + Float32(0.08) * w_avg - self.gravity * deta_dz * h_dt) * damp
                    var wx = wind_cell_x[k] if has_cell_wind else wind_vel.x
                    var wz = wind_cell_z[k] if has_cell_wind else wind_vel.z
                    u_new += (wx - u_new) * wind_k
                    w_new += (wz - w_new) * wind_k
                    self._scratch_u[k] = max(Float32(-12.0), min(Float32(12.0), u_new))
                    self._scratch_w[k] = max(Float32(-12.0), min(Float32(12.0), w_new))

            for iz in range(self.nz):
                var iz_m = max(0, iz - 1)
                var iz_p = min(self.nz - 1, iz + 1)
                for ix in range(self.nx):
                    var ix_m = max(0, ix - 1)
                    var ix_p = min(self.nx - 1, ix + 1)
                    var k = iz * self.nx + ix
                    var k_l = iz * self.nx + ix_m
                    var k_r = iz * self.nx + ix_p
                    var k_d = iz_m * self.nx + ix
                    var k_u = iz_p * self.nx + ix
                    # Continuity: dh/dt = -div(h * v) with gentle Lax-Friedrichs diffusion
                    var qx_r = self.depth[k_r] * self._scratch_u[k_r]
                    var qx_l = self.depth[k_l] * self._scratch_u[k_l]
                    var qz_u = self.depth[k_u] * self._scratch_w[k_u]
                    var qz_d = self.depth[k_d] * self._scratch_w[k_d]
                    var div_q = ((qx_r - qx_l) + (qz_u - qz_d)) * Float32(0.5) * inv_dx
                    var h_avg = Float32(0.25) * (self.depth[k_l] + self.depth[k_r] + self.depth[k_d] + self.depth[k_u])
                    var h_new = Float32(0.96) * self.depth[k] + Float32(0.04) * h_avg - div_q * h_dt
                    self._scratch_h[k] = max(Float32(0.01), h_new)

            for k in range(total):
                self.depth[k] = self._scratch_h[k]
                self.vel_x[k] = self._scratch_u[k]
                self.vel_z[k] = self._scratch_w[k]
        self.gpu_dirty = True
        self.steps_run += 1

    def sample_surface(self, world_x: Float32, world_z: Float32) -> Tuple[Float32, Vec3, Vec3]:
        """Bilinearly samples `(surface_y, surface_normal, flow_velocity)` at `(world_x, world_z)`."""
        var fx = (world_x - self.origin_x) / self.cell_size - Float32(0.5)
        var fz = (world_z - self.origin_z) / self.cell_size - Float32(0.5)
        var ix0 = max(0, min(self.nx - 1, Int(floor(fx))))
        var iz0 = max(0, min(self.nz - 1, Int(floor(fz))))
        var ix1 = min(self.nx - 1, ix0 + 1)
        var iz1 = min(self.nz - 1, iz0 + 1)
        var tx = max(Float32(0.0), min(Float32(1.0), fx - Float32(ix0)))
        var tz = max(Float32(0.0), min(Float32(1.0), fz - Float32(iz0)))

        var k00 = iz0 * self.nx + ix0
        var k10 = iz0 * self.nx + ix1
        var k01 = iz1 * self.nx + ix0
        var k11 = iz1 * self.nx + ix1
        var e00 = self.bed[k00] + self.depth[k00]
        var e10 = self.bed[k10] + self.depth[k10]
        var e01 = self.bed[k01] + self.depth[k01]
        var e11 = self.bed[k11] + self.depth[k11]
        var eta = (e00 * (Float32(1.0) - tx) + e10 * tx) * (Float32(1.0) - tz) + (e01 * (Float32(1.0) - tx) + e11 * tx) * tz

        var vx = (self.vel_x[k00] * (Float32(1.0) - tx) + self.vel_x[k10] * tx) * (Float32(1.0) - tz) + (self.vel_x[k01] * (Float32(1.0) - tx) + self.vel_x[k11] * tx) * tz
        var vz = (self.vel_z[k00] * (Float32(1.0) - tx) + self.vel_z[k10] * tx) * (Float32(1.0) - tz) + (self.vel_z[k01] * (Float32(1.0) - tx) + self.vel_z[k11] * tx) * tz

        var de_dx = ((e10 - e00) * (Float32(1.0) - tz) + (e11 - e01) * tz) / self.cell_size
        var de_dz = ((e01 - e00) * (Float32(1.0) - tx) + (e11 - e10) * tx) / self.cell_size
        var n = Vec3(-de_dx, Float32(1.0), -de_dz).normalized()
        return (eta, n, Vec3(vx, Float32(0.0), vz))


# =========================================================================
# Exact Polyhedral Buoyancy Clipping (Water Plane vs ConvexHull)
# =========================================================================

def _clip_tri_below_plane(
    v0: Vec3, v1: Vec3, v2: Vec3, plane_y: Float32,
) -> Tuple[Int, Array[Vec3, 4]]:
    """Clips triangle `(v0, v1, v2)` to the halfspace `y <= plane_y`, returning 0, 3, or 4 vertices."""
    var poly = Array[Vec3, 4](fill=Vec3())
    var src: Array[Vec3, 3] = [v0, v1, v2]
    var out_n = 0
    for i in range(3):
        var a = src[i]
        var b = src[(i + 1) % 3]
        var da = a.y - plane_y
        var db = b.y - plane_y
        var in_a = da <= Float32(0.0)
        var in_b = db <= Float32(0.0)
        if in_a and out_n < 4:
            poly[out_n] = a
            out_n += 1
        if in_a != in_b and out_n < 4:
            var denom = da - db
            var t = max(Float32(0.0), min(Float32(1.0), da / denom)) if abs(denom) > Float32(1.0e-8) else Float32(0.5)
            poly[out_n] = a + (b - a) * t
            out_n += 1
    return (out_n, poly^)


def eval_polyhedron_buoyancy_drag(
    hull: ConvexHull,
    center: Vec3,
    rot: Quat,
    lin_vel: Vec3,
    ang_vel: Vec3,
    water_y: Float32,
    water_vel: Vec3 = Vec3(),
    fluid_density: Float32 = RHO_SEAWATER_SI,
    gravity: Float32 = 9.81,
    cd: Float32 = 0.85,
) -> BuoyancyWrench:
    """Exact polyhedral buoyancy via triangle-vs-water-plane clipping and signed tetrahedral
    volume/centroid integration, yielding exact Archimedes lift, metacentric righting torque,
    and hydrodynamic drag for any watertight `ConvexHull`."""
    var n_tris = len(hull.indices) // 3
    if len(hull.vertices) < 4 or n_tris < 4:
        return BuoyancyWrench(Vec3(), Vec3(), Float32(0.0), Float32(0.0), water_y)

    # Compute total volume + submerged volume and submerged centroid using reference origin on water plane
    var ref_pt = Vec3(center.x, water_y, center.z)
    var total_vol64 = 0.0
    var sub_vol64 = 0.0
    var sub_cx64 = 0.0
    var sub_cy64 = 0.0
    var sub_cz64 = 0.0
    var sub_area64 = 0.0

    for t in range(n_tris):
        var i0 = Int(hull.indices[t * 3])
        var i1 = Int(hull.indices[t * 3 + 1])
        var i2 = Int(hull.indices[t * 3 + 2])
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= len(hull.vertices) or i1 >= len(hull.vertices) or i2 >= len(hull.vertices):
            continue
        var a = center + rot.rotate(hull.vertices[i0])
        var b = center + rot.rotate(hull.vertices[i1])
        var c = center + rot.rotate(hull.vertices[i2])
        var ra = a - center; var rb = b - center; var rc = c - center
        total_vol64 += Float64(ra.dot(rb.cross(rc))) / 6.0

        var clipped = _clip_tri_below_plane(a, b, c, water_y)
        var cnt = clipped[0]
        if cnt < 3:
            continue
        ref p = clipped[1]
        # Fan-triangulate clipped polygon (1 or 2 triangles) against ref_pt on the water plane
        for f in range(cnt - 2):
            var u0 = p[0] - ref_pt
            var u1 = p[f + 1] - ref_pt
            var u2 = p[f + 2] - ref_pt
            var v_tet = Float64(u0.dot(u1.cross(u2))) / 6.0
            sub_vol64 += v_tet
            var tet_c = (p[0] + p[f + 1] + p[f + 2] + ref_pt) * Float32(0.25)
            sub_cx64 += v_tet * Float64(tet_c.x)
            sub_cy64 += v_tet * Float64(tet_c.y)
            sub_cz64 += v_tet * Float64(tet_c.z)
            var face_area = Float64((p[f + 1] - p[0]).cross(p[f + 2] - p[0]).length()) * 0.5
            sub_area64 += face_area

    var tot_v = abs(total_vol64)
    var sub_v = max(0.0, abs(sub_vol64))
    if sub_v <= 1.0e-8 or tot_v <= 1.0e-8:
        return BuoyancyWrench(Vec3(), Vec3(), Float32(0.0), Float32(0.0), water_y)

    var sign_v = 1.0 if sub_vol64 >= 0.0 else -1.0
    var cob = Vec3(
        Float32((sub_cx64 * sign_v) / sub_v),
        Float32((sub_cy64 * sign_v) / sub_v),
        Float32((sub_cz64 * sign_v) / sub_v),
    )
    var frac = Float32(max(0.0, min(1.0, sub_v / tot_v)))
    var r_arm = cob - center
    var fy_b = Float64(fluid_density) * sub_v * Float64(gravity)

    var v_rel = lin_vel + ang_vel.cross(r_arm) - water_vel
    var spd = Float64(v_rel.length())
    var eff_area = max(0.01, sub_area64 * 0.25)
    var dk = 0.5 * Float64(fluid_density) * Float64(cd) * eff_area * spd
    var fx = -Float64(v_rel.x) * dk
    var fy = fy_b - Float64(v_rel.y) * dk
    var fz = -Float64(v_rel.z) * dk
    var tx = Float64(r_arm.y) * fz - Float64(r_arm.z) * fy
    var ty = Float64(r_arm.z) * fx - Float64(r_arm.x) * fz
    var tz = Float64(r_arm.x) * fy - Float64(r_arm.y) * fx
    var ang_k = Float64(fluid_density) * sub_v * 0.45
    tx -= Float64(ang_vel.x) * ang_k
    ty -= Float64(ang_vel.y) * ang_k
    tz -= Float64(ang_vel.z) * ang_k

    return BuoyancyWrench(
        _clamp_vec3_f64(fx, fy, fz),
        _clamp_vec3_f64(tx, ty, tz),
        Float32(sub_v),
        frac,
        water_y,
    )


def eval_polyhedron_buoyancy_shallow_water(
    hull: ConvexHull,
    center: Vec3,
    rot: Quat,
    lin_vel: Vec3,
    ang_vel: Vec3,
    grid: ShallowWaterGrid,
    fluid_density: Float32 = RHO_SEAWATER_SI,
    gravity: Float32 = 9.81,
    cd: Float32 = 0.85,
) -> BuoyancyWrench:
    """Couples exact polyhedral buoyancy clipping with a live 2D `ShallowWaterGrid` surface & flow."""
    var sample = grid.sample_surface(center.x, center.z)
    return eval_polyhedron_buoyancy_drag(
        hull, center, rot, lin_vel, ang_vel, sample[0], sample[2], fluid_density, gravity, cd
    )
