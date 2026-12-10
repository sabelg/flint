"""GPU Wind-Field Mirror Staging Buffer (`flint.physics.wind_mirror`, package 2.12).

Matches `src/flint/render/gpu_layout.mojo` lines 209-217 bit-for-bit:
  - Grid dimensions: `16 x 8 x 16` (`WIND_MIRROR_X x WIND_MIRROR_Y x WIND_MIRROR_Z`)
  - Cell spacing: `4.0 m` (`WIND_MIRROR_CELL_METERS`) from `origin` (cell `(0, 0, 0)` centre)
  - Memory layout: `x` fastest, then `z`, then `y` (`cell_idx = (iy * Z + iz) * X + ix`)
  - Cell format: 4 signed `Int16` little-endian values (`8 bytes`):
    `vx, vy, vz` in `1/256 m/s` (`Q8.8`, exact `>> 8` from `WindField`'s `Q16.16`) and
    `speed = |v|` in `1/256 m/s`.
  - Total staging buffer size: `16 * 8 * 16 * 8 = 16384 bytes` (`WIND_MIRROR_BYTES`).
  - Trilinear CPU/shader-parity sampling via `sample_trilinear(world_pos)`.
"""
from std.collections import List
from std.math import floor, max, min, sqrt

from flint.core.math import Vec3
from flint.physics.wind import FxVec, WindField, isqrt, to_fx

comptime WIND_MIRROR_X: Int = 16
comptime WIND_MIRROR_Y: Int = 8
comptime WIND_MIRROR_Z: Int = 16
comptime WIND_MIRROR_CELLS: Int = WIND_MIRROR_X * WIND_MIRROR_Y * WIND_MIRROR_Z
comptime WIND_MIRROR_CELL_BYTES: Int = 8
comptime WIND_MIRROR_BYTES: Int = WIND_MIRROR_CELLS * WIND_MIRROR_CELL_BYTES  # 16384 B
comptime WIND_MIRROR_CELL_METERS: Float32 = 4.0
comptime _Q8_SCALE: Float32 = 256.0
comptime _INV_Q8_SCALE: Float32 = 1.0 / 256.0


@always_inline
def _clamp_i16(v: Int64) -> Int16:
    if v > 32767:
        return Int16(32767)
    if v < -32768:
        return Int16(-32768)
    return Int16(v)


@always_inline
def wind_mirror_cell_index(ix: Int, iy: Int, iz: Int) -> Int:
    """Layout matching `gpu_layout.mojo`: x fastest, then z, then y."""
    var cx = max(0, min(WIND_MIRROR_X - 1, ix))
    var cy = max(0, min(WIND_MIRROR_Y - 1, iy))
    var cz = max(0, min(WIND_MIRROR_Z - 1, iz))
    return (cy * WIND_MIRROR_Z + cz) * WIND_MIRROR_X + cx


struct WindMirrorBuffer(Copyable, Movable):
    """16x8x16 GPU-ready wind staging buffer mirroring `WindField` (sources, gusts & vorticles)
    so foliage shaders (`procedural.wind_deform`), cloth/ropes, `aero6dof`, and `aaa_water`
    sample one unified physical wind field."""
    var origin: Vec3          # World-space centre of cell (0, 0, 0)
    var cell_size: Float32    # 4.0 m default matching gpu_layout.mojo
    var tick: Int
    var cells_i16: List[Int16]   # length = WIND_MIRROR_CELLS * 4 (vx, vy, vz, speed in 1/256 m/s)
    var staging_bytes: List[UInt8]  # exact 16384-byte little-endian GPU upload staging buffer
    var max_speed_mps: Float32

    def __init__(out self, origin: Vec3 = Vec3(), cell_size: Float32 = WIND_MIRROR_CELL_METERS):
        self.origin = origin
        self.cell_size = max(Float32(0.25), cell_size)
        self.tick = 0
        self.cells_i16 = List[Int16](length=WIND_MIRROR_CELLS * 4, fill=Int16(0))
        self.staging_bytes = List[UInt8](length=WIND_MIRROR_BYTES, fill=UInt8(0))
        self.max_speed_mps = Float32(0.0)

    def bake_from_wind_field(mut self, field: WindField, origin: Vec3, tick: Int):
        """Evaluates `field` in exact Q16.16 fixed point at every `(ix, iy, iz)` cell centre
        and packs `(vx, vy, vz, speed)` into `cells_i16` and little-endian `staging_bytes`."""
        self.origin = origin
        self.tick = tick
        var ox = to_fx(origin.x)
        var oy = to_fx(origin.y)
        var oz = to_fx(origin.z)
        var step = to_fx(self.cell_size)
        var peak_q8: Int64 = 0

        for iy in range(WIND_MIRROR_Y):
            var py = oy + Int64(iy) * step
            for iz in range(WIND_MIRROR_Z):
                var pz = oz + Int64(iz) * step
                for ix in range(WIND_MIRROR_X):
                    var px = ox + Int64(ix) * step
                    var w = field.at(FxVec(px, py, pz), tick)
                    # Exact Q16.16 -> Q8.8 (1/256 m/s) shift
                    var vx_q8 = w.x >> 8
                    var vy_q8 = w.y >> 8
                    var vz_q8 = w.z >> 8
                    var mag2_q16 = vx_q8 * vx_q8 + vy_q8 * vy_q8 + vz_q8 * vz_q8
                    var spd_q8 = isqrt(mag2_q16) if mag2_q16 > 0 else Int64(0)
                    if spd_q8 > peak_q8:
                        peak_q8 = spd_q8

                    var qx = _clamp_i16(vx_q8)
                    var qy = _clamp_i16(vy_q8)
                    var qz = _clamp_i16(vz_q8)
                    var qs = _clamp_i16(spd_q8)

                    var cell = wind_mirror_cell_index(ix, iy, iz)
                    var i4 = cell * 4
                    self.cells_i16[i4] = qx
                    self.cells_i16[i4 + 1] = qy
                    self.cells_i16[i4 + 2] = qz
                    self.cells_i16[i4 + 3] = qs

                    # Pack 4 little-endian Int16 into 8 bytes matching Vulkan/WGSL SSBO layout
                    var b = cell * WIND_MIRROR_CELL_BYTES
                    var u0 = UInt16(qx); var u1 = UInt16(qy); var u2 = UInt16(qz); var u3 = UInt16(qs)
                    self.staging_bytes[b] = UInt8(u0 & 0xFF)
                    self.staging_bytes[b + 1] = UInt8((u0 >> 8) & 0xFF)
                    self.staging_bytes[b + 2] = UInt8(u1 & 0xFF)
                    self.staging_bytes[b + 3] = UInt8((u1 >> 8) & 0xFF)
                    self.staging_bytes[b + 4] = UInt8(u2 & 0xFF)
                    self.staging_bytes[b + 5] = UInt8((u2 >> 8) & 0xFF)
                    self.staging_bytes[b + 6] = UInt8(u3 & 0xFF)
                    self.staging_bytes[b + 7] = UInt8((u3 >> 8) & 0xFF)

        self.max_speed_mps = Float32(peak_q8) * _INV_Q8_SCALE

    def cell_velocity(self, ix: Int, iy: Int, iz: Int) -> Vec3:
        var i4 = wind_mirror_cell_index(ix, iy, iz) * 4
        return Vec3(
            Float32(self.cells_i16[i4]) * _INV_Q8_SCALE,
            Float32(self.cells_i16[i4 + 1]) * _INV_Q8_SCALE,
            Float32(self.cells_i16[i4 + 2]) * _INV_Q8_SCALE,
        )

    def cell_speed(self, ix: Int, iy: Int, iz: Int) -> Float32:
        var i4 = wind_mirror_cell_index(ix, iy, iz) * 4
        return Float32(self.cells_i16[i4 + 3]) * _INV_Q8_SCALE

    def sample_trilinear(self, world_pos: Vec3) -> Vec3:
        """Trilinearly samples the packed 16x8x16 GPU wind mirror buffer in world space,
        matching the GPU shader trilinear read specified in `gpu_layout.mojo`."""
        var inv_cs = Float32(1.0) / self.cell_size
        var fx = (world_pos.x - self.origin.x) * inv_cs
        var fy = (world_pos.y - self.origin.y) * inv_cs
        var fz = (world_pos.z - self.origin.z) * inv_cs

        var x0 = max(0, min(WIND_MIRROR_X - 1, Int(floor(fx))))
        var y0 = max(0, min(WIND_MIRROR_Y - 1, Int(floor(fy))))
        var z0 = max(0, min(WIND_MIRROR_Z - 1, Int(floor(fz))))
        var x1 = min(WIND_MIRROR_X - 1, x0 + 1)
        var y1 = min(WIND_MIRROR_Y - 1, y0 + 1)
        var z1 = min(WIND_MIRROR_Z - 1, z0 + 1)

        var tx = max(Float32(0.0), min(Float32(1.0), fx - Float32(x0)))
        var ty = max(Float32(0.0), min(Float32(1.0), fy - Float32(y0)))
        var tz = max(Float32(0.0), min(Float32(1.0), fz - Float32(z0)))

        var c000 = self.cell_velocity(x0, y0, z0)
        var c100 = self.cell_velocity(x1, y0, z0)
        var c010 = self.cell_velocity(x0, y1, z0)
        var c110 = self.cell_velocity(x1, y1, z0)
        var c001 = self.cell_velocity(x0, y0, z1)
        var c101 = self.cell_velocity(x1, y0, z1)
        var c011 = self.cell_velocity(x0, y1, z1)
        var c111 = self.cell_velocity(x1, y1, z1)

        var omx = Float32(1.0) - tx
        var omy = Float32(1.0) - ty
        var omz = Float32(1.0) - tz
        var c00 = c000 * omx + c100 * tx
        var c10 = c010 * omx + c110 * tx
        var c01 = c001 * omx + c101 * tx
        var c11 = c011 * omx + c111 * tx
        var c0 = c00 * omy + c10 * ty
        var c1 = c01 * omy + c11 * ty
        return c0 * omz + c1 * tz

    def byte_size(self) -> Int:
        return len(self.staging_bytes)
