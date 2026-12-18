"""Flint Nature Villa 13 — 100% Pure Mojo 1.2 Freestanding WASM32 ArchViz Engine.

Compiles to freestanding `wasm32-unknown-unknown` (`nature_villa.wasm`) with zero heap
allocations at `-O3 --fp-mode contract=off --Werror`:
  - Complete 3-story contemporary brick-and-timber villa ("Nature Villa 13"):
      * Terracotta red-brick masonry with true semicircular arched double-height window bay
      * Sweeping concave curved vertical brick fin projecting across floors 1-2
      * White architectural stucco volumes, dark structural steel beams & window grilles
      * Warm timber soffits with recessed downlights & rooftop timber privacy slat pavilion
      * Fully walkable & furnished Ground Floor (living room, stone accent wall, sofa, rug,
        coffee tables, curtains, dining courtyard), First Floor (master suite, arch study,
        glass balcony), and Roof Terrace (cantilevered pavilion & planters)
      * Street compound wall with arched pedestrian niche, 3D "13" numerals, flanking
        organic street trees, courtyard shrubs, and cascading balcony vine curtains
  - Procedural 256x256 exact-periodic PBR Albedo + Normal + ORM texture synthesizer
    (Terracotta Brick, Teak Timber, Troweled Stucco, Rough-Cut Stone, Asphalt, Foliage)
  - Smooth WASD/drag/pointer-lock walkthrough + 12-room guided spline "Walk to" navigation
  - 28 real-time clustered warm Dusk/interior/soffit point lights & WebGPU camera projection
"""

from std.math import abs, atan2, cos, exp, floor, max, min, pow, sin, sqrt, tan
from std.sys import size_of

comptime PI: Float32 = 3.14159265
comptime TWO_PI: Float32 = 6.28318531

# Mesh & texture staging capacities (freestanding zero-heap linear memory)
comptime STATIC_MAX_VERTS: Int = 56000
comptime STATIC_MAX_INDICES: Int = 88000
comptime TEX_DIM: Int = 256
comptime TEX_BYTES: Int = TEX_DIM * TEX_DIM * 4  # 262,144 B per generated RGBA8 texture
comptime MAX_LIGHTS: Int = 28
comptime WAYPOINT_COUNT: Int = 12

# Semantic Architectural Mesh IDs (0..12)
comptime MESH_BRICK: Int32 = 0
comptime MESH_STUCCO: Int32 = 1
comptime MESH_TIMBER: Int32 = 2
comptime MESH_STEEL: Int32 = 3
comptime MESH_STONE: Int32 = 4
comptime MESH_STREET: Int32 = 5
comptime MESH_FABRIC: Int32 = 6
comptime MESH_GLASS: Int32 = 7
comptime MESH_BARK: Int32 = 8
comptime MESH_FOLIAGE_DARK: Int32 = 9
comptime MESH_FOLIAGE_BRIGHT: Int32 = 10
comptime MESH_EMISSIVE: Int32 = 11
comptime MESH_DECOR: Int32 = 12

# Procedural PBR Texture IDs (mat_idx * 3 + channel: 0=Albedo, 1=Normal, 2=ORM)
# mat_idx: 0=Brick, 1=Timber, 2=Stucco, 3=Stone, 4=Asphalt, 5=Foliage


@always_inline
def _clamp(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@always_inline
def _lerp(a: Float32, b: Float32, t: Float32) -> Float32:
    return a + (b - a) * t


@always_inline
def _smoothstep(e0: Float32, e1: Float32, x: Float32) -> Float32:
    var t = _clamp((x - e0) / max(Float32(1e-5), e1 - e0), 0.0, 1.0)
    return t * t * (Float32(3.0) - Float32(2.0) * t)


@always_inline
def _u8(v: Float32) -> UInt8:
    var s = v * Float32(255.0)
    if s <= 0.0:
        return UInt8(0)
    if s >= 255.0:
        return UInt8(255)
    return UInt8(Int(s + 0.5))


@always_inline
def _hash2(ix: Int, iy: Int, seed: UInt32) -> Float32:
    var h = (UInt32(ix & 0xFFFF) * UInt32(374761393)) ^ (UInt32(iy & 0xFFFF) * UInt32(668265263)) ^ seed
    h = (h ^ (h >> UInt32(13))) * UInt32(1274126177)
    h = h ^ (h >> UInt32(16))
    return Float32(h & UInt32(0x00FFFFFF)) * Float32(1.0 / 16777216.0)


@always_inline
def _tile_noise(u: Float32, v: Float32, period: Int, seed: UInt32) -> Float32:
    var px = u * Float32(period)
    var py = v * Float32(period)
    var fx = floor(px)
    var fy = floor(py)
    var tx = px - fx
    var ty = py - fy
    var ux = tx * tx * (Float32(3.0) - Float32(2.0) * tx)
    var uy = ty * ty * (Float32(3.0) - Float32(2.0) * ty)
    var x0 = (Int(fx) % period + period) % period
    var y0 = (Int(fy) % period + period) % period
    var x1 = (x0 + 1) % period
    var y1 = (y0 + 1) % period
    var n00 = _hash2(x0, y0, seed)
    var n10 = _hash2(x1, y0, seed)
    var n01 = _hash2(x0, y1, seed)
    var n11 = _hash2(x1, y1, seed)
    var nx0 = n00 + (n10 - n00) * ux
    var nx1 = n01 + (n11 - n01) * ux
    return nx0 + (nx1 - nx0) * uy


@always_inline
def _fbm_tile(u: Float32, v: Float32, base_p: Int, seed: UInt32) -> Float32:
    var a = _tile_noise(u, v, base_p, seed) * Float32(0.54)
    var b = _tile_noise(u, v, base_p * 2, seed + UInt32(17)) * Float32(0.28)
    var c = _tile_noise(u, v, base_p * 4, seed + UInt32(43)) * Float32(0.18)
    return a + b + c


@always_inline
def _rng_next(mut s: UInt32) -> Float32:
    s = s + UInt32(0x6D2B79F5)
    var t = (s ^ (s >> UInt32(15))) * (UInt32(1) | s)
    t = (t + ((t ^ (t >> UInt32(7))) * (UInt32(61) | t))) ^ t
    var u = t ^ (t >> UInt32(14))
    return Float32(u >> UInt32(8)) * Float32(1.0 / 16777216.0)


@fieldwise_init
struct V3(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var z: Float32

    @always_inline
    def __add__(self, o: V3) -> V3:
        return V3(self.x + o.x, self.y + o.y, self.z + o.z)

    @always_inline
    def __sub__(self, o: V3) -> V3:
        return V3(self.x - o.x, self.y - o.y, self.z - o.z)

    @always_inline
    def __mul__(self, s: Float32) -> V3:
        return V3(self.x * s, self.y * s, self.z * s)

    @always_inline
    def length(self) -> Float32:
        return sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    @always_inline
    def normalized(self) -> V3:
        var l = self.length()
        if l < Float32(1e-6):
            return V3(0.0, 1.0, 0.0)
        var inv = Float32(1.0) / l
        return V3(self.x * inv, self.y * inv, self.z * inv)


@always_inline
def _cross(a: V3, b: V3) -> V3:
    return V3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )


@fieldwise_init
struct Waypoint(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var z: Float32
    var yaw: Float32
    var pitch: Float32
    var floor_id: Int32  # 0=Outside, 1=Ground, 2=First, 3=Terrace

    def __init__(out self):
        self.x = 0.0; self.y = 1.65; self.z = 16.0
        self.yaw = 0.0; self.pitch = 0.0; self.floor_id = 0


struct NatureVillaState(Copyable, Movable):
    """Complete zero-allocation WASM linear-memory state for Flint Nature Villa 13."""

    var time: Float32
    var dusk_mix: Float32       # Smooth 0.0 (Daylight) -> 1.0 (Dusk)
    var dusk_target: Float32
    var style_id: Int32         # 0=Atelier, 1=Honey Oak, 2=Mineral, 3=Sienna
    var active_floor: Int32     # 0=Outside, 1=Ground, 2=First, 3=Terrace
    var active_room: Int32      # 0..11

    # Free-walk + guided spline camera state
    var cam_x: Float32
    var cam_y: Float32
    var cam_z: Float32
    var cam_yaw: Float32
    var cam_pitch: Float32
    var cam_fov: Float32
    var walk_active: Int32
    var walk_t: Float32
    var walk_dur: Float32
    var walk_sx: Float32; var walk_sy: Float32; var walk_sz: Float32
    var walk_syaw: Float32; var walk_spitch: Float32
    var walk_ex: Float32; var walk_ey: Float32; var walk_ez: Float32
    var walk_eyaw: Float32; var walk_epitch: Float32

    var waypoints: Array[Waypoint, WAYPOINT_COUNT]

    # Reusable static mesh staging buffers (populated sequentially for mesh_id = 0..12)
    var static_vert_count: Int32
    var static_idx_count: Int32
    var static_pos: Array[Float32, STATIC_MAX_VERTS * 3]
    var static_norm: Array[Float32, STATIC_MAX_VERTS * 3]
    var static_uv: Array[Float32, STATIC_MAX_VERTS * 2]
    var static_uv1: Array[Float32, STATIC_MAX_VERTS * 2]
    var static_idx: Array[UInt32, STATIC_MAX_INDICES]

    # Reusable 256x256 RGBA8 procedural PBR texture staging buffer
    var tex_rgba: Array[UInt8, TEX_BYTES]

    # Per-frame GPU outputs (camera matrix, 28 clustered dusk lights, HUD state)
    var camera_buf: Array[Float32, 32]
    var lights: Array[Float32, MAX_LIGHTS * 16]
    var hud_state: Array[Float32, 16]

    # ------------------------------------------------------------------
    # Geometry Builder Primitives (True Metric UV Mapping!)
    # ------------------------------------------------------------------
    def _reset_mesh(mut self):
        self.static_vert_count = 0
        self.static_idx_count = 0

    def _add_quad_uv(
        mut self,
        a: V3, b: V3, c: V3, d: V3,
        ua0: Float32, va0: Float32,
        ub0: Float32, vb0: Float32,
        uc0: Float32, vc0: Float32,
        ud0: Float32, vd0: Float32,
        nx: Float32 = 0.0, ny: Float32 = 0.0, nz: Float32 = 0.0,
    ):
        var base = Int(self.static_vert_count)
        var ic = Int(self.static_idx_count)
        if base + 4 > STATIC_MAX_VERTS or ic + 6 > STATIC_MAX_INDICES:
            return
        var n = V3(nx, ny, nz)
        if nx == 0.0 and ny == 0.0 and nz == 0.0:
            n = _cross(b - a, c - a).normalized()
        var p0 = base * 3
        self.static_pos[p0] = a.x; self.static_pos[p0 + 1] = a.y; self.static_pos[p0 + 2] = a.z
        self.static_pos[p0 + 3] = b.x; self.static_pos[p0 + 4] = b.y; self.static_pos[p0 + 5] = b.z
        self.static_pos[p0 + 6] = c.x; self.static_pos[p0 + 7] = c.y; self.static_pos[p0 + 8] = c.z
        self.static_pos[p0 + 9] = d.x; self.static_pos[p0 + 10] = d.y; self.static_pos[p0 + 11] = d.z
        for k in range(4):
            var nk = p0 + k * 3
            self.static_norm[nk] = n.x; self.static_norm[nk + 1] = n.y; self.static_norm[nk + 2] = n.z
        var u0 = base * 2
        self.static_uv[u0] = ua0; self.static_uv[u0 + 1] = va0
        self.static_uv[u0 + 2] = ub0; self.static_uv[u0 + 3] = vb0
        self.static_uv[u0 + 4] = uc0; self.static_uv[u0 + 5] = vc0
        self.static_uv[u0 + 6] = ud0; self.static_uv[u0 + 7] = vd0
        # Architectural UV1 lightmap coordinates (X exposure/interior depth, Y height + soffit cavity bias)
        var ny_bias = Float32(-0.08) if n.y < Float32(-0.4) else (Float32(0.05) if n.y > Float32(0.4) else Float32(0.0))
        self.static_uv1[u0]     = _clamp((a.x + Float32(11.0)) * Float32(1.0 / 22.0), 0.02, 0.98)
        self.static_uv1[u0 + 1] = _clamp(a.y * Float32(1.0 / 11.5) + ny_bias, 0.02, 0.98)
        self.static_uv1[u0 + 2] = _clamp((b.x + Float32(11.0)) * Float32(1.0 / 22.0), 0.02, 0.98)
        self.static_uv1[u0 + 3] = _clamp(b.y * Float32(1.0 / 11.5) + ny_bias, 0.02, 0.98)
        self.static_uv1[u0 + 4] = _clamp((c.x + Float32(11.0)) * Float32(1.0 / 22.0), 0.02, 0.98)
        self.static_uv1[u0 + 5] = _clamp(c.y * Float32(1.0 / 11.5) + ny_bias, 0.02, 0.98)
        self.static_uv1[u0 + 6] = _clamp((d.x + Float32(11.0)) * Float32(1.0 / 22.0), 0.02, 0.98)
        self.static_uv1[u0 + 7] = _clamp(d.y * Float32(1.0 / 11.5) + ny_bias, 0.02, 0.98)
        self.static_idx[ic] = UInt32(base); self.static_idx[ic + 1] = UInt32(base + 1); self.static_idx[ic + 2] = UInt32(base + 2)
        self.static_idx[ic + 3] = UInt32(base); self.static_idx[ic + 4] = UInt32(base + 2); self.static_idx[ic + 5] = UInt32(base + 3)
        self.static_vert_count = Int32(base + 4)
        self.static_idx_count = Int32(ic + 6)

    def _add_box_tiled(mut self, cx: Float32, cy: Float32, cz: Float32, sx: Float32, sy: Float32, sz: Float32, tile: Float32 = 1.6):
        """Adds an outward CCW box with true world-metric UV tiling (`tile` meters per repeat)."""
        var hx = sx * 0.5; var hy = sy * 0.5; var hz = sz * 0.5
        var x0 = cx - hx; var x1 = cx + hx
        var y0 = cy - hy; var y1 = cy + hy
        var z0 = cz - hz; var z1 = cz + hz
        var inv = Float32(1.0) / max(Float32(0.1), tile)
        var ux = sx * inv; var uy = sy * inv; var uz = sz * inv
        # +Z
        self._add_quad_uv(V3(x0, y0, z1), V3(x1, y0, z1), V3(x1, y1, z1), V3(x0, y1, z1), 0.0, 0.0, ux, 0.0, ux, uy, 0.0, uy, 0.0, 0.0, 1.0)
        # -Z
        self._add_quad_uv(V3(x1, y0, z0), V3(x0, y0, z0), V3(x0, y1, z0), V3(x1, y1, z0), 0.0, 0.0, ux, 0.0, ux, uy, 0.0, uy, 0.0, 0.0, -1.0)
        # +X
        self._add_quad_uv(V3(x1, y0, z1), V3(x1, y0, z0), V3(x1, y1, z0), V3(x1, y1, z1), 0.0, 0.0, uz, 0.0, uz, uy, 0.0, uy, 1.0, 0.0, 0.0)
        # -X
        self._add_quad_uv(V3(x0, y0, z0), V3(x0, y0, z1), V3(x0, y1, z1), V3(x0, y1, z0), 0.0, 0.0, uz, 0.0, uz, uy, 0.0, uy, -1.0, 0.0, 0.0)
        # +Y
        self._add_quad_uv(V3(x0, y1, z1), V3(x1, y1, z1), V3(x1, y1, z0), V3(x0, y1, z0), 0.0, 0.0, ux, 0.0, ux, uz, 0.0, uz, 0.0, 1.0, 0.0)
        # -Y
        self._add_quad_uv(V3(x0, y0, z0), V3(x1, y0, z0), V3(x1, y0, z1), V3(x0, y0, z1), 0.0, 0.0, ux, 0.0, ux, uz, 0.0, uz, 0.0, -1.0, 0.0)

    def _add_cylinder(mut self, p0: V3, p1: V3, r0: Float32, r1: Float32, segs: Int):
        var d = p1 - p0
        var len = d.length()
        if len < Float32(1e-4):
            return
        var f = d * (Float32(1.0) / len)
        var ref_v = V3(0.0, 1.0, 0.0) if abs(f.y) < Float32(0.9) else V3(1.0, 0.0, 0.0)
        var right = _cross(f, ref_v).normalized()
        var up = _cross(right, f)
        for i in range(segs):
            var a0 = Float32(i) / Float32(segs) * TWO_PI
            var a1 = Float32(i + 1) / Float32(segs) * TWO_PI
            var n0 = right * cos(a0) + up * sin(a0)
            var n1 = right * cos(a1) + up * sin(a1)
            var v00 = p0 + n0 * r0
            var v01 = p0 + n1 * r0
            var v11 = p1 + n1 * r1
            var v10 = p1 + n0 * r1
            self._add_quad_uv(v00, v01, v11, v10, Float32(i) / Float32(segs), 0.0, Float32(i + 1) / Float32(segs), 0.0, Float32(i + 1) / Float32(segs), len * 0.5, Float32(i) / Float32(segs), len * 0.5)

    def _add_icosphere_blob(mut self, cx: Float32, cy: Float32, cz: Float32, rx: Float32, ry: Float32, rz: Float32, stacks: Int, slices: Int, seed: UInt32):
        """Organic displaced foliage cluster blob with smooth outward normals."""
        var base = Int(self.static_vert_count)
        var need_v = (stacks + 1) * (slices + 1)
        var need_i = stacks * slices * 6
        if base + need_v > STATIC_MAX_VERTS or Int(self.static_idx_count) + need_i > STATIC_MAX_INDICES:
            return
        var vi = base
        for i in range(stacks + 1):
            var v = Float32(i) / Float32(stacks)
            var phi = v * PI
            var sp = sin(phi); var cp = cos(phi)
            for j in range(slices + 1):
                var u = Float32(j) / Float32(slices)
                var th = u * TWO_PI
                var nx = sp * cos(th); var ny = cp; var nz = sp * sin(th)
                var bump = Float32(0.84) + Float32(0.30) * sin(th * 3.0 + Float32(seed & 15)) * cos(phi * 2.0 + Float32((seed >> 4) & 7))
                var p3 = vi * 3
                self.static_pos[p3] = cx + nx * rx * bump
                self.static_pos[p3 + 1] = cy + ny * ry * bump
                self.static_pos[p3 + 2] = cz + nz * rz * bump
                self.static_norm[p3] = nx; self.static_norm[p3 + 1] = ny; self.static_norm[p3 + 2] = nz
                self.static_uv[vi * 2] = u * 2.0; self.static_uv[vi * 2 + 1] = v * 2.0
                self.static_uv1[vi * 2] = _clamp((self.static_pos[p3] + Float32(11.0)) * Float32(1.0 / 22.0), 0.02, 0.98)
                self.static_uv1[vi * 2 + 1] = _clamp(self.static_pos[p3 + 1] * Float32(1.0 / 11.5), 0.02, 0.98)
                vi += 1
        var row = slices + 1
        var ic = Int(self.static_idx_count)
        for i in range(stacks):
            for j in range(slices):
                var a = base + i * row + j
                var b = a + row
                var c = b + 1
                var d = a + 1
                self.static_idx[ic] = UInt32(a); self.static_idx[ic + 1] = UInt32(d); self.static_idx[ic + 2] = UInt32(c)
                self.static_idx[ic + 3] = UInt32(a); self.static_idx[ic + 4] = UInt32(c); self.static_idx[ic + 5] = UInt32(b)
                ic += 6
        self.static_vert_count = Int32(vi)
        self.static_idx_count = Int32(ic)

    def _add_curved_brick_fin(mut self, tile: Float32):
        """Signature Nature Villa 13 sweeping concave curved vertical red-brick fin (right front!)."""
        var segs = 18
        var y0 = Float32(3.15)
        var y1 = Float32(9.15)
        var h = y1 - y0
        var thick = Float32(0.46)
        var inv = Float32(1.0) / tile
        var uy = h * inv
        # Smooth concave sweep from x=2.65, z=4.55 curving forward & right to x=4.65, z=5.85!
        for i in range(segs):
            var t0 = Float32(i) / Float32(segs)
            var t1 = Float32(i + 1) / Float32(segs)
            var a0 = t0 * (PI * 0.56)
            var a1 = t1 * (PI * 0.56)
            # Sweeping curved arc centered at (x=4.95, z=3.75), radius=2.35
            var cx = Float32(5.10); var cz = Float32(3.55); var rad = Float32(2.35)
            var fx0 = cx - cos(a0) * rad; var fz0 = cz + sin(a0) * rad
            var fx1 = cx - cos(a1) * rad; var fz1 = cz + sin(a1) * rad
            var bx0 = cx - cos(a0) * (rad - thick); var bz0 = cz + sin(a0) * (rad - thick)
            var bx1 = cx - cos(a1) * (rad - thick); var bz1 = cz + sin(a1) * (rad - thick)
            var u0 = t0 * 3.8 * inv; var u1 = t1 * 3.8 * inv
            # Outer curved brick facade face
            self._add_quad_uv(V3(fx0, y0, fz0), V3(fx1, y0, fz1), V3(fx1, y1, fz1), V3(fx0, y1, fz0), u0, 0.0, u1, 0.0, u1, uy, u0, uy)
            # Inner curved brick face
            self._add_quad_uv(V3(bx1, y0, bz1), V3(bx0, y0, bz0), V3(bx0, y1, bz0), V3(bx1, y1, bz1), u0, 0.0, u1, 0.0, u1, uy, u0, uy)
            # Top & bottom caps
            self._add_quad_uv(V3(fx0, y1, fz0), V3(fx1, y1, fz1), V3(bx1, y1, bz1), V3(bx0, y1, bz0), u0, 0.0, u1, 0.0, u1, 0.3, u0, 0.3, 0.0, 1.0, 0.0)
            self._add_quad_uv(V3(bx0, y0, bz0), V3(bx1, y0, bz1), V3(fx1, y0, fz1), V3(fx0, y0, fz0), u0, 0.0, u1, 0.0, u1, 0.3, u0, 0.3, 0.0, -1.0, 0.0)
            # End caps
            if i == 0:
                self._add_quad_uv(V3(bx0, y0, bz0), V3(fx0, y0, fz0), V3(fx0, y1, fz0), V3(bx0, y1, bz0), 0.0, 0.0, 0.3, 0.0, 0.3, uy, 0.0, uy)
            if i == segs - 1:
                self._add_quad_uv(V3(fx1, y0, fz1), V3(bx1, y0, bz1), V3(bx1, y1, bz1), V3(fx1, y1, fz1), 0.0, 0.0, 0.3, 0.0, 0.3, uy, 0.0, uy)

    def _add_brick_arch_facade(mut self, tile: Float32):
        """Signature Nature Villa 13 double-height semicircular brick arch facade (left front!)."""
        # Arch bay spans x in [-4.9, -0.3] (center cx=-2.6, outer width=4.6), y in [3.15, 7.65], z in [4.35, 5.05]
        var cx = Float32(-2.60)
        var arch_cy = Float32(5.10)
        var arch_r = Float32(1.72)
        var y_bot = Float32(3.15)
        var y_top = Float32(7.75)
        var x_left = Float32(-4.95)
        var x_right = Float32(-0.25)
        var z_f = Float32(5.05)
        var z_b = Float32(4.35)
        var inv = Float32(1.0) / tile

        # Left & right vertical brick piers flanking the arch below springline
        self._add_box_tiled((x_left + (cx - arch_r)) * 0.5, (y_bot + arch_cy) * 0.5, (z_f + z_b) * 0.5, (cx - arch_r) - x_left, arch_cy - y_bot, z_f - z_b, tile)
        self._add_box_tiled(((cx + arch_r) + x_right) * 0.5, (y_bot + arch_cy) * 0.5, (z_f + z_b) * 0.5, x_right - (cx + arch_r), arch_cy - y_bot, z_f - z_b, tile)

        # Semicircular spandrel wall above the arch (20 crisp arch segments!)
        var segs = 20
        for i in range(segs):
            var a0 = PI - Float32(i) / Float32(segs) * PI
            var a1 = PI - Float32(i + 1) / Float32(segs) * PI
            var ix0 = cx + cos(a0) * arch_r; var iy0 = arch_cy + sin(a0) * arch_r
            var ix1 = cx + cos(a1) * arch_r; var iy1 = arch_cy + sin(a1) * arch_r
            # Project outer boundary cleanly to rectangle [x_left..x_right, arch_cy..y_top]
            var ox0 = x_left + (Float32(i) / Float32(segs)) * (x_right - x_left)
            var ox1 = x_left + (Float32(i + 1) / Float32(segs)) * (x_right - x_left)
            # Front spandrel face
            self._add_quad_uv(V3(ix0, iy0, z_f), V3(ix1, iy1, z_f), V3(ox1, y_top, z_f), V3(ox0, y_top, z_f),
                (ix0 - x_left) * inv, (iy0 - y_bot) * inv, (ix1 - x_left) * inv, (iy1 - y_bot) * inv,
                (ox1 - x_left) * inv, (y_top - y_bot) * inv, (ox0 - x_left) * inv, (y_top - y_bot) * inv, 0.0, 0.0, 1.0)
            # Back spandrel face
            self._add_quad_uv(V3(ix1, iy1, z_b), V3(ix0, iy0, z_b), V3(ox0, y_top, z_b), V3(ox1, y_top, z_b),
                (ix1 - x_left) * inv, (iy1 - y_bot) * inv, (ix0 - x_left) * inv, (iy0 - y_bot) * inv,
                (ox0 - x_left) * inv, (y_top - y_bot) * inv, (ox1 - x_left) * inv, (y_top - y_bot) * inv, 0.0, 0.0, -1.0)
            # Arch intrados (curved underside barrel reveal!)
            self._add_quad_uv(V3(ix0, iy0, z_b), V3(ix1, iy1, z_b), V3(ix1, iy1, z_f), V3(ix0, iy0, z_f),
                Float32(i) * 0.25, 0.0, Float32(i + 1) * 0.25, 0.0, Float32(i + 1) * 0.25, (z_f - z_b) * inv, Float32(i) * 0.25, (z_f - z_b) * inv)
            # Protruding radial brick voussoir arch ring on front facade!
            var vr = arch_r + Float32(0.24)
            var vx0 = cx + cos(a0) * vr; var vy0 = arch_cy + sin(a0) * vr
            var vx1 = cx + cos(a1) * vr; var vy1 = arch_cy + sin(a1) * vr
            var z_v = z_f + Float32(0.06)
            self._add_quad_uv(V3(ix0, iy0, z_v), V3(ix1, iy1, z_v), V3(vx1, vy1, z_v), V3(vx0, vy0, z_v),
                0.0, 0.0, 0.2, 0.0, 0.2, 0.2, 0.0, 0.2, 0.0, 0.0, 1.0)

        # Left/right/top edge returns of arch bay box
        self._add_box_tiled(x_left + 0.14, (arch_cy + y_top) * 0.5, (z_f + z_b) * 0.5, 0.28, y_top - arch_cy, z_f - z_b, tile)
        self._add_box_tiled(x_right - 0.14, (arch_cy + y_top) * 0.5, (z_f + z_b) * 0.5, 0.28, y_top - arch_cy, z_f - z_b, tile)
        self._add_box_tiled(cx, y_top - 0.14, (z_f + z_b) * 0.5, x_right - x_left, 0.28, z_f - z_b, tile)
        # Left return side wall of brick bay extending back along -Z
        self._add_box_tiled(x_left + 0.22, (y_bot + y_top) * 0.5, 2.4, 0.44, y_top - y_bot, 4.8, tile)

    def _add_leaf_card(
        mut self, cx: Float32, cy: Float32, cz: Float32,
        w: Float32, h: Float32, yaw: Float32, pitch: Float32,
        nx: Float32, ny: Float32, nz: Float32,
    ):
        """Emits a single 3D oriented botanical multi-leaf twig card quad (alpha-cutout)."""
        var cyw = cos(yaw); var syw = sin(yaw)
        var cp = cos(pitch); var sp = sin(pitch)
        var right = V3(cyw, 0.0, -syw) * (w * 0.5)
        var up = V3(syw * sp, cp, cyw * sp) * (h * 0.5)
        var ctr = V3(cx, cy, cz)
        var a = ctr - right - up
        var b = ctr + right - up
        var c = ctr + right + up
        var d = ctr - right + up
        self._add_quad_uv(a, b, c, d, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, nx, ny, nz)

    def _add_leaf_cluster(
        mut self, cx: Float32, cy: Float32, cz: Float32,
        rx: Float32, ry: Float32, rz: Float32,
        card_count: Int, card_size: Float32, seed: UInt32,
    ):
        """Emits a lush organic cloud of crisscrossed botanical leaf-card quads (casts dappled shadows!)."""
        var s = seed
        for _ in range(card_count):
            var u1 = _rng_next(s)
            var u2 = _rng_next(s)
            var u3 = _rng_next(s)
            var th = u1 * TWO_PI
            var cos_p = u2 * Float32(2.0) - Float32(1.0)
            var sin_p = sqrt(max(Float32(0.0), Float32(1.0) - cos_p * cos_p))
            var rad = Float32(0.32) + pow(u3, Float32(0.55)) * Float32(0.68)
            var dx = sin_p * cos(th) * rx * rad
            var dy = cos_p * ry * rad
            var dz = sin_p * sin(th) * rz * rad
            var px = cx + dx; var py = cy + dy; var pz = cz + dz
            # Outward crown normal biased gently upward for natural sky/sun foliage shading
            var nl = sqrt(dx * dx + dy * dy + dz * dz) + Float32(1e-4)
            var nx = (dx / nl) * Float32(0.72)
            var ny = _clamp((dy / nl) * Float32(0.65) + Float32(0.45), -0.4, 1.0)
            var nz = (dz / nl) * Float32(0.72)
            var nl2 = sqrt(nx * nx + ny * ny + nz * nz) + Float32(1e-4)
            nx = nx / nl2; ny = ny / nl2; nz = nz / nl2
            var yaw = _rng_next(s) * TWO_PI
            var pitch = (_rng_next(s) - Float32(0.5)) * Float32(1.35)
            var sz = card_size * (Float32(0.76) + _rng_next(s) * Float32(0.52))
            self._add_leaf_card(px, py, pz, sz, sz * Float32(1.08), yaw, pitch, nx, ny, nz)

    def _add_tree(mut self, bx: Float32, bz: Float32, scale: Float32, seed: UInt32, part: Int):
        """Sculpted street/courtyard tree: part=0 bark trunks/branches, 1 dark leaf-cards, 2 sunlit leaf-cards."""
        var s = seed
        var h = Float32(4.6) * scale
        var lean_x = (_rng_next(s) - 0.5) * 0.9 * scale
        var lean_z = (_rng_next(s) - 0.5) * 0.6 * scale
        var p_base = V3(bx, 0.0, bz)
        var p_mid = V3(bx + lean_x * 0.45, h * 0.52, bz + lean_z * 0.45)
        var p_top = V3(bx + lean_x, h, bz + lean_z)
        if part == 0:
            self._add_cylinder(p_base, p_mid, 0.24 * scale, 0.17 * scale, 8)
            self._add_cylinder(p_mid, p_top, 0.17 * scale, 0.10 * scale, 7)

        for bi in range(6):
            var ang = Float32(bi) / Float32(6.0) * TWO_PI + _rng_next(s) * 0.55
            var spread = (Float32(1.45) + _rng_next(s) * 1.45) * scale
            var lift = (Float32(0.85) + _rng_next(s) * 1.55) * scale
            var b_start = p_mid if (bi % 2) == 0 else p_top
            var b_end = V3(b_start.x + cos(ang) * spread, b_start.y + lift, b_start.z + sin(ang) * spread)
            if part == 0:
                self._add_cylinder(b_start, b_end, 0.095 * scale, 0.032 * scale, 6)
            elif part == 1:
                self._add_leaf_cluster(b_end.x, b_end.y, b_end.z, 1.32 * scale, 0.88 * scale, 1.28 * scale, 22, 0.96 * scale, seed + UInt32(bi * 13 + 7))
            else:
                self._add_leaf_cluster(b_end.x + 0.24 * scale, b_end.y + 0.44 * scale, b_end.z + 0.18 * scale, 1.12 * scale, 0.78 * scale, 1.10 * scale, 20, 0.88 * scale, seed + UInt32(bi * 29 + 5))

        # Lush layered botanical crown cluster
        if part == 1:
            self._add_leaf_cluster(p_top.x, p_top.y + 1.25 * scale, p_top.z, 1.65 * scale, 1.05 * scale, 1.55 * scale, 34, 1.04 * scale, seed + UInt32(99))
        elif part == 2:
            self._add_leaf_cluster(p_top.x - 0.25 * scale, p_top.y + 1.68 * scale, p_top.z + 0.22 * scale, 1.42 * scale, 0.92 * scale, 1.38 * scale, 30, 0.94 * scale, seed + UInt32(137))

    def _add_vine_curtain(mut self, x0: Float32, x1: Float32, y_top: Float32, z: Float32, count: Int, max_drop: Float32, seed: UInt32):
        """Cascading alpha-cutout botanical vine sprays draping from brick arch & balcony planters."""
        var s = seed
        for i in range(count):
            var t = Float32(i) / Float32(max(1, count - 1))
            var vx = _lerp(x0, x1, t) + (_rng_next(s) - 0.5) * 0.16
            var drop = max_drop * (Float32(0.42) + _rng_next(s) * 0.58)
            var vz = z + (_rng_next(s) - 0.5) * 0.12
            # Planter top botanical bush spray
            self._add_leaf_cluster(vx, y_top + 0.18, vz - 0.10, 0.30, 0.24, 0.26, 6, 0.44, seed + UInt32(i * 19 + 3))
            # Trailing crisscrossed leaf-card tendrils draping down the facade
            var beads = 5
            for b in range(beads):
                var bt = Float32(b + 1) / Float32(beads)
                var by = y_top - bt * drop
                var sway = sin(bt * 4.5 + Float32(i)) * 0.08
                var sz = Float32(0.42) * (Float32(1.08) - bt * 0.36)
                var y1 = (_rng_next(s) - Float32(0.5)) * Float32(0.85)
                var y2 = y1 + Float32(1.45)
                self._add_leaf_card(vx + sway, by, vz + 0.06, sz, sz * Float32(1.18), y1, Float32(0.18), 0.0, 0.25, 0.97)
                self._add_leaf_card(vx + sway, by, vz + 0.06, sz, sz * Float32(1.18), y2, Float32(-0.15), 0.25, 0.25, 0.93)

    # ------------------------------------------------------------------
    # Build Each Semantic Architectural Mesh (100% Pure Mojo!)
    # ------------------------------------------------------------------
    def build_static_mesh(mut self, mesh_id: Int32) -> Int32:
        self._reset_mesh()

        if mesh_id == MESH_BRICK:
            var tile = Float32(1.55)
            # 1. Left double-height brick arch facade bay
            self._add_brick_arch_facade(tile)
            # 2. Iconic right-side sweeping curved vertical brick fin!
            self._add_curved_brick_fin(tile)
            # 3. Street-level brick gate pier beside "13" compound wall
            self._add_box_tiled(-0.75, 1.15, 7.65, 1.55, 2.30, 0.46, tile)
            self._add_box_tiled(-4.95, 1.55, 5.20, 0.42, 3.10, 0.42, tile)
            # 4. Rooftop parapet planter brick wall
            self._add_box_tiled(0.25, 7.25, 4.25, 4.90, 0.82, 0.36, tile)

        elif mesh_id == MESH_STUCCO:
            var tile = Float32(2.4)
            # Main 3-story structural stucco volumes & interior room slabs/walls
            # Ground floor slab & ceiling
            self._add_box_tiled(0.0, 0.12, 0.0, 10.6, 0.24, 10.8, tile)
            self._add_box_tiled(0.0, 3.22, 0.0, 10.4, 0.26, 10.4, tile)
            # First floor ceiling / Roof terrace floor
            self._add_box_tiled(0.0, 6.72, 0.0, 10.2, 0.28, 10.2, tile)
            # Exterior back wall (z = -5.1) & right side wall (x = 5.05) & left rear wall (x = -5.05)
            self._add_box_tiled(0.0, 3.55, -5.10, 10.4, 6.90, 0.30, tile)
            self._add_box_tiled(5.05, 3.55, -0.40, 0.30, 6.90, 9.60, tile)
            self._add_box_tiled(-5.05, 3.55, -2.50, 0.30, 6.90, 5.40, tile)
            # Front recessed white stucco bays (center first floor & ground entry surround)
            self._add_box_tiled(0.95, 5.05, 3.85, 2.30, 3.40, 0.28, tile)
            self._add_box_tiled(3.95, 1.65, 3.95, 2.20, 3.10, 0.28, tile)
            self._add_box_tiled(0.25, 1.65, 4.25, 1.25, 3.10, 0.28, tile)
            # Left arch planter crisp white parapet box
            self._add_box_tiled(-2.60, 3.72, 4.72, 3.50, 1.15, 0.42, tile)
            # Interior architectural partition walls (living/dining divider & stairwell spine)
            self._add_box_tiled(1.85, 1.65, -1.65, 0.24, 3.05, 4.60, tile)
            self._add_box_tiled(1.85, 5.00, -1.65, 0.24, 3.25, 4.60, tile)
            # Street compound perimeter wall (left side with arched doorway niche!)
            self._add_box_tiled(-6.90, 1.05, 7.65, 5.20, 2.10, 0.34, tile)
            self._add_box_tiled(-2.65, 1.05, 7.65, 2.35, 2.10, 0.34, tile)
            self._add_box_tiled(-9.40, 1.05, 2.20, 0.32, 2.10, 11.2, tile)
            self._add_box_tiled(6.60, 1.05, 2.00, 0.30, 2.10, 11.4, tile)
            # Neighboring muted street architecture (authentic urban backdrop!)
            self._add_box_tiled(-13.8, 3.6, -2.5, 7.6, 7.2, 11.0, tile)
            self._add_box_tiled(13.8, 3.2, -4.0, 7.2, 6.4, 10.0, tile)
            # Roof terrace rear parapet wall
            self._add_box_tiled(0.0, 7.35, -4.95, 10.0, 1.10, 0.28, tile)
            self._add_box_tiled(-4.95, 7.35, 0.0, 0.28, 1.10, 10.0, tile)

        elif mesh_id == MESH_TIMBER:
            var tile = Float32(1.25)
            # Warm teak architectural soffits (cantilevered roof terrace + first-floor + entry overhang!)
            self._add_box_tiled(0.20, 9.72, 0.35, 9.8, 0.14, 9.8, tile)
            self._add_box_tiled(1.25, 6.56, 3.15, 5.8, 0.12, 3.6, tile)
            self._add_box_tiled(2.85, 3.06, 4.45, 4.4, 0.12, 2.2, tile)
            # Rooftop pavilion vertical timber privacy slat screen (signature feature!)
            for si in range(22):
                var sx = Float32(-1.60) + Float32(si) * 0.22
                self._add_box_tiled(sx, 8.35, 2.20, 0.075, 2.65, 0.12, tile)
            # Grand solid teak front entry door
            self._add_box_tiled(1.55, 1.45, 4.22, 1.05, 2.55, 0.10, tile)
            # Ground floor & First floor warm oak interior flooring
            self._add_box_tiled(-0.2, 0.26, -0.3, 9.8, 0.05, 9.4, tile)
            self._add_box_tiled(-0.2, 3.37, -0.3, 9.6, 0.05, 9.2, tile)
            self._add_box_tiled(0.0, 6.87, -0.2, 9.6, 0.05, 9.2, tile)
            # Interior floating timber stair treads (Ground -> First & First -> Terrace)
            for st in range(14):
                var sy = Float32(0.45) + Float32(st) * 0.22
                var sz = Float32(-1.20) - Float32(st) * 0.26
                self._add_box_tiled(3.25, sy, sz, 1.25, 0.07, 0.28, tile)
                self._add_box_tiled(3.25, sy + 3.28, sz, 1.25, 0.07, 0.28, tile)
            # Living Room low timber platform sectional sofa base + dual coffee tables
            self._add_box_tiled(-2.35, 0.42, 0.45, 3.20, 0.28, 1.05, tile)
            self._add_box_tiled(-3.45, 0.42, 1.75, 1.05, 0.28, 1.85, tile)
            self._add_box_tiled(-1.55, 0.46, 2.15, 1.35, 0.08, 0.85, tile)
            self._add_box_tiled(-0.35, 0.42, 2.45, 0.72, 0.08, 0.72, tile)
            # Dining table & benches (Ground rear)
            self._add_box_tiled(-1.60, 0.98, -2.85, 2.25, 0.08, 1.05, tile)
            self._add_box_tiled(-2.50, 0.62, -2.85, 0.10, 0.72, 0.85, tile)
            self._add_box_tiled(-0.70, 0.62, -2.85, 0.10, 0.72, 0.85, tile)
            # First floor Master platform bed + Arch study desk
            self._add_box_tiled(-1.85, 3.60, -2.45, 2.30, 0.34, 2.20, tile)
            self._add_box_tiled(-2.60, 4.12, 2.75, 2.10, 0.08, 0.82, tile)
            # Rooftop built-in teak lounge bench & low table
            self._add_box_tiled(-2.20, 7.12, -1.80, 3.20, 0.42, 0.95, tile)
            self._add_box_tiled(-2.20, 7.22, -0.35, 1.50, 0.08, 0.85, tile)

        elif mesh_id == MESH_STEEL:
            var tile = Float32(1.0)
            # Structural charcoal steel fascia beams between every floor + cantilevered roof edge!
            self._add_box_tiled(0.0, 3.24, 4.92, 10.5, 0.28, 0.32, tile)
            self._add_box_tiled(0.2, 6.72, 4.42, 9.8, 0.28, 0.32, tile)
            self._add_box_tiled(0.20, 9.88, 0.35, 10.1, 0.26, 10.1, tile)
            # Rooftop pavilion slender steel support columns
            self._add_box_tiled(-4.15, 8.30, 4.25, 0.18, 3.10, 0.18, tile)
            self._add_box_tiled(4.25, 8.30, 4.25, 0.18, 3.10, 0.18, tile)
            self._add_box_tiled(-4.15, 8.30, -3.95, 0.18, 3.10, 0.18, tile)
            self._add_box_tiled(4.25, 8.30, -3.95, 0.18, 3.10, 0.18, tile)
            # Ground-floor signature vertical black steel window security grilles!
            for gi in range(18):
                var gx = Float32(-4.45) + Float32(gi) * 0.23
                self._add_box_tiled(gx, 2.02, 4.78, 0.035, 2.15, 0.04, tile)
            self._add_box_tiled(-2.50, 3.05, 4.78, 4.10, 0.06, 0.07, tile)
            self._add_box_tiled(-2.50, 0.98, 4.78, 4.10, 0.06, 0.07, tile)
            # Double-height arched window slender black mullions
            self._add_box_tiled(-2.60, 5.35, 4.58, 0.055, 2.95, 0.06, tile)
            self._add_box_tiled(-3.45, 5.15, 4.58, 0.045, 2.40, 0.06, tile)
            self._add_box_tiled(-1.75, 5.15, 4.58, 0.045, 2.40, 0.06, tile)
            self._add_box_tiled(-2.60, 5.10, 4.58, 3.45, 0.05, 0.06, tile)
            # First floor balcony glass balustrade top handrail & posts
            self._add_box_tiled(1.15, 4.48, 4.46, 3.10, 0.05, 0.06, tile)
            self._add_box_tiled(-0.35, 3.92, 4.46, 0.05, 1.15, 0.05, tile)
            self._add_box_tiled(2.65, 3.92, 4.46, 0.05, 1.15, 0.05, tile)
            # Courtyard sliding glass door frames
            self._add_box_tiled(2.15, 1.70, 4.10, 0.06, 2.85, 0.08, tile)
            self._add_box_tiled(3.85, 1.70, 4.10, 0.06, 2.85, 0.08, tile)
            # Iconic 3D street number "13" on the compound wall!
            # Numeral "1"
            self._add_box_tiled(-2.22, 1.48, 7.86, 0.07, 0.42, 0.05, tile)
            # Numeral "3"
            self._add_box_tiled(-1.92, 1.66, 7.86, 0.24, 0.06, 0.05, tile)
            self._add_box_tiled(-1.92, 1.48, 7.86, 0.22, 0.06, 0.05, tile)
            self._add_box_tiled(-1.92, 1.30, 7.86, 0.24, 0.06, 0.05, tile)
            self._add_box_tiled(-1.82, 1.48, 7.86, 0.06, 0.42, 0.05, tile)

        elif mesh_id == MESH_STONE:
            var tile = Float32(1.8)
            # Rough-cut stone accent wall in Ground Floor Living Room!
            self._add_box_tiled(-4.82, 1.72, 0.95, 0.26, 2.95, 5.20, tile)
            # Front entry steps & driveway stone patio apron
            self._add_box_tiled(1.55, 0.14, 5.45, 2.10, 0.28, 1.35, tile)
            self._add_box_tiled(1.55, 0.28, 4.95, 1.95, 0.24, 0.65, tile)
            self._add_box_tiled(1.65, 0.04, 7.00, 4.60, 0.08, 3.20, tile)
            # Sidewalk curb along street
            self._add_box_tiled(0.0, 0.08, 8.95, 42.0, 0.18, 1.35, tile)

        elif mesh_id == MESH_STREET:
            var tile = Float32(3.5)
            # Textured street asphalt & surrounding lot ground plane
            self._add_box_tiled(0.0, -0.05, 14.5, 48.0, 0.10, 12.0, tile)
            self._add_box_tiled(0.0, -0.06, -1.0, 48.0, 0.10, 22.0, tile)

        elif mesh_id == MESH_FABRIC:
            var tile = Float32(1.0)
            # Living room sectional sofa piped cushions + backrests + pillows
            self._add_box_tiled(-2.35, 0.66, 0.45, 3.05, 0.22, 0.94, tile)
            self._add_box_tiled(-3.45, 0.66, 1.75, 0.94, 0.22, 1.72, tile)
            self._add_box_tiled(-2.35, 0.98, 0.06, 3.05, 0.46, 0.22, tile)
            self._add_box_tiled(-3.82, 0.98, 1.55, 0.22, 0.46, 2.15, tile)
            # Woven textured area rug under sofa & coffee tables
            self._add_box_tiled(-1.55, 0.30, 1.85, 4.40, 0.03, 3.20, tile)
            # Full-height pleated sheer linen curtains flanking courtyard doors
            for ci in range(8):
                var cx = Float32(-4.45) + Float32(ci) * 0.14
                self._add_box_tiled(cx, 1.70, 4.15, 0.08, 2.85, 0.16, tile)
            # First floor Master bed mattress, linen duvet & headboard
            self._add_box_tiled(-1.85, 3.92, -2.45, 2.10, 0.32, 2.02, tile)
            self._add_box_tiled(-1.85, 4.45, -3.50, 2.35, 1.15, 0.16, tile)
            # Rooftop lounge cushions
            self._add_box_tiled(-2.20, 7.42, -1.80, 3.05, 0.18, 0.85, tile)

        elif mesh_id == MESH_GLASS:
            var tile = Float32(2.0)
            # Double-height arched window glass pane
            self._add_box_tiled(-2.60, 5.25, 4.55, 3.38, 3.05, 0.04, tile)
            # First-floor glass balcony balustrade
            self._add_box_tiled(1.15, 3.94, 4.46, 3.05, 1.05, 0.04, tile)
            # Ground-floor courtyard glass sliding doors & upper casements
            self._add_box_tiled(2.98, 1.72, 4.10, 1.75, 2.75, 0.04, tile)
            self._add_box_tiled(-2.50, 2.02, 4.62, 3.95, 2.10, 0.04, tile)
            self._add_box_tiled(1.10, 5.10, 3.82, 1.85, 2.40, 0.04, tile)

        elif mesh_id == MESH_BARK:
            # Left & right signature foreground street trees + courtyard sapling!
            self._add_tree(-8.2, 8.8, 1.42, UInt32(101), 0)
            self._add_tree(8.4, 8.4, 1.38, UInt32(207), 0)
            self._add_tree(4.65, 6.25, 0.62, UInt32(319), 0)
            self._add_tree(-7.4, 6.1, 0.42, UInt32(411), 0)

        elif mesh_id == MESH_FOLIAGE_DARK:
            self._add_tree(-8.2, 8.8, 1.42, UInt32(101), 1)
            self._add_tree(8.4, 8.4, 1.38, UInt32(207), 1)
            self._add_tree(4.65, 6.25, 0.62, UInt32(319), 1)
            self._add_tree(-7.4, 6.1, 0.42, UInt32(411), 1)
            # Compound street planter shrubs (alpha-cutout botanical leaf-card rosettes!)
            for si in range(9):
                var sx = Float32(-8.8) + Float32(si) * 0.68
                self._add_leaf_cluster(sx, 0.40, 8.15, 0.48, 0.36, 0.40, 10, 0.50, UInt32(500 + si * 11))
            for si in range(6):
                var sx = Float32(4.5) + Float32(si) * 0.65
                self._add_leaf_cluster(sx, 0.42, 7.65, 0.46, 0.36, 0.40, 10, 0.48, UInt32(620 + si * 13))

        elif mesh_id == MESH_FOLIAGE_BRIGHT:
            self._add_tree(-8.2, 8.8, 1.42, UInt32(101), 2)
            self._add_tree(8.4, 8.4, 1.38, UInt32(207), 2)
            self._add_tree(4.65, 6.25, 0.62, UInt32(319), 2)
            self._add_tree(-7.4, 6.1, 0.42, UInt32(411), 2)
            # Signature cascading hanging vine curtains (brick arch + first balcony + roof terrace!)
            self._add_vine_curtain(-4.20, -1.00, 4.22, 4.96, 12, 1.15, UInt32(701))
            self._add_vine_curtain(-0.10, 2.55, 3.42, 4.56, 10, 0.92, UInt32(811))
            self._add_vine_curtain(-1.85, 2.35, 7.62, 4.46, 11, 1.10, UInt32(919))
            # Indoor potted living room botanical ficus plant
            self._add_leaf_cluster(0.45, 1.30, 3.35, 0.54, 0.58, 0.48, 16, 0.46, UInt32(991))

        elif mesh_id == MESH_EMISSIVE:
            var tile = Float32(1.0)
            # Recessed soffit downlights under cantilevered roof terrace
            for li in range(5):
                var lx = Float32(-3.2) + Float32(li) * 1.65
                self._add_box_tiled(lx, 9.64, 3.65, 0.16, 0.04, 0.16, tile)
                self._add_box_tiled(lx, 9.64, -1.50, 0.16, 0.04, 0.16, tile)
            # First-floor & ground entry overhang soffit downlights
            for li in range(4):
                var lx = Float32(-0.2) + Float32(li) * 1.25
                self._add_box_tiled(lx, 6.49, 3.95, 0.15, 0.04, 0.15, tile)
            for li in range(3):
                var lx = Float32(1.2) + Float32(li) * 1.35
                self._add_box_tiled(lx, 2.99, 4.65, 0.15, 0.04, 0.15, tile)
            # Living room warm architectural ceiling cove & dining pendant
            self._add_box_tiled(-1.60, 2.75, 1.20, 1.85, 0.06, 0.18, tile)
            self._add_box_tiled(-1.60, 2.25, -2.85, 0.36, 0.24, 0.36, tile)
            # Master bedroom bedside warm pendants
            self._add_box_tiled(-3.15, 4.55, -3.15, 0.22, 0.28, 0.22, tile)
            self._add_box_tiled(-0.55, 4.55, -3.15, 0.22, 0.28, 0.22, tile)

        elif mesh_id == MESH_DECOR:
            var tile = Float32(1.0)
            # Coffee table art books, ceramic bowl & sculptural vessel
            self._add_box_tiled(-1.82, 0.54, 2.08, 0.34, 0.05, 0.24, tile)
            self._add_box_tiled(-1.80, 0.59, 2.06, 0.28, 0.04, 0.20, tile)
            self._add_icosphere_blob(-1.22, 0.58, 2.22, 0.16, 0.09, 0.16, 5, 8, UInt32(1201))
            self._add_cylinder(V3(-0.35, 0.46, 2.45), V3(-0.35, 0.72, 2.45), 0.09, 0.06, 8)
            # Indoor terracotta planter pot
            self._add_cylinder(V3(0.45, 0.28, 3.35), V3(0.45, 0.85, 3.35), 0.22, 0.28, 10)

        return self.static_vert_count

    # ------------------------------------------------------------------
    # Pure-Mojo 256x256 Exact-Periodic Procedural PBR Texture Synthesizer!
    # ------------------------------------------------------------------
    def generate_pbr_texture(mut self, tex_id: Int32) -> Int32:
        """Generates 256x256 RGBA8 Albedo/Normal/ORM or Baked GI Lightmap in WASM memory.
        tex_id = mat_idx * 3 + channel (0=Albedo linear, 1=Normal TS, 2=ORM).
        mat_idx: 0=Brick, 1=Timber, 2=Stucco, 3=Stone, 4=Asphalt, 5=Botanical Leaf-Card Alpha Cutout.
        tex_id == 18: Architectural UV1 Baked GI Radiosity Lightmap."""
        var inv_d = Float32(1.0) / Float32(TEX_DIM)
        if tex_id == 18:
            # Synthesized Architectural UV1 Baked GI Bounce Lightmap!
            # u = horizontal villa span (x in [-11, 11]), v = vertical height (y in [0, 11.5])
            for y in range(TEX_DIM):
                var v = Float32(y) * inv_d
                for x in range(TEX_DIM):
                    var u = Float32(x) * inv_d
                    var idx = (y * TEX_DIM + x) * 4
                    var soft = _fbm_tile(u, v, 4, UInt32(1901))
                    # Sky hemisphere fill rises smoothly toward upper roof terrace
                    var sky_t = _smoothstep(0.18, 0.92, v)
                    # Warm terracotta/limestone floor bounce strongest on lower & mid ceilings/walls
                    var warm_bounce = (Float32(1.0) - sky_t) * Float32(0.62) + Float32(0.18)
                    # Subtle horizontal architectural slab/soffit AO cavity bands at y=3.2m (v=0.28) and y=6.7m (v=0.58)
                    var cav1 = Float32(1.0) - Float32(0.28) * exp(-abs(v - Float32(0.28)) * Float32(28.0))
                    var cav2 = Float32(1.0) - Float32(0.26) * exp(-abs(v - Float32(0.58)) * Float32(28.0))
                    var ground_cav = Float32(0.76) + Float32(0.24) * _smoothstep(0.0, 0.14, v)
                    # Warm brick arch radiosity spill around u ~ 0.38 (x ~ -2.6m)
                    var brick_rad = exp(-abs(u - Float32(0.38)) * Float32(6.5)) * (Float32(1.0) - sky_t * Float32(0.5)) * Float32(0.22)
                    var cav = cav1 * cav2 * ground_cav * (Float32(0.92) + soft * Float32(0.14))
                    var gi_r = (Float32(0.56) * sky_t + Float32(0.68) * warm_bounce + brick_rad * Float32(1.15)) * cav
                    var gi_g = (Float32(0.64) * sky_t + Float32(0.56) * warm_bounce + brick_rad * Float32(0.58)) * cav
                    var gi_b = (Float32(0.78) * sky_t + Float32(0.42) * warm_bounce + brick_rad * Float32(0.34)) * cav
                    self.tex_rgba[idx]     = _u8(_clamp(gi_r, 0.0, 1.0))
                    self.tex_rgba[idx + 1] = _u8(_clamp(gi_g, 0.0, 1.0))
                    self.tex_rgba[idx + 2] = _u8(_clamp(gi_b, 0.0, 1.0))
                    self.tex_rgba[idx + 3] = UInt8(255)
            return Int32(TEX_DIM)

        var mat_idx = Int(tex_id) // 3
        var chan = Int(tex_id) % 3

        for y in range(TEX_DIM):
            var v = Float32(y) * inv_d
            for x in range(TEX_DIM):
                var u = Float32(x) * inv_d
                var idx = (y * TEX_DIM + x) * 4
                var ar: Float32; var ag: Float32; var ab: Float32
                var aa = Float32(1.0)
                var nx: Float32; var ny: Float32; var nz: Float32
                var ao: Float32; var rough: Float32; var metal = Float32(0.0)

                if mat_idx == 0:
                    # Running-bond kiln-fired Terracotta Red Brick!
                    var rows = Float32(12.0)
                    var cols = Float32(6.0)
                    var ry = v * rows
                    var row_i = Int(floor(ry))
                    var fy = ry - Float32(row_i)
                    var rx = u * cols + (Float32(0.5) if (row_i & 1) == 1 else Float32(0.0))
                    var col_i = Int(floor(rx))
                    var fx = rx - Float32(col_i)
                    var mx = Float32(0.055)
                    var my = Float32(0.115)
                    var bx_m = _smoothstep(0.0, mx, fx) * _smoothstep(0.0, mx, Float32(1.0) - fx)
                    var by_m = _smoothstep(0.0, my, fy) * _smoothstep(0.0, my, Float32(1.0) - fy)
                    var mask = bx_m * by_m
                    var b_seed = _hash2(col_i % 6, row_i % 12, UInt32(911))
                    var b_seed2 = _hash2(col_i % 6, row_i % 12, UInt32(1777))
                    var grain = _fbm_tile(u, v, 16, UInt32(313))
                    # Rich kiln-fired terracotta linear colors (varies warm sienna / burnt clay / rust)
                    var br_r = _lerp(0.28, 0.56, b_seed) * (0.86 + grain * 0.28)
                    var br_g = _lerp(0.085, 0.19, b_seed * 0.7 + b_seed2 * 0.3) * (0.86 + grain * 0.26)
                    var br_b = _lerp(0.045, 0.105, b_seed2) * (0.85 + grain * 0.25)
                    # Warm sandy lime mortar
                    var mr = Float32(0.38) * (0.9 + grain * 0.2)
                    var mg = Float32(0.34) * (0.9 + grain * 0.2)
                    var mb = Float32(0.29) * (0.9 + grain * 0.2)
                    ar = _lerp(mr, br_r, mask)
                    ag = _lerp(mg, br_g, mask)
                    ab = _lerp(mb, br_b, mask)
                    # Crisp mortar bevel normal
                    var gx = (_smoothstep(0.0, mx, fx + 0.015) - _smoothstep(0.0, mx, fx - 0.015)) - (_smoothstep(0.0, mx, Float32(1.0) - fx + 0.015) - _smoothstep(0.0, mx, Float32(1.0) - fx - 0.015))
                    var gy = (_smoothstep(0.0, my, fy + 0.025) - _smoothstep(0.0, my, fy - 0.025)) - (_smoothstep(0.0, my, Float32(1.0) - fy + 0.025) - _smoothstep(0.0, my, Float32(1.0) - fy - 0.025))
                    var gn = (_tile_noise(u + 0.008, v, 32, UInt32(41)) - _tile_noise(u - 0.008, v, 32, UInt32(41))) * 0.45
                    nx = _clamp(-gx * 0.55 + gn, -0.85, 0.85)
                    ny = _clamp(-gy * 0.55 + gn * 0.6, -0.85, 0.85)
                    nz = sqrt(max(Float32(0.15), Float32(1.0) - nx * nx - ny * ny))
                    ao = _lerp(0.58, 0.98, mask)
                    rough = _lerp(0.95, 0.72 + grain * 0.18, mask)

                elif mat_idx == 1:
                    # Warm Architectural Teak / Honey Oak Timber Slats
                    var planks = Float32(8.0)
                    var px = u * planks
                    var pi = Int(floor(px))
                    var fx = px - Float32(pi)
                    var seam = _smoothstep(0.0, 0.045, fx) * _smoothstep(0.0, 0.045, Float32(1.0) - fx)
                    var p_tone = _hash2(pi % 8, 0, UInt32(551))
                    var fiber = sin((u * 48.0 + _fbm_tile(u, v, 8, UInt32(77)) * 6.5) * TWO_PI) * 0.5 + 0.5
                    var fine = _fbm_tile(u * 2.0, v, 16, UInt32(99))
                    var tone = _lerp(0.74, 1.12, p_tone) * (0.86 + fiber * 0.16 + fine * 0.10)
                    ar = Float32(0.32) * tone * _lerp(0.35, 1.0, seam)
                    ag = Float32(0.155) * tone * _lerp(0.35, 1.0, seam)
                    ab = Float32(0.062) * tone * _lerp(0.35, 1.0, seam)
                    var seam_n = Float32(0.0) if seam > 0.8 else (Float32(0.5) if fx < 0.5 else Float32(-0.5))
                    nx = _clamp((fiber - 0.5) * 0.18 + seam_n, -0.7, 0.7)
                    ny = _clamp((fine - 0.5) * 0.08, -0.5, 0.5)
                    nz = sqrt(max(Float32(0.25), Float32(1.0) - nx * nx - ny * ny))
                    ao = _lerp(0.55, 1.0, seam)
                    rough = _lerp(0.88, 0.36 + fine * 0.16, seam)

                elif mat_idx == 2:
                    # Silky minimalist architectural troweled stucco plaster
                    var f1 = _fbm_tile(u, v, 8, UInt32(211))
                    var f2 = _tile_noise(u, v, 32, UInt32(613))
                    var v_s = Float32(0.92) + f1 * 0.06 + (f2 - 0.5) * 0.025
                    ar = Float32(0.84) * v_s; ag = Float32(0.82) * v_s; ab = Float32(0.78) * v_s
                    var dx = _tile_noise(u + 0.008, v, 32, UInt32(613)) - _tile_noise(u - 0.008, v, 32, UInt32(613))
                    var dy = _tile_noise(u, v + 0.008, 32, UInt32(613)) - _tile_noise(u, v - 0.008, 32, UInt32(613))
                    nx = _clamp(dx * 0.11, -0.18, 0.18); ny = _clamp(dy * 0.11, -0.18, 0.18)
                    nz = sqrt(max(Float32(0.8), Float32(1.0) - nx * nx - ny * ny))
                    ao = Float32(0.96) + f1 * 0.04
                    rough = Float32(0.84) + f2 * 0.08

                elif mat_idx == 3:
                    # Rough-Cut Architectural Limestone Blocks
                    var ry = v * Float32(8.0); var ri = Int(floor(ry)); var fy = ry - Float32(ri)
                    var rx = u * Float32(4.0) + (Float32(0.5) if (ri & 1) == 1 else Float32(0.0))
                    var ci = Int(floor(rx)); var fx = rx - Float32(ci)
                    var m = _smoothstep(0.0, 0.04, fx) * _smoothstep(0.0, 0.04, 1.0 - fx) * _smoothstep(0.0, 0.07, fy) * _smoothstep(0.0, 0.07, 1.0 - fy)
                    var bh = _hash2(ci % 4, ri % 8, UInt32(809))
                    var ch = _fbm_tile(u, v, 16, UInt32(821))
                    var base = _lerp(0.32, 0.56, bh) * (0.82 + ch * 0.34) * _lerp(0.55, 1.0, m)
                    ar = base * 1.04; ag = base * 1.00; ab = base * 0.92
                    var dx = _tile_noise(u + 0.01, v, 24, UInt32(821)) - _tile_noise(u - 0.01, v, 24, UInt32(821))
                    var dy = _tile_noise(u, v + 0.01, 24, UInt32(821)) - _tile_noise(u, v - 0.01, 24, UInt32(821))
                    nx = _clamp(dx * 1.4, -0.75, 0.75); ny = _clamp(dy * 1.4, -0.75, 0.75)
                    nz = sqrt(max(Float32(0.25), Float32(1.0) - nx * nx - ny * ny))
                    ao = _lerp(0.55, 0.96, m)
                    rough = Float32(0.84) + ch * 0.14

                elif mat_idx == 4:
                    # Weathered Street Asphalt Aggregate
                    var f1 = _fbm_tile(u, v, 8, UInt32(401))
                    var sp = _tile_noise(u, v, 64, UInt32(433))
                    var sp_add = Float32(0.045) if sp > 0.78 else Float32(0.0)
                    var tone = Float32(0.085) + f1 * 0.055 + sp_add
                    ar = tone * 0.96; ag = tone * 1.00; ab = tone * 1.08
                    var dx = _tile_noise(u + 0.008, v, 48, UInt32(433)) - _tile_noise(u - 0.008, v, 48, UInt32(433))
                    var dy = _tile_noise(u, v + 0.008, 48, UInt32(433)) - _tile_noise(u, v - 0.008, 48, UInt32(433))
                    nx = _clamp(dx * 0.9, -0.6, 0.6); ny = _clamp(dy * 0.9, -0.6, 0.6)
                    nz = sqrt(max(Float32(0.4), Float32(1.0) - nx * nx - ny * ny))
                    ao = Float32(0.85) + f1 * 0.15
                    rough = Float32(0.74) + (1.0 - f1) * 0.22

                else:
                    # Crisp Alpha-Cutout Botanical Multi-Leaf Twig Spray (Gap #2 — real dappled leaf shadows!)
                    var f1 = _fbm_tile(u, v, 8, UInt32(701))
                    var f2 = _tile_noise(u, v, 24, UInt32(733))
                    # Central slender curved woody stem
                    var stem_x = Float32(0.50) + sin(v * Float32(4.6)) * Float32(0.038)
                    var stem_d = abs(u - stem_x)
                    var in_stem = Float32(1.0) if (stem_d < Float32(0.015) and v > Float32(0.06) and v < Float32(0.90)) else Float32(0.0)
                    # Evaluate 11 lush angled serrated botanical olive/ficus leaves fanning off the twig
                    var best_leaf = Float32(0.0)
                    var best_vein = Float32(0.0)
                    var best_tone = Float32(0.5)
                    var best_nx = Float32(0.0)
                    var best_ny = Float32(0.0)
                    for li in range(11):
                        var fli = Float32(li)
                        var side = Float32(-1.0) if (li & 1) == 0 else Float32(1.0)
                        var cy_l = Float32(0.14) + fli * Float32(0.072)
                        var cx_l = stem_x + side * (Float32(0.185) if li < 10 else Float32(0.0))
                        if li == 10:
                            cx_l = stem_x; cy_l = Float32(0.84)
                        var ang = (side * Float32(0.72) + (fli - Float32(5.0)) * Float32(0.035)) if li < 10 else Float32(0.0)
                        var ca = cos(ang); var sa = sin(ang)
                        var dux = u - cx_l; var duy = v - cy_l
                        # Local leaf coordinates: lx across width, ly along length
                        var lx = dux * ca + duy * sa
                        var ly = -dux * sa + duy * ca
                        var lw = Float32(0.155) * (Float32(0.84) + Float32(0.24) * sin(fli * Float32(1.7) + Float32(0.8)))
                        var lh = Float32(0.235) * (Float32(0.86) + Float32(0.20) * cos(fli * Float32(1.3)))
                        # Tapered pointed leaf silhouette with delicate micro-serration
                        var norm_y = _clamp(ly / lh, -1.0, 1.0)
                        var taper = max(Float32(0.22), Float32(1.0) - abs(norm_y) * Float32(0.46))
                        var serr = Float32(1.0) + sin(ly * Float32(78.0)) * Float32(0.04)
                        var ex = lx / (lw * taper * serr)
                        var ey = ly / lh
                        var dist2 = ex * ex + ey * ey
                        if dist2 < Float32(1.0):
                            var cov = Float32(1.0) - _smoothstep(Float32(0.72), Float32(1.0), dist2)
                            if cov > best_leaf:
                                best_leaf = cov
                                best_vein = exp(-abs(ex) * Float32(10.0)) * Float32(0.65) + exp(-abs(sin(ly * Float32(34.0) - abs(lx) * Float32(28.0))) * Float32(6.0)) * Float32(0.25)
                                best_tone = Float32(0.32) + _hash2(li, 3, UInt32(743)) * Float32(0.68) + norm_y * Float32(0.18)
                                best_nx = _clamp(ex * Float32(0.45), -0.65, 0.65)
                                best_ny = _clamp(ey * Float32(0.35), -0.55, 0.55)
                    var alpha_mask = max(best_leaf, in_stem)
                    aa = alpha_mask
                    var leaf_shade = _clamp(best_tone * (Float32(0.84) + f1 * Float32(0.30)), 0.20, 1.15)
                    if in_stem > best_leaf:
                        ar = Float32(0.13) * (Float32(0.85) + f2 * Float32(0.25))
                        ag = Float32(0.10) * (Float32(0.85) + f2 * Float32(0.25))
                        ab = Float32(0.05) * (Float32(0.85) + f2 * Float32(0.25))
                    else:
                        ar = _lerp(0.055, 0.175, leaf_shade) * (Float32(1.0) - best_vein * Float32(0.12))
                        ag = _lerp(0.145, 0.345, leaf_shade) * (Float32(1.0) + best_vein * Float32(0.10))
                        ab = _lerp(0.035, 0.088, leaf_shade) * (Float32(1.0) - best_vein * Float32(0.08))
                    nx = _clamp(best_nx + (f2 - Float32(0.5)) * Float32(0.25), -0.75, 0.75)
                    ny = _clamp(best_ny + (f1 - Float32(0.5)) * Float32(0.25), -0.75, 0.75)
                    nz = sqrt(max(Float32(0.35), Float32(1.0) - nx * nx - ny * ny))
                    ao = Float32(0.72) + best_leaf * Float32(0.28)
                    rough = Float32(0.42) + (Float32(1.0) - best_vein) * Float32(0.26)

                if chan == 0:
                    self.tex_rgba[idx] = _u8(ar)
                    self.tex_rgba[idx + 1] = _u8(ag)
                    self.tex_rgba[idx + 2] = _u8(ab)
                    self.tex_rgba[idx + 3] = _u8(aa)
                elif chan == 1:
                    self.tex_rgba[idx] = _u8(nx * 0.5 + 0.5)
                    self.tex_rgba[idx + 1] = _u8(ny * 0.5 + 0.5)
                    self.tex_rgba[idx + 2] = _u8(nz * 0.5 + 0.5)
                    self.tex_rgba[idx + 3] = UInt8(255)
                else:
                    self.tex_rgba[idx] = _u8(ao)
                    self.tex_rgba[idx + 1] = _u8(rough)
                    self.tex_rgba[idx + 2] = _u8(metal)
                    self.tex_rgba[idx + 3] = UInt8(255)

        return Int32(TEX_DIM)

    # ------------------------------------------------------------------
    # Guided 12-Room Walkthrough, Free Walk & 28 Clustered Dusk Lights!
    # ------------------------------------------------------------------
    def _init_waypoints(mut self):
        # Matching Nature Villa 13's iconic views across Outside / Ground / First / Terrace!
        # Note: forward = (-sin(yaw), sin(pitch), -cos(yaw)), so +yaw turns LEFT (-X), -yaw turns RIGHT (+X).
        self.waypoints[0] = Waypoint(0.15, 2.75, 19.60, 0.02, 0.11, 0)    # 0: Street view (full 3-story hero!)
        self.waypoints[1] = Waypoint(2.20, 1.65, 9.20, 0.28, 0.12, 0)     # 1: Entry gate & "13" courtyard
        self.waypoints[2] = Waypoint(1.65, 1.65, 5.40, 0.55, 0.02, 1)     # 2: Entry portico
        self.waypoints[3] = Waypoint(0.85, 1.55, 2.75, 1.08, -0.08, 1)    # 3: Living Room (sofa, tables, stone wall!)
        self.waypoints[4] = Waypoint(-2.30, 1.55, 2.85, -2.55, -0.04, 1)  # 4: Stone Lounge looking back
        self.waypoints[5] = Waypoint(0.60, 1.60, -1.10, 0.92, -0.06, 1)   # 5: Dining Gallery
        self.waypoints[6] = Waypoint(3.10, 1.65, 0.45, -0.05, 0.12, 1)    # 6: Stair Atrium
        self.waypoints[7] = Waypoint(-0.45, 4.95, 2.15, 0.72, -0.05, 2)   # 7: Arch Study (First floor)
        self.waypoints[8] = Waypoint(0.85, 4.95, -0.45, 0.86, -0.08, 2)   # 8: Master Suite
        self.waypoints[9] = Waypoint(1.25, 4.95, 3.65, -2.95, -0.04, 2)   # 9: First Floor Balcony
        self.waypoints[10] = Waypoint(1.85, 8.45, 1.85, 0.78, -0.05, 3)   # 10: Roof Terrace Pavilion
        self.waypoints[11] = Waypoint(-3.20, 8.55, 3.20, -2.45, -0.08, 3) # 11: Terrace Overlook

    def init(mut self):
        self.time = 0.0
        self.dusk_mix = 0.0
        self.dusk_target = 0.0
        self.style_id = 0
        self.active_floor = 0
        self.active_room = 0
        self._init_waypoints()
        var w0 = self.waypoints[0]
        self.cam_x = w0.x; self.cam_y = w0.y; self.cam_z = w0.z
        self.cam_yaw = w0.yaw; self.cam_pitch = w0.pitch
        self.cam_fov = 48.0
        self.walk_active = 0
        self.walk_t = 0.0; self.walk_dur = 1.6
        self._pack_frame(Float32(1280.0 / 720.0))

    def walk_to_room(mut self, room_id: Int32, instant: Int32):
        var rid = max(0, min(WAYPOINT_COUNT - 1, Int(room_id)))
        var wp = self.waypoints[rid]
        self.active_room = Int32(rid)
        self.active_floor = wp.floor_id
        if instant != 0:
            self.cam_x = wp.x; self.cam_y = wp.y; self.cam_z = wp.z
            self.cam_yaw = wp.yaw; self.cam_pitch = wp.pitch
            self.walk_active = 0
            return
        self.walk_sx = self.cam_x; self.walk_sy = self.cam_y; self.walk_sz = self.cam_z
        self.walk_syaw = self.cam_yaw; self.walk_spitch = self.cam_pitch
        self.walk_ex = wp.x; self.walk_ey = wp.y; self.walk_ez = wp.z
        self.walk_eyaw = wp.yaw; self.walk_epitch = wp.pitch
        var dist = sqrt((wp.x - self.cam_x) * (wp.x - self.cam_x) + (wp.y - self.cam_y) * (wp.y - self.cam_y) + (wp.z - self.cam_z) * (wp.z - self.cam_z))
        self.walk_dur = _clamp(Float32(0.75) + dist * 0.085, 0.8, 2.4)
        self.walk_t = 0.0
        self.walk_active = 1

    def step(
        mut self, dt_in: Float32,
        move_fwd: Float32, move_right: Float32, sprint: Int32,
        look_dx: Float32, look_dy: Float32, zoom_delta: Float32,
        aspect: Float32,
    ):
        var dt = _clamp(dt_in, 0.001, 0.05)
        self.time += dt
        # Smooth Daylight <-> Dusk lighting transition
        self.dusk_mix += (self.dusk_target - self.dusk_mix) * min(Float32(1.0), dt * 3.8)
        self.cam_fov = _clamp(self.cam_fov + zoom_delta * 2.5, 28.0, 72.0)

        var has_manual = abs(move_fwd) > 0.01 or abs(move_right) > 0.01 or abs(look_dx) > 0.0001 or abs(look_dy) > 0.0001
        if has_manual and self.walk_active != 0:
            self.walk_active = 0

        if self.walk_active != 0:
            self.walk_t += dt / max(Float32(0.1), self.walk_dur)
            var t = _clamp(self.walk_t, 0.0, 1.0)
            var s = t * t * (Float32(3.0) - Float32(2.0) * t)
            self.cam_x = _lerp(self.walk_sx, self.walk_ex, s)
            self.cam_y = _lerp(self.walk_sy, self.walk_ey, s) + sin(t * PI) * 0.14
            self.cam_z = _lerp(self.walk_sz, self.walk_ez, s)
            var dyaw = self.walk_eyaw - self.walk_syaw
            while dyaw > PI:
                dyaw -= TWO_PI
            while dyaw < -PI:
                dyaw += TWO_PI
            self.cam_yaw = self.walk_syaw + dyaw * s
            self.cam_pitch = _lerp(self.walk_spitch, self.walk_epitch, s)
            if t >= 1.0:
                self.walk_active = 0
        else:
            self.cam_yaw += look_dx
            self.cam_pitch = _clamp(self.cam_pitch + look_dy, -1.15, 1.15)
            var spd = Float32(6.2) if sprint != 0 else Float32(3.2)
            var fx = -sin(self.cam_yaw)
            var fz = -cos(self.cam_yaw)
            var rx = cos(self.cam_yaw)
            var rz = -sin(self.cam_yaw)
            self.cam_x = _clamp(self.cam_x + (fx * move_fwd + rx * move_right) * spd * dt, -14.0, 14.0)
            self.cam_z = _clamp(self.cam_z + (fz * move_fwd + rz * move_right) * spd * dt, -6.5, 22.0)
            # Update detected floor based on camera height
            if self.cam_z > 6.5 and self.cam_y < 3.0:
                self.active_floor = 0
            elif self.cam_y < 3.4:
                self.active_floor = 1
            elif self.cam_y < 6.8:
                self.active_floor = 2
            else:
                self.active_floor = 3

        self._pack_frame(aspect)

    def _pack_light(
        mut self, slot: Int, x: Float32, y: Float32, z: Float32,
        rad: Float32, r: Float32, g: Float32, b: Float32, intensity: Float32,
    ):
        var o = slot * 16
        self.lights[o] = x; self.lights[o + 1] = y; self.lights[o + 2] = z; self.lights[o + 3] = rad
        self.lights[o + 4] = r; self.lights[o + 5] = g; self.lights[o + 6] = b; self.lights[o + 7] = intensity
        self.lights[o + 8] = 0.0; self.lights[o + 9] = -1.0; self.lights[o + 10] = 0.0; self.lights[o + 11] = 0.0
        self.lights[o + 12] = 0.0; self.lights[o + 13] = 0.0; self.lights[o + 14] = 0.0; self.lights[o + 15] = 0.0

    def _pack_frame(mut self, aspect: Float32):
        # 1. Build WebGPU camera viewProj (clip Z [0, 1])
        var cy = cos(self.cam_yaw); var sy = sin(self.cam_yaw)
        var cp = cos(self.cam_pitch); var sp = sin(self.cam_pitch)
        var fwd = V3(-sy * cp, sp, -cy * cp).normalized()
        var right = _cross(fwd, V3(0.0, 1.0, 0.0)).normalized()
        var up = _cross(right, fwd)
        var eye = V3(self.cam_x, self.cam_y, self.cam_z)

        var tan_h = tan(self.cam_fov * PI / Float32(360.0))
        var sx = Float32(1.0) / (tan_h * max(Float32(0.25), aspect))
        var sy_p = Float32(1.0) / tan_h
        var dr = -(eye.x * right.x + eye.y * right.y + eye.z * right.z)
        var du = -(eye.x * up.x + eye.y * up.y + eye.z * up.z)
        var df = -(eye.x * fwd.x + eye.y * fwd.y + eye.z * fwd.z)
        var near_p = Float32(0.12); var far_p = Float32(180.0)
        var za = far_p / (far_p - near_p)
        var zb = (-near_p * far_p) / (far_p - near_p)

        self.camera_buf[0] = right.x * sx; self.camera_buf[1] = up.x * sy_p; self.camera_buf[2] = fwd.x * za; self.camera_buf[3] = fwd.x
        self.camera_buf[4] = right.y * sx; self.camera_buf[5] = up.y * sy_p; self.camera_buf[6] = fwd.y * za; self.camera_buf[7] = fwd.y
        self.camera_buf[8] = right.z * sx; self.camera_buf[9] = up.z * sy_p; self.camera_buf[10] = fwd.z * za; self.camera_buf[11] = fwd.z
        self.camera_buf[12] = dr * sx;     self.camera_buf[13] = du * sy_p;  self.camera_buf[14] = df * za + zb; self.camera_buf[15] = df
        self.camera_buf[16] = eye.x;   self.camera_buf[17] = eye.y;   self.camera_buf[18] = eye.z
        self.camera_buf[19] = fwd.x;   self.camera_buf[20] = fwd.y;   self.camera_buf[21] = fwd.z
        self.camera_buf[22] = right.x; self.camera_buf[23] = right.y; self.camera_buf[24] = right.z
        self.camera_buf[25] = up.x;    self.camera_buf[26] = up.y;    self.camera_buf[27] = up.z
        self.camera_buf[28] = tan_h;   self.camera_buf[29] = self.dusk_mix; self.camera_buf[30] = self.time; self.camera_buf[31] = Float32(self.active_floor)

        # 2. Pack 28 real-time clustered architectural lights (warm recessed soffits + interiors + courtyard uplights!)
        # Subtle warm interior fill in Daylight (0.18), rich golden architectural glow in Dusk (1.0)!
        var dusk_w = Float32(0.14) + self.dusk_mix * Float32(1.45)
        var ext_w = Float32(0.05) + self.dusk_mix * Float32(1.35)
        var wr = Float32(1.00); var wg = Float32(0.74); var wb = Float32(0.42)
        var li = 0
        # 5 Roof terrace recessed soffit downlights (front) + 5 (rear)
        for i in range(5):
            var lx = Float32(-3.2) + Float32(i) * 1.65
            self._pack_light(li, lx, 9.35, 3.65, 7.5, wr, wg, wb, 2.2 * ext_w); li += 1
            self._pack_light(li, lx, 9.35, -1.50, 7.5, wr, wg, wb, 1.8 * ext_w); li += 1
        # 4 First-floor soffit downlights
        for i in range(4):
            var lx = Float32(-0.2) + Float32(i) * 1.25
            self._pack_light(li, lx, 6.25, 3.95, 6.8, wr, wg, wb, 2.4 * ext_w); li += 1
        # 3 Ground-floor entry soffit downlights
        for i in range(3):
            var lx = Float32(1.2) + Float32(i) * 1.35
            self._pack_light(li, lx, 2.82, 4.65, 6.2, wr, wg, wb, 2.4 * ext_w); li += 1
        # 6 Interior Ground Floor Living & Dining warm architectural lamps
        self._pack_light(li, -1.80, 2.65, 1.40, 8.5, wr, wg, wb, 3.4 * dusk_w); li += 1
        self._pack_light(li, -3.20, 2.10, 0.80, 6.5, wr, wg, wb, 2.2 * dusk_w); li += 1
        self._pack_light(li, -1.60, 2.15, -2.85, 7.5, wr, wg, wb, 3.1 * dusk_w); li += 1
        self._pack_light(li, 0.90, 2.65, 1.80, 7.0, wr, wg, wb, 2.4 * dusk_w); li += 1
        self._pack_light(li, 3.10, 2.55, -1.60, 6.5, wr, wg, wb, 2.0 * dusk_w); li += 1
        self._pack_light(li, -2.60, 5.10, 3.60, 8.0, wr, wg, wb, 3.2 * dusk_w); li += 1  # Arch interior glow!
        # 3 First Floor Master Suite & Bedside warm pendants
        self._pack_light(li, -3.15, 4.45, -3.05, 5.5, wr, wg, wb, 2.2 * dusk_w); li += 1
        self._pack_light(li, -0.55, 4.45, -3.05, 5.5, wr, wg, wb, 2.2 * dusk_w); li += 1
        self._pack_light(li, 1.10, 5.55, 2.20, 6.5, wr, wg, wb, 2.2 * dusk_w); li += 1
        # 2 Street compound & curved-brick-fin architectural uplights!
        self._pack_light(li, -1.95, 1.45, 8.25, 5.5, 1.0, 0.80, 0.50, 1.9 * ext_w); li += 1
        self._pack_light(li, 3.65, 4.40, 6.35, 8.5, 1.0, 0.72, 0.40, 2.6 * ext_w); li += 1

        # 3. Compact HUD state vector
        self.hud_state[0] = self.cam_x; self.hud_state[1] = self.cam_y; self.hud_state[2] = self.cam_z
        self.hud_state[3] = self.cam_yaw; self.hud_state[4] = self.cam_pitch
        self.hud_state[5] = self.dusk_mix
        self.hud_state[6] = Float32(self.style_id)
        self.hud_state[7] = Float32(self.active_floor)
        self.hud_state[8] = Float32(self.active_room)
        self.hud_state[9] = Float32(self.walk_active)


# ============================================================================
# C-ABI WASM32 Exports (Zero-Copy Linear Memory Interface to Flint WebGPU)
# ============================================================================

@export("flint_nv_state_size")
def flint_nv_state_size() abi("C") -> Int32:
    return Int32(size_of[NatureVillaState]())


@export("flint_nv_init")
def flint_nv_init(state_ptr: Int) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(-1)
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    st.init()
    return Int32(WAYPOINT_COUNT)


@export("flint_nv_build_mesh")
def flint_nv_build_mesh(state_ptr: Int, mesh_id: Int32) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(0)
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return st.build_static_mesh(mesh_id)


@export("flint_nv_static_idx_count")
def flint_nv_static_idx_count(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NatureVillaState, AnyOrigin[mut=False]](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return st.static_idx_count


@export("flint_nv_static_pos_ptr")
def flint_nv_static_pos_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.static_pos.unsafe_ptr()))


@export("flint_nv_static_norm_ptr")
def flint_nv_static_norm_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.static_norm.unsafe_ptr()))


@export("flint_nv_static_uv_ptr")
def flint_nv_static_uv_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.static_uv.unsafe_ptr()))


@export("flint_nv_static_uv1_ptr")
def flint_nv_static_uv1_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.static_uv1.unsafe_ptr()))


@export("flint_nv_static_idx_ptr")
def flint_nv_static_idx_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.static_idx.unsafe_ptr()))


@export("flint_nv_gen_texture")
def flint_nv_gen_texture(state_ptr: Int, tex_id: Int32) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(0)
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return st.generate_pbr_texture(tex_id)


@export("flint_nv_tex_ptr")
def flint_nv_tex_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.tex_rgba.unsafe_ptr()))


@export("flint_nv_step")
def flint_nv_step(
    state_ptr: Int, dt: Float32,
    move_fwd: Float32, move_right: Float32, sprint: Int32,
    look_dx: Float32, look_dy: Float32, zoom_delta: Float32,
    aspect: Float32,
) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(0)
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    st.step(dt, move_fwd, move_right, sprint, look_dx, look_dy, zoom_delta, aspect)
    return st.active_floor


@export("flint_nv_walk_to")
def flint_nv_walk_to(state_ptr: Int, room_id: Int32, instant: Int32) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(-1)
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    st.walk_to_room(room_id, instant)
    return st.active_room


@export("flint_nv_set_dusk")
def flint_nv_set_dusk(state_ptr: Int, dusk_target: Float32, instant: Int32) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(-1)
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    st.dusk_target = _clamp(dusk_target, 0.0, 1.0)
    if instant != 0:
        st.dusk_mix = st.dusk_target
    return Int32(1 if st.dusk_target > 0.5 else 0)


@export("flint_nv_set_style")
def flint_nv_set_style(state_ptr: Int, style_id: Int32) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(-1)
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    st.style_id = style_id % 4
    return st.style_id


@export("flint_nv_camera_ptr")
def flint_nv_camera_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.camera_buf.unsafe_ptr()))


@export("flint_nv_lights_ptr")
def flint_nv_lights_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.lights.unsafe_ptr()))


@export("flint_nv_hud_ptr")
def flint_nv_hud_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.hud_state.unsafe_ptr()))
