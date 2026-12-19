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
    (brick, teak, stucco, stone, asphalt, foliage, bark and linen with a UV1 lightmap)
  - Smooth WASD/drag/pointer-lock walkthrough + 12-room guided spline "Walk to" navigation
  - 28 real-time clustered warm Dusk/interior/soffit point lights & WebGPU camera projection
"""

from std.math import abs, atan2, cos, exp, floor, max, min, pow, sin, sqrt, tan
from std.sys import size_of

comptime PI: Float32 = 3.14159265
comptime TWO_PI: Float32 = 6.28318531

# Mesh & texture staging capacities (freestanding zero-heap linear memory)
comptime STATIC_MAX_VERTS: Int = 62000
comptime STATIC_MAX_INDICES: Int = 156000
comptime TEX_DIM: Int = 256
comptime TEX_BYTES: Int = TEX_DIM * TEX_DIM * 4  # 262,144 B per generated RGBA8 texture
comptime GRID_W = 192
comptime GRID_H = 132
comptime GRID_CELLS = GRID_W * GRID_H * GRID_W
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
    var flight: Int32  # Lower storey of the occupied stair, or zero on a landing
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
    var overflow: Bool
    var collecting: Bool
    var solid: Array[UInt8, GRID_CELLS]
    var static_rgba: Array[UInt8, STATIC_MAX_VERTS * 4]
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
    def _occluder(mut self, center: V3, size: V3):
        """Voxelize architectural volumes at 12 cells/metre, once per scene."""
        if size.x < 0.05 or size.y < 0.042 or size.z < 0.05:
            return
        var lo = (center - size * 0.5 + V3(8.0,0.0,6.0)) * 12.0
        var hi = (center + size * 0.5 + V3(8.0,0.0,6.0)) * 12.0
        var x0 = max(0, Int(lo.x + 0.5))
        var x1 = min(GRID_W, Int(hi.x + 0.5))
        for z in range(max(0, Int(lo.z + 0.5)), min(GRID_W, Int(hi.z + 0.5))):
            for y in range(max(0, Int(lo.y + 0.5)), min(GRID_H, Int(hi.y + 0.5))):
                var row = (z * GRID_H + y) * GRID_W
                for x in range(x0,x1):
                    self.solid[row + x] = 1

    def _accessibility(self, p: V3, n: V3) -> Float32:
        """Short cosine-weighted hemisphere rays, attenuated by hit distance."""
        var q = (p + V3(8.0,0.0,6.0)) * 12.0 + n * 0.62
        if q.x < 0.0 or q.z < 0.0 or q.x >= Float32(GRID_W) or q.z >= Float32(GRID_W):
            return 1.0
        var blocked = Float32(0.0)
        var total = Float32(0.0)
        for dz in range(-1,2):
            for dy in range(-1,2):
                for dx in range(-1,2):
                    var cosine = Float32(dx)*n.x + Float32(dy)*n.y + Float32(dz)*n.z
                    if cosine < 0.12:
                        continue
                    var length = sqrt(Float32(dx*dx+dy*dy+dz*dz))
                    var w = cosine / length
                    total += w
                    var t = 1
                    while t <= 12:
                        var x = Int(q.x) + dx*t
                        var y = Int(q.y) + dy*t
                        var z = Int(q.z) + dz*t
                        if x < 0 or y < 0 or z < 0 or x >= GRID_W or z >= GRID_W or y >= GRID_H:
                            break
                        if self.solid[(z*GRID_H+y)*GRID_W+x] != 0:
                            blocked += w / (1.0 + Float32(t-1)*length*0.23)
                            break
                        t += 1 + (t//3)
        var openness = 1.0 - blocked / max(total, Float32(0.001))
        return 0.12 + 0.88 * openness * openness

    def _bake_colors(mut self, mesh_id: Int32):
        # Flint consumes linear UNORM8 vertex tints. Use RGB for bounced light
        # and preserve the alpha channel for the material's own cutout mask.
        for i in range(Int(self.static_vert_count)):
            var k = 3*i
            var p = V3(self.static_pos[k], self.static_pos[k+1], self.static_pos[k+2])
            var n = V3(self.static_norm[k], self.static_norm[k+1], self.static_norm[k+2])
            var color = V3(1.0,1.0,1.0)
            if mesh_id == MESH_FOLIAGE_DARK or mesh_id == MESH_FOLIAGE_BRIGHT:
                var variation = _hash2(i//4, 3, UInt32(162))
                var sun = _clamp(n.y * 0.35 + 0.65, 0.30, 1.0)
                color = V3(0.55+variation*0.45,0.78+variation*0.22,0.5+variation*0.3) * sun
                if p.y < 0.77 or (p.z > 4.8 and p.z < 5.8 and p.y < 8.1):
                    color = V3(color.x*0.26,color.y*0.47,color.z*0.84)
                if p.y < 0.03:
                    color = V3(1.0,0.48,0.18)
            elif mesh_id == MESH_BARK:
                var grain = _tile_noise((p.x+24.0)*0.25, (p.z+20.0)*0.25, 26, UInt32(317))
                color = V3(0.94,0.83,0.65) * (0.30+grain*0.61)
            elif mesh_id == MESH_STREET:
                var mottling = _fbm_tile(p.x * 0.03125 + 1.0, p.z * 0.03125 + 1.0, 15, UInt32(174))
                color = V3(1.0,0.97,0.96) * (0.72 + mottling * 0.28)
            elif mesh_id != MESH_GLASS and mesh_id != MESH_EMISSIVE:
                var access = self._accessibility(p,n)
                color = V3(access, access*(0.92+access*0.08), access*(0.83+access*0.17))
                if mesh_id == MESH_FABRIC:
                    var dye = self.static_rgba[4*i+3]
                    if dye == 1:
                        color = V3(color.x*0.33,color.y*0.44,color.z*0.29)
                    elif dye == 2:
                        color = V3(color.x*0.75,color.y*0.38,color.z*0.21)
                    elif dye == 3 or dye == 4:
                        var accent = Float32(0.35) if dye == 3 else Float32(0.80)
                        color = V3(color.x*0.61,color.y*0.50,color.z*0.37) * accent
                    elif dye == 5:
                        color = V3(color.x*0.33,color.y*0.41,color.z*0.39)
                if mesh_id == MESH_FABRIC and p.y < 0.33:
                    # A flax rug with a woven border.
                    var edge = min(2.04-abs(p.x+2.44),2.03-abs(p.z-1.83))
                    if edge < 0.09:
                        color = color * 0.54
                if mesh_id == MESH_DECOR:
                    if p.y > 2.2 and p.y < 3.53 and p.z > 0.02:
                        color = V3(color.x*0.83,color.y*0.59,color.z*0.35)
                    elif p.y > 0.732 and p.y < 0.89 and abs(p.x+2.44) < 0.16 and abs(p.z-1.65) < 0.16:
                        color = V3(color.x*0.61,color.y*0.94,color.z*0.22)
                    elif p.y > 4.16 and p.y < 4.4 and p.x < -3.0:
                        var spine = _clamp(0.14+5.0*(p.y-4.16),0.0,1.0)
                        color = V3(color.x*spine,color.y*0.61,color.z*0.78)
                    elif p.z > 1.2 and p.z < 1.9 and p.y < 1.0 and p.x > -1.8:
                        color = V3(color.x*0.34,color.y*0.79,color.z)
                if mesh_id == MESH_TIMBER and p.y > 9.6:
                    color = V3(color.x*0.68,color.y*0.49,color.z*0.35)
                if mesh_id == MESH_STUCCO and p.x < -9.0:
                    color = color * 0.89
            self.static_rgba[4*i] = _u8(color.x)
            self.static_rgba[4*i+1] = _u8(color.y)
            self.static_rgba[4*i+2] = _u8(color.z)
            self.static_rgba[4*i+3] = 255

    def _panel(mut self, p: V3, a: V3, b: V3, inv: Float32, spacing: Float32):
        """Sample lighting across a broad receiving face, including its interior."""
        var w = a.length()
        var h = b.length()
        var cols = max(1,Int(w/spacing + 0.5))
        var rows = max(1,Int(h/spacing + 0.5))
        var du = 1.0/Float32(cols)
        var dv = 1.0/Float32(rows)
        var stride = cols + 1
        var base = Int(self.static_vert_count)
        var ic = Int(self.static_idx_count)
        if base + stride * (rows+1) > STATIC_MAX_VERTS or ic + 6*rows*cols > STATIC_MAX_INDICES:
            self.overflow = True
            return
        var n = _cross(a,b).normalized()
        for j in range(rows+1):
            var v = Float32(j)*dv
            for i in range(cols+1):
                var u = Float32(i)*du
                var q = p + a*u + b*v
                var k = base + j*stride + i
                self.static_pos[k*3] = q.x
                self.static_pos[k*3+1] = q.y
                self.static_pos[k*3+2] = q.z
                self.static_norm[k*3] = n.x
                self.static_norm[k*3+1] = n.y
                self.static_norm[k*3+2] = n.z
                self.static_uv[k*2] = u*w*inv
                self.static_uv[k*2+1] = v*h*inv
                self.static_uv1[k*2] = _clamp((q.x+11.0)/22.0,0.02,0.98)
                self.static_uv1[k*2+1] = _clamp(q.y/11.5+n.y*0.05,0.02,0.98)
                if i < cols and j < rows:
                    self.static_idx[ic] = UInt32(k)
                    self.static_idx[ic+1] = UInt32(k+1)
                    self.static_idx[ic+2] = UInt32(k+stride+1)
                    self.static_idx[ic+3] = UInt32(k)
                    self.static_idx[ic+4] = UInt32(k+stride+1)
                    self.static_idx[ic+5] = UInt32(k+stride)
                    ic += 6
        self.static_vert_count = Int32(base + stride * (rows+1))
        self.static_idx_count = Int32(ic)

    def _reset_mesh(mut self):
        self.overflow = False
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
            self.overflow = True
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
        if self.collecting:
            self._occluder(V3(cx,cy,cz), V3(sx,sy,sz))
            return
        var hx = sx * 0.5; var hy = sy * 0.5; var hz = sz * 0.5
        var x0 = cx - hx; var x1 = cx + hx
        var y0 = cy - hy; var y1 = cy + hy
        var z0 = cz - hz; var z1 = cz + hz
        var inv = Float32(1.0) / max(Float32(0.1), tile)
        var ux = sx * inv; var uy = sy * inv; var uz = sz * inv
        # +Z
        if sx > 1.1 and sy > 0.9 and abs(cx) < 8.0 and cz > -6.0 and cz < 9.0:
            self._panel(V3(x0,y0,z1), V3(sx,0.0,0.0), V3(0.0,sy,0.0), inv, 0.175)
        else:
            self._add_quad_uv(V3(x0, y0, z1), V3(x1, y0, z1), V3(x1, y1, z1), V3(x0, y1, z1), 0.0, 0.0, ux, 0.0, ux, uy, 0.0, uy, 0.0, 0.0, 1.0)
        # -Z
        self._add_quad_uv(V3(x1, y0, z0), V3(x0, y0, z0), V3(x0, y1, z0), V3(x1, y1, z0), 0.0, 0.0, ux, 0.0, ux, uy, 0.0, uy, 0.0, 0.0, -1.0)
        # +X
        if sx < 0.5 and sy > 1.2 and sz > 1.2 and abs(cx) < 6.0:
            self._panel(V3(x1,y0,z1), V3(0.0,0.0,-sz), V3(0.0,sy,0.0), inv, 0.155)
        else:
            self._add_quad_uv(V3(x1, y0, z1), V3(x1, y0, z0), V3(x1, y1, z0), V3(x1, y1, z1), 0.0, 0.0, uz, 0.0, uz, uy, 0.0, uy, 1.0, 0.0, 0.0)
        # -X
        self._add_quad_uv(V3(x0, y0, z0), V3(x0, y0, z1), V3(x0, y1, z1), V3(x0, y1, z0), 0.0, 0.0, uz, 0.0, uz, uy, 0.0, uy, -1.0, 0.0, 0.0)
        # +Y
        if sx > 0.72 and sz > 0.55 and sy < 0.42 and y1 > 0.0 and cz < 16.0:
            self._panel(V3(x0,y1,z1), V3(sx,0.0,0.0), V3(0.0,0.0,-sz), inv, (Float32(0.11) if sx < 5.0 else (Float32(0.26) if sx < 11.0 else Float32(0.65))))
        else:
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
        var up = _cross(f, right)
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
            self.overflow = True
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
                var bump = Float32(1.0) + sp * Float32(0.035) * sin(th * 3.0 + Float32(seed & 15)) * cos(phi * 2.0 + Float32((seed >> 4) & 7))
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
        var segs = 36
        var y0 = Float32(3.15)
        var y1 = Float32(9.15)
        var h = y1 - y0
        var thick = Float32(0.46)
        var inv = Float32(1.0) / tile
        var uy = h * inv
        # A concave brick screen with vertically aligned courses on both returns.
        for i in range(segs):
            var t0 = Float32(i) / Float32(segs)
            var t1 = Float32(i + 1) / Float32(segs)
            var a0 = (t0 - Float32(0.5)) * Float32(1.55)
            var a1 = (t1 - Float32(0.5)) * Float32(1.55)
            var cx = Float32(3.49); var cz = Float32(6.85); var rad = Float32(1.49)
            var fx0 = cx + sin(a0) * rad; var fz0 = cz - cos(a0) * rad
            var fx1 = cx + sin(a1) * rad; var fz1 = cz - cos(a1) * rad
            var bx0 = cx + sin(a0) * (rad + thick); var bz0 = cz - cos(a0) * (rad + thick)
            var bx1 = cx + sin(a1) * (rad + thick); var bz1 = cz - cos(a1) * (rad + thick)
            var u0 = t0 * 2.31 * inv; var u1 = t1 * 2.31 * inv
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
        var arch_cy = Float32(4.90)
        var arch_r = Float32(1.59)
        var y_bot = Float32(3.15)
        var y_top = Float32(7.95)
        var x_left = Float32(-4.95)
        var x_right = Float32(-0.25)
        var z_f = Float32(5.46)
        var z_b = Float32(4.35)
        var inv = Float32(1.0) / tile

        # Left & right vertical brick piers flanking the arch below springline
        self._add_box_tiled((x_left + (cx - arch_r)) * 0.5, (y_bot + arch_cy) * 0.5, (z_f + z_b) * 0.5, (cx - arch_r) - x_left, arch_cy - y_bot, z_f - z_b, tile)
        self._add_box_tiled(((cx + arch_r) + x_right) * 0.5, (y_bot + arch_cy) * 0.5, (z_f + z_b) * 0.5, x_right - (cx + arch_r), arch_cy - y_bot, z_f - z_b, tile)

        # Fan from the reveal to the lintel between two full-height piers.
        var segs = 48
        for i in range(segs):
            var a0 = PI - Float32(i) / Float32(segs) * PI
            var a1 = PI - Float32(i + 1) / Float32(segs) * PI
            var ix0 = cx + cos(a0) * arch_r; var iy0 = arch_cy + sin(a0) * arch_r
            var ix1 = cx + cos(a1) * arch_r; var iy1 = arch_cy + sin(a1) * arch_r
            # Matching abscissae keep the joint to the two jambs closed.
            var ox0 = ix0
            var ox1 = ix1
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
            var vr = arch_r + Float32(0.205)
            var vx0 = cx + cos(a0) * vr; var vy0 = arch_cy + sin(a0) * vr
            var vx1 = cx + cos(a1) * vr; var vy1 = arch_cy + sin(a1) * vr
            var z_v = z_f + 0.021 + _hash2(i,0,UInt32(715))*0.012
            # Each tapered brick samples a different course. Recess the joints
            # and return the exposed radial edges into the face of the arch.
            var course = (7*i)%18
            var u = (Float32(i%5)+Float32(course%2)*0.5)/6.0
            var v = Float32(course)/18.0
            var ai = V3(ix0,iy0,z_v)
            var bi = V3(ix1,iy1,z_v)
            var ao = V3(vx0,vy0,z_v)
            var bo = V3(vx1,vy1,z_v)
            self._add_quad_uv(ai,bi,bo,ao,u,v,u,v+0.0555,u+0.166,v+0.0555,u+0.166,v)
            self._add_quad_uv(bi,ai,V3(ix0,iy0,z_f),V3(ix1,iy1,z_f),u,v+0.0555,u,v,u+0.026,v,u+0.026,v+0.0555)
            self._add_quad_uv(ao,bo,V3(vx1,vy1,z_f),V3(vx0,vy0,z_f),u,v,u,v+0.0555,u+0.026,v+0.0555,u+0.026,v)

            self._add_quad_uv(V3(ox0, y_top, z_f), V3(ox1, y_top, z_f), V3(ox1, y_top, z_b), V3(ox0, y_top, z_b),
                ox0 * inv, 0.0, ox1 * inv, 0.0, ox1 * inv, 0.78, ox0 * inv, 0.78)
        var jamb = (x_right - x_left) * 0.5 - arch_r
        for side in range(2):
            var offset = (arch_r + jamb * 0.5) * (Float32(side) * 2.0 - 1.0)
            self._add_box_tiled(cx + offset, (arch_cy + y_top) * 0.5, (z_f + z_b) * 0.5, jamb, y_top - arch_cy, z_f - z_b, tile)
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
            var pitch = (_rng_next(s) - Float32(0.5)) * Float32(2.7)
            var sz = card_size * (Float32(0.76) + _rng_next(s) * Float32(0.52))
            self._add_leaf_card(px, py, pz, sz, sz * Float32(1.08), yaw, pitch, nx, ny, nz)

    def _bough(mut self, start: V3, end: V3, r0: Float32, r1: Float32, rings: Int, seed: Float32):
        """Twisted, fluted woody growth along a curved centreline."""
        var axis = end - start
        var length = axis.length()
        var tangent = axis.normalized()
        var up = V3(0.0,1.0,0.0) if abs(tangent.y) < 0.94 else V3(1.0,0.0,0.0)
        var u = _cross(tangent, up).normalized()
        var v = _cross(tangent, u)
        var sides = 16 if r0 > 0.14 else 7
        var base = Int(self.static_vert_count)
        var ic = Int(self.static_idx_count)
        var stride = sides + 1
        var total = stride * (rings + 1)
        if base + total > STATIC_MAX_VERTS or ic + rings*sides*6 > STATIC_MAX_INDICES:
            self.overflow = True
            return
        var waviness = min(length*0.11, 0.055 + r0*0.25)
        var a = u * (cos(seed)*waviness) + v * (sin(seed)*waviness)
        var b = v * (cos(seed)*waviness*0.4) - u * (sin(seed)*waviness*0.4)
        for i in range(rings+1):
            var t = Float32(i) / Float32(rings)
            var mid = start + axis*t + a*sin(PI*t) + b*sin(TWO_PI*t)
            var slope = (axis + a*(PI*cos(PI*t)) + b*(TWO_PI*cos(TWO_PI*t))).normalized()
            var ru = _cross(slope,v).normalized() * -1.0
            var rv = _cross(slope,ru)
            for j in range(stride):
                var s = Float32(j) / Float32(sides)
                var th = s*TWO_PI + 0.42*t
                var n = ru*cos(th) + rv*sin(th)
                var flute = 1.0 + 0.125*sin(5.0*s*TWO_PI+seed) + 0.088*cos(3.0*th-1.3*seed)
                var rad = _lerp(r0,r1,t)*flute
                if start.y < 0.0:
                    rad *= 1.0 + (1.0-t)*(1.0-t)*0.23
                var q = mid + n*rad
                var normal = (n + slope*((r0-r1)/length)).normalized()
                var k = base + i*stride + j
                self.static_pos[3*k] = q.x
                self.static_pos[3*k+1] = q.y
                self.static_pos[3*k+2] = q.z
                self.static_norm[3*k] = normal.x
                self.static_norm[3*k+1] = normal.y
                self.static_norm[3*k+2] = normal.z
                self.static_uv[k*2] = s * (Float32(3.0) if r0 > 0.15 else Float32(1.0))
                self.static_uv[k*2+1] = t * length * 0.36
                self.static_uv1[k*2] = s
                self.static_uv1[k*2+1] = t
                if i < rings and j < sides:
                    self.static_idx[ic] = UInt32(k)
                    self.static_idx[ic+1] = UInt32(k+1)
                    self.static_idx[ic+2] = UInt32(k+stride+1)
                    self.static_idx[ic+3] = UInt32(k)
                    self.static_idx[ic+4] = UInt32(k+stride+1)
                    self.static_idx[ic+5] = UInt32(k+stride)
                    ic += 6
        self.static_vert_count = Int32(base+total)
        self.static_idx_count = Int32(ic)

    def _add_tree(mut self, bx: Float32, bz: Float32, scale: Float32, seed: UInt32, part: Int):
        """Generate the same branch skeleton for the bark and both leaf layers."""
        var s = seed
        var old = scale > Float32(0.92)
        var girth = (Float32(0.302) if old else Float32(0.115)) * scale
        var base = V3(bx, -0.13, bz)
        var lean = (_rng_next(s) - 0.5) * scale
        var joint = base + V3(lean, (1.31+0.78*_rng_next(s))*scale, 0.32 * scale)
        if part == 0:
            # Fluted roots and a bent trunk, with overlapping forks at the crotch.
            self._bough(base, joint+(joint-base)*0.06, girth*1.30, girth*0.79, 12, Float32(seed))
            # Knuckles overlap the open rings where the scaffold limbs fork.
            self._add_icosphere_blob(joint.x,joint.y,joint.z,girth*0.89,girth*0.96,girth*0.87,8,14,seed)
            if old:
                for i in range(7):
                    var a = Float32(i) * (TWO_PI / 7.0)
                    var root = base + V3(cos(a) * girth * 1.65, 0.0, sin(a) * girth * 1.65)
                    var trunk = base + (joint-base)*(0.18+0.042*Float32(i))
                    self._bough(root, trunk, girth*0.50, girth*0.25, 6, a+Float32(seed))
        for fork in range(3):
            var phi = Float32(fork) * (TWO_PI / 3.0) + _rng_next(s) * 0.67
            var elbow = joint + V3(cos(phi) * 0.94, 1.15 + _rng_next(s), sin(phi) * 0.94) * scale
            var head = elbow + V3(cos(phi + 0.52) * 0.48, 1.03 + _rng_next(s), sin(phi + 0.52) * 0.48) * scale
            if part == 0:
                self._bough(joint-(elbow-joint)*0.056, elbow+(elbow-joint)*0.034, girth*0.72, girth*0.43, 8, phi)
                self._bough(elbow-(head-elbow)*0.042, head, girth*0.45, girth*0.21, 6, phi+1.7)
                self._add_icosphere_blob(elbow.x,elbow.y,elbow.z,girth*0.47,girth*0.50,girth*0.46,6,10,seed)
            for arm in range(5):
                var theta = phi + Float32(arm) * (TWO_PI / 5.0) + _rng_next(s) * 0.42
                var start = elbow if arm < 2 else head
                var reach = (0.86 + _rng_next(s) * 1.05) * scale
                var end = start + V3(cos(theta) * reach, (0.55 + _rng_next(s) * 0.95) * scale, sin(theta) * reach)
                if part == 0:
                    self._bough(start - (end-start)*0.018, end, girth*0.26, girth*0.085, 4, theta)
                for twig in range(3):
                    var az = theta + (Float32(twig) - 1.0) * 1.18 + _rng_next(s) * 0.45
                    var tip = end + V3(cos(az) * 0.72, 0.21 + _rng_next(s) * 0.55, sin(az) * 0.72) * scale
                    if part == 0:
                        self._bough(end, tip, girth*0.095, girth*0.018, 2, az)
                    else:
                        var leaf_seed = seed * UInt32(197) + UInt32(fork * 100 + arm * 10 + twig * 2 + part)
                        var sun = part == 2
                        # Spend the leaf budget on the street canopy and the hanging garden.
                        var distant = bz < 2.0
                        var n = (19 if sun else 23) if distant else ((34 if sun else 45) if old else (8 if sun else 12))
                        var size = 0.35 * scale
                        var r = scale * (Float32(0.76) if old else Float32(0.50))
                        self._add_leaf_cluster(tip.x, tip.y + (Float32(0.19) if sun else Float32(-0.09)) * scale,
                            tip.z, r, r * 0.65, r, n, size, leaf_seed)

    def _grove(mut self, part: Int):
        self._add_tree(-10.12, 10.83, 1.55, UInt32(101), part)
        self._add_tree(10.25, 9.61, 1.22, UInt32(207), part)
        self._add_tree(4.72, 7.58, 0.420, UInt32(319), part)
        self._add_tree(-6.36, 5.02, 0.48, UInt32(411), part)
        self._add_tree(12.4, 1.40, 1.10, UInt32(629), part)
        self._add_tree(-12.0, 1.52, 1.08, UInt32(799), part)
        self._add_tree(8.60, -5.40, 1.25, UInt32(835), part)
        self._add_tree(-11.06, 5.03, 1.47, UInt32(1044), part)

    def _add_vine_curtain(mut self, x0: Float32, x1: Float32, y_top: Float32, z: Float32, count: Int, max_drop: Float32, seed: UInt32):
        """Cascading alpha-cutout botanical vine sprays draping from brick arch & balcony planters."""
        var s = seed
        for i in range(count):
            var t = Float32(i) / Float32(max(1, count - 1))
            var vx = _lerp(x0, x1, t) + (_rng_next(s) - 0.5) * 0.16
            var fall = _rng_next(s)
            var drop = max_drop * (0.08 + fall*fall*1.32)
            var vz = z + (_rng_next(s) - 0.5) * 0.046
            # Planter top botanical bush spray
            self._add_leaf_cluster(vx, y_top + 0.12, vz - 0.08, 0.20, 0.11, 0.17, 18, 0.155, seed + UInt32(i * 19 + 3))
            # The entry canopy projects past the lower planter. Stop
            # these stems at its top surface, clear of the lights below.
            if y_top == 3.75 and vx > 0.53:
                drop = min(drop,Float32(0.47))
            var beads = 12
            for b in range(beads):
                var bt = Float32(b + 1) / Float32(beads)
                var by = y_top - bt * drop
                var sway = sin(bt * 5.4 + Float32(i)) * 0.038
                # Offset the two sprays at each node so the trailing stems
                # taper into small individual leaves against the plaster.
                var fork = Float32(0.019) * (1.5 - bt)
                var sz = Float32(0.136) * (Float32(1.10) - bt * 0.53)
                var y1 = (_rng_next(s) - Float32(0.5)) * Float32(0.85)
                var y2 = y1 + Float32(1.45)
                self._add_leaf_card(vx + sway + fork, by, vz + 0.087, sz, sz * Float32(1.29), y1, Float32(0.18), 0.0, 0.25, 0.9682458)
                self._add_leaf_card(vx + sway - fork, by + 0.024, vz + 0.102, sz, sz * Float32(1.14), y2, Float32(-0.15), 0.25, 0.25, 0.93541435)

    # ------------------------------------------------------------------
    # Build Each Semantic Architectural Mesh (100% Pure Mojo!)
    # ------------------------------------------------------------------
    def _cushion(mut self, center: V3, size: V3, radius: Float32, tilt: Float32 = 0.0, dye: Int = 0):
        """Rounded upholstery with a soft crown and a small forward lean."""
        if self.collecting:
            self._occluder(center, size)
            return
        var first = Int(self.static_vert_count)
        var inner = size * 0.5 - V3(radius, radius, radius)
        var ct = cos(tilt)
        var st = sin(tilt)
        # Sample the six faces of a rounded box. Parametric grid lines follow
        # the straight seams so even the long cushions retain a round edge.
        for face in range(6):
            var axis = face // 2
            var sign = Float32(1.0) if face % 2 == 0 else Float32(-1.0)
            for row in range(6):
                for col in range(6):
                    var points = Array[V3, 4](fill=V3(0.0, 0.0, 0.0))
                    var normals = Array[V3, 4](fill=V3(0.0, 0.0, 0.0))
                    for corner in range(4):
                        var u = Float32(col + (1 if corner == 1 or corner == 2 else 0)) / 3.0 - 1.0
                        var v = Float32(row + (1 if corner > 1 else 0)) / 3.0 - 1.0
                        var q = V3(sign, u * sign, v)
                        if axis == 1:
                            q = V3(v, sign, u * sign)
                        elif axis == 2:
                            q = V3(u * sign, v, sign)
                        var edge = V3(
                            _clamp(q.x * 1.5, -1.0, 1.0) * inner.x,
                            _clamp(q.y * 1.5, -1.0, 1.0) * inner.y,
                            _clamp(q.z * 1.5, -1.0, 1.0) * inner.z,
                        )
                        var n = V3(q.x - _clamp(q.x, -0.66, 0.66),
                                   q.y - _clamp(q.y, -0.66, 0.66),
                                   q.z - _clamp(q.z, -0.66, 0.66)).normalized()
                        var ripple = 0.005*sin(u*8.0+center.z*5.0)*sin(v*6.0+center.x*4.0)
                        var t = edge + n * (radius + (1.0 - u*u) * (1.0 - v*v) * (0.027 + ripple))
                        # A continuous field in cushion coordinates keeps the
                        # folds aligned where two rounded faces meet.
                        var phase = t.x*23.0 + t.z*27.0 + center.z*5.0
                        var tuck = sin(phase+2.5*sin(t.y*9.0))*cos(t.y*15.0)
                        var loft = Float32(0.013) if dye != 0 else Float32(0.007)
                        t = t + n * (loft*tuck)
                        n = (n + V3(0.095*cos(phase),0.142*tuck,0.086*sin(phase))).normalized()
                        points[corner] = center + V3(ct*t.x - st*t.y, st*t.x + ct*t.y, t.z)
                        normals[corner] = V3(ct*n.x - st*n.y, st*n.x + ct*n.y, n.z)
                    var base = Int(self.static_vert_count)
                    if base + 4 > STATIC_MAX_VERTS or Int(self.static_idx_count) + 6 > STATIC_MAX_INDICES:
                        self.overflow = True
                        return
                    self._add_quad_uv(points[0], points[1], points[2], points[3],
                        Float32(col)*0.17, Float32(row)*0.17, Float32(col+1)*0.17, Float32(row)*0.17,
                        Float32(col+1)*0.17, Float32(row+1)*0.17, Float32(col)*0.17, Float32(row+1)*0.17)
                    for i in range(4):
                        var idx = (base + i) * 3
                        self.static_norm[idx] = normals[i].x
                        self.static_norm[idx+1] = normals[i].y
                        self.static_norm[idx+2] = normals[i].z

        # Retain a dye index per vertex while building the upholstery. The
        # lighting bake consumes it and restores a fully opaque alpha channel.
        for j in range(first,Int(self.static_vert_count)):
            self.static_rgba[j*4+3] = UInt8(dye)

    def _throw_point(self, u: Float32, v: Float32, bed: Bool) -> V3:
        # Trace an upholstered edge with an eighth-turn of eased cloth on
        # either side of the corner. Folds open out as the weight hangs free.
        var spread = Float32(0.75) if bed else Float32(0.91)
        var phase = u*39.0 + sin(u*19.0+v)*0.62 + v*1.7
        var ridge = sin(phase)*0.016 + sin(phase*1.81)*0.009
        var corner = _clamp((v-0.47)*5.0,0.0,1.0)*PI*0.5
        var hang = max(Float32(0.0),v-0.67)/0.33
        var along = min(Float32(1.0),v/0.47) - 1.0
        var depth = Float32(1.98) if bed else Float32(0.57)
        var drop = Float32(0.46) if bed else Float32(0.31)
        var r = 0.128+ridge
        var outward = along*depth + sin(corner)*r + hang*hang*(0.064+ridge)
        var height = cos(corner)*r - hang*(drop + 0.021*cos(phase) + 0.06*u)
        var side = (u-0.5)*spread + 0.042*sin(5.0*v) + 0.052*hang*(u-0.5)
        if bed:
            return V3(-0.882 + outward,4.021 + height,-1.81 + side)
        return V3(-3.666 + outward,0.731 + height,0.88 + side)

    def _throw(mut self, bed: Bool):
        if self.collecting:
            return
        for i in range(53):
            var u = Float32(i)/53.0
            var w = Float32(i+1)/53.0
            var a = self._throw_point(u,0.0,bed)
            var b = self._throw_point(w,0.0,bed)
            for j in range(17):
                var v = Float32(j)/17.0
                var t = Float32(j+1)/17.0
                var c = self._throw_point(w,t,bed)
                var d = self._throw_point(u,t,bed)
                var base = Int(self.static_vert_count)
                self._add_quad_uv(a,b,c,d,u,v,w,v,w,t,u,t)
                var stripe = i == 2 or i == 4 or i == 48 or i == 50 or j == 15
                for k in range(base,Int(self.static_vert_count)):
                    self.static_rgba[k*4+3] = UInt8(4 if stripe else (5 if bed else 3))
                a = d
                b = c

    def _pot(mut self, mesh: Int32, x: Float32, y: Float32, z: Float32, h: Float32, seed: UInt32):
        if mesh == MESH_DECOR:
            self._add_cylinder(V3(x,y,z),V3(x,y+h*0.85,z),0.32*h,0.55*h,26)
            self._add_cylinder(V3(x,y+h*0.84,z),V3(x,y+h,z),0.58*h,0.59*h,26)
            self._add_cylinder(V3(x,y+h,z),V3(x,y+h*0.67,z),0.54*h,0.48*h,26)
        elif mesh == MESH_BARK:
            self._add_icosphere_blob(x,y+0.88*h,z,0.54*h,0.055*h,0.54*h,5,23,seed)
            for j in range(5):
                var t = Float32(j)*2.4
                var tip = V3(x+cos(t)*0.43*h,y+(1.89+Float32(j)*0.22)*h,z+sin(t)*0.43*h)
                self._bough(V3(x,y+0.74*h,z),tip,0.037*h,0.013*h,4,t)
        elif mesh == MESH_FOLIAGE_BRIGHT or mesh == MESH_FOLIAGE_DARK:
            for j in range(5):
                var t = Float32(j)*2.4
                var tip = V3(x+cos(t)*0.43*h,y+(1.89+Float32(j)*0.22)*h,z+sin(t)*0.43*h)
                var k = seed + UInt32(11*j+Int(mesh))
                self._add_leaf_cluster(tip.x,tip.y,tip.z,0.55*h,0.59*h,0.54*h,30,0.49*h,k)

    def _pavilion(mut self, mesh: Int32):
        self._pot(mesh,-4.25,6.90,-1.89,0.71,UInt32(25))
        self._pot(mesh,-4.00,6.90,-1.19,0.43,UInt32(345))
        self._pot(mesh,-0.14,6.90,-1.87,0.64,UInt32(920))
        self._pot(mesh,0.58,6.90,-2.11,0.49,UInt32(143))
        self._pot(mesh,-4.11,3.43,-2.63,0.55,UInt32(73))
        self._pot(mesh,0.39,0.29,-3.27,0.51,UInt32(473))
        if mesh == MESH_TIMBER:
            for i in range(2):
                self._add_box_tiled(-2.74+Float32(i)*1.08,7.035,-0.35,0.099,0.29,0.72,1.4)
            # Slatted shade and an integrated planter along the perimeter.
            for i in range(43):
                self._add_box_tiled(-4.31+Float32(i)*0.127,8.22,-3.95,0.067,2.66,0.13,1.42)
            self._add_box_tiled(-1.63,9.56,-3.95,5.54,0.16,0.16,1.45)
            for i in range(23):
                self._add_box_tiled(-4.29+Float32(i)*0.224,9.49,-1.77,0.077,0.17,4.40,1.6)
            self._add_box_tiled(-4.29,8.19,0.36,0.15,2.70,0.15,1.46)
            self._add_box_tiled(-1.69,9.38,0.36,5.35,0.14,0.17,1.45)
            self._add_box_tiled(-1.65,7.14,-3.38,5.64,0.49,0.47,1.32)
        elif mesh == MESH_FOLIAGE_BRIGHT:
            for i in range(18):
                self._add_leaf_cluster(-4.30+Float32(i)*0.311,7.57,-3.42,0.36,0.43,0.30,38,0.30,UInt32(1240+i))
        elif mesh == MESH_DECOR:
            self._add_cylinder(V3(-2.21,7.26,-0.35),V3(-2.21,7.39,-0.35),0.09,0.231,24)
            self._add_cylinder(V3(-2.21,7.39,-0.35),V3(-2.21,7.26,-0.35),0.222,0.079,24)
            for i in range(2):
                var x = Float32(-2.71)+Float32(i)*1.01
                self._add_cylinder(V3(x,7.26,-0.37),V3(x,7.38,-0.37),0.045,0.068,20)
        elif mesh == MESH_FABRIC:
            self._throw(False)
            self._throw(True)
            self._cushion(V3(-3.28,7.70,-1.99),V3(0.41,0.41,0.18),0.075,0.17,1)
            self._cushion(V3(-1.16,7.72,-1.99),V3(0.46,0.43,0.19),0.073,-0.06,2)
            for i in range(2):
                self._cushion(V3(-2.35+Float32(i),4.37,-3.28),V3(0.84,0.55,0.21),0.093,0.02,1+i)

    def _shade(mut self, x: Float32, y: Float32, z: Float32, size: Float32, mesh: Int32):
        """Open basket in two layers of bent cane with a suspended opal lamp."""
        if mesh == MESH_STEEL:
            self._add_cylinder(V3(x,y,z), V3(x,6.55,z), 0.009, 0.009, 6)
        elif mesh == MESH_EMISSIVE:
            self._add_icosphere_blob(x,y-0.37*size,z,0.076,0.105,0.076,8,12,UInt32(25))
        elif mesh == MESH_DECOR:
            for level in range(16):
                var t = Float32(level) / 15.0
                var r = (0.095 + 0.29 * sin(t * 1.72)) * size
                var h = y - t * 0.72 * size
                for i in range(32):
                    var a = Float32(i) * (TWO_PI / 32.0)
                    var b = Float32(i+1) * (TWO_PI / 32.0)
                    var p = V3(x + r*cos(a), h, z + r*sin(a))
                    var q = V3(x + r*cos(b), h, z + r*sin(b))
                    self._add_cylinder(p, q, 0.008, 0.008, 4)
                    if level > 0:
                        var t0 = Float32(level-1) / 15.0
                        var r0 = (0.095 + 0.29 * sin(t0 * 1.72)) * size
                        var prior = V3(x + r0*cos(a), y - t0 * 0.72 * size, z + r0*sin(a))
                        self._add_cylinder(prior, p, 0.007, 0.007, 4)

    def _rear_slab(mut self, radius: Float32, y: Float32, h: Float32, tile: Float32):
        # z = -4.12 to -1.10 is open over the treads. The rear landing
        # connects both sides of the flight to the passage along the east wall.
        self._add_box_tiled((2.51-radius)*0.5,y,-2.61,radius+2.51,h,3.02,tile)
        self._add_box_tiled((3.99+radius)*0.5,y,-2.61,radius-3.99,h,3.02,tile)
        self._add_box_tiled(0.0,y,(-4.12-radius)*0.5,2.0*radius,h,radius-4.12,tile)

    def _staircase(mut self, mesh: Int32):
        for flight in range(2):
            var y0 = Float32(0.285) if flight == 0 else Float32(3.40)
            var y1 = Float32(3.40) if flight == 0 else Float32(6.895)
            if mesh == MESH_STEEL or mesh == MESH_TIMBER:
                for side in range(2):
                    var x = 2.62+Float32(side)*1.26
                    if mesh == MESH_STEEL:
                        self._add_cylinder(V3(x,y0+0.04,-0.49),V3(x,y1-0.095,-4.12),0.054,0.054,9)
                        # Fixed guard at the side of the upper floor opening.
                        self._add_cylinder(V3(x,y1+0.93,-4.1),V3(x,y1+0.93,-1.1),0.027,0.027,8)
                    else:
                        self._add_cylinder(V3(x,y0+1.05,-0.49),V3(x,y1+0.94,-4.12),0.034,0.034,10)
            for i in range(16):
                var z = -0.6025-Float32(i)*0.225
                var y = _lerp(y0,y1,Float32(i+1)*0.0625)
                if mesh == MESH_TIMBER:
                    self._add_box_tiled(3.25,y-0.043,z,1.36,0.086,0.235,1.45)
                elif mesh == MESH_STEEL:
                    for side in range(2):
                        var x = 2.62+Float32(side)*1.26
                        self._add_box_tiled(x,y+0.43,z,0.019,0.995,0.019,1.0)
                        self._add_box_tiled(2.49+Float32(side)*1.52,y1+0.46,-1.14-Float32(i)*0.194,0.021,0.942,0.021,1.0)
                elif mesh == MESH_EMISSIVE and i%3 == 1:
                    self._add_box_tiled(3.25,y-0.075,z+0.12,1.02,0.010,0.01,1.0)
            if mesh == MESH_STEEL:
                self._add_box_tiled(3.25,y1+0.932,-1.085,1.56,0.041,0.033,1.0)
                for i in range(9):
                    self._add_box_tiled(2.495+Float32(i)*0.189,y1+0.46,-1.085,0.021,0.943,0.021,1.0)
        if mesh == MESH_STONE:
            self._add_box_tiled(4.849,3.42,-2.60,0.099,6.28,4.51,1.61)
        elif mesh == MESH_TIMBER:
            for i in range(24):
                self._add_box_tiled(2.025,3.42,0.41-Float32(i)*0.182,0.09,6.26,0.064,1.1)
            for i in range(6):
                self._add_box_tiled(2.25+Float32(i)*0.46,6.93,-4.88,0.076,0.31,0.097,1.0)

    def _street_return(mut self, mesh: Int32):
        # Complete the reverse shot from the balcony with the opposite street,
        # offset window reveals and a tree line beyond the pavement.
        if mesh == MESH_STONE:
            self._add_box_tiled(0.0,0.08,21.46,48.0,0.18,2.05,1.93)
        elif mesh == MESH_STREET:
            self._add_box_tiled(0.0,-0.062,26.0,48.0,0.10,11.4,1.54)
        for house in range(6):
            var x = Float32(house)*8.45 - 21.125
            var z = 26.13+_hash2(house,1,UInt32(179))*1.61
            var h = 4.5+_hash2(house,1,UInt32(70))*3.75
            if mesh == MESH_STUCCO:
                self._add_box_tiled(x,h*0.5,z+1.53,8.25,h,3.08,2.13)
                self._add_box_tiled(x,h+0.04,z+1.36,8.42,0.09,3.82,2.4)
                self._add_box_tiled(x,0.74,23.01,8.42,1.49,0.32,2.31)
                self._add_box_tiled(x,1.54,23.00,8.44,0.105,0.41,1.4)
                self._add_box_tiled(x,h-2.83,z-0.48,7.65,0.18,1.42,1.9)
                self._add_box_tiled(x-0.96,h-2.53,z-1.042,5.75,0.52,0.25,1.9)
                for i in range(3):
                    self._add_box_tiled(x-3.86+Float32(i)*3.86,0.54*h,z-0.41,0.29,h*0.91,0.94,1.52)
            elif mesh == MESH_BRICK:
                var accent = Float32(-2.73) if house%2 == 0 else Float32(2.46)
                self._add_box_tiled(x+accent,0.52*h,z-1.14,1.48,1.04*h,0.32,1.41)
                self._add_box_tiled(x+0.8,1.10,22.70,0.72,2.20,0.54,1.31)
            elif mesh == MESH_TIMBER:
                for i in range(13):
                    self._add_box_tiled(x+1.40+Float32(i)*0.144,1.0,22.76,0.12,2.0,0.10,1.2)
                self._add_box_tiled(x,h-0.09,z-0.43,7.97,0.10,1.46,1.55)
                for i in range(11):
                    var sx = x-1.52+Float32(i)*0.135
                    self._add_box_tiled(sx,h-1.40,z-0.56,0.052,2.62,0.16,1.0)
            elif mesh == MESH_GLASS or mesh == MESH_STEEL:
                for i in range(4):
                    var wx = x-2.88+1.88*Float32(i)
                    if mesh == MESH_GLASS:
                        self._add_box_tiled(wx,h-1.72,z-0.11,1.30,1.68,0.04,1.0)
                    else:
                        self._add_box_tiled(wx,h-1.72,z-0.055,1.36,1.74,0.05,1.0)
                        self._add_box_tiled(wx,h-0.82,z-0.21,1.51,0.091,0.42,1.0)
                        self._add_box_tiled(wx,h-1.72,z-0.17,0.042,1.67,0.046,1.0)
            elif mesh == MESH_BARK:
                self._bough(V3(x,-0.20,22.29),V3(x-0.29,3.76,22.45),0.25,0.13,6,Float32(house))
                for j in range(5):
                    var a = Float32(j)*2.4
                    self._bough(V3(x-0.29,3.76,22.45),V3(x+1.35*cos(a),5.28,22.45+1.35*sin(a)),0.13,0.034,3,a)
            elif mesh == MESH_FOLIAGE_DARK or mesh == MESH_FOLIAGE_BRIGHT:
                for j in range(5):
                    var a = Float32(j)*2.4
                    var seed = UInt32(house*5+j+314)
                    var top = 5.17+1.31*_hash2(house,j,seed) + 0.42*cos(Float32(house)*1.7)
                    var cx = x+1.35*cos(a)
                    var cz = 22.45+1.35*sin(a)
                    if mesh == MESH_FOLIAGE_DARK:
                        self._add_icosphere_blob(cx,top,cz,1.75,1.30,1.65,7,10,seed)
                        self._add_leaf_cluster(x-3.33+Float32(j)*0.79,0.67,22.37,0.58,0.45,0.41,23,0.40,seed)
                    else:
                        self._add_leaf_cluster(cx,top,cz,2.08,1.70,2.0,50,0.58,seed)
                        self._add_leaf_cluster(x-3.14+Float32(j)*0.83,h-2.16,z-1.14,0.55,0.32,0.44,16,0.37,seed)

    def _fittings(mut self, mesh: Int32):
        # Hand-thrown tableware, brass reading light and a few clothbound books.
        if mesh == MESH_FABRIC:
            for i in range(6):
                var x = Float32(-2.41)+Float32(i%3)*0.81
                var z = Float32(-3.17)+Float32(i//3)*0.64
                self._add_icosphere_blob(x,1.032,z,0.155,0.016,0.155,5,21,UInt32(481+i))
            self._cushion(V3(-2.54,3.84,3.58),V3(0.48,0.101,0.45),0.042,0.0,1)
            self._cushion(V3(-2.54,4.065,3.38),V3(0.50,0.49,0.097),0.043,0.0,1)
        elif mesh == MESH_DECOR:
            for i in range(6):
                var x = Float32(-2.41)+Float32(i%3)*0.81+0.185
                var z = Float32(-3.09)+Float32(i//3)*0.48
                self._add_cylinder(V3(x,1.02,z),V3(x,1.124,z),0.034,0.045,14)
                self._add_cylinder(V3(x,1.124,z),V3(x,1.027,z),0.040,0.030,14)
            for i in range(4):
                var x = -2.54+Float32(i%2)*0.39-0.195
                var z = 3.58+Float32(i//2)*0.34-0.17
                self._add_cylinder(V3(x,3.40,z),V3(x,3.822,z),0.022,0.017,8)
            for i in range(3):
                self._add_box_tiled(-3.22+Float32(i)*0.013,4.184+Float32(i)*0.047,3.83,0.35,0.041,0.265,1.0)
            self._add_cylinder(V3(-1.91,4.16,3.91),V3(-1.91,4.193,3.91),0.109,0.109,18)
            self._add_cylinder(V3(-1.91,4.18,3.91),V3(-1.91,4.56,3.91),0.012,0.011,8)
            self._add_cylinder(V3(-1.91,4.515,3.91),V3(-1.91,4.618,3.91),0.163,0.046,24)
            for i in range(4):
                var a = Float32(i)*1.571
                self._add_icosphere_blob(-2.44+0.083*cos(a),0.802,1.65+0.083*sin(a),0.064,0.068,0.064,7,12,UInt32(889+i))
            for i in range(2):
                var z = Float32(-0.92)+Float32(i)*3.84
                self._add_cylinder(V3(-4.11,0.29,z),V3(-4.11,0.36,z),0.21,0.17,24)
                self._add_cylinder(V3(-4.11,0.83,z),V3(-4.11,0.68,z),0.29,0.27,24)
        elif mesh == MESH_EMISSIVE:
            self._add_icosphere_blob(-1.91,4.509,3.91,0.09,0.032,0.09,6,12,UInt32(678))
        elif mesh == MESH_BARK:
            for i in range(2):
                var z = Float32(-0.92)+Float32(i)*3.84
                self._add_icosphere_blob(-4.11,0.787,z,0.291,0.04,0.291,4,16,UInt32(771+i))

    def _atrium(mut self, mesh: Int32):
        self._shade(-2.90, 3.35, 1.50, 1.08, mesh)
        self._shade(-2.39, 3.11, 2.35, 0.78, mesh)
        self._shade(-3.15, 2.91, 0.48, 0.78, mesh)
        if mesh == MESH_TIMBER or mesh == MESH_STUCCO:
            # Slabs surround the double-height lounge, leaving a gallery walk
            # along the arched window. Keep the ceiling and its finish aligned.
            var wood = mesh == MESH_TIMBER
            var y = Float32(3.375) if wood else Float32(3.22)
            var h = Float32(0.05) if wood else Float32(0.26)
            var tile = Float32(1.25) if wood else Float32(2.4)
            self._rear_slab(5.10,y,h,tile)
            self._add_box_tiled(-0.04,y,4.18,10.10,h,1.80,tile)
            self._add_box_tiled(2.35,y,1.09,5.32,h,4.38,tile)
            if wood:
                self._add_box_tiled(-2.58,6.53,1.24,4.42,0.10,4.60,tile)
                self._add_box_tiled(-4.10,0.45,1.02,0.96,0.18,2.97,tile)
                self._add_box_tiled(-2.00,0.45,3.47,3.05,0.18,0.96,tile)
                self._add_box_tiled(-2.52,0.51,1.65,1.26,0.34,0.97,tile)
                self._add_box_tiled(-1.52,0.45,1.65,0.52,0.20,0.86,tile)
                for i in range(22):
                    self._add_box_tiled(-4.65,3.4,-1.24+Float32(i)*0.044,0.06,6.0,0.036,tile)
        elif mesh == MESH_FABRIC:
            self._add_box_tiled(-2.44,0.305,1.83,4.08,0.031,4.06,1.13)
            for i in range(3):
                var z = Float32(0.035) + Float32(i) * 0.986
                var x = Float32(-3.01) + Float32(i) * 1.01
                self._cushion(V3(-4.04,0.661,z), V3(0.90,0.252,0.978),0.081)
                self._cushion(V3(-4.36,1.008,z), V3(0.24,0.50,0.973),0.085,0.14)
                self._cushion(V3(x,0.661,3.46), V3(1.00,0.252,0.92),0.083)
                self._cushion(V3(x,1.01,3.77), V3(0.99,0.49,0.24),0.087)
            self._cushion(V3(-4.065,1.01,0.07), V3(0.19,0.46,0.50),0.091,0.36,1)
            self._cushion(V3(-4.09,0.973,2.19), V3(0.18,0.45,0.47),0.079,0.21,2)
            self._cushion(V3(-4.045,0.962,1.77), V3(0.19,0.386,0.414),0.086,0.29)
            self._cushion(V3(-4.012,0.95,-0.203), V3(0.204,0.404,0.395),0.088,0.33)
            self._cushion(V3(-1.32,0.96,3.56), V3(0.49,0.41,0.19),0.087,-0.15,1)
            self._cushion(V3(-1.52,0.52,1.65), V3(0.69,0.36,0.99),0.045)
            for i in range(2):
                self._cushion(V3(-2.40+Float32(i)*1.1,4.21,-3.07), V3(0.95,0.24,0.53),0.096)
            for i in range(15):
                var x = Float32(-4.45) + Float32(i)*0.071
                self._add_cylinder(V3(x,0.33,4.15),V3(x,3.06,4.15),0.056,0.047,9)
            # Translucent curtains sit behind the front mullions of the study.
            for i in range(39):
                var x = Float32(-4.13) + Float32(i)*0.08
                self._add_cylinder(V3(x,3.41,4.38),V3(x,6.56,4.38),0.054,0.046,9)
        elif mesh == MESH_STEEL:
            for i in range(20):
                self._add_box_tiled(-4.62 + Float32(i)*0.22,3.88,3.31,0.021,1.02,0.022,1.0)
                self._add_box_tiled(-4.62 + Float32(i)*0.22,3.88,-1.12,0.021,1.02,0.022,1.0)
                self._add_box_tiled(-0.26,3.88,-1.0 + Float32(i)*0.22,0.021,1.02,0.022,1.0)
            self._add_box_tiled(-2.49,4.39,3.31,4.31,0.045,0.045,1.0)
            self._add_box_tiled(-2.49,4.39,-1.12,4.31,0.045,0.045,1.0)
            self._add_box_tiled(-0.26,4.39,1.10,0.045,0.045,4.47,1.0)
            self._add_box_tiled(-1.52,0.74,1.72,0.36,0.046,0.25,1.0)
        elif mesh == MESH_STONE:
            self._add_box_tiled(-4.65,3.41,1.31,0.33,6.34,5.86,1.60)
            # Quoins tie the limestone feature wall to the window reveal.
            self._add_box_tiled(-4.69,1.69,4.37,0.51,2.88,0.31,1.60)
        elif mesh == MESH_DECOR:
            self._add_box_tiled(-1.49,0.786,1.72,0.34,0.044,0.25,1.0)
            self._add_cylinder(V3(-2.44,0.68,1.65), V3(-2.44,0.84,1.65), 0.07,0.23,32)
            self._add_cylinder(V3(-2.44,0.84,1.65), V3(-2.44,0.68,1.65), 0.225,0.06,32)
            self._add_cylinder(V3(-2.0,0.68,1.36), V3(-2.0,0.79,1.36), 0.054,0.068,20)
            for i in range(2):
                var z = Float32(-0.92)+Float32(i)*3.84
                self._add_cylinder(V3(-4.11,0.29,z), V3(-4.11,0.78,z), 0.15,0.31,24)
                self._add_cylinder(V3(-4.11,0.75,z), V3(-4.11,0.83,z), 0.33,0.33,24)
                self._add_cylinder(V3(-4.11,0.78,z), V3(-4.11,1.81,z), 0.023,0.012,7)
        elif mesh == MESH_FOLIAGE_DARK or mesh == MESH_FOLIAGE_BRIGHT:
            for i in range(2):
                var z = Float32(-0.92)+Float32(i)*3.84
                for j in range(4):
                    self._add_leaf_cluster(-4.11,1.1+Float32(j)*0.33,z,0.32,0.30,0.40,29,0.236,UInt32(100+i*8+j+Int(mesh)*113))
            for i in range(28):
                self._add_leaf_cluster(-4.49,0.50+Float32(i)*0.216,-0.81,0.26,0.336,0.49,48,0.324,UInt32(801+i+Int(mesh)*29))

    def build_static_mesh(mut self, mesh_id: Int32) -> Int32:
        self._reset_mesh()
        if mesh_id == MESH_FABRIC:
            for j in range(STATIC_MAX_VERTS):
                self.static_rgba[4*j+3] = 0
        self._atrium(mesh_id)
        self._pavilion(mesh_id)
        self._fittings(mesh_id)
        self._staircase(mesh_id)
        self._street_return(mesh_id)

        if mesh_id == MESH_BRICK:
            var tile = Float32(1.30)
            # 1. Left double-height brick arch facade bay
            self._add_brick_arch_facade(tile)
            # 2. Iconic right-side sweeping curved vertical brick fin!
            self._add_curved_brick_fin(tile)
            # 3. Street-level brick gate pier beside "13" compound wall
            self._add_box_tiled(0.38, 1.15, 7.65, 1.55, 2.30, 0.46, tile)
            self._add_box_tiled(-4.95, 1.55, 5.20, 0.42, 3.10, 0.42, tile)
            # 4. Rooftop parapet planter brick wall
            self._add_box_tiled(4.70, 5.0, 3.89, 0.45, 3.45, 1.12, tile)

        elif mesh_id == MESH_STUCCO:
            var tile = Float32(2.4)
            # Main 3-story structural stucco volumes & interior room slabs/walls
            # Ground floor slab & ceiling
            self._add_box_tiled(0.0, 0.12, 0.0, 10.6, 0.24, 10.8, tile)
            # First floor ceiling / Roof terrace floor
            self._rear_slab(5.10,6.72,0.28,tile)
            self._add_box_tiled(0.0,6.72,1.47,10.2,0.28,5.14,tile)
            self._add_box_tiled(2.39, 6.72, 4.51, 5.42, 0.28, 1.14, tile)
            # Exterior back wall (z = -5.1) & right side wall (x = 5.05) & left rear wall (x = -5.05)
            self._add_box_tiled(0.0, 3.55, -5.10, 10.4, 6.90, 0.30, tile)
            self._add_box_tiled(5.05, 3.55, -0.40, 0.30, 6.90, 9.60, tile)
            self._add_box_tiled(-5.05, 3.55, -2.50, 0.30, 6.90, 5.40, tile)
            # Front recessed white stucco bays (center first floor & ground entry surround)
            self._add_box_tiled(0.40, 4.97, 3.25, 1.36, 3.24, 0.24, tile)
            self._add_box_tiled(3.95, 1.65, 3.95, 2.20, 3.10, 0.28, tile)
            self._add_box_tiled(0.25, 1.65, 4.25, 1.25, 3.10, 0.28, tile)
            # Two plaster planters in front of the dark slab edges.
            self._add_box_tiled(1.13, 7.24, 4.91, 2.83, 0.76, 0.46, tile)
            self._add_box_tiled(1.10, 3.53, 4.96, 2.80, 0.38, 0.33, tile)
            # Fine vertical joints in the precast balcony facing.
            for i in range(16):
                self._add_box_tiled(-4.083+Float32(i)*0.198,3.79,5.407,0.182,0.879,0.078,2.40)
            # Left arch planter crisp white parapet box
            self._add_box_tiled(-2.60, 3.78, 5.18, 3.18, 1.08, 0.42, tile)
            # Interior architectural partition walls (living/dining divider & stairwell spine)
            self._add_box_tiled(1.85, 1.65, -1.65, 0.24, 3.05, 4.60, tile)
            self._add_box_tiled(1.85, 5.00, -1.65, 0.24, 3.25, 4.60, tile)
            # Street compound perimeter wall (left side with arched doorway niche!)
            self._add_box_tiled(-6.315, 0.79, 7.39, 6.37, 1.58, 0.30, tile)
            # A recessed pedestrian gate with a round head and plaster reveal.
            self._add_box_tiled(-2.53, 1.05, 7.40, 1.34, 2.10, 0.19, tile)
            for side in range(2):
                self._add_box_tiled(-3.08 + Float32(side) * 1.10, 1.05, 7.65, 0.28, 2.10, 0.34, tile)
            for i in range(24):
                var a = PI * (1.0 - Float32(i) / 24.0)
                var b = PI * (1.0 - Float32(i + 1) / 24.0)
                var x0 = Float32(-2.53) + cos(a) * 0.41
                var x1 = Float32(-2.53) + cos(b) * 0.41
                var y0 = Float32(1.32) + sin(a) * 0.41
                var y1 = Float32(1.32) + sin(b) * 0.41
                self._add_quad_uv(V3(x0,y0,7.82), V3(x1,y1,7.82), V3(x1,2.10,7.82), V3(x0,2.10,7.82),
                    x0,y0, x1,y1, x1,2.1, x0,2.1)
                self._add_quad_uv(V3(x0,y0,7.49), V3(x1,y1,7.49), V3(x1,y1,7.82), V3(x0,y0,7.82),
                    0.0,0.0, 0.02,0.0, 0.02,0.28, 0.0,0.28)
            self._add_box_tiled(-2.53, 2.08, 7.65, 0.84, 0.04, 0.34, tile)
            self._add_box_tiled(-1.095, 1.05, 7.65, 1.53, 2.10, 0.34, tile)
            self._add_box_tiled(-9.40, 1.05, 2.20, 0.32, 2.10, 11.2, tile)
            self._add_box_tiled(5.12, 0.89, 0.12, 0.23, 1.77, 8.98, tile)
            self._add_box_tiled(4.99, 0.92, 6.22, 0.24, 1.84, 3.21, tile)
            self._add_box_tiled(9.58, 0.85, -8.16, 16.1, 1.70, 0.26, tile)
            # Neighboring street architecture
            self._add_box_tiled(-13.8, 2.70, -2.5, 7.6, 5.4, 11.0, tile)
            self._add_box_tiled(-15.91, 1.23, 7.35, 13.10, 2.46, 0.31, tile)
            self._add_box_tiled(-18.5, 2.72, 0.58, 12.5, 5.44, 9.21, tile)
            self._add_box_tiled(17.4, 2.65, -6.0, 6.2, 5.30, 7.0, tile)
            # Roof terrace rear parapet wall
            self._add_box_tiled(0.0, 7.35, -4.95, 10.0, 1.10, 0.28, tile)
            self._add_box_tiled(-4.95, 7.35, -0.41, 0.28, 1.10, 9.18, tile)

        elif mesh_id == MESH_TIMBER:
            var tile = Float32(1.25)
            # Warm teak architectural soffits (cantilevered roof terrace + first-floor + entry overhang!)
            self._add_box_tiled(1.35, 9.72, 0.30, 6.65, 0.14, 9.50, tile)
            self._add_box_tiled(2.30, 6.52, 3.18, 5.10, 0.12, 3.80, tile)
            self._add_box_tiled(2.85, 3.06, 4.45, 4.4, 0.12, 2.2, tile)
            # Wrap the exposed edge of the entry canopy in a continuous rail.
            self._add_box_tiled(2.85, 3.06, 5.57, 4.44, 0.14, 0.045, tile)
            # Rooftop pavilion vertical timber privacy slat screen (signature feature!)
            for si in range(34):
                var sx = Float32(0.15) + Float32(si) * 0.116
                self._add_box_tiled(sx, 8.27, 3.56, 0.065, 2.76, 0.14, tile)
            # Grand solid teak front entry door
            self._add_box_tiled(0.96, 1.66, 3.98, 0.10, 2.76, 1.05, tile)
            for i in range(24):
                self._add_box_tiled(-4.35 + Float32(i) * 0.15, 1.72, 4.71, 0.055, 2.70, 0.12, tile)
            # Ground floor & First floor warm oak interior flooring
            self._add_box_tiled(-0.2, 0.26, -0.3, 9.8, 0.05, 9.4, tile)
            self._rear_slab(4.80,6.87,0.05,tile)
            self._add_box_tiled(0.0,6.87,1.75,9.60,0.05,5.7,tile)
            # Shaded timber slats behind the portico, with an open entry reveal.
            for i in range(15):
                self._add_box_tiled(3.25, 0.38 + Float32(i) * 0.071, 4.26, 1.58, 0.054, 0.15, tile)
            # Dining table & benches (Ground rear)
            self._add_box_tiled(-1.60, 0.98, -2.85, 2.25, 0.08, 1.05, tile)
            self._add_box_tiled(-2.50, 0.62, -2.85, 0.10, 0.72, 0.85, tile)
            self._add_box_tiled(-0.70, 0.62, -2.85, 0.10, 0.72, 0.85, tile)
            # First floor Master platform bed + Arch study desk
            self._add_box_tiled(-1.85, 3.60, -2.45, 2.30, 0.34, 2.20, tile)
            self._add_box_tiled(-2.60, 4.12, 3.84, 2.10, 0.08, 0.64, tile)
            for i in range(2):
                self._add_box_tiled(-3.56 + Float32(i)*1.92, 3.74, 3.84, 0.092, 0.68, 0.64, tile)
            # Dining chairs and a fluted cabinet with a floating shelf.
            for i in range(3):
                var x = Float32(-2.41) + Float32(i)*0.81
                for j in range(2):
                    var z = Float32(-3.64) + Float32(j)*1.58
                    self._add_box_tiled(x,0.727,z,0.48,0.069,0.47,tile)
                    self._add_box_tiled(x,0.95,z+Float32(j)*0.45-0.225,0.48,0.50,0.05,tile)
                    for k in range(4):
                        self._add_box_tiled(x-0.19+Float32(k%2)*0.38,0.49,z-0.18+Float32(k//2)*0.36,0.046,0.41,0.046,tile)
            self._add_box_tiled(-1.48,0.735,-4.56,4.15,0.90,0.60,tile)
            self._add_box_tiled(-1.48,2.15,-4.77,4.15,0.07,0.35,tile)
            for i in range(47):
                self._add_box_tiled(-3.51+Float32(i)*0.088,0.735,-4.23,0.049,0.90,0.07,tile)
            # Bedside cabinets and slatted headboard.
            for i in range(45):
                self._add_box_tiled(-3.80+Float32(i)*0.089,4.78,-3.76,0.062,2.81,0.13,tile)
            for i in range(2):
                self._add_box_tiled(-3.36+Float32(i)*3.02,3.716,-3.07,0.58,0.62,0.62,tile)
            # Rooftop built-in teak lounge bench & low table
            self._add_box_tiled(-2.20, 7.12, -1.80, 3.20, 0.42, 0.95, tile)
            self._add_box_tiled(-2.20, 7.22, -0.35, 1.50, 0.08, 0.85, tile)

        elif mesh_id == MESH_STEEL:
            var tile = Float32(1.0)
            # Recessed windows, fascia and projecting lintels on the side return.
            for level in range(2):
                for wi in range(3):
                    var y = 1.89 + Float32(level) * 3.2
                    var z = 2.22 - Float32(wi) * 2.88
                    self._add_box_tiled(5.211, y, z, 0.042, 1.89, 1.43, tile)
                    self._add_box_tiled(5.26, y + 0.98, z, 0.19, 0.064, 1.60, tile)
                    self._add_box_tiled(5.274, y, z, 0.075, 1.89, 0.047, tile)
            for wi in range(3):
                var win = -11.17 - Float32(wi)*2.46
                self._add_box_tiled(win,3.64,3.04,1.76,1.24,0.12,tile)
                self._add_box_tiled(win,4.30,3.13,2.01,0.085,0.33,tile)
                self._add_box_tiled(win,3.64,3.16,0.036,1.23,0.04,tile)
            # Two individual call buttons with brass centres.
            for i in range(2):
                self._add_box_tiled(0.91,1.02+Float32(i)*0.27,7.906,0.144,0.20,0.067,tile)
            self._add_box_tiled(1.06,1.55,4.36,0.046,0.61,0.061,tile)
            self._add_box_tiled(1.75,3.59,5.195,2.58,0.043,0.067,tile)
            self._add_box_tiled(-2.53, 0.89, 7.53, 0.84, 1.78, 0.035, tile)
            self._add_box_tiled(-2.65, 3.17, 5.38, 3.40, 0.16, 0.25, tile)
            for i in range(2):
                self._add_cylinder(V3(-2.36+Float32(i)*1.52,2.29,-2.85),V3(-2.36+Float32(i)*1.52,3.10,-2.85),0.009,0.009,6)
                self._add_cylinder(V3(-3.15+Float32(i)*2.60,4.63,-3.15),V3(-3.15+Float32(i)*2.60,6.58,-3.15),0.009,0.009,6)
            # Structural charcoal steel fascia beams between every floor + cantilevered roof edge!
            # Project the steel 3 cm past the edge of the floor. Coplanar
            # faces on the slab and fascia otherwise flicker from the street.
            self._add_box_tiled(0.0, 3.24, 4.95, 10.5, 0.28, 0.32, tile)
            self._add_box_tiled(2.34, 6.72, 5.04, 5.24, 0.22, 0.20, tile)
            self._add_box_tiled(1.35, 9.86, 0.30, 6.78, 0.14, 9.62, tile)
            # Rooftop pavilion slender steel support columns
            self._add_box_tiled(-1.25, 8.30, 4.25, 0.18, 3.10, 0.18, tile)
            self._add_box_tiled(4.25, 8.30, 4.25, 0.18, 3.10, 0.18, tile)
            self._add_box_tiled(-1.25, 8.30, -3.95, 0.18, 3.10, 0.18, tile)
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
            self._add_box_tiled(-2.60, 6.51, 4.58, 3.45, 0.06, 0.06, tile)
            # Folded metal coping and projecting shadow gaps on the plaster planters.
            self._add_box_tiled(1.16, 7.70, 4.91, 2.91, 0.16, 0.51, tile)
            self._add_box_tiled(1.15, 6.86, 5.07, 2.90, 0.17, 0.22, tile)
            self._add_box_tiled(1.15, 3.724, 5.06, 2.90, 0.045, 0.15, tile)
            self._add_box_tiled(-2.60, 3.255, 5.394, 3.21, 0.105, 0.14, tile)
            self._add_box_tiled(1.49, 9.49, 3.62, 5.83, 0.22, 0.24, tile)
            self._add_box_tiled(2.85, 3.163, 5.557, 4.44, 0.07, 0.081, tile)
            for i in range(3):
                self._add_box_tiled(1.08 + Float32(i) * 0.79, 4.93, 3.37, 0.055, 3.15, 0.08, tile)
            for i in range(3):
                self._add_box_tiled(2.34 + Float32(i) * 0.80, 1.86, 4.16, 0.06, 2.42, 0.09, tile)
            self._add_box_tiled(3.14, 2.32, 4.16, 1.66, 0.05, 0.08, tile)
            # First floor balcony glass balustrade top handrail & posts
            self._add_box_tiled(1.15, 4.48, 4.46, 3.10, 0.05, 0.06, tile)
            self._add_box_tiled(-0.35, 3.92, 4.46, 0.05, 1.15, 0.05, tile)
            self._add_box_tiled(2.65, 3.92, 4.46, 0.05, 1.15, 0.05, tile)
            # Courtyard sliding glass door frames
            self._add_box_tiled(2.15, 1.70, 4.10, 0.06, 2.85, 0.08, tile)
            self._add_box_tiled(3.85, 1.70, 4.10, 0.06, 2.85, 0.08, tile)
            # Cast house numbers, raised clear of the plaster.
            self._add_box_tiled(-1.10,1.46,7.855,0.052,0.319,0.045,tile)
            self._add_cylinder(V3(-1.17,1.54,7.855),V3(-1.10,1.61,7.855),0.025,0.025,8)
            for j in range(2):
                var y = 1.387 + Float32(j)*0.149
                for i in range(15):
                    var a = (Float32(i)/15.0-0.5)*4.45
                    var b = (Float32(i+1)/15.0-0.5)*4.45
                    self._add_cylinder(V3(-0.933+0.074*cos(a),y+0.079*sin(a),7.855),
                                       V3(-0.933+0.074*cos(b),y+0.079*sin(b),7.855),0.023,0.023,8)

        elif mesh_id == MESH_STONE:
            var tile = Float32(1.8)
            # Front entry steps & driveway stone patio apron
            self._add_box_tiled(1.55, 0.14, 5.45, 2.10, 0.28, 1.35, tile)
            self._add_box_tiled(1.55, 0.28, 4.95, 1.95, 0.24, 0.65, tile)
            self._add_box_tiled(1.65, 0.04, 7.00, 4.60, 0.08, 3.20, tile)
            # Sidewalk curb along street
            self._add_box_tiled(0.0, 0.077, 8.70, 42.0, 0.17, 1.00, tile)
            for i in range(76):
                self._add_box_tiled(-20.0 + Float32(i) * 0.55, 0.082, 9.36, 0.542, 0.18, 0.32, tile)
            self._add_box_tiled(-2.53, 0.128, 7.86, 1.06, 0.24, 0.80, tile)
            self._add_box_tiled(-1.75, 2.105, 7.65, 2.90, 0.055, 0.41, tile)
            self._add_box_tiled(0.38, 2.31, 7.65, 1.62, 0.063, 0.51, tile)
            # A low limestone edge contains the two banks of ferns.
            for i in range(11):
                self._add_box_tiled(-8.8+Float32(i)*0.51,0.174,8.41,0.505,0.147,0.12,tile)
            for i in range(6):
                self._add_box_tiled(4.54+Float32(i)*0.42,0.145,8.06,0.414,0.29,0.12,tile)

        elif mesh_id == MESH_STREET:
            var tile = Float32(1.54)
            # Textured street asphalt & surrounding lot ground plane
            self._add_box_tiled(0.0, -0.05, 14.5, 48.0, 0.10, 12.0, tile)
            self._add_box_tiled(0.0, -0.06, -1.0, 48.0, 0.10, 22.0, tile)

        elif mesh_id == MESH_FABRIC:
            var tile = Float32(1.0)
            # First floor Master bed mattress, linen duvet & headboard
            self._cushion(V3(-1.85,3.92,-2.45), V3(2.10,0.32,2.02),0.113)
            self._add_box_tiled(-1.85, 4.45, -3.50, 2.35, 1.15, 0.16, tile)
            # Rooftop lounge cushions
            for i in range(3):
                var x = Float32(i) - 3.20
                self._cushion(V3(x,7.42,-1.80),V3(0.99,0.18,0.85),0.073)
                self._cushion(V3(x,7.68,-2.23),V3(0.99,0.61,0.19),0.073)

        elif mesh_id == MESH_GLASS:
            var tile = Float32(2.0)
            for i in range(3):
                self._add_box_tiled(-11.17 - Float32(i)*2.46,3.64,3.116,1.70,1.18,0.019,tile)
            # Double-height arched window glass pane
            self._add_box_tiled(-2.60, 5.25, 4.55, 3.38, 3.05, 0.04, tile)
            # First-floor glass balcony balustrade
            self._add_box_tiled(1.15, 4.00, 4.58, 3.05, 1.05, 0.04, tile)
            # Ground-floor courtyard glass sliding doors & upper casements
            self._add_box_tiled(2.98, 1.72, 4.10, 1.75, 2.75, 0.04, tile)
            self._add_box_tiled(-2.50, 2.02, 4.62, 3.95, 2.10, 0.04, tile)
            # The left sliding panel is stacked behind the right one.
            self._add_box_tiled(2.265, 4.93, 3.33, 0.79, 3.16, 0.04, tile)

        elif mesh_id == MESH_BARK:
            # Left & right signature foreground street trees + courtyard sapling!
            self._grove(0)

        elif mesh_id == MESH_FOLIAGE_DARK:
            self._grove(1)
            # Compound street planter shrubs (alpha-cutout botanical leaf-card rosettes!)
            for si in range(11):
                var sx = Float32(-8.8) + Float32(si) * 0.51
                self._add_leaf_cluster(sx, 0.40, 8.15, 0.48, 0.30, 0.40, 42, 0.31, UInt32(500 + si * 11))
            for si in range(6):
                var sx = Float32(4.54) + Float32(si) * 0.42
                self._add_leaf_cluster(sx, 0.42, 7.65, 0.46, 0.30, 0.40, 42, 0.31, UInt32(620 + si * 13))

            # Dry leaves on the pavement, well below the live foliage canopy.
            var seed = UInt32(1236)
            for _ in range(255):
                var px = (_rng_next(seed)-0.5)*24.0
                var pz = 9.68+_rng_next(seed)*6.5
                self._add_leaf_card(px, 0.012, pz, 0.19, 0.158, _rng_next(seed)*TWO_PI, -1.57, 0.0,1.0,0.0)
        elif mesh_id == MESH_FOLIAGE_BRIGHT:
            self._grove(2)
            # Signature cascading hanging vine curtains (brick arch + first balcony + roof terrace!)
            self._add_vine_curtain(-4.10, -1.12, 4.30, 5.45, 18, 0.72, UInt32(701))
            self._add_vine_curtain(-2.02, -1.47, 2.12, 7.81, 5, 0.48, UInt32(749))
            self._add_vine_curtain(-0.10, 2.46, 3.75, 5.14, 16, 0.72, UInt32(811))
            self._add_vine_curtain(-0.15, 2.39, 7.78, 5.17, 16, 0.84, UInt32(919))
            # Indoor potted living room botanical ficus plant
            self._add_leaf_cluster(0.46, 1.30, 3.51, 0.40, 0.58, 0.38, 36, 0.26, UInt32(991))

        elif mesh_id == MESH_EMISSIVE:
            var tile = Float32(1.0)
            # Recessed soffit downlights under cantilevered roof terrace
            for li in range(5):
                var lx = Float32(-1.46) + Float32(li) * 1.40
                self._add_box_tiled(lx, 9.633, 4.68, 0.139, 0.038, 0.139, tile)
                self._add_box_tiled(lx, 9.64, -1.50, 0.10, 0.038, 0.10, tile)
            # First-floor & ground entry overhang soffit downlights
            for li in range(4):
                var lx = Float32(-0.2) + Float32(li) * 1.25
                self._add_box_tiled(lx, 6.49, 3.95, 0.15, 0.04, 0.15, tile)
            for li in range(3):
                var lx = Float32(1.2) + Float32(li) * 1.35
                self._add_box_tiled(lx, 2.99, 4.65, 0.15, 0.04, 0.15, tile)
            # Living room warm architectural ceiling cove & dining pendant
            self._add_box_tiled(-1.60, 2.28, -2.85, 1.92, 0.046, 0.13, tile)
            self._add_box_tiled(-1.48,2.10,-4.62,4.08,0.023,0.05,tile)
            self._add_box_tiled(-4.31,6.40,1.25,0.038,0.055,4.11,tile)
            # Master bedroom bedside warm pendants
            for i in range(2):
                self._add_icosphere_blob(-3.15+Float32(i)*2.6,4.55,-3.15,0.125,0.179,0.125,10,20,UInt32(234+i))

        elif mesh_id == MESH_DECOR:
            for i in range(2):
                var y = Float32(1.02)+Float32(i)*0.27
                self._add_icosphere_blob(0.91,y,7.944,0.036,0.036,0.01,6,12,UInt32(777))
            # A ribbed bowl and fruit on the dining table.
            self._add_cylinder(V3(-1.60,1.02,-2.85), V3(-1.60,1.17,-2.85), 0.075,0.27,24)
            for i in range(6):
                var x = Float32(-1.75) + Float32(i%3) * 0.14
                var z = Float32(-2.92) + Float32(i//3)*0.14
                self._add_icosphere_blob(x,1.155,z,0.071,0.072,0.073,5,9,UInt32(170+i))
            for i in range(3):
                var x = Float32(-2.96) + Float32(i)*0.28
                self._add_cylinder(V3(x,2.18,-4.73),V3(x,2.45+Float32(i)*0.076,-4.73),0.096,0.067,14)
            # Indoor terracotta planter pot
            self._add_cylinder(V3(0.46, 0.28, 3.51), V3(0.46, 0.85, 3.51), 0.22, 0.28, 10)

        if self.overflow:
            return -1
        if not self.collecting:
            self._bake_colors(mesh_id)
        return self.static_vert_count

    # ------------------------------------------------------------------
    # Pure-Mojo 256x256 Exact-Periodic Procedural PBR Texture Synthesizer!
    # ------------------------------------------------------------------
    def generate_pbr_texture(mut self, tex_id: Int32) -> Int32:
        """Generates 256x256 RGBA8 Albedo/Normal/ORM or Baked GI Lightmap in WASM memory.
        Texture slots are sequential albedo, tangent normal and ORM triplets.
        Slots 0–17 cover masonry, timber, plaster, limestone, asphalt and foliage.
        Slots 19–24 hold the bark and linen triplets.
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

        # Slot 18 is reserved for the secondary-UV lightmap.
        if tex_id < 0 or tex_id > 24:
            return 0
        var slot = Int(tex_id) - (1 if tex_id > 18 else 0)
        var mat_idx = slot // 3
        var chan = slot % 3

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
                    var rows = Float32(20.0)
                    var cols = Float32(7.0)
                    var clay = _tile_noise(u,v,54,UInt32(621))
                    var ry = v * rows + (clay - 0.5) * 0.069
                    var row_i = Int(floor(ry))
                    var fy = ry - Float32(row_i)
                    var rx = u * cols + (clay - 0.5) * 0.035 + (Float32(0.5) if (row_i & 1) == 1 else Float32(0.0))
                    var col_i = Int(floor(rx))
                    var fx = rx - Float32(col_i)
                    var mx = Float32(0.076)
                    var my = Float32(0.221)
                    var bx_m = _smoothstep(0.0, mx, fx) * _smoothstep(0.0, mx, Float32(1.0) - fx)
                    var by_m = _smoothstep(0.0, my, fy) * _smoothstep(0.0, my, Float32(1.0) - fy)
                    var mask = bx_m * by_m
                    var b_seed = _hash2(col_i % 7, row_i % 20, UInt32(911))
                    var b_seed2 = _hash2(col_i % 7, row_i % 20, UInt32(1777))
                    var grain = _fbm_tile(u, v, 16, UInt32(313))*0.55 + clay*0.45
                    # Rich kiln-fired terracotta linear colors (varies warm sienna / burnt clay / rust)
                    var br_r = _lerp(0.193, 0.719, b_seed) * (0.67 + grain * 0.66)
                    var br_g = _lerp(0.067, 0.295, b_seed * 0.8 + b_seed2 * 0.2) * (0.68 + grain * 0.64)
                    var br_b = _lerp(0.033, 0.153, b_seed*0.66 + b_seed2*0.34) * (0.64 + grain * 0.72)
                    # Warm sandy lime mortar
                    var mr = Float32(0.074) * (0.9 + grain * 0.2)
                    var mg = Float32(0.060) * (0.9 + grain * 0.2)
                    var mb = Float32(0.043) * (0.9 + grain * 0.2)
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
                    var v_s = Float32(0.84) + f1 * 0.16 + (f2 - 0.5) * 0.094 + (_hash2(x,y,UInt32(91))-0.5)*0.044
                    ar = Float32(0.84) * v_s; ag = Float32(0.82) * v_s; ab = Float32(0.78) * v_s
                    var dx = _tile_noise(u + 0.008, v, 32, UInt32(613)) - _tile_noise(u - 0.008, v, 32, UInt32(613))
                    var dy = _tile_noise(u, v + 0.008, 32, UInt32(613)) - _tile_noise(u, v - 0.008, 32, UInt32(613))
                    nx = _clamp(dx * 0.11, -0.18, 0.18); ny = _clamp(dy * 0.11, -0.18, 0.18)
                    nz = sqrt(max(Float32(0.8), Float32(1.0) - nx * nx - ny * ny))
                    ao = Float32(0.96) + f1 * 0.04
                    rough = Float32(0.84) + f2 * 0.08

                elif mat_idx == 3:
                    # Rough-Cut Architectural Limestone Blocks
                    var chips = _fbm_tile(u,v,44,UInt32(784))
                    var ry = v * Float32(9.0) + (chips-0.5)*0.18; var ri = Int(floor(ry)); var fy = ry - Float32(ri)
                    var rx = u * Float32(3.0) + _hash2(ri % 9,7,UInt32(667)) + (chips-0.5)*0.072
                    var ci = Int(floor(rx)); var fx = rx - Float32(ci)
                    var m = _smoothstep(0.0, 0.04, fx) * _smoothstep(0.0, 0.04, 1.0 - fx) * _smoothstep(0.0, 0.07, fy) * _smoothstep(0.0, 0.07, 1.0 - fy)
                    var bh = _hash2(ci % 3, ri % 9, UInt32(809))
                    var ch = _fbm_tile(u, v, 16, UInt32(821))
                    var pits = _hash2(x,y,UInt32(764))
                    var base = _lerp(0.38, 0.75, bh) * (0.38 + ch*0.39 + chips*0.59 + pits*0.25) * _lerp(0.56, 1.0, m)
                    ar = base * 1.08; ag = base * 1.00; ab = base * 0.88
                    var dx = _tile_noise(u + 0.01, v, 24, UInt32(821)) - _tile_noise(u - 0.01, v, 24, UInt32(821))
                    var dy = _tile_noise(u, v + 0.01, 24, UInt32(821)) - _tile_noise(u, v - 0.01, 24, UInt32(821))
                    nx = _clamp(dx * 0.91 + (pits-0.5)*0.29, -0.75, 0.75)
                    ny = _clamp(dy * 0.97 + (chips-0.5)*0.68, -0.75, 0.75)
                    nz = sqrt(max(Float32(0.25), Float32(1.0) - nx * nx - ny * ny))
                    ao = _lerp(0.55, 0.96, m)
                    rough = Float32(0.84) + ch * 0.14

                elif mat_idx == 4:
                    # Weathered Street Asphalt Aggregate
                    var f1 = _fbm_tile(u, v, 8, UInt32(401))
                    var sp = _tile_noise(u, v, 64, UInt32(433))
                    var sp_add = Float32(0.045) if sp > 0.78 else Float32(0.0)
                    var tone = Float32(0.037) + f1 * 0.049 + sp_add + _hash2(x,y,UInt32(418))*0.014
                    ar = tone * 1.05; ag = tone * 0.97; ab = tone * 0.90
                    var dx = _tile_noise(u + 0.008, v, 48, UInt32(433)) - _tile_noise(u - 0.008, v, 48, UInt32(433))
                    var dy = _tile_noise(u, v + 0.008, 48, UInt32(433)) - _tile_noise(u, v - 0.008, 48, UInt32(433))
                    nx = _clamp(dx * 0.27, -0.35, 0.35); ny = _clamp(dy * 0.27, -0.35, 0.35)
                    nz = sqrt(max(Float32(0.4), Float32(1.0) - nx * nx - ny * ny))
                    ao = Float32(0.85) + f1 * 0.15
                    rough = Float32(0.74) + (1.0 - f1) * 0.22

                elif mat_idx == 6:
                    # Irregular fissures in the cambium, with patches of grey lichen.
                    # Integer anisotropy keeps the cylindrical seam continuous.
                    var bend = _fbm_tile(u,v,4,UInt32(928))
                    var warp = u + 0.092*bend
                    var grain = _tile_noise(warp*5.0,v,7,UInt32(983))
                    var chip = _tile_noise(warp*3.0,v,17,UInt32(284))
                    var pore = _fbm_tile(u,v,52,UInt32(233))
                    var flake = _hash2(x,y,UInt32(366))
                    var ridges = _smoothstep(0.19,0.70,grain*0.58+chip*0.42)
                    var moss = _smoothstep(0.56,0.74,0.75*bend+0.25*pore)
                    var tone = (0.26 + pore*0.81 + flake*0.36) * _lerp(0.44,1.0,ridges)
                    ar = tone*0.35 + moss*0.13
                    ag = tone*0.324 + moss*0.16
                    ab = tone*0.261 + moss*0.13
                    nx = 0.58*(chip-grain) + (flake-0.5)*0.36
                    ny = (pore-0.5)*0.59
                    nz = sqrt(max(Float32(0.12),1.0-nx*nx-ny*ny))
                    ao = 0.75 + ridges*0.23
                    rough = 0.76 + pore*0.21
                elif mat_idx == 7:
                    # Slub linen with independent warp, weft and raised fibres.
                    var thread = _hash2(x, y, UInt32(274))
                    var weft = sin(TWO_PI*v*101.0)
                    var warp = sin(TWO_PI*u*87.0)
                    var slub = _fbm_tile(u,v,9,UInt32(393))
                    var tint = 0.73 + 0.11*thread + 0.07*weft + 0.06*warp + 0.18*slub
                    ar = tint * 0.96; ag = tint * 0.93; ab = tint * 0.89
                    nx = warp * 0.095 + (thread-0.5)*0.15
                    ny = weft * 0.095 + (slub-0.5)*0.19
                    nz = sqrt(1.0-nx*nx-ny*ny)
                    ao = 0.86 + 0.13*slub
                    rough = 0.92 + thread*0.07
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
                        var cx_l = stem_x + side * (Float32(0.132) if li < 10 else Float32(0.0))
                        if li == 10:
                            cx_l = stem_x; cy_l = Float32(0.84)
                        var ang = (-side * Float32(0.97) + (fli - Float32(5.0)) * Float32(0.035)) if li < 10 else Float32(0.0)
                        var ca = cos(ang); var sa = sin(ang)
                        var dux = u - cx_l; var duy = v - cy_l
                        # Local leaf coordinates: lx across width, ly along length
                        var lx = dux * ca + duy * sa
                        var ly = -dux * sa + duy * ca
                        var lw = Float32(0.068) * (Float32(0.84) + Float32(0.24) * sin(fli * Float32(1.7) + Float32(0.8)))
                        var lh = Float32(0.17) * (Float32(0.86) + Float32(0.20) * cos(fli * Float32(1.3)))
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
                    rough = Float32(0.82) + (Float32(1.0) - best_vein) * Float32(0.15)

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
        # The corresponding plan pins in index.html use the same X/Z coordinates.
        # Note: forward = (-sin(yaw), sin(pitch), -cos(yaw)), so +yaw turns LEFT (-X), -yaw turns RIGHT (+X).
        self.waypoints[0] = Waypoint(7.72, 1.48, 21.44, 0.438, 0.181, 0)    # 0: Street view (full 3-story hero!)
        self.waypoints[1] = Waypoint(2.20, 1.65, 9.20, 0.28, 0.27, 0)     # 1: Entry gate & "13" courtyard
        self.waypoints[2] = Waypoint(1.65, 1.65, 5.40, 0.14, 0.02, 1)     # 2: Entry portico
        self.waypoints[3] = Waypoint(0.75, 1.45, 0.46, 1.825, 0.082, 1)    # 3: Living Room (sofa, tables, stone wall!)
        self.waypoints[4] = Waypoint(-0.47, 1.23, 2.73, 1.084, -0.081, 1)  # 4: Stone Lounge looking back
        self.waypoints[5] = Waypoint(0.84, 1.47, -0.22, 0.71, -0.055, 1)   # 5: Dining Gallery
        self.waypoints[6] = Waypoint(3.25, 1.65, 1.83, 0.0, 0.146, 1)    # 6: Stair Atrium
        self.waypoints[7] = Waypoint(0.23, 5.08, 2.27, 1.985, -0.216, 2)   # 7: Arch Study (First floor)
        self.waypoints[8] = Waypoint(0.90, 4.78, -1.30, 1.05, -0.08, 2)   # 8: Master Suite
        self.waypoints[9] = Waypoint(1.55, 5.08, 3.84, 2.698, -0.19, 2)   # 9: First Floor Balcony
        self.waypoints[10] = Waypoint(1.35, 8.31, 1.55, 0.78, -0.13, 3)   # 10: Roof Terrace Pavilion
        self.waypoints[11] = Waypoint(-1.15, 8.66, 3.17, -2.242, -0.226, 3) # 11: Terrace Overlook

    def init(mut self):
        self.collecting = True
        for i in range(GRID_CELLS):
            self.solid[i] = 0
        for i in range(7):
            _ = self.build_static_mesh(Int32(i))
        self.collecting = False
        self._reset_mesh()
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
        self.cam_fov = 49.0
        self.walk_active = 0
        self.flight = 0
        self.walk_t = 0.0; self.walk_dur = 1.6
        self._pack_frame(Float32(1280.0 / 720.0))

    def walk_to_room(mut self, room_id: Int32, instant: Int32):
        var rid = max(0, min(WAYPOINT_COUNT - 1, Int(room_id)))
        var wp = self.waypoints[rid]
        self.active_room = Int32(rid)
        self.active_floor = wp.floor_id
        var leaving_stairs = self.flight != 0
        self.flight = 0
        # Skip cross-storey interpolation to avoid flying through slabs.
        if instant != 0 or leaving_stairs or abs(self.cam_y-wp.y) > 1.8:
            self.cam_x = wp.x; self.cam_y = wp.y; self.cam_z = wp.z
            self.cam_yaw = wp.yaw; self.cam_pitch = wp.pitch
            self.walk_active = 0
            return
        self.walk_sx = self.cam_x; self.walk_sy = self.cam_y; self.walk_sz = self.cam_z
        self.walk_syaw = self.cam_yaw; self.walk_spitch = self.cam_pitch
        self.walk_ex = wp.x; self.walk_ey = wp.y; self.walk_ez = wp.z
        self.walk_eyaw = wp.yaw; self.walk_epitch = wp.pitch
        var dist = sqrt((wp.x - self.cam_x) * (wp.x - self.cam_x) + (wp.y - self.cam_y) * (wp.y - self.cam_y) + (wp.z - self.cam_z) * (wp.z - self.cam_z))
        self.walk_dur = _clamp(Float32(0.75) + dist * 0.106, 0.8, 2.85)
        self.walk_t = 0.0
        self.walk_active = 1

    def _walkable(self, x: Float32, z: Float32) -> Bool:
        if self.flight != 0:
            return x > 2.77 and x < 3.73
        if z > -4.12 and z < -0.49 and x > 2.38 and x < 4.12:
            if x <= 2.77 or x >= 3.73:
                return False
            if self.cam_z >= -0.49:
                return self.active_floor < 3
            return self.cam_z <= -4.12 and self.active_floor > 1
        if self.cam_y < 6.8 and x > 1.60 and x < 2.18 and z > -4.08 and z < 0.81:
            return False
        if self.cam_y > 6.8:
            return x > -4.57 and x < 4.44 and z > -4.54 and z < 3.27
        if self.cam_y > 3.4:
            if z > 3.01 and z < 3.56 and (x < 1.22 or x > 1.72):
                return False
            # The railed lounge void is open through both floors.
            if x < -0.045 and z > -1.34 and z < 3.52:
                return False
            return x > -4.39 and x < 4.63 and z > -4.66 and z < 4.18
        if z > 7.25 and z < 8.08 and x > -9.74 and x < 1.32:
            return False
        if z > 4.83 or abs(x) > 5.54:
            return True
        if x < -4.26 or x > 4.63 or z < -4.67:
            return False
        if z > 3.61:
            return x > 1.20 and x < 1.91
        return True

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
        if abs(self.dusk_target-self.dusk_mix) < 0.0005:
            self.dusk_mix = self.dusk_target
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
            # The front door lies between the timber jamb at x=1.01 and
            # the glazed panel at x=2.105. Bend the route through the centre
            # and keep looking into the portico until the visitor is inside.
            var turning = s
            var entering = self.walk_sz >= 5.0 and self.walk_ez < 3.0
            var exiting = self.walk_ez >= 5.0 and self.walk_sz < 3.0
            if self.walk_sy < 3.0 and (entering or exiting):
                var z = self.cam_z
                var outside = self.walk_sz if entering else self.walk_ez
                var inside = self.walk_ez if entering else self.walk_sz
                var ext_x = self.walk_sx if entering else self.walk_ex
                var int_x = self.walk_ex if entering else self.walk_sx
                if z >= 4.2:
                    var outer = _clamp((z-4.2)/(outside-4.2),0.0,1.0)
                    self.cam_x = _lerp(1.58,ext_x,outer*outer*(2.0-outer))
                else:
                    self.cam_x = _lerp(int_x,1.58,_smoothstep(inside,3.93,z))
                var approach = _smoothstep(inside, min(outside,5.4),z)
                turning = (1.0-approach) if entering else approach
            if self.walk_sy > 3.4 and self.walk_sy < 6.8:
                # Slide through the clear half of the balcony doorway.
                var z = self.cam_z
                if self.walk_sz < 3.0 and self.walk_ez > 3.56:
                    self.cam_x = _lerp(self.walk_sx,self.walk_ex,_smoothstep(self.walk_sz,3.0,z))
                elif self.walk_ez < 3.0 and self.walk_sz > 3.56:
                    self.cam_x = _lerp(self.walk_ex,self.walk_sx,_smoothstep(self.walk_ez,3.0,z))
            var dyaw = self.walk_eyaw - self.walk_syaw
            while dyaw > PI:
                dyaw -= TWO_PI
            while dyaw < -PI:
                dyaw += TWO_PI
            self.cam_yaw = self.walk_syaw + dyaw * turning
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
            var distance = spd * dt / max(Float32(1.0),sqrt(move_fwd*move_fwd+move_right*move_right))
            var x = _clamp(self.cam_x+(fx*move_fwd+rx*move_right)*distance,-14.0,14.0)
            var z = _clamp(self.cam_z+(fz*move_fwd+rz*move_right)*distance,-6.5,25.0)
            # Resolve the axes separately to slide along a wall instead of
            # catching on it. The largest sprint step is shorter than a jamb.
            if self._walkable(x,self.cam_z):
                self.cam_x = x
            if self._walkable(self.cam_x,z):
                if self.cam_x > 2.77 and self.cam_x < 3.73 and z > -4.12 and z < -0.49 and self.flight == 0:
                    self.flight = self.active_floor if self.cam_z >= -0.49 else self.active_floor-1
                self.cam_z = z
            if self.flight != 0:
                var rise = _clamp((-self.cam_z-0.49)/3.63,0.0,1.0)
                var lower = Float32(1.65) if self.flight == 1 else Float32(4.95)
                var upper = Float32(4.95) if self.flight == 1 else Float32(8.43)
                self.cam_y = _lerp(lower,upper,rise)
                if rise <= 0.0 or rise >= 1.0:
                    self.flight = 0
            # Update detected floor based on camera height
            if self.cam_y < 3.0 and (self.cam_z > 6.5 or abs(self.cam_x) > 5.54):
                self.active_floor = 0
            elif self.cam_y < 3.4:
                self.active_floor = 1
            elif self.cam_y < 6.8:
                self.active_floor = 2
            else:
                self.active_floor = 3

            if has_manual:
                var nearest = Float32(1e6)
                for i in range(WAYPOINT_COUNT):
                    var wp = self.waypoints[i]
                    if wp.floor_id == self.active_floor:
                        var d = (self.cam_z-wp.z)*(self.cam_z-wp.z)+(self.cam_x-wp.x)*(self.cam_x-wp.x)
                        if d < nearest:
                            self.active_room = Int32(i)
                            nearest = d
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

    def _project_camera(mut self, aspect: Float32, eye: V3, yaw: Float32, pitch: Float32, fov: Float32):
        # 1. Build WebGPU camera viewProj (clip Z [0, 1])
        var cy = cos(yaw); var sy = sin(yaw)
        var cp = cos(pitch); var sp = sin(pitch)
        var fwd = V3(-sy * cp, sp, -cy * cp).normalized()
        var right = _cross(fwd, V3(0.0, 1.0, 0.0)).normalized()
        var up = _cross(right, fwd)

        # Widen the street composition in portrait without distorting the room views.
        var street = _smoothstep(8.0, 17.5, eye.z)
        var portrait = _clamp(Float32(0.86) / max(aspect, Float32(0.40)), 1.0, 2.2)
        var tan_h = tan((fov + (1.0 - street) * 16.0) * PI / Float32(360.0)) * _lerp(1.0 + 0.47*(portrait-1.0), portrait, street)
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

    def _pack_frame(mut self, aspect: Float32):
        self._project_camera(aspect, V3(self.cam_x, self.cam_y, self.cam_z), self.cam_yaw, self.cam_pitch, self.cam_fov)

        # 2. Pack 28 real-time clustered architectural lights (warm recessed soffits + interiors + courtyard uplights!)
        # The internal bounce and street-facing lights use separate exposure curves.
        var dusk_w = Float32(1.36) + self.dusk_mix * Float32(0.49)
        var ext_w = Float32(0.05) + self.dusk_mix * Float32(1.35)
        var wr = Float32(1.00); var wg = Float32(0.74); var wb = Float32(0.42)
        var li = 0
        # 5 Roof terrace recessed soffit downlights (front) + 5 (rear)
        for i in range(5):
            var lx = Float32(-1.46) + Float32(i) * 1.40
            self._pack_light(li, lx, 9.48, 4.68, 7.5, wr, wg, wb, 2.2 * ext_w); li += 1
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
        self._pack_light(li, -2.90, 2.87, 1.50, 8.5, wr, wg, wb, 3.4 * dusk_w); li += 1
        self._pack_light(li, -3.15, 2.52, 0.48, 6.5, wr, wg, wb, 2.2 * dusk_w); li += 1
        self._pack_light(li, -1.60, 2.15, -2.85, 7.5, wr, wg, wb, 3.1 * dusk_w); li += 1
        self._pack_light(li, -2.39, 2.66, 2.35, 7.0, wr, wg, wb, 2.4 * dusk_w); li += 1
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


@export("flint_nv_static_rgba_ptr")
def flint_nv_static_rgba_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.static_rgba.unsafe_ptr()))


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


@export("flint_nv_preview")
def flint_nv_preview(state_ptr: Int, room_id: Int32, aspect: Float32) abi("C") -> Int32:
    """Project a gallery view without moving the visitor or cancelling a walk."""
    if state_ptr == 0 or room_id < 0 or Int(room_id) >= WAYPOINT_COUNT or aspect <= 0:
        return -1
    ref st = Pointer[NatureVillaState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    var wp = st.waypoints[Int(room_id)]
    st._project_camera(aspect, V3(wp.x, wp.y, wp.z), wp.yaw, wp.pitch, 49.0)
    return 0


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
