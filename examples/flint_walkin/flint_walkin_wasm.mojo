"""Flint Walk-In — 100% Pure Mojo 1.3 Freestanding WASM32 Real-Time 3D Walk-In Website Engine.

Zero-heap, zero-libc `wasm32-unknown-unknown` SIMD128 scroll-driven 3D architecture engine
powering 3 iconic Walk-In Venues in <90 KiB total (zero 30 MB MP4 video bloat, zero Three.js):
  - Venue 0: Atelier Barbershop Walk-In (night street -> swinging brass glass doors -> checkered
    marble aisle -> glowing mirrors & pendant globes -> tufted leather barber chair).
  - Venue 1: Parisian Bakery Tour (oak counter -> croissants & baguettes -> live Deck Oven Glow
    & Pendant Light switches -> live top-down floorplan minimap).
  - Venue 2: Alpine Tower Ride (glass-and-timber elevator rising smoothly from granite Lobby F1
    past Timber Atrium F12 & Sky Lounge F24 to Rooftop Infinity Pool F36).
"""

from std.math import abs, cos, max, min, sin, sqrt
from std.sys import size_of

comptime MAX_V: Int = 4096
comptime MAX_I: Int = 9216
comptime MAX_LIGHTS: Int = 6


struct WalkInState:
    var venue_id: Int32         # 0=Barbershop, 1=Bakery, 2=Alpine Tower
    var scroll_t: Float32       # Continuous single time value in [0, 1]
    var switch_lights: Int32    # 1=Pendant / Chandelier lights ON
    var switch_ovens: Int32     # 1=Oven / Hearth / Neon glow ON
    var door_open: Float32      # Computed 0..1 swinging door angle

    # Active spline camera output
    var cam_x: Float32; var cam_y: Float32; var cam_z: Float32
    var tgt_x: Float32; var tgt_y: Float32; var tgt_z: Float32
    var mini_u: Float32; var mini_v: Float32   # Normalized [0, 1] minimap coordinates
    var floor_num: Int32        # Current floor (Alpine Tower 1..36)

    # Counts
    var vert_count: Int32
    var idx_count: Int32
    var light_count: Int32

    # Packed GPU buffers
    # gpu_verts [MAX_V * 10]: px,py,pz, nx,ny,nz, r,g,b, mat_id
    # mat_id: 0=matte/plaster, 1=checkered marble, 2=wet night asphalt, 3=warm oak wood,
    #         4=brushed brass, 5=glass/water, 6=emissive glow, 7=terracotta tile, 8=snow/mountain
    var gpu_verts: Array[Float32, MAX_V * 10]
    var gpu_indices: Array[UInt32, MAX_I]
    # Dynamic point lights [MAX_LIGHTS * 8]: x,y,z,radius, r,g,b,intensity
    var gpu_lights: Array[Float32, MAX_LIGHTS * 8]


@always_inline
def _st(ptr: Int) -> Pointer[WalkInState, MutAnyOrigin]:
    return Pointer[WalkInState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _clamp01(x: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), x))


@always_inline
def _smooth(e0: Float32, e1: Float32, x: Float32) -> Float32:
    var t = _clamp01((x - e0) / max(e1 - e0, Float32(1e-5)))
    return t * t * (Float32(3.0) - Float32(2.0) * t)


@always_inline
def _lerp(a: Float32, b: Float32, t: Float32) -> Float32:
    return a + (b - a) * t


@always_inline
def _set_light(
    s: Pointer[WalkInState, MutAnyOrigin], idx: Int,
    x: Float32, y: Float32, z: Float32, rad: Float32,
    r: Float32, g: Float32, b: Float32, inten: Float32,
):
    var o = idx * 8
    s[].gpu_lights[o + 0] = x; s[].gpu_lights[o + 1] = y
    s[].gpu_lights[o + 2] = z; s[].gpu_lights[o + 3] = rad
    s[].gpu_lights[o + 4] = r; s[].gpu_lights[o + 5] = g
    s[].gpu_lights[o + 6] = b; s[].gpu_lights[o + 7] = inten


@always_inline
def _add_v(
    s: Pointer[WalkInState, MutAnyOrigin],
    px: Float32, py: Float32, pz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    r: Float32, g: Float32, b: Float32, mat: Float32,
) -> Int:
    var vi = Int(s[].vert_count)
    if vi >= MAX_V:
        return MAX_V - 1
    var o = vi * 10
    s[].gpu_verts[o + 0] = px; s[].gpu_verts[o + 1] = py; s[].gpu_verts[o + 2] = pz
    s[].gpu_verts[o + 3] = nx; s[].gpu_verts[o + 4] = ny; s[].gpu_verts[o + 5] = nz
    s[].gpu_verts[o + 6] = r; s[].gpu_verts[o + 7] = g; s[].gpu_verts[o + 8] = b
    s[].gpu_verts[o + 9] = mat
    s[].vert_count = Int32(vi + 1)
    return vi


@always_inline
def _add_quad(
    s: Pointer[WalkInState, MutAnyOrigin],
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
    cx: Float32, cy: Float32, cz: Float32,
    dx: Float32, dy: Float32, dz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    r: Float32, g: Float32, b: Float32, mat: Float32,
):
    if Int(s[].vert_count) + 4 > MAX_V or Int(s[].idx_count) + 6 > MAX_I:
        return
    var v0 = _add_v(s, ax, ay, az, nx, ny, nz, r, g, b, mat)
    var v1 = _add_v(s, bx, by, bz, nx, ny, nz, r, g, b, mat)
    var v2 = _add_v(s, cx, cy, cz, nx, ny, nz, r, g, b, mat)
    var v3 = _add_v(s, dx, dy, dz, nx, ny, nz, r, g, b, mat)
    var ii = Int(s[].idx_count)
    s[].gpu_indices[ii + 0] = UInt32(v0); s[].gpu_indices[ii + 1] = UInt32(v1); s[].gpu_indices[ii + 2] = UInt32(v2)
    s[].gpu_indices[ii + 3] = UInt32(v0); s[].gpu_indices[ii + 4] = UInt32(v2); s[].gpu_indices[ii + 5] = UInt32(v3)
    s[].idx_count = Int32(ii + 6)


def _add_box(
    s: Pointer[WalkInState, MutAnyOrigin],
    cx: Float32, cy: Float32, cz: Float32,
    hx: Float32, hy: Float32, hz: Float32,
    r: Float32, g: Float32, b: Float32, mat: Float32,
):
    var x0 = cx - hx; var x1 = cx + hx
    var y0 = cy - hy; var y1 = cy + hy
    var z0 = cz - hz; var z1 = cz + hz
    # +Y top
    _add_quad(s, x0, y1, z0, x0, y1, z1, x1, y1, z1, x1, y1, z0, 0, 1, 0, r, g, b, mat)
    # -Y bottom
    _add_quad(s, x0, y0, z1, x0, y0, z0, x1, y0, z0, x1, y0, z1, 0, -1, 0, r, g, b, mat)
    # +Z front
    _add_quad(s, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1, 0, 0, 1, r, g, b, mat)
    # -Z back
    _add_quad(s, x1, y0, z0, x0, y0, z0, x0, y1, z0, x1, y1, z0, 0, 0, -1, r, g, b, mat)
    # +X right
    _add_quad(s, x1, y0, z1, x1, y0, z0, x1, y1, z0, x1, y1, z1, 1, 0, 0, r, g, b, mat)
    # -X left
    _add_quad(s, x0, y0, z0, x0, y0, z1, x0, y1, z1, x0, y1, z0, -1, 0, 0, r, g, b, mat)


def _add_hinged_door(
    s: Pointer[WalkInState, MutAnyOrigin],
    hx: Float32, hy: Float32, hz: Float32,
    width: Float32, height: Float32, angle_rad: Float32,
):
    """Build a brass-framed glass door hinged at (hx, hy, hz) swinging smoothly by angle_rad."""
    var ca = cos(angle_rad); var sa = sin(angle_rad)
    var x0 = hx; var z0 = hz
    var x1 = hx + width * ca; var z1 = hz + width * sa
    var xm = hx + width * Float32(0.5) * ca; var zm = hz + width * Float32(0.5) * sa
    var nx = -sa; var nz = ca

    # Glass pane
    _add_quad(
        s,
        x0, hy + Float32(0.16), z0,
        x1, hy + Float32(0.16), z1,
        x1, hy + height - Float32(0.14), z1,
        x0, hy + height - Float32(0.14), z0,
        nx, 0.0, nz, 0.56, 0.78, 0.88, 5.0,
    )
    # Top & bottom brass rails + vertical brass stile + pull handle
    _add_box(s, xm, hy + Float32(0.08), zm, abs(width * ca) * Float32(0.5) + Float32(0.04), 0.08, abs(width * sa) * Float32(0.5) + Float32(0.04), 0.86, 0.68, 0.28, 4.0)
    _add_box(s, xm, hy + height - Float32(0.07), zm, abs(width * ca) * Float32(0.5) + Float32(0.04), 0.07, abs(width * sa) * Float32(0.5) + Float32(0.04), 0.86, 0.68, 0.28, 4.0)
    _add_box(s, x1, hy + height * Float32(0.5), z1, 0.045, height * Float32(0.5), 0.045, 0.86, 0.68, 0.28, 4.0)
    # Brass push bar handle
    var hx_p = hx + width * Float32(0.84) * ca
    var hz_p = hz + width * Float32(0.84) * sa
    _add_box(s, hx_p, hy + Float32(1.08), hz_p, 0.03, 0.22, 0.06, 0.96, 0.80, 0.36, 4.0)


def _build_barbershop(s: Pointer[WalkInState, MutAnyOrigin]):
    """Venue 0: Atelier Barbershop Walk-In (Night Street -> Swinging Brass Doors -> Checkered Aisle -> Chair)."""
    var t = s[].scroll_t
    var l_on = Float32(1.0) if s[].switch_lights != 0 else Float32(0.22)
    var glow_on = Float32(1.0) if s[].switch_ovens != 0 else Float32(0.25)

    # Smooth spline camera from street (z=+6.8) through doors (z=0.0) to hero barber chair (z=-6.2)
    s[].cam_x = sin(t * Float32(3.14159)) * Float32(0.22)
    s[].cam_y = _lerp(Float32(1.62), Float32(1.42), _smooth(Float32(0.65), Float32(1.0), t))
    s[].cam_z = _lerp(Float32(6.8), Float32(-4.4), t)
    s[].tgt_x = Float32(0.0)
    s[].tgt_y = _lerp(Float32(1.52), Float32(1.08), _smooth(Float32(0.60), Float32(1.0), t))
    s[].tgt_z = s[].cam_z - Float32(3.4)
    s[].mini_u = Float32(0.5) + s[].cam_x * Float32(0.08)
    s[].mini_v = _clamp01((Float32(7.0) - s[].cam_z) / Float32(13.5))
    s[].floor_num = 1

    # Doors swing smoothly inward as camera approaches z=0 (t=0.22 -> 0.52)
    var door_k = _smooth(Float32(0.22), Float32(0.52), t)
    s[].door_open = door_k

    # 1. Rain-glossed night street & curb outside (z in [0, 9])
    _add_box(s, 0.0, -0.06, 4.5, 6.5, 0.06, 4.5, 0.10, 0.13, 0.18, 2.0)
    # Sidewalk step
    _add_box(s, 0.0, 0.02, 0.7, 4.2, 0.03, 0.7, 0.24, 0.24, 0.26, 0.0)

    # 2. Interior checkered marble floor, dark walnut wainscoted walls & ceiling (z in [-9, 0])
    _add_box(s, 0.0, -0.04, -4.5, 3.2, 0.04, 4.6, 0.85, 0.84, 0.82, 1.0)
    _add_box(s, 0.0, 3.35, -4.5, 3.3, 0.08, 4.6, 0.16, 0.14, 0.13, 0.0)
    # Side walls (warm walnut lower + charcoal-olive upper)
    _add_box(s, -3.1, 1.65, -4.5, 0.12, 1.70, 4.6, 0.20, 0.16, 0.14, 3.0)
    _add_box(s, 3.1, 1.65, -4.5, 0.12, 1.70, 4.6, 0.20, 0.16, 0.14, 3.0)
    # Back hero wall behind barber chair
    _add_box(s, 0.0, 1.65, -8.9, 3.2, 1.70, 0.14, 0.16, 0.14, 0.13, 3.0)

    # 3. Facade & Brass Storefront at z = 0
    _add_box(s, -2.15, 1.70, 0.0, 1.05, 1.70, 0.16, 0.14, 0.12, 0.11, 0.0)
    _add_box(s, 2.15, 1.70, 0.0, 1.05, 1.70, 0.16, 0.14, 0.12, 0.11, 0.0)
    _add_box(s, 0.0, 2.95, 0.0, 3.2, 0.48, 0.18, 0.12, 0.11, 0.10, 0.0)
    # Glowing brass marquee sign above entrance
    _add_box(s, 0.0, 2.92, 0.20, 1.55, 0.22, 0.06, 0.98 * glow_on, 0.78 * glow_on, 0.34 * glow_on, 6.0)
    # Storefront brass trims & illuminated barber pole on left pillar
    _add_box(s, -1.12, 1.30, 0.16, 0.05, 1.32, 0.06, 0.86, 0.68, 0.28, 4.0)
    _add_box(s, 1.12, 1.30, 0.16, 0.05, 1.32, 0.06, 0.86, 0.68, 0.28, 4.0)
    _add_box(s, -1.42, 1.55, 0.26, 0.11, 0.45, 0.11, 0.92 * glow_on, 0.28 * glow_on, 0.32 * glow_on, 6.0)

    # 4. Twin Swinging Brass-Framed Glass Doors (hinged at x=-1.08 and x=+1.08, z=0)
    _add_hinged_door(s, -1.08, 0.0, 0.0, 1.06, 2.48, -door_k * Float32(1.38))
    _add_hinged_door(s, 1.08, 0.0, 0.0, -1.06, 2.48, door_k * Float32(1.38))

    # 5. Grooming Stations along both walls (oak counters + backlit brass mirrors)
    for station in range(2):
        var sz = Float32(-2.6) - Float32(station) * Float32(2.7)
        # Left & Right counters
        _add_box(s, -2.65, 0.45, sz, 0.38, 0.45, 0.85, 0.36, 0.23, 0.14, 3.0)
        _add_box(s, 2.65, 0.45, sz, 0.38, 0.45, 0.85, 0.36, 0.23, 0.14, 3.0)
        # Backlit brass mirrors
        _add_box(s, -2.92, 1.55, sz, 0.05, 0.62, 0.56, 0.86, 0.68, 0.28, 4.0)
        _add_box(s, -2.88, 1.55, sz, 0.03, 0.54, 0.48, 0.66 * l_on, 0.78 * l_on, 0.86 * l_on, 5.0)
        _add_box(s, 2.92, 1.55, sz, 0.05, 0.62, 0.56, 0.86, 0.68, 0.28, 4.0)
        _add_box(s, 2.88, 1.55, sz, 0.03, 0.54, 0.48, 0.66 * l_on, 0.78 * l_on, 0.86 * l_on, 5.0)

    # 6. Overhead Warm Amber Pendant Globes down the aisle
    for p in range(3):
        var pz = Float32(-1.6) - Float32(p) * Float32(2.4)
        _add_box(s, 0.0, 2.98, pz, 0.02, 0.34, 0.02, 0.86, 0.68, 0.28, 4.0)
        _add_box(s, 0.0, 2.58, pz, 0.16, 0.16, 0.16, 1.0 * l_on, 0.82 * l_on, 0.46 * l_on, 6.0)

    # 7. Hero Vintage Oxblood Leather & Brass Barber Chair at z = -7.0!
    var cz = Float32(-7.0)
    # Polished brass circular pedestal
    _add_box(s, 0.0, 0.07, cz, 0.38, 0.07, 0.38, 0.88, 0.70, 0.30, 4.0)
    _add_box(s, 0.0, 0.28, cz, 0.10, 0.18, 0.10, 0.88, 0.70, 0.30, 4.0)
    # Tufted oxblood leather seat, reclining backrest & armrests
    _add_box(s, 0.0, 0.52, cz, 0.38, 0.11, 0.36, 0.48, 0.11, 0.12, 0.0)
    _add_box(s, 0.0, 0.96, cz - Float32(0.30), 0.36, 0.42, 0.10, 0.48, 0.11, 0.12, 0.0)
    _add_box(s, 0.0, 1.46, cz - Float32(0.32), 0.16, 0.11, 0.08, 0.52, 0.13, 0.14, 0.0)
    _add_box(s, -0.40, 0.72, cz, 0.06, 0.06, 0.36, 0.88, 0.70, 0.30, 4.0)
    _add_box(s, 0.40, 0.72, cz, 0.06, 0.06, 0.36, 0.88, 0.70, 0.30, 4.0)
    # Brass footrest
    _add_box(s, 0.0, 0.24, cz + Float32(0.46), 0.30, 0.03, 0.14, 0.88, 0.70, 0.30, 4.0)
    # Hero illuminated mirror & brass frame behind chair
    _add_box(s, 0.0, 1.72, -8.68, 1.15, 0.86, 0.06, 0.88, 0.70, 0.30, 4.0)
    _add_box(s, 0.0, 1.72, -8.62, 1.02, 0.74, 0.04, 0.75 * glow_on, 0.86 * glow_on, 0.95 * glow_on, 5.0)

    # Dynamic studio lights
    _set_light(s, 0, 0.0, 2.7, 1.2, 6.5, 1.0, 0.76, 0.40, 1.6 * glow_on)
    _set_light(s, 1, 0.0, 2.45, -1.6, 6.0, 1.0, 0.82, 0.52, 1.9 * l_on)
    _set_light(s, 2, 0.0, 2.45, -4.4, 6.0, 1.0, 0.82, 0.52, 1.9 * l_on)
    _set_light(s, 3, 0.0, 2.35, -7.0, 6.5, 1.0, 0.86, 0.62, 2.2 * l_on)
    s[].light_count = 4


def _build_bakery(s: Pointer[WalkInState, MutAnyOrigin]):
    """Venue 1: Parisian Bakery Tour (Oak Counter -> Golden Croissants -> Deck Ovens -> Live Switches)."""
    var t = s[].scroll_t
    var l_on = Float32(1.0) if s[].switch_lights != 0 else Float32(0.18)
    var oven_on = Float32(1.0) if s[].switch_ovens != 0 else Float32(0.10)

    # Graceful S-curve stroll from entryway past pastry display counter to warm hearth ovens
    s[].cam_x = sin(t * Float32(3.14159)) * Float32(1.05) - Float32(0.35) * t
    s[].cam_y = Float32(1.55) - Float32(0.16) * _smooth(Float32(0.6), Float32(1.0), t)
    s[].cam_z = _lerp(Float32(5.2), Float32(-3.2), t)
    s[].tgt_x = _lerp(Float32(0.25), Float32(-0.55), t)
    s[].tgt_y = _lerp(Float32(1.25), Float32(1.05), t)
    s[].tgt_z = s[].cam_z - Float32(3.2)
    s[].mini_u = _clamp01((s[].cam_x + Float32(3.5)) / Float32(7.0))
    s[].mini_v = _clamp01((Float32(5.6) - s[].cam_z) / Float32(11.0))
    s[].door_open = 1.0
    s[].floor_num = 1

    # Terracotta tiled floor + warm cream Parisian plaster walls + oak beams
    _add_box(s, 0.0, -0.05, 0.0, 4.2, 0.05, 6.5, 0.72, 0.44, 0.30, 7.0)
    _add_box(s, 0.0, 3.40, 0.0, 4.2, 0.08, 6.5, 0.92, 0.87, 0.78, 0.0)
    _add_box(s, -4.1, 1.70, 0.0, 0.12, 1.70, 6.5, 0.90, 0.84, 0.74, 0.0)
    _add_box(s, 4.1, 1.70, 0.0, 0.12, 1.70, 6.5, 0.90, 0.84, 0.74, 0.0)
    _add_box(s, 0.0, 1.70, -6.4, 4.2, 1.70, 0.14, 0.56, 0.30, 0.22, 7.0)

    # Oak ceiling beams & brass pendant lights
    for i in range(3):
        var bz = Float32(2.4) - Float32(i) * Float32(3.2)
        _add_box(s, 0.0, 3.22, bz, 4.0, 0.10, 0.14, 0.42, 0.27, 0.16, 3.0)
        _add_box(s, -0.8, 2.55, bz, 0.20, 0.14, 0.20, 1.0 * l_on, 0.86 * l_on, 0.56 * l_on, 6.0)
        _add_box(s, 1.1, 2.55, bz, 0.20, 0.14, 0.20, 1.0 * l_on, 0.86 * l_on, 0.56 * l_on, 6.0)

    # Marble & Fluted-Oak Pastry Counter along right side
    _add_box(s, 1.55, 0.48, -0.5, 0.72, 0.48, 3.4, 0.52, 0.34, 0.20, 3.0)
    _add_box(s, 1.55, 0.99, -0.5, 0.78, 0.04, 3.5, 0.93, 0.91, 0.87, 1.0)
    # Glass vitrine sneeze-guard
    _add_box(s, 0.86, 1.32, -0.5, 0.02, 0.30, 3.2, 0.76, 0.88, 0.94, 5.0)

    # Golden flaky croissants & rustic loaves arranged on brass trays!
    for p in range(6):
        var pz = Float32(2.0) - Float32(p) * Float32(1.0)
        _add_box(s, 1.45, 1.04, pz, 0.34, 0.02, 0.34, 0.86, 0.68, 0.28, 4.0)
        _add_box(s, 1.35, 1.11, pz - Float32(0.10), 0.11, 0.06, 0.07, 0.88, 0.58, 0.22, 0.0)
        _add_box(s, 1.58, 1.11, pz + Float32(0.10), 0.11, 0.06, 0.07, 0.84, 0.52, 0.18, 0.0)

    # Artisan Bread Racks along left wall
    for r in range(3):
        var rz = Float32(1.6) - Float32(r) * Float32(2.4)
        _add_box(s, -3.55, 1.15, rz, 0.40, 1.15, 0.95, 0.40, 0.25, 0.15, 3.0)
        _add_box(s, -3.30, 1.45, rz, 0.18, 0.08, 0.72, 0.82, 0.54, 0.24, 0.0)
        _add_box(s, -3.30, 0.95, rz, 0.18, 0.08, 0.72, 0.78, 0.48, 0.20, 0.0)

    # Glowing Twin Brick Deck Ovens at back wall (z = -5.8) — controlled by live Oven Switch!
    _add_box(s, -0.6, 1.10, -5.85, 1.85, 1.10, 0.55, 0.24, 0.22, 0.22, 0.0)
    _add_box(s, -0.6, 1.50, -5.28, 1.45, 0.26, 0.05, 1.0 * oven_on, 0.42 * oven_on, 0.08 * oven_on, 6.0)
    _add_box(s, -0.6, 0.92, -5.28, 1.45, 0.26, 0.05, 1.0 * oven_on, 0.46 * oven_on, 0.10 * oven_on, 6.0)

    _set_light(s, 0, 0.4, 2.5, 2.4, 7.0, 1.0, 0.88, 0.66, 1.8 * l_on)
    _set_light(s, 1, 0.4, 2.5, -0.8, 7.0, 1.0, 0.88, 0.66, 2.0 * l_on)
    _set_light(s, 2, -0.6, 1.35, -4.6, 7.5, 1.0, 0.44, 0.12, 2.6 * oven_on)
    _set_light(s, 3, -1.8, 2.4, -2.8, 6.5, 1.0, 0.85, 0.62, 1.4 * l_on)
    s[].light_count = 4


def _build_alpine_tower(s: Pointer[WalkInState, MutAnyOrigin]):
    """Venue 2: Alpine Tower Ride (Glass Elevator Lobby F1 -> Timber Atrium F12 -> Sky Lounge F24 -> Rooftop Pool F36)."""
    var t = s[].scroll_t
    var l_on = Float32(1.0) if s[].switch_lights != 0 else Float32(0.28)
    var glow_on = Float32(1.0) if s[].switch_ovens != 0 else Float32(0.30)

    # Vertical elevator ride from y = 1.6 m (Floor 1) to y = 21.8 m (Rooftop Pool Floor 36!)
    var elev_y = _lerp(Float32(0.0), Float32(20.2), t)
    s[].floor_num = min(Int32(36), Int32(1) + Int32(t * Float32(35.0) + Float32(0.5)))
    s[].cam_x = sin(t * Float32(3.14159)) * Float32(0.35)
    s[].cam_y = elev_y + Float32(1.65)
    s[].cam_z = _lerp(Float32(3.2), Float32(1.4), _smooth(Float32(0.75), Float32(1.0), t))
    s[].tgt_x = Float32(0.0)
    s[].tgt_y = elev_y + Float32(1.45) - Float32(0.25) * _smooth(Float32(0.85), Float32(1.0), t)
    s[].tgt_z = Float32(-6.5)
    s[].mini_u = Float32(0.5)
    s[].mini_v = _clamp01(Float32(1.0) - t)
    s[].door_open = _smooth(Float32(0.86), Float32(0.98), t)

    # 1. Moving Glass-and-Timber Scenic Elevator Platform riding smoothly with camera!
    _add_box(s, 0.0, elev_y - Float32(0.06), 2.3, 1.55, 0.07, 1.45, 0.44, 0.29, 0.18, 3.0)
    _add_box(s, -1.48, elev_y + Float32(1.35), 2.3, 0.06, 1.38, 0.06, 0.86, 0.68, 0.28, 4.0)
    _add_box(s, 1.48, elev_y + Float32(1.35), 2.3, 0.06, 1.38, 0.06, 0.86, 0.68, 0.28, 4.0)
    _add_box(s, 0.0, elev_y + Float32(2.74), 2.3, 1.55, 0.06, 1.45, 0.34, 0.23, 0.15, 3.0)
    # Warm cabin ceiling strip light
    _add_box(s, 0.0, elev_y + Float32(2.66), 2.3, 0.95, 0.02, 0.14, 1.0 * l_on, 0.84 * l_on, 0.52 * l_on, 6.0)

    # 2. Towering Mass-Timber & Steel Structural Spine Columns
    _add_box(s, -3.4, 10.5, 0.2, 0.28, 11.2, 0.28, 0.44, 0.28, 0.17, 3.0)
    _add_box(s, 3.4, 10.5, 0.2, 0.28, 11.2, 0.28, 0.44, 0.28, 0.17, 3.0)
    _add_box(s, -3.4, 10.5, -5.2, 0.28, 11.2, 0.28, 0.44, 0.28, 0.17, 3.0)
    _add_box(s, 3.4, 10.5, -5.2, 0.28, 11.2, 0.28, 0.44, 0.28, 0.17, 3.0)

    # 3. Architectural Floor Slabs along the ride (Lobby F1, Atrium F12, Sky Lounge F24)
    # Floor 1: Granite Lobby
    _add_box(s, 0.0, -0.10, -2.5, 5.2, 0.10, 4.2, 0.26, 0.28, 0.32, 1.0)
    _add_box(s, 0.0, 0.55, -2.8, 1.65, 0.55, 0.55, 0.48, 0.31, 0.19, 3.0)  # Concierge desk
    # Floor 12 (y=6.6): Timber Atrium Terrace
    _add_box(s, 0.0, 6.5, -3.2, 4.6, 0.14, 2.8, 0.54, 0.36, 0.22, 3.0)
    _add_box(s, 0.0, 6.72, -0.5, 3.4, 0.04, 0.08, 1.0 * glow_on, 0.78 * glow_on, 0.42 * glow_on, 6.0)
    # Floor 24 (y=13.2): Sky Lounge Bar
    _add_box(s, 0.0, 13.1, -3.2, 4.6, 0.14, 2.8, 0.28, 0.30, 0.34, 1.0)
    _add_box(s, 0.0, 13.32, -0.5, 3.4, 0.04, 0.08, 0.52 * glow_on, 0.86 * glow_on, 1.0 * glow_on, 6.0)

    # 4. Floor 36 (y=20.0): Rooftop Infinity Pool Deck!
    _add_box(s, 0.0, 19.95, -2.8, 5.4, 0.16, 4.2, 0.52, 0.36, 0.24, 3.0)
    # Glowing turquoise infinity pool water surface
    _add_box(s, 0.0, 20.14, -3.6, 3.8, 0.05, 2.3, 0.18, 0.74, 0.88, 5.0)
    # Underwater pool perimeter glow strip
    _add_box(s, 0.0, 20.16, -5.9, 3.9, 0.06, 0.08, 0.38 * glow_on, 0.92 * glow_on, 1.0 * glow_on, 6.0)

    # 5. Distant Snow-Capped Alpine Mountain Silhouettes framing the glass panorama!
    _add_box(s, -9.0, 11.5, -18.0, 6.5, 11.5, 2.2, 0.82, 0.88, 0.96, 8.0)
    _add_box(s, 1.2, 13.8, -22.0, 7.8, 13.8, 2.4, 0.88, 0.84, 0.92, 8.0)
    _add_box(s, 10.5, 10.2, -17.5, 6.0, 10.2, 2.2, 0.78, 0.84, 0.94, 8.0)

    _set_light(s, 0, 0.0, elev_y + 2.4, 2.0, 8.0, 1.0, 0.88, 0.68, 2.0 * l_on)
    _set_light(s, 1, 0.0, 2.6, -2.4, 8.0, 1.0, 0.82, 0.58, 1.8 * l_on)
    _set_light(s, 2, 0.0, 8.4, -2.6, 8.0, 1.0, 0.78, 0.48, 1.9 * glow_on)
    _set_light(s, 3, 0.0, 21.8, -3.6, 12.0, 0.52, 0.88, 1.0, 2.4 * glow_on)
    s[].light_count = 4


def _rebuild_scene(s: Pointer[WalkInState, MutAnyOrigin]):
    s[].vert_count = 0
    s[].idx_count = 0
    s[].light_count = 0
    if s[].venue_id == 0:
        _build_barbershop(s)
    elif s[].venue_id == 1:
        _build_bakery(s)
    else:
        _build_alpine_tower(s)


# --- Public C-ABI Exports ---

@export("wi_state_size")
def wi_state_size() abi("C") -> Int32:
    return Int32(size_of[WalkInState]())


@export("wi_init")
def wi_init(ptr: Int, venue_id: Int32) abi("C"):
    var s = _st(ptr)
    s[].venue_id = max(Int32(0), min(Int32(2), venue_id))
    s[].scroll_t = 0.0
    s[].switch_lights = 1
    s[].switch_ovens = 1
    _rebuild_scene(s)


@export("wi_update")
def wi_update(ptr: Int, scroll_t: Float32, switch_lights: Int32, switch_ovens: Int32) abi("C"):
    var s = _st(ptr)
    s[].scroll_t = _clamp01(scroll_t)
    s[].switch_lights = switch_lights
    s[].switch_ovens = switch_ovens
    _rebuild_scene(s)


@export("wi_verts_ptr")
def wi_verts_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_verts[0]))

@export("wi_indices_ptr")
def wi_indices_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_indices[0]))

@export("wi_lights_ptr")
def wi_lights_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_lights[0]))

@export("wi_get_vert_count")
def wi_get_vert_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].vert_count

@export("wi_get_idx_count")
def wi_get_idx_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].idx_count

@export("wi_get_light_count")
def wi_get_light_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].light_count

@export("wi_get_cam_x")
def wi_get_cam_x(ptr: Int) abi("C") -> Float32: return _st(ptr)[].cam_x

@export("wi_get_cam_y")
def wi_get_cam_y(ptr: Int) abi("C") -> Float32: return _st(ptr)[].cam_y

@export("wi_get_cam_z")
def wi_get_cam_z(ptr: Int) abi("C") -> Float32: return _st(ptr)[].cam_z

@export("wi_get_tgt_x")
def wi_get_tgt_x(ptr: Int) abi("C") -> Float32: return _st(ptr)[].tgt_x

@export("wi_get_tgt_y")
def wi_get_tgt_y(ptr: Int) abi("C") -> Float32: return _st(ptr)[].tgt_y

@export("wi_get_tgt_z")
def wi_get_tgt_z(ptr: Int) abi("C") -> Float32: return _st(ptr)[].tgt_z

@export("wi_get_mini_u")
def wi_get_mini_u(ptr: Int) abi("C") -> Float32: return _st(ptr)[].mini_u

@export("wi_get_mini_v")
def wi_get_mini_v(ptr: Int) abi("C") -> Float32: return _st(ptr)[].mini_v

@export("wi_get_door_open")
def wi_get_door_open(ptr: Int) abi("C") -> Float32: return _st(ptr)[].door_open

@export("wi_get_floor_num")
def wi_get_floor_num(ptr: Int) abi("C") -> Int32: return _st(ptr)[].floor_num
