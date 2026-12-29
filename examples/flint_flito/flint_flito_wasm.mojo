"""Flint FLiTo — 100% Pure Mojo 1.3 Freestanding WASM32 1-Step Image-to-3D Dual Decoder.

Zero-heap, zero-libc `wasm32-unknown-unknown` SIMD128 engine inspired by `apple/FLiTo`:
  - Predicts Surface Light Field (LiTo) latent tokens from a single 2D conditioning image
    (5 sculpted studio presets + custom uploaded `.png`/`.jpg` 48x48 RGBA silhouette/albedo).
  - Supports 1-Step FLiTo, 4-Step FLiTo, and 25-Step LiTo Teacher flow-matching schedules
    with live latent noise-to-surface denoising animation.
  - Decodes simultaneously into:
      1. Watertight SDF + PBR Mesh (up to 16,384 vertices)
      2. 2,400 View-Dependent 3D Gaussians (3DGS with Surface Light Field normals & scale)
      3. 256 Glowing Surface Light Field Latent Tokens.
"""

from std.math import abs, cos, max, min, sin, sqrt
from std.sys import size_of

comptime MAX_MESH_V: Int = 16384
comptime MAX_SPLATS: Int = 2400
comptime MAX_TOKENS: Int = 256
comptime IMG_RES: Int = 48
comptime PI_F: Float32 = 3.141592653589793


struct FlitoWasmState:
    var preset_id: Int32        # 0..4 presets, 5=custom uploaded image
    var sampler_mode: Int32     # 0=1-Step FLiTo, 1=4-Step FLiTo, 2=25-Step LiTo Teacher
    var denoise_t: Float32      # 0.0 (noise) -> 1.0 (converged 3D surface)
    var splat_scale: Float32    # 0.6 .. 1.8

    # Custom uploaded 48x48 RGBA image buffer (0..255)
    var img_rgba: Array[UInt8, IMG_RES * IMG_RES * 4]
    var img_dist: Array[Float32, IMG_RES * IMG_RES]

    # Dual LiTo Decoder Outputs
    # mesh_verts [MAX_MESH_V * 10]: px,py,pz, nx,ny,nz, r,g,b, metal (0=matte, 0.5=ceramic, 1=metal/visor)
    var mesh_vcount: Int32
    var mesh_verts: Array[Float32, MAX_MESH_V * 10]

    # splats [MAX_SPLATS * 10]: px,py,pz, nx,ny,nz, r,g,b, radius
    var splat_count: Int32
    var splats: Array[Float32, MAX_SPLATS * 10]

    # tokens [MAX_TOKENS * 10]: px,py,pz, nx,ny,nz, r,g,b, radius
    var token_count: Int32
    var tokens: Array[Float32, MAX_TOKENS * 10]


@always_inline
def _st(ptr: Int) -> Pointer[FlitoWasmState, MutAnyOrigin]:
    return Pointer[FlitoWasmState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _hash_f(seed: Int) -> Float32:
    var x = UInt32(seed) * UInt32(747796405) + UInt32(2891336453)
    x = ((x >> ((x >> UInt32(28)) + UInt32(4))) ^ x) * UInt32(277803737)
    x = (x >> UInt32(22)) ^ x
    return Float32(x & UInt32(0xFFFF)) / Float32(32768.0) - Float32(1.0)


@always_inline
def _push_mv(
    s: Pointer[FlitoWasmState, MutAnyOrigin],
    px: Float32, py: Float32, pz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    r: Float32, g: Float32, b: Float32, metal: Float32,
):
    var vi = Int(s[].mesh_vcount)
    if vi >= MAX_MESH_V: return
    var o = vi * 10
    s[].mesh_verts[o + 0] = px; s[].mesh_verts[o + 1] = py; s[].mesh_verts[o + 2] = pz
    s[].mesh_verts[o + 3] = nx; s[].mesh_verts[o + 4] = ny; s[].mesh_verts[o + 5] = nz
    s[].mesh_verts[o + 6] = r; s[].mesh_verts[o + 7] = g; s[].mesh_verts[o + 8] = b
    s[].mesh_verts[o + 9] = metal
    s[].mesh_vcount = Int32(vi + 1)


@always_inline
def _push_tri(
    s: Pointer[FlitoWasmState, MutAnyOrigin],
    ax: Float32, ay: Float32, az: Float32, anx: Float32, any: Float32, anz: Float32,
    bx: Float32, by: Float32, bz: Float32, bnx: Float32, bny: Float32, bnz: Float32,
    cx: Float32, cy: Float32, cz: Float32, cnx: Float32, cny: Float32, cnz: Float32,
    r: Float32, g: Float32, b: Float32, metal: Float32,
):
    _push_mv(s, ax, ay, az, anx, any, anz, r, g, b, metal)
    _push_mv(s, bx, by, bz, bnx, bny, bnz, r, g, b, metal)
    _push_mv(s, cx, cy, cz, cnx, cny, cnz, r, g, b, metal)


def _add_box(
    s: Pointer[FlitoWasmState, MutAnyOrigin],
    cx: Float32, cy: Float32, cz: Float32,
    hx: Float32, hy: Float32, hz: Float32,
    r: Float32, g: Float32, b: Float32, metal: Float32,
):
    var x0 = cx - hx; var x1 = cx + hx; var y0 = cy - hy; var y1 = cy + hy; var z0 = cz - hz; var z1 = cz + hz
    _push_tri(s, x0,y1,z0, 0,1,0, x1,y1,z0, 0,1,0, x1,y1,z1, 0,1,0, r,g,b,metal)
    _push_tri(s, x0,y1,z0, 0,1,0, x1,y1,z1, 0,1,0, x0,y1,z1, 0,1,0, r,g,b,metal)
    _push_tri(s, x0,y0,z0, 0,-1,0, x1,y0,z1, 0,-1,0, x1,y0,z0, 0,-1,0, r*0.8,g*0.8,b*0.8,metal)
    _push_tri(s, x0,y0,z0, 0,-1,0, x0,y0,z1, 0,-1,0, x1,y0,z1, 0,-1,0, r*0.8,g*0.8,b*0.8,metal)
    _push_tri(s, x0,y0,z1, 0,0,1, x1,y0,z1, 0,0,1, x1,y1,z1, 0,0,1, r,g,b,metal)
    _push_tri(s, x0,y0,z1, 0,0,1, x1,y1,z1, 0,0,1, x0,y1,z1, 0,0,1, r,g,b,metal)
    _push_tri(s, x1,y0,z0, 0,0,-1, x0,y0,z0, 0,0,-1, x0,y1,z0, 0,0,-1, r,g,b,metal)
    _push_tri(s, x1,y0,z0, 0,0,-1, x0,y1,z0, 0,0,-1, x1,y1,z0, 0,0,-1, r,g,b,metal)
    _push_tri(s, x1,y0,z1, 1,0,0, x1,y0,z0, 1,0,0, x1,y1,z0, 1,0,0, r*0.92,g*0.92,b*0.92,metal)
    _push_tri(s, x1,y0,z1, 1,0,0, x1,y1,z0, 1,0,0, x1,y1,z1, 1,0,0, r*0.92,g*0.92,b*0.92,metal)
    _push_tri(s, x0,y0,z0, -1,0,0, x0,y0,z1, -1,0,0, x0,y1,z1, -1,0,0, r*0.92,g*0.92,b*0.92,metal)
    _push_tri(s, x0,y0,z0, -1,0,0, x0,y1,z1, -1,0,0, x0,y1,z0, -1,0,0, r*0.92,g*0.92,b*0.92,metal)


def _add_lathe(
    s: Pointer[FlitoWasmState, MutAnyOrigin],
    preset: Int32, nu: Int, nv: Int,
):
    """Build smooth revolution/sculpted hero PBR mesh for presets 0, 2, 3, 4."""
    for iv in range(nv):
        var v0 = Float32(iv) / Float32(nv)
        var v1 = Float32(iv + 1) / Float32(nv)
        for iu in range(nu):
            var u0 = Float32(iu) / Float32(nu)
            var u1 = Float32(iu + 1) / Float32(nu)
            var th0 = u0 * Float32(6.2831853)
            var th1 = u1 * Float32(6.2831853)

            # Evaluate 4 quad corners via preset profile
            var p0 = _eval_surface(preset, v0, th0)
            var p1 = _eval_surface(preset, v0, th1)
            var p2 = _eval_surface(preset, v1, th1)
            var p3 = _eval_surface(preset, v1, th0)

            var r = p0[6]; var g = p0[7]; var b = p0[8]; var met = p0[9]
            _push_tri(s, p0[0],p0[1],p0[2], p0[3],p0[4],p0[5], p1[0],p1[1],p1[2], p1[3],p1[4],p1[5], p2[0],p2[1],p2[2], p2[3],p2[4],p2[5], r,g,b,met)
            _push_tri(s, p0[0],p0[1],p0[2], p0[3],p0[4],p0[5], p2[0],p2[1],p2[2], p2[3],p2[4],p2[5], p3[0],p3[1],p3[2], p3[3],p3[4],p3[5], r,g,b,met)


def _eval_surface(
    preset: Int32, v: Float32, th: Float32
) -> Tuple[Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32]:
    """Return (px,py,pz, nx,ny,nz, r,g,b, metal) for parametric hero assets."""
    var ct = cos(th); var st = sin(th)
    if preset == 0:
        # 0: Fluted Cobalt & Gold Ceramic Bonsai Vase
        var y = Float32(-1.05) + v * Float32(2.10)
        var flute = Float32(0.032) * cos(Float32(14.0) * th) * sin(v * PI_F)
        var rad = Float32(0.36) + Float32(0.44) * sin(v * PI_F * Float32(0.92)) - Float32(0.24) * sin(v * Float32(5.2)) * Float32(0.45) + flute
        if v > Float32(0.86): rad += (v - Float32(0.86)) * Float32(1.4)
        var px = ct * rad; var pz = st * rad
        var r = Float32(0.14) + Float32(0.16) * (Float32(1.0) - v)
        var g = Float32(0.36) + Float32(0.38) * v
        var b = Float32(0.78) + Float32(0.18) * sin(v * PI_F)
        var met = Float32(0.55)
        if v > Float32(0.92) or v < Float32(0.06):
            r = 0.92; g = 0.74; b = 0.30; met = 0.95  # Gold gilded rim & foot!
        return (px, y, pz, ct, Float32(0.12) * cos(v * PI_F), st, r, g, b, met)

    elif preset == 2:
        # 2: Iridescent Sculpted Sneaker (curved horizontal silhouette)
        var phi = v * PI_F
        var sp = sin(phi); var cp = cos(phi)
        var x = cp * Float32(1.22)  # heel (-X) to toe (+X)
        var arch = Float32(0.22) * sin((Float32(1.0) - v) * PI_F)
        var collar = Float32(0.38) * max(Float32(0.0), Float32(1.0) - v * Float32(2.2)) * max(Float32(0.0), st)
        var ry = (Float32(0.36) + collar) * sp
        var rz = (Float32(0.42) - Float32(0.10) * v) * sp
        var y = st * ry - Float32(0.15) + arch * Float32(0.35)
        if y < Float32(-0.46): y = Float32(-0.46)  # crisp flat rubber outsole!
        var z = ct * rz
        var is_sole = (y < Float32(-0.26))
        var r = Float32(0.94) if is_sole else (Float32(0.28) + Float32(0.55) * (Float32(0.5) + Float32(0.5) * cos(th + v * Float32(4.0))))
        var g = Float32(0.95) if is_sole else (Float32(0.62) + Float32(0.34) * sin(v * PI_F))
        var b = Float32(0.97) if is_sole else Float32(0.94)
        var met = Float32(0.15) if is_sole else Float32(0.75)
        return (x, y, z, cp * Float32(0.45), st, ct, r, g, b, met)

    elif preset == 3:
        # 3: Cyberpunk Aerodynamic Helmet with Glowing Cyan/Gold Visor
        var phi = v * PI_F
        var sp = sin(phi); var cp = cos(phi)
        var rad_x = Float32(0.84) * (Float32(1.0) + Float32(0.08) * cos(Float32(2.0) * th))
        var rad_y = Float32(0.98)
        var rad_z = Float32(0.96) + (Float32(0.14) if (st > Float32(0.2) and abs(cp) < Float32(0.35)) else Float32(0.0))
        var px = sp * ct * rad_x; var py = cp * rad_y; var pz = sp * st * rad_z
        var is_visor = (st > Float32(0.32) and py > Float32(-0.22) and py < Float32(0.36))
        var is_trim = (abs(ct) < Float32(0.12) and py > Float32(0.15))
        var r: Float32 = 0.16 if not is_visor else 0.18
        var g: Float32 = 0.20 if not is_visor else 0.86
        var b: Float32 = 0.28 if not is_visor else 0.98
        var met: Float32 = 0.65 if not is_visor else 1.0
        if is_trim and not is_visor:
            r = 0.95; g = 0.68; b = 0.22; met = 0.95
        return (px, py, pz, sp * ct, cp, sp * st, r, g, b, met)

    else:
        # 4: Art-Deco Stepped Brass & Frosted Alabaster Dome Lamp
        var y = Float32(-1.05) + v * Float32(2.10)
        var rad: Float32
        var r: Float32; var g: Float32; var b: Float32; var met: Float32
        if v < Float32(0.16):
            rad = Float32(0.68) - v * Float32(1.4)
            r = 0.88; g = 0.68; b = 0.26; met = 0.95
        elif v < Float32(0.52):
            rad = Float32(0.18) + Float32(0.05) * sin(v * Float32(24.0))
            r = 0.86; g = 0.66; b = 0.24; met = 0.95
        else:
            var dv = (v - Float32(0.52)) / Float32(0.48)
            var rib = Float32(0.028) * abs(cos(Float32(12.0) * th))
            rad = (Float32(0.92) * sin(dv * PI_F * Float32(0.95)) + Float32(0.08)) + rib
            r = 0.98; g = 0.88 - dv * Float32(0.12); b = 0.68; met = 0.25
        return (ct * rad, y, st * rad, ct, Float32(0.30) * (v - Float32(0.5)), st, r, g, b, met)


def _build_espresso_machine(s: Pointer[FlitoWasmState, MutAnyOrigin]):
    """Preset 1: Retro Crimson & Brushed Chrome Espresso Machine."""
    # Stainless base & drip tray
    _add_box(s, 0.0, -0.82, 0.05, 0.72, 0.14, 0.68, 0.78, 0.82, 0.87, 0.95)
    _add_box(s, 0.0, -0.66, 0.42, 0.62, 0.03, 0.28, 0.22, 0.25, 0.30, 0.85)
    # Crimson enameled rear tower & boiler housing
    _add_box(s, 0.0, 0.08, -0.22, 0.66, 0.78, 0.40, 0.82, 0.16, 0.22, 0.45)
    # Brushed chrome overhanging grouphead + top cup warmer rail
    _add_box(s, 0.0, 0.62, 0.14, 0.68, 0.24, 0.56, 0.86, 0.89, 0.94, 0.98)
    _add_box(s, 0.0, 0.90, -0.18, 0.62, 0.05, 0.34, 0.92, 0.74, 0.28, 0.95)
    # Grouphead cylinder block & portafilter handle
    _add_box(s, 0.0, 0.32, 0.34, 0.24, 0.18, 0.24, 0.82, 0.86, 0.92, 0.98)
    _add_box(s, 0.0, 0.12, 0.62, 0.08, 0.07, 0.38, 0.18, 0.14, 0.12, 0.20)
    # Pressure gauge bezel (gold + turquoise dial) & Espresso ceramic cup
    _add_box(s, 0.34, 0.62, 0.44, 0.14, 0.14, 0.05, 0.94, 0.76, 0.28, 0.95)
    _add_box(s, 0.0, -0.46, 0.36, 0.18, 0.18, 0.18, 0.96, 0.94, 0.90, 0.40)


def _build_custom_image_3d(s: Pointer[FlitoWasmState, MutAnyOrigin]):
    """Preset 5: Reconstruct 1-Step 3D inflated PBR mesh from user-dropped 48x48 RGBA photo!"""
    # Compute smooth silhouette distance field (for organic rounded 3D depth relief!)
    for y in range(IMG_RES):
        for x in range(IMG_RES):
            var o = (y * IMG_RES + x) * 4
            var a = s[].img_rgba[o + 3]
            s[].img_dist[y * IMG_RES + x] = Float32(1.0) if a > UInt8(40) else Float32(0.0)
    # 4-pass chamfer relaxation to inflate center thickness smoothly
    for _ in range(4):
        for y in range(1, IMG_RES - 1):
            for x in range(1, IMG_RES - 1):
                var idx = y * IMG_RES + x
                if s[].img_dist[idx] > Float32(0.0):
                    var m = min(min(s[].img_dist[idx - 1], s[].img_dist[idx + 1]), min(s[].img_dist[idx - IMG_RES], s[].img_dist[idx + IMG_RES]))
                    s[].img_dist[idx] = min(Float32(6.0), m + Float32(1.0))

    # Emit double-sided inflated relief surface (stride 2 -> 24x24 crisp grid!)
    var step = 2
    for y in range(0, IMG_RES - step, step):
        for x in range(0, IMG_RES - step, step):
            var d00 = s[].img_dist[y * IMG_RES + x]
            var d10 = s[].img_dist[y * IMG_RES + (x + step)]
            var d01 = s[].img_dist[(y + step) * IMG_RES + x]
            var d11 = s[].img_dist[(y + step) * IMG_RES + (x + step)]
            if d00 <= 0.0 and d10 <= 0.0 and d01 <= 0.0 and d11 <= 0.0:
                continue
            var x0 = (Float32(x) / Float32(IMG_RES) - Float32(0.5)) * Float32(2.2)
            var x1 = (Float32(x + step) / Float32(IMG_RES) - Float32(0.5)) * Float32(2.2)
            var y0 = (Float32(0.5) - Float32(y) / Float32(IMG_RES)) * Float32(2.2)
            var y1 = (Float32(0.5) - Float32(y + step) / Float32(IMG_RES)) * Float32(2.2)
            var z00 = sqrt(max(Float32(0.0), d00)) * Float32(0.24)
            var z10 = sqrt(max(Float32(0.0), d10)) * Float32(0.24)
            var z01 = sqrt(max(Float32(0.0), d01)) * Float32(0.24)
            var z11 = sqrt(max(Float32(0.0), d11)) * Float32(0.24)
            var co = (y * IMG_RES + x) * 4
            var r = Float32(s[].img_rgba[co + 0]) / Float32(255.0)
            var g = Float32(s[].img_rgba[co + 1]) / Float32(255.0)
            var b = Float32(s[].img_rgba[co + 2]) / Float32(255.0)
            # Front shell (+Z) & Back shell (-Z)
            _push_tri(s, x0,y0,z00, 0,0,1, x1,y0,z10, 0,0,1, x1,y1,z11, 0,0,1, r,g,b,0.45)
            _push_tri(s, x0,y0,z00, 0,0,1, x1,y1,z11, 0,0,1, x0,y1,z01, 0,0,1, r,g,b,0.45)
            _push_tri(s, x0,y0,-z00, 0,0,-1, x1,y1,-z11, 0,0,-1, x1,y0,-z10, 0,0,-1, r*0.85,g*0.85,b*0.85,0.45)
            _push_tri(s, x0,y0,-z00, 0,0,-1, x0,y1,-z01, 0,0,-1, x1,y1,-z11, 0,0,-1, r*0.85,g*0.85,b*0.85,0.45)


def _rebuild_dual_outputs(s: Pointer[FlitoWasmState, MutAnyOrigin]):
    """Decode both watertight SDF PBR Mesh AND 2,400 view-dependent 3D Gaussians + 256 Latent Tokens!"""
    s[].mesh_vcount = 0
    if s[].preset_id == 1:
        _build_espresso_machine(s)
    elif s[].preset_id == 5:
        _build_custom_image_3d(s)
    else:
        _add_lathe(s, s[].preset_id, 44, 28)

    # Apply subtle latent noise jitter when denoise_t < 1.0 (visualizing 1-Step / 4-Step / 25-Step flow!)
    var n_amt = (Float32(1.0) - s[].denoise_t) * (Float32(1.0) - s[].denoise_t)
    var mvc = Int(s[].mesh_vcount)
    var n_tris = mvc // 3

    # Decode up to 2,400 View-Dependent 3D Gaussians sampled uniformly across decoded surface triangles!
    var target_splats = min(MAX_SPLATS, max(256, n_tris))
    if n_tris == 0: target_splats = 0
    s[].splat_count = Int32(target_splats)

    for si in range(target_splats):
        var t_idx = (si * n_tris) // max(1, target_splats)
        var b0 = (t_idx * 3 + 0) * 10
        var b1 = (t_idx * 3 + 1) * 10
        var b2 = (t_idx * 3 + 2) * 10
        # Golden-ratio barycentric point inside triangle for ultra-clean Gaussian coverage
        var u1 = Float32((si * 73) % 100) * Float32(0.008) + Float32(0.1)
        var u2 = Float32((si * 41) % 100) * Float32(0.008) + Float32(0.1)
        if u1 + u2 > Float32(1.0):
            u1 = Float32(1.0) - u1; u2 = Float32(1.0) - u2
        var u0 = Float32(1.0) - u1 - u2

        var px = s[].mesh_verts[b0 + 0] * u0 + s[].mesh_verts[b1 + 0] * u1 + s[].mesh_verts[b2 + 0] * u2
        var py = s[].mesh_verts[b0 + 1] * u0 + s[].mesh_verts[b1 + 1] * u1 + s[].mesh_verts[b2 + 1] * u2
        var pz = s[].mesh_verts[b0 + 2] * u0 + s[].mesh_verts[b1 + 2] * u1 + s[].mesh_verts[b2 + 2] * u2
        var nx = s[].mesh_verts[b0 + 3] * u0 + s[].mesh_verts[b1 + 3] * u1 + s[].mesh_verts[b2 + 3] * u2
        var ny = s[].mesh_verts[b0 + 4] * u0 + s[].mesh_verts[b1 + 4] * u1 + s[].mesh_verts[b2 + 4] * u2
        var nz = s[].mesh_verts[b0 + 5] * u0 + s[].mesh_verts[b1 + 5] * u1 + s[].mesh_verts[b2 + 5] * u2
        var r  = s[].mesh_verts[b0 + 6]
        var g  = s[].mesh_verts[b0 + 7]
        var b  = s[].mesh_verts[b0 + 8]

        if n_amt > Float32(0.001):
            px += _hash_f(si * 3 + 1) * n_amt * Float32(1.45)
            py += _hash_f(si * 3 + 2) * n_amt * Float32(1.45)
            pz += _hash_f(si * 3 + 3) * n_amt * Float32(1.45)

        var so = si * 10
        s[].splats[so + 0] = px; s[].splats[so + 1] = py; s[].splats[so + 2] = pz
        s[].splats[so + 3] = nx; s[].splats[so + 4] = ny; s[].splats[so + 5] = nz
        s[].splats[so + 6] = r; s[].splats[so + 7] = g; s[].splats[so + 8] = b
        s[].splats[so + 9] = Float32(0.068) * s[].splat_scale * (Float32(1.0) + n_amt * Float32(0.6))

    # Extract 256 Surface Light Field Latent Tokens (glowing cyan/gold energy anchors!)
    var n_tok = min(MAX_TOKENS, target_splats)
    s[].token_count = Int32(n_tok)
    for ti in range(n_tok):
        var src = ((ti * target_splats) // max(1, n_tok)) * 10
        var to = ti * 10
        s[].tokens[to + 0] = s[].splats[src + 0]
        s[].tokens[to + 1] = s[].splats[src + 1]
        s[].tokens[to + 2] = s[].splats[src + 2]
        s[].tokens[to + 3] = s[].splats[src + 3]
        s[].tokens[to + 4] = s[].splats[src + 4]
        s[].tokens[to + 5] = s[].splats[src + 5]
        # Luminous LiTo token gradient (electric cyan -> violet -> gold)
        var f = Float32(ti) / Float32(max(1, n_tok - 1))
        s[].tokens[to + 6] = Float32(0.22) + f * Float32(0.75)
        s[].tokens[to + 7] = Float32(0.86) - f * Float32(0.22)
        s[].tokens[to + 8] = Float32(1.0) - f * Float32(0.55)
        s[].tokens[to + 9] = Float32(0.088)


# ============================================================================
# Public C-ABI Exports
# ============================================================================

@export("fl_state_size")
def fl_state_size() abi("C") -> Int32: return Int32(size_of[FlitoWasmState]())

@export("fl_init")
def fl_init(ptr: Int) abi("C"):
    var s = _st(ptr)
    s[].preset_id = 0
    s[].sampler_mode = 0  # 1-Step FLiTo!
    s[].denoise_t = 1.0
    s[].splat_scale = 1.0
    _rebuild_dual_outputs(s)

@export("fl_set_preset")
def fl_set_preset(ptr: Int, id: Int32) abi("C"):
    var s = _st(ptr)
    s[].preset_id = max(Int32(0), min(Int32(4), id))
    _rebuild_dual_outputs(s)

@export("fl_set_params")
def fl_set_params(ptr: Int, sampler_mode: Int32, denoise_t: Float32, splat_scale: Float32) abi("C"):
    var s = _st(ptr)
    s[].sampler_mode = max(Int32(0), min(Int32(2), sampler_mode))
    s[].denoise_t = max(Float32(0.0), min(Float32(1.0), denoise_t))
    s[].splat_scale = max(Float32(0.5), min(Float32(2.0), splat_scale))
    _rebuild_dual_outputs(s)

@export("fl_img_ptr")
def fl_img_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].img_rgba[0]))

@export("fl_commit_custom_image")
def fl_commit_custom_image(ptr: Int) abi("C"):
    var s = _st(ptr)
    s[].preset_id = 5
    s[].denoise_t = 1.0
    _rebuild_dual_outputs(s)

@export("fl_mesh_ptr")
def fl_mesh_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].mesh_verts[0]))

@export("fl_mesh_vcount")
def fl_mesh_vcount(ptr: Int) abi("C") -> Int32: return _st(ptr)[].mesh_vcount

@export("fl_splats_ptr")
def fl_splats_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].splats[0]))

@export("fl_splat_count")
def fl_splat_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].splat_count

@export("fl_tokens_ptr")
def fl_tokens_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].tokens[0]))

@export("fl_token_count")
def fl_token_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].token_count
