"""High-craft 512x512 procedural PBR textures (TexCanvas -> albedo + normal + ORM),
pure-Mojo Radiance RGBE `.hdr` golden-hour coastal environment map, feathered RGBA chimney
smoke wisps, and 12-sample BVH8 sky-cavity AO for `examples/sketches/harbor_keep`.

100% Pure Mojo 1.2 — zero external image files or C/C++ wrappers.
"""
from std.collections import List
from std.math import abs, cos, exp, floor, log2, max, min, sin, sqrt
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.physics.bvh import Bvh8MeshCollider, MeshTriangle
from flint.platform.os import file_size, write_file_durable
from flint.procedural.noise import fbm2d
from flint.procedural.textures import TexCanvas, mat_pbr
from flint.render.material_graph import MAT_FLAG_ALPHA_BLEND, MAT_FLAG_DOUBLE_SIDED
from flint.sketch import Stage3D, StageMaterial

comptime _PI: Float32 = 3.14159265359
comptime _TAU: Float32 = 6.28318530718


@always_inline
def hash2d(ix: Int, iy: Int) -> Float32:
    var h = UInt32(ix * 374761393 + iy * 668265263) ^ UInt32(0x9E3779B9)
    h = (h ^ (h >> UInt32(13))) * UInt32(1274126177)
    h = h ^ (h >> UInt32(16))
    return Float32(h & UInt32(0x00FFFFFF)) / Float32(16777216.0)


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _u8(v: Float32) -> Int:
    return Int(_clamp01(v) * Float32(255.0) + Float32(0.5))


@always_inline
def _argb(r: Float32, g: Float32, b: Float32, a: Float32 = 1.0) -> UInt32:
    return (
        (UInt32(_u8(a)) << UInt32(24))
        | (UInt32(_u8(r)) << UInt32(16))
        | (UInt32(_u8(g)) << UInt32(8))
        | UInt32(_u8(b))
    )


def _append_str(mut buf: List[UInt8], s: String):
    var b = s.as_bytes()
    for i in range(len(b)):
        buf.append(b[i])


def _append_rgbe(mut buf: List[UInt8], r: Float32, g: Float32, b: Float32):
    var v = max(r, max(g, b))
    if v < Float32(1e-32):
        buf.append(0)
        buf.append(0)
        buf.append(0)
        buf.append(0)
        return
    var e = Int(floor(log2(v))) + 1
    var scale = Float32(256.0) / (Float32(2.0) ** Float32(e))
    buf.append(UInt8(max(0, min(255, Int(r * scale)))))
    buf.append(UInt8(max(0, min(255, Int(g * scale)))))
    buf.append(UInt8(max(0, min(255, Int(b * scale)))))
    buf.append(UInt8(max(0, min(255, e + 128))))


def ensure_harbor_hdr_probe(path: String) -> Bool:
    """Synthesizes a pure-Mojo Radiance RGBE `.hdr` coastal golden-hour environment map
    (warm upper-left sun lobe, luminous misty pale silver-blue horizon, dark coastal sea floor)."""
    if file_size(path) > 1024:
        return True
    comptime W = 256
    comptime H = 128
    var out = List[UInt8](capacity=W * H * 4 + 128)
    _append_str(out, "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 128 +X 256\n")

    # Sun direction matching golden afternoon front-left sunlight (az ~ 44 deg, el ~ 28 deg)
    var az = Float32(44.0) * Float32(0.0174532925)
    var el = Float32(28.0) * Float32(0.0174532925)
    var sun_dir = Vec3(sin(az) * cos(el), sin(el), cos(az) * cos(el)).normalized()

    for y in range(H):
        var v = (Float32(y) + Float32(0.5)) / Float32(H)
        var theta = v * _PI  # 0 = zenith (+Y), PI = nadir (-Y)
        var sin_t = sin(theta)
        var cos_t = cos(theta)
        for x in range(W):
            var u = (Float32(x) + Float32(0.5)) / Float32(W)
            var phi = (u - Float32(0.5)) * _TAU
            var dir = Vec3(sin_t * cos(phi), cos_t, sin_t * sin(phi)).normalized()

            var r: Float32
            var g: Float32
            var b: Float32
            if dir.y >= Float32(0.0):
                # Luminous sun-bleached misty coastal horizon fading into pale cool sky blue!
                var elev = _clamp01(dir.y)
                var hz = exp(-elev * Float32(3.2))
                var sky_r = Float32(0.52) * (Float32(1.0) - hz) + Float32(1.56) * hz
                var sky_g = Float32(0.66) * (Float32(1.0) - hz) + Float32(1.60) * hz
                var sky_b = Float32(0.84) * (Float32(1.0) - hz) + Float32(1.66) * hz
                var cloud = fbm2d(u * Float32(6.0), v * Float32(4.0), octaves=3)
                var veil = Float32(0.92) + Float32(0.16) * cloud
                r = sky_r * veil
                g = sky_g * veil
                b = sky_b * veil
                var mu = max(Float32(0.0), dir.dot(sun_dir))
                var mie = (mu ** Float32(6.0)) * Float32(1.45) + (mu ** Float32(34.0)) * Float32(4.8)
                var disk = (mu ** Float32(280.0)) * Float32(22.0)
                r += (mie + disk) * Float32(1.08)
                g += (mie + disk) * Float32(0.80)
                b += (mie + disk) * Float32(0.42)
            else:
                # Deep dark coastal slate-navy sea reflection below horizon
                var dip = _clamp01(-dir.y)
                var hz = exp(-dip * Float32(7.0))
                r = Float32(0.08) * (Float32(1.0) - hz) + Float32(0.82) * hz
                g = Float32(0.13) * (Float32(1.0) - hz) + Float32(0.88) * hz
                b = Float32(0.20) * (Float32(1.0) - hz) + Float32(0.95) * hz
            _append_rgbe(out, r, g, b)
    return write_file_durable(path, out)


def _vector(data: List[Float32], vertex: Int) -> Vec3:
    var i = vertex * 3
    return Vec3(data[i], data[i + 1], data[i + 2])


struct HarborCavityBaker(Movable):
    """12-sample BVH8 hemisphere sky-AO baked into vertex sRGB colors for crisp medieval crevices."""
    var tree: Bvh8MeshCollider

    def __init__(out self):
        self.tree = Bvh8MeshCollider()

    def add(mut self, mesh: NativeMesh):
        var count = mesh.vertex_count()
        for i in range(len(mesh.indices) // 3):
            var a = mesh.indices[i * 3]
            var b = mesh.indices[i * 3 + 1]
            var c = mesh.indices[i * 3 + 2]
            if a < 0 or b < 0 or c < 0 or a >= count or b >= count or c >= count:
                continue
            self.tree.triangles.append(
                MeshTriangle(
                    _vector(mesh.positions, a),
                    _vector(mesh.positions, b),
                    _vector(mesh.positions, c),
                )
            )

    def build(mut self):
        self.tree.build_tree()

    def shade(self, mut mesh: NativeMesh, radius: Float32 = 3.2, strength: Float32 = 0.56):
        var count = mesh.vertex_count()
        if self.tree.root_node < 0 or count == 0 or len(mesh.normals) != count * 3:
            return
        if len(mesh.colors) == 0:
            mesh.colors = List[UInt8](length=count * 4, fill=255)
        if len(mesh.colors) != count * 4:
            return

        var inward = List[Vec3](length=count, fill=Vec3())
        for i in range(len(mesh.indices) // 3):
            var a = mesh.indices[i * 3]
            var b = mesh.indices[i * 3 + 1]
            var c = mesh.indices[i * 3 + 2]
            if a < 0 or b < 0 or c < 0 or a >= count or b >= count or c >= count:
                continue
            var pa = _vector(mesh.positions, a)
            var pb = _vector(mesh.positions, b)
            var pc = _vector(mesh.positions, c)
            var center = (pa + pb + pc) * Float32(1.0 / 3.0)
            inward[a] = inward[a] + (center - pa).normalized()
            inward[b] = inward[b] + (center - pb).normalized()
            inward[c] = inward[c] + (center - pc).normalized()

        comptime SAMPLES = 12
        var samples = List[Vec3](capacity=SAMPLES)
        for i in range(SAMPLES):
            var r2 = (Float32(i) + Float32(0.5)) / Float32(SAMPLES)
            var r = sqrt(r2)
            var phi = Float32(i) * Float32(2.39996323)
            samples.append(Vec3(r * cos(phi), r * sin(phi), sqrt(Float32(1.0) - r2)))

        for i in range(count):
            var n = _vector(mesh.normals, i).normalized()
            if n.length_squared() < Float32(0.5):
                continue
            var axis = Vec3(0.0, 0.0, 1.0) if abs(n.z) < Float32(0.87) else Vec3(0.0, 1.0, 0.0)
            var tangent = axis.cross(n).normalized()
            var bitangent = n.cross(tangent)
            var inset = (inward[i] - n * n.dot(inward[i])).normalized()
            var origin = _vector(mesh.positions, i) + n * Float32(0.015) + inset * Float32(0.025)
            var blocked = Float32(0.0)
            for s in samples:
                var ray = tangent * s.x + bitangent * s.y + n * s.z
                var h = self.tree.raycast(origin, ray, radius)
                if h.hit:
                    var near = Float32(1.0) - h.t / radius
                    blocked += near * near
            var gain = sqrt(max(Float32(0.20), Float32(1.0) - strength * blocked / Float32(SAMPLES)))
            for ch in range(3):
                var j = i * 4 + ch
                mesh.colors[j] = UInt8(min(Float32(255.0), Float32(mesh.colors[j]) * gain + Float32(0.5)))


def _make_stone_masonry_textures(
    mut stage: Stage3D,
    base_rgb: Vec3,
    mortar_rgb: Vec3,
    rows: Int,
    cols: Int,
    seed: Int,
    normal_strength: Float32,
    roughness: Float32,
    moss_amt: Float32 = 0.14,
) -> StageMaterial:
    """512x512 irregular weathered medieval ashlar/cobble stone masonry with beveled blocks,
    pitted limestone cavities, mineral stain variation & subtle mossy mortar joints."""
    comptime SZ = 512
    var alb = TexCanvas(SZ, SZ)
    var hgt = TexCanvas(SZ, SZ)
    var rgh = TexCanvas(SZ, SZ)
    for y in range(SZ):
        var v = Float32(y) / Float32(SZ)
        var rf = v * Float32(rows)
        var ri = Int(rf)
        var ry = rf - Float32(ri)
        var row_jit = hash2d(ri + seed * 19, seed * 7 + 3)
        var stagger = Float32(0.35) + row_jit * Float32(0.42)
        for x in range(SZ):
            var u = Float32(x) / Float32(SZ)
            var warp = (fbm2d(u * Float32(10.0) + Float32(seed), v * Float32(10.0), octaves=3) - Float32(0.5)) * Float32(0.08)
            var cf = (u + warp * Float32(0.4)) * Float32(cols) + stagger * Float32(ri % 3)
            var ci = Int(floor(cf))
            var cx = cf - Float32(ci)
            var ci_wrap = ((ci % cols) + cols) % cols
            var br1 = hash2d(ci_wrap + seed * 17, ri + seed * 31)
            var br2 = hash2d(ci_wrap + seed * 43 + 7, ri + seed * 13 + 3)
            var grain = fbm2d(u * Float32(16.0) + Float32(seed), v * Float32(16.0), octaves=4)
            var micro = fbm2d(u * Float32(48.0), v * Float32(48.0) + Float32(seed), octaves=3)
            var lichen = fbm2d(u * Float32(7.0) + Float32(seed * 3), v * Float32(7.0), octaves=3)

            var mx = Float32(0.048) + Float32(0.022) * (grain - Float32(0.5))
            var my = Float32(0.072) + Float32(0.026) * (micro - Float32(0.5))
            var dx = min(cx, Float32(1.0) - cx)
            var dy = min(ry + warp * Float32(0.35), Float32(1.0) - (ry + warp * Float32(0.35)))
            var edge_x = _clamp01((dx - mx) / Float32(0.055))
            var edge_y = _clamp01((dy - my) / Float32(0.065))
            var mask = edge_x * edge_y
            # Beveled pillowed face profile for crisp raking highlights
            var bevel = sqrt(_clamp01(mask))

            var shade = Float32(0.78) + Float32(0.34) * br1 + Float32(0.18) * (grain - Float32(0.5)) + Float32(0.08) * (micro - Float32(0.5))
            var warm = (br2 - Float32(0.5)) * Float32(0.11)
            var sr = base_rgb.x * shade + warm
            var sg = base_rgb.y * shade + warm * Float32(0.50)
            var sb = base_rgb.z * shade - warm * Float32(0.40)

            var moss = _clamp01((lichen - Float32(0.54)) * Float32(3.2)) * moss_amt * (Float32(1.0) - mask * Float32(0.55))
            var r = (mortar_rgb.x * (Float32(1.0) - mask) + sr * mask) * (Float32(1.0) - moss) + Float32(0.20) * moss
            var g = (mortar_rgb.y * (Float32(1.0) - mask) + sg * mask) * (Float32(1.0) - moss) + Float32(0.25) * moss
            var b = (mortar_rgb.z * (Float32(1.0) - mask) + sb * mask) * (Float32(1.0) - moss) + Float32(0.15) * moss
            var pit = max(Float32(0.0), Float32(0.35) - micro) * Float32(0.45)
            var h = Float32(0.10) + bevel * (Float32(0.56) + Float32(0.22) * br1 + Float32(0.14) * grain - pit)
            var rg = _clamp01(roughness + (Float32(1.0) - mask) * Float32(0.16) - Float32(0.12) * (grain - Float32(0.5)))

            var idx = y * SZ + x
            alb.pixels[idx] = _argb(r, g, b)
            hgt.heights[idx] = h
            hgt.pixels[idx] = _argb(h, h, h)
            rgh.pixels[idx] = _argb(Float32(0.55) + Float32(0.45) * mask, rg, Float32(0.0))
    var nrm = hgt.height_to_normal(normal_strength)
    return mat_pbr(
        Vec3(1.0, 1.0, 1.0),
        roughness=roughness,
        metallic=Float32(0.0),
        albedo_tex=alb.upload_albedo(stage),
        normal_tex=nrm.upload_normal(stage),
        orm_tex=rgh.upload_orm(stage),
    )


def _make_shingle_roof_material(mut stage: Stage3D) -> StageMaterial:
    """512x512 weathered warm cedar-brown & dark charcoal medieval overlapping roof shingles
    with subtle golden-brown highlights and organic coastal moss."""
    comptime SZ = 512
    var alb = TexCanvas(SZ, SZ)
    var hgt = TexCanvas(SZ, SZ)
    var rgh = TexCanvas(SZ, SZ)
    comptime ROWS = 16
    comptime COLS = 12
    for y in range(SZ):
        var v = Float32(y) / Float32(SZ)
        var rf = v * Float32(ROWS)
        var ri = Int(rf)
        var ry = rf - Float32(ri)
        var stag = Float32(0.5) if (ri & 1) == 1 else Float32(0.0)
        for x in range(SZ):
            var u = Float32(x) / Float32(SZ)
            var cf = u * Float32(COLS) + stag
            var ci = Int(cf) % COLS
            var cx = cf - Float32(Int(cf))
            var rnd = hash2d(ci * 13 + 5, ri * 29 + 3)
            var rnd2 = hash2d(ci * 31 + 11, ri * 17 + 7)
            var grain = fbm2d(u * Float32(18.0), v * Float32(9.0), octaves=4)
            var wood_line = fbm2d(u * Float32(55.0), v * Float32(10.0), octaves=3)
            var seam = Float32(1.0) if (cx > Float32(0.05) and cx < Float32(0.95)) else Float32(0.28)
            var lip = _clamp01((Float32(1.0) - ry) / Float32(0.14))
            var shade = (Float32(0.68) + Float32(0.52) * rnd) * (Float32(0.56) + Float32(0.44) * ry) * seam * (Float32(0.88) + Float32(0.24) * wood_line)
            # Warm weathered cedar/umber/charcoal shingle palette matching @rewind02's village roofs!
            var moss = _clamp01((grain - Float32(0.58)) * Float32(2.8)) * Float32(0.32)
            var warm_mix = rnd2 * Float32(0.10)
            var r = ((Float32(0.30) + warm_mix) * shade) * (Float32(1.0) - moss) + Float32(0.20) * moss
            var g = ((Float32(0.25) + warm_mix * Float32(0.55)) * shade) * (Float32(1.0) - moss) + Float32(0.25) * moss
            var b = (Float32(0.21) * shade) * (Float32(1.0) - moss) + Float32(0.15) * moss
            var h = (Float32(0.18) + Float32(0.68) * ry * lip) * seam + Float32(0.10) * wood_line
            var rg = _clamp01(Float32(0.84) - Float32(0.12) * rnd)
            var idx = y * SZ + x
            alb.pixels[idx] = _argb(r, g, b)
            hgt.heights[idx] = h
            hgt.pixels[idx] = _argb(h, h, h)
            rgh.pixels[idx] = _argb(Float32(0.55) + Float32(0.45) * seam * ry, rg, Float32(0.0))
    var nrm = hgt.height_to_normal(Float32(4.2))
    return mat_pbr(
        Vec3(1.0, 1.0, 1.0),
        roughness=Float32(0.84),
        albedo_tex=alb.upload_albedo(stage),
        normal_tex=nrm.upload_normal(stage),
        orm_tex=rgh.upload_orm(stage),
    )


def _make_timber_planks_material(mut stage: Stage3D, tint: Vec3, roughness: Float32, planks: Int = 8) -> StageMaterial:
    """512x512 weathered oak/timber planking with wood-grain streaks, plank gaps & iron peg nails."""
    comptime SZ = 512
    var alb = TexCanvas(SZ, SZ)
    var hgt = TexCanvas(SZ, SZ)
    var rgh = TexCanvas(SZ, SZ)
    for y in range(SZ):
        var v = Float32(y) / Float32(SZ)
        var pf = v * Float32(planks)
        var pi = Int(pf)
        var py = pf - Float32(pi)
        var prnd = hash2d(pi * 37 + 11, 5)
        for x in range(SZ):
            var u = Float32(x) / Float32(SZ)
            var grain = fbm2d(u * Float32(7.0) + prnd * Float32(10.0), v * Float32(48.0), octaves=4)
            var streak = sin(v * Float32(105.0) + grain * Float32(10.0)) * Float32(0.5) + Float32(0.5)
            var seam_y = _clamp01(min(py, Float32(1.0) - py) / Float32(0.055))
            var joint_u = (u + prnd * Float32(0.73)) % Float32(1.0)
            var seam_x = _clamp01(min(joint_u, Float32(1.0) - joint_u) / Float32(0.014))
            var mask = seam_y * seam_x
            # Iron nail pegs near plank butt joints
            var nail = Float32(1.0)
            if abs(joint_u - Float32(0.04)) < Float32(0.012) and (abs(py - Float32(0.25)) < Float32(0.08) or abs(py - Float32(0.75)) < Float32(0.08)):
                nail = Float32(0.45)
            var shade = (Float32(0.72) + Float32(0.36) * prnd + Float32(0.24) * (grain - Float32(0.5)) + Float32(0.10) * streak) * (Float32(0.30) + Float32(0.70) * mask) * nail
            var h = Float32(0.12) + mask * (Float32(0.58) + Float32(0.18) * grain + Float32(0.10) * streak)
            var rg = _clamp01(roughness + (Float32(1.0) - mask) * Float32(0.16) - Float32(0.12) * streak)
            var idx = y * SZ + x
            alb.pixels[idx] = _argb(tint.x * shade, tint.y * shade, tint.z * shade)
            hgt.heights[idx] = h
            hgt.pixels[idx] = _argb(h, h, h)
            rgh.pixels[idx] = _argb(Float32(0.45) + Float32(0.55) * mask, rg, Float32(0.0))
    var nrm = hgt.height_to_normal(Float32(3.2))
    return mat_pbr(
        Vec3(1.0, 1.0, 1.0),
        roughness=roughness,
        albedo_tex=alb.upload_albedo(stage),
        normal_tex=nrm.upload_normal(stage),
        orm_tex=rgh.upload_orm(stage),
    )


def _make_plaster_material(mut stage: Stage3D) -> StageMaterial:
    """512x512 warm aged oatmeal-cream medieval wattle-and-daub limewash plaster."""
    comptime SZ = 512
    var alb = TexCanvas(SZ, SZ)
    var hgt = TexCanvas(SZ, SZ)
    var rgh = TexCanvas(SZ, SZ)
    for y in range(SZ):
        var v = Float32(y) / Float32(SZ)
        for x in range(SZ):
            var u = Float32(x) / Float32(SZ)
            var n1 = fbm2d(u * Float32(7.0), v * Float32(7.0), octaves=4)
            var n2 = fbm2d(u * Float32(26.0) + Float32(5.1), v * Float32(26.0), octaves=3)
            var streak = fbm2d(u * Float32(22.0), v * Float32(4.0), octaves=3)
            var damp = _clamp01(Float32(1.0) - v * Float32(2.2)) * Float32(0.15)
            var shade = Float32(0.88) + Float32(0.20) * (n1 - Float32(0.5)) + Float32(0.09) * (n2 - Float32(0.5)) - damp - Float32(0.06) * (streak - Float32(0.5))
            var idx = y * SZ + x
            alb.pixels[idx] = _argb(Float32(0.84) * shade, Float32(0.76) * shade, Float32(0.64) * shade)
            var h = Float32(0.44) + Float32(0.34) * n1 + Float32(0.18) * n2
            hgt.heights[idx] = h
            hgt.pixels[idx] = _argb(h, h, h)
            rgh.pixels[idx] = _argb(Float32(0.92), Float32(0.89), Float32(0.0))
    var nrm = hgt.height_to_normal(Float32(1.9))
    return mat_pbr(
        Vec3(1.0, 1.0, 1.0),
        roughness=Float32(0.89),
        albedo_tex=alb.upload_albedo(stage),
        normal_tex=nrm.upload_normal(stage),
        orm_tex=rgh.upload_orm(stage),
    )


def _make_canvas_sail_material(mut stage: Stage3D, tint: Vec3) -> StageMaterial:
    comptime SZ = 256
    var alb = TexCanvas(SZ, SZ)
    var hgt = TexCanvas(SZ, SZ)
    for y in range(SZ):
        var v = Float32(y) / Float32(SZ)
        for x in range(SZ):
            var u = Float32(x) / Float32(SZ)
            var weave = (sin(u * Float32(240.0)) * sin(v * Float32(240.0))) * Float32(0.045)
            var panel = Float32(0.78) if (abs((u * Float32(5.0)) - Float32(Int(u * Float32(5.0) + Float32(0.5)))) < Float32(0.032)) else Float32(1.0)
            var seam_h = Float32(0.84) if (abs((v * Float32(3.0)) - Float32(Int(v * Float32(3.0) + Float32(0.5)))) < Float32(0.025)) else Float32(1.0)
            var dirt = fbm2d(u * Float32(6.0), v * Float32(6.0), octaves=3)
            var shade = (Float32(0.86) + Float32(0.22) * (dirt - Float32(0.5)) + weave) * panel * seam_h
            var idx = y * SZ + x
            alb.pixels[idx] = _argb(tint.x * shade, tint.y * shade, tint.z * shade)
            var h = Float32(0.5) + weave * Float32(4.0) + (Float32(1.0) - panel) * Float32(0.45)
            hgt.heights[idx] = h
            hgt.pixels[idx] = _argb(h, h, h)
    var nrm = hgt.height_to_normal(Float32(1.8))
    var m = mat_pbr(
        Vec3(1.0, 1.0, 1.0),
        roughness=Float32(0.85),
        albedo_tex=alb.upload_albedo(stage),
        normal_tex=nrm.upload_normal(stage),
    )
    m.asset.flags |= MAT_FLAG_DOUBLE_SIDED
    return m^


def _make_coastal_water_material(mut stage: Stage3D) -> StageMaterial:
    """512x512 triple-mapped (albedo + normal + ORM) anisotropic horizontal coastal sea chop —
    medium-frequency wave ridges (v*6..18) + fine capillary ripples ensure crisp horizontal ocean
    striations survive mipmapping all the way to the distant bay in BOTH Vulkan and WebGL2!"""
    comptime SZ = 512
    var alb = TexCanvas(SZ, SZ)
    var hgt = TexCanvas(SZ, SZ)
    var rgh = TexCanvas(SZ, SZ)
    for y in range(SZ):
        var v = Float32(y) / Float32(SZ)
        for x in range(SZ):
            var u = Float32(x) / Float32(SZ)
            # Medium-frequency horizontal coastal swells + crisp tight chop (mip-safe out to 150m!)
            var w1 = sin(_TAU * (u * Float32(1.0) + v * Float32(4.0)))
            var w2 = sin(_TAU * (u * Float32(-2.0) + v * Float32(7.0)) + Float32(1.3))
            var w3 = cos(_TAU * (u * Float32(3.0) + v * Float32(12.0)) + Float32(2.4))
            var w4 = sin(_TAU * (u * Float32(-4.0) + v * Float32(18.0)) + Float32(0.7))
            var w5 = cos(_TAU * (u * Float32(5.0) - v * Float32(10.0)) + Float32(1.9))
            var gust = Float32(0.72) + Float32(0.56) * fbm2d(u * Float32(3.0), v * Float32(6.0), octaves=3)
            var wave = (Float32(0.32) * w1 + Float32(0.26) * w2 + Float32(0.20) * w3 + Float32(0.14) * w4 + Float32(0.08) * w5) * gust
            var crest = _clamp01(wave * Float32(0.68) + Float32(0.48))
            var ridge = crest * crest
            var glint = ridge * ridge
            # Rich Nordic deep steel-blue troughs (#0E253C) -> crisp silver-blue sunlit wave crests (#5A82A8)!
            var r = Float32(0.04) + Float32(0.18) * ridge + Float32(0.26) * glint
            var g = Float32(0.12) + Float32(0.26) * ridge + Float32(0.28) * glint
            var b = Float32(0.24) + Float32(0.32) * ridge + Float32(0.26) * glint
            var h = Float32(0.5) + Float32(0.48) * wave
            var rg = _clamp01(Float32(0.36) - Float32(0.22) * crest)
            var idx = y * SZ + x
            alb.pixels[idx] = _argb(r, g, b, Float32(1.0))
            hgt.heights[idx] = h
            hgt.pixels[idx] = _argb(h, h, h)
            rgh.pixels[idx] = _argb(Float32(1.0), rg, Float32(0.0))
    var nrm = hgt.height_to_normal(Float32(7.0))
    var m = mat_pbr(
        Vec3(1.0, 1.0, 1.0),
        roughness=Float32(0.28),
        metallic=Float32(0.02),
        albedo_tex=alb.upload_albedo(stage),
        normal_tex=nrm.upload_normal(stage),
        orm_tex=rgh.upload_orm(stage),
        clearcoat=Float32(0.0),
        opacity=Float32(0.72),
    )
    m.asset.flags |= MAT_FLAG_ALPHA_BLEND | MAT_FLAG_DOUBLE_SIDED
    m.asset.alpha_cutoff = Float32(0.0)
    return m^


def _make_cliff_rock_material(mut stage: Stage3D) -> StageMaterial:
    """512x512 stratified coastal slate-limestone cliff rock with horizontal ledges,
    vertical cracks, and olive-heather coastal scrub patches."""
    comptime SZ = 512
    var alb = TexCanvas(SZ, SZ)
    var hgt = TexCanvas(SZ, SZ)
    var rgh = TexCanvas(SZ, SZ)
    for y in range(SZ):
        var v = Float32(y) / Float32(SZ)
        for x in range(SZ):
            var u = Float32(x) / Float32(SZ)
            var strata = fbm2d(u * Float32(5.0), v * Float32(22.0), octaves=4)
            var crag = fbm2d(u * Float32(16.0) + Float32(3.3), v * Float32(16.0), octaves=4)
            var crack = abs(fbm2d(u * Float32(24.0), v * Float32(8.0) + Float32(1.7), octaves=3) - Float32(0.5))
            var crevice = _clamp01(crack * Float32(6.0))
            var scrub = _clamp01((crag - Float32(0.56)) * Float32(3.2)) * Float32(0.46) * crevice
            var rock_luma = (Float32(0.26) + Float32(0.28) * strata) * (Float32(0.45) + Float32(0.55) * crevice)
            var r = rock_luma * Float32(0.95) * (Float32(1.0) - scrub) + Float32(0.23) * scrub
            var g = rock_luma * Float32(0.98) * (Float32(1.0) - scrub) + Float32(0.28) * scrub
            var b = rock_luma * Float32(1.02) * (Float32(1.0) - scrub) + Float32(0.18) * scrub
            var idx = y * SZ + x
            alb.pixels[idx] = _argb(r, g, b)
            var h = (Float32(0.16) + Float32(0.56) * strata + Float32(0.28) * crag) * (Float32(0.35) + Float32(0.65) * crevice)
            hgt.heights[idx] = h
            hgt.pixels[idx] = _argb(h, h, h)
            rgh.pixels[idx] = _argb(Float32(0.45) + Float32(0.55) * crevice, Float32(0.91), Float32(0.0))
    var nrm = hgt.height_to_normal(Float32(4.4))
    return mat_pbr(
        Vec3(1.0, 1.0, 1.0),
        roughness=Float32(0.91),
        albedo_tex=alb.upload_albedo(stage),
        normal_tex=nrm.upload_normal(stage),
        orm_tex=rgh.upload_orm(stage),
    )


def _make_smoke_wisp_material(mut stage: Stage3D) -> StageMaterial:
    """256x256 ultra-soft radial RGBA FBM chimney smoke wisp texture — alpha strictly reaches 0.0
    well inside the quad borders (r >= 0.80) with zero emissive bleed, eliminating any quad seam."""
    comptime SZ = 256
    var alb = TexCanvas(SZ, SZ)
    for y in range(SZ):
        var v = Float32(y) / Float32(SZ)
        for x in range(SZ):
            var u = Float32(x) / Float32(SZ)
            var dx = (u - Float32(0.5)) * Float32(2.0)
            var dy = (v - Float32(0.5)) * Float32(2.0)
            var dist = sqrt(dx * dx + dy * dy)
            var edge = _clamp01((Float32(0.80) - dist) / Float32(0.80))
            var env = edge * edge * edge
            var n1 = fbm2d(u * Float32(5.0) + Float32(1.3), v * Float32(5.0) - Float32(0.7), octaves=4)
            var n2 = fbm2d(u * Float32(11.0), v * Float32(11.0) + Float32(2.1), octaves=3)
            var alpha = _clamp01(env * (Float32(0.36) + Float32(0.95) * n1 * n2) * Float32(0.58))
            var luma = Float32(0.90) + Float32(0.08) * (Float32(1.0) - v)
            var idx = y * SZ + x
            alb.pixels[idx] = _argb(luma * Float32(0.99), luma * Float32(0.97), luma * Float32(0.95), alpha)
    var m = mat_pbr(
        Vec3(0.94, 0.94, 0.95),
        roughness=Float32(1.0),
        albedo_tex=alb.upload_albedo(stage),
        opacity=Float32(0.52),
    )
    m.asset.flags |= MAT_FLAG_ALPHA_BLEND | MAT_FLAG_DOUBLE_SIDED
    m.asset.alpha_cutoff = Float32(0.0)
    return m^


def _make_weathered_arch_rock_material(mut stage: Stage3D) -> StageMaterial:
    """512x512 organic weathered dark coastal parapet stone (subtle eroded limestone/granite
    without high-contrast Lego brick grid lines, matching @rewind02's blurred dark foreground rocks)."""
    comptime SZ = 512
    var alb = TexCanvas(SZ, SZ)
    var hgt = TexCanvas(SZ, SZ)
    var rgh = TexCanvas(SZ, SZ)
    for y in range(SZ):
        var v = Float32(y) / Float32(SZ)
        for x in range(SZ):
            var u = Float32(x) / Float32(SZ)
            var broad = fbm2d(u * Float32(5.0) + Float32(1.7), v * Float32(5.0) + Float32(0.9), octaves=4)
            var grain = fbm2d(u * Float32(18.0), v * Float32(18.0) + Float32(3.1), octaves=4)
            var lichen = fbm2d(u * Float32(9.0) + Float32(4.2), v * Float32(9.0), octaves=3)
            var luma = Float32(0.24) + Float32(0.18) * broad + Float32(0.09) * (grain - Float32(0.5))
            var moss = _clamp01((lichen - Float32(0.56)) * Float32(2.8)) * Float32(0.26)
            var r = luma * Float32(1.02) * (Float32(1.0) - moss) + Float32(0.18) * moss
            var g = luma * Float32(1.00) * (Float32(1.0) - moss) + Float32(0.22) * moss
            var b = luma * Float32(0.96) * (Float32(1.0) - moss) + Float32(0.15) * moss
            var h = Float32(0.28) + Float32(0.46) * broad + Float32(0.24) * grain
            var idx = y * SZ + x
            alb.pixels[idx] = _argb(r, g, b)
            hgt.heights[idx] = h
            hgt.pixels[idx] = _argb(h, h, h)
            rgh.pixels[idx] = _argb(Float32(0.88), Float32(0.92), Float32(0.0))
    var nrm = hgt.height_to_normal(Float32(2.4))
    return mat_pbr(
        Vec3(1.0, 1.0, 1.0),
        roughness=Float32(0.92),
        albedo_tex=alb.upload_albedo(stage),
        normal_tex=nrm.upload_normal(stage),
        orm_tex=rgh.upload_orm(stage),
    )


struct HarborMaterials(Copyable, Movable):
    var arch_rock: StageMaterial
    var arch_stone: StageMaterial
    var castle_stone: StageMaterial
    var quay_cobble: StageMaterial
    var cliff_rock: StageMaterial
    var dark_timber: StageMaterial
    var pier_planks: StageMaterial
    var boat_oak: StageMaterial
    var shingle_roof: StageMaterial
    var plaster: StageMaterial
    var sail_canvas: StageMaterial
    var awning_canvas: StageMaterial
    var rope_hemp: StageMaterial
    var red_banner: StageMaterial
    var smoke_wisp: StageMaterial
    var foliage: StageMaterial
    var sea_water: StageMaterial

    def __init__(out self, mut stage: Stage3D):
        # Smooth organic dark coastal parapet stone for foreground framing rocks (no brick grid!)
        self.arch_rock = _make_weathered_arch_rock_material(stage)
        # Weathered ashlar stone for village foundations & chimneys
        self.arch_stone = _make_stone_masonry_textures(
            stage, Vec3(0.46, 0.43, 0.39), Vec3(0.19, 0.18, 0.16), 7, 5, 11, Float32(3.8), Float32(0.88), Float32(0.22)
        )
        # Pale weathered limestone masonry for cliffside fortress
        self.castle_stone = _make_stone_masonry_textures(
            stage, Vec3(0.72, 0.74, 0.75), Vec3(0.44, 0.45, 0.46), 12, 8, 23, Float32(2.6), Float32(0.84), Float32(0.14)
        )
        # Sun-splashed warm golden-tan cobblestone plaza & quay seawall
        self.quay_cobble = _make_stone_masonry_textures(
            stage, Vec3(0.68, 0.60, 0.50), Vec3(0.30, 0.25, 0.21), 14, 12, 37, Float32(3.2), Float32(0.68), Float32(0.10)
        )
        self.cliff_rock = _make_cliff_rock_material(stage)
        self.dark_timber = _make_timber_planks_material(stage, Vec3(0.24, 0.16, 0.11), Float32(0.84), 6)
        self.pier_planks = _make_timber_planks_material(stage, Vec3(0.58, 0.45, 0.32), Float32(0.76), 10)
        self.boat_oak = _make_timber_planks_material(stage, Vec3(0.46, 0.27, 0.16), Float32(0.66), 8)
        self.boat_oak.asset.flags |= MAT_FLAG_DOUBLE_SIDED
        self.shingle_roof = _make_shingle_roof_material(stage)
        self.plaster = _make_plaster_material(stage)
        self.sail_canvas = _make_canvas_sail_material(stage, Vec3(0.86, 0.72, 0.48))
        self.awning_canvas = _make_canvas_sail_material(stage, Vec3(0.84, 0.71, 0.52))
        self.rope_hemp = _make_timber_planks_material(stage, Vec3(0.76, 0.63, 0.45), Float32(0.90), 12)
        self.red_banner = _make_canvas_sail_material(stage, Vec3(0.64, 0.17, 0.14))
        self.smoke_wisp = _make_smoke_wisp_material(stage)
        # Dark natural coastal heather/gorse scrub (muted dark olive-umber, never lime green!)
        self.foliage = mat_pbr(Vec3(0.13, 0.16, 0.11), roughness=Float32(0.95))
        self.sea_water = _make_coastal_water_material(stage)
