"""Prisma Studio scenes in Flint's renderer.

`add_studio` loads a Studio model and its photo settings into a `Stage3D`. Parts become ordinary Flint meshes, so
hardware ray tracing, the real-time renderer and every stage feature apply. Prisma's wood, brushed metal, glaze and
other finishes are evaluated once into color, roughness and normal maps by the same function its tracer calls.

Units: one Flint unit is 100 mm by default. Ray offsets are fixed in Flint units, so parts of a few millimeters need
that scale. Flint's screen runs left to right in the opposite world direction, so x is mirrored on the way in.
"""
from std.math import abs, atan, cos, exp, max, min, sin, sqrt
from flint.assets.hdr_image import encode_radiance_hdr
from flint.assets.image import linear_to_srgb_u8
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.json import JsonDocument
from flint.core.math import Vec3
from flint.platform.os import write_bytes
from flint.prisma.accel import LIGHT, MATERIAL, pack_scene
from flint.prisma.geometry import PI, require
from flint.prisma.studio import Studio
from flint.prisma.trace import FP, finish, sky, xyz
from flint.render.render_world import ScalableRenderer
from flint.render.stage_material import StageMaterial
from flint.sketch import Stage3D

comptime FLOOR = MATERIAL + 256 * 32
comptime MAP = 512


@fieldwise_init
struct StudioView(Copyable, Movable):
    """What the caller needs to photograph the scene as Prisma would."""

    var eye: Vec3
    var target: Vec3
    var fov_deg: Float32
    var exposure: Float32
    var f_stop: Float32
    var focus: Float32
    var bounces: Int
    var handles: List[Int]


def _flip(v: Vec3) -> Vec3:
    return Vec3(-v.x, v.y, v.z)


def _byte(x: Float32) -> UInt32:
    return UInt32(max(0, min(255, Int(x * 255 + 0.5))))


def _plane_point(plane: Int, a: Float32, c: Float32) -> Vec3:
    return Vec3(a, c, 0) if plane == 0 else Vec3(a, 0, c) if plane == 1 else Vec3(0, a, c)


def _plane_uv(plane: Int, p: Vec3) -> Tuple[Float32, Float32]:
    return (p.x, p.y) if plane == 0 else (p.x, p.z) if plane == 1 else (p.y, p.z)


def _has_detail(b: FP, k: Int) -> Bool:
    return (
        b[unsafe_offset=k + 9] > 0
        or b[unsafe_offset=k + 6] > 0
        or b[unsafe_offset=k + 13] > 0
        or b[unsafe_offset=k + 15] > 0
        or b[unsafe_offset=k + 17] > 0
        or b[unsafe_offset=k + 8] > 0
    )


def bake_finish(b: FP, k: Int, plane: Int, span: Float32, wrap: Bool) -> StageMaterial:
    """Color, roughness and normal maps of material `k` over a `span` mm square of a coordinate plane. With `wrap`
    the last eighth fades into the opposite edge, so the maps repeat."""
    var metal = b[unsafe_offset=k + 3]
    var n = Vec3(0, 0, 1) if plane == 0 else Vec3(0, 1, 0) if plane == 1 else Vec3(1, 0, 0)
    var u_axis = Vec3(0, 1, 0) if plane == 2 else Vec3(1, 0, 0)
    var v_axis = Vec3(0, 1, 0) if plane == 0 else Vec3(0, 0, 1)
    var color = List[UInt32](capacity=MAP * MAP)
    var normal = List[UInt32](capacity=MAP * MAP)
    var orm = List[UInt32](capacity=MAP * MAP)

    def blend(t: Float32) -> Float32:
        var x = max(Float32(0), (t - 0.875) * 8)
        return x * x * (3 - 2 * x)

    for y in range(MAP):
        for x in range(MAP):
            var u = (Float32(x) + 0.5) / Float32(MAP)
            var v = (Float32(y) + 0.5) / Float32(MAP)
            var bu = blend(u) if wrap else Float32(0)
            var bv = blend(v) if wrap else Float32(0)
            var c = Vec3()
            var m = Vec3()
            var rough: Float32 = 0
            for j in range(4):
                var w = (bu if j & 1 == 1 else 1 - bu) * (bv if j & 2 == 2 else 1 - bv)
                if w <= 0:
                    continue
                var p = _plane_point(
                    plane, (u - Float32(j & 1) - 0.5) * span, (v - Float32(j >> 1) - 0.5) * span
                )
                var f = finish(b, k, p, n, -1)
                # Undo finish's split into diffuse and F0 (coat 0): color = diffuse + F0 - 0.04 (1 - metal).
                var base = f.diffuse + f.f0 - Vec3(0.04, 0.04, 0.04) * (1 - metal)
                c = c + base * w
                rough += sqrt(sqrt(f.width * f.height)) * w
                m = m + f.n * w
            m = m.normalized()
            color.append(
                0xFF000000
                | (UInt32(linear_to_srgb_u8(c.x)) << 16)
                | (UInt32(linear_to_srgb_u8(c.y)) << 8)
                | UInt32(linear_to_srgb_u8(c.z))
            )
            normal.append(
                0xFF000000
                | (_byte(0.5 + 0.5 * m.dot(u_axis)) << 16)
                | (_byte(0.5 + 0.5 * m.dot(v_axis)) << 8)
                | _byte(0.5 + 0.5 * m.dot(n))
            )
            orm.append(0xFFFF00FF | (_byte(max(Float32(0.04), rough)) << 8))
    var mat = StageMaterial()
    mat.asset.base_color = Vec3(1, 1, 1)
    mat.asset.roughness = 1
    mat.asset.metallic = metal
    mat.pending_albedo_px = color^
    mat.pending_albedo_w = MAP
    mat.pending_albedo_h = MAP
    mat.pending_normal_px = normal^
    mat.pending_normal_w = MAP
    mat.pending_normal_h = MAP
    mat.pending_orm_px = orm^
    mat.pending_orm_w = MAP
    mat.pending_orm_h = MAP
    return mat^


def _material(b: FP, k: Int, plane: Int, span: Float32, wrap: Bool, unit: Float32, dispersion: Float32) -> StageMaterial:
    var color = xyz(b, k)
    var ior = b[unsafe_offset=k + 5]
    if ior > 1:
        # Prisma absorbs exp(-(1 - color) * 0.02 per mm). Flint keeps tint ^ (density * path).
        var tint = Vec3(exp(color.x - 1), exp(color.y - 1), exp(color.z - 1))
        return StageMaterial.glass(
            tint=tint, roughness=0.02, ior=ior, opacity=0, density=Float32(0.02) / unit, dispersion=dispersion
        )
    var mat = bake_finish(b, k, plane, span, wrap) if _has_detail(b, k) else StageMaterial()
    var coat = b[unsafe_offset=k + 7]
    if not _has_detail(b, k):
        mat.asset.base_color = color
        mat.asset.metallic = b[unsafe_offset=k + 3]
        mat.asset.roughness = max(Float32(0.04), b[unsafe_offset=k + 4] * sqrt(1 - 0.55 * coat))
    # Prisma brushes along the part's y axis, or x on faces that look along y. In the maps that is v on the xy plane.
    mat.asset.anisotropy = b[unsafe_offset=k + 8]
    mat.asset.anisotropy_angle = PI / 2 if plane == 0 else Float32(0)
    mat.asset.clearcoat = coat
    mat.asset.clearcoat_roughness = 0.1
    return mat^


def _backdrop(b: FP, unit: Float32) -> NativeMesh:
    """Prisma's analytic floor: a disc, or a strip that curves up into a wall behind the subject."""
    var m = MeshBuilder(base_color=0xFFFFFFFF, roughness=1.0, metallic=1.0)
    var r = b[unsafe_offset=17]
    var curve = b[unsafe_offset=34]
    var up = Vec3(0, 1, 0)
    if curve <= 0:
        var middle = m.add_vertex(Vec3(), up, 0, 0)
        var last = -1
        for i in range(97):
            var a = 2 * PI * Float32(i) / 96
            var j = m.add_vertex(Vec3(cos(a), 0, sin(a)) * (r * unit), up, 0, 0)
            if i > 0:
                m.add_tri(middle, j, last)
            last = j
        return m^.finish()
    var front = _flip(Vec3(b[unsafe_offset=31], 0, b[unsafe_offset=32]))
    var side = up.cross(front)
    var start = b[unsafe_offset=33]
    var points: List[Vec3] = [front * r]
    var normals: List[Vec3] = [up]
    for i in range(33):
        var a = PI * 0.5 * Float32(i) / 32
        points.append(front * (-start - curve * sin(a)) + up * (curve * (1 - cos(a))))
        normals.append(up * cos(a) + front * sin(a))
    points.append(points[len(points) - 1] + up * (4 * r))
    normals.append(front)
    var left = -1
    var right = -1
    for i in range(len(points)):
        var a = m.add_vertex((points[i] - side * r) * unit, normals[i], 0, 0)
        var c = m.add_vertex((points[i] + side * r) * unit, normals[i], 0, 0)
        if i > 0:
            var along = points[i] - points[i - 1]
            if (side * 2).cross(along).dot(normals[i]) > 0:
                m.add_quad(left, right, c, a)
            else:
                m.add_quad(left, a, c, right)
        left = a
        right = c
    return m^.finish()


def add_studio(
    mut stage: Stage3D,
    var source: JsonDocument,
    photo: JsonDocument,
    sky_file: String,
    unit: Float32 = 0.01,
    time: Float32 = 0,
    lit: Bool = True,
    dispersion: Float32 = -1,
) raises -> StudioView:
    """Adds the model, its floor, lights, sky and camera. Prisma's sky is written to `sky_file` (.hdr) on the way.
    Pass `lit=False` to keep the stage's own lighting and camera. `dispersion` replaces the photo's own value."""
    require(1e-5 <= unit <= 10, "Invalid scene unit")
    var studio = Studio(source^, time)
    var packed = pack_scene(studio.scene, studio.tree, photo)
    var b = FP(unsafe_from_address=Int(packed.unsafe_ptr()))
    var spread = max(Float32(0), packed[48] - packed[46]) if packed[46] > 0 else Float32(0)
    if dispersion >= 0:
        spread = dispersion
    var handles = List[Int]()

    for slot in range(len(studio.scene.names)):
        var k = MATERIAL + 32 * slot
        var detail = _has_detail(b, k) and packed[k + 5] <= 1
        var mapped = packed[k + 13] > 0 or packed[k + 15] > 0 or packed[k + 17] > 0
        var span = packed[k + 10] if mapped else Float32(120)
        for plane in range(3 if detail and not mapped else 1):
            var used = Int(packed[k + 11]) if mapped else plane
            var batch = MeshBuilder(base_color=0xFFFFFFFF, roughness=1.0, metallic=1.0)
            var count = 0
            for t in studio.tree.tris:
                if t.slot != slot:
                    continue
                if detail and not mapped:
                    var g = (t.lb - t.la).cross(t.lc - t.la)
                    var major = 0 if abs(g.z) >= max(abs(g.x), abs(g.y)) else 1 if abs(g.y) >= abs(g.x) else 2
                    if major != plane:
                        continue
                var points = [_flip(t.a) * unit, _flip(t.b) * unit, _flip(t.c) * unit]
                var normals = [_flip(t.na), _flip(t.nb), _flip(t.nc)]
                var locals = [t.la, t.lb, t.lc]
                var ids = List[Int]()
                for j in range(3):
                    var uv = _plane_uv(used, locals[j])
                    ids.append(batch.add_vertex(points[j], normals[j], 0.5 + uv[0] / span, 0.5 + uv[1] / span))
                # Mirroring turned the winding, so the outward order is a, c, b.
                batch.add_tri(ids[0], ids[2], ids[1])
                count += 1
            if count == 0:
                continue
            var mat = _material(b, k, used, span, not mapped, unit, spread)
            handles.append(stage.add(batch^.finish(), mat, name=studio.scene.names[slot]))

    if packed[17] > 0:
        var ground = StageMaterial()
        ground.asset.base_color = xyz(b, FLOOR)
        ground.asset.roughness = max(Float32(0.04), packed[FLOOR + 4])
        ground.asset.metallic = 0
        handles.append(stage.add(_backdrop(b, unit), ground, name="studio floor"))

    if lit:
        stage.sun(0, 45, Vec3(1, 1, 1), 0)  # the stage's default sun is not part of the photo
        for j in range(Int(packed[15])):
            var l = LIGHT + 16 * j
            var pos = _flip(xyz(b, l)) * unit
            require(
                stage.area_light(
                    pos,
                    pos + _flip(xyz(b, l + 3)),
                    xyz(b, l + 6).length() * unit,
                    xyz(b, l + 9).length() * unit,
                    xyz(b, l + 12),
                    1,
                )
                >= 0,
                "Cannot add studio light",
            )
        var w = 1024 if packed[29] > 0 else 256
        var image = List[Vec3](capacity=w * w // 2)
        var center = xyz(b, 0)
        for y in range(w // 2):
            var a = PI * (Float32(y) + 0.5) / Float32(w // 2)
            for x in range(w):
                var phi = 2 * PI * ((Float32(x) + 0.5) / Float32(w) - 0.5)
                var density: Float32 = 0
                image.append(sky(b, center, Vec3(-sin(a) * cos(phi), cos(a), sin(a) * sin(phi)), False, density))
        var hdr = encode_radiance_hdr(image, w, w // 2)
        require(write_bytes(sky_file, hdr), "Cannot write " + sky_file)
        require(stage.set_hdri(sky_file, 0, 1, True), "Cannot load " + sky_file)

    var fov = Float32(114.59155903) * atan(packed[12])
    var eye = _flip(studio.scene.eye) * unit
    var target = _flip(studio.scene.target) * unit
    var stop: Float32 = 0
    if lit:
        stage.set_camera(eye, target, fov)
        var renderer = stage.app.resources.get_ptr_mut[ScalableRenderer]()
        if packed[23] > 0 and renderer and stage.uses_vulkan():
            # Lens radius r needs f / (2 r) with the focal length the path tracer reads.
            var focal = renderer.value()[unsafe_offset=0].gpu_slot[0].camera_optics.focal_length_mm * 0.001
            stop = focal / (2 * packed[23] * unit)
    var view = StudioView(eye, target, fov, packed[21], stop, packed[22] * unit, Int(packed[14]), handles^)
    _ = len(packed)
    return view^

