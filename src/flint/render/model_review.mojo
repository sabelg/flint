"""Headless orthographic model review from the transforms and materials in a GLB."""
from std.math import floor, isfinite, sqrt
from flint.assets.image import encode_png, linear_to_srgb_u8, srgb_u8_to_linear
from flint.assets.model import NativeMesh, NativeModel, NativeTexture
from flint.core.math import Mat4, Quat, Vec2, Vec3
from flint.render.simd_canvas import Camera3D, SimdCanvas, pack_argb, shade_rgb


@fieldwise_init
struct _Placement(Copyable, Movable):
    var mesh: Int
    var world: Mat4


@fieldwise_init
struct _Vertex(Copyable, Movable):
    var position: Vec3
    var normal: Vec3
    var uv: Vec2
    var tint: Vec3


def _vec(values: List[Float32], index: Int) -> Vec3:
    var i = index * 3
    return Vec3(values[i], values[i + 1], values[i + 2])


def _rgb(color: UInt32) -> Vec3:
    return Vec3(srgb_u8_to_linear(Int((color >> 16) & 255)),
                srgb_u8_to_linear(Int((color >> 8) & 255)), srgb_u8_to_linear(Int(color & 255)))


def _placements(mut model: NativeModel) -> List[_Placement]:
    var output = List[_Placement]()
    if not model.nodes:
        for mesh in range(len(model.meshes)):
            output.append(_Placement(mesh, Mat4()))
        return output^
    model.update_cached_transforms()
    var pending = model.roots.copy()
    var visited = List[Bool](length=len(model.nodes), fill=False)
    while pending:
        var node = pending.pop()
        if node < 0 or node >= len(model.nodes) or visited[node]:
            continue
        visited[node] = True
        ref item = model.nodes[node]
        for child in item.children:
            pending.append(child)
        if item.mesh_indices:
            for mesh in item.mesh_indices:
                output.append(_Placement(mesh, model.cached_transforms[node].copy()))
        elif item.mesh >= 0:
            output.append(_Placement(item.mesh, model.cached_transforms[node].copy()))
    return output^


def _framing(model: NativeModel, places: List[_Placement]) raises -> Tuple[Vec3, Float64]:
    """Scale the world AABB diagonal into a diameter-two sphere for every view."""
    var low = Vec3()
    var high = Vec3()
    var have_point = False
    for place in places:
        if place.mesh < 0 or place.mesh >= len(model.meshes):
            raise Error("preview encountered an invalid mesh reference")
        ref mesh = model.meshes[place.mesh]
        for i in range(mesh.vertex_count()):
            var p = place.world.transform_point(_vec(mesh.positions, i))
            if not (isfinite(p.x) and isfinite(p.y) and isfinite(p.z)):
                raise Error("preview encountered a nonfinite world position")
            if not have_point:
                low = p
                high = p
                have_point = True
            else:
                low = Vec3(min(low.x, p.x), min(low.y, p.y), min(low.z, p.z))
                high = Vec3(max(high.x, p.x), max(high.y, p.y), max(high.z, p.z))
    var dx = Float64(high.x) - Float64(low.x)
    var dy = Float64(high.y) - Float64(low.y)
    var dz = Float64(high.z) - Float64(low.z)
    var diameter = sqrt(dx * dx + dy * dy + dz * dz)
    if not have_point or diameter <= 0:
        raise Error("cannot frame empty or zero-size geometry")
    return (low * Float32(0.5) + high * Float32(0.5), 2.0 / diameter)


def _vertices(mesh: NativeMesh, world: Mat4, center: Vec3, scale: Float64, turn: Quat, vertex_colors: Bool = False) -> List[_Vertex]:
    # Cofactor columns give the inverse-transpose normal up to a shared scale.
    var x = world.transform_vector(Vec3(1, 0, 0))
    var y = world.transform_vector(Vec3(0, 1, 0))
    var z = world.transform_vector(Vec3(0, 0, 1))
    var nx = y.cross(z)
    var ny = z.cross(x)
    var nz = x.cross(y)
    var sign = Float32(-1) if x.dot(nx) < 0 else Float32(1)
    var result = List[_Vertex](capacity=mesh.vertex_count())
    for i in range(mesh.vertex_count()):
        var w = world.transform_point(_vec(mesh.positions, i))
        var p = Vec3(Float32((Float64(w.x) - Float64(center.x)) * scale),
                     Float32((Float64(w.y) - Float64(center.y)) * scale),
                     Float32((Float64(w.z) - Float64(center.z)) * scale))
        var normal = Vec3()
        if i * 3 + 2 < len(mesh.normals):
            var n = _vec(mesh.normals, i)
            var transformed = (nx * n.x + ny * n.y + nz * n.z) * sign
            var magnitude = max(abs(transformed.x), max(abs(transformed.y), abs(transformed.z)))
            if isfinite(magnitude) and magnitude > 0:
                normal = (transformed * (Float32(1) / magnitude)).normalized()
        var uv = Vec2()
        if mesh.base_texcoord == 1 and i * 2 + 1 < len(mesh.texcoords1):
            uv = Vec2(mesh.texcoords1[i * 2], mesh.texcoords1[i * 2 + 1])
        elif i * 2 + 1 < len(mesh.texcoords):
            uv = Vec2(mesh.texcoords[i * 2], mesh.texcoords[i * 2 + 1])
        var tint = Vec3(1, 1, 1)
        if vertex_colors and len(mesh.colors) == 4 * mesh.vertex_count():
            tint = Vec3(Float32(mesh.colors[4*i]), Float32(mesh.colors[4*i+1]),
                        Float32(mesh.colors[4*i+2])) * Float32(1.0 / 255)
        result.append(_Vertex(turn.rotate(p), turn.rotate(normal), uv, tint))
    return result^


def _sample(tex: NativeTexture, uv: Vec2) -> Vec3:
    if not (isfinite(uv.x) and isfinite(uv.y)) or tex.width <= 0 or tex.height <= 0:
        return Vec3(1, 1, 1)
    var x = min(tex.width - 1, Int((uv.x - floor(uv.x)) * Float32(tex.width)))
    var y = min(tex.height - 1, Int((uv.y - floor(uv.y)) * Float32(tex.height)))
    var index = y * tex.width + x
    if index >= len(tex.pixels):
        return Vec3(1, 1, 1)
    return _rgb(tex.pixels[index])


def _studio_color(albedo: Vec3, normal: Vec3, eye: Vec3, rough: Float32, metal: Float32) -> UInt32:
    """Linear diffuse response and Fresnel-tinted reflections of a fixed studio light rig."""
    var n = normal if normal.dot(eye) >= 0 else -normal
    var reflected = n * (2 * n.dot(eye)) - eye
    var hemisphere = max(Float32(0), reflected.y)
    var spread = Float32(0.035) + 0.38 * rough * rough
    # Softbox spans a long angular band. Rough finishes blur both borders.
    var across = abs(reflected.dot(Vec3(0.8944272, 0, -0.4472136)) - 0.20)
    var highlight = max(Float32(0), min(Float32(1), (0.09 + spread - across) / spread))
    highlight *= max(Float32(0), min(Float32(1), (reflected.y + 0.1) / spread))
    # As the lobe widens, a flat face also picks up light from the sky
    # and softbox outside the narrow mirror direction.
    var sky = hemisphere * (1 - rough * rough) + 0.32 * rough * rough
    var env = 0.12 + 0.44 * sky + (1.8 - 1.25 * rough) * highlight
    var diffuse = 0.18 + 0.90 * max(Float32(0), n.dot(Vec3(-0.42, 0.80, 0.43)))
    var f0 = albedo * metal + Vec3(0.04, 0.04, 0.04) * (1 - metal)
    var f = 1 - max(Float32(0), min(Float32(1), n.dot(eye)))
    var fresnel = f0 + (Vec3(1, 1, 1) - f0) * (f * f * f * f * f)
    var light = albedo * ((1 - metal) * diffuse) + fresnel * env
    return pack_argb(linear_to_srgb_u8(light.x), linear_to_srgb_u8(light.y), linear_to_srgb_u8(light.z))


def _shade_triangle(mut canvas: SimdCanvas, a: _Vertex, b: _Vertex, c: _Vertex,
                    screen_a: Vec3, screen_b: Vec3, screen_c: Vec3, eye: Vec3,
                    base: Vec3, roughness: Float32, metallic: Float32,
                    textures: List[NativeTexture], texture_id: Int):
    var ab = screen_b - screen_a
    var ac = screen_c - screen_a
    var area = ab.x * ac.y - ac.x * ab.y
    if abs(area) < 1e-8:
        return
    var inv = Float32(1) / area
    var lo_x = max(0, Int(floor(min(screen_a.x, min(screen_b.x, screen_c.x)))))
    var lo_y = max(0, Int(floor(min(screen_a.y, min(screen_b.y, screen_c.y)))))
    var hi_x = min(canvas.width - 1, Int(max(screen_a.x, max(screen_b.x, screen_c.x))))
    var hi_y = min(canvas.height - 1, Int(max(screen_a.y, max(screen_b.y, screen_c.y))))
    var face = (b.position - a.position).cross(c.position - a.position).normalized()
    for py in range(lo_y, hi_y + 1):
        var dy = Float32(py) + 0.5 - screen_a.y
        for px in range(lo_x, hi_x + 1):
            var dx = Float32(px) + 0.5 - screen_a.x
            var v = (dx * ac.y - dy * ac.x) * inv
            var w = (ab.x * dy - ab.y * dx) * inv
            var u = 1 - v - w
            if min(u, min(v, w)) < -1e-6:
                continue
            var index = py * canvas.width + px
            var depth = screen_a.z + v * ab.z + w * ac.z
            if depth < canvas.depth[index]:
                continue
            var n = (a.normal * u + b.normal * v + c.normal * w).normalized()
            if n.length_squared() < 0.5:
                n = face
            var tint = a.tint + (b.tint - a.tint) * v + (c.tint - a.tint) * w
            var albedo = Vec3(base.x * tint.x, base.y * tint.y, base.z * tint.z)
            if texture_id >= 0 and texture_id < len(textures):
                var texel = _sample(textures[texture_id], a.uv * u + b.uv * v + c.uv * w)
                albedo = Vec3(albedo.x * texel.x, albedo.y * texel.y, albedo.z * texel.z)
            canvas.pixels[index] = _studio_color(albedo, n, eye, roughness, metallic)
            canvas.depth[index] = depth


def _review(mut model: NativeModel, sheet: Bool, backfaces: Bool, turn_degrees: Float32) raises -> List[UInt8]:
    var turn = Quat.from_axis_angle(Vec3(0, 1, 0), turn_degrees * Float32(0.017453292519943295))
    var places = _placements(model)
    var framing = _framing(model, places)
    var w = 480 if sheet else 800
    var h = 340 if sheet else 560
    var views = 4 if sheet else 1
    var canvas = SimdCanvas(w * (2 if sheet else 1), h * (2 if sheet else 1))
    canvas.clear_gradient_simd(0x202C38, 0x303A43)
    var directions = [Vec3(1, 1, 1), Vec3(0, 0, 1), Vec3(1, 0, 0), Vec3(0, 1, 0)]
    var cameras = List[Camera3D]()
    for view in range(views):
        var cam = Camera3D(w, h, directions[view].normalized() * 4, Vec3())
        cam.ortho_height = 2.25
        if view == 3:
            cam.up = Vec3(0, 0, -1)
            cam.update_basis()
        cameras.append(cam)
    # Fit the projected silhouette, keeping the same scale in all four cells.
    var lows = List[Vec2](length=views, fill=Vec2(2, 2))
    var highs = List[Vec2](length=views, fill=Vec2(-2, -2))
    for place in places:
        ref mesh = model.meshes[place.mesh]
        for i in range(mesh.vertex_count()):
            var world = place.world.transform_point(_vec(mesh.positions, i))
            var p = Vec3(Float32((Float64(world.x) - Float64(framing[0].x)) * framing[1]),
                         Float32((Float64(world.y) - Float64(framing[0].y)) * framing[1]),
                         Float32((Float64(world.z) - Float64(framing[0].z)) * framing[1]))
            p = turn.rotate(p)
            for view in range(views):
                var x = p.dot(cameras[view].basis_r)
                var y = p.dot(cameras[view].basis_u)
                lows[view] = Vec2(min(lows[view].x, x), min(lows[view].y, y))
                highs[view] = Vec2(max(highs[view].x, x), max(highs[view].y, y))
    var height: Float32 = 0.0001
    for view in range(views):
        var size = highs[view] - lows[view]
        height = max(height, max(size.y, size.x * Float32(h) / Float32(w)))
    for view in range(views):
        var mid = (highs[view] + lows[view]) * Float32(0.5)
        var offset = cameras[view].basis_r * mid.x + cameras[view].basis_u * mid.y
        cameras[view].eye = cameras[view].eye + offset
        cameras[view].target = cameras[view].target + offset
        cameras[view].ortho_height = height * (Float32(1.20) if sheet else Float32(1.13))
    for place in places:
        ref mesh = model.meshes[place.mesh]
        var vertices = _vertices(mesh, place.world, framing[0], framing[1], turn)
        var base = _rgb(mesh.base_color)
        for view in range(views):
            var eye = -cameras[view].basis_f
            var projected = List[Vec3](capacity=len(vertices))
            for v in vertices:
                var p = cameras[view].project(v.position)
                projected.append(Vec3(p[0] + Float32(view % 2 * w), p[1] + Float32(view // 2 * h), p[2]))
            for t in range(0, len(mesh.indices) - 2, 3):
                var i = mesh.indices[t]
                var j = mesh.indices[t + 1]
                var k = mesh.indices[t + 2]
                if min(i, min(j, k)) < 0 or max(i, max(j, k)) >= len(vertices):
                    raise Error("preview encountered an invalid triangle index")
                var a = projected[i]
                var b = projected[j]
                var c = projected[k]
                if sheet:
                    var n = (vertices[j].position - vertices[i].position).cross(vertices[k].position - vertices[i].position).normalized()
                    var light = 0.32 + 0.80 * abs(n.dot(Vec3(-0.42, 0.80, 0.43)))
                    var clay: UInt32 = 0xFFDA6954 if backfaces and n.dot(eye) < 0 else 0xFFD0DADD
                    canvas.draw_tri_screen(a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z,
                                           shade_rgb(clay, light))
                else:
                    _shade_triangle(canvas, vertices[i], vertices[j], vertices[k], a, b, c, eye, base,
                                    mesh.roughness, mesh.metallic, model.textures, mesh.texture)
    if sheet:
        canvas.draw_rect(w, 0, 1, canvas.height, 0x435561)
        canvas.draw_rect(0, h, canvas.width, 1, 0x435561)
        var labels = [String("ISO"), String("FRONT +Z"), String("RIGHT +X"), String("TOP +Y")]
        for view in range(views):
            canvas.draw_text(view % 2 * w + 16, view // 2 * h + 14, labels[view], 0xB6C8D2, 1)
    return encode_png(canvas.pixels, canvas.width, canvas.height)


def render_model_contact_sheet(mut model: NativeModel, backfaces: Bool = False) raises -> List[UInt8]:
    """Four equally scaled clay views: isometric, front (+Z), right (+X) and top (+Y)."""
    return _review(model, True, backfaces, 0)


def render_model_material_preview(mut model: NativeModel, turn_degrees: Float32 = 0) raises -> List[UInt8]:
    """Isometric opaque metallic/roughness review with embedded base-color texture sampling."""
    return _review(model, False, False, turn_degrees)

def render_part_views(mesh: NativeMesh, textures: List[NativeTexture], indices: List[Int],
                      center: Vec3, scale: Float64, size: Int) raises -> List[List[UInt32]]:
    """Six opaque material views in source-local framing, with original endpoint attributes."""
    if size < 64 or len(indices) % 3 != 0 or not isfinite(scale) or scale <= 0:
        raise Error("invalid review dimensions, triangle count or scale")
    var verts = _vertices(mesh, Mat4(), center, scale, Quat(), True)
    var directions = [Vec3(1,0,0), Vec3(-1,0,0), Vec3(0,1,0), Vec3(0,-1,0), Vec3(0,0,1), Vec3(0,0,-1)]
    var result = List[List[UInt32]]()
    for eye in directions:
        var cam = Camera3D(size, size, eye * 4, Vec3())
        cam.ortho_height = 2.1
        var canvas = SimdCanvas(size, size)
        canvas.clear(0x282E34, 0x282E34)
        var projected = List[Vec3]()
        for vert in verts:
            var p = cam.project(vert.position)
            projected.append(Vec3(p[0], p[1], p[2]))
        for f in range(0, len(indices), 3):
            var a = indices[f]
            var b = indices[f+1]
            var c = indices[f+2]
            if min(a,b,c) < 0 or max(a,b,c) >= len(verts):
                raise Error("invalid review triangle")
            _shade_triangle(canvas, verts[a], verts[b], verts[c], projected[a], projected[b],
                            projected[c], eye, _rgb(mesh.base_color), mesh.roughness, mesh.metallic,
                            textures, mesh.texture)
        result.append(canvas.pixels.copy())
    return result^
