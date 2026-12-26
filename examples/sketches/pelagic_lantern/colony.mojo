"""An imagined bathypelagic medusa, grown from meridians, pleated tissue and drifting threads."""
from std.math import cos, floor, sin, sqrt
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.core.rng import DetRng
from flint.procedural.shapes import box, merge, recompute_normals, sphere, tube
from flint.procedural.textures import TexCanvas, mat_emissive, mat_glass, mat_pbr
from flint.render.shader_dsl import ShaderDsl, abs_f, exp2_f, fbm, mix_vec3, sin_f, smoothstep
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.sketch import Stage3D, StageMaterial

comptime TAU = Float32(6.28318530718)


def water_field(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    # A shaft scattering through suspended material, painted on a plane behind the animals.
    var p = inp.world_pos
    var lateral = p.x() * 0.52 + p.y() * 0.28 + 0.9
    var height = (p.y() - 3.0) * 0.22
    var shaft = exp2_f((lateral * lateral + height * height) * -1.0)
    var sediment = fbm(dsl, p * Float32(0.37), octaves=3) * 0.17 + 0.72
    var color = dsl.vec3_const(0.008, 0.021, 0.048) + dsl.vec3_const(0.018, 0.14, 0.20) * (shaft * sediment)
    return SurfaceShaderOutputs(base_color=dsl.vec3_const(0, 0, 0), emissive=color)


def ribbon_color(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var u = inp.uv.x()
    var v = inp.uv.y()
    var lip = smoothstep(0.64, 1.0, abs_f(u * 2.0 - 1.0))
    var pleat = sin_f(v * 43.0 + u * 4.4) * 0.5 + 0.5
    var flesh = mix_vec3(dsl.vec3_const(0.34, 0.05, 0.12), dsl.vec3_const(1.0, 0.48, 0.25), pleat)
    var light = mix_vec3(flesh * 0.55, dsl.vec3_const(2.0, 1.15, 0.65), lip)
    var shimmer = 1.0 + inp.values.x() * sin_f(inp.time * inp.values.y() + v * 9.0)
    return SurfaceShaderOutputs(base_color=flesh * 0.45, emissive=light * inp.color * shimmer, roughness=dsl.f32(0.44))


def mantle(angle: Float32, t: Float32) -> Vec3:
    # Lobes deepen toward the scalloped hem. The crown is almost smooth.
    var phi = t * 1.83
    var lobe = cos(12 * angle + 0.55 * t)
    var r = 1.46 * sin(phi) * (1 + 0.045 * t * t * lobe)
    return Vec3(r * cos(angle), 0.48 + 0.97 * cos(phi) + 0.09 * t * t * lobe, r * sin(angle))


def skin() -> NativeMesh:
    var surface = NativeMesh()
    surface.double_sided = True
    for i in range(25):
        var t = 0.003 + 0.997 * Float32(i) / 24
        for j in range(97):
            var u = Float32(j) / 96
            var p = mantle(TAU * Float32(j % 96) / 96, t) * 0.985
            surface.positions.extend([p.x, p.y, p.z])
            surface.texcoords.extend([u, t])
            if i < 24 and j < 96:
                var v = i * 97 + j
                surface.indices.extend([v, v + 1, v + 97, v + 1, v + 98, v + 97])
    return recompute_normals(surface, 85)


def oral_arm(angle: Float32, length: Float32) -> NativeMesh:
    # Each margin has excess length. It buckles repeatedly along the freer outer edge.
    var sheet = NativeMesh()
    sheet.double_sided = True
    for i in range(113):
        var t = Float32(i) / 112
        var twist = angle + 3.1 * t + 0.32 * sin(8 * t + angle)
        var width = (0.06 + 0.23 * sin(2.7 * t + 0.32)) * (1 - 0.70 * t)
        for j in range(11):
            var edge = Float32(j - 5) / 5
            var wave = sin(43 * t + edge * 1.8 + angle)
            var r = 0.26 + 0.14 * sin(t * 6 + angle) + edge * width
            var flounce = edge * edge * width * wave
            var x = 1.15 * t * t + r * cos(twist) - flounce * sin(twist)
            var z = r * sin(twist) + flounce * cos(twist)
            var y = 0.38 - length * t + 0.05 * edge * edge * cos(43 * t + angle)
            sheet.positions.extend([x, y, z])
            sheet.texcoords.extend([0.5 + 0.5 * edge, t])
            if i < 112 and j < 10:
                var v = i * 11 + j
                sheet.indices.extend([v, v + 1, v + 11, v + 1, v + 12, v + 11])
    return recompute_normals(sheet, 82)


def living_tissue(color: Vec3, emission: Float32) -> StageMaterial:
    var mat = mat_pbr(color, roughness=0.38, clearcoat=0.5)
    mat.asset.emissive = color * emission
    return mat^


def fishing_thread(index: Int, phase: Float32) -> List[Vec3]:
    var azimuth = -1.42 + Float32(index) * 0.94
    var start = mantle(azimuth, 1)
    var points = List[Vec3](capacity=49)
    for j in range(49):
        var t = Float32(j) / 48
        var lag = phase - 5 * t + azimuth
        var curl = 10 * t + azimuth + 0.5 * sin(lag)
        var x = 1.46 * t * t + 0.26 * t * sin(curl) + 0.22 * t * sin(lag)
        var y = -(2.35 + 0.35 * cos(azimuth)) * t + 0.09 * t * cos(curl)
        var z = 0.18 * t * cos(curl) + 0.30 * t * sin(lag)
        points.append(start + Vec3(x, y, z))
    return points^


def pigment(mut canvas: TexCanvas, a: Float32, t: Float32, radius: Int, color: UInt32):
    var u = a / TAU
    var x = Int((u - floor(u)) * Float32(canvas.width))
    var y = Int(t * Float32(canvas.height))
    canvas.fill_circle(x, y, radius, color)
    if x < radius:
        canvas.fill_circle(x + canvas.width, y, radius, color)
    elif x + radius >= canvas.width:
        canvas.fill_circle(x - canvas.width, y, radius, color)


def lantern_skin() -> StageMaterial:
    var canvas = TexCanvas(1024, 512, 0xFF202428)
    var rng = DetRng(81)
    for row in range(24):
        var az = TAU * Float32(row) / 24
        for k in range(41):
            var t = 0.14 + Float32(k) * 0.020
            var warp = 0.13 * sin(3*t) + 0.050 * cos(6*t + az*2)
            for sign in [-1, 1]:
                var a = az + warp + Float32(sign) * (0.017 + 0.018 * sin(11*t))
                pigment(canvas, a, t, 2, 0xFFE3FFFF)
        for _ in range(68):
            var a = az + rng.range_f32(-0.14, 0.14)
            var t = rng.range_f32(0.12, 0.99)
            pigment(canvas, a, t, 1, 0xFF68ABB1)
    return mat_glass(Vec3(0.36, 0.88, 0.96), roughness=0.20, ior=1.07, thickness=0.055,
                     opacity=0.10, emission=Vec3(0.9, 2.8, 3.0), surface_tex=canvas)


def make_specimen(mut stage: Stage3D, name: String, pos: Vec3, size: Float32, tilt: Float32, shell: StageMaterial):
    var body = stage.group(name, pos=pos, rot_deg=Vec3(-13, 6, tilt), scale=Vec3(size, size, size))
    var bell = stage.group(name + " bell", parent=body)
    var trails = stage.group(name + " trails", parent=body)
    var milk = living_tissue(Vec3(0.40, 0.88, 0.92), 1.65)
    var jade = living_tissue(Vec3(0.065, 0.37, 0.48), 0.63)
    var ember = living_tissue(Vec3(0.93, 0.33, 0.17), 1.05)
    var gold = living_tissue(Vec3(1.0, 0.67, 0.34), 1.6)
    _ = stage.add(skin(), shell, parent=bell)
    var ribs = List[NativeMesh]()
    var capillaries = List[NativeMesh]()
    var rim = List[NativeMesh]()
    for k in range(60):
        var angle = TAU * Float32(k) / 60
        var spine = List[Vec3]()
        for j in range(25):
            var t = Float32(j) / 24
            var a = angle + 0.15 * sin(t * 3.1) + 0.045 * sin(t * 9 + angle * 4)
            spine.append(mantle(a, 0.04 + 0.96 * t))
        if k % 5 == 0:
            ribs.append(tube(spine, radius=0.012, segs=32, sides=5))
        else:
            capillaries.append(tube(spine, radius=0.0055, segs=32, sides=4))
    for k in range(3):
        var ring = List[Vec3]()
        for j in range(120):
            ring.append(mantle(TAU * Float32(j) / 120, 1.0 - 0.022 * Float32(k)))
        rim.append(tube(ring, radius=Float32(0.012) if k == 0 else Float32(0.006), segs=150, sides=5, closed=True))
    _ = stage.add(merge(ribs), milk, parent=bell)
    _ = stage.add(merge(capillaries), jade, parent=bell)
    _ = stage.add(merge(rim), gold, parent=bell)

    # Six coral organs seen through the mantle. Each is a folded loop with an open center.
    var organs = List[NativeMesh]()
    for k in range(6):
        var a = TAU * Float32(k) / 6
        var loop = List[Vec3]()
        for j in range(44):
            var u = TAU * Float32(j) / 44
            var r = 0.42 + 0.29 * cos(u)
            loop.append(Vec3(cos(a) * r - sin(a) * 0.15 * sin(u), 0.69 + 0.25 * cos(u) + 0.10 * sin(2*u), sin(a)*r + cos(a)*0.15*sin(u)))
        organs.append(tube(loop, radius=0.055, segs=48, sides=7, closed=True))
    _ = stage.add(merge(organs), ember, parent=bell)
    _ = stage.add(sphere(0.21, segs=24), gold, pos=Vec3(0, 0.51, 0), parent=bell)

    var arms = List[NativeMesh]()
    for k in range(6):
        arms.append(oral_arm(TAU * Float32(k) / 6, 2.02 + 0.32 * sin(Float32(k) * 2.1)))
    var frequency = Float32(2.0) if name == "near" else Float32(1.0)
    var frill = StageMaterial.surface_shader(SurfaceShader("pleated_tissue", ribbon_color),
        color=Vec3(1, 1, 1), values=Vec3(0, frequency, 0))
    var material = stage.register_material(frill)
    if name == "near":
        stage.state_set("near.frill", Float32(material))
        stage.state_set("near.warmth", -1)
        stage.state_set("near.shimmer", -1)
    _ = stage.add(merge(arms), frill, parent=trails)
    var fine = List[NativeMesh]()
    var bright = List[NativeMesh]()
    for k in range(38):
        var a = TAU * Float32(k) / 38
        var start = mantle(a, 1)
        var span = 1.3 + 1.55 * (0.5 + 0.5 * sin(3.0 * a + 0.7)) + 0.40 * cos(13*a)
        var path = List[Vec3]()
        for j in range(35):
            var t = Float32(j) / 34
            var current = (1.18 + 0.23 * cos(a)) * t * t + 0.27 * t * sin(8 * t + a * 2)
            var twist = a + 0.68 * t + 0.11 * sin(12*t + 3*a)*t
            var r = (1 - t) * sqrt(start.x * start.x + start.z * start.z) + t * (0.45 + 0.31 * cos(9*t + a))
            path.append(Vec3(r * cos(twist) + current, start.y - span*t, r * sin(twist)))
        if k % 6 == 0:
            bright.append(tube(path, radius=0.011, segs=44, sides=5))
        else:
            fine.append(tube(path, radius=0.0065, segs=44, sides=4))
    _ = stage.add(merge(fine), jade, parent=bell)
    _ = stage.add(merge(bright), milk, parent=bell)
    for k in range(3):
        var thread = stage.stroke(fishing_thread(k, 0), gold, width_px=2.0, tip_width_px=1.0, parent=bell)
        _ = stage.set_name(thread, name + " thread " + String(k))


def breathe(mut stage: Stage3D, dt: Float32):
    var warmth = stage.tweak_get("near warmth")
    var shimmer = stage.tweak_get("near shimmer")
    if warmth != stage.state_get("near.warmth") or shimmer != stage.state_get("near.shimmer"):
        var tint = Vec3(1, 1 - 0.5*warmth, 1 - 0.8*warmth)
        _ = stage.set_shader_parameters(Int(stage.state_get("near.frill")), tint, Vec3(shimmer, 2, 0))
        stage.state_set("near.warmth", warmth)
        stage.state_set("near.shimmer", shimmer)
    var rate = stage.tweak_get("pulse")
    if dt <= 0 or rate == 0:
        return
    var phase = stage.state_get("phase") + dt * rate * TAU
    phase -= floor(phase / TAU) * TAU
    stage.state_set("phase", phase)
    pose(stage, phase)


def pose(mut stage: Stage3D, phase: Float32):
    for k in range(2):
        var name = String("near") if k == 0 else String("far")
        var p = phase + Float32(k) * 1.9
        var breath = sin(p) * 0.065
        var tilt = Float32(22) if k == 0 else Float32(-17)
        stage.set_rot(stage.find(name), Vec3(-13 + 3*sin(p), 6 + 7*sin(p), tilt + 3*sin(p)))
        var trails = stage.find(name + " trails")
        stage.set_scale(trails, Vec3(1+breath, 1, 1+breath))
        stage.set_rot(trails, Vec3(2*sin(p-0.5), 3*sin(p-0.7), 3*sin(p-0.6)))
        stage.set_scale(stage.find(name + " bell"), Vec3(1+breath, 1-1.4*breath, 1+breath))
        for j in range(3):
            var thread = stage.find(name + " thread " + String(j))
            _ = stage.update_stroke(thread, fishing_thread(j, p), width_px=2.0, tip_width_px=1.0)


def populate(mut stage: Stage3D):
    stage.set_background(Vec3(0.002, 0.005, 0.018))
    stage.set_environment_intensity(0.48)
    stage.set_exposure(1.40)
    _ = stage.set_bloom(0.21, 0.78)
    var water = StageMaterial.surface_shader(SurfaceShader("bathypelagic_water", water_field))
    _ = stage.add(box(38, 25, 0.08), water, pos=Vec3(0, 0, 9), cast_shadows=False)
    var shell = lantern_skin()
    make_specimen(stage, "near", Vec3(-0.64, 0.24, 0), 1.0, 22, shell)
    make_specimen(stage, "far", Vec3(2.02, 0.88, 2.9), 0.39, -17, shell)

    var rng = DetRng(1703)
    for layer in range(3):
        var specks = List[Vec3]()
        for _ in range(115):
            specks.append(Vec3(rng.range_f32(-6, 6), rng.range_f32(-4.5, 4.5), rng.range_f32(0.5, 7)))
        var dust = mat_emissive(Vec3(0.10, 0.31, 0.36), intensity=0.34 + Float32(layer)*0.26)
        _ = stage.points(specks, dust, size=0.015 + Float32(layer)*0.012)
    stage.sun(azimuth_deg=128, elevation_deg=38, color=Vec3(0.54, 0.84, 1.0), intensity=0.8)
    _ = stage.point_light(Vec3(-2.5, 3.2, -2.6), Vec3(0.43, 0.87, 1), intensity=15, radius=7)
    _ = stage.point_light(Vec3(1.9, -0.5, -1.6), Vec3(1, 0.43, 0.20), intensity=5, radius=5)
    _ = stage.tweak_number("pulse", 0.25, 0, 0.8, 0.01)
    _ = stage.tweak_number("near warmth", 0, 0, 1, 0.01)
    _ = stage.tweak_number("near shimmer", 0, 0, 0.9, 0.01)
    pose(stage, stage.state_get("phase"))
    stage.on_frame(breathe)
    stage.set_camera(Vec3(0, 0.02, -8.1), Vec3(0, -0.16, 0), fov_deg=34)
