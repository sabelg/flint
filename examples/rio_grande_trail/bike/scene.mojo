"""Loads the prepared trail into a Flint stage.

shoot SCENE VIEWS SKY OUT_DIR WIDTH HEIGHT SAMPLES BOUNCES [VIEW ...]
"""
from std.math import cos, max, sin
from std.ffi import external_call
from std.memory import bitcast
from std.sys import argv
from flint.assets.model import NativeMesh
from flint.core.math import Mat4, Vec3
from flint.core.serial import BlobReader
from flint.platform.os import get_time, read_bytes
from flint.render.oidn import denoised_photo
from flint.render.plugin import MeshRendererComponent
from flint.render.render_world import ScalableRenderer
from flint.render.stage_material import StageMaterial
from flint.sketch import Stage3D


def vec(mut r: BlobReader) -> Vec3:
    var x = r.f32()
    var y = r.f32()
    var z = r.f32()
    return Vec3(x, y, z)


def pixels(mut r: BlobReader, n: Int) -> List[UInt32]:
    var out = List[UInt32](capacity=n)
    for _ in range(n):
        out.append(r.u32())
    return out^


def copy(mut r: BlobReader, to: Int, count: Int):
    if count < 0 or r.remaining() < count:
        r.failed = True
        return
    _ = external_call["memcpy", Int](to, Int(r.data.unsafe_ptr()) + r.offset, count)
    r.offset += count


def floats(mut r: BlobReader, n: Int) -> List[Float32]:
    var out = List[Float32](length=n, fill=0)
    copy(r, Int(out.unsafe_ptr()), n * 4)
    return out^


struct Moving(Copyable, Movable):
    """Copies that the wind moves: rooted ones lean with it, loose leaves fall."""
    var root: Int
    var rest: List[Mat4]
    var sway: Float32
    var falls: Bool
    var beat: Float32

    def __init__(out self, root: Int, var rest: List[Mat4], sway: Float32, falls: Bool, beat: Float32):
        self.root = root
        self.rest = rest^
        self.sway = sway
        self.falls = falls
        self.beat = beat

    def at(self, t: Float32) -> List[Mat4]:
        var out = List[Mat4](capacity=len(self.rest))
        for m0 in self.rest:
            var m = m0.copy()
            var x = m.values[12]
            var z = m.values[14]
            if self.falls:
                var ph = (x * 12.9898 + z * 78.233) % 6.283
                var own = (x * 3.17 + z * 5.71) % 1.0
                var turn = t * (2.2 + own * 2.0) + ph
                var tip = t * (3.1 + own * 1.4) + ph * 2.0
                var ca = cos(turn); var sa = sin(turn); var cb = cos(tip); var sb = sin(tip)
                m.values[0] = ca; m.values[1] = 0; m.values[2] = -sa
                m.values[4] = sa * sb; m.values[5] = cb; m.values[6] = ca * sb
                m.values[8] = sa * cb; m.values[9] = -sb; m.values[10] = ca * cb
                var fall = (own * 97.3 - t * (0.75 + 0.35 * own)) % 8.5
                m.values[12] = x + 0.22 * sin(t * 2.3 + ph) + 0.25 * t
                m.values[13] += fall
                m.values[14] = z + 0.18 * cos(t * 1.9 + ph * 1.7)
            else:
                var gust = 0.55 + 0.45 * sin(t * 0.7 - x * 0.05)
                var fast = Float32(5.2) if self.sway > 0.03 else Float32(1.9)
                var lean = self.sway * gust * (sin(t * fast - x * 0.45 + z * 0.31) + 0.4 * sin(t * fast * 1.83 + x * 1.3 + z))
                m.values[4] += lean * m.values[5]
                m.values[6] += lean * 0.5 * m.values[5]
                if self.beat > 0:
                    var q = self.beat * 2.4 + x * 1.7
                    var fl = Float32(0.011) * (0.35 + 0.9 * gust)
                    m.values[12] += fl * sin(t * (11.0 + self.beat * 1.3) + q)
                    m.values[13] += fl * sin(t * (9.0 + self.beat * 1.7) + q * 2.1)
                    m.values[14] += fl * cos(t * (12.5 - self.beat * 0.9) + q * 1.3)
            out.append(m^)
        return out^


def material(mut r: BlobReader, mut sway: List[Float32], mut falls: List[Bool], mut beat: List[Float32]) -> StageMaterial:
    var rough = r.f32()
    var metal = r.f32()
    var glow = vec(r)
    var cut = r.f32()
    var glass = r.f32()
    var tint = vec(r)
    var ior = r.f32()
    var density = r.f32()
    sway.append(ior if glass <= 0 else 0)
    falls.append(glass <= 0 and density > 0)
    beat.append(-density if glass <= 0 and density < 0 else 0)
    var m = StageMaterial()
    if glass > 0:
        m = StageMaterial.glass(tint, rough, ior, 0.0, density)
    else:
        m.asset.base_color = Vec3(1, 1, 1)
        m.asset.roughness = rough
        m.asset.metallic = metal
        m.asset.emissive = glow
        if cut > 0:
            m.asset.alpha_cutoff = cut
        if glass < 0:
            m.asset.subsurface_amount = -glass
            m.asset.subsurface_color = Vec3(1, 1, 1)
    var w = Int(r.u32())
    var h = Int(r.u32())
    if w > 0:
        m.pending_albedo_px = pixels(r, w * h)
        m.pending_albedo_w = w
        m.pending_albedo_h = h
    w = Int(r.u32())
    h = Int(r.u32())
    if w > 0:
        m.pending_normal_px = pixels(r, w * h)
        m.pending_normal_w = w
        m.pending_normal_h = h
    w = Int(r.u32())
    h = Int(r.u32())
    if w > 0:
        m.pending_orm_px = pixels(r, w * h)
        m.pending_orm_w = w
        m.pending_orm_h = h
    return m^


struct Record(Movable):
    var which: Int
    var copies: Int
    var mesh: NativeMesh

    def __init__(out self, which: Int, copies: Int, var mesh: NativeMesh):
        self.which = which
        self.copies = copies
        self.mesh = mesh^


def geometry(mut r: BlobReader, mats: List[StageMaterial]) -> Record:
    var which = Int(r.u32())
    var nv = Int(r.u32())
    var ni = Int(r.u32())
    var copies = Int(r.u32())
    var mesh = NativeMesh()
    mesh.double_sided = mats[which].asset.subsurface_amount > 0
    mesh.base_color = 0xFFFFFFFF
    mesh.roughness = 1
    mesh.metallic = 1
    mesh.positions = floats(r, nv * 3)
    mesh.normals = floats(r, nv * 3)
    mesh.texcoords = floats(r, nv * 2)
    mesh.colors = List[UInt8](length=nv * 4, fill=0)
    copy(r, Int(mesh.colors.unsafe_ptr()), nv * 4)
    mesh.ao = List[UInt8](length=nv, fill=255)
    var raw = List[UInt32](length=ni, fill=0)
    copy(r, Int(raw.unsafe_ptr()), ni * 4)
    mesh.indices = List[Int](capacity=ni)
    for i in raw:
        mesh.indices.append(Int(i))
    return Record(which, copies, mesh^)


def water(mut stage: Stage3D, mats: List[StageMaterial], path: String) raises -> List[Int]:
    """The river at one moment."""
    var r = BlobReader(read_bytes(path))
    var out = List[Int]()
    for _ in range(Int(r.u32())):
        var rec = geometry(r, mats)
        var h = stage.add(rec.mesh, mats[rec.which])
        if h < 0:
            raise Error("water")
        out.append(h)
    if r.failed or r.remaining() != 0:
        raise Error("damaged water")
    return out^


struct Trail(Movable):
    var mats: List[StageMaterial]
    var moving: List[Moving]

    def __init__(out self, var mats: List[StageMaterial], var moving: List[Moving]):
        self.mats = mats^
        self.moving = moving^


def load(mut stage: Stage3D, folder: String, name: String = "trail.bin") raises -> Trail:
    """The whole trail with its sky and sun."""
    var clock = get_time()
    var r = BlobReader(read_bytes(folder + name))
    if r.u32() != 0x314B4246:
        raise Error("not a prepared scene")
    var mats = List[StageMaterial]()
    var sway = List[Float32]()
    var falls = List[Bool]()
    var beat = List[Float32]()
    var moving = List[Moving]()
    for _ in range(Int(r.u32())):
        mats.append(material(r, sway, falls, beat))
    var triangles = 0
    for _ in range(Int(r.u32())):
        var rec = geometry(r, mats)
        var which = rec.which
        var copies = rec.copies
        var ni = len(rec.mesh.indices)
        ref mesh = rec.mesh
        triangles += (ni // 3) * max(1, copies)
        if copies == 0:
            if stage.add(mesh, mats[which]) < 0:
                raise Error("mesh")
            continue
        var places = List[Mat4](capacity=copies)
        for _ in range(copies):
            var m = Mat4()
            for k in range(16):
                m.values[k] = r.f32()
            places.append(m^)
        var root = stage.instances(mesh, mats[which], places)
        if root < 0:
            raise Error("instances")
        if sway[which] > 0 or falls[which]:
            moving.append(Moving(root, places^, sway[which], falls[which], beat[which]))
    if r.failed or r.remaining() != 0:
        raise Error("damaged scene")
    print("scene ready:", triangles, "triangles in", get_time() - clock, "s")

    if not stage.set_hdri(folder + "sky.hdr", 0, 1, True):
        raise Error("sky")
    var v = BlobReader(read_bytes(folder + "views.bin"))
    var sun = vec(v)  # azimuth, elevation, strength
    var tone = vec(v)
    stage.sun(sun.x, sun.y, tone, sun.z)
    _ = water(stage, mats, folder + "water.bin")
    return Trail(mats^, moving^)
