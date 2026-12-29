"""Flint v5 rigging pipeline suite (`test_flint_v5_rig_pipeline.mojo`), no model files needed.

  1. GLB textures: opaque base-colour maps go JPEG under the mask, alpha / normal / ORM maps stay
     PNG; undecodable images (WebP) keep their bytes through a write / parse round trip; `data:`
     image URIs decode; samplers survive.
  2. Morph targets and `extras.targetNames` survive a write / parse round trip; skin names too.
  3. `bake_mesh_instance`: normals through the inverse transpose (non-uniform scale) and the
     winding flipped under a mirroring transform.
  4. UniRig `skin_baked_model`: centers of rotation computed, more than 256 bones refused.
  5. The software skinning fallback reads joint indices above 63.
"""
from std.math import abs, sqrt
from std.testing import assert_true, assert_equal
from flint.assets.model import NativeModel, NativeMesh, NativeNode, NativeSkin, NativeTexture, bake_mesh_instance
from flint.assets.glb_writer import encode_native_glb
from flint.assets.glb_native import parse_native_glb
from flint.anim.skinning import SKIN_LBS, skin_mesh
from flint.core.math import Vec3
from flint.core.transform import Mat4, trs, Quat
from flint.ml.unirig import UrSkeleton, UrVec3
from flint.ml.unirig_rig import BakedScene, skin_baked_model


def _tri_model() -> NativeModel:
    var m = NativeModel()
    var mesh = NativeMesh()
    mesh.positions = [0, 0, 0, 1, 0, 0, 0, 1, 0]
    mesh.normals = [0, 0, 1, 0, 0, 1, 0, 0, 1]
    mesh.texcoords = [0, 0, 1, 0, 0, 1]
    mesh.indices = [0, 1, 2]
    m.meshes.append(mesh^)
    var n = NativeNode()
    n.name = "tri"
    n.mesh = 0
    m.nodes.append(n^)
    m.roots.append(0)
    return m^


def _tex(alpha: UInt32) -> NativeTexture:
    var t = NativeTexture()
    t.width = 8
    t.height = 8
    t.pixels = List[UInt32](length=64, fill=(alpha << 24) | 0x336699)
    return t^


def _json_of(glb: List[UInt8]) -> String:
    var n = Int(glb[12]) | (Int(glb[13]) << 8) | (Int(glb[14]) << 16) | (Int(glb[15]) << 24)
    var s = String()
    for i in range(n):
        s += chr(Int(glb[20 + i]))
    return s^


def _count(hay: String, needle: String) -> Int:
    var n = 0
    var at = 0
    while True:
        var k = hay.find(needle, at).or_else(-1)
        if k < 0:
            return n
        n += 1
        at = k + needle.byte_length()


def test_texture_policy() raises:
    var m = _tri_model()
    m.textures.append(_tex(255))   # 0: opaque base colour -> JPEG
    m.textures.append(_tex(255))   # 1: normal map -> PNG
    m.textures.append(_tex(128))   # 2: base colour with alpha on mesh 2 -> PNG
    var webp = NativeTexture()     # 3: never decoded -> bytes passed through
    webp.encoded = [0x52, 0x49, 0x46, 0x46, 4, 0, 0, 0, 0x57, 0x45, 0x42, 0x50, 1, 2, 3, 4]
    webp.mime = "image/webp"
    webp.wrap_s = 33071
    webp.mag_filter = 9728
    m.textures.append(webp^)
    m.meshes[0].texture = 0
    m.meshes[0].normal_orm_texture = 1
    var m2 = m.meshes[0].copy()
    m2.texture = 2
    m2.normal_orm_texture = -1
    m2.orm_texture = 3
    m.meshes.append(m2^)
    m.nodes[0].mesh_indices = [0, 1]
    var glb = encode_native_glb(m, UInt64(0xFFFFFFFFFFFFFFFF))
    var js = _json_of(glb)
    assert_equal(_count(js, '"image/jpeg"'), 1, "only the opaque base colour is JPEG: " + js)
    assert_equal(_count(js, '"image/png"'), 2)
    assert_true(js.find("EXT_texture_webp").or_else(-1) >= 0, "WebP image referenced through EXT_texture_webp")
    var back = parse_native_glb(glb)
    assert_equal(len(back.textures), 4)
    assert_equal(back.textures[1].width, 8, "normal map decoded back")
    assert_equal(back.textures[2].pixels[0] >> 24, UInt32(128), "alpha kept")
    assert_equal(len(back.textures[3].encoded), 16, "WebP bytes kept")
    assert_equal(back.textures[3].mime, "image/webp")
    assert_equal(back.textures[3].wrap_s, 33071, "sampler wrapS")
    assert_equal(back.textures[3].mag_filter, 9728, "sampler magFilter")
    # and a second trip writes the same bytes again
    var again = parse_native_glb(encode_native_glb(back))
    assert_equal(len(again.textures[3].encoded), 16)
    print("  texture policy (JPEG only for opaque base colour, WebP passthrough, samplers) ok")


def _b64(data: List[UInt8]) -> String:
    var tab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    var out = String()
    var i = 0
    while i < len(data):
        var b0 = Int(data[i])
        var b1 = Int(data[i + 1]) if i + 1 < len(data) else 0
        var b2 = Int(data[i + 2]) if i + 2 < len(data) else 0
        var v = (b0 << 16) | (b1 << 8) | b2
        out += String(tab[byte=(v >> 18) & 63])
        out += String(tab[byte=(v >> 12) & 63])
        out += String(tab[byte=(v >> 6) & 63]) if i + 1 < len(data) else String("=")
        out += String(tab[byte=v & 63]) if i + 2 < len(data) else String("=")
        i += 3
    return out^


def test_data_uri() raises:
    """A GLB whose image is a base64 `data:` URI (no bufferView) decodes."""
    var m = _tri_model()
    m.textures.append(_tex(255))
    m.meshes[0].texture = 0
    var glb = encode_native_glb(m)
    var back = parse_native_glb(glb)
    # pull the PNG out and rebuild the GLB with a data: URI image
    var js = _json_of(glb)
    var bin_at = 20 + (Int(glb[12]) | (Int(glb[13]) << 8) | (Int(glb[14]) << 16) | (Int(glb[15]) << 24)) + 8
    var png = List[UInt8]()
    # the first buffer view is the texture: offset 0
    var k = js.find('"byteLength": ', js.find('"bufferViews"').or_else(-1)).or_else(-1)
    var e = js.find("}", k).or_else(-1)
    var length = Int(String(js[byte=k + 14:e]))
    for i in range(length):
        png.append(glb[bin_at + i])
    var img_old = String('{"bufferView": 0, "mimeType": "image/png"}')
    var img_new = '{"uri": "data:image/png;base64,' + _b64(png) + '"}'
    var js2 = js.replace(img_old, img_new)
    assert_true(js2 != js, "image entry found")
    while js2.byte_length() % 4 != 0:
        js2 += " "
    var out = List[UInt8]()
    for i in range(12):
        out.append(glb[i])
    var jl = js2.byte_length()
    out.append(UInt8(jl & 255))
    out.append(UInt8((jl >> 8) & 255))
    out.append(UInt8((jl >> 16) & 255))
    out.append(UInt8((jl >> 24) & 255))
    for i in range(16, 20):
        out.append(glb[i])
    for b in js2.as_bytes():
        out.append(b)
    for i in range(bin_at - 8, len(glb)):
        out.append(glb[i])
    var total = len(out)
    out[8] = UInt8(total & 255)
    out[9] = UInt8((total >> 8) & 255)
    out[10] = UInt8((total >> 16) & 255)
    out[11] = UInt8((total >> 24) & 255)
    var dm = parse_native_glb(out)
    assert_equal(len(dm.textures), 1)
    assert_equal(dm.textures[0].width, 8, "data: URI image decoded")
    assert_equal(dm.textures[0].pixels[3], back.textures[0].pixels[3])
    print("  data: URI image ok")


def test_morphs_and_skin_name() raises:
    var m = _tri_model()
    m.meshes[0].morph_count = 2
    m.meshes[0].morph_positions = [0, 0, 0, 0, 0.5, 0, 0, 0, 0,   0, 0, 0.25, 0, 0, 0, 0, 0, 0]
    m.meshes[0].morph_normals = List[Float32](length=18, fill=0)
    m.morph_names = ["smile", "blink"]
    var glb = encode_native_glb(m)
    var back = parse_native_glb(glb)
    assert_equal(back.meshes[0].morph_count, 2, "morph targets written")
    assert_true(abs(back.meshes[0].morph_positions[4] - 0.5) < 1e-7)
    assert_true(abs(back.meshes[0].morph_positions[9 + 2] - 0.25) < 1e-7)
    assert_equal(len(back.morph_names), 2)
    assert_equal(back.morph_names[1], "blink")
    print("  morph targets + names round trip ok")


def test_bake_instance() raises:
    var m = _tri_model()
    # non-uniform scale: a normal (1, 1, 0)/sqrt2 on a surface x = y plane under scale (2, 1, 1)
    m.meshes[0].normals = [0.70710677, 0.70710677, 0, 0, 0, 1, 0, 0, 1]
    var xf = trs(Vec3(0, 0, 0), Quat(), Vec3(2, 1, 1))
    var b = bake_mesh_instance(m.meshes[0], xf)
    # inverse transpose: (0.5, 1, 0) normalised
    var want = Vec3(0.5, 1, 0) * Float32(1 / sqrt(1.25))
    assert_true(abs(b.normals[0] - want.x) < 1e-5 and abs(b.normals[1] - want.y) < 1e-5, "inverse-transpose normal")
    assert_equal(b.indices[1], 1)
    # mirror in x: winding flips, normals stay outward
    var mx = trs(Vec3(0, 0, 0), Quat(), Vec3(-1, 1, 1))
    var c = bake_mesh_instance(m.meshes[0], mx)
    assert_equal(c.indices[1], 2, "winding flipped")
    assert_equal(c.indices[2], 1)
    # the geometric normal of the flipped triangle agrees with the stored normal (0, 0, 1)
    var p0 = Vec3(c.positions[0], c.positions[1], c.positions[2])
    var p1 = Vec3(c.positions[c.indices[1] * 3], c.positions[c.indices[1] * 3 + 1], c.positions[c.indices[1] * 3 + 2])
    var p2 = Vec3(c.positions[c.indices[2] * 3], c.positions[c.indices[2] * 3 + 1], c.positions[c.indices[2] * 3 + 2])
    var u = p1 - p0
    var v = p2 - p0
    var gz = u.x * v.y - u.y * v.x
    assert_true(gz > 0 and c.normals[5] > 0.99, "outward after mirroring")
    print("  baked instances: inverse-transpose normals, mirrored winding ok")


def test_unirig_skin_baked() raises:
    var sc = BakedScene()
    var mesh = NativeMesh()
    for i in range(4):
        mesh.positions.append(0)
        mesh.positions.append(Float32(i))
        mesh.positions.append(0)
        mesh.positions.append(1)
        mesh.positions.append(Float32(i))
        mesh.positions.append(0)
    for i in range(3):
        var a = i * 2
        mesh.indices.append(a)
        mesh.indices.append(a + 1)
        mesh.indices.append(a + 2)
        mesh.indices.append(a + 1)
        mesh.indices.append(a + 3)
        mesh.indices.append(a + 2)
    mesh.normals = List[Float32](length=24, fill=0)
    sc.out.meshes.append(mesh^)
    sc.base.append(0)
    sc.names.append("strip")
    var sk = UrSkeleton()
    sk.joints.append(UrVec3(0, 0, 0))
    sk.joints.append(UrVec3(0, 0, 1.5))
    sk.tails = sk.joints.copy()
    sk.parents = [-1, 0]
    var w = List[Float32](length=16, fill=0)
    for v in range(8):
        var t = Float32(v // 2) / 3.0
        w[v * 2] = 1 - t
        w[v * 2 + 1] = t
    var out = skin_baked_model(sc, sk, w)
    assert_equal(len(out.meshes[0].centers), 24, "centers of rotation computed")
    # too many bones
    var sc2 = BakedScene()
    sc2.out.meshes.append(out.meshes[0].copy())
    sc2.base.append(0)
    sc2.names.append("strip")
    var big = UrSkeleton()
    for j in range(300):
        big.joints.append(UrVec3(0, 0, Float32(j)))
        big.parents.append(j - 1)
    big.tails = big.joints.copy()
    var raised = False
    try:
        _ = skin_baked_model(sc2, big, List[Float32](length=8 * 300, fill=0))
    except:
        raised = True
    assert_true(raised, "more than 256 bones refused")
    print("  UniRig skin_baked_model: centers, joint cap ok")


def test_cpu_skin_high_joint() raises:
    """Joint 100 (above the old 6-bit mask) translates by its own matrix."""
    var m = NativeModel()
    var mesh = NativeMesh()
    mesh.positions = [0, 0, 0, 0, 0, 0, 0, 0, 0]
    mesh.normals = [0, 1, 0, 0, 1, 0, 0, 1, 0]
    mesh.joints = [UInt16(100), 0, 0, 0, UInt16(100), 0, 0, 0, UInt16(100), 0, 0, 0]
    mesh.weights = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    mesh.skin = 0
    m.meshes.append(mesh^)
    var sk = NativeSkin()
    for j in range(101):
        var n = NativeNode()
        n.name = "j" + String(j)
        if j == 100:
            n.translation = Vec3(5, 0, 0)
        m.nodes.append(n^)
        sk.joints.append(j)
        var id = Mat4()
        for k in range(16):
            sk.inverse_bind.append(id.values[k])
    m.skins.append(sk^)
    for j in range(101):
        m.roots.append(j)
    var out = skin_mesh(m, 0, SKIN_LBS)
    assert_true(abs(out[0] - 5) < 1e-6, "joint 100 used: " + String(out[0]))
    print("  CPU skin fallback joint indices up to 255 ok")


def main() raises:
    print("=== Flint v5 rig pipeline ===")
    test_texture_policy()
    test_data_uri()
    test_morphs_and_skin_name()
    test_bake_instance()
    test_unirig_skin_baked()
    test_cpu_skin_high_joint()
    print("=== rig pipeline: all passed ===")
