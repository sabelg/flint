"""Pure-Mojo OpenUSD (`.usda`/`.usdc`/`.usdz`) & Binary FBX 7.x Scene/Mesh/Rig/Material I/O (`flint.assets.usd_io`).

100% Pure Mojo 1.2 (zero C/C++ wrapper libraries):
  - `.usda` ASCII OpenUSD importer & exporter (`UsdGeomMesh`, `UsdSkel`, `UsdGeomCamera`, `UsdPreviewSurface`).
  - `.usdc` Pixar Crate binary (`PXR-USDC` magic + v0.8.0 TOC/section layout) importer & exporter.
  - `.usdz` 64-byte-aligned uncompressed Store-mode ZIP archive writer & reader (`0x04034b50`/`0x02014b50`/`0x06054b50` + CRC-32).
  - Binary FBX 7.x (`Kaydara FBX Binary  \x00\x1a\x00`, v7400) node tree encoder & decoder
    (`Objects/Geometry/Vertices/PolygonVertexIndex`, `LayerElementNormal`, `LayerElementUV`,
    `Deformer` skeleton joints, `Model` camera, `Material` PBR).
"""
from std.collections import Dict, List
from std.math import abs, cos, max, min, sin
from std.memory import bitcast
from flint.assets.asset_ref import AssetRef
from flint.assets.flmat import FlmatAsset
from flint.assets.flpk_v3 import ASSET_KIND_TEXTURE
from flint.assets.image import inflate_zlib
from flint.assets.jpeg import decode_image_auto
from flint.assets.ktx2 import KTX2_TARGET_BC7, decode_ktx2_gpu, is_ktx2_magic
from flint.assets.model import (
    NativeMesh,
    NativeModel,
    NativeNode,
    NativeSkin,
    NativeTexture,
    bake_mesh_instance,
)
from flint.core.lz4 import address_of, lz4_compress, lz4_decompress, lz4_decompress_into
from flint.core.math import Mat4, Quat, Vec3
from flint.core.transform import affine_inverse, trs


struct UsdCamera(Copyable, Movable):
    var name: String
    var position: Vec3
    var focal_length_mm: Float32
    var horizontal_aperture_mm: Float32
    var near_clip: Float32
    var far_clip: Float32

    def __init__(
        out self,
        name: String = "MainCamera",
        position: Vec3 = Vec3(0.0, 1.5, 4.0),
        focal_length_mm: Float32 = Float32(35.0),
        horizontal_aperture_mm: Float32 = Float32(36.0),
        near_clip: Float32 = Float32(0.1),
        far_clip: Float32 = Float32(1000.0),
    ):
        self.name = name
        self.position = position
        self.focal_length_mm = focal_length_mm
        self.horizontal_aperture_mm = horizontal_aperture_mm
        self.near_clip = near_clip
        self.far_clip = far_clip


struct UsdSkeletonData(Copyable, Movable):
    var name: String
    var joints: List[String]
    var bind_translations: List[Vec3]
    var bind_matrices: List[Mat4]

    def __init__(out self, name: String = "Skeleton"):
        self.name = name
        self.joints = List[String]()
        self.bind_translations = List[Vec3]()
        self.bind_matrices = List[Mat4]()


struct UsdScene(Copyable, Movable):
    """Unified OpenUSD / FBX scene container mapped to Flint `NativeModel` & `FlmatAsset`."""

    var valid: Bool
    var format_tag: String
    var up_axis: String
    var meters_per_unit: Float32
    var model: NativeModel
    var materials: List[FlmatAsset]
    var cameras: List[UsdCamera]
    var skeletons: List[UsdSkeletonData]
    var embedded_texture_paths: List[String]

    def __init__(out self):
        self.valid = False
        self.format_tag = ""
        self.up_axis = "Y"
        self.meters_per_unit = Float32(1.0)
        self.model = NativeModel()
        self.materials = List[FlmatAsset]()
        self.cameras = List[UsdCamera]()
        self.skeletons = List[UsdSkeletonData]()
        self.embedded_texture_paths = List[String]()


# ---------------------------------------------------------------------------
# Binary Little-Endian & CRC-32 Helpers
# ---------------------------------------------------------------------------


def _w_u16(mut out: List[UInt8], v: Int):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))


def _w_u32(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


def _w_i32(mut out: List[UInt8], v: Int32):
    _w_u32(out, bitcast[DType.uint32](v))


def _w_u64(mut out: List[UInt8], v: UInt64):
    for s in range(8):
        out.append(UInt8((v >> UInt64(s * 8)) & UInt64(0xFF)))


def _w_f32(mut out: List[UInt8], v: Float32):
    _w_u32(out, bitcast[DType.uint32](v))


def _w_f64(mut out: List[UInt8], v: Float64):
    _w_u64(out, bitcast[DType.uint64](v))


def _w_str(mut out: List[UInt8], s: String):
    for b in s.as_bytes():
        out.append(b)


def _r_u16(buf: List[UInt8], off: Int) -> Int:
    if off < 0 or off + 2 > len(buf):
        return 0
    return Int(buf[off]) | (Int(buf[off + 1]) << 8)


def _r_u32(buf: List[UInt8], off: Int) -> UInt32:
    if off < 0 or off + 4 > len(buf):
        return UInt32(0)
    return (
        UInt32(buf[off])
        | (UInt32(buf[off + 1]) << UInt32(8))
        | (UInt32(buf[off + 2]) << UInt32(16))
        | (UInt32(buf[off + 3]) << UInt32(24))
    )


def _r_i32(buf: List[UInt8], off: Int) -> Int32:
    return bitcast[DType.int32](_r_u32(buf, off))


def _r_u64(buf: List[UInt8], off: Int) -> UInt64:
    if off < 0 or off + 8 > len(buf):
        return UInt64(0)
    var v = UInt64(0)
    for s in range(8):
        v |= UInt64(buf[off + s]) << UInt64(s * 8)
    return v


def _r_f32(buf: List[UInt8], off: Int) -> Float32:
    return bitcast[DType.float32](_r_u32(buf, off))


def _r_f64(buf: List[UInt8], off: Int) -> Float64:
    return bitcast[DType.float64](_r_u64(buf, off))


def _r_str(buf: List[UInt8], off: Int, n: Int) -> String:
    if off < 0 or n <= 0 or off + n > len(buf):
        return String()
    var raw = List[UInt8](capacity=n)
    for i in range(n):
        raw.append(buf[off + i])
    try:
        return String(from_utf8=raw)
    except:
        return String()


def _crc32_ieee(data: List[UInt8]) -> UInt32:
    var crc = UInt32(0xFFFFFFFF)
    for i in range(len(data)):
        crc ^= UInt32(data[i])
        for _ in range(8):
            if (crc & UInt32(1)) != UInt32(0):
                crc = (crc >> UInt32(1)) ^ UInt32(0xEDB88320)
            else:
                crc >>= UInt32(1)
    return crc ^ UInt32(0xFFFFFFFF)


# ---------------------------------------------------------------------------
# 1. OpenUSD ASCII (`.usda`) Exporter & Importer
# ---------------------------------------------------------------------------


def _sanitize_prim_name(raw: String, fallback: String) -> String:
    if raw.byte_length() == 0:
        return fallback
    var out = List[UInt8]()
    for b in raw.as_bytes():
        var ok = (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or (b >= 48 and b <= 57) or b == 95
        out.append(b if ok else UInt8(95))
    if len(out) == 0:
        return fallback
    var s: String
    try:
        s = String(from_utf8=out)
    except:
        return fallback
    if out[0] >= 48 and out[0] <= 57:
        return "P_" + s
    return s


def export_usda(
    model: NativeModel,
    cameras: List[UsdCamera] = List[UsdCamera](),
    materials: List[FlmatAsset] = List[FlmatAsset](),
    skeletons: List[UsdSkeletonData] = List[UsdSkeletonData](),
) -> String:
    """Export `NativeModel` + `FlmatAsset` + `UsdCamera` + `UsdSkeletonData` to valid `#usda 1.0`."""
    var s = String('#usda 1.0\n(\n    upAxis = "Y"\n    metersPerUnit = 1.0\n    defaultPrim = "Root"\n)\n\n')
    s += 'def Xform "Root"\n{\n'

    # Materials (`UsdShadeMaterial` + `UsdPreviewSurface` + `UsdUVTexture`)
    for mi in range(len(materials)):
        ref mat = materials[mi]
        var mname = _sanitize_prim_name(mat.name, "Material_" + String(mi))
        s += '    def Material "' + mname + '"\n    {\n'
        s += '        token outputs:surface.connect = </Root/' + mname + '/PreviewSurface.outputs:surface>\n'
        s += '        def Shader "PreviewSurface"\n        {\n'
        s += '            uniform token info:id = "UsdPreviewSurface"\n'
        s += (
            "            color3f inputs:diffuseColor = ("
            + String(Float64(mat.base_color.x))
            + ", "
            + String(Float64(mat.base_color.y))
            + ", "
            + String(Float64(mat.base_color.z))
            + ")\n"
        )
        if mat.albedo_tex.rel_path.byte_length() > 0:
            s += '            color3f inputs:diffuseColor.connect = </Root/' + mname + '/AlbedoTex.outputs:rgb>\n'
        s += "            float inputs:roughness = " + String(Float64(mat.roughness)) + "\n"
        if mat.orm_tex.rel_path.byte_length() > 0:
            s += '            float inputs:roughness.connect = </Root/' + mname + '/OrmTex.outputs:g>\n'
        s += "            float inputs:metallic = " + String(Float64(mat.metallic)) + "\n"
        s += "            float inputs:opacity = " + String(Float64(mat.opacity)) + "\n"
        s += (
            "            color3f inputs:emissiveColor = ("
            + String(Float64(mat.emissive.x))
            + ", "
            + String(Float64(mat.emissive.y))
            + ", "
            + String(Float64(mat.emissive.z))
            + ")\n"
        )
        if mat.emissive_tex.rel_path.byte_length() > 0:
            s += '            color3f inputs:emissiveColor.connect = </Root/' + mname + '/EmissiveTex.outputs:rgb>\n'
        if mat.normal_tex.rel_path.byte_length() > 0:
            s += '            normal3f inputs:normal.connect = </Root/' + mname + '/NormalTex.outputs:rgb>\n'
        s += "        }\n"
        if mat.albedo_tex.rel_path.byte_length() > 0:
            s += '        def Shader "AlbedoTex"\n        {\n'
            s += '            uniform token info:id = "UsdUVTexture"\n'
            s += '            asset inputs:file = @' + mat.albedo_tex.rel_path + '@\n'
            s += '            token inputs:sourceColorSpace = "sRGB"\n'
            s += "        }\n"
        if mat.normal_tex.rel_path.byte_length() > 0:
            s += '        def Shader "NormalTex"\n        {\n'
            s += '            uniform token info:id = "UsdUVTexture"\n'
            s += '            asset inputs:file = @' + mat.normal_tex.rel_path + '@\n'
            s += '            token inputs:sourceColorSpace = "raw"\n'
            s += "        }\n"
        if mat.orm_tex.rel_path.byte_length() > 0:
            s += '        def Shader "OrmTex"\n        {\n'
            s += '            uniform token info:id = "UsdUVTexture"\n'
            s += '            asset inputs:file = @' + mat.orm_tex.rel_path + '@\n'
            s += '            token inputs:sourceColorSpace = "raw"\n'
            s += "        }\n"
        if mat.emissive_tex.rel_path.byte_length() > 0:
            s += '        def Shader "EmissiveTex"\n        {\n'
            s += '            uniform token info:id = "UsdUVTexture"\n'
            s += '            asset inputs:file = @' + mat.emissive_tex.rel_path + '@\n'
            s += '            token inputs:sourceColorSpace = "sRGB"\n'
            s += "        }\n"
        s += "    }\n"

    # Meshes (`UsdGeomMesh`)
    for mi in range(len(model.meshes)):
        ref m = model.meshes[mi]
        var pname = _sanitize_prim_name(m.name, "Mesh_" + String(mi))
        var vc = m.vertex_count()
        var fc = len(m.indices) // 3
        s += '    def Mesh "' + pname + '"\n    {\n'
        if m.material_name.byte_length() > 0:
            s += '        rel material:binding = </Root/' + _sanitize_prim_name(m.material_name, "Material_0") + ">\n"
        s += "        int[] faceVertexCounts = ["
        for f in range(fc):
            if f > 0:
                s += ", "
            s += "3"
        s += "]\n"
        s += "        int[] faceVertexIndices = ["
        for i in range(fc * 3):
            if i > 0:
                s += ", "
            s += String(m.indices[i])
        s += "]\n"
        s += "        point3f[] points = ["
        for v in range(vc):
            if v > 0:
                s += ", "
            s += (
                "("
                + String(Float64(m.positions[v * 3]))
                + ", "
                + String(Float64(m.positions[v * 3 + 1]))
                + ", "
                + String(Float64(m.positions[v * 3 + 2]))
                + ")"
            )
        s += "]\n"
        if len(m.normals) >= vc * 3:
            s += "        normal3f[] normals = ["
            for v in range(vc):
                if v > 0:
                    s += ", "
                s += (
                    "("
                    + String(Float64(m.normals[v * 3]))
                    + ", "
                    + String(Float64(m.normals[v * 3 + 1]))
                    + ", "
                    + String(Float64(m.normals[v * 3 + 2]))
                    + ")"
                )
            s += "]\n"
        if len(m.texcoords) >= vc * 2:
            s += "        texCoord2f[] primvars:st = ["
            for v in range(vc):
                if v > 0:
                    s += ", "
                s += (
                    "("
                    + String(Float64(m.texcoords[v * 2]))
                    + ", "
                    + String(Float64(m.texcoords[v * 2 + 1]))
                    + ")"
                )
            s += "]\n"
        s += "    }\n"

    # Skeletons (`UsdSkel`)
    for si in range(len(skeletons)):
        ref sk = skeletons[si]
        var sname = _sanitize_prim_name(sk.name, "Skeleton_" + String(si))
        s += '    def Skeleton "' + sname + '"\n    {\n'
        s += "        uniform token[] joints = ["
        for ji in range(len(sk.joints)):
            if ji > 0:
                s += ", "
            s += '"' + sk.joints[ji] + '"'
        s += "]\n"
        s += "        matrix4d[] bindTransforms = ["
        for ji in range(len(sk.joints)):
            if ji > 0:
                s += ", "
            var t = sk.bind_translations[ji] if ji < len(sk.bind_translations) else Vec3()
            s += (
                "((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), ("
                + String(Float64(t.x))
                + ", "
                + String(Float64(t.y))
                + ", "
                + String(Float64(t.z))
                + ", 1))"
            )
        s += "]\n    }\n"

    # Cameras (`UsdGeomCamera`)
    for ci in range(len(cameras)):
        ref cam = cameras[ci]
        var cname = _sanitize_prim_name(cam.name, "Camera_" + String(ci))
        s += '    def Camera "' + cname + '"\n    {\n'
        s += (
            "        double3 xformOp:translate = ("
            + String(Float64(cam.position.x))
            + ", "
            + String(Float64(cam.position.y))
            + ", "
            + String(Float64(cam.position.z))
            + ")\n"
        )
        s += "        float focalLength = " + String(Float64(cam.focal_length_mm)) + "\n"
        s += "        float horizontalAperture = " + String(Float64(cam.horizontal_aperture_mm)) + "\n"
        s += (
            "        float2 clippingRange = ("
            + String(Float64(cam.near_clip))
            + ", "
            + String(Float64(cam.far_clip))
            + ")\n"
        )
        s += "    }\n"

    s += "}\n"
    return s^


def _extract_quoted_str(line: String) -> String:
    var first = line.find('"').or_else(-1)
    if first < 0:
        return String()
    var rest = String(line[byte=first + 1:line.byte_length()])
    var second = rest.find('"').or_else(-1)
    if second < 0:
        return String()
    return String(rest[byte=0:second])


def _extract_floats(text: String) -> List[Float32]:
    var out = List[Float32]()
    var b = text.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        var c = b[i]
        var is_num_start = (c >= 48 and c <= 57) or c == 45 or c == 43 or c == 46
        if not is_num_start:
            i += 1
            continue
        var s = i
        i += 1
        while i < n:
            var ch = b[i]
            if (ch >= 48 and ch <= 57) or ch == 46 or ch == 101 or ch == 69 or ch == 45 or ch == 43:
                i += 1
            else:
                break
        var tok = String(text[byte=s:i])
        try:
            out.append(Float32(Float64(tok)))
        except:
            pass
    return out^


def _extract_ints(text: String) -> List[Int]:
    var flts = _extract_floats(text)
    var out = List[Int](capacity=len(flts))
    for i in range(len(flts)):
        out.append(Int(flts[i]))
    return out^


def _split_lines_usd(text: String) -> List[String]:
    var out = List[String]()
    var b = text.as_bytes()
    var start = 0
    for i in range(len(b)):
        if b[i] == 10:
            var end = i
            if end > start and b[end - 1] == 13:
                end -= 1
            out.append(String(text[byte=start:end]))
            start = i + 1
    if start < len(b):
        out.append(String(text[byte=start:len(b)]))
    return out^


def import_usda(text: String) -> UsdScene:
    """Parse a `#usda 1.0` ASCII layer into `UsdScene` (`NativeModel`, `FlmatAsset`, `UsdCamera`, `UsdSkeletonData`)."""
    var scene = UsdScene()
    if text.find("#usda").or_else(-1) < 0:
        return scene^
    scene.valid = True
    scene.format_tag = "usda"

    var lines = _split_lines_usd(text)
    var mode = 0  # 0=none, 1=Mesh, 2=Material, 3=Camera, 4=Skeleton
    var cur_mesh = NativeMesh()
    var cur_counts = List[Int]()
    var cur_mat = FlmatAsset()
    var cur_shader_name = String()
    var cur_cam = UsdCamera()
    var cur_skel = UsdSkeletonData()

    for li in range(len(lines)):
        var line = lines[li]
        var trimmed = String(line.strip())
        if trimmed.startswith("upAxis"):
            var ua = _extract_quoted_str(trimmed)
            if ua.byte_length() > 0:
                scene.up_axis = ua
        elif trimmed.startswith("metersPerUnit"):
            var eq = trimmed.find("=").or_else(-1)
            if eq >= 0:
                var fs = _extract_floats(String(trimmed[byte=eq + 1:trimmed.byte_length()]))
                if len(fs) > 0:
                    scene.meters_per_unit = fs[0]
        elif trimmed.startswith("def Mesh "):
            if mode == 1:
                scene.model.meshes.append(cur_mesh.copy())
            elif mode == 2:
                scene.materials.append(cur_mat.copy())
            elif mode == 3:
                scene.cameras.append(cur_cam.copy())
            elif mode == 4:
                scene.skeletons.append(cur_skel.copy())
            mode = 1
            cur_mesh = NativeMesh()
            cur_mesh.name = _extract_quoted_str(trimmed)
            cur_counts = List[Int]()
        elif trimmed.startswith("def Material "):
            if mode == 1:
                scene.model.meshes.append(cur_mesh.copy())
            elif mode == 2:
                scene.materials.append(cur_mat.copy())
            elif mode == 3:
                scene.cameras.append(cur_cam.copy())
            elif mode == 4:
                scene.skeletons.append(cur_skel.copy())
            mode = 2
            cur_mat = FlmatAsset(_extract_quoted_str(trimmed))
        elif trimmed.startswith("def Camera "):
            if mode == 1:
                scene.model.meshes.append(cur_mesh.copy())
            elif mode == 2:
                scene.materials.append(cur_mat.copy())
            elif mode == 3:
                scene.cameras.append(cur_cam.copy())
            elif mode == 4:
                scene.skeletons.append(cur_skel.copy())
            mode = 3
            cur_cam = UsdCamera(_extract_quoted_str(trimmed))
        elif trimmed.startswith("def Skeleton "):
            if mode == 1:
                scene.model.meshes.append(cur_mesh.copy())
            elif mode == 2:
                scene.materials.append(cur_mat.copy())
            elif mode == 3:
                scene.cameras.append(cur_cam.copy())
            elif mode == 4:
                scene.skeletons.append(cur_skel.copy())
            mode = 4
            cur_skel = UsdSkeletonData(_extract_quoted_str(trimmed))
        elif mode == 1:
            var eq = trimmed.find("=").or_else(-1)
            if eq < 0:
                continue
            var rhs = String(trimmed[byte=eq + 1:trimmed.byte_length()])
            if trimmed.find("faceVertexCounts").or_else(-1) >= 0:
                cur_counts = _extract_ints(rhs)
            elif trimmed.find("faceVertexIndices").or_else(-1) >= 0:
                var cur_raw_idx = _extract_ints(rhs)
                # Triangulate polygons (fan) using faceVertexCounts if present
                cur_mesh.indices = List[Int]()
                if len(cur_counts) > 0:
                    var off = 0
                    for ci in range(len(cur_counts)):
                        var cnt = cur_counts[ci]
                        if cnt >= 3 and off + cnt <= len(cur_raw_idx):
                            for k in range(1, cnt - 1):
                                cur_mesh.indices.append(cur_raw_idx[off])
                                cur_mesh.indices.append(cur_raw_idx[off + k])
                                cur_mesh.indices.append(cur_raw_idx[off + k + 1])
                        off += cnt
                else:
                    for i in range(len(cur_raw_idx)):
                        cur_mesh.indices.append(cur_raw_idx[i])
            elif trimmed.find("point3f[] points").or_else(-1) >= 0:
                cur_mesh.positions = _extract_floats(rhs)
            elif trimmed.find("normal3f[] normals").or_else(-1) >= 0:
                cur_mesh.normals = _extract_floats(rhs)
            elif trimmed.find("primvars:st").or_else(-1) >= 0:
                cur_mesh.texcoords = _extract_floats(rhs)
            elif trimmed.find("material:binding").or_else(-1) >= 0:
                var slash = rhs.rfind("/").or_else(-1)
                var gt = rhs.rfind(">").or_else(-1)
                if slash >= 0 and gt > slash:
                    cur_mesh.material_name = String(rhs[byte=slash + 1:gt])
        elif mode == 2:
            if trimmed.startswith("def Shader "):
                cur_shader_name = _extract_quoted_str(trimmed)
                continue
            var eq = trimmed.find("=").or_else(-1)
            if eq < 0:
                continue
            var rhs = String(trimmed[byte=eq + 1:trimmed.byte_length()])
            if trimmed.find("inputs:diffuseColor").or_else(-1) >= 0 and trimmed.find(".connect").or_else(-1) < 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 3:
                    cur_mat.base_color = Vec3(fs[0], fs[1], fs[2])
            elif trimmed.find("inputs:roughness").or_else(-1) >= 0 and trimmed.find(".connect").or_else(-1) < 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 1:
                    cur_mat.roughness = fs[0]
            elif trimmed.find("inputs:metallic").or_else(-1) >= 0 and trimmed.find(".connect").or_else(-1) < 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 1:
                    cur_mat.metallic = fs[0]
            elif trimmed.find("inputs:opacity").or_else(-1) >= 0 and trimmed.find(".connect").or_else(-1) < 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 1:
                    cur_mat.opacity = fs[0]
            elif trimmed.find("inputs:emissiveColor").or_else(-1) >= 0 and trimmed.find(".connect").or_else(-1) < 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 3:
                    cur_mat.emissive = Vec3(fs[0], fs[1], fs[2])
            elif trimmed.find("inputs:file").or_else(-1) >= 0:
                var at0 = rhs.find("@").or_else(-1)
                var path_val = String()
                if at0 >= 0:
                    var rest = String(rhs[byte=at0 + 1:rhs.byte_length()])
                    var at1 = rest.find("@").or_else(-1)
                    if at1 > 0:
                        path_val = String(rest[byte=0:at1])
                if path_val.byte_length() == 0:
                    path_val = _extract_quoted_str(rhs)
                if path_val.byte_length() > 0:
                    var tref = AssetRef.from_path(path_val, ASSET_KIND_TEXTURE)
                    var sn = cur_shader_name.lower()
                    if sn.find("normal").or_else(-1) >= 0 or sn.find("bump").or_else(-1) >= 0:
                        cur_mat.normal_tex = tref^
                    elif sn.find("orm").or_else(-1) >= 0 or sn.find("rough").or_else(-1) >= 0 or sn.find("metal").or_else(-1) >= 0 or sn.find("occl").or_else(-1) >= 0:
                        cur_mat.orm_tex = tref^
                    elif sn.find("emiss").or_else(-1) >= 0:
                        cur_mat.emissive_tex = tref^
                    else:
                        cur_mat.albedo_tex = tref^
        elif mode == 3:
            var eq = trimmed.find("=").or_else(-1)
            if eq < 0:
                continue
            var rhs = String(trimmed[byte=eq + 1:trimmed.byte_length()])
            if trimmed.find("xformOp:translate").or_else(-1) >= 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 3:
                    cur_cam.position = Vec3(fs[0], fs[1], fs[2])
            elif trimmed.find("focalLength").or_else(-1) >= 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 1:
                    cur_cam.focal_length_mm = fs[0]
            elif trimmed.find("horizontalAperture").or_else(-1) >= 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 1:
                    cur_cam.horizontal_aperture_mm = fs[0]
            elif trimmed.find("clippingRange").or_else(-1) >= 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 2:
                    cur_cam.near_clip = fs[0]
                    cur_cam.far_clip = fs[1]
        elif mode == 4:
            var eq = trimmed.find("=").or_else(-1)
            if eq < 0:
                continue
            var rhs = String(trimmed[byte=eq + 1:trimmed.byte_length()])
            if trimmed.find("uniform token[] joints").or_else(-1) >= 0:
                var b = rhs.as_bytes()
                var bi = 0
                while bi < len(b):
                    if b[bi] == 34:
                        bi += 1
                        var js = bi
                        while bi < len(b) and b[bi] != 34:
                            bi += 1
                        cur_skel.joints.append(String(rhs[byte=js:bi]))
                    bi += 1
            elif trimmed.find("bindTransforms").or_else(-1) >= 0:
                var fs = _extract_floats(rhs)
                var nj = len(fs) // 16
                for ji in range(nj):
                    cur_skel.bind_translations.append(Vec3(fs[ji * 16 + 12], fs[ji * 16 + 13], fs[ji * 16 + 14]))

    if mode == 1:
        scene.model.meshes.append(cur_mesh.copy())
    elif mode == 2:
        scene.materials.append(cur_mat.copy())
    elif mode == 3:
        scene.cameras.append(cur_cam.copy())
    elif mode == 4:
        scene.skeletons.append(cur_skel.copy())
    return scene^


# ---------------------------------------------------------------------------
# 2. OpenUSD Crate Binary (`.usdc`, `PXR-USDC`) & `.usdz` Archive Codec
# ---------------------------------------------------------------------------

# Pixar Crate v0.8.0 ValueRep type IDs & bitflags (`pxr/usd/sdf/crateDataTypes.h`)
comptime _CRATE_TYPE_BOOL: UInt64 = 1
comptime _CRATE_TYPE_UCHAR: UInt64 = 2
comptime _CRATE_TYPE_INT: UInt64 = 3
comptime _CRATE_TYPE_UINT: UInt64 = 4
comptime _CRATE_TYPE_INT64: UInt64 = 5
comptime _CRATE_TYPE_UINT64: UInt64 = 6
comptime _CRATE_TYPE_HALF: UInt64 = 7
comptime _CRATE_TYPE_FLOAT: UInt64 = 8
comptime _CRATE_TYPE_DOUBLE: UInt64 = 9
comptime _CRATE_TYPE_STRING: UInt64 = 10
comptime _CRATE_TYPE_TOKEN: UInt64 = 11
comptime _CRATE_TYPE_ASSET_PATH: UInt64 = 12
comptime _CRATE_TYPE_MATRIX2D: UInt64 = 13
comptime _CRATE_TYPE_MATRIX3D: UInt64 = 14
comptime _CRATE_TYPE_MATRIX4D: UInt64 = 15
comptime _CRATE_TYPE_QUATD: UInt64 = 16
comptime _CRATE_TYPE_QUATF: UInt64 = 17
comptime _CRATE_TYPE_QUATH: UInt64 = 18
comptime _CRATE_TYPE_VEC2D: UInt64 = 19
comptime _CRATE_TYPE_VEC2F: UInt64 = 20
comptime _CRATE_TYPE_VEC2H: UInt64 = 21
comptime _CRATE_TYPE_VEC2I: UInt64 = 22
comptime _CRATE_TYPE_VEC3D: UInt64 = 23
comptime _CRATE_TYPE_VEC3F: UInt64 = 24
comptime _CRATE_TYPE_VEC3H: UInt64 = 25
comptime _CRATE_TYPE_VEC3I: UInt64 = 26
comptime _CRATE_TYPE_VEC4D: UInt64 = 27
comptime _CRATE_TYPE_VEC4F: UInt64 = 28
comptime _CRATE_TYPE_VEC4H: UInt64 = 29
comptime _CRATE_TYPE_VEC4I: UInt64 = 30
comptime _CRATE_TYPE_TOKEN_LIST_OP: UInt64 = 32
comptime _CRATE_TYPE_PATH_LIST_OP: UInt64 = 34
comptime _CRATE_TYPE_PATH_VECTOR: UInt64 = 40
comptime _CRATE_TYPE_TOKEN_VECTOR: UInt64 = 41

comptime _CRATE_FLAG_COMPRESSED: UInt64 = UInt64(1) << UInt64(61)
comptime _CRATE_FLAG_INLINED: UInt64 = UInt64(1) << UInt64(62)
comptime _CRATE_FLAG_ARRAY: UInt64 = UInt64(1) << UInt64(63)
comptime _CRATE_TYPE_SHIFT: UInt64 = 48
comptime _CRATE_TYPE_MASK: UInt64 = UInt64(0xFF)
comptime _CRATE_PAYLOAD_MASK: UInt64 = (UInt64(1) << UInt64(48)) - UInt64(1)

# Pixar SdfSpecType enum values (`pxr/usd/sdf/types.h`)
comptime _CRATE_SPEC_ATTRIBUTE: UInt32 = 1
comptime _CRATE_SPEC_PRIM: UInt32 = 6
comptime _CRATE_SPEC_PSEUDOROOT: UInt32 = 7
comptime _CRATE_SPEC_RELATIONSHIP: UInt32 = 8
comptime _CRATE_FIELDSET_END: UInt32 = 0xFFFFFFFF

# Legacy pre-v10 spec type values retained for backward-compatible reading
comptime _CRATE_LEGACY_SPEC_ATTRIBUTE: UInt32 = 2
comptime _CRATE_LEGACY_SPEC_RELATIONSHIP: UInt32 = 4
comptime _CRATE_LEGACY_SPEC_PRIM: UInt32 = 5
comptime _CRATE_LEGACY_SPEC_PSEUDOROOT: UInt32 = 6


# ---------------------------------------------------------------------------
# Pixar TfFastCompression LZ4 Chunk Framing + Crate v0.8.0 Integer Coding
# ---------------------------------------------------------------------------

comptime _TF_FAST_CHUNK_MAX: Int = 127 * 1024 * 1024


def tf_fast_compress(raw: List[UInt8]) -> List[UInt8]:
    """Pixar `TfFastCompression::CompressToBuffer` LZ4 framing:
      - Single chunk (`<= 127 MiB`): `[u8(0)][raw LZ4 block]`
      - Multi-chunk (`> 127 MiB`): `[u8(n_chunks)][[i32_le(comp_len)][lz4_chunk]]...`"""
    var n = len(raw)
    if n <= 0:
        return List[UInt8]()
    if n <= _TF_FAST_CHUNK_MAX:
        var lz = lz4_compress(raw)
        var out = List[UInt8](capacity=1 + len(lz))
        out.append(UInt8(0))
        for i in range(len(lz)):
            out.append(lz[i])
        return out^
    var n_chunks = (n + _TF_FAST_CHUNK_MAX - 1) // _TF_FAST_CHUNK_MAX
    var out = List[UInt8](capacity=n + 64)
    out.append(UInt8(n_chunks))
    var off = 0
    while off < n:
        var sz = min(_TF_FAST_CHUNK_MAX, n - off)
        var slice = List[UInt8](capacity=sz)
        for k in range(sz):
            slice.append(raw[off + k])
        var lz = lz4_compress(slice)
        _w_i32(out, Int32(len(lz)))
        for k in range(len(lz)):
            out.append(lz[k])
        off += sz
    return out^


def tf_fast_decompress(comp: List[UInt8], max_out_size: Int) -> Tuple[Bool, List[UInt8]]:
    """Pixar `TfFastCompression::DecompressFromBuffer` decoder supporting both single-chunk (`0`)
    and multi-chunk (`1..127`) LZ4 streams."""
    var n = len(comp)
    if n < 2 or max_out_size <= 0 or max_out_size > (256 << 20):
        return (False, List[UInt8]())
    var num_chunks = Int(comp[0])
    if num_chunks == 0:
        var out = List[UInt8](capacity=max_out_size + 1)
        out.resize(unsafe_uninit_length=max_out_size)
        var used = lz4_decompress_into(
            address_of(comp) + 1, n - 1, address_of(out), max_out_size
        )
        _ = len(comp)
        if used < 0 or used > max_out_size:
            return (False, List[UInt8]())
        out.resize(unsafe_uninit_length=used)
        return (True, out^)
    if num_chunks > 127:
        return (False, List[UInt8]())
    var out = List[UInt8](capacity=min(max_out_size, 65536))
    var cur = 1
    for _ in range(num_chunks):
        if cur + 4 > n:
            return (False, List[UInt8]())
        var csz = Int(_r_i32(comp, cur))
        cur += 4
        if csz <= 0 or cur + csz > n:
            return (False, List[UInt8]())
        var rem = max_out_size - len(out)
        if rem <= 0:
            return (False, List[UInt8]())
        var chunk_cap = min(rem, _TF_FAST_CHUNK_MAX)
        var chunk_buf = List[UInt8](capacity=chunk_cap + 1)
        chunk_buf.resize(unsafe_uninit_length=chunk_cap)
        var used = lz4_decompress_into(
            address_of(comp) + cur, csz, address_of(chunk_buf), chunk_cap
        )
        _ = len(comp)
        if used < 0 or used > chunk_cap:
            return (False, List[UInt8]())
        for k in range(used):
            out.append(chunk_buf[k])
        cur += csz
    if cur != n:
        return (False, List[UInt8]())
    return (True, out^)


def _crate_int_encode_raw_u32(vals: List[UInt32]) -> List[UInt8]:
    """Encode `UInt32` array into Pixar `Usd_IntegerCompression` raw delta + 2-bit code buffer:
      `[Int32 common_delta][ceil(N/4) code bytes (2 bits/elem)][variable delta bytes]`."""
    var n = len(vals)
    if n == 0:
        return List[UInt8]()
    var deltas = List[Int32](capacity=n)
    var freq = Dict[Int32, Int]()
    var prev = UInt32(0)
    var best_delta = Int32(0)
    var best_cnt = 0
    for i in range(n):
        var d = bitcast[DType.int32](vals[i] - prev)
        prev = vals[i]
        deltas.append(d)
        var cnt = freq.get(d, 0) + 1
        freq[d] = cnt
        if cnt > best_cnt:
            best_cnt = cnt
            best_delta = d

    var code_bytes = (n + 3) // 4
    var raw = List[UInt8](capacity=4 + code_bytes + n * 2)
    _w_i32(raw, best_delta)
    for _ in range(code_bytes):
        raw.append(UInt8(0))

    for i in range(n):
        var d = deltas[i]
        var code: UInt8
        if d == best_delta:
            code = UInt8(0)
        elif d >= Int32(-128) and d <= Int32(127):
            code = UInt8(1)
            raw.append(UInt8(Int(d) & 0xFF))
        elif d >= Int32(-32768) and d <= Int32(32767):
            code = UInt8(2)
            var u16 = Int(d) & 0xFFFF
            raw.append(UInt8(u16 & 0xFF))
            raw.append(UInt8((u16 >> 8) & 0xFF))
        else:
            code = UInt8(3)
            _w_i32(raw, d)
        raw[4 + (i >> 2)] |= code << UInt8((i & 3) * 2)
    return raw^


def _crate_int_decode_raw_u32(raw: List[UInt8], count: Int) -> Tuple[Bool, List[UInt32]]:
    var code_bytes = (count + 3) // 4
    if len(raw) < 4 + code_bytes:
        return (False, List[UInt32]())
    var common_delta = _r_i32(raw, 0)
    var vcur = 4 + code_bytes
    var out = List[UInt32](capacity=count)
    var acc = UInt32(0)
    for i in range(count):
        var code = (Int(raw[4 + (i >> 2)]) >> ((i & 3) * 2)) & 3
        var d = common_delta
        if code == 1:
            if vcur + 1 > len(raw):
                return (False, List[UInt32]())
            var b0 = Int(raw[vcur])
            vcur += 1
            d = Int32(b0 - 256 if b0 >= 128 else b0)
        elif code == 2:
            if vcur + 2 > len(raw):
                return (False, List[UInt32]())
            var u16 = Int(raw[vcur]) | (Int(raw[vcur + 1]) << 8)
            vcur += 2
            d = Int32(u16 - 65536 if u16 >= 32768 else u16)
        elif code == 3:
            if vcur + 4 > len(raw):
                return (False, List[UInt32]())
            d = _r_i32(raw, vcur)
            vcur += 4
        acc = acc + bitcast[DType.uint32](d)
        out.append(acc)
    if vcur != len(raw):
        return (False, List[UInt32]())
    return (True, out^)


def crate_encode_int_compression(vals: List[Int]) -> List[UInt8]:
    """Public helper encoding signed `Int32` values into Pixar `Usd_IntegerCompression`
    (`[Int32 common_delta][ceil(N/4) 2-bit codewords][variable delta bytes]`)."""
    var u = List[UInt32](capacity=len(vals))
    for i in range(len(vals)):
        u.append(bitcast[DType.uint32](Int32(vals[i])))
    return _crate_int_encode_raw_u32(u)


def crate_decode_int_compression(raw: List[UInt8], count: Int) -> Tuple[Bool, List[Int]]:
    """Public helper decoding Pixar `Usd_IntegerCompression` delta + 2-bit codewords into `List[Int]`."""
    var dec = _crate_int_decode_raw_u32(raw, count)
    if not dec[0]:
        return (False, List[Int]())
    var out = List[Int](capacity=len(dec[1]))
    for i in range(len(dec[1])):
        out.append(Int(bitcast[DType.int32](dec[1][i])))
    return (True, out^)


def _crate_read_int_array_payload(data: List[UInt8], rep: UInt64) -> Tuple[Bool, List[Int]]:
    """Reads a Crate `Int32[]` attribute payload (`faceVertexCounts`, `faceVertexIndices`),
    decoding Pixar Crate v0.8.0 `Usd_IntegerCompression` (delta + 2-bit codewords wrapped in
    `TfFastCompression`) when `_CRATE_FLAG_COMPRESSED` is set, with uncompressed/raw LZ4 fallback."""
    var off = Int(rep & _CRATE_PAYLOAD_MASK)
    if off < 88 or off + 8 > len(data):
        return (False, List[Int]())
    var count = Int(_r_u64(data, off))
    var cur = off + 8
    if count < 0 or count > (64 << 20):
        return (False, List[Int]())
    if count == 0:
        return (True, List[Int]())

    if (rep & _CRATE_FLAG_COMPRESSED) != 0:
        # 1. Pixar Crate v0.8.0 Usd_IntegerCompression: [u64 comp_len][TfFastCompression(delta+2-bit)]
        var dec_v08 = _crate_read_compressed_u32_v08(data, cur, len(data), count)
        if dec_v08[0] and len(dec_v08[1]) == count:
            var out = List[Int](capacity=count)
            for i in range(count):
                out.append(Int(bitcast[DType.int32](dec_v08[1][i])))
            return (True, out^)
        # 2. Fallback: raw TfFastCompression / legacy LZ4 over plain Int32 bytes
        var raw_res = _crate_read_section_payload(data, rep, 4)
        if raw_res[0] and raw_res[1] == count and len(raw_res[2]) >= count * 4:
            var out = List[Int](capacity=count)
            for k in range(count):
                out.append(Int(_r_i32(raw_res[2], k * 4)))
            return (True, out^)
        return (False, List[Int]())

    # Uncompressed Int32 array
    if cur + count * 4 > len(data):
        return (False, List[Int]())
    var out = List[Int](capacity=count)
    for k in range(count):
        out.append(Int(_r_i32(data, cur + k * 4)))
    return (True, out^)


def _crate_write_compressed_u32(mut dst: List[UInt8], vals: List[UInt32]):
    """Writes Pixar Crate v0.8.0 compressed integer stream: `[u64 comp_len][TfFastCompression(int_coded)]`."""
    if len(vals) == 0:
        _w_u64(dst, UInt64(0))
        return
    var raw = _crate_int_encode_raw_u32(vals)
    var tf = tf_fast_compress(raw)
    _w_u64(dst, UInt64(len(tf)))
    for i in range(len(tf)):
        dst.append(tf[i])


def _crate_read_compressed_u32_v08(
    data: List[UInt8], cur: Int, end: Int, count: Int
) -> Tuple[Bool, List[UInt32], Int]:
    """Decode Pixar Crate v0.8.0 `[u64 comp_len][TfFastCompression(int_coded)]` stream."""
    if count < 0 or cur < 88 or cur + 8 > end or end > len(data):
        return (False, List[UInt32](), cur)
    var comp_len = Int(_r_u64(data, cur))
    var p = cur + 8
    if count == 0:
        if comp_len == 0:
            return (True, List[UInt32](), p)
        return (False, List[UInt32](), cur)
    if comp_len <= 1 or p + comp_len > end or count > (32 << 20):
        return (False, List[UInt32](), cur)
    var cbuf = List[UInt8](capacity=comp_len)
    for i in range(comp_len):
        cbuf.append(data[p + i])
    var max_raw = 4 + (count + 3) // 4 + count * 4
    var dec = tf_fast_decompress(cbuf, max_raw)
    if not dec[0]:
        return (False, List[UInt32](), cur)
    var vals = _crate_int_decode_raw_u32(dec[1], count)
    if not vals[0]:
        return (False, List[UInt32](), cur)
    return (True, vals[1].copy(), p + comp_len)


def _crate_read_compressed_u32(
    data: List[UInt8], cur: Int, end: Int, count: Int
) -> Tuple[Bool, List[UInt32], Int]:
    """Decode a Crate v0.8.0 compressed `UInt32` stream (Pixar `TfFastCompression` primary,
    with legacy 2-u64 `[raw_len][comp_len]` fallback); returns `(ok, values, next_cur)`."""
    var v08 = _crate_read_compressed_u32_v08(data, cur, end, count)
    if v08[0]:
        return v08^
    if count < 0 or cur < 88 or cur + 16 > end or end > len(data):
        return (False, List[UInt32](), cur)
    var raw_len = Int(_r_u64(data, cur))
    var comp_len = Int(_r_u64(data, cur + 8))
    var p = cur + 16
    if count == 0:
        if raw_len == 0 and comp_len == 0:
            return (True, List[UInt32](), p)
        return (False, List[UInt32](), cur)
    if raw_len <= 0 or comp_len <= 0 or comp_len > raw_len or p + comp_len > end or raw_len > (128 << 20):
        return (False, List[UInt32](), cur)
    var raw: List[UInt8]
    if comp_len == raw_len:
        raw = List[UInt8](capacity=raw_len)
        for i in range(raw_len):
            raw.append(data[p + i])
    else:
        var cbuf = List[UInt8](capacity=comp_len)
        for i in range(comp_len):
            cbuf.append(data[p + i])
        raw = lz4_decompress(cbuf, raw_len)
        if len(raw) != raw_len:
            return (False, List[UInt32](), cur)
    var vals = _crate_int_decode_raw_u32(raw, count)
    if not vals[0]:
        return (False, List[UInt32](), cur)
    return (True, vals[1].copy(), p + comp_len)


def _crate_write_lz4_u64s(mut dst: List[UInt8], vals: List[UInt64]):
    """Writes Pixar Crate v0.8.0 `TfFastCompression`-framed `ValueRep` `UInt64` array."""
    if len(vals) == 0:
        _w_u64(dst, UInt64(0))
        return
    var raw = List[UInt8](capacity=len(vals) * 8)
    for i in range(len(vals)):
        _w_u64(raw, vals[i])
    var tf = tf_fast_compress(raw)
    _w_u64(dst, UInt64(len(tf)))
    for i in range(len(tf)):
        dst.append(tf[i])


def _crate_read_lz4_u64s(
    data: List[UInt8], cur: Int, end: Int, count: Int
) -> Tuple[Bool, List[UInt64], Int]:
    """Reads Crate v0.8.0 `TfFastCompression`-framed `UInt64` array (with legacy 2-u64 fallback)."""
    if count < 0 or cur < 88 or cur + 8 > end or end > len(data):
        return (False, List[UInt64](), cur)
    if count == 0:
        if _r_u64(data, cur) == UInt64(0):
            return (True, List[UInt64](), cur + 8)
        return (False, List[UInt64](), cur)
    var expected = count * 8
    if expected <= 0 or expected > (128 << 20):
        return (False, List[UInt64](), cur)
    # Try Pixar v0.8.0 `[u64 comp_len][TfFastCompression payload]` first
    var comp_len_v08 = Int(_r_u64(data, cur))
    var p08 = cur + 8
    if comp_len_v08 > 1 and p08 + comp_len_v08 <= end:
        var cbuf = List[UInt8](capacity=comp_len_v08)
        for i in range(comp_len_v08):
            cbuf.append(data[p08 + i])
        var dec = tf_fast_decompress(cbuf, expected)
        if dec[0] and len(dec[1]) == expected:
            var out = List[UInt64](capacity=count)
            for i in range(count):
                out.append(_r_u64(dec[1], i * 8))
            return (True, out^, p08 + comp_len_v08)
    # Legacy `[u64 raw_len][u64 comp_len][raw/lz4]` fallback
    if cur + 16 > end:
        return (False, List[UInt64](), cur)
    var raw_len = Int(_r_u64(data, cur))
    var comp_len = Int(_r_u64(data, cur + 8))
    var p = cur + 16
    if raw_len != expected or comp_len < 0 or comp_len > raw_len or p + comp_len > end:
        return (False, List[UInt64](), cur)
    var raw: List[UInt8]
    if comp_len == raw_len:
        raw = List[UInt8](capacity=raw_len)
        for i in range(raw_len):
            raw.append(data[p + i])
    else:
        var cbuf = List[UInt8](capacity=comp_len)
        for i in range(comp_len):
            cbuf.append(data[p + i])
        raw = lz4_decompress(cbuf, raw_len)
        if len(raw) != raw_len:
            return (False, List[UInt64](), cur)
    var out = List[UInt64](capacity=count)
    for i in range(count):
        out.append(_r_u64(raw, i * 8))
    return (True, out^, p + comp_len)


@always_inline
def _crate_make_rep(type_id: UInt64, payload: UInt64, is_array: Bool = False, is_inlined: Bool = False, is_compressed: Bool = False) -> UInt64:
    var rep = (payload & _CRATE_PAYLOAD_MASK) | ((type_id & UInt64(0xFF)) << UInt64(48))
    if is_array:
        rep |= _CRATE_FLAG_ARRAY
    if is_inlined:
        rep |= _CRATE_FLAG_INLINED
    if is_compressed:
        rep |= _CRATE_FLAG_COMPRESSED
    return rep


@fieldwise_init
struct _CratePathRec(Copyable, ImplicitlyCopyable, Movable):
    var path_idx: UInt32
    var parent_idx: Int32
    var elem_tok: UInt32
    var is_prim: UInt8


@fieldwise_init
struct _CrateSpecRec(Copyable, ImplicitlyCopyable, Movable):
    var path_idx: UInt32
    var fieldset_idx: UInt32
    var spec_type: UInt32


struct _CrateWriter(Movable):
    """Builds standard 6-section Pixar Crate binary tables (`TOKENS`, `STRINGS`, `FIELDS`, `FIELDSETS`, `PATHS`, `SPECS`)."""
    var data: List[UInt8]
    var tokens: List[String]
    var tok_map: Dict[String, UInt32]
    var strings: List[UInt32]
    var field_names: List[UInt32]
    var field_reps: List[UInt64]
    var fieldsets: List[UInt32]
    var paths: List[_CratePathRec]
    var specs: List[_CrateSpecRec]

    def __init__(out self):
        self.data = List[UInt8]()
        # Reserve 88-byte Pixar Crate bootstrap header
        for _ in range(88):
            self.data.append(UInt8(0))
        self.tokens = List[String]()
        self.tok_map = Dict[String, UInt32]()
        # Reserve token 0 as empty string ("") per Pixar Crate PATHS convention so
        # non-root prims have positive elementTokenIndex and properties have negative index.
        self.tokens.append(String())
        self.tok_map[String()] = UInt32(0)
        self.strings = List[UInt32]()
        self.field_names = List[UInt32]()
        self.field_reps = List[UInt64]()
        self.fieldsets = List[UInt32]()
        self.paths = List[_CratePathRec]()
        self.specs = List[_CrateSpecRec]()

    def intern_token(mut self, s: String) -> UInt32:
        var hit = self.tok_map.get(s)
        if hit:
            return hit.value()
        var idx = UInt32(len(self.tokens))
        self.tokens.append(s)
        self.tok_map[s] = idx
        return idx

    def intern_string(mut self, s: String) -> UInt32:
        var tid = self.intern_token(s)
        var sidx = UInt32(len(self.strings))
        self.strings.append(tid)
        return sidx

    def add_path(mut self, parent_idx: Int, name: String, is_prim: Bool) -> UInt32:
        var pid = UInt32(len(self.paths))
        var tok = self.intern_token(name)
        self.paths.append(_CratePathRec(pid, Int32(parent_idx), tok, UInt8(1) if is_prim else UInt8(0)))
        return pid

    def add_field(mut self, name: String, rep: UInt64) -> UInt32:
        var fid = UInt32(len(self.field_names))
        self.field_names.append(self.intern_token(name))
        self.field_reps.append(rep)
        return fid

    def add_fieldset(mut self, fids: List[UInt32]) -> UInt32:
        var fs_idx = UInt32(len(self.fieldsets))
        for i in range(len(fids)):
            self.fieldsets.append(fids[i])
        self.fieldsets.append(_CRATE_FIELDSET_END)
        return fs_idx

    def add_spec(mut self, path_idx: UInt32, fieldset_idx: UInt32, spec_type: UInt32):
        self.specs.append(_CrateSpecRec(path_idx, fieldset_idx, spec_type))

    def write_array_block(mut self, count: Int, raw: List[UInt8], type_id: UInt64) -> UInt64:
        """Writes an out-of-line Crate v0.8.0 array block (`[u64 count][u64 comp_len][TfFastCompression]`)."""
        var off = len(self.data)
        _w_u64(self.data, UInt64(count))
        var compressed = False
        if len(raw) >= 64:
            var tf = tf_fast_compress(raw)
            if len(tf) > 0 and len(tf) < len(raw):
                _w_u64(self.data, UInt64(len(tf)))
                for i in range(len(tf)):
                    self.data.append(tf[i])
                compressed = True
        if not compressed:
            for i in range(len(raw)):
                self.data.append(raw[i])
        return _crate_make_rep(type_id, UInt64(off), is_array=True, is_inlined=False, is_compressed=compressed)

    def write_vec3f(mut self, v: Vec3) -> UInt64:
        var off = len(self.data)
        _w_f32(self.data, v.x); _w_f32(self.data, v.y); _w_f32(self.data, v.z)
        return _crate_make_rep(_CRATE_TYPE_VEC3F, UInt64(off), is_array=False, is_inlined=False)

    def write_f32_inline(self, v: Float32) -> UInt64:
        return _crate_make_rep(_CRATE_TYPE_FLOAT, UInt64(bitcast[DType.uint32](v)), is_array=False, is_inlined=True)

    def write_token_inline(mut self, s: String) -> UInt64:
        return _crate_make_rep(_CRATE_TYPE_TOKEN, UInt64(self.intern_token(s)), is_array=False, is_inlined=True)

    def write_asset_path_inline(mut self, s: String) -> UInt64:
        return _crate_make_rep(_CRATE_TYPE_ASSET_PATH, UInt64(self.intern_token(s)), is_array=False, is_inlined=True)

    def write_path_list_op(mut self, path_indices: List[UInt32], explicit: Bool = True) -> UInt64:
        """Writes an OpenUSD Crate `SdfPathListOp` block (`type=34`) with explicit or prepended `PathVector` (#071)."""
        var off = len(self.data)
        # Header bitmask: bit 0=isExplicit, bit 1=hasExplicitItems, bit 5=hasPrependedItems
        var hdr: UInt8 = (UInt8(0x01) | UInt8(0x02)) if explicit else UInt8(0x20)
        self.data.append(hdr)
        _w_u64(self.data, UInt64(len(path_indices)))
        for i in range(len(path_indices)):
            _w_u32(self.data, path_indices[i])
        return _crate_make_rep(_CRATE_TYPE_PATH_LIST_OP, UInt64(off), is_array=False, is_inlined=False)

    def write_matrix4d(mut self, m: Mat4) -> UInt64:
        """Writes a single OpenUSD `GfMatrix4d` (`128 B`, 16 little-endian `Float64`) (#071)."""
        var off = len(self.data)
        for i in range(16):
            _w_u64(self.data, bitcast[DType.uint64](Float64(m.values[i])))
        return _crate_make_rep(_CRATE_TYPE_MATRIX4D, UInt64(off), is_array=False, is_inlined=False)

    def finish(mut self) -> List[UInt8]:
        var sec_names = List[String]()
        var sec_starts = List[Int]()
        var sec_sizes = List[Int]()

        # 1. TOKENS section (`TfFastCompression`-framed null-terminated UTF-8 token buffer)
        var tok_raw = List[UInt8]()
        for i in range(len(self.tokens)):
            var b = self.tokens[i].as_bytes()
            for k in range(len(b)):
                tok_raw.append(b[k])
            tok_raw.append(UInt8(0))
        var tok_start = len(self.data)
        _w_u64(self.data, UInt64(len(self.tokens)))
        _w_u64(self.data, UInt64(len(tok_raw)))
        var tok_tf = tf_fast_compress(tok_raw)
        _w_u64(self.data, UInt64(len(tok_tf)))
        for i in range(len(tok_tf)):
            self.data.append(tok_tf[i])
        sec_names.append("TOKENS"); sec_starts.append(tok_start); sec_sizes.append(len(self.data) - tok_start)

        # 2. STRINGS section
        var str_start = len(self.data)
        _w_u64(self.data, UInt64(len(self.strings)))
        for i in range(len(self.strings)):
            _w_u32(self.data, self.strings[i])
        sec_names.append("STRINGS"); sec_starts.append(str_start); sec_sizes.append(len(self.data) - str_start)

        # 3. FIELDS section (OpenUSD Crate v0.8.0 compressed integer token indices + TfFastCompression ValueReps)
        var fld_start = len(self.data)
        _w_u64(self.data, UInt64(len(self.field_names)))
        _crate_write_compressed_u32(self.data, self.field_names)
        _crate_write_lz4_u64s(self.data, self.field_reps)
        sec_names.append("FIELDS"); sec_starts.append(fld_start); sec_sizes.append(len(self.data) - fld_start)

        # 4. FIELDSETS section (OpenUSD Crate v0.8.0 compressed integer field index stream)
        var fs_start = len(self.data)
        _w_u64(self.data, UInt64(len(self.fieldsets)))
        _crate_write_compressed_u32(self.data, self.fieldsets)
        sec_names.append("FIELDSETS"); sec_starts.append(fs_start); sec_sizes.append(len(self.data) - fs_start)

        # 5. PATHS section (Pixar Crate v0.8.0 DFS `jumps` tree: num_paths, num_encoded, pathIndexes, elementTokenIndexes, jumps)
        var p_start = len(self.data)
        var n_paths = len(self.paths)
        var children = List[List[Int]](capacity=n_paths)
        for _ in range(n_paths):
            children.append(List[Int]())
        var roots = List[Int]()
        for i in range(n_paths):
            var par = Int(self.paths[i].parent_idx)
            if par >= 0 and par < n_paths and par != i:
                children[par].append(i)
            else:
                roots.append(i)

        # Iterative DFS pre-order emission computing exact Pixar `jumps` values:
        #   jump > 0 : has both child (at i+1) and right sibling (at i+jump)
        #   jump == 0: has only child (at i+1), no right sibling
        #   jump == -1: has only right sibling (at i+1), no child
        #   jump == -2: leaf with no right sibling
        var p_ids = List[UInt32](capacity=n_paths)
        var p_elems = List[UInt32](capacity=n_paths)
        var p_jumps = List[UInt32](capacity=n_paths)
        # Compute subtree sizes iteratively (reverse topological order)
        var order = List[Int](capacity=n_paths)
        var dfs_stk = List[Int]()
        for ri in range(len(roots) - 1, -1, -1):
            dfs_stk.append(roots[ri])
        var has_sib = List[Bool](length=n_paths, fill=False)
        for ri in range(len(roots) - 1):
            has_sib[roots[ri]] = True
        for i in range(n_paths):
            var nc = len(children[i])
            for ci in range(nc - 1):
                has_sib[children[i][ci]] = True
        while len(dfs_stk) > 0:
            var u = dfs_stk.pop()
            order.append(u)
            var nc = len(children[u])
            for ci in range(nc - 1, -1, -1):
                dfs_stk.append(children[u][ci])
        var sub_sz = List[Int](length=n_paths, fill=1)
        for oi in range(len(order) - 1, -1, -1):
            var u = order[oi]
            var s = 1
            for ci in range(len(children[u])):
                s += sub_sz[children[u][ci]]
            sub_sz[u] = s
        for oi in range(len(order)):
            var u = order[oi]
            ref pr = self.paths[u]
            p_ids.append(pr.path_idx)
            var signed_tok: Int32
            if pr.parent_idx < 0 and pr.elem_tok == UInt32(0):
                signed_tok = Int32(0)
            elif pr.is_prim != 0:
                signed_tok = Int32(pr.elem_tok)
            else:
                signed_tok = -Int32(pr.elem_tok)
            p_elems.append(bitcast[DType.uint32](signed_tok))
            var hc = len(children[u]) > 0
            var hs = has_sib[u]
            var jmp: Int32
            if hc and hs:
                jmp = Int32(sub_sz[u])
            elif hc and not hs:
                jmp = Int32(0)
            elif not hc and hs:
                jmp = Int32(-1)
            else:
                jmp = Int32(-2)
            p_jumps.append(bitcast[DType.uint32](jmp))
        var n_encoded = len(order)
        _w_u64(self.data, UInt64(n_paths))
        _w_u64(self.data, UInt64(n_encoded))
        _crate_write_compressed_u32(self.data, p_ids)
        _crate_write_compressed_u32(self.data, p_elems)
        _crate_write_compressed_u32(self.data, p_jumps)
        sec_names.append("PATHS"); sec_starts.append(p_start); sec_sizes.append(len(self.data) - p_start)

        # 6. SPECS section (OpenUSD Crate v0.8.0 compressed integer path/fieldset/specType streams)
        var sp_start = len(self.data)
        var n_specs = len(self.specs)
        var s_pids = List[UInt32](capacity=n_specs)
        var s_fsids = List[UInt32](capacity=n_specs)
        var s_types = List[UInt32](capacity=n_specs)
        for i in range(n_specs):
            ref sr = self.specs[i]
            s_pids.append(sr.path_idx)
            s_fsids.append(sr.fieldset_idx)
            s_types.append(sr.spec_type)
        _w_u64(self.data, UInt64(n_specs))
        _crate_write_compressed_u32(self.data, s_pids)
        _crate_write_compressed_u32(self.data, s_fsids)
        _crate_write_compressed_u32(self.data, s_types)
        sec_names.append("SPECS"); sec_starts.append(sp_start); sec_sizes.append(len(self.data) - sp_start)

        # Write Table of Contents at `toc_off`
        var toc_off = len(self.data)
        _w_u64(self.data, UInt64(len(sec_names)))
        for i in range(len(sec_names)):
            var nm = sec_names[i].as_bytes()
            for k in range(16):
                self.data.append(nm[k] if k < len(nm) else UInt8(0))
            _w_u64(self.data, UInt64(sec_starts[i]))
            _w_u64(self.data, UInt64(sec_sizes[i]))

        # Patch 88-byte Pixar Crate bootstrap header at offset 0
        var magic = String("PXR-USDC").as_bytes()
        for k in range(8):
            self.data[k] = magic[k]
        self.data[8] = UInt8(0); self.data[9] = UInt8(8); self.data[10] = UInt8(0)
        for k in range(8):
            self.data[16 + k] = UInt8((UInt64(toc_off) >> UInt64(k * 8)) & UInt64(0xFF))
        return self.data.copy()


def _crate_read_section_payload(data: List[UInt8], rep: UInt64, elem_bytes: Int) -> Tuple[Bool, Int, List[UInt8]]:
    """Reads an out-of-line Crate v0.8.0 array block (`TfFastCompression` when `_CRATE_FLAG_COMPRESSED`
    is set, with legacy `[raw_len][comp_len][raw_lz4]` fallback)."""
    var off = Int(rep & _CRATE_PAYLOAD_MASK)
    if off < 88 or off + 8 > len(data):
        return (False, 0, List[UInt8]())
    var count = Int(_r_u64(data, off))
    var cur = off + 8
    var expected = count * elem_bytes
    if count < 0 or expected < 0 or expected > (256 << 20):
        return (False, 0, List[UInt8]())
    if (rep & _CRATE_FLAG_COMPRESSED) != 0:
        if expected == 0:
            return (True, 0, List[UInt8]())
        # Try Pixar Crate v0.8.0 `[u64 comp_len][TfFastCompression payload]` first
        if cur + 8 <= len(data):
            var comp_len_v08 = Int(_r_u64(data, cur))
            var p08 = cur + 8
            if comp_len_v08 > 1 and p08 + comp_len_v08 <= len(data):
                var cbuf = List[UInt8](capacity=comp_len_v08)
                for i in range(comp_len_v08):
                    cbuf.append(data[p08 + i])
                var dec = tf_fast_decompress(cbuf, expected)
                if dec[0] and len(dec[1]) >= expected:
                    return (True, count, dec[1].copy())
        # Legacy `[u64 raw_len][u64 comp_len][raw_lz4]` fallback
        if cur + 16 > len(data):
            return (False, 0, List[UInt8]())
        var raw_len = Int(_r_u64(data, cur))
        var comp_len = Int(_r_u64(data, cur + 8))
        cur += 16
        if raw_len < expected or comp_len <= 0 or cur + comp_len > len(data):
            return (False, 0, List[UInt8]())
        var cbuf = List[UInt8](capacity=comp_len)
        for i in range(comp_len):
            cbuf.append(data[cur + i])
        var raw = lz4_decompress(cbuf, raw_len)
        if len(raw) != raw_len:
            return (False, 0, List[UInt8]())
        return (True, count, raw^)
    if cur + expected > len(data):
        return (False, 0, List[UInt8]())
    var out = List[UInt8](capacity=expected)
    for i in range(expected):
        out.append(data[cur + i])
    return (True, count, out^)


def export_usdc(
    model: NativeModel,
    cameras: List[UsdCamera] = List[UsdCamera](),
    materials: List[FlmatAsset] = List[FlmatAsset](),
    skeletons: List[UsdSkeletonData] = List[UsdSkeletonData](),
) -> List[UInt8]:
    """Export to real binary Pixar Crate `.usdc` (`PXR-USDC` v0.8.0) with 6 binary Crate tables:
    `TOKENS` (`TfFastCompression`), `STRINGS`, `FIELDS`, `FIELDSETS`, `PATHS` (`jumps` tree), and `SPECS`."""
    var cw = _CrateWriter()
    var root_p = cw.add_path(-1, "", True)
    var root_fids = List[UInt32]()
    root_fids.append(cw.add_field("upAxis", cw.write_token_inline("Y")))
    root_fids.append(cw.add_field("metersPerUnit", cw.write_f32_inline(Float32(1.0))))
    cw.add_spec(root_p, cw.add_fieldset(root_fids), _CRATE_SPEC_PSEUDOROOT)

    var world_p = cw.add_path(Int(root_p), "World", True)
    var wf = List[UInt32]()
    wf.append(cw.add_field("typeName", cw.write_token_inline("Xform")))
    cw.add_spec(world_p, cw.add_fieldset(wf), _CRATE_SPEC_PRIM)

    # Pre-create Material prim paths so Mesh `material:binding` can emit real SdfPathListOp `targetPaths` (#071).
    var mat_name_to_pid = Dict[String, UInt32]()
    var mat_pids = List[UInt32](capacity=len(materials))
    for mati in range(len(materials)):
        ref mat = materials[mati]
        var mat_name = mat.name if mat.name.byte_length() > 0 else ("Material_" + String(mati))
        var mat_p = cw.add_path(Int(world_p), mat_name, True)
        mat_pids.append(mat_p)
        mat_name_to_pid[mat_name] = mat_p

    for mi in range(len(model.meshes)):
        ref m = model.meshes[mi]
        var mname = m.name if m.name.byte_length() > 0 else ("Mesh_" + String(mi))
        var mp = cw.add_path(Int(world_p), mname, True)
        var mf = List[UInt32]()
        mf.append(cw.add_field("typeName", cw.write_token_inline("Mesh")))
        cw.add_spec(mp, cw.add_fieldset(mf), _CRATE_SPEC_PRIM)

        # points (Vec3f[])
        var nv = m.vertex_count()
        var pbuf = List[UInt8](capacity=nv * 12)
        for v in range(nv):
            _w_f32(pbuf, m.positions[v * 3]); _w_f32(pbuf, m.positions[v * 3 + 1]); _w_f32(pbuf, m.positions[v * 3 + 2])
        var ap_pts = cw.add_path(Int(mp), "points", False)
        var f_pts = List[UInt32]()
        f_pts.append(cw.add_field("default", cw.write_array_block(nv, pbuf, _CRATE_TYPE_VEC3F)))
        cw.add_spec(ap_pts, cw.add_fieldset(f_pts), _CRATE_SPEC_ATTRIBUTE)

        # faceVertexCounts & faceVertexIndices (Int32[] with Pixar Usd_IntegerCompression)
        var nt = len(m.indices) // 3
        var fvc_u32 = List[UInt32](capacity=nt)
        for _ in range(nt):
            fvc_u32.append(UInt32(3))
        var fvc_off = len(cw.data)
        _w_u64(cw.data, UInt64(nt))
        var fvc_rep: UInt64
        if nt >= 16:
            _crate_write_compressed_u32(cw.data, fvc_u32)
            fvc_rep = (
                (UInt64(_CRATE_TYPE_INT) << _CRATE_TYPE_SHIFT)
                | _CRATE_FLAG_ARRAY
                | _CRATE_FLAG_COMPRESSED
                | UInt64(fvc_off)
            )
        else:
            for k in range(nt):
                _w_u32(cw.data, fvc_u32[k])
            fvc_rep = (UInt64(_CRATE_TYPE_INT) << _CRATE_TYPE_SHIFT) | _CRATE_FLAG_ARRAY | UInt64(fvc_off)
        var ap_fvc = cw.add_path(Int(mp), "faceVertexCounts", False)
        var f_fvc = List[UInt32]()
        f_fvc.append(cw.add_field("default", fvc_rep))
        cw.add_spec(ap_fvc, cw.add_fieldset(f_fvc), _CRATE_SPEC_ATTRIBUTE)

        var n_idx = len(m.indices)
        var fvi_u32 = List[UInt32](capacity=n_idx)
        for k in range(n_idx):
            fvi_u32.append(UInt32(m.indices[k]))
        var fvi_off = len(cw.data)
        _w_u64(cw.data, UInt64(n_idx))
        var fvi_rep: UInt64
        if n_idx >= 16:
            _crate_write_compressed_u32(cw.data, fvi_u32)
            fvi_rep = (
                (UInt64(_CRATE_TYPE_INT) << _CRATE_TYPE_SHIFT)
                | _CRATE_FLAG_ARRAY
                | _CRATE_FLAG_COMPRESSED
                | UInt64(fvi_off)
            )
        else:
            for k in range(n_idx):
                _w_u32(cw.data, fvi_u32[k])
            fvi_rep = (UInt64(_CRATE_TYPE_INT) << _CRATE_TYPE_SHIFT) | _CRATE_FLAG_ARRAY | UInt64(fvi_off)
        var ap_fvi = cw.add_path(Int(mp), "faceVertexIndices", False)
        var f_fvi = List[UInt32]()
        f_fvi.append(cw.add_field("default", fvi_rep))
        cw.add_spec(ap_fvi, cw.add_fieldset(f_fvi), _CRATE_SPEC_ATTRIBUTE)

        if len(m.normals) >= nv * 3 and nv > 0:
            var nbuf = List[UInt8](capacity=nv * 12)
            for v in range(nv):
                _w_f32(nbuf, m.normals[v * 3]); _w_f32(nbuf, m.normals[v * 3 + 1]); _w_f32(nbuf, m.normals[v * 3 + 2])
            var ap_n = cw.add_path(Int(mp), "normals", False)
            var f_n = List[UInt32]()
            f_n.append(cw.add_field("default", cw.write_array_block(nv, nbuf, _CRATE_TYPE_VEC3F)))
            cw.add_spec(ap_n, cw.add_fieldset(f_n), _CRATE_SPEC_ATTRIBUTE)

        if len(m.texcoords) >= nv * 2 and nv > 0:
            var uvbuf = List[UInt8](capacity=nv * 8)
            for v in range(nv):
                _w_f32(uvbuf, m.texcoords[v * 2]); _w_f32(uvbuf, m.texcoords[v * 2 + 1])
            var ap_uv = cw.add_path(Int(mp), "primvars:st", False)
            var f_uv = List[UInt32]()
            f_uv.append(cw.add_field("default", cw.write_array_block(nv, uvbuf, _CRATE_TYPE_VEC2F)))
            cw.add_spec(ap_uv, cw.add_fieldset(f_uv), _CRATE_SPEC_ATTRIBUTE)

        if m.material_name.byte_length() > 0:
            var ap_mb = cw.add_path(Int(mp), "material:binding", False)
            var f_mb = List[UInt32]()
            var mp_hit = mat_name_to_pid.get(m.material_name)
            if mp_hit:
                var targets = List[UInt32](capacity=1)
                targets.append(mp_hit.value())
                f_mb.append(cw.add_field("targetPaths", cw.write_path_list_op(targets, explicit=True)))
            else:
                f_mb.append(cw.add_field("default", cw.write_token_inline("/World/" + m.material_name)))
            cw.add_spec(ap_mb, cw.add_fieldset(f_mb), _CRATE_SPEC_RELATIONSHIP)

    for mati in range(len(materials)):
        ref mat = materials[mati]
        var mat_p = mat_pids[mati]
        var mat_f = List[UInt32]()
        mat_f.append(cw.add_field("typeName", cw.write_token_inline("Material")))
        cw.add_spec(mat_p, cw.add_fieldset(mat_f), _CRATE_SPEC_PRIM)

        # UsdShadeShader child: PreviewSurface (`info:id = "UsdPreviewSurface"`)
        var ps_p = cw.add_path(Int(mat_p), "PreviewSurface", True)
        var ps_f = List[UInt32]()
        ps_f.append(cw.add_field("typeName", cw.write_token_inline("Shader")))
        cw.add_spec(ps_p, cw.add_fieldset(ps_f), _CRATE_SPEC_PRIM)

        var ap_id = cw.add_path(Int(ps_p), "info:id", False)
        var f_id = List[UInt32](); f_id.append(cw.add_field("default", cw.write_token_inline("UsdPreviewSurface")))
        cw.add_spec(ap_id, cw.add_fieldset(f_id), _CRATE_SPEC_ATTRIBUTE)

        var ps_out_surf = cw.add_path(Int(ps_p), "outputs:surface", False)
        var mat_out_surf = cw.add_path(Int(mat_p), "outputs:surface", False)
        var f_mos = List[UInt32]()
        var surf_conns = List[UInt32](capacity=1)
        surf_conns.append(ps_out_surf)
        f_mos.append(cw.add_field("connectionPaths", cw.write_path_list_op(surf_conns, explicit=True)))
        cw.add_spec(mat_out_surf, cw.add_fieldset(f_mos), _CRATE_SPEC_ATTRIBUTE)

        # UsdShadeShader children: UsdUVTexture samplers wired via real `.connect` `connectionPaths` (#071)
        var tex_names = List[String]()
        var tex_paths = List[String]()
        var tex_spaces = List[String]()
        var tex_inputs = List[String]()
        if mat.albedo_tex.rel_path.byte_length() > 0:
            tex_names.append("AlbedoTex"); tex_paths.append(mat.albedo_tex.rel_path); tex_spaces.append("sRGB"); tex_inputs.append("inputs:diffuseColor")
        if mat.normal_tex.rel_path.byte_length() > 0:
            tex_names.append("NormalTex"); tex_paths.append(mat.normal_tex.rel_path); tex_spaces.append("raw"); tex_inputs.append("inputs:normal")
        if mat.orm_tex.rel_path.byte_length() > 0:
            tex_names.append("OrmTex"); tex_paths.append(mat.orm_tex.rel_path); tex_spaces.append("raw"); tex_inputs.append("inputs:roughness")
        if mat.emissive_tex.rel_path.byte_length() > 0:
            tex_names.append("EmissiveTex"); tex_paths.append(mat.emissive_tex.rel_path); tex_spaces.append("sRGB"); tex_inputs.append("inputs:emissiveColor")
        var input_conn_pid = Dict[String, UInt32]()
        for ti in range(len(tex_names)):
            var tp = cw.add_path(Int(mat_p), tex_names[ti], True)
            var tf = List[UInt32]()
            tf.append(cw.add_field("typeName", cw.write_token_inline("Shader")))
            cw.add_spec(tp, cw.add_fieldset(tf), _CRATE_SPEC_PRIM)
            var ap_tid = cw.add_path(Int(tp), "info:id", False)
            var f_tid = List[UInt32](); f_tid.append(cw.add_field("default", cw.write_token_inline("UsdUVTexture")))
            cw.add_spec(ap_tid, cw.add_fieldset(f_tid), _CRATE_SPEC_ATTRIBUTE)
            var ap_file = cw.add_path(Int(tp), "inputs:file", False)
            var f_file = List[UInt32](); f_file.append(cw.add_field("default", cw.write_asset_path_inline(tex_paths[ti])))
            cw.add_spec(ap_file, cw.add_fieldset(f_file), _CRATE_SPEC_ATTRIBUTE)
            var ap_cs = cw.add_path(Int(tp), "inputs:sourceColorSpace", False)
            var f_cs = List[UInt32](); f_cs.append(cw.add_field("default", cw.write_token_inline(tex_spaces[ti])))
            cw.add_spec(ap_cs, cw.add_fieldset(f_cs), _CRATE_SPEC_ATTRIBUTE)
            var ap_rgb = cw.add_path(Int(tp), "outputs:rgb", False)
            input_conn_pid[tex_inputs[ti]] = ap_rgb

        var ap_dc = cw.add_path(Int(ps_p), "inputs:diffuseColor", False)
        var f_dc = List[UInt32](); f_dc.append(cw.add_field("default", cw.write_vec3f(mat.base_color)))
        var dc_c = input_conn_pid.get("inputs:diffuseColor")
        if dc_c:
            var cl = List[UInt32](capacity=1); cl.append(dc_c.value())
            f_dc.append(cw.add_field("connectionPaths", cw.write_path_list_op(cl, explicit=True)))
        cw.add_spec(ap_dc, cw.add_fieldset(f_dc), _CRATE_SPEC_ATTRIBUTE)

        var ap_rg = cw.add_path(Int(ps_p), "inputs:roughness", False)
        var f_rg = List[UInt32](); f_rg.append(cw.add_field("default", cw.write_f32_inline(mat.roughness)))
        var rg_c = input_conn_pid.get("inputs:roughness")
        if rg_c:
            var cl = List[UInt32](capacity=1); cl.append(rg_c.value())
            f_rg.append(cw.add_field("connectionPaths", cw.write_path_list_op(cl, explicit=True)))
        cw.add_spec(ap_rg, cw.add_fieldset(f_rg), _CRATE_SPEC_ATTRIBUTE)

        var ap_mt = cw.add_path(Int(ps_p), "inputs:metallic", False)
        var f_mt = List[UInt32](); f_mt.append(cw.add_field("default", cw.write_f32_inline(mat.metallic)))
        cw.add_spec(ap_mt, cw.add_fieldset(f_mt), _CRATE_SPEC_ATTRIBUTE)

        var ap_op = cw.add_path(Int(ps_p), "inputs:opacity", False)
        var f_op = List[UInt32](); f_op.append(cw.add_field("default", cw.write_f32_inline(mat.opacity)))
        cw.add_spec(ap_op, cw.add_fieldset(f_op), _CRATE_SPEC_ATTRIBUTE)

        var ap_em = cw.add_path(Int(ps_p), "inputs:emissiveColor", False)
        var f_em = List[UInt32](); f_em.append(cw.add_field("default", cw.write_vec3f(mat.emissive)))
        var em_c = input_conn_pid.get("inputs:emissiveColor")
        if em_c:
            var cl = List[UInt32](capacity=1); cl.append(em_c.value())
            f_em.append(cw.add_field("connectionPaths", cw.write_path_list_op(cl, explicit=True)))
        cw.add_spec(ap_em, cw.add_fieldset(f_em), _CRATE_SPEC_ATTRIBUTE)

        var nrm_c = input_conn_pid.get("inputs:normal")
        if nrm_c:
            var ap_nrm = cw.add_path(Int(ps_p), "inputs:normal", False)
            var f_nrm = List[UInt32]()
            var cl = List[UInt32](capacity=1); cl.append(nrm_c.value())
            f_nrm.append(cw.add_field("connectionPaths", cw.write_path_list_op(cl, explicit=True)))
            cw.add_spec(ap_nrm, cw.add_fieldset(f_nrm), _CRATE_SPEC_ATTRIBUTE)

    for ci in range(len(cameras)):
        ref cam = cameras[ci]
        var cp = cw.add_path(Int(world_p), cam.name, True)
        var cf = List[UInt32]()
        cf.append(cw.add_field("typeName", cw.write_token_inline("Camera")))
        cw.add_spec(cp, cw.add_fieldset(cf), _CRATE_SPEC_PRIM)

        var ap_fl = cw.add_path(Int(cp), "focalLength", False)
        var f_fl = List[UInt32](); f_fl.append(cw.add_field("default", cw.write_f32_inline(cam.focal_length_mm)))
        cw.add_spec(ap_fl, cw.add_fieldset(f_fl), _CRATE_SPEC_ATTRIBUTE)

        var ap_tr = cw.add_path(Int(cp), "xformOp:translate", False)
        var f_tr = List[UInt32](); f_tr.append(cw.add_field("default", cw.write_vec3f(cam.position)))
        cw.add_spec(ap_tr, cw.add_fieldset(f_tr), _CRATE_SPEC_ATTRIBUTE)

    for si in range(len(skeletons)):
        ref sk = skeletons[si]
        var sp = cw.add_path(Int(world_p), sk.name, True)
        var sf = List[UInt32]()
        sf.append(cw.add_field("typeName", cw.write_token_inline("Skeleton")))
        cw.add_spec(sp, cw.add_fieldset(sf), _CRATE_SPEC_PRIM)

        var nj = len(sk.joints)
        var jbuf = List[UInt8](capacity=nj * 4)
        for ji in range(nj):
            _w_u32(jbuf, cw.intern_token(sk.joints[ji]))
        var ap_j = cw.add_path(Int(sp), "joints", False)
        var f_j = List[UInt32]()
        f_j.append(cw.add_field("default", cw.write_array_block(nj, jbuf, _CRATE_TYPE_TOKEN)))
        cw.add_spec(ap_j, cw.add_fieldset(f_j), _CRATE_SPEC_ATTRIBUTE)

        # Standard OpenUSD `matrix4d[]` bindTransforms (`128 B/joint`) (#071)
        var btbuf = List[UInt8](capacity=nj * 128)
        for ji in range(nj):
            var mat: Mat4
            if ji < len(sk.bind_matrices):
                mat = sk.bind_matrices[ji].copy()
            else:
                var bt = sk.bind_translations[ji] if ji < len(sk.bind_translations) else Vec3()
                mat = trs(bt, Quat(), Vec3(1.0, 1.0, 1.0))
            for mi_v in range(16):
                _w_u64(btbuf, bitcast[DType.uint64](Float64(mat.values[mi_v])))
        var ap_bt = cw.add_path(Int(sp), "bindTransforms", False)
        var f_bt = List[UInt32]()
        f_bt.append(cw.add_field("default", cw.write_array_block(nj, btbuf, _CRATE_TYPE_MATRIX4D)))
        cw.add_spec(ap_bt, cw.add_fieldset(f_bt), _CRATE_SPEC_ATTRIBUTE)

    return cw.finish()


def _r_f64_crate(data: List[UInt8], off: Int) -> Float64:
    if off < 0 or off + 8 > len(data):
        return 0.0
    return bitcast[DType.float64](_r_u64(data, off))


def _crate_read_matrix4d_at(data: List[UInt8], off: Int) -> Mat4:
    """Reads an OpenUSD `GfMatrix4d` (`16 x Float64`, 128 B) into a Flint `Mat4` (#071)."""
    var m = Mat4()
    if off < 0 or off + 128 > len(data):
        return m^
    for i in range(16):
        m.values[i] = Float32(_r_f64_crate(data, off + i * 8))
    return m^


def _crate_read_path_vector_at(data: List[UInt8], off: Int, mut next_off: Int) -> List[Int]:
    var out = List[Int]()
    if off < 0 or off + 8 > len(data):
        next_off = len(data)
        return out^
    var cnt = Int(_r_u64(data, off))
    var cur = off + 8
    if cnt < 0 or cnt > (1 << 20) or cur + cnt * 4 > len(data):
        next_off = len(data)
        return out^
    out.reserve(cnt)
    for i in range(cnt):
        out.append(Int(_r_u32(data, cur + i * 4)))
    next_off = cur + cnt * 4
    return out^


def _crate_read_path_list_op(data: List[UInt8], rep: UInt64) -> List[Int]:
    """Decodes an OpenUSD Crate `SdfPathListOp` (`type=34`) or `SdfPathVector` (`type=40`) into
    Crate `PATHS` indices (#071)."""
    var out = List[Int]()
    var tid = (rep >> _CRATE_TYPE_SHIFT) & _CRATE_TYPE_MASK
    var off = Int(rep & _CRATE_PAYLOAD_MASK)
    if tid == _CRATE_TYPE_PATH_LIST_OP:
        if off < 88 or off + 1 > len(data):
            return out^
        var hdr = data[off]
        var cur = off + 1
        var nxt = cur
        if (hdr & UInt8(0x02)) != 0:  # hasExplicitItems
            var v = _crate_read_path_vector_at(data, cur, nxt)
            cur = nxt
            for i in range(len(v)):
                out.append(v[i])
        if (hdr & UInt8(0x04)) != 0:  # hasAddedItems
            var v = _crate_read_path_vector_at(data, cur, nxt)
            cur = nxt
            for i in range(len(v)):
                out.append(v[i])
        if (hdr & UInt8(0x20)) != 0:  # hasPrependedItems
            var v = _crate_read_path_vector_at(data, cur, nxt)
            cur = nxt
            for i in range(len(v)):
                out.append(v[i])
        if (hdr & UInt8(0x40)) != 0:  # hasAppendedItems
            var v = _crate_read_path_vector_at(data, cur, nxt)
            cur = nxt
            for i in range(len(v)):
                out.append(v[i])
        if (hdr & UInt8(0x08)) != 0:  # hasDeletedItems (skip)
            _ = _crate_read_path_vector_at(data, cur, nxt)
            cur = nxt
        if (hdr & UInt8(0x10)) != 0:  # hasOrderedItems
            var v = _crate_read_path_vector_at(data, cur, nxt)
            if len(out) == 0:
                for i in range(len(v)):
                    out.append(v[i])
        return out^
    if tid == _CRATE_TYPE_PATH_VECTOR:
        var nxt = off
        return _crate_read_path_vector_at(data, off, nxt)
    return out^


def _crate_read_vec3_rep(data: List[UInt8], rep: UInt64) -> Tuple[Bool, Vec3]:
    var tid = (rep >> _CRATE_TYPE_SHIFT) & _CRATE_TYPE_MASK
    var off = Int(rep & _CRATE_PAYLOAD_MASK)
    if tid == _CRATE_TYPE_VEC3D:
        if off >= 88 and off + 24 <= len(data):
            return (
                True,
                Vec3(
                    Float32(_r_f64_crate(data, off)),
                    Float32(_r_f64_crate(data, off + 8)),
                    Float32(_r_f64_crate(data, off + 16)),
                ),
            )
        return (False, Vec3())
    if off >= 88 and off + 12 <= len(data):
        return (True, Vec3(_r_f32(data, off), _r_f32(data, off + 4), _r_f32(data, off + 8)))
    return (False, Vec3())


def _crate_read_scalar_f32_rep(data: List[UInt8], rep: UInt64) -> Tuple[Bool, Float32]:
    var tid = (rep >> _CRATE_TYPE_SHIFT) & _CRATE_TYPE_MASK
    var is_inlined = (rep & _CRATE_FLAG_INLINED) != 0
    if tid == _CRATE_TYPE_DOUBLE:
        if is_inlined:
            return (True, bitcast[DType.float32](UInt32(rep & UInt64(0xFFFFFFFF))))
        var off = Int(rep & _CRATE_PAYLOAD_MASK)
        if off >= 88 and off + 8 <= len(data):
            return (True, Float32(_r_f64_crate(data, off)))
        return (False, Float32(0.0))
    if is_inlined:
        return (True, bitcast[DType.float32](UInt32(rep & UInt64(0xFFFFFFFF))))
    var off = Int(rep & _CRATE_PAYLOAD_MASK)
    if off >= 88 and off + 4 <= len(data):
        return (True, _r_f32(data, off))
    return (False, Float32(0.0))


def _crate_read_quat_rep(data: List[UInt8], rep: UInt64) -> Tuple[Bool, Quat]:
    """Reads OpenUSD `GfQuatf`/`GfQuatd` (`(real=w, i=x, j=y, k=z)`) into Flint `Quat(x, y, z, w)`."""
    var tid = (rep >> _CRATE_TYPE_SHIFT) & _CRATE_TYPE_MASK
    var off = Int(rep & _CRATE_PAYLOAD_MASK)
    if tid == _CRATE_TYPE_QUATD:
        if off >= 88 and off + 32 <= len(data):
            var w = Float32(_r_f64_crate(data, off))
            var x = Float32(_r_f64_crate(data, off + 8))
            var y = Float32(_r_f64_crate(data, off + 16))
            var z = Float32(_r_f64_crate(data, off + 24))
            return (True, Quat(x, y, z, w))
        return (False, Quat())
    if off >= 88 and off + 16 <= len(data):
        var w = _r_f32(data, off)
        var x = _r_f32(data, off + 4)
        var y = _r_f32(data, off + 8)
        var z = _r_f32(data, off + 12)
        return (True, Quat(x, y, z, w))
    return (False, Quat())


def _crate_read_token_array(data: List[UInt8], rep: UInt64, tokens: List[String]) -> List[String]:
    var out = List[String]()
    var tid = (rep >> _CRATE_TYPE_SHIFT) & _CRATE_TYPE_MASK
    if tid == _CRATE_TYPE_TOKEN_VECTOR or tid == _CRATE_TYPE_TOKEN:
        var r = _crate_read_section_payload(data, rep, 4)
        if r[0]:
            for k in range(r[1]):
                var t_idx = Int(_r_u32(r[2], k * 4))
                if t_idx >= 0 and t_idx < len(tokens):
                    out.append(tokens[t_idx])
    return out^


def _crate_rot_axis_mat(axis: Int, deg: Float32) -> Mat4:
    var rad = deg * Float32(0.017453292519943295)
    var c = cos(rad)
    var s = sin(rad)
    var m = Mat4()
    if axis == 0:
        m.values[5] = c; m.values[6] = s
        m.values[9] = -s; m.values[10] = c
    elif axis == 1:
        m.values[0] = c; m.values[2] = -s
        m.values[8] = s; m.values[10] = c
    else:
        m.values[0] = c; m.values[1] = s
        m.values[4] = -s; m.values[5] = c
    return m^


def _crate_mat_is_identity(m: Mat4) -> Bool:
    for c in range(4):
        for r in range(4):
            var exp = Float32(1.0) if c == r else Float32(0.0)
            if abs(m.values[c * 4 + r] - exp) > Float32(1.0e-5):
                return False
    return True


struct _CrateXformOps(Copyable, Movable):
    var op_order: List[String]
    var op_mats: Dict[String, Mat4]

    def __init__(out self):
        self.op_order = List[String]()
        self.op_mats = Dict[String, Mat4]()

    def __init__(out self, *, copy: Self):
        self.op_order = copy.op_order.copy()
        self.op_mats = copy.op_mats.copy()

    def compose(self) -> Mat4:
        var m = Mat4()
        if len(self.op_order) > 0:
            for i in range(len(self.op_order)):
                var op_name = self.op_order[i]
                var invert = False
                if op_name.startswith("!invert!"):
                    invert = True
                    var stripped_op = String(op_name[byte=8:])
                    op_name = stripped_op^
                var hit = self.op_mats.get(op_name)
                if hit:
                    var om = affine_inverse(hit.value()) if invert else hit.value().copy()
                    m = m.multiply(om)
            return m^
        # Fallback canonical TRS order when `xformOpOrder` is omitted
        var fallback_ops = [
            String("xformOp:translate"),
            String("xformOp:orient"),
            String("xformOp:rotateXYZ"),
            String("xformOp:rotateZ"),
            String("xformOp:rotateY"),
            String("xformOp:rotateX"),
            String("xformOp:scale"),
            String("xformOp:transform"),
        ]
        for i in range(len(fallback_ops)):
            var hit = self.op_mats.get(fallback_ops[i])
            if hit:
                m = m.multiply(hit.value())
        return m^


def _crate_decode_tables(
    data: List[UInt8],
    tok_s: Int, tok_n: Int,
    fld_s: Int, fld_n: Int,
    fs_s: Int, fs_n: Int,
    path_s: Int, path_n: Int,
    spec_s: Int, spec_n: Int,
) -> UsdScene:
    """Decodes real binary Pixar Crate `TOKENS`/`FIELDS`/`FIELDSETS`/`PATHS`/`SPECS` tables into `UsdScene`."""
    var scene = UsdScene()
    if tok_s < 88 or tok_n < 24 or tok_s + tok_n > len(data):
        return scene^
    # 1. Decode TOKENS (`TfFastCompression` primary, with legacy raw/LZ4 fallback)
    var n_toks = Int(_r_u64(data, tok_s))
    var tok_uncomp = Int(_r_u64(data, tok_s + 8))
    var tok_comp = Int(_r_u64(data, tok_s + 16))
    if n_toks < 0 or n_toks > (4 << 20) or tok_uncomp < 0 or tok_comp < 0 or tok_uncomp > (128 << 20) or tok_s + 24 + tok_comp > len(data):
        return scene^
    var tok_bytes = List[UInt8]()
    var tok_decoded = False
    if tok_comp > 1 and tok_uncomp > 0:
        var tf_buf = List[UInt8](capacity=tok_comp)
        for i in range(tok_comp):
            tf_buf.append(data[tok_s + 24 + i])
        var tf_dec = tf_fast_decompress(tf_buf, tok_uncomp)
        if tf_dec[0] and len(tf_dec[1]) == tok_uncomp:
            tok_bytes = tf_dec[1].copy()
            tok_decoded = True
    if not tok_decoded:
        if tok_comp == tok_uncomp:
            tok_bytes = List[UInt8](capacity=tok_uncomp)
            for i in range(tok_uncomp):
                tok_bytes.append(data[tok_s + 24 + i])
        else:
            var cbuf = List[UInt8](capacity=tok_comp)
            for i in range(tok_comp):
                cbuf.append(data[tok_s + 24 + i])
            tok_bytes = lz4_decompress(cbuf, tok_uncomp)
            if len(tok_bytes) != tok_uncomp:
                return scene^
    var tokens = List[String](capacity=n_toks)
    var tc = 0
    for _ in range(n_toks):
        var start = tc
        while tc < len(tok_bytes) and tok_bytes[tc] != 0:
            tc += 1
        var sb = List[UInt8](capacity=tc - start)
        for k in range(start, tc):
            sb.append(tok_bytes[k])
        tokens.append(String(unsafe_from_utf8=sb))
        if tc < len(tok_bytes):
            tc += 1

    # 2. Decode FIELDS (Crate v0.8.0 compressed ints + LZ4 ValueReps, with legacy raw fallback)
    if fld_s < 88 or fld_n < 8 or fld_s + fld_n > len(data):
        return scene^
    var n_flds = Int(_r_u64(data, fld_s))
    if n_flds < 0:
        return scene^
    var fld_names = List[UInt32]()
    var fld_reps = List[UInt64]()
    var fld_end = fld_s + fld_n
    var fn_dec = _crate_read_compressed_u32(data, fld_s + 8, fld_end, n_flds)
    var decoded_flds_v08 = False
    if fn_dec[0]:
        var fr_dec = _crate_read_lz4_u64s(data, fn_dec[2], fld_end, n_flds)
        if fr_dec[0] and fr_dec[2] == fld_end:
            fld_names = fn_dec[1].copy()
            fld_reps = fr_dec[1].copy()
            decoded_flds_v08 = True
    if not decoded_flds_v08:
        if fld_s + 8 + n_flds * 12 > len(data):
            return scene^
        fld_names = List[UInt32](capacity=n_flds)
        fld_reps = List[UInt64](capacity=n_flds)
        for i in range(n_flds):
            fld_names.append(_r_u32(data, fld_s + 8 + i * 4))
        var reps_off = fld_s + 8 + n_flds * 4
        for i in range(n_flds):
            fld_reps.append(_r_u64(data, reps_off + i * 8))

    # 3. Decode FIELDSETS (Crate v0.8.0 compressed ints, with legacy raw fallback)
    if fs_s < 88 or fs_n < 8 or fs_s + fs_n > len(data):
        return scene^
    var n_fs = Int(_r_u64(data, fs_s))
    if n_fs < 0:
        return scene^
    var fsets: List[UInt32]
    var fs_end = fs_s + fs_n
    var fs_dec = _crate_read_compressed_u32(data, fs_s + 8, fs_end, n_fs)
    if fs_dec[0] and fs_dec[2] == fs_end:
        fsets = fs_dec[1].copy()
    else:
        if fs_s + 8 + n_fs * 4 > len(data):
            return scene^
        fsets = List[UInt32](capacity=n_fs)
        for i in range(n_fs):
            fsets.append(_r_u32(data, fs_s + 8 + i * 4))

    # 4. Decode PATHS (Pixar Crate v0.8.0 `jumps` tree primary, with legacy parent-array & raw fallback)
    if path_s < 88 or path_n < 8 or path_s + path_n > len(data):
        return scene^
    var n_paths = Int(_r_u64(data, path_s))
    if n_paths < 0 or n_paths > (4 << 20):
        return scene^
    var paths = List[_CratePathRec](capacity=n_paths)
    var path_end = path_s + path_n
    var decoded_paths_jumps = False
    var decoded_paths_v08 = False
    # 4a. Pixar Crate v0.8.0 `jumps` tree: [u64 num_paths][u64 num_encoded][pathIndexes][elementTokenIndexes][jumps]
    if path_s + 16 <= path_end:
        var n_encoded = Int(_r_u64(data, path_s + 8))
        if n_encoded >= 0 and n_encoded <= (4 << 20):
            var j_ids = _crate_read_compressed_u32_v08(data, path_s + 16, path_end, n_encoded)
            if j_ids[0]:
                var j_elems = _crate_read_compressed_u32_v08(data, j_ids[2], path_end, n_encoded)
                if j_elems[0]:
                    var j_jumps = _crate_read_compressed_u32_v08(data, j_elems[2], path_end, n_encoded)
                    if j_jumps[0] and j_jumps[2] == path_end:
                        # Reconstruct parent links from DFS `jumps` tree safely (bounded stack)
                        for pi in range(n_paths):
                            paths.append(_CratePathRec(UInt32(pi), Int32(-1), UInt32(0), UInt8(1)))
                        var stk_idx = List[Int]()
                        var stk_par = List[Int]()
                        if n_encoded > 0:
                            stk_idx.append(0)
                            stk_par.append(-1)
                        var visited = 0
                        while len(stk_idx) > 0 and visited < n_encoded:
                            var cur_i = stk_idx.pop()
                            var par_pid = stk_par.pop()
                            if cur_i < 0 or cur_i >= n_encoded:
                                continue
                            visited += 1
                            var pid = Int(j_ids[1][cur_i])
                            var raw_etok = bitcast[DType.int32](j_elems[1][cur_i])
                            var jmp = Int(bitcast[DType.int32](j_jumps[1][cur_i]))
                            var is_prim = UInt8(1) if raw_etok >= Int32(0) else UInt8(0)
                            var abs_tok = UInt32(Int(raw_etok) if raw_etok >= Int32(0) else -Int(raw_etok))
                            if pid >= 0 and pid < n_paths:
                                paths[pid] = _CratePathRec(UInt32(pid), Int32(par_pid), abs_tok, is_prim)
                            if jmp > 0:
                                # Has BOTH child (cur_i + 1) and sibling (cur_i + jmp)
                                if cur_i + jmp < n_encoded:
                                    stk_idx.append(cur_i + jmp)
                                    stk_par.append(par_pid)
                                if cur_i + 1 < n_encoded:
                                    stk_idx.append(cur_i + 1)
                                    stk_par.append(pid)
                            elif jmp == 0:
                                # Only child (cur_i + 1)
                                if cur_i + 1 < n_encoded:
                                    stk_idx.append(cur_i + 1)
                                    stk_par.append(pid)
                            elif jmp == -1:
                                # Only sibling (cur_i + 1)
                                if cur_i + 1 < n_encoded:
                                    stk_idx.append(cur_i + 1)
                                    stk_par.append(par_pid)
                            # jmp == -2: leaf with no sibling
                        decoded_paths_jumps = True
                        decoded_paths_v08 = True
    # 4b. Legacy compressed (p_ids, p_pars, p_elems) fallback
    if not decoded_paths_v08:
        paths.clear()
        var p_ids_dec = _crate_read_compressed_u32(data, path_s + 8, path_end, n_paths)
        if p_ids_dec[0]:
            var p_pars_dec = _crate_read_compressed_u32(data, p_ids_dec[2], path_end, n_paths)
            if p_pars_dec[0]:
                var p_elems_dec = _crate_read_compressed_u32(data, p_pars_dec[2], path_end, n_paths)
                if p_elems_dec[0] and p_elems_dec[2] == path_end:
                    for i in range(n_paths):
                        var signed_tok = bitcast[DType.int32](p_elems_dec[1][i])
                        var is_prim = UInt8(1) if signed_tok > Int32(0) else UInt8(0)
                        var raw_tok = Int(signed_tok) - 1 if signed_tok > Int32(0) else (-Int(signed_tok)) - 1
                        paths.append(
                            _CratePathRec(
                                p_ids_dec[1][i],
                                bitcast[DType.int32](p_pars_dec[1][i]),
                                UInt32(max(0, raw_tok)),
                                is_prim,
                            )
                        )
                    decoded_paths_v08 = True
    if not decoded_paths_v08:
        if path_s + 8 + n_paths * 13 > len(data):
            return scene^
        for i in range(n_paths):
            var po = path_s + 8 + i * 13
            var pid = _r_u32(data, po)
            var par = _r_i32(data, po + 4)
            var tok = _r_u32(data, po + 8)
            var isp = data[po + 12]
            paths.append(_CratePathRec(pid, par, tok, isp))

    # Select Pixar SdfSpecType enum when decoded via v0.8.0 jumps tree; legacy enum otherwise
    var spec_attr = _CRATE_SPEC_ATTRIBUTE if decoded_paths_jumps else _CRATE_LEGACY_SPEC_ATTRIBUTE
    var spec_rel = _CRATE_SPEC_RELATIONSHIP if decoded_paths_jumps else _CRATE_LEGACY_SPEC_RELATIONSHIP
    var spec_prim = _CRATE_SPEC_PRIM if decoded_paths_jumps else _CRATE_LEGACY_SPEC_PRIM
    var spec_pseudo = _CRATE_SPEC_PSEUDOROOT if decoded_paths_jumps else _CRATE_LEGACY_SPEC_PSEUDOROOT

    # 5. Decode SPECS (Crate v0.8.0 compressed integer streams, with legacy raw fallback)
    if spec_s < 88 or spec_n < 8 or spec_s + spec_n > len(data):
        return scene^
    var n_specs = Int(_r_u64(data, spec_s))
    if n_specs < 0 or n_specs > (4 << 20):
        return scene^
    var specs = List[_CrateSpecRec](capacity=n_specs)
    var spec_end = spec_s + spec_n
    var s_pids_dec = _crate_read_compressed_u32(data, spec_s + 8, spec_end, n_specs)
    var decoded_specs_v08 = False
    if s_pids_dec[0]:
        var s_fs_dec = _crate_read_compressed_u32(data, s_pids_dec[2], spec_end, n_specs)
        if s_fs_dec[0]:
            var s_ty_dec = _crate_read_compressed_u32(data, s_fs_dec[2], spec_end, n_specs)
            if s_ty_dec[0] and s_ty_dec[2] == spec_end:
                for i in range(n_specs):
                    specs.append(_CrateSpecRec(s_pids_dec[1][i], s_fs_dec[1][i], s_ty_dec[1][i]))
                decoded_specs_v08 = True
    if not decoded_specs_v08:
        if spec_s + 8 + n_specs * 12 > len(data):
            return scene^
        for i in range(n_specs):
            var so = spec_s + 8 + i * 12
            specs.append(_CrateSpecRec(_r_u32(data, so), _r_u32(data, so + 4), _r_u32(data, so + 8)))

    scene.valid = True
    scene.format_tag = "usdc"

    # First pass: materialize Prims by path_idx (including Xform and UsdShadeShader child prims)
    var path_to_mesh = Dict[Int, Int]()
    var mesh_to_pid = List[Int]()
    var path_to_mat = Dict[Int, Int]()
    var path_to_shader_mat = Dict[Int, Int]()
    var path_to_shader_name = Dict[Int, String]()
    var path_to_shader_id = Dict[Int, String]()
    var path_to_cam = Dict[Int, Int]()
    var cam_to_pid = List[Int]()
    var path_to_skel = Dict[Int, Int]()
    var shader_pids = List[Int]()
    var mesh_fvc = Dict[Int, List[Int]]()
    var mesh_fvi = Dict[Int, List[Int]]()
    var mesh_st_vals = Dict[Int, List[Float32]]()
    var mesh_st_interp = Dict[Int, String]()
    var mesh_st_indices = Dict[Int, List[Int]]()
    var prim_xforms = Dict[Int, _CrateXformOps]()
    var shader_file_paths = Dict[Int, String]()
    # Recorded UsdShade `.connect` edges: (shader_pid, input_attr_name, source_shader_pid)
    var shade_conn_shader = List[Int]()
    var shade_conn_input = List[String]()
    var shade_conn_src = List[Int]()
    # Material `outputs:surface` connection overrides: (mat_idx, surface_shader_pid)
    var mat_surf_mat_idx = List[Int]()
    var mat_surf_shader_pid = List[Int]()

    for si in range(len(specs)):
        ref sp = specs[si]
        var pid = Int(sp.path_idx)
        if pid < 0 or pid >= len(paths):
            continue
        var pname_tok = Int(paths[pid].elem_tok)
        var pname = tokens[pname_tok] if (pname_tok >= 0 and pname_tok < len(tokens)) else String("Prim")
        var fsi = Int(sp.fieldset_idx)
        if sp.spec_type == spec_pseudo:
            while fsi >= 0 and fsi < len(fsets) and fsets[fsi] != _CRATE_FIELDSET_END:
                var fid = Int(fsets[fsi])
                if fid >= 0 and fid < len(fld_names):
                    var fn_tok = Int(fld_names[fid])
                    var fname = tokens[fn_tok] if (fn_tok >= 0 and fn_tok < len(tokens)) else String()
                    var rep = fld_reps[fid]
                    if fname == "upAxis":
                        var vt = Int(rep & _CRATE_PAYLOAD_MASK)
                        if vt >= 0 and vt < len(tokens):
                            scene.up_axis = tokens[vt]
                    elif fname == "metersPerUnit":
                        var mv = _crate_read_scalar_f32_rep(data, rep)
                        if mv[0]:
                            scene.meters_per_unit = mv[1]
                fsi += 1
        elif sp.spec_type == spec_prim:
            var type_name = String()
            while fsi >= 0 and fsi < len(fsets) and fsets[fsi] != _CRATE_FIELDSET_END:
                var fid = Int(fsets[fsi])
                if fid >= 0 and fid < len(fld_names):
                    var fn_tok = Int(fld_names[fid])
                    if fn_tok >= 0 and fn_tok < len(tokens) and tokens[fn_tok] == "typeName":
                        var vt = Int(fld_reps[fid] & _CRATE_PAYLOAD_MASK)
                        if vt >= 0 and vt < len(tokens):
                            type_name = tokens[vt]
                fsi += 1
            if type_name == "Mesh":
                var m = NativeMesh(); m.name = pname
                path_to_mesh[pid] = len(scene.model.meshes)
                mesh_to_pid.append(pid)
                scene.model.meshes.append(m^)
            elif type_name == "Material":
                path_to_mat[pid] = len(scene.materials)
                scene.materials.append(FlmatAsset(pname))
            elif type_name == "Shader":
                path_to_shader_name[pid] = pname
                shader_pids.append(pid)
            elif type_name == "Camera":
                path_to_cam[pid] = len(scene.cameras)
                cam_to_pid.append(pid)
                scene.cameras.append(UsdCamera(pname))
            elif type_name == "Skeleton":
                path_to_skel[pid] = len(scene.skeletons)
                scene.skeletons.append(UsdSkeletonData(pname))

    # Map Shader prims to their enclosing Material prim (walking parent_idx chain)
    for si in range(len(shader_pids)):
        var spid = shader_pids[si]
        var cur_p = Int(paths[spid].parent_idx)
        var hops = 0
        while cur_p >= 0 and cur_p < len(paths) and hops < 8:
            var mhit = path_to_mat.get(cur_p)
            if mhit:
                path_to_shader_mat[spid] = mhit.value()
                break
            cur_p = Int(paths[cur_p].parent_idx)
            hops += 1

    # Second pass: decode Attribute & Relationship specs onto their parent Prims
    # Supports `default`, `targetPaths` (PathListOp), `connectionPaths` (PathListOp),
    # `interpolation` (`faceVarying`), `xformOp:*`, and `matrix4d[]` `bindTransforms` (#071).
    for si in range(len(specs)):
        ref sp = specs[si]
        if sp.spec_type != spec_attr and sp.spec_type != spec_rel:
            continue
        var pid = Int(sp.path_idx)
        if pid < 0 or pid >= len(paths):
            continue
        var parent_pid = Int(paths[pid].parent_idx)
        var aname_tok = Int(paths[pid].elem_tok)
        var aname = tokens[aname_tok] if (aname_tok >= 0 and aname_tok < len(tokens)) else String()
        var def_rep = UInt64(0)
        var has_def = False
        var target_rep = UInt64(0)
        var has_targets = False
        var conn_rep = UInt64(0)
        var has_conns = False
        var interp_tok = String()
        var fsi = Int(sp.fieldset_idx)
        while fsi >= 0 and fsi < len(fsets) and fsets[fsi] != _CRATE_FIELDSET_END:
            var fid = Int(fsets[fsi])
            if fid >= 0 and fid < len(fld_names):
                var fn_tok = Int(fld_names[fid])
                if fn_tok >= 0 and fn_tok < len(tokens):
                    var fname = tokens[fn_tok]
                    if fname == "default":
                        def_rep = fld_reps[fid]
                        has_def = True
                    elif fname == "targetPaths":
                        target_rep = fld_reps[fid]
                        has_targets = True
                    elif fname == "connectionPaths":
                        conn_rep = fld_reps[fid]
                        has_conns = True
                    elif fname == "interpolation":
                        var it = Int(fld_reps[fid] & _CRATE_PAYLOAD_MASK)
                        if it >= 0 and it < len(tokens):
                            interp_tok = tokens[it]
            fsi += 1

        # Xform / xformOp:* transform stack decoding for ANY prim (Xform, Mesh, Camera, etc.)
        if has_def and (aname == "xformOpOrder" or aname.startswith("xformOp:")):
            var xf_opt = prim_xforms.get(parent_pid)
            var xf = xf_opt.value().copy() if xf_opt else _CrateXformOps()
            if aname == "xformOpOrder":
                xf.op_order = _crate_read_token_array(data, def_rep, tokens)
            elif aname.startswith("xformOp:translate"):
                var tv = _crate_read_vec3_rep(data, def_rep)
                if tv[0]:
                    xf.op_mats[aname] = trs(tv[1], Quat(), Vec3(1.0, 1.0, 1.0))
            elif aname.startswith("xformOp:scale"):
                var sv = _crate_read_vec3_rep(data, def_rep)
                if sv[0]:
                    xf.op_mats[aname] = trs(Vec3(), Quat(), sv[1])
            elif aname.startswith("xformOp:rotateXYZ"):
                var rv = _crate_read_vec3_rep(data, def_rep)
                if rv[0]:
                    var rzy = _crate_rot_axis_mat(2, rv[1].z).multiply(_crate_rot_axis_mat(1, rv[1].y))
                    xf.op_mats[aname] = rzy.multiply(_crate_rot_axis_mat(0, rv[1].x))
            elif aname.startswith("xformOp:rotateX"):
                var av = _crate_read_scalar_f32_rep(data, def_rep)
                if av[0]:
                    xf.op_mats[aname] = _crate_rot_axis_mat(0, av[1])
            elif aname.startswith("xformOp:rotateY"):
                var av = _crate_read_scalar_f32_rep(data, def_rep)
                if av[0]:
                    xf.op_mats[aname] = _crate_rot_axis_mat(1, av[1])
            elif aname.startswith("xformOp:rotateZ"):
                var av = _crate_read_scalar_f32_rep(data, def_rep)
                if av[0]:
                    xf.op_mats[aname] = _crate_rot_axis_mat(2, av[1])
            elif aname.startswith("xformOp:orient"):
                var qv = _crate_read_quat_rep(data, def_rep)
                if qv[0]:
                    xf.op_mats[aname] = trs(Vec3(), qv[1], Vec3(1.0, 1.0, 1.0))
            elif aname.startswith("xformOp:transform"):
                var off_m = Int(def_rep & _CRATE_PAYLOAD_MASK)
                if off_m >= 88 and off_m + 128 <= len(data):
                    xf.op_mats[aname] = _crate_read_matrix4d_at(data, off_m)
            prim_xforms[parent_pid] = xf^
            # Also update Camera position immediately if direct translate on Camera
            if aname == "xformOp:translate":
                var chit_t = path_to_cam.get(parent_pid)
                if chit_t:
                    var tv = _crate_read_vec3_rep(data, def_rep)
                    if tv[0]:
                        scene.cameras[chit_t.value()].position = tv[1]
            continue

        var mhit = path_to_mesh.get(parent_pid)
        if mhit:
            var mi = mhit.value()
            if aname == "points" and has_def:
                var r = _crate_read_section_payload(data, def_rep, 12)
                if r[0]:
                    var pts = List[Float32](capacity=r[1] * 3)
                    for k in range(r[1] * 3):
                        pts.append(_r_f32(r[2], k * 4))
                    scene.model.meshes[mi].positions = pts^
            elif aname == "normals" and has_def:
                var r = _crate_read_section_payload(data, def_rep, 12)
                if r[0]:
                    var nrms = List[Float32](capacity=r[1] * 3)
                    for k in range(r[1] * 3):
                        nrms.append(_r_f32(r[2], k * 4))
                    scene.model.meshes[mi].normals = nrms^
            elif aname == "primvars:st" and has_def:
                var r = _crate_read_section_payload(data, def_rep, 8)
                if r[0]:
                    var uvs = List[Float32](capacity=r[1] * 2)
                    for k in range(r[1] * 2):
                        uvs.append(_r_f32(r[2], k * 4))
                    mesh_st_vals[mi] = uvs^
                    if interp_tok.byte_length() > 0:
                        mesh_st_interp[mi] = interp_tok
            elif aname == "primvars:st:indices" and has_def:
                var r = _crate_read_int_array_payload(data, def_rep)
                if r[0]:
                    mesh_st_indices[mi] = r[1].copy()
            elif aname == "faceVertexCounts" and has_def:
                var r = _crate_read_int_array_payload(data, def_rep)
                if r[0]:
                    mesh_fvc[mi] = r[1].copy()
            elif aname == "faceVertexIndices" and has_def:
                var r = _crate_read_int_array_payload(data, def_rep)
                if r[0]:
                    mesh_fvi[mi] = r[1].copy()
            elif aname == "material:binding":
                var bound_name = String()
                if has_targets:
                    var t_pids = _crate_read_path_list_op(data, target_rep)
                    if len(t_pids) > 0:
                        var tpid = t_pids[0]
                        if tpid >= 0 and tpid < len(paths):
                            var mtok = Int(paths[tpid].elem_tok)
                            if mtok >= 0 and mtok < len(tokens):
                                bound_name = tokens[mtok]
                if bound_name.byte_length() == 0 and has_def:
                    var vt = Int(def_rep & _CRATE_PAYLOAD_MASK)
                    if vt >= 0 and vt < len(tokens):
                        var raw_ref = tokens[vt]
                        var slash = raw_ref.rfind("/").or_else(-1)
                        if slash >= 0 and slash + 1 < raw_ref.byte_length():
                            var tail_ref = String(raw_ref[byte=slash + 1:raw_ref.byte_length()])
                            raw_ref = tail_ref
                        if raw_ref.endswith(">"):
                            var stripped_ref = String(raw_ref[byte=0:raw_ref.byte_length() - 1])
                            raw_ref = stripped_ref
                        bound_name = raw_ref
                if bound_name.byte_length() > 0:
                    scene.model.meshes[mi].material_name = bound_name
            continue

        # Material `outputs:surface` `.connect` (`connectionPaths`)
        var mathit = path_to_mat.get(parent_pid)
        if mathit and has_conns and aname == "outputs:surface":
            var c_pids = _crate_read_path_list_op(data, conn_rep)
            if len(c_pids) > 0:
                var cpid = c_pids[0]
                if cpid >= 0 and cpid < len(paths):
                    var src_prim = Int(paths[cpid].parent_idx) if paths[cpid].is_prim == 0 else cpid
                    if src_prim >= 0:
                        mat_surf_mat_idx.append(mathit.value())
                        mat_surf_shader_pid.append(src_prim)
                        path_to_shader_mat[src_prim] = mathit.value()

        var shmat_hit = path_to_shader_mat.get(parent_pid)
        var is_shader_prim = parent_pid in path_to_shader_name
        if mathit or shmat_hit or is_shader_prim:
            if has_conns and (aname.startswith("inputs:")):
                var c_pids = _crate_read_path_list_op(data, conn_rep)
                if len(c_pids) > 0:
                    var cpid = c_pids[0]
                    if cpid >= 0 and cpid < len(paths):
                        var src_prim = Int(paths[cpid].parent_idx) if paths[cpid].is_prim == 0 else cpid
                        if src_prim >= 0:
                            shade_conn_shader.append(parent_pid)
                            shade_conn_input.append(aname)
                            shade_conn_src.append(src_prim)
            if has_def and aname == "inputs:file":
                var vt = Int(def_rep & _CRATE_PAYLOAD_MASK)
                if vt >= 0 and vt < len(tokens):
                    var tpath = tokens[vt]
                    if tpath.byte_length() > 0:
                        shader_file_paths[parent_pid] = tpath
            if mathit or shmat_hit:
                var mati = mathit.value() if mathit else shmat_hit.value()
                if has_def:
                    if aname == "info:id":
                        var vt = Int(def_rep & _CRATE_PAYLOAD_MASK)
                        if vt >= 0 and vt < len(tokens):
                            path_to_shader_id[parent_pid] = tokens[vt]
                    elif aname == "inputs:diffuseColor":
                        var cv = _crate_read_vec3_rep(data, def_rep)
                        if cv[0]:
                            scene.materials[mati].base_color = cv[1]
                    elif aname == "inputs:emissiveColor":
                        var cv = _crate_read_vec3_rep(data, def_rep)
                        if cv[0]:
                            scene.materials[mati].emissive = cv[1]
                    elif aname == "inputs:roughness":
                        var sv = _crate_read_scalar_f32_rep(data, def_rep)
                        if sv[0]:
                            scene.materials[mati].roughness = sv[1]
                    elif aname == "inputs:metallic":
                        var sv = _crate_read_scalar_f32_rep(data, def_rep)
                        if sv[0]:
                            scene.materials[mati].metallic = sv[1]
                    elif aname == "inputs:opacity":
                        var sv = _crate_read_scalar_f32_rep(data, def_rep)
                        if sv[0]:
                            scene.materials[mati].opacity = sv[1]
            continue

        var chit = path_to_cam.get(parent_pid)
        if chit and has_def:
            var ci = chit.value()
            if aname == "focalLength":
                var sv = _crate_read_scalar_f32_rep(data, def_rep)
                if sv[0]:
                    scene.cameras[ci].focal_length_mm = sv[1]
            continue

        var shit = path_to_skel.get(parent_pid)
        if shit and has_def:
            var ski = shit.value()
            if aname == "joints":
                var r = _crate_read_section_payload(data, def_rep, 4)
                if r[0]:
                    for k in range(r[1]):
                        var jt = Int(_r_u32(r[2], k * 4))
                        if jt >= 0 and jt < len(tokens):
                            scene.skeletons[ski].joints.append(tokens[jt])
            elif aname == "bindTransforms":
                var rep_type = (def_rep >> _CRATE_TYPE_SHIFT) & _CRATE_TYPE_MASK
                if rep_type == _CRATE_TYPE_MATRIX4D:
                    var r = _crate_read_section_payload(data, def_rep, 128)
                    if r[0]:
                        for k in range(r[1]):
                            var bm = _crate_read_matrix4d_at(r[2], k * 128)
                            scene.skeletons[ski].bind_translations.append(
                                Vec3(bm.values[12], bm.values[13], bm.values[14])
                            )
                            scene.skeletons[ski].bind_matrices.append(bm^)
                else:
                    var r = _crate_read_section_payload(data, def_rep, 12)
                    if r[0]:
                        for k in range(r[1]):
                            var tr = Vec3(_r_f32(r[2], k * 12), _r_f32(r[2], k * 12 + 4), _r_f32(r[2], k * 12 + 8))
                            scene.skeletons[ski].bind_translations.append(tr)
                            scene.skeletons[ski].bind_matrices.append(trs(tr, Quat(), Vec3(1.0, 1.0, 1.0)))

    # Resolve UsdShade `.connect` graph bindings (`connectionPaths`) first (exact input->texture wiring) (#071)
    var shader_bound_by_conn = Dict[Int, Bool]()
    for ci in range(len(shade_conn_shader)):
        var dst_sh = shade_conn_shader[ci]
        var in_attr = shade_conn_input[ci]
        var src_sh = shade_conn_src[ci]
        var f_opt = shader_file_paths.get(src_sh)
        var m_opt = path_to_shader_mat.get(dst_sh)
        if not f_opt or not m_opt:
            continue
        var mati = m_opt.value()
        var tref = AssetRef.from_path(f_opt.value(), ASSET_KIND_TEXTURE)
        shader_bound_by_conn[src_sh] = True
        if in_attr == "inputs:diffuseColor":
            scene.materials[mati].albedo_tex = tref^
        elif in_attr == "inputs:normal":
            scene.materials[mati].normal_tex = tref^
        elif in_attr == "inputs:roughness" or in_attr == "inputs:metallic" or in_attr == "inputs:occlusion":
            scene.materials[mati].orm_tex = tref^
        elif in_attr == "inputs:emissiveColor":
            scene.materials[mati].emissive_tex = tref^

    # Fallback name-based binding for legacy Crate files lacking `connectionPaths`
    for si in range(len(shader_pids)):
        var spid = shader_pids[si]
        if shader_bound_by_conn.get(spid, False):
            continue
        var f_opt = shader_file_paths.get(spid)
        var m_opt = path_to_shader_mat.get(spid)
        if not f_opt or not m_opt:
            continue
        var mati = m_opt.value()
        var tref = AssetRef.from_path(f_opt.value(), ASSET_KIND_TEXTURE)
        var sname = path_to_shader_name.get(spid, String("AlbedoTex")).lower()
        if sname.find("normal").or_else(-1) >= 0 or sname.find("bump").or_else(-1) >= 0:
            if scene.materials[mati].normal_tex.rel_path.byte_length() == 0:
                scene.materials[mati].normal_tex = tref^
        elif sname.find("orm").or_else(-1) >= 0 or sname.find("rough").or_else(-1) >= 0 or sname.find("metal").or_else(-1) >= 0 or sname.find("occl").or_else(-1) >= 0:
            if scene.materials[mati].orm_tex.rel_path.byte_length() == 0:
                scene.materials[mati].orm_tex = tref^
        elif sname.find("emiss").or_else(-1) >= 0:
            if scene.materials[mati].emissive_tex.rel_path.byte_length() == 0:
                scene.materials[mati].emissive_tex = tref^
        else:
            if scene.materials[mati].albedo_tex.rel_path.byte_length() == 0:
                scene.materials[mati].albedo_tex = tref^

    # Triangulate faceVertexCounts + faceVertexIndices and expand `faceVarying` / `primvars:st:indices` UVs (#071)
    for mi in range(len(scene.model.meshes)):
        var fvi_opt = mesh_fvi.get(mi)
        var st_opt = mesh_st_vals.get(mi)
        var st_idx_opt = mesh_st_indices.get(mi)
        var st_interp = mesh_st_interp.get(mi, String())
        var nv = scene.model.meshes[mi].vertex_count()

        if not fvi_opt:
            if st_opt and len(st_opt.value()) >= nv * 2:
                scene.model.meshes[mi].texcoords = st_opt.value().copy()
            continue

        ref fvi = fvi_opt.value()
        var n_fvi = len(fvi)
        var has_st = st_opt is not None and len(st_opt.value()) >= 2
        var has_st_idx = st_idx_opt is not None and len(st_idx_opt.value()) == n_fvi and n_fvi > 0
        var is_face_varying = False
        if has_st:
            var n_uv_entries = len(st_opt.value()) // 2
            if st_interp == "faceVarying" or has_st_idx:
                is_face_varying = True
            elif n_uv_entries == n_fvi and n_fvi != nv:
                is_face_varying = True

        # Build triangle corner index list `(pos_idx, corner_idx)`
        var tri_corners = List[Int]()
        var fvc_opt = mesh_fvc.get(mi)
        if fvc_opt:
            ref fvc = fvc_opt.value()
            var cursor = 0
            for fi in range(len(fvc)):
                var c = fvc[fi]
                if c >= 3 and cursor + c <= n_fvi:
                    for k in range(1, c - 1):
                        tri_corners.append(cursor)
                        tri_corners.append(cursor + k)
                        tri_corners.append(cursor + k + 1)
                cursor += c
        else:
            for k in range(n_fvi):
                tri_corners.append(k)

        if is_face_varying and has_st:
            ref st_vals = st_opt.value()
            var n_uv_entries = len(st_vals) // 2
            ref src_m = scene.model.meshes[mi]
            var has_nrm = len(src_m.normals) >= nv * 3
            var new_pos = List[Float32]()
            var new_nrm = List[Float32]()
            var new_uv = List[Float32]()
            var new_idx = List[Int](capacity=len(tri_corners))
            var pair_to_vert = Dict[UInt64, Int]()
            for ci in range(len(tri_corners)):
                var corner = tri_corners[ci]
                var vi = fvi[corner]
                if vi < 0 or vi >= nv:
                    continue
                var uvi = st_idx_opt.value()[corner] if has_st_idx else corner
                if uvi < 0 or uvi >= n_uv_entries:
                    uvi = 0
                var key = (UInt64(vi) << 32) | UInt64(uvi)
                var hit = pair_to_vert.get(key)
                if hit:
                    new_idx.append(hit.value())
                else:
                    var nvid = len(new_pos) // 3
                    pair_to_vert[key] = nvid
                    new_pos.append(src_m.positions[vi * 3])
                    new_pos.append(src_m.positions[vi * 3 + 1])
                    new_pos.append(src_m.positions[vi * 3 + 2])
                    if has_nrm:
                        new_nrm.append(src_m.normals[vi * 3])
                        new_nrm.append(src_m.normals[vi * 3 + 1])
                        new_nrm.append(src_m.normals[vi * 3 + 2])
                    new_uv.append(st_vals[uvi * 2])
                    new_uv.append(st_vals[uvi * 2 + 1])
                    new_idx.append(nvid)
            scene.model.meshes[mi].positions = new_pos^
            if has_nrm:
                scene.model.meshes[mi].normals = new_nrm^
            scene.model.meshes[mi].texcoords = new_uv^
            scene.model.meshes[mi].indices = new_idx^
        else:
            for ci in range(len(tri_corners)):
                scene.model.meshes[mi].indices.append(fvi[tri_corners[ci]])
            if has_st and len(st_opt.value()) >= nv * 2:
                scene.model.meshes[mi].texcoords = st_opt.value().copy()

    # Compose ancestor `Xform` + local `xformOp:*` world transforms onto meshes & cameras (#071)
    if len(prim_xforms) > 0:
        for mi in range(len(scene.model.meshes)):
            var chain = List[Mat4]()
            var cur_p = mesh_to_pid[mi]
            var hops = 0
            while cur_p >= 0 and cur_p < len(paths) and hops < 32:
                var xf_opt = prim_xforms.get(cur_p)
                if xf_opt:
                    chain.append(xf_opt.value().compose())
                cur_p = Int(paths[cur_p].parent_idx)
                hops += 1
            if len(chain) > 0:
                var world_m = Mat4()
                for ci in range(len(chain) - 1, -1, -1):
                    world_m = world_m.multiply(chain[ci])
                if not _crate_mat_is_identity(world_m):
                    scene.model.meshes[mi] = bake_mesh_instance(scene.model.meshes[mi], world_m)

        for ci_cam in range(len(scene.cameras)):
            var chain = List[Mat4]()
            var cur_p = cam_to_pid[ci_cam]
            var hops = 0
            while cur_p >= 0 and cur_p < len(paths) and hops < 32:
                var xf_opt = prim_xforms.get(cur_p)
                if xf_opt:
                    chain.append(xf_opt.value().compose())
                cur_p = Int(paths[cur_p].parent_idx)
                hops += 1
            if len(chain) > 0:
                var world_m = Mat4()
                for ci in range(len(chain) - 1, -1, -1):
                    world_m = world_m.multiply(chain[ci])
                if not _crate_mat_is_identity(world_m):
                    scene.cameras[ci_cam].position = world_m.transform_point(Vec3(0.0, 0.0, 0.0))

    return scene^


comptime USD_MAX_FILE_BYTES: Int = 256 * 1024 * 1024       # 256 MiB hard input cap
comptime USD_MAX_SECTIONS: Int = 64                        # Crate TOC sections cap
comptime USD_MAX_SECTION_BYTES: Int = 128 * 1024 * 1024    # 128 MiB per section cap
comptime USD_MAX_ZIP_ENTRIES: Int = 1024                   # USDZ archive entries cap
comptime USD_MAX_ZIP_ENTRY_BYTES: Int = 64 * 1024 * 1024   # 64 MiB per USDZ entry cap
comptime USD_MAX_USDZ_TOTAL_BYTES: Int = 256 * 1024 * 1024 # 256 MiB cumulative extracted bytes cap


def import_usdc(data: List[UInt8]) -> UsdScene:
    """Import a Pixar Crate `.usdc` binary (`PXR-USDC`) into `UsdScene`.

    Enforces strict bounded allocation caps (`USD_MAX_FILE_BYTES`, `USD_MAX_SECTIONS`,
    `USD_MAX_SECTION_BYTES`) directly at ingress to prevent fuzz/OOM DoS.
    """
    var scene = UsdScene()
    var n = len(data)
    if n < 96 or n > USD_MAX_FILE_BYTES or _r_str(data, 0, 8) != "PXR-USDC":
        return scene^
    var toc_off_u64 = _r_u64(data, 16)
    if toc_off_u64 < UInt64(88) or toc_off_u64 + UInt64(8) > UInt64(n):
        return scene^
    var toc_off = Int(toc_off_u64)
    var n_sec_u64 = _r_u64(data, toc_off)
    if n_sec_u64 == 0 or n_sec_u64 > UInt64(USD_MAX_SECTIONS):
        return scene^
    var n_sec = Int(n_sec_u64)
    if toc_off + 8 + n_sec * 32 > n:
        return scene^
    var cur = toc_off + 8
    var tok_s = 0; var tok_n = 0
    var fld_s = 0; var fld_n = 0
    var fs_s = 0; var fs_n = 0
    var path_s = 0; var path_n = 0
    var spec_s = 0; var spec_n = 0
    var has_tokens = False; var has_fields = False; var has_fsets = False; var has_paths = False; var has_specs = False

    for _ in range(n_sec):
        if cur + 32 > n:
            return scene^
        var name_end = 0
        while name_end < 16 and data[cur + name_end] != 0:
            name_end += 1
        var sname = _r_str(data, cur, name_end)
        var s_start_u64 = _r_u64(data, cur + 16)
        var s_size_u64 = _r_u64(data, cur + 24)
        cur += 32
        if s_size_u64 > UInt64(USD_MAX_SECTION_BYTES) or s_start_u64 > UInt64(n) or s_size_u64 > UInt64(n) - s_start_u64:
            return scene^
        var s_start = Int(s_start_u64)
        var s_size = Int(s_size_u64)
        if sname == "TOKENS":
            tok_s = s_start; tok_n = s_size; has_tokens = True
        elif sname == "FIELDS":
            fld_s = s_start; fld_n = s_size; has_fields = True
        elif sname == "FIELDSETS":
            fs_s = s_start; fs_n = s_size; has_fsets = True
        elif sname == "PATHS":
            path_s = s_start; path_n = s_size; has_paths = True
        elif sname == "SPECS":
            spec_s = s_start; spec_n = s_size; has_specs = True

    if has_tokens and has_fields and has_fsets and has_paths and has_specs:
        var decoded = _crate_decode_tables(
            data, tok_s, tok_n, fld_s, fld_n, fs_s, fs_n, path_s, path_n, spec_s, spec_n
        )
        if decoded.valid:
            return decoded^

    # Backward-compatible fallback for legacy ASCII-in-SPECS `.usdc` files
    if has_specs and spec_s >= 88 and spec_n > 0 and spec_s + spec_n <= len(data):
        var text = _r_str(data, spec_s, spec_n)
        var parsed = import_usda(text)
        if parsed.valid:
            parsed.format_tag = "usdc"
            return parsed^
    return scene^


def _usdz_basename(path: String) -> String:
    var slash = path.rfind("/").or_else(-1)
    var bslash = path.rfind("\\").or_else(-1)
    var cut = max(slash, bslash)
    if cut >= 0 and cut + 1 < path.byte_length():
        return String(path[byte=cut + 1:path.byte_length()])
    return path


def _usdz_is_texture_entry(name: String) -> Bool:
    var low = name.lower()
    return low.endswith(".png") or low.endswith(".jpg") or low.endswith(".jpeg") or low.endswith(".ktx2")


def _usdz_decode_texture_entry(name: String, payload: List[UInt8]) -> NativeTexture:
    var tex = NativeTexture()
    tex.encoded = payload.copy()
    var low = name.lower()
    if low.endswith(".ktx2") or is_ktx2_magic(payload):
        tex.mime = "image/ktx2"
        var k = decode_ktx2_gpu(payload, KTX2_TARGET_BC7)
        if k.valid:
            tex.width = k.width
            tex.height = k.height
            tex.gpu_vk_format = k.vk_format
            for mi in range(len(k.mips)):
                tex.gpu_mips.append(k.mips[mi].data.copy())
            tex.gpu_passthrough = True
    else:
        tex.mime = "image/png" if low.endswith(".png") else "image/jpeg"
        var img = decode_image_auto(payload)
        if img.width > 0 and img.height > 0 and len(img.pixels) == img.width * img.height:
            tex.width = img.width
            tex.height = img.height
            tex.pixels = img.pixels.copy()
    return tex^


def export_usdz(
    model: NativeModel,
    cameras: List[UsdCamera] = List[UsdCamera](),
    materials: List[FlmatAsset] = List[FlmatAsset](),
    skeletons: List[UsdSkeletonData] = List[UsdSkeletonData](),
    root_name: String = "scene.usdc",
    embedded_names: List[String] = List[String](),
    embedded_payloads: List[List[UInt8]] = List[List[UInt8]](),
) -> List[UInt8]:
    """Build a 64-byte-aligned Store-mode `.usdz` ZIP archive containing a `.usdc` root layer
    plus any optional embedded texture/asset entries (`.png`/`.jpg`/`.ktx2`)."""
    var inner = export_usdc(model, cameras, materials, skeletons)
    var entry_names = List[String]()
    var entry_data = List[List[UInt8]]()
    entry_names.append(root_name)
    entry_data.append(inner^)
    var n_extra = min(len(embedded_names), len(embedded_payloads))
    for i in range(n_extra):
        if embedded_names[i].byte_length() > 0 and len(embedded_payloads[i]) > 0:
            entry_names.append(embedded_names[i])
            entry_data.append(embedded_payloads[i].copy())

    var n_entries = len(entry_names)
    var local_offsets = List[UInt32](capacity=n_entries)
    var entry_crcs = List[UInt32](capacity=n_entries)
    var out = List[UInt8]()

    for ei in range(n_entries):
        var lfh_off = len(out)
        local_offsets.append(UInt32(lfh_off))
        ref payload = entry_data[ei]
        var crc = _crc32_ieee(payload)
        entry_crcs.append(crc)
        var fname = List[UInt8](entry_names[ei].as_bytes())
        # Align each entry's data payload to a 64-byte boundary per Apple/Pixar USDZ spec
        var base_end = lfh_off + 30 + len(fname)
        var pad_len = (64 - (base_end % 64)) % 64
        # Local File Header (PK\x03\x04)
        _w_u32(out, UInt32(0x04034B50))
        _w_u16(out, 20)  # version needed
        _w_u16(out, 0)   # flags
        _w_u16(out, 0)   # compression = 0 (Store, required by USDZ)
        _w_u16(out, 0); _w_u16(out, 0)
        _w_u32(out, crc)
        _w_u32(out, UInt32(len(payload)))
        _w_u32(out, UInt32(len(payload)))
        _w_u16(out, len(fname))
        _w_u16(out, pad_len)
        for b in fname:
            out.append(b)
        for _ in range(pad_len):
            out.append(UInt8(0))
        for k in range(len(payload)):
            out.append(payload[k])

    # Central Directory File Headers (PK\x01\x02)
    var cd_off = len(out)
    for ei in range(n_entries):
        var fname = List[UInt8](entry_names[ei].as_bytes())
        var psz = UInt32(len(entry_data[ei]))
        _w_u32(out, UInt32(0x02014B50))
        _w_u16(out, 20); _w_u16(out, 20); _w_u16(out, 0); _w_u16(out, 0)
        _w_u16(out, 0); _w_u16(out, 0)
        _w_u32(out, entry_crcs[ei])
        _w_u32(out, psz)
        _w_u32(out, psz)
        _w_u16(out, len(fname))
        _w_u16(out, 0); _w_u16(out, 0); _w_u16(out, 0); _w_u16(out, 0)
        _w_u32(out, UInt32(0))
        _w_u32(out, local_offsets[ei])
        for b in fname:
            out.append(b)
    var cd_size = len(out) - cd_off

    # End of Central Directory Record (PK\x05\x06)
    _w_u32(out, UInt32(0x06054B50))
    _w_u16(out, 0); _w_u16(out, 0)
    _w_u16(out, n_entries); _w_u16(out, n_entries)
    _w_u32(out, UInt32(cd_size))
    _w_u32(out, UInt32(cd_off))
    _w_u16(out, 0)
    return out^


def import_usdz(data: List[UInt8]) -> UsdScene:
    """Read a Store-mode `.usdz` ZIP archive with bounded allocation caps (`USD_MAX_FILE_BYTES`,
    `USD_MAX_ZIP_ENTRIES`, `USD_MAX_ZIP_ENTRY_BYTES`, `USD_MAX_USDZ_TOTAL_BYTES`), decode its root
    `.usdc`/`.usda` layer, and extract embedded texture entries into `UsdScene.model.textures`."""
    var scene = UsdScene()
    var n = len(data)
    if n < 30 or n > USD_MAX_FILE_BYTES or _r_u32(data, 0) != UInt32(0x04034B50):
        return scene^

    var root_slice = List[UInt8]()
    var has_root = False
    var tex_names = List[String]()
    var tex_payloads = List[List[UInt8]]()
    var total_extracted_bytes = 0

    # Walk all sequential Local File Headers (`PK\x03\x04`) with hard entry & size caps
    var cur = 0
    var iteration_guard = 0
    while cur + 30 <= n and _r_u32(data, cur) == UInt32(0x04034B50) and iteration_guard < USD_MAX_ZIP_ENTRIES:
        iteration_guard += 1
        var comp_method = _r_u16(data, cur + 8)
        var comp_size_u = _r_u32(data, cur + 18)
        var uncomp_size_u = _r_u32(data, cur + 22)
        var fname_len = _r_u16(data, cur + 26)
        var extra_len = _r_u16(data, cur + 28)
        if (
            comp_size_u > UInt32(USD_MAX_ZIP_ENTRY_BYTES)
            or uncomp_size_u > UInt32(USD_MAX_ZIP_ENTRY_BYTES)
            or fname_len > 4096
            or extra_len > 65535
        ):
            return scene^
        var comp_size = Int(comp_size_u)
        var uncomp_size = Int(uncomp_size_u)
        var name_off = cur + 30
        var data_off = name_off + fname_len + extra_len
        if comp_size < 0 or uncomp_size < 0 or data_off > n or comp_size > n - data_off:
            break
        if total_extracted_bytes + comp_size > USD_MAX_USDZ_TOTAL_BYTES:
            return scene^
        var ename = _r_str(data, name_off, fname_len)
        if comp_method == 0 and comp_size > 0:
            total_extracted_bytes += comp_size
            var slice = List[UInt8](capacity=comp_size)
            for i in range(comp_size):
                slice.append(data[data_off + i])
            var low = ename.lower()
            if not has_root and (
                low.endswith(".usdc")
                or low.endswith(".usda")
                or (comp_size >= 8 and _r_str(slice, 0, 8) == "PXR-USDC")
                or (comp_size >= 5 and _r_str(slice, 0, 5) == "#usda")
            ):
                root_slice = slice^
                has_root = True
            elif _usdz_is_texture_entry(ename):
                tex_names.append(ename)
                tex_payloads.append(slice^)
        cur = data_off + comp_size

    if not has_root:
        return scene^
    if len(root_slice) >= 8 and _r_str(root_slice, 0, 8) == "PXR-USDC":
        scene = import_usdc(root_slice)
    else:
        scene = import_usda(_r_str(root_slice, 0, len(root_slice)))
    if not scene.valid:
        return scene^
    scene.format_tag = "usdz"

    # Decode embedded `.png`/`.jpg`/`.ktx2` entries into `scene.model.textures` & bind onto meshes
    var tex_by_path = Dict[String, Int]()
    var tex_by_base = Dict[String, Int]()
    for ti in range(len(tex_names)):
        var tname = tex_names[ti]
        var tex = _usdz_decode_texture_entry(tname, tex_payloads[ti])
        var idx = len(scene.model.textures)
        scene.model.textures.append(tex^)
        scene.embedded_texture_paths.append(tname)
        tex_by_path[tname.lower()] = idx
        var base = _usdz_basename(tname).lower()
        if base not in tex_by_base:
            tex_by_base[base] = idx

    if len(scene.model.textures) > 0:
        for mi in range(len(scene.model.meshes)):
            var mname = scene.model.meshes[mi].material_name
            var mat_idx = -1
            for k in range(len(scene.materials)):
                if scene.materials[k].name == mname and mname.byte_length() > 0:
                    mat_idx = k
                    break
            if mat_idx < 0 and len(scene.materials) == 1:
                mat_idx = 0
            if mat_idx >= 0:
                ref mat = scene.materials[mat_idx]
                if mat.albedo_tex.rel_path.byte_length() > 0:
                    var k0 = mat.albedo_tex.rel_path.lower()
                    var hit = tex_by_path.get(k0, tex_by_base.get(_usdz_basename(k0), -1))
                    if hit >= 0:
                        scene.model.meshes[mi].texture = hit
                if mat.normal_tex.rel_path.byte_length() > 0:
                    var k1 = mat.normal_tex.rel_path.lower()
                    var hit = tex_by_path.get(k1, tex_by_base.get(_usdz_basename(k1), -1))
                    if hit >= 0:
                        scene.model.meshes[mi].normal_orm_texture = hit
                if mat.orm_tex.rel_path.byte_length() > 0:
                    var k2 = mat.orm_tex.rel_path.lower()
                    var hit = tex_by_path.get(k2, tex_by_base.get(_usdz_basename(k2), -1))
                    if hit >= 0:
                        scene.model.meshes[mi].orm_texture = hit
                if mat.emissive_tex.rel_path.byte_length() > 0:
                    var k3 = mat.emissive_tex.rel_path.lower()
                    var hit = tex_by_path.get(k3, tex_by_base.get(_usdz_basename(k3), -1))
                    if hit >= 0:
                        scene.model.meshes[mi].emissive_texture = hit
    return scene^


# ---------------------------------------------------------------------------
# 3. Binary FBX 7.x (`Kaydara FBX Binary  \x00\x1a\x00`) Exporter & Importer
#    Supports FBX 7.4 (32-bit offsets) & 7.5 (64-bit offsets), Pure-Mojo
#    RFC-1950/RFC-1951 zlib array decoding (`encoding=1`), `Properties70`
#    PBR materials, `LayerElementNormal`/`LayerElementUV`, and `Cluster`
#    skinning (`Indexes`/`Weights`/`TransformLink` + `Connections`).
# ---------------------------------------------------------------------------


def _adler32(data: List[UInt8]) -> UInt32:
    var s1 = UInt32(1)
    var s2 = UInt32(0)
    comptime MOD_ADLER: UInt32 = 65521
    for i in range(len(data)):
        s1 = (s1 + UInt32(data[i])) % MOD_ADLER
        s2 = (s2 + s1) % MOD_ADLER
    return (s2 << UInt32(16)) | s1


def fbx_deflate_zlib_stored(raw: List[UInt8]) -> List[UInt8]:
    """Encode raw bytes into a valid RFC-1950/RFC-1951 zlib stream (stored blocks + Adler-32)."""
    var out = List[UInt8](capacity=len(raw) + 16)
    # RFC-1950 header: CMF=0x78 (DEFLATE, 32K window), FLG=0x01 ((0x78*256+0x01)%31 == 0)
    out.append(UInt8(0x78))
    out.append(UInt8(0x01))
    var total = len(raw)
    if total == 0:
        out.append(UInt8(0x01))  # BFINAL=1, BTYPE=00 (stored)
        out.append(UInt8(0x00)); out.append(UInt8(0x00))
        out.append(UInt8(0xFF)); out.append(UInt8(0xFF))
    else:
        var off = 0
        while off < total:
            var chunk = min(65535, total - off)
            var is_final = off + chunk >= total
            out.append(UInt8(1 if is_final else 0))
            var clen = UInt16(chunk)
            var nlen = clen ^ UInt16(0xFFFF)
            out.append(UInt8(clen & UInt16(0xFF)))
            out.append(UInt8((clen >> UInt16(8)) & UInt16(0xFF)))
            out.append(UInt8(nlen & UInt16(0xFF)))
            out.append(UInt8((nlen >> UInt16(8)) & UInt16(0xFF)))
            for i in range(chunk):
                out.append(raw[off + i])
            off += chunk
    var adler = _adler32(raw)
    out.append(UInt8((adler >> UInt32(24)) & UInt32(0xFF)))
    out.append(UInt8((adler >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((adler >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8(adler & UInt32(0xFF)))
    return out^


def fbx_inflate_zlib(data: List[UInt8], start: Int, compressed_len: Int, expected_bytes: Int) -> List[UInt8]:
    """Decode an RFC-1950/RFC-1951 zlib-compressed FBX property array (`encoding=1`)."""
    if start < 0 or compressed_len <= 0 or start + compressed_len > len(data):
        return List[UInt8]()
    return inflate_zlib(data, start, expected_bytes, compressed_len)


def _fbx_begin_node(mut out: List[UInt8], name: String, num_props: Int, prop_list_len: Int) -> Int:
    var start = len(out)
    _w_u32(out, UInt32(0))  # end_offset placeholder
    _w_u32(out, UInt32(num_props))
    _w_u32(out, UInt32(prop_list_len))
    var nb = List[UInt8](name.as_bytes())
    out.append(UInt8(len(nb)))
    for b in nb:
        out.append(b)
    return start


def _fbx_end_node(mut out: List[UInt8], start: Int, has_children: Bool):
    if has_children:
        for _ in range(13):
            out.append(UInt8(0))
    var end_off = UInt32(len(out))
    out[start] = UInt8(end_off & UInt32(0xFF))
    out[start + 1] = UInt8((end_off >> UInt32(8)) & UInt32(0xFF))
    out[start + 2] = UInt8((end_off >> UInt32(16)) & UInt32(0xFF))
    out[start + 3] = UInt8((end_off >> UInt32(24)) & UInt32(0xFF))


def _fbx_prop_str(mut buf: List[UInt8], s: String):
    buf.append(UInt8(83))  # 'S'
    var sb = List[UInt8](s.as_bytes())
    _w_u32(buf, UInt32(len(sb)))
    for b in sb:
        buf.append(b)


def _fbx_prop_i64(mut buf: List[UInt8], v: Int64):
    buf.append(UInt8(76))  # 'L'
    _w_u64(buf, bitcast[DType.uint64](v))


def _fbx_prop_f64_array(mut buf: List[UInt8], vals: List[Float64], compress: Bool = False):
    buf.append(UInt8(100))  # 'd'
    _w_u32(buf, UInt32(len(vals)))
    if not compress:
        _w_u32(buf, UInt32(0))  # encoding = 0 (uncompressed)
        _w_u32(buf, UInt32(len(vals) * 8))
        for i in range(len(vals)):
            _w_f64(buf, vals[i])
    else:
        var raw = List[UInt8](capacity=len(vals) * 8)
        for i in range(len(vals)):
            _w_f64(raw, vals[i])
        var z = fbx_deflate_zlib_stored(raw)
        _w_u32(buf, UInt32(1))  # encoding = 1 (RFC-1950/RFC-1951 zlib)
        _w_u32(buf, UInt32(len(z)))
        for b in z:
            buf.append(b)


def _fbx_prop_i32_array(mut buf: List[UInt8], vals: List[Int32], compress: Bool = False):
    buf.append(UInt8(105))  # 'i'
    _w_u32(buf, UInt32(len(vals)))
    if not compress:
        _w_u32(buf, UInt32(0))  # encoding = 0 (uncompressed)
        _w_u32(buf, UInt32(len(vals) * 4))
        for i in range(len(vals)):
            _w_i32(buf, vals[i])
    else:
        var raw = List[UInt8](capacity=len(vals) * 4)
        for i in range(len(vals)):
            _w_i32(raw, vals[i])
        var z = fbx_deflate_zlib_stored(raw)
        _w_u32(buf, UInt32(1))  # encoding = 1 (RFC-1950/RFC-1951 zlib)
        _w_u32(buf, UInt32(len(z)))
        for b in z:
            buf.append(b)


def _fbx_prop_f64(mut buf: List[UInt8], v: Float64):
    buf.append(UInt8(68))  # 'D'
    _w_f64(buf, v)


def _fbx_emit_leaf(mut out: List[UInt8], name: String, num_props: Int, props: List[UInt8]):
    var st = _fbx_begin_node(out, name, num_props, len(props))
    for i in range(len(props)):
        out.append(props[i])
    _fbx_end_node(out, st, False)


def export_fbx_binary(
    model: NativeModel,
    cameras: List[UsdCamera] = List[UsdCamera](),
    materials: List[FlmatAsset] = List[FlmatAsset](),
    skeletons: List[UsdSkeletonData] = List[UsdSkeletonData](),
    compress_arrays: Bool = False,
) -> List[UInt8]:
    """Export `NativeModel` + cameras + materials + skeletons to Binary FBX 7.4 (`Kaydara FBX Binary`)."""
    var out = List[UInt8]()
    # 21-byte signature + \x00 + \x1a\x00 + 4-byte version 7400 = 27-byte FBX binary header
    _w_str(out, "Kaydara FBX Binary  ")
    out.append(UInt8(0x00)); out.append(UInt8(0x1A)); out.append(UInt8(0x00))
    _w_u32(out, UInt32(7400))

    var objs_st = _fbx_begin_node(out, "Objects", 0, 0)
    var oo_links = List[Tuple[Int64, Int64]]()
    var mat_name_to_uid = Dict[String, Int64]()

    # Geometry & Model nodes (with standard FBX 7.4 Int64 UIDs and Geometry -> Model OO links)
    for mi in range(len(model.meshes)):
        ref m = model.meshes[mi]
        var mname = m.name if m.name.byte_length() > 0 else "Mesh_" + String(mi)
        var geom_uid = Int64(10000 + mi)
        var model_uid = Int64(20000 + mi)
        var gprops = List[UInt8]()
        _fbx_prop_i64(gprops, geom_uid)
        _fbx_prop_str(gprops, mname)
        _fbx_prop_str(gprops, "Mesh")
        var gst = _fbx_begin_node(out, "Geometry", 3, len(gprops))
        for b in gprops:
            out.append(b)
        var verts = List[Float64](capacity=len(m.positions))
        for i in range(len(m.positions)):
            verts.append(Float64(m.positions[i]))
        var vp = List[UInt8]()
        _fbx_prop_f64_array(vp, verts, compress_arrays)
        _fbx_emit_leaf(out, "Vertices", 1, vp)

        # FBX PolygonVertexIndex encodes last vertex of each polygon as `-(idx + 1)` (~idx)
        var pvi = List[Int32](capacity=len(m.indices))
        var fc = len(m.indices) // 3
        for f in range(fc):
            pvi.append(Int32(m.indices[f * 3]))
            pvi.append(Int32(m.indices[f * 3 + 1]))
            pvi.append(Int32(-(m.indices[f * 3 + 2] + 1)))
        var ip = List[UInt8]()
        _fbx_prop_i32_array(ip, pvi, compress_arrays)
        _fbx_emit_leaf(out, "PolygonVertexIndex", 1, ip)

        if len(m.normals) >= m.vertex_count() * 3:
            var nrms = List[Float64](capacity=len(m.normals))
            for i in range(len(m.normals)):
                nrms.append(Float64(m.normals[i]))
            var np = List[UInt8]()
            _fbx_prop_f64_array(np, nrms, compress_arrays)
            _fbx_emit_leaf(out, "Normals", 1, np)

        if len(m.texcoords) >= m.vertex_count() * 2:
            var uvs = List[Float64](capacity=len(m.texcoords))
            for i in range(len(m.texcoords)):
                uvs.append(Float64(m.texcoords[i]))
            var up = List[UInt8]()
            _fbx_prop_f64_array(up, uvs, compress_arrays)
            _fbx_emit_leaf(out, "UV", 1, up)

        _fbx_end_node(out, gst, True)

        # Emit owning Model node so standard FBX Material -> Model -> Geometry OO graph round-trips cleanly
        var mdp = List[UInt8]()
        _fbx_prop_i64(mdp, model_uid)
        _fbx_prop_str(mdp, mname)
        _fbx_prop_str(mdp, "Mesh")
        _fbx_emit_leaf(out, "Model", 3, mdp)
        oo_links.append((geom_uid, model_uid))

    # Material nodes (with Int64 UID + standard FBX Properties70 PBR records)
    for mi in range(len(materials)):
        ref mat = materials[mi]
        var mat_uid = Int64(30000 + mi)
        if mat.name.byte_length() > 0:
            mat_name_to_uid[mat.name] = mat_uid
        var mp = List[UInt8]()
        _fbx_prop_i64(mp, mat_uid)
        _fbx_prop_str(mp, mat.name)
        _fbx_prop_str(mp, "")
        var mst = _fbx_begin_node(out, "Material", 3, len(mp))
        for b in mp:
            out.append(b)
        var p70 = _fbx_begin_node(out, "Properties70", 0, 0)
        var p_dc = List[UInt8]()
        _fbx_prop_str(p_dc, "DiffuseColor"); _fbx_prop_str(p_dc, "Color"); _fbx_prop_str(p_dc, ""); _fbx_prop_str(p_dc, "A")
        _fbx_prop_f64(p_dc, Float64(mat.base_color.x)); _fbx_prop_f64(p_dc, Float64(mat.base_color.y)); _fbx_prop_f64(p_dc, Float64(mat.base_color.z))
        _fbx_emit_leaf(out, "P", 7, p_dc)
        var p_rg = List[UInt8]()
        _fbx_prop_str(p_rg, "Roughness"); _fbx_prop_str(p_rg, "Number"); _fbx_prop_str(p_rg, ""); _fbx_prop_str(p_rg, "A")
        _fbx_prop_f64(p_rg, Float64(mat.roughness))
        _fbx_emit_leaf(out, "P", 5, p_rg)
        var p_mt = List[UInt8]()
        _fbx_prop_str(p_mt, "Metallic"); _fbx_prop_str(p_mt, "Number"); _fbx_prop_str(p_mt, ""); _fbx_prop_str(p_mt, "A")
        _fbx_prop_f64(p_mt, Float64(mat.metallic))
        _fbx_emit_leaf(out, "P", 5, p_mt)
        var p_em = List[UInt8]()
        _fbx_prop_str(p_em, "EmissiveColor"); _fbx_prop_str(p_em, "Color"); _fbx_prop_str(p_em, ""); _fbx_prop_str(p_em, "A")
        _fbx_prop_f64(p_em, Float64(mat.emissive.x)); _fbx_prop_f64(p_em, Float64(mat.emissive.y)); _fbx_prop_f64(p_em, Float64(mat.emissive.z))
        _fbx_emit_leaf(out, "P", 7, p_em)
        _fbx_end_node(out, p70, True)
        _fbx_end_node(out, mst, True)

    # Wire Material -> Model OO links for meshes whose `material_name` matches an exported Material
    for mi in range(len(model.meshes)):
        ref m = model.meshes[mi]
        if m.material_name.byte_length() > 0:
            var muid = mat_name_to_uid.get(m.material_name)
            if muid:
                oo_links.append((muid.value(), Int64(20000 + mi)))

    # Camera nodes
    for ci in range(len(cameras)):
        ref cam = cameras[ci]
        var cp = List[UInt8]()
        _fbx_prop_str(cp, cam.name)
        _fbx_prop_f64(cp, Float64(cam.position.x))
        _fbx_prop_f64(cp, Float64(cam.position.y))
        _fbx_prop_f64(cp, Float64(cam.position.z))
        _fbx_prop_f64(cp, Float64(cam.focal_length_mm))
        _fbx_emit_leaf(out, "Camera", 5, cp)

    # Skeleton Deformer nodes
    for si in range(len(skeletons)):
        ref sk = skeletons[si]
        var sp = List[UInt8]()
        _fbx_prop_str(sp, sk.name)
        var sst = _fbx_begin_node(out, "Deformer", 1, len(sp))
        for b in sp:
            out.append(b)
        for ji in range(len(sk.joints)):
            var jp = List[UInt8]()
            _fbx_prop_str(jp, sk.joints[ji])
            var t = sk.bind_translations[ji] if ji < len(sk.bind_translations) else Vec3()
            _fbx_prop_f64(jp, Float64(t.x))
            _fbx_prop_f64(jp, Float64(t.y))
            _fbx_prop_f64(jp, Float64(t.z))
            _fbx_emit_leaf(out, "SubDeformer", 4, jp)
        _fbx_end_node(out, sst, True)

    _fbx_end_node(out, objs_st, True)

    # Connections section (`C: "OO", child_uid, parent_uid`)
    if len(oo_links) > 0:
        var conn_st = _fbx_begin_node(out, "Connections", 0, 0)
        for li in range(len(oo_links)):
            var cp = List[UInt8]()
            _fbx_prop_str(cp, "OO")
            _fbx_prop_i64(cp, oo_links[li][0])
            _fbx_prop_i64(cp, oo_links[li][1])
            _fbx_emit_leaf(out, "C", 3, cp)
        _fbx_end_node(out, conn_st, True)

    # Root 13-byte null sentinel
    for _ in range(13):
        out.append(UInt8(0))
    return out^


def _fbx_clean_name(raw: String) -> String:
    """Strip Autodesk FBX `\\x00\\x01Class` namespace suffix from object names."""
    var n = raw.byte_length()
    var b = raw.as_bytes()
    for i in range(n):
        if b[i] == UInt8(0):
            return String(raw[byte=0:i])
    return raw


def _fbx_read_node_header(
    data: List[UInt8], pos: Int, is_75: Bool
) -> Tuple[Bool, Int, Int, Int, String, Int]:
    """Read an FBX 7.4 (13-byte) or 7.5 (25-byte) node header.

    Returns `(is_valid_non_null, end_off, num_props, prop_len, node_name, props_pos)`.
    """
    var hdr_len = 25 if is_75 else 13
    if pos + hdr_len > len(data):
        return (False, 0, 0, 0, String(), pos)
    var end_off: Int
    var num_props: Int
    var prop_len: Int
    var name_len: Int
    if is_75:
        end_off = Int(_r_u64(data, pos))
        num_props = Int(_r_u64(data, pos + 8))
        prop_len = Int(_r_u64(data, pos + 16))
        name_len = Int(data[pos + 24])
    else:
        end_off = Int(_r_u32(data, pos))
        num_props = Int(_r_u32(data, pos + 4))
        prop_len = Int(_r_u32(data, pos + 8))
        name_len = Int(data[pos + 12])
    if end_off == 0 and num_props == 0 and prop_len == 0 and name_len == 0:
        return (False, 0, 0, 0, String(), pos)
    var props_pos = pos + hdr_len + name_len
    if end_off <= pos or end_off > len(data) or props_pos + prop_len > end_off:
        return (False, 0, 0, 0, String(), pos)
    var node_name = _r_str(data, pos + hdr_len, name_len)
    return (True, end_off, num_props, prop_len, node_name^, props_pos)


def _fbx_read_str_prop(data: List[UInt8], mut pos: Int) -> Tuple[Bool, String]:
    if pos + 5 > len(data) or data[pos] != UInt8(83):
        return (False, String())
    var slen = Int(_r_u32(data, pos + 1))
    pos += 5
    if pos + slen > len(data):
        return (False, String())
    var s = _r_str(data, pos, slen)
    pos += slen
    return (True, s^)


def _fbx_read_i64_prop(data: List[UInt8], mut pos: Int) -> Tuple[Bool, Int64]:
    if pos >= len(data):
        return (False, Int64(0))
    var t = data[pos]
    if t == UInt8(76) and pos + 9 <= len(data):  # 'L' Int64
        var v = bitcast[DType.int64](_r_u64(data, pos + 1))
        pos += 9
        return (True, v)
    if t == UInt8(73) and pos + 5 <= len(data):  # 'I' Int32
        var v = Int64(_r_i32(data, pos + 1))
        pos += 5
        return (True, v)
    if t == UInt8(89) and pos + 3 <= len(data):  # 'Y' Int16
        var raw_u16 = UInt16(_r_u16(data, pos + 1))
        var v = Int64(bitcast[DType.int16](raw_u16))
        pos += 3
        return (True, v)
    return (False, Int64(0))


def _fbx_read_f64_prop(data: List[UInt8], mut pos: Int) -> Tuple[Bool, Float64]:
    if pos >= len(data):
        return (False, 0.0)
    var t = data[pos]
    if t == UInt8(68) and pos + 9 <= len(data):  # 'D' Float64
        var v = _r_f64(data, pos + 1)
        pos += 9
        return (True, v)
    if t == UInt8(70) and pos + 5 <= len(data):  # 'F' Float32
        var v = Float64(_r_f32(data, pos + 1))
        pos += 5
        return (True, v)
    if t == UInt8(73) and pos + 5 <= len(data):  # 'I' Int32
        var v = Float64(_r_i32(data, pos + 1))
        pos += 5
        return (True, v)
    if t == UInt8(76) and pos + 9 <= len(data):  # 'L' Int64
        var v = Float64(bitcast[DType.int64](_r_u64(data, pos + 1)))
        pos += 9
        return (True, v)
    if t == UInt8(89) and pos + 3 <= len(data):  # 'Y' Int16
        var raw_u16 = UInt16(_r_u16(data, pos + 1))
        var v = Float64(bitcast[DType.int16](raw_u16))
        pos += 3
        return (True, v)
    return (False, 0.0)


def _fbx_skip_prop(data: List[UInt8], mut pos: Int) -> Bool:
    if pos >= len(data):
        return False
    var t = data[pos]
    if t == UInt8(67):  # 'C' Bool (1B)
        if pos + 2 > len(data):
            return False
        pos += 2
        return True
    if t == UInt8(89):  # 'Y' Int16 (2B)
        if pos + 3 > len(data):
            return False
        pos += 3
        return True
    if t == UInt8(73) or t == UInt8(70):  # 'I' / 'F' (4B)
        if pos + 5 > len(data):
            return False
        pos += 5
        return True
    if t == UInt8(76) or t == UInt8(68):  # 'L' / 'D' (8B)
        if pos + 9 > len(data):
            return False
        pos += 9
        return True
    if t == UInt8(83) or t == UInt8(82):  # 'S' String / 'R' Raw
        if pos + 5 > len(data):
            return False
        var slen = Int(_r_u32(data, pos + 1))
        if pos + 5 + slen > len(data):
            return False
        pos += 5 + slen
        return True
    # Array types: 'f'(102), 'd'(100), 'l'(108), 'i'(105), 'b'(98)
    if t == UInt8(102) or t == UInt8(100) or t == UInt8(108) or t == UInt8(105) or t == UInt8(98):
        if pos + 13 > len(data):
            return False
        var blen = Int(_r_u32(data, pos + 9))
        if pos + 13 + blen > len(data):
            return False
        pos += 13 + blen
        return True
    return False


def _fbx_read_f64_arr_prop(data: List[UInt8], mut pos: Int) -> Tuple[Bool, List[Float32]]:
    var out = List[Float32]()
    if pos + 13 > len(data):
        return (False, out^)
    var tag = data[pos]
    if tag != UInt8(100) and tag != UInt8(102):  # 'd' (f64) or 'f' (f32)
        return (False, out^)
    var elem_size = 8 if tag == UInt8(100) else 4
    var cnt = Int(_r_u32(data, pos + 1))
    var enc = Int(_r_u32(data, pos + 5))
    var blen = Int(_r_u32(data, pos + 9))
    pos += 13
    if cnt < 0 or blen < 0 or pos + blen > len(data):
        return (False, out^)
    var expected = cnt * elem_size
    if enc == 0:
        if blen < expected:
            return (False, out^)
        out = List[Float32](capacity=cnt)
        if elem_size == 8:
            for i in range(cnt):
                out.append(Float32(_r_f64(data, pos + i * 8)))
        else:
            for i in range(cnt):
                out.append(_r_f32(data, pos + i * 4))
        pos += blen
        return (True, out^)
    if enc == 1:
        var raw = fbx_inflate_zlib(data, pos, blen, expected)
        pos += blen
        if len(raw) < expected:
            return (False, out^)
        out = List[Float32](capacity=cnt)
        if elem_size == 8:
            for i in range(cnt):
                out.append(Float32(_r_f64(raw, i * 8)))
        else:
            for i in range(cnt):
                out.append(_r_f32(raw, i * 4))
        return (True, out^)
    return (False, out^)


def _fbx_read_i32_arr_prop(data: List[UInt8], mut pos: Int) -> Tuple[Bool, List[Int]]:
    var out = List[Int]()
    if pos + 13 > len(data) or data[pos] != UInt8(105):  # 'i'
        return (False, out^)
    var cnt = Int(_r_u32(data, pos + 1))
    var enc = Int(_r_u32(data, pos + 5))
    var blen = Int(_r_u32(data, pos + 9))
    pos += 13
    if cnt < 0 or blen < 0 or pos + blen > len(data):
        return (False, out^)
    var expected = cnt * 4
    if enc == 0:
        if blen < expected:
            return (False, out^)
        out = List[Int](capacity=cnt)
        for i in range(cnt):
            out.append(Int(_r_i32(data, pos + i * 4)))
        pos += blen
        return (True, out^)
    if enc == 1:
        var raw = fbx_inflate_zlib(data, pos, blen, expected)
        pos += blen
        if len(raw) < expected:
            return (False, out^)
        out = List[Int](capacity=cnt)
        for i in range(cnt):
            out.append(Int(_r_i32(raw, i * 4)))
        return (True, out^)
    return (False, out^)


struct _FbxClusterData(Copyable, Movable):
    var uid: Int64
    var name: String
    var parent_skin_uid: Int64
    var indices: List[Int]
    var weights: List[Float32]
    var transform_link: List[Float32]

    def __init__(out self, uid: Int64 = 0, name: String = "Cluster", parent_skin_uid: Int64 = 0):
        self.uid = uid
        self.name = name
        self.parent_skin_uid = parent_skin_uid
        self.indices = List[Int]()
        self.weights = List[Float32]()
        self.transform_link = List[Float32]()


def _fbx_invert_4x4(m: List[Float32]) -> List[Float32]:
    """Invert a column-major 4x4 matrix (Gauss-Jordan), falling back to identity if singular."""
    var ident = List[Float32](length=16, fill=Float32(0.0))
    ident[0] = Float32(1.0); ident[5] = Float32(1.0); ident[10] = Float32(1.0); ident[15] = Float32(1.0)
    if len(m) < 16:
        return ident^
    # Build 4x8 augmented row-major matrix from column-major `m[col*4 + row]`
    var aug = List[Float64](length=32, fill=0.0)
    for r in range(4):
        for c in range(4):
            aug[r * 8 + c] = Float64(m[c * 4 + r])
        aug[r * 8 + 4 + r] = 1.0
    for col in range(4):
        var pivot_row = col
        var best = abs(aug[col * 8 + col])
        for r in range(col + 1, 4):
            var v = abs(aug[r * 8 + col])
            if v > best:
                best = v
                pivot_row = r
        if best < 1e-12:
            return ident^
        if pivot_row != col:
            for k in range(8):
                var tmp = aug[col * 8 + k]
                aug[col * 8 + k] = aug[pivot_row * 8 + k]
                aug[pivot_row * 8 + k] = tmp
        var inv_p = 1.0 / aug[col * 8 + col]
        for k in range(8):
            aug[col * 8 + k] *= inv_p
        for r in range(4):
            if r != col:
                var factor = aug[r * 8 + col]
                if factor != 0.0:
                    for k in range(8):
                        aug[r * 8 + k] -= factor * aug[col * 8 + k]
    var inv = List[Float32](length=16, fill=Float32(0.0))
    for r in range(4):
        for c in range(4):
            inv[c * 4 + r] = Float32(aug[r * 8 + 4 + c])
    return inv^


def _fbx_parse_cluster_children(
    data: List[UInt8],
    sub_cur: Int,
    c_end: Int,
    is_75: Bool,
    mut cl: _FbxClusterData,
):
    var sc = sub_cur
    while sc < c_end:
        var sh = _fbx_read_node_header(data, sc, is_75)
        if not sh[0] or sh[1] > c_end:
            break
        var sname = sh[4]
        var sp = sh[5]
        if sname == "Indexes":
            var arr = _fbx_read_i32_arr_prop(data, sp)
            if arr[0]:
                cl.indices = arr[1].copy()
        elif sname == "Weights":
            var arr = _fbx_read_f64_arr_prop(data, sp)
            if arr[0]:
                cl.weights = arr[1].copy()
        elif sname == "TransformLink" or (sname == "Transform" and len(cl.transform_link) == 0):
            var arr = _fbx_read_f64_arr_prop(data, sp)
            if arr[0] and len(arr[1]) >= 16:
                cl.transform_link = arr[1].copy()
        sc = sh[1]


def _fbx_parse_material_props70(
    data: List[UInt8], sub_cur: Int, c_end: Int, is_75: Bool, mut mat: FlmatAsset
) -> Bool:
    """Parse Autodesk FBX `Properties70` child records (`P`) into `FlmatAsset`."""
    var found_any = False
    var sc = sub_cur
    while sc < c_end:
        var sh = _fbx_read_node_header(data, sc, is_75)
        if not sh[0] or sh[1] > c_end:
            break
        if sh[4] == "Properties70":
            var pc = sh[5] + sh[3]
            while pc < sh[1]:
                var ph = _fbx_read_node_header(data, pc, is_75)
                if not ph[0] or ph[1] > sh[1]:
                    break
                if ph[4] == "P" and ph[2] >= 5:
                    var pp = ph[5]
                    var pname = _fbx_read_str_prop(data, pp)
                    if pname[0]:
                        # Skip type1, type2, flags strings (3 properties)
                        var ok_skip = _fbx_skip_prop(data, pp) and _fbx_skip_prop(data, pp) and _fbx_skip_prop(data, pp)
                        if ok_skip:
                            var key = pname[1]
                            if key == "DiffuseColor" or key == "BaseColor" or key == "Diffuse":
                                var r = _fbx_read_f64_prop(data, pp)
                                var g = _fbx_read_f64_prop(data, pp)
                                var b = _fbx_read_f64_prop(data, pp)
                                if r[0] and g[0] and b[0]:
                                    mat.base_color = Vec3(Float32(r[1]), Float32(g[1]), Float32(b[1]))
                                    found_any = True
                            elif key == "EmissiveColor" or key == "Emissive":
                                var r = _fbx_read_f64_prop(data, pp)
                                var g = _fbx_read_f64_prop(data, pp)
                                var b = _fbx_read_f64_prop(data, pp)
                                if r[0] and g[0] and b[0]:
                                    mat.emissive = Vec3(Float32(r[1]), Float32(g[1]), Float32(b[1]))
                                    found_any = True
                            elif key == "RoughnessFactor" or key == "Roughness":
                                var rv = _fbx_read_f64_prop(data, pp)
                                if rv[0]:
                                    mat.roughness = Float32(max(0.0, min(1.0, rv[1])))
                                    found_any = True
                            elif key == "Metalness" or key == "Metallic" or key == "MetalnessFactor":
                                var mv = _fbx_read_f64_prop(data, pp)
                                if mv[0]:
                                    mat.metallic = Float32(max(0.0, min(1.0, mv[1])))
                                    found_any = True
                pc = ph[1]
        sc = sh[1]
    return found_any


@fieldwise_init
struct _FbxOpConn(Copyable, Movable):
    var child_uid: Int64
    var parent_uid: Int64
    var prop_name: String


@fieldwise_init
struct _FbxModelNode(Copyable, Movable):
    var uid: Int64
    var name: String
    var translation: Vec3
    var rotation_deg: Vec3
    var scale: Vec3


def _fbx_parse_model_trs(
    data: List[UInt8], sub_cur: Int, c_end: Int, is_75: Bool, mut node: _FbxModelNode
):
    var sc = sub_cur
    while sc < c_end:
        var sh = _fbx_read_node_header(data, sc, is_75)
        if not sh[0] or sh[1] > c_end:
            break
        if sh[4] == "Properties70":
            var pc = sh[5] + sh[3]
            while pc < sh[1]:
                var ph = _fbx_read_node_header(data, pc, is_75)
                if not ph[0] or ph[1] > sh[1]:
                    break
                if ph[4] == "P" and ph[2] >= 7:
                    var pp = ph[5]
                    var pname = _fbx_read_str_prop(data, pp)
                    if pname[0]:
                        var ok_skip = _fbx_skip_prop(data, pp) and _fbx_skip_prop(data, pp) and _fbx_skip_prop(data, pp)
                        if ok_skip:
                            var x = _fbx_read_f64_prop(data, pp)
                            var y = _fbx_read_f64_prop(data, pp)
                            var z = _fbx_read_f64_prop(data, pp)
                            if x[0] and y[0] and z[0]:
                                var v = Vec3(Float32(x[1]), Float32(y[1]), Float32(z[1]))
                                if pname[1] == "Lcl Translation":
                                    node.translation = v
                                elif pname[1] == "Lcl Rotation":
                                    node.rotation_deg = v
                                elif pname[1] == "Lcl Scaling":
                                    node.scale = v
                pc = ph[1]
        sc = sh[1]


def _fbx_resolve_layer_elem(
    vals: List[Float32],
    idxs: List[Int],
    stride: Int,
    mapping: String,
    reference: String,
    ctrl_pt: Int,
    poly_vert_idx: Int,
    poly_idx: Int,
) -> Tuple[Bool, Int]:
    """Resolves the starting float index in `vals` for a given `(ctrl_pt, poly_vert_idx, poly_idx)`."""
    if len(vals) < stride:
        return (False, 0)
    var elem_idx: Int
    if mapping == "AllSame":
        elem_idx = 0
    elif mapping == "ByPolygon":
        elem_idx = poly_idx
    elif mapping == "ByPolygonVertex":
        elem_idx = poly_vert_idx
    else:
        # Default: ByControlPoint
        elem_idx = ctrl_pt
    if reference == "IndexToDirect" or reference == "Index":
        if elem_idx < 0 or elem_idx >= len(idxs):
            return (False, 0)
        elem_idx = idxs[elem_idx]
    var base = elem_idx * stride
    if base < 0 or base + stride > len(vals):
        return (False, 0)
    return (True, base)


def import_fbx_binary(data: List[UInt8]) -> UsdScene:
    """Import a Binary FBX 7.4/7.5 (`Kaydara FBX Binary`) file into `UsdScene`.

    Supports `LayerElementNormal`/`LayerElementUV` `MappingInformationType` (`ByControlPoint`,
    `ByPolygonVertex`, `ByPolygon`, `AllSame`) + `ReferenceInformationType` (`Direct`,
    `IndexToDirect`) + `NormalsIndex`/`UVIndex`, `Texture` -> `FlmatAsset.*_tex` wiring via
    `OP` Connections, `Model` TRS node hierarchies, and multi-skin `Cluster` skinning.
    """
    var scene = UsdScene()
    if len(data) < 27 or _r_str(data, 0, 20) != "Kaydara FBX Binary  ":
        return scene^
    var version = Int(_r_u32(data, 23))
    if version < 7000 or version > 7900:
        return scene^
    var is_75 = version >= 7500
    scene.valid = True
    scene.format_tag = "fbx"

    var geom_uid_to_mesh = Dict[Int64, Int]()
    var mesh_vert_to_ctrl = List[List[Int]]()
    var mat_uid_to_idx = Dict[Int64, Int]()
    var tex_uid_to_path = Dict[Int64, String]()
    var model_nodes = List[_FbxModelNode]()
    var model_uid_to_idx = Dict[Int64, Int]()
    var skin_uid_to_name = Dict[Int64, String]()
    var clusters = List[_FbxClusterData]()
    var conn_child_to_parent = Dict[Int64, Int64]()
    var conn_oo_children = List[Tuple[Int64, Int64]]()
    var conn_op = List[_FbxOpConn]()

    var pos = 27
    while pos < len(data):
        var h = _fbx_read_node_header(data, pos, is_75)
        if not h[0]:
            break
        var end_off = h[1]
        var prop_len = h[3]
        var node_name = h[4]
        var child_pos = h[5] + prop_len

        if node_name == "Objects":
            var c = child_pos
            while c < end_off:
                var ch = _fbx_read_node_header(data, c, is_75)
                if not ch[0] or ch[1] > end_off:
                    break
                var c_end = ch[1]
                var c_np = ch[2]
                var c_pl = ch[3]
                var cname = ch[4]
                var pcur = ch[5]
                var sub_cur = pcur + c_pl

                if cname == "Geometry":
                    var mesh = NativeMesh()
                    var geom_uid = Int64(0)
                    var u0 = _fbx_read_i64_prop(data, pcur)
                    if u0[0]:
                        geom_uid = u0[1]
                    var nm = _fbx_read_str_prop(data, pcur)
                    if nm[0]:
                        mesh.name = _fbx_clean_name(nm[1])

                    var raw_positions = List[Float32]()
                    var tri_ctrl_pts = List[Int]()
                    var tri_poly_verts = List[Int]()
                    var tri_poly_ids = List[Int]()
                    var raw_normals = List[Float32]()
                    var raw_norm_idx = List[Int]()
                    var norm_map = String("ByControlPoint")
                    var norm_ref = String("Direct")
                    var raw_uvs = List[Float32]()
                    var raw_uv_idx = List[Int]()
                    var uv_map = String("ByControlPoint")
                    var uv_ref = String("Direct")

                    var sc = sub_cur
                    while sc < c_end:
                        var sh = _fbx_read_node_header(data, sc, is_75)
                        if not sh[0] or sh[1] > c_end:
                            break
                        var sname = sh[4]
                        var sp = sh[5]
                        var s_sub = sp + sh[3]
                        if sname == "Vertices":
                            var arr = _fbx_read_f64_arr_prop(data, sp)
                            if arr[0]:
                                raw_positions = arr[1].copy()
                        elif sname == "PolygonVertexIndex":
                            var arr = _fbx_read_i32_arr_prop(data, sp)
                            if arr[0]:
                                var poly_ctrl = List[Int]()
                                var poly_pv = List[Int]()
                                var poly_id = 0
                                for ii in range(len(arr[1])):
                                    var v = arr[1][ii]
                                    if v < 0:
                                        poly_ctrl.append((-v) - 1)
                                        poly_pv.append(ii)
                                        for k in range(1, len(poly_ctrl) - 1):
                                            tri_ctrl_pts.append(poly_ctrl[0])
                                            tri_ctrl_pts.append(poly_ctrl[k])
                                            tri_ctrl_pts.append(poly_ctrl[k + 1])
                                            tri_poly_verts.append(poly_pv[0])
                                            tri_poly_verts.append(poly_pv[k])
                                            tri_poly_verts.append(poly_pv[k + 1])
                                            tri_poly_ids.append(poly_id)
                                            tri_poly_ids.append(poly_id)
                                            tri_poly_ids.append(poly_id)
                                        poly_ctrl.clear()
                                        poly_pv.clear()
                                        poly_id += 1
                                    else:
                                        poly_ctrl.append(v)
                                        poly_pv.append(ii)
                        elif sname == "Normals":
                            var arr = _fbx_read_f64_arr_prop(data, sp)
                            if arr[0]:
                                raw_normals = arr[1].copy()
                        elif sname == "UV":
                            var arr = _fbx_read_f64_arr_prop(data, sp)
                            if arr[0]:
                                raw_uvs = arr[1].copy()
                        elif sname == "LayerElementNormal":
                            var lc = s_sub
                            while lc < sh[1]:
                                var lh = _fbx_read_node_header(data, lc, is_75)
                                if not lh[0] or lh[1] > sh[1]:
                                    break
                                var lp = lh[5]
                                if lh[4] == "MappingInformationType":
                                    var st = _fbx_read_str_prop(data, lp)
                                    if st[0]:
                                        norm_map = st[1]
                                elif lh[4] == "ReferenceInformationType":
                                    var st = _fbx_read_str_prop(data, lp)
                                    if st[0]:
                                        norm_ref = st[1]
                                elif lh[4] == "Normals":
                                    var arr = _fbx_read_f64_arr_prop(data, lp)
                                    if arr[0]:
                                        raw_normals = arr[1].copy()
                                elif lh[4] == "NormalsIndex":
                                    var arr = _fbx_read_i32_arr_prop(data, lp)
                                    if arr[0]:
                                        raw_norm_idx = arr[1].copy()
                                lc = lh[1]
                        elif sname == "LayerElementUV":
                            var lc = s_sub
                            while lc < sh[1]:
                                var lh = _fbx_read_node_header(data, lc, is_75)
                                if not lh[0] or lh[1] > sh[1]:
                                    break
                                var lp = lh[5]
                                if lh[4] == "MappingInformationType":
                                    var st = _fbx_read_str_prop(data, lp)
                                    if st[0]:
                                        uv_map = st[1]
                                elif lh[4] == "ReferenceInformationType":
                                    var st = _fbx_read_str_prop(data, lp)
                                    if st[0]:
                                        uv_ref = st[1]
                                elif lh[4] == "UV":
                                    var arr = _fbx_read_f64_arr_prop(data, lp)
                                    if arr[0]:
                                        raw_uvs = arr[1].copy()
                                elif lh[4] == "UVIndex":
                                    var arr = _fbx_read_i32_arr_prop(data, lp)
                                    if arr[0]:
                                        raw_uv_idx = arr[1].copy()
                                lc = lh[1]
                        sc = sh[1]

                    var n_ctrl = len(raw_positions) // 3
                    var has_nrm = len(raw_normals) >= 3
                    var has_uv = len(raw_uvs) >= 2
                    var need_corner_split = (
                        (has_nrm and (norm_map == "ByPolygonVertex" or norm_map == "ByPolygon"))
                        or (has_uv and (uv_map == "ByPolygonVertex" or uv_map == "ByPolygon"))
                    )
                    var vert_to_ctrl = List[Int]()

                    if need_corner_split and len(tri_ctrl_pts) > 0:
                        # Split vertices per distinct (ctrl_pt, normal_idx, uv_idx) corner to preserve UV seams & hard edges
                        var corner_map = Dict[String, Int]()
                        var n_corners = len(tri_ctrl_pts)
                        for ci in range(n_corners):
                            var cp = tri_ctrl_pts[ci]
                            var pvi = tri_poly_verts[ci]
                            var pid = tri_poly_ids[ci]
                            var nr = _fbx_resolve_layer_elem(raw_normals, raw_norm_idx, 3, norm_map, norm_ref, cp, pvi, pid) if has_nrm else (False, -1)
                            var ur = _fbx_resolve_layer_elem(raw_uvs, raw_uv_idx, 2, uv_map, uv_ref, cp, pvi, pid) if has_uv else (False, -1)
                            var key = String(cp) + ":" + String(nr[1] if nr[0] else -1) + ":" + String(ur[1] if ur[0] else -1)
                            var hit = corner_map.get(key)
                            if hit:
                                mesh.indices.append(hit.value())
                            else:
                                var v_idx = len(mesh.positions) // 3
                                corner_map[key] = v_idx
                                vert_to_ctrl.append(cp)
                                if cp >= 0 and cp < n_ctrl:
                                    mesh.positions.append(raw_positions[cp * 3])
                                    mesh.positions.append(raw_positions[cp * 3 + 1])
                                    mesh.positions.append(raw_positions[cp * 3 + 2])
                                else:
                                    mesh.positions.append(Float32(0.0)); mesh.positions.append(Float32(0.0)); mesh.positions.append(Float32(0.0))
                                if has_nrm:
                                    if nr[0]:
                                        mesh.normals.append(raw_normals[nr[1]])
                                        mesh.normals.append(raw_normals[nr[1] + 1])
                                        mesh.normals.append(raw_normals[nr[1] + 2])
                                    else:
                                        mesh.normals.append(Float32(0.0)); mesh.normals.append(Float32(1.0)); mesh.normals.append(Float32(0.0))
                                if has_uv:
                                    if ur[0]:
                                        mesh.texcoords.append(raw_uvs[ur[1]])
                                        mesh.texcoords.append(raw_uvs[ur[1] + 1])
                                    else:
                                        mesh.texcoords.append(Float32(0.0)); mesh.texcoords.append(Float32(0.0))
                                mesh.indices.append(v_idx)
                    else:
                        mesh.positions = raw_positions^
                        mesh.indices = tri_ctrl_pts^
                        for v in range(n_ctrl):
                            vert_to_ctrl.append(v)
                        if has_nrm:
                            if norm_map == "ByControlPoint" and (norm_ref == "Direct" or len(raw_norm_idx) == 0):
                                mesh.normals = raw_normals^
                            else:
                                mesh.normals = List[Float32](capacity=n_ctrl * 3)
                                for v in range(n_ctrl):
                                    var nr = _fbx_resolve_layer_elem(raw_normals, raw_norm_idx, 3, norm_map, norm_ref, v, v, 0)
                                    if nr[0]:
                                        mesh.normals.append(raw_normals[nr[1]])
                                        mesh.normals.append(raw_normals[nr[1] + 1])
                                        mesh.normals.append(raw_normals[nr[1] + 2])
                                    else:
                                        mesh.normals.append(Float32(0.0)); mesh.normals.append(Float32(1.0)); mesh.normals.append(Float32(0.0))
                        if has_uv:
                            if uv_map == "ByControlPoint" and (uv_ref == "Direct" or len(raw_uv_idx) == 0):
                                mesh.texcoords = raw_uvs^
                            else:
                                mesh.texcoords = List[Float32](capacity=n_ctrl * 2)
                                for v in range(n_ctrl):
                                    var ur = _fbx_resolve_layer_elem(raw_uvs, raw_uv_idx, 2, uv_map, uv_ref, v, v, 0)
                                    if ur[0]:
                                        mesh.texcoords.append(raw_uvs[ur[1]])
                                        mesh.texcoords.append(raw_uvs[ur[1] + 1])
                                    else:
                                        mesh.texcoords.append(Float32(0.0)); mesh.texcoords.append(Float32(0.0))

                    var mesh_idx = len(scene.model.meshes)
                    if geom_uid != Int64(0):
                        geom_uid_to_mesh[geom_uid] = mesh_idx
                    mesh_vert_to_ctrl.append(vert_to_ctrl^)
                    scene.model.meshes.append(mesh^)
                elif cname == "Material":
                    var p0 = pcur
                    var u0 = _fbx_read_i64_prop(data, p0)
                    var m_nm = _fbx_read_str_prop(data, p0)
                    var mat = FlmatAsset(_fbx_clean_name(m_nm[1]) if m_nm[0] else "Material")
                    var parsed_p70 = False
                    if sub_cur < c_end:
                        parsed_p70 = _fbx_parse_material_props70(data, sub_cur, c_end, is_75, mat)
                    if not parsed_p70 and not u0[0] and c_np >= 6:
                        var r = _fbx_read_f64_prop(data, p0)
                        var g = _fbx_read_f64_prop(data, p0)
                        var b = _fbx_read_f64_prop(data, p0)
                        var rough = _fbx_read_f64_prop(data, p0)
                        var metal = _fbx_read_f64_prop(data, p0)
                        mat.base_color = Vec3(Float32(r[1]), Float32(g[1]), Float32(b[1]))
                        mat.roughness = Float32(rough[1])
                        mat.metallic = Float32(metal[1])
                    var midx = len(scene.materials)
                    if u0[0] and u0[1] != Int64(0):
                        mat_uid_to_idx[u0[1]] = midx
                    scene.materials.append(mat^)
                elif cname == "Texture":
                    var p0 = pcur
                    var u0 = _fbx_read_i64_prop(data, p0)
                    var t_uid = u0[1] if u0[0] else Int64(0)
                    var rel_file = String()
                    var abs_file = String()
                    var sc = sub_cur
                    while sc < c_end:
                        var sh = _fbx_read_node_header(data, sc, is_75)
                        if not sh[0] or sh[1] > c_end:
                            break
                        var sp = sh[5]
                        if sh[4] == "RelativeFilename":
                            var st = _fbx_read_str_prop(data, sp)
                            if st[0]:
                                rel_file = st[1]
                        elif sh[4] == "FileName":
                            var st = _fbx_read_str_prop(data, sp)
                            if st[0]:
                                abs_file = st[1]
                        sc = sh[1]
                    var chosen = rel_file if rel_file.byte_length() > 0 else abs_file
                    if t_uid != Int64(0) and chosen.byte_length() > 0:
                        tex_uid_to_path[t_uid] = chosen
                elif cname == "Model":
                    var p0 = pcur
                    var u0 = _fbx_read_i64_prop(data, p0)
                    var m_nm = _fbx_read_str_prop(data, p0)
                    if u0[0] and u0[1] != Int64(0):
                        var mn = _FbxModelNode(
                            u0[1],
                            _fbx_clean_name(m_nm[1]) if m_nm[0] else "Node",
                            Vec3(0, 0, 0),
                            Vec3(0, 0, 0),
                            Vec3(1, 1, 1),
                        )
                        if sub_cur < c_end:
                            _fbx_parse_model_trs(data, sub_cur, c_end, is_75, mn)
                        model_uid_to_idx[u0[1]] = len(model_nodes)
                        model_nodes.append(mn^)
                elif cname == "Camera" and c_np >= 5:
                    var c_nm = _fbx_read_str_prop(data, pcur)
                    var cx = _fbx_read_f64_prop(data, pcur)
                    var cy = _fbx_read_f64_prop(data, pcur)
                    var cz = _fbx_read_f64_prop(data, pcur)
                    var fl = _fbx_read_f64_prop(data, pcur)
                    scene.cameras.append(
                        UsdCamera(
                            _fbx_clean_name(c_nm[1]),
                            Vec3(Float32(cx[1]), Float32(cy[1]), Float32(cz[1])),
                            Float32(fl[1]),
                        )
                    )
                elif cname == "Deformer":
                    var d_uid = Int64(0)
                    var du = _fbx_read_i64_prop(data, pcur)
                    if du[0]:
                        d_uid = du[1]
                    var d_nm = _fbx_read_str_prop(data, pcur)
                    var d_cls = _fbx_read_str_prop(data, pcur)
                    var clean_dname = _fbx_clean_name(d_nm[1]) if d_nm[0] else "Deformer"
                    var cls_tag = d_cls[1] if d_cls[0] else ""
                    if cls_tag == "Cluster":
                        var cl = _FbxClusterData(d_uid, clean_dname, Int64(0))
                        _fbx_parse_cluster_children(data, sub_cur, c_end, is_75, cl)
                        clusters.append(cl^)
                    else:
                        if d_uid != Int64(0):
                            skin_uid_to_name[d_uid] = clean_dname
                        var skel = UsdSkeletonData(clean_dname)
                        var sc = sub_cur
                        while sc < c_end:
                            var sh = _fbx_read_node_header(data, sc, is_75)
                            if not sh[0] or sh[1] > c_end:
                                break
                            var sname = sh[4]
                            var sp = sh[5]
                            var s_sub = sp + sh[3]
                            if sname == "SubDeformer" and sh[2] >= 4:
                                var jnm = _fbx_read_str_prop(data, sp)
                                var jx = _fbx_read_f64_prop(data, sp)
                                var jy = _fbx_read_f64_prop(data, sp)
                                var jz = _fbx_read_f64_prop(data, sp)
                                skel.joints.append(_fbx_clean_name(jnm[1]))
                                skel.bind_translations.append(
                                    Vec3(Float32(jx[1]), Float32(jy[1]), Float32(jz[1]))
                                )
                            elif sname == "Cluster":
                                var cu = _fbx_read_i64_prop(data, sp)
                                var cnm = _fbx_read_str_prop(data, sp)
                                var cl = _FbxClusterData(
                                    cu[1] if cu[0] else Int64(0),
                                    _fbx_clean_name(cnm[1]) if cnm[0] else "Cluster",
                                    d_uid,
                                )
                                _fbx_parse_cluster_children(data, s_sub, sh[1], is_75, cl)
                                clusters.append(cl^)
                            sc = sh[1]
                        if len(skel.joints) > 0:
                            scene.skeletons.append(skel^)
                c = c_end
        elif node_name == "Connections":
            var c = child_pos
            while c < end_off:
                var ch = _fbx_read_node_header(data, c, is_75)
                if not ch[0] or ch[1] > end_off:
                    break
                if ch[4] == "C" and ch[2] >= 3:
                    var cp = ch[5]
                    var ctype = _fbx_read_str_prop(data, cp)
                    var child_u = _fbx_read_i64_prop(data, cp)
                    var parent_u = _fbx_read_i64_prop(data, cp)
                    if ctype[0] and child_u[0] and parent_u[0]:
                        if ctype[1] == "OP" and ch[2] >= 4:
                            var prop_nm = _fbx_read_str_prop(data, cp)
                            if prop_nm[0]:
                                conn_op.append(_FbxOpConn(child_u[1], parent_u[1], prop_nm[1]))
                        else:
                            conn_child_to_parent[child_u[1]] = parent_u[1]
                            conn_oo_children.append((child_u[1], parent_u[1]))
                c = ch[1]
        pos = end_off

    # Wire Texture -> Material OP connections onto FlmatAsset.*_tex
    for ci in range(len(conn_op)):
        ref op = conn_op[ci]
        var tpath_opt = tex_uid_to_path.get(op.child_uid)
        var midx_opt = mat_uid_to_idx.get(op.parent_uid)
        if tpath_opt and midx_opt:
            var midx = midx_opt.value()
            var tref = AssetRef.from_path(tpath_opt.value(), ASSET_KIND_TEXTURE)
            var pn = op.prop_name
            if pn == "DiffuseColor" or pn == "BaseColor" or pn == "Albedo" or pn == "Diffuse":
                scene.materials[midx].albedo_tex = tref^
            elif pn == "NormalMap" or pn == "Bump":
                scene.materials[midx].normal_tex = tref^
            elif pn == "Roughness" or pn == "RoughnessFactor" or pn == "Metallic" or pn == "Metalness" or pn == "AmbientOcclusion" or pn == "ShininessExponent":
                scene.materials[midx].orm_tex = tref^
            elif pn == "EmissiveColor" or pn == "Emissive":
                scene.materials[midx].emissive_tex = tref^

    # Materialize Model TRS node hierarchy into NativeModel.nodes
    var model_uid_to_native_node = Dict[Int64, Int]()
    comptime _DEG2RAD: Float32 = Float32(0.017453292519943295)
    for mi in range(len(model_nodes)):
        ref mn = model_nodes[mi]
        var node = NativeNode()
        node.name = mn.name
        node.translation = mn.translation
        node.base_translation = mn.translation
        var rot = Quat.from_euler(
            mn.rotation_deg.x * _DEG2RAD,
            mn.rotation_deg.y * _DEG2RAD,
            mn.rotation_deg.z * _DEG2RAD,
        )
        node.rotation = rot
        node.base_rotation = rot
        node.scale = mn.scale
        node.base_scale = mn.scale
        var nidx = len(scene.model.nodes)
        model_uid_to_native_node[mn.uid] = nidx
        scene.model.nodes.append(node^)
    var model_uid_to_meshes = Dict[Int64, List[Int]]()
    var model_uid_to_mat = Dict[Int64, Int]()
    for oi in range(len(conn_oo_children)):
        var ch_u = conn_oo_children[oi][0]
        var par_u = conn_oo_children[oi][1]
        var ch_n = model_uid_to_native_node.get(ch_u)
        var par_n = model_uid_to_native_node.get(par_u)
        if ch_n and par_n:
            scene.model.nodes[par_n.value()].children.append(ch_n.value())
        var g_m = geom_uid_to_mesh.get(ch_u)
        if g_m and par_n:
            scene.model.nodes[par_n.value()].mesh = g_m.value()
            var ml_opt = model_uid_to_meshes.get(par_u)
            if ml_opt:
                var ml = ml_opt.value().copy()
                ml.append(g_m.value())
                model_uid_to_meshes[par_u] = ml^
            else:
                var ml = List[Int]()
                ml.append(g_m.value())
                model_uid_to_meshes[par_u] = ml^
        var mat_i = mat_uid_to_idx.get(ch_u)
        if mat_i and par_n:
            model_uid_to_mat[par_u] = mat_i.value()
        # Direct Material -> Geometry OO fallback
        var par_gm = geom_uid_to_mesh.get(par_u)
        if mat_i and par_gm:
            var midx = mat_i.value()
            var gidx = par_gm.value()
            if midx >= 0 and midx < len(scene.materials) and gidx >= 0 and gidx < len(scene.model.meshes):
                scene.model.meshes[gidx].material_name = scene.materials[midx].name
                scene.model.meshes[gidx].roughness = scene.materials[midx].roughness
                scene.model.meshes[gidx].metallic = scene.materials[midx].metallic

    # Wire standard FBX `Material -> Model -> Geometry` OO bindings onto `NativeMesh.material_name`
    for mi in range(len(model_nodes)):
        var m_uid = model_nodes[mi].uid
        var mat_opt = model_uid_to_mat.get(m_uid)
        var mlist_opt = model_uid_to_meshes.get(m_uid)
        if mat_opt and mlist_opt:
            var midx = mat_opt.value()
            if midx >= 0 and midx < len(scene.materials):
                ref mat = scene.materials[midx]
                ref mlist = mlist_opt.value()
                for k in range(len(mlist)):
                    var gidx = mlist[k]
                    if gidx >= 0 and gidx < len(scene.model.meshes):
                        scene.model.meshes[gidx].material_name = mat.name
                        scene.model.meshes[gidx].roughness = mat.roughness
                        scene.model.meshes[gidx].metallic = mat.metallic

    # Materialize multi-skin FBX Cluster skinning grouped by parent_skin_uid
    if len(clusters) > 0:
        var skin_order = List[Int64]()
        var skin_groups = Dict[Int64, List[Int]]()
        for ci in range(len(clusters)):
            var p_skin = clusters[ci].parent_skin_uid
            if p_skin == Int64(0) and clusters[ci].uid != Int64(0):
                p_skin = conn_child_to_parent.get(clusters[ci].uid, Int64(0))
            var grp_opt = skin_groups.get(p_skin)
            if grp_opt:
                var lst = grp_opt.value().copy()
                lst.append(ci)
                skin_groups[p_skin] = lst^
            else:
                skin_order.append(p_skin)
                var lst = List[Int]()
                lst.append(ci)
                skin_groups[p_skin] = lst^

        for si in range(len(skin_order)):
            var skin_uid = skin_order[si]
            var c_indices = skin_groups.get(skin_uid).value().copy()
            var sname = skin_uid_to_name.get(skin_uid, "FBXSkin" if si == 0 else ("FBXSkin_" + String(si)))
            var skin = NativeSkin()
            skin.name = sname
            var skel_data = UsdSkeletonData(sname)

            # Resolve target mesh via Skin -> Geometry Connections (fallback to mesh 0)
            var target_mesh_idx = 0
            if skin_uid != Int64(0):
                var p_geom = conn_child_to_parent.get(skin_uid, Int64(0))
                if p_geom != Int64(0) and p_geom in geom_uid_to_mesh:
                    target_mesh_idx = geom_uid_to_mesh.get(p_geom, 0)

            var has_target_mesh = target_mesh_idx >= 0 and target_mesh_idx < len(scene.model.meshes)
            var vcount = scene.model.meshes[target_mesh_idx].vertex_count() if has_target_mesh else 0
            var v_joints = List[UInt16](length=vcount * 4, fill=UInt16(0))
            var v_weights = List[Float32](length=vcount * 4, fill=Float32(0.0))

            # Build ctrl_pt -> list of split vertex indices for accurate skinning on split meshes
            var ctrl_to_verts = Dict[Int, List[Int]]()
            if has_target_mesh and target_mesh_idx < len(mesh_vert_to_ctrl):
                ref v2c = mesh_vert_to_ctrl[target_mesh_idx]
                for vi in range(len(v2c)):
                    var cp = v2c[vi]
                    var hit = ctrl_to_verts.get(cp)
                    if hit:
                        var l = hit.value().copy()
                        l.append(vi)
                        ctrl_to_verts[cp] = l^
                    else:
                        var l = List[Int]()
                        l.append(vi)
                        ctrl_to_verts[cp] = l^

            for local_ji in range(len(c_indices)):
                ref cl = clusters[c_indices[local_ji]]
                var node = NativeNode()
                node.name = cl.name
                var inv_bind = _fbx_invert_4x4(cl.transform_link)
                if len(cl.transform_link) >= 16:
                    node.translation = Vec3(cl.transform_link[12], cl.transform_link[13], cl.transform_link[14])
                    node.base_translation = node.translation
                var node_idx = len(scene.model.nodes)
                scene.model.nodes.append(node^)
                skin.joints.append(node_idx)
                for k in range(16):
                    skin.inverse_bind.append(inv_bind[k])
                skel_data.joints.append(cl.name)
                skel_data.bind_translations.append(
                    Vec3(cl.transform_link[12], cl.transform_link[13], cl.transform_link[14])
                    if len(cl.transform_link) >= 16
                    else Vec3()
                )

                if has_target_mesh and vcount > 0:
                    var n_inf = min(len(cl.indices), len(cl.weights))
                    for k in range(n_inf):
                        var ctrl_i = cl.indices[k]
                        var w = cl.weights[k]
                        if ctrl_i < 0 or w <= Float32(0.0):
                            continue
                        var vlist_opt = ctrl_to_verts.get(ctrl_i)
                        if vlist_opt:
                            ref vlist = vlist_opt.value()
                            for vli in range(len(vlist)):
                                var vi = vlist[vli]
                                if vi < 0 or vi >= vcount:
                                    continue
                                var base = vi * 4
                                var min_slot = 0
                                var min_w = v_weights[base]
                                for s in range(1, 4):
                                    if v_weights[base + s] < min_w:
                                        min_w = v_weights[base + s]
                                        min_slot = s
                                if w > min_w:
                                    v_joints[base + min_slot] = UInt16(local_ji)
                                    v_weights[base + min_slot] = w

            if has_target_mesh and vcount > 0:
                for vi in range(vcount):
                    var base = vi * 4
                    var sum_w = v_weights[base] + v_weights[base + 1] + v_weights[base + 2] + v_weights[base + 3]
                    if sum_w > Float32(1e-6):
                        var inv_s = Float32(1.0) / sum_w
                        for s in range(4):
                            v_weights[base + s] *= inv_s
                    else:
                        v_weights[base] = Float32(1.0)
                scene.model.meshes[target_mesh_idx].joints = v_joints^
                scene.model.meshes[target_mesh_idx].weights = v_weights^
                scene.model.meshes[target_mesh_idx].skin = len(scene.model.skins)

            scene.model.skins.append(skin^)
            scene.skeletons.append(skel_data^)

    return scene^
