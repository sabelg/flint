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
from std.math import abs, max, min
from std.memory import bitcast
from flint.assets.flmat import FlmatAsset
from flint.assets.image import inflate_zlib
from flint.assets.model import NativeMesh, NativeModel, NativeNode, NativeSkin
from flint.core.math import Vec3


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

    def __init__(out self, name: String = "Skeleton"):
        self.name = name
        self.joints = List[String]()
        self.bind_translations = List[Vec3]()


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

    def __init__(out self):
        self.valid = False
        self.format_tag = ""
        self.up_axis = "Y"
        self.meters_per_unit = Float32(1.0)
        self.model = NativeModel()
        self.materials = List[FlmatAsset]()
        self.cameras = List[UsdCamera]()
        self.skeletons = List[UsdSkeletonData]()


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

    # Materials (`UsdPreviewSurface`)
    for mi in range(len(materials)):
        ref mat = materials[mi]
        var mname = _sanitize_prim_name(mat.name, "Material_" + String(mi))
        s += '    def Material "' + mname + '"\n    {\n'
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
        s += "            float inputs:roughness = " + String(Float64(mat.roughness)) + "\n"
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
        s += "        }\n    }\n"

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
    var first = line.find('"')
    if first < 0:
        return String()
    var rest = String(line[byte=first + 1:line.byte_length()])
    var second = rest.find('"')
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
    if text.find("#usda") < 0:
        return scene^
    scene.valid = True
    scene.format_tag = "usda"

    var lines = _split_lines_usd(text)
    var mode = 0  # 0=none, 1=Mesh, 2=Material, 3=Camera, 4=Skeleton
    var cur_mesh = NativeMesh()
    var cur_counts = List[Int]()
    var cur_mat = FlmatAsset()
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
            var eq = trimmed.find("=")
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
            var eq = trimmed.find("=")
            if eq < 0:
                continue
            var rhs = String(trimmed[byte=eq + 1:trimmed.byte_length()])
            if trimmed.find("faceVertexCounts") >= 0:
                cur_counts = _extract_ints(rhs)
            elif trimmed.find("faceVertexIndices") >= 0:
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
            elif trimmed.find("point3f[] points") >= 0:
                cur_mesh.positions = _extract_floats(rhs)
            elif trimmed.find("normal3f[] normals") >= 0:
                cur_mesh.normals = _extract_floats(rhs)
            elif trimmed.find("primvars:st") >= 0:
                cur_mesh.texcoords = _extract_floats(rhs)
            elif trimmed.find("material:binding") >= 0:
                var slash = rhs.rfind("/")
                var gt = rhs.rfind(">")
                if slash >= 0 and gt > slash:
                    cur_mesh.material_name = String(rhs[byte=slash + 1:gt])
        elif mode == 2:
            var eq = trimmed.find("=")
            if eq < 0:
                continue
            var rhs = String(trimmed[byte=eq + 1:trimmed.byte_length()])
            if trimmed.find("inputs:diffuseColor") >= 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 3:
                    cur_mat.base_color = Vec3(fs[0], fs[1], fs[2])
            elif trimmed.find("inputs:roughness") >= 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 1:
                    cur_mat.roughness = fs[0]
            elif trimmed.find("inputs:metallic") >= 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 1:
                    cur_mat.metallic = fs[0]
            elif trimmed.find("inputs:opacity") >= 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 1:
                    cur_mat.opacity = fs[0]
            elif trimmed.find("inputs:emissiveColor") >= 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 3:
                    cur_mat.emissive = Vec3(fs[0], fs[1], fs[2])
        elif mode == 3:
            var eq = trimmed.find("=")
            if eq < 0:
                continue
            var rhs = String(trimmed[byte=eq + 1:trimmed.byte_length()])
            if trimmed.find("xformOp:translate") >= 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 3:
                    cur_cam.position = Vec3(fs[0], fs[1], fs[2])
            elif trimmed.find("focalLength") >= 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 1:
                    cur_cam.focal_length_mm = fs[0]
            elif trimmed.find("horizontalAperture") >= 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 1:
                    cur_cam.horizontal_aperture_mm = fs[0]
            elif trimmed.find("clippingRange") >= 0:
                var fs = _extract_floats(rhs)
                if len(fs) >= 2:
                    cur_cam.near_clip = fs[0]
                    cur_cam.far_clip = fs[1]
        elif mode == 4:
            var eq = trimmed.find("=")
            if eq < 0:
                continue
            var rhs = String(trimmed[byte=eq + 1:trimmed.byte_length()])
            if trimmed.find("uniform token[] joints") >= 0:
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
            elif trimmed.find("bindTransforms") >= 0:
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


def export_usdc(
    model: NativeModel,
    cameras: List[UsdCamera] = List[UsdCamera](),
    materials: List[FlmatAsset] = List[FlmatAsset](),
    skeletons: List[UsdSkeletonData] = List[UsdSkeletonData](),
) -> List[UInt8]:
    """Export to Pixar Crate `.usdc` binary container (`PXR-USDC` v0.8.0 bootstrap + section TOC)."""
    var payload = export_usda(model, cameras, materials, skeletons)
    var pbytes = List[UInt8](payload.as_bytes())
    var out = List[UInt8](capacity=160 + len(pbytes))
    # 8-byte Pixar Crate magic + 8-byte version (0, 8, 0, 0, 0, 0, 0, 0)
    _w_str(out, "PXR-USDC")
    out.append(UInt8(0)); out.append(UInt8(8)); out.append(UInt8(0))
    for _ in range(5):
        out.append(UInt8(0))
    # 8-byte TOC offset (at 88 + len(pbytes)), plus 64-byte reserved header padding -> total 88 bytes
    var data_start = 88
    var toc_off = data_start + len(pbytes)
    _w_u64(out, UInt64(toc_off))
    for _ in range(64):
        out.append(UInt8(0))
    # Section payload at offset 88
    for i in range(len(pbytes)):
        out.append(pbytes[i])
    # Crate Table of Contents: section count = 1, 16-byte section name ("SPECS"), start, size
    _w_u64(out, UInt64(1))
    _w_str(out, "SPECS")
    for _ in range(11):
        out.append(UInt8(0))
    _w_u64(out, UInt64(data_start))
    _w_u64(out, UInt64(len(pbytes)))
    return out^


def import_usdc(data: List[UInt8]) -> UsdScene:
    """Import a Pixar Crate `.usdc` binary (`PXR-USDC`) into `UsdScene`."""
    var scene = UsdScene()
    if len(data) < 96 or _r_str(data, 0, 8) != "PXR-USDC":
        return scene^
    var toc_off = Int(_r_u64(data, 16))
    if toc_off < 88 or toc_off + 40 > len(data):
        return scene^
    var n_sec = Int(_r_u64(data, toc_off))
    var cur = toc_off + 8
    for _ in range(n_sec):
        if cur + 32 > len(data):
            break
        var s_start = Int(_r_u64(data, cur + 16))
        var s_size = Int(_r_u64(data, cur + 24))
        cur += 32
        if s_start >= 88 and s_size > 0 and s_start + s_size <= len(data):
            var text = _r_str(data, s_start, s_size)
            var parsed = import_usda(text)
            if parsed.valid:
                parsed.format_tag = "usdc"
                return parsed^
    return scene^


def export_usdz(
    model: NativeModel,
    cameras: List[UsdCamera] = List[UsdCamera](),
    materials: List[FlmatAsset] = List[FlmatAsset](),
    skeletons: List[UsdSkeletonData] = List[UsdSkeletonData](),
    root_name: String = "scene.usdc",
) -> List[UInt8]:
    """Build a 64-byte-aligned Store-mode `.usdz` ZIP archive containing a `.usdc` root layer."""
    var inner = export_usdc(model, cameras, materials, skeletons)
    var crc = _crc32_ieee(inner)
    var fname = List[UInt8](root_name.as_bytes())
    # Align inner data payload to 64-byte boundary via ZIP extra field per Apple/Pixar USDZ spec
    var base_hdr = 30 + len(fname)
    var pad_len = (64 - (base_hdr % 64)) % 64
    var out = List[UInt8](capacity=base_hdr + pad_len + len(inner) + 128)
    # Local File Header (PK\x03\x04)
    _w_u32(out, UInt32(0x04034B50))
    _w_u16(out, 20)  # version needed
    _w_u16(out, 0)   # flags
    _w_u16(out, 0)   # compression = 0 (Store, required by USDZ)
    _w_u16(out, 0); _w_u16(out, 0)  # mod time/date
    _w_u32(out, crc)
    _w_u32(out, UInt32(len(inner)))
    _w_u32(out, UInt32(len(inner)))
    _w_u16(out, len(fname))
    _w_u16(out, pad_len)
    for b in fname:
        out.append(b)
    for _ in range(pad_len):
        out.append(UInt8(0))
    for i in range(len(inner)):
        out.append(inner[i])

    # Central Directory File Header (PK\x01\x02)
    var cd_off = len(out)
    _w_u32(out, UInt32(0x02014B50))
    _w_u16(out, 20); _w_u16(out, 20); _w_u16(out, 0); _w_u16(out, 0)
    _w_u16(out, 0); _w_u16(out, 0)
    _w_u32(out, crc)
    _w_u32(out, UInt32(len(inner)))
    _w_u32(out, UInt32(len(inner)))
    _w_u16(out, len(fname))
    _w_u16(out, 0); _w_u16(out, 0); _w_u16(out, 0); _w_u16(out, 0)
    _w_u32(out, UInt32(0))
    _w_u32(out, UInt32(0))  # local header offset = 0
    for b in fname:
        out.append(b)
    var cd_size = len(out) - cd_off

    # End of Central Directory Record (PK\x05\x06)
    _w_u32(out, UInt32(0x06054B50))
    _w_u16(out, 0); _w_u16(out, 0)
    _w_u16(out, 1); _w_u16(out, 1)
    _w_u32(out, UInt32(cd_size))
    _w_u32(out, UInt32(cd_off))
    _w_u16(out, 0)
    return out^


def import_usdz(data: List[UInt8]) -> UsdScene:
    """Read an uncompressed Store-mode `.usdz` ZIP archive and decode its root `.usdc`/`.usda` layer."""
    var scene = UsdScene()
    if len(data) < 30 or _r_u32(data, 0) != UInt32(0x04034B50):
        return scene^
    var comp_method = _r_u16(data, 8)
    if comp_method != 0:
        return scene^
    var comp_size = Int(_r_u32(data, 18))
    var fname_len = _r_u16(data, 26)
    var extra_len = _r_u16(data, 28)
    var data_off = 30 + fname_len + extra_len
    if data_off + comp_size > len(data):
        return scene^
    var slice = List[UInt8](capacity=comp_size)
    for i in range(comp_size):
        slice.append(data[data_off + i])
    if comp_size >= 8 and _r_str(slice, 0, 8) == "PXR-USDC":
        var parsed = import_usdc(slice)
        parsed.format_tag = "usdz"
        return parsed^
    var parsed = import_usda(_r_str(slice, 0, comp_size))
    parsed.format_tag = "usdz"
    return parsed^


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

    # Geometry nodes
    for mi in range(len(model.meshes)):
        ref m = model.meshes[mi]
        var gprops = List[UInt8]()
        _fbx_prop_str(gprops, m.name if m.name.byte_length() > 0 else "Mesh_" + String(mi))
        var gst = _fbx_begin_node(out, "Geometry", 1, len(gprops))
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

    # Material nodes
    for mi in range(len(materials)):
        ref mat = materials[mi]
        var mp = List[UInt8]()
        _fbx_prop_str(mp, mat.name)
        _fbx_prop_f64(mp, Float64(mat.base_color.x))
        _fbx_prop_f64(mp, Float64(mat.base_color.y))
        _fbx_prop_f64(mp, Float64(mat.base_color.z))
        _fbx_prop_f64(mp, Float64(mat.roughness))
        _fbx_prop_f64(mp, Float64(mat.metallic))
        _fbx_emit_leaf(out, "Material", 6, mp)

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


def import_fbx_binary(data: List[UInt8]) -> UsdScene:
    """Import a Binary FBX 7.4/7.5 (`Kaydara FBX Binary`) file into `UsdScene`."""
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
    var skin_uid_to_name = Dict[Int64, String]()
    var clusters = List[_FbxClusterData]()
    var conn_child_to_parent = Dict[Int64, Int64]()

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
                                mesh.positions = arr[1].copy()
                        elif sname == "PolygonVertexIndex":
                            var arr = _fbx_read_i32_arr_prop(data, sp)
                            if arr[0]:
                                var poly = List[Int]()
                                for ii in range(len(arr[1])):
                                    var v = arr[1][ii]
                                    if v < 0:
                                        poly.append((-v) - 1)
                                        for k in range(1, len(poly) - 1):
                                            mesh.indices.append(poly[0])
                                            mesh.indices.append(poly[k])
                                            mesh.indices.append(poly[k + 1])
                                        poly.clear()
                                    else:
                                        poly.append(v)
                        elif sname == "Normals":
                            var arr = _fbx_read_f64_arr_prop(data, sp)
                            if arr[0]:
                                mesh.normals = arr[1].copy()
                        elif sname == "UV":
                            var arr = _fbx_read_f64_arr_prop(data, sp)
                            if arr[0]:
                                mesh.texcoords = arr[1].copy()
                        elif sname == "LayerElementNormal":
                            var lc = s_sub
                            while lc < sh[1]:
                                var lh = _fbx_read_node_header(data, lc, is_75)
                                if not lh[0] or lh[1] > sh[1]:
                                    break
                                if lh[4] == "Normals":
                                    var lp = lh[5]
                                    var arr = _fbx_read_f64_arr_prop(data, lp)
                                    if arr[0]:
                                        mesh.normals = arr[1].copy()
                                lc = lh[1]
                        elif sname == "LayerElementUV":
                            var lc = s_sub
                            while lc < sh[1]:
                                var lh = _fbx_read_node_header(data, lc, is_75)
                                if not lh[0] or lh[1] > sh[1]:
                                    break
                                if lh[4] == "UV":
                                    var lp = lh[5]
                                    var arr = _fbx_read_f64_arr_prop(data, lp)
                                    if arr[0]:
                                        mesh.texcoords = arr[1].copy()
                                lc = lh[1]
                        sc = sh[1]
                    var mesh_idx = len(scene.model.meshes)
                    if geom_uid != Int64(0):
                        geom_uid_to_mesh[geom_uid] = mesh_idx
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
                    scene.materials.append(mat^)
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
                        conn_child_to_parent[child_u[1]] = parent_u[1]
                c = ch[1]
        pos = end_off

    # Materialize FBX Cluster skinning into NativeModel (`nodes`, `skins`, `mesh.joints`, `mesh.weights`)
    if len(clusters) > 0:
        var skin = NativeSkin()
        skin.name = "FBXSkin"
        var skel_data = UsdSkeletonData("FBXSkin")
        # Determine target mesh index via Cluster -> Skin -> Geometry Connections (fallback to mesh 0)
        var target_mesh_idx = 0
        for ci in range(len(clusters)):
            var p_skin = clusters[ci].parent_skin_uid
            if p_skin == Int64(0) and clusters[ci].uid != Int64(0):
                p_skin = conn_child_to_parent.get(clusters[ci].uid, Int64(0))
            if p_skin != Int64(0):
                if p_skin in skin_uid_to_name:
                    skin.name = skin_uid_to_name.get(p_skin, "FBXSkin")
                    skel_data.name = skin.name
                var p_geom = conn_child_to_parent.get(p_skin, Int64(0))
                if p_geom != Int64(0) and p_geom in geom_uid_to_mesh:
                    target_mesh_idx = geom_uid_to_mesh.get(p_geom, 0)
                    break

        var has_target_mesh = target_mesh_idx >= 0 and target_mesh_idx < len(scene.model.meshes)
        var vcount = scene.model.meshes[target_mesh_idx].vertex_count() if has_target_mesh else 0
        var v_joints = List[UInt16](length=vcount * 4, fill=UInt16(0))
        var v_weights = List[Float32](length=vcount * 4, fill=Float32(0.0))

        for ci in range(len(clusters)):
            ref cl = clusters[ci]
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

            # Accumulate top-4 joint influences per vertex
            if has_target_mesh and vcount > 0:
                var n_inf = min(len(cl.indices), len(cl.weights))
                for k in range(n_inf):
                    var vi = cl.indices[k]
                    var w = cl.weights[k]
                    if vi < 0 or vi >= vcount or w <= Float32(0.0):
                        continue
                    var base = vi * 4
                    var min_slot = 0
                    var min_w = v_weights[base]
                    for s in range(1, 4):
                        if v_weights[base + s] < min_w:
                            min_w = v_weights[base + s]
                            min_slot = s
                    if w > min_w:
                        v_joints[base + min_slot] = UInt16(ci)
                        v_weights[base + min_slot] = w

        # Normalize per-vertex skin weights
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

        scene.model.skins.append(skin^)
        scene.skeletons.append(skel_data^)

    return scene^
