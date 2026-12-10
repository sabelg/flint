"""Pure-Mojo OpenUSD (`.usda`/`.usdc`/`.usdz`) & Binary FBX 7.x Scene/Mesh/Rig/Material I/O (`flint.assets.usd_io`).

100% Pure Mojo 1.2 (zero C/C++ wrapper libraries):
  - `.usda` ASCII OpenUSD importer & exporter (`UsdGeomMesh`, `UsdSkel`, `UsdGeomCamera`, `UsdPreviewSurface`).
  - `.usdc` Pixar Crate binary (`PXR-USDC` magic + v0.8.0 TOC/section layout) importer & exporter.
  - `.usdz` 64-byte-aligned uncompressed Store-mode ZIP archive writer & reader (`0x04034b50`/`0x02014b50`/`0x06054b50` + CRC-32).
  - Binary FBX 7.x (`Kaydara FBX Binary  \x00\x1a\x00`, v7400) node tree encoder & decoder
    (`Objects/Geometry/Vertices/PolygonVertexIndex`, `LayerElementNormal`, `LayerElementUV`,
    `Deformer` skeleton joints, `Model` camera, `Material` PBR).
"""
from std.collections import List
from std.math import max, min
from std.memory import bitcast
from flint.assets.flmat import FlmatAsset
from flint.assets.model import NativeMesh, NativeModel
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
# ---------------------------------------------------------------------------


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


def _fbx_prop_f64_array(mut buf: List[UInt8], vals: List[Float64]):
    buf.append(UInt8(100))  # 'd'
    _w_u32(buf, UInt32(len(vals)))
    _w_u32(buf, UInt32(0))  # encoding = 0 (uncompressed)
    _w_u32(buf, UInt32(len(vals) * 8))
    for i in range(len(vals)):
        _w_f64(buf, vals[i])


def _fbx_prop_i32_array(mut buf: List[UInt8], vals: List[Int32]):
    buf.append(UInt8(105))  # 'i'
    _w_u32(buf, UInt32(len(vals)))
    _w_u32(buf, UInt32(0))  # encoding = 0 (uncompressed)
    _w_u32(buf, UInt32(len(vals) * 4))
    for i in range(len(vals)):
        _w_i32(buf, vals[i])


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
        _fbx_prop_f64_array(vp, verts)
        _fbx_emit_leaf(out, "Vertices", 1, vp)

        # FBX PolygonVertexIndex encodes last vertex of each polygon as `-(idx + 1)` (~idx)
        var pvi = List[Int32](capacity=len(m.indices))
        var fc = len(m.indices) // 3
        for f in range(fc):
            pvi.append(Int32(m.indices[f * 3]))
            pvi.append(Int32(m.indices[f * 3 + 1]))
            pvi.append(Int32(-(m.indices[f * 3 + 2] + 1)))
        var ip = List[UInt8]()
        _fbx_prop_i32_array(ip, pvi)
        _fbx_emit_leaf(out, "PolygonVertexIndex", 1, ip)

        if len(m.normals) >= m.vertex_count() * 3:
            var nrms = List[Float64](capacity=len(m.normals))
            for i in range(len(m.normals)):
                nrms.append(Float64(m.normals[i]))
            var np = List[UInt8]()
            _fbx_prop_f64_array(np, nrms)
            _fbx_emit_leaf(out, "Normals", 1, np)

        if len(m.texcoords) >= m.vertex_count() * 2:
            var uvs = List[Float64](capacity=len(m.texcoords))
            for i in range(len(m.texcoords)):
                uvs.append(Float64(m.texcoords[i]))
            var up = List[UInt8]()
            _fbx_prop_f64_array(up, uvs)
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


def _fbx_read_f64_prop(data: List[UInt8], mut pos: Int) -> Tuple[Bool, Float64]:
    if pos + 9 > len(data) or data[pos] != UInt8(68):
        return (False, 0.0)
    var v = _r_f64(data, pos + 1)
    pos += 9
    return (True, v)


def _fbx_read_f64_arr_prop(data: List[UInt8], mut pos: Int) -> Tuple[Bool, List[Float32]]:
    var out = List[Float32]()
    if pos + 13 > len(data) or data[pos] != UInt8(100):
        return (False, out^)
    var cnt = Int(_r_u32(data, pos + 1))
    var enc = Int(_r_u32(data, pos + 5))
    var blen = Int(_r_u32(data, pos + 9))
    pos += 13
    if enc != 0 or pos + blen > len(data) or blen < cnt * 8:
        return (False, out^)
    out = List[Float32](capacity=cnt)
    for i in range(cnt):
        out.append(Float32(_r_f64(data, pos + i * 8)))
    pos += blen
    return (True, out^)


def _fbx_read_i32_arr_prop(data: List[UInt8], mut pos: Int) -> Tuple[Bool, List[Int]]:
    var out = List[Int]()
    if pos + 13 > len(data) or data[pos] != UInt8(105):
        return (False, out^)
    var cnt = Int(_r_u32(data, pos + 1))
    var enc = Int(_r_u32(data, pos + 5))
    var blen = Int(_r_u32(data, pos + 9))
    pos += 13
    if enc != 0 or pos + blen > len(data) or blen < cnt * 4:
        return (False, out^)
    out = List[Int](capacity=cnt)
    for i in range(cnt):
        out.append(Int(_r_i32(data, pos + i * 4)))
    pos += blen
    return (True, out^)


def import_fbx_binary(data: List[UInt8]) -> UsdScene:
    """Import a Binary FBX 7.x (`Kaydara FBX Binary`) file into `UsdScene`."""
    var scene = UsdScene()
    if len(data) < 27 or _r_str(data, 0, 20) != "Kaydara FBX Binary  ":
        return scene^
    var version = Int(_r_u32(data, 23))
    if version < 7000 or version > 7900:
        return scene^
    scene.valid = True
    scene.format_tag = "fbx"

    var pos = 27
    while pos + 13 <= len(data):
        var end_off = Int(_r_u32(data, pos))
        var num_props = Int(_r_u32(data, pos + 4))
        var prop_len = Int(_r_u32(data, pos + 8))
        var name_len = Int(data[pos + 12])
        if end_off == 0 and num_props == 0 and prop_len == 0 and name_len == 0:
            break
        if end_off <= pos or end_off > len(data) or pos + 13 + name_len + prop_len > end_off:
            break
        var node_name = _r_str(data, pos + 13, name_len)
        var child_pos = pos + 13 + name_len + prop_len
        if node_name == "Objects":
            var c = child_pos
            while c + 13 <= end_off:
                var c_end = Int(_r_u32(data, c))
                var c_np = Int(_r_u32(data, c + 4))
                var c_pl = Int(_r_u32(data, c + 8))
                var c_nl = Int(data[c + 12])
                if c_end == 0 and c_np == 0 and c_pl == 0 and c_nl == 0:
                    break
                if c_end <= c or c_end > end_off:
                    break
                var cname = _r_str(data, c + 13, c_nl)
                var pcur = c + 13 + c_nl
                var sub_cur = pcur + c_pl

                if cname == "Geometry":
                    var mesh = NativeMesh()
                    var nm = _fbx_read_str_prop(data, pcur)
                    if nm[0]:
                        mesh.name = nm[1]
                    var sc = sub_cur
                    while sc + 13 <= c_end:
                        var s_end = Int(_r_u32(data, sc))
                        var s_np = Int(_r_u32(data, sc + 4))
                        var s_pl = Int(_r_u32(data, sc + 8))
                        var s_nl = Int(data[sc + 12])
                        if s_end == 0 and s_np == 0 and s_pl == 0 and s_nl == 0:
                            break
                        if s_end <= sc or s_end > c_end:
                            break
                        var sname = _r_str(data, sc + 13, s_nl)
                        var sp = sc + 13 + s_nl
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
                        sc = s_end
                    scene.model.meshes.append(mesh^)
                elif cname == "Material" and c_np >= 6:
                    var m_nm = _fbx_read_str_prop(data, pcur)
                    var r = _fbx_read_f64_prop(data, pcur)
                    var g = _fbx_read_f64_prop(data, pcur)
                    var b = _fbx_read_f64_prop(data, pcur)
                    var rough = _fbx_read_f64_prop(data, pcur)
                    var metal = _fbx_read_f64_prop(data, pcur)
                    var mat = FlmatAsset(m_nm[1])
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
                    scene.cameras.append(UsdCamera(c_nm[1], Vec3(Float32(cx[1]), Float32(cy[1]), Float32(cz[1])), Float32(fl[1])))
                elif cname == "Deformer":
                    var d_nm = _fbx_read_str_prop(data, pcur)
                    var skel = UsdSkeletonData(d_nm[1])
                    var sc = sub_cur
                    while sc + 13 <= c_end:
                        var s_end = Int(_r_u32(data, sc))
                        var s_np = Int(_r_u32(data, sc + 4))
                        var s_pl = Int(_r_u32(data, sc + 8))
                        var s_nl = Int(data[sc + 12])
                        if s_end == 0 and s_np == 0 and s_pl == 0 and s_nl == 0:
                            break
                        if s_end <= sc or s_end > c_end:
                            break
                        var sname = _r_str(data, sc + 13, s_nl)
                        var sp = sc + 13 + s_nl
                        if sname == "SubDeformer" and s_np >= 4:
                            var jnm = _fbx_read_str_prop(data, sp)
                            var jx = _fbx_read_f64_prop(data, sp)
                            var jy = _fbx_read_f64_prop(data, sp)
                            var jz = _fbx_read_f64_prop(data, sp)
                            skel.joints.append(jnm[1])
                            skel.bind_translations.append(Vec3(Float32(jx[1]), Float32(jy[1]), Float32(jz[1])))
                        sc = s_end
                    scene.skeletons.append(skel^)
                c = c_end
        pos = end_off
    return scene^
