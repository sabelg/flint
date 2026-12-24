"""Flint Multi-Part / Multi-Color `.3mf` Slicer Format (`flint.procedural.format_3mf`).

100% Pure Mojo 1.3 (zero external zip/XML libraries):
  - Reuses `flint.core.fflate_gpu` (`zip_create` / `zip_extract`, RFC 1951 DEFLATE + IEEE CRC-32)
    to read and write OPC-compliant 3MF Core Specification 1.2 `.3mf` archives:
      * `[Content_Types].xml`
      * `_rels/.rels`
      * `3D/3dmodel.model`
  - Supports multi-color `<basematerials>`, multi-part `<object>` meshes with material assignment
    (`pid`/`pindex`), instanced `<build><item objectid="..." transform="..."/>` placements with
    standard 3MF 3x4 affine matrices, and direct converters from `TrimmedBRepSolid` and
    `SheetMetal3DResult`.
"""

from std.collections import List
from std.math import abs, cos, sin
from flint.core.fflate_gpu import ZipEntry, zip_create, zip_extract
from flint.procedural.brep import Vec3d
from flint.procedural.brep_boolean_v6 import TrimmedBRepSolid, tessellate_trimmed_brep_watertight
from flint.procedural.sheet_metal import SheetMetal3DResult

comptime _3MF_DEG2RAD: Float64 = 0.01745329251994329577


# ============================================================================
# 1. 3MF Core Specification 1.2 Data Model
# ============================================================================

struct ThreeMfMaterial(Copyable, Movable):
    """Named slicer color/material entry stored under `<basematerials>`."""
    var name: String
    var hex_color: String

    def __init__(out self, name: String, hex_color: String):
        self.name = name
        self.hex_color = hex_color

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.hex_color = copy.hex_color


struct ThreeMfMesh(Copyable, Movable):
    """Unique 3D mesh resource (`<object id="..." type="model">`) reusable by build items."""
    var id: Int
    var name: String
    var verts: List[Vec3d]
    var tris: List[Tuple[Int, Int, Int]]
    var mat_idx: Int

    def __init__(
        out self,
        id: Int,
        name: String,
        var verts: List[Vec3d],
        var tris: List[Tuple[Int, Int, Int]],
        mat_idx: Int = 0,
    ):
        self.id = id
        self.name = name
        self.verts = verts^
        self.tris = tris^
        self.mat_idx = mat_idx

    def __init__(out self, id: Int = 0, name: String = "", mat_idx: Int = -1):
        self.id = id
        self.name = name
        self.verts = List[Vec3d]()
        self.tris = List[Tuple[Int, Int, Int]]()
        self.mat_idx = mat_idx

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.name = copy.name
        self.verts = copy.verts.copy()
        self.tris = copy.tris.copy()
        self.mat_idx = copy.mat_idx


def _identity_transform_12() -> List[Float64]:
    var xf = List[Float64](capacity=12)
    xf.append(1.0); xf.append(0.0); xf.append(0.0)
    xf.append(0.0); xf.append(1.0); xf.append(0.0)
    xf.append(0.0); xf.append(0.0); xf.append(1.0)
    xf.append(0.0); xf.append(0.0); xf.append(0.0)
    return xf^


struct ThreeMfBuildItem(Copyable, Movable):
    """Placed build-plate instance referencing a mesh `object_id` with a 3MF 3x4 affine matrix `[m00..m32]`."""
    var object_id: Int
    var transform_12: List[Float64]

    def __init__(out self, object_id: Int, var transform_12: List[Float64]):
        self.object_id = object_id
        self.transform_12 = transform_12^

    def __init__(out self, object_id: Int):
        self.object_id = object_id
        self.transform_12 = _identity_transform_12()

    def __init__(out self, *, copy: Self):
        self.object_id = copy.object_id
        self.transform_12 = copy.transform_12.copy()

    @staticmethod
    def identity(object_id: Int) -> ThreeMfBuildItem:
        return ThreeMfBuildItem(object_id, _identity_transform_12())

    @staticmethod
    def translated(object_id: Int, tx: Float64, ty: Float64, tz: Float64) -> ThreeMfBuildItem:
        var xf = _identity_transform_12()
        xf[9] = tx
        xf[10] = ty
        xf[11] = tz
        return ThreeMfBuildItem(object_id, xf^)

    @staticmethod
    def from_rot_z_trans(
        object_id: Int,
        angle_deg: Float64,
        tx: Float64,
        ty: Float64,
        tz: Float64,
    ) -> ThreeMfBuildItem:
        """3MF row-vector 3x4 affine matrix: `p' = p * M_3x3 + [tx, ty, tz]` (CCW rotation around Z)."""
        var rad = angle_deg * _3MF_DEG2RAD
        var c = cos(rad)
        var s = sin(rad)
        var xf = List[Float64](capacity=12)
        xf.append(c);   xf.append(s);   xf.append(0.0)
        xf.append(-s);  xf.append(c);   xf.append(0.0)
        xf.append(0.0); xf.append(0.0); xf.append(1.0)
        xf.append(tx);  xf.append(ty);  xf.append(tz)
        return ThreeMfBuildItem(object_id, xf^)


struct ThreeMfModel(Copyable, Movable):
    """Complete multi-part, multi-color, instanced 3MF build plate model."""
    var unit: String
    var materials: List[ThreeMfMaterial]
    var meshes: List[ThreeMfMesh]
    var items: List[ThreeMfBuildItem]

    def __init__(out self, unit: String = "millimeter"):
        self.unit = unit
        self.materials = List[ThreeMfMaterial]()
        self.meshes = List[ThreeMfMesh]()
        self.items = List[ThreeMfBuildItem]()

    def __init__(out self, *, copy: Self):
        self.unit = copy.unit
        self.materials = copy.materials.copy()
        self.meshes = copy.meshes.copy()
        self.items = copy.items.copy()

    def add_material(mut self, name: String, hex_color: String) -> Int:
        var idx = len(self.materials)
        self.materials.append(ThreeMfMaterial(name, hex_color))
        return idx

    def add_mesh(mut self, var mesh: ThreeMfMesh) -> Int:
        var oid = mesh.id
        self.meshes.append(mesh^)
        return oid

    def add_item(mut self, var item: ThreeMfBuildItem):
        self.items.append(item^)


# ============================================================================
# 2. Convenience Converters (`TrimmedBRepSolid` & `SheetMetal3DResult`)
# ============================================================================

def trimmed_solid_to_3mf_mesh(
    id: Int,
    name: String,
    solid: TrimmedBRepSolid,
    mat_idx: Int = 0,
    chord_tol: Float64 = 0.05,
) -> ThreeMfMesh:
    """Tessellate any exact `TrimmedBRepSolid` watertightly into a `ThreeMfMesh`."""
    var rep = tessellate_trimmed_brep_watertight(solid, chord_tol)
    var verts = rep.positions.copy()
    var n_tri = len(rep.indices) // 3
    var tris = List[Tuple[Int, Int, Int]](capacity=n_tri)
    for t in range(n_tri):
        tris.append((rep.indices[t * 3], rep.indices[t * 3 + 1], rep.indices[t * 3 + 2]))
    return ThreeMfMesh(id, name, verts^, tris^, mat_idx)


def sheet_metal_to_3mf_mesh(
    id: Int,
    name: String,
    sm: SheetMetal3DResult,
    mat_idx: Int = 0,
) -> ThreeMfMesh:
    """Convert a watertight `SheetMetal3DResult` directly into a `ThreeMfMesh`."""
    return ThreeMfMesh(id, name, sm.verts.copy(), sm.tris.copy(), mat_idx)


# ============================================================================
# 3. Fast O(N) Byte-Buffer XML Serializer & OPC `.3mf` Exporter
# ============================================================================

@always_inline
def _push_ascii(mut buf: List[UInt8], s: String):
    var b = s.as_bytes()
    for i in range(len(b)):
        buf.append(b[i])


def _push_xml_escaped(mut buf: List[UInt8], s: String):
    var b = s.as_bytes()
    for i in range(len(b)):
        var c = b[i]
        if c == UInt8(38):  # &
            _push_ascii(buf, "&amp;")
        elif c == UInt8(34):  # "
            _push_ascii(buf, "&quot;")
        elif c == UInt8(60):  # <
            _push_ascii(buf, "&lt;")
        elif c == UInt8(62):  # >
            _push_ascii(buf, "&gt;")
        else:
            buf.append(c)


def _push_int(mut buf: List[UInt8], val: Int):
    if val == 0:
        buf.append(UInt8(48))
        return
    var v = val
    if v < 0:
        buf.append(UInt8(45))
        v = -v
    var digits = Array[UInt8, 24](fill=0)
    var nd = 0
    while v > 0:
        digits[nd] = UInt8(48 + (v % 10))
        v //= 10
        nd += 1
    var k = nd - 1
    while k >= 0:
        buf.append(digits[k])
        k -= 1


def _push_f64(mut buf: List[UInt8], val: Float64):
    """High-precision 8-decimal-place XML float formatter (`< 5e-9` rounding error, trimmed zeros)."""
    var av = abs(val)
    if av < 0.5e-8:
        buf.append(UInt8(48))  # '0'
        return
    if av > 1.0e9:
        _push_ascii(buf, String(val))
        return
    if val < 0.0:
        buf.append(UInt8(45))  # '-'
    comptime SCALE: Int64 = 100000000
    var scaled = Int64(av * Float64(SCALE) + 0.5)
    var ip = scaled // SCALE
    var fp = scaled % SCALE

    # Integer part
    if ip == 0:
        buf.append(UInt8(48))
    else:
        var digits = Array[UInt8, 24](fill=0)
        var nd = 0
        var tmp = ip
        while tmp > 0:
            digits[nd] = UInt8(48 + Int(tmp % 10))
            tmp //= 10
            nd += 1
        var k = nd - 1
        while k >= 0:
            buf.append(digits[k])
            k -= 1

    # Fractional part (strip trailing zeros)
    if fp > 0:
        buf.append(UInt8(46))  # '.'
        var fdigs = Array[UInt8, 8](fill=UInt8(48))
        var tmp = fp
        var idx = 7
        while idx >= 0:
            fdigs[idx] = UInt8(48 + Int(tmp % 10))
            tmp //= 10
            idx -= 1
        var last = 7
        while last > 0 and fdigs[last] == UInt8(48):
            last -= 1
        for k in range(last + 1):
            buf.append(fdigs[k])


def _str_to_bytes(s: String) -> List[UInt8]:
    var b = s.as_bytes()
    var res = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        res.append(b[i])
    return res^


def export_3mf_v6(model: ThreeMfModel) raises -> List[UInt8]:
    """Export a multi-part, multi-color, instanced `ThreeMfModel` to a standard OPC `.3mf` PKZIP archive."""
    var content_types = String(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml" />\n'
        '  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml" />\n'
        '</Types>\n'
    )
    var rels_xml = String(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" />\n'
        '</Relationships>\n'
    )

    # Choose a `<basematerials id="...">` that never collides with any mesh object id
    var id_one_used = False
    var max_mesh_id = 1
    for mi in range(len(model.meshes)):
        var mid = model.meshes[mi].id
        if mid == 1:
            id_one_used = True
        if mid > max_mesh_id:
            max_mesh_id = mid
    var mat_res_id = (max_mesh_id + 1) if id_one_used else 1

    # Estimate XML capacity to avoid reallocations
    var est_bytes = 2048
    for mi in range(len(model.meshes)):
        est_bytes += len(model.meshes[mi].verts) * 56 + len(model.meshes[mi].tris) * 44
    var xml = List[UInt8](capacity=est_bytes)

    _push_ascii(xml, '<?xml version="1.0" encoding="UTF-8"?>\n<model unit="')
    _push_xml_escaped(xml, model.unit)
    _push_ascii(
        xml,
        '" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
        '  <resources>\n',
    )

    # Materials
    var has_mats = len(model.materials) > 0
    if has_mats:
        _push_ascii(xml, '    <basematerials id="')
        _push_int(xml, mat_res_id)
        _push_ascii(xml, '">\n')
        for i in range(len(model.materials)):
            _push_ascii(xml, '      <base name="')
            _push_xml_escaped(xml, model.materials[i].name)
            _push_ascii(xml, '" displaycolor="')
            _push_xml_escaped(xml, model.materials[i].hex_color)
            _push_ascii(xml, '" />\n')
        _push_ascii(xml, '    </basematerials>\n')

    # Mesh objects
    for mi in range(len(model.meshes)):
        var m = model.meshes[mi].copy()
        _push_ascii(xml, '    <object id="')
        _push_int(xml, m.id)
        if m.name.byte_length() > 0:
            _push_ascii(xml, '" name="')
            _push_xml_escaped(xml, m.name)
        _push_ascii(xml, '" type="model"')
        if has_mats and m.mat_idx >= 0 and m.mat_idx < len(model.materials):
            _push_ascii(xml, ' pid="')
            _push_int(xml, mat_res_id)
            _push_ascii(xml, '" pindex="')
            _push_int(xml, m.mat_idx)
            _push_ascii(xml, '"')
        _push_ascii(xml, '>\n      <mesh>\n        <vertices>\n')

        for vi in range(len(m.verts)):
            var p = m.verts[vi]
            _push_ascii(xml, '          <vertex x="')
            _push_f64(xml, p.x)
            _push_ascii(xml, '" y="')
            _push_f64(xml, p.y)
            _push_ascii(xml, '" z="')
            _push_f64(xml, p.z)
            _push_ascii(xml, '" />\n')

        _push_ascii(xml, '        </vertices>\n        <triangles>\n')
        for ti in range(len(m.tris)):
            var tri = m.tris[ti]
            _push_ascii(xml, '          <triangle v1="')
            _push_int(xml, tri[0])
            _push_ascii(xml, '" v2="')
            _push_int(xml, tri[1])
            _push_ascii(xml, '" v3="')
            _push_int(xml, tri[2])
            _push_ascii(xml, '" />\n')

        _push_ascii(xml, '        </triangles>\n      </mesh>\n    </object>\n')

    _push_ascii(xml, '  </resources>\n  <build>\n')

    # Build items (placements / instances)
    for ii in range(len(model.items)):
        var it = model.items[ii].copy()
        _push_ascii(xml, '    <item objectid="')
        _push_int(xml, it.object_id)
        if len(it.transform_12) >= 12:
            _push_ascii(xml, '" transform="')
            for k in range(12):
                if k > 0:
                    xml.append(UInt8(32))
                _push_f64(xml, it.transform_12[k])
        _push_ascii(xml, '" />\n')

    _push_ascii(xml, '  </build>\n</model>\n')

    var entries = List[ZipEntry](capacity=3)
    entries.append(ZipEntry("[Content_Types].xml", _str_to_bytes(content_types)))
    entries.append(ZipEntry("_rels/.rels", _str_to_bytes(rels_xml)))
    entries.append(ZipEntry("3D/3dmodel.model", xml^))
    return zip_create(entries, 6)


# ============================================================================
# 4. Fast Single-Pass Byte-Level XML Parser & `.3mf` Importer
# ============================================================================

@always_inline
def _is_ws(b: UInt8) -> Bool:
    return b == UInt8(32) or b == UInt8(9) or b == UInt8(10) or b == UInt8(13)


@always_inline
def _bytes_match_ascii(data: List[UInt8], start: Int, end: Int, lit: String) -> Bool:
    var lb = lit.as_bytes()
    if end - start != len(lb):
        return False
    for i in range(len(lb)):
        if data[start + i] != lb[i]:
            return False
    return True


def _decode_xml_string(data: List[UInt8], start: Int, end: Int) -> String:
    var s = String("")
    var i = start
    while i < end:
        var c = data[i]
        if c == UInt8(38):  # '&'
            if i + 4 < end and _bytes_match_ascii(data, i, i + 5, "&amp;"):
                s += "&"; i += 5; continue
            if i + 5 < end and _bytes_match_ascii(data, i, i + 6, "&quot;"):
                s += '"'; i += 6; continue
            if i + 5 < end and _bytes_match_ascii(data, i, i + 6, "&apos;"):
                s += "'"; i += 6; continue
            if i + 3 < end and _bytes_match_ascii(data, i, i + 4, "&lt;"):
                s += "<"; i += 4; continue
            if i + 3 < end and _bytes_match_ascii(data, i, i + 4, "&gt;"):
                s += ">"; i += 4; continue
        s += chr(Int(c))
        i += 1
    return s^


def _parse_int_bytes(data: List[UInt8], start: Int, end: Int, default_val: Int = 0) -> Int:
    var i = start
    while i < end and _is_ws(data[i]):
        i += 1
    if i >= end:
        return default_val
    var neg = False
    if data[i] == UInt8(45):
        neg = True; i += 1
    elif data[i] == UInt8(43):
        i += 1
    var acc = 0
    var has_dig = False
    while i < end:
        var c = Int(data[i])
        if c >= 48 and c <= 57:
            acc = acc * 10 + (c - 48)
            has_dig = True
            i += 1
        else:
            break
    if not has_dig:
        return default_val
    return -acc if neg else acc


def _parse_f64_step(data: List[UInt8], pos_in: Int, end: Int) -> Tuple[Float64, Int, Bool]:
    """Parse one Float64 starting at/after `pos_in` within `[pos_in, end)`, returning `(val, next_pos, ok)`."""
    var i = pos_in
    while i < end and _is_ws(data[i]):
        i += 1
    if i >= end:
        return (0.0, i, False)
    var neg = False
    if data[i] == UInt8(45):
        neg = True; i += 1
    elif data[i] == UInt8(43):
        i += 1
    var val: Float64 = 0.0
    var has_dig = False
    while i < end:
        var c = Int(data[i])
        if c >= 48 and c <= 57:
            val = val * 10.0 + Float64(c - 48)
            has_dig = True
            i += 1
        else:
            break
    if i < end and data[i] == UInt8(46):  # '.'
        i += 1
        var frac_scale: Float64 = 0.1
        while i < end:
            var c = Int(data[i])
            if c >= 48 and c <= 57:
                val += Float64(c - 48) * frac_scale
                frac_scale *= 0.1
                has_dig = True
                i += 1
            else:
                break
    if not has_dig:
        return (0.0, i, False)
    if i < end and (data[i] == UInt8(101) or data[i] == UInt8(69)):  # e or E
        i += 1
        var eneg = False
        if i < end and data[i] == UInt8(45):
            eneg = True; i += 1
        elif i < end and data[i] == UInt8(43):
            i += 1
        var exp_v = 0
        while i < end:
            var c = Int(data[i])
            if c >= 48 and c <= 57:
                exp_v = exp_v * 10 + (c - 48)
                i += 1
            else:
                break
        var p10: Float64 = 1.0
        for _ in range(exp_v):
            p10 *= 10.0
        if eneg:
            val /= p10
        else:
            val *= p10
    if neg:
        val = -val
    return (val, i, True)


def _parse_f64_bytes(data: List[UInt8], start: Int, end: Int) -> Float64:
    var r = _parse_f64_step(data, start, end)
    return r[0]


def _parse_transform_12(data: List[UInt8], start: Int, end: Int) -> List[Float64]:
    var xf = List[Float64](capacity=12)
    var p = start
    while len(xf) < 12:
        var r = _parse_f64_step(data, p, end)
        if not r[2]:
            break
        xf.append(r[0])
        p = r[1]
    if len(xf) < 12:
        return _identity_transform_12()
    return xf^


def _is_model_entry_name(name: String) -> Bool:
    if name == "3D/3dmodel.model" or name == "/3D/3dmodel.model":
        return True
    var b = name.as_bytes()
    var n = len(b)
    if n >= 6:
        # Ends with ".model"
        var suf = String(".model").as_bytes()
        var ok = True
        for k in range(6):
            if b[n - 6 + k] != suf[k]:
                ok = False
                break
        if ok:
            return True
    return False


def import_3mf_v6(zip_bytes: List[UInt8]) raises -> ThreeMfModel:
    """Unzip an OPC `.3mf` package via `fflate_gpu` and parse `3D/3dmodel.model` into `ThreeMfModel`."""
    if len(zip_bytes) < 4 or zip_bytes[0] != UInt8(0x50) or zip_bytes[1] != UInt8(0x4B):
        raise Error("Invalid .3mf archive: missing PKZIP header")

    var entries = zip_extract(zip_bytes)
    var model_idx = -1
    for i in range(len(entries)):
        if _is_model_entry_name(entries[i].name):
            model_idx = i
            break
    if model_idx < 0:
        raise Error("Invalid .3mf archive: missing 3D/3dmodel.model entry")

    var data = entries[model_idx].data.copy()
    var n = len(data)
    var model = ThreeMfModel("millimeter")

    var in_object = False
    var cur_mesh = ThreeMfMesh()
    var p = 0

    while p < n:
        # Advance to next '<'
        while p < n and data[p] != UInt8(60):
            p += 1
        if p + 1 >= n:
            break
        p += 1  # skip '<'

        # Skip XML processing instruction <?...?>
        if data[p] == UInt8(63):  # '?'
            while p < n and data[p] != UInt8(62):
                p += 1
            p += 1
            continue

        # Skip XML comment <!--...-->
        if data[p] == UInt8(33):  # '!'
            if p + 2 < n and data[p + 1] == UInt8(45) and data[p + 2] == UInt8(45):
                p += 3
                while p + 2 < n:
                    if data[p] == UInt8(45) and data[p + 1] == UInt8(45) and data[p + 2] == UInt8(62):
                        p += 3
                        break
                    p += 1
            else:
                while p < n and data[p] != UInt8(62):
                    p += 1
                p += 1
            continue

        # Closing tag </name>
        if data[p] == UInt8(47):  # '/'
            p += 1
            var ns = p
            while p < n and not _is_ws(data[p]) and data[p] != UInt8(62):
                p += 1
            var ne = p
            while p < n and data[p] != UInt8(62):
                p += 1
            if p < n:
                p += 1
            if _bytes_match_ascii(data, ns, ne, "object") and in_object:
                model.meshes.append(cur_mesh^)
                cur_mesh = ThreeMfMesh()
                in_object = False
            continue

        # Opening or self-closing tag <name attr="val" ... [/]>
        var ts = p
        while p < n and not _is_ws(data[p]) and data[p] != UInt8(47) and data[p] != UInt8(62):
            p += 1
        var te = p

        # Collect attributes within this tag up to '>'
        var a_ks = List[Int]()
        var a_ke = List[Int]()
        var a_vs = List[Int]()
        var a_ve = List[Int]()
        var self_closing = False

        while p < n:
            while p < n and _is_ws(data[p]):
                p += 1
            if p >= n:
                break
            if data[p] == UInt8(62):  # '>'
                p += 1
                break
            if data[p] == UInt8(47):  # '/'
                self_closing = True
                p += 1
                if p < n and data[p] == UInt8(62):
                    p += 1
                break

            # Attribute name
            var ks = p
            while p < n and data[p] != UInt8(61) and not _is_ws(data[p]) and data[p] != UInt8(62):
                p += 1
            var ke = p
            while p < n and _is_ws(data[p]):
                p += 1
            if p < n and data[p] == UInt8(61):  # '='
                p += 1
                while p < n and _is_ws(data[p]):
                    p += 1
                if p < n and (data[p] == UInt8(34) or data[p] == UInt8(39)):
                    var quote = data[p]
                    p += 1
                    var vs = p
                    while p < n and data[p] != quote:
                        p += 1
                    var ve = p
                    if p < n:
                        p += 1
                    a_ks.append(ks); a_ke.append(ke)
                    a_vs.append(vs); a_ve.append(ve)

        var n_attr = len(a_ks)

        # Dispatch parsed element
        if _bytes_match_ascii(data, ts, te, "vertex"):
            if in_object:
                var vx = 0.0; var vy = 0.0; var vz = 0.0
                for ai in range(n_attr):
                    if _bytes_match_ascii(data, a_ks[ai], a_ke[ai], "x"):
                        vx = _parse_f64_bytes(data, a_vs[ai], a_ve[ai])
                    elif _bytes_match_ascii(data, a_ks[ai], a_ke[ai], "y"):
                        vy = _parse_f64_bytes(data, a_vs[ai], a_ve[ai])
                    elif _bytes_match_ascii(data, a_ks[ai], a_ke[ai], "z"):
                        vz = _parse_f64_bytes(data, a_vs[ai], a_ve[ai])
                cur_mesh.verts.append(Vec3d(vx, vy, vz))
        elif _bytes_match_ascii(data, ts, te, "triangle"):
            if in_object:
                var v1 = 0; var v2 = 0; var v3 = 0
                for ai in range(n_attr):
                    if _bytes_match_ascii(data, a_ks[ai], a_ke[ai], "v1"):
                        v1 = _parse_int_bytes(data, a_vs[ai], a_ve[ai], 0)
                    elif _bytes_match_ascii(data, a_ks[ai], a_ke[ai], "v2"):
                        v2 = _parse_int_bytes(data, a_vs[ai], a_ve[ai], 0)
                    elif _bytes_match_ascii(data, a_ks[ai], a_ke[ai], "v3"):
                        v3 = _parse_int_bytes(data, a_vs[ai], a_ve[ai], 0)
                cur_mesh.tris.append((v1, v2, v3))
        elif _bytes_match_ascii(data, ts, te, "model"):
            for ai in range(n_attr):
                if _bytes_match_ascii(data, a_ks[ai], a_ke[ai], "unit"):
                    model.unit = _decode_xml_string(data, a_vs[ai], a_ve[ai])
        elif _bytes_match_ascii(data, ts, te, "base"):
            var mname = String("")
            var mcol = String("#FFFFFF")
            for ai in range(n_attr):
                if _bytes_match_ascii(data, a_ks[ai], a_ke[ai], "name"):
                    mname = _decode_xml_string(data, a_vs[ai], a_ve[ai])
                elif _bytes_match_ascii(data, a_ks[ai], a_ke[ai], "displaycolor"):
                    mcol = _decode_xml_string(data, a_vs[ai], a_ve[ai])
            model.materials.append(ThreeMfMaterial(mname, mcol))
        elif _bytes_match_ascii(data, ts, te, "object"):
            var oid = 0
            var oname = String("")
            var pindex = -1
            for ai in range(n_attr):
                if _bytes_match_ascii(data, a_ks[ai], a_ke[ai], "id"):
                    oid = _parse_int_bytes(data, a_vs[ai], a_ve[ai], 0)
                elif _bytes_match_ascii(data, a_ks[ai], a_ke[ai], "name"):
                    oname = _decode_xml_string(data, a_vs[ai], a_ve[ai])
                elif _bytes_match_ascii(data, a_ks[ai], a_ke[ai], "pindex"):
                    pindex = _parse_int_bytes(data, a_vs[ai], a_ve[ai], -1)
            cur_mesh = ThreeMfMesh(oid, oname, pindex)
            if self_closing:
                model.meshes.append(cur_mesh^)
                cur_mesh = ThreeMfMesh()
                in_object = False
            else:
                in_object = True
        elif _bytes_match_ascii(data, ts, te, "item"):
            var obj_id = 0
            var xf = _identity_transform_12()
            for ai in range(n_attr):
                if _bytes_match_ascii(data, a_ks[ai], a_ke[ai], "objectid"):
                    obj_id = _parse_int_bytes(data, a_vs[ai], a_ve[ai], 0)
                elif _bytes_match_ascii(data, a_ks[ai], a_ke[ai], "transform"):
                    xf = _parse_transform_12(data, a_vs[ai], a_ve[ai])
            model.items.append(ThreeMfBuildItem(obj_id, xf^))

    return model^
