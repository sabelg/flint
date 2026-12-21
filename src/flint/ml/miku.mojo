"""MIKU Pure-Mojo PBR Texturing: MaxRects UV AutoPack, Multi-View SamplingPlan & 3D UV Inpainting
(`flint.ml.miku`).

100% Pure Mojo 1.2 (Apache-2.0 clean port of DreamTechAI/MIKU's core surface & UV algorithms,
zero C++/CUDA/OpenCV/pybind11 wrappers):
  - `MaxRectsBin` & `pack_uv_charts` & `autopack_mesh_uvs`: Port of `extra_libs/AutoPack/pack.cpp`
    with aspect-ratio regularization, Best-Short-Side-Fit placement, free-rect splitting &
    containment pruning, optional 90-deg rotation, and automatic 6-axis box-chart generation.
  - `ViewSamplingPlan` & `build_view_sampling_plan` & `composite_pbr_views`: Port of
    `miku/surface/baking.py` computing depth-tested view visibility & grazing-angle confidence
    ONCE and projecting both Albedo and Metallic-Roughness (ORM) maps through the exact same samples.
  - `inpaint_uv_atlas_3d`: Port of `miku/surface/inpaint.py` (`_vertex_fill` inverse-squared
    3D edge-length vertex-graph diffusion across seams + multi-pass 2D texel hole fill).
"""
from std.collections import List
from std.math import abs, ceil, cos, floor, max, min, sin, sqrt
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3


# ---------------------------------------------------------------------------
# 1. MaxRects UV Chart AutoPack (Port of MIKU `extra_libs/AutoPack/pack.cpp`)
# ---------------------------------------------------------------------------


comptime MAX_ASPECT_RATIO = Float32(4.0)
comptime ASPECT_PENALTY_W = Float32(0.03)
comptime PORTRAIT_PENALTY = Float32(0.01)


struct PackRect(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var w: Float32
    var h: Float32
    var chart_id: Int
    var rotated: Bool

    def __init__(
        out self,
        x: Float32 = 0.0,
        y: Float32 = 0.0,
        w: Float32 = 0.0,
        h: Float32 = 0.0,
        chart_id: Int = -1,
        rotated: Bool = False,
    ):
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.chart_id = chart_id
        self.rotated = rotated


def packing_rank_score(utilization: Float32, w: Float32, h: Float32) -> Float32:
    if w <= Float32(0.0) or h <= Float32(0.0):
        return Float32(-1.0)
    var ratio = max(w / h, h / w)
    var score = utilization - ASPECT_PENALTY_W * (ratio - Float32(1.0)) / (MAX_ASPECT_RATIO - Float32(1.0))
    if h > w:
        score -= PORTRAIT_PENALTY
    return score


struct MaxRectsBin(Copyable, Movable):
    var width: Float32
    var height: Float32
    var used_rects: List[PackRect]
    var free_rects: List[PackRect]
    var total_area: Float32

    def __init__(out self, width: Float32, height: Float32):
        self.width = width
        self.height = height
        self.used_rects = List[PackRect]()
        self.free_rects = List[PackRect]()
        self.free_rects.append(PackRect(0.0, 0.0, width, height, -1, False))
        self.total_area = 0.0

    def _split_free_node(mut self, free_node: PackRect, used: PackRect, mut out_new: List[PackRect]) -> Bool:
        if (
            used.x >= free_node.x + free_node.w
            or used.x + used.w <= free_node.x
            or used.y >= free_node.y + free_node.h
            or used.y + used.h <= free_node.y
        ):
            return False
        if used.x < free_node.x + free_node.w and used.x + used.w > free_node.x:
            if used.y > free_node.y and used.y < free_node.y + free_node.h:
                out_new.append(PackRect(free_node.x, free_node.y, free_node.w, used.y - free_node.y))
            if used.y + used.h < free_node.y + free_node.h:
                out_new.append(
                    PackRect(free_node.x, used.y + used.h, free_node.w, free_node.y + free_node.h - (used.y + used.h))
                )
        if used.y < free_node.y + free_node.h and used.y + used.h > free_node.y:
            if used.x > free_node.x and used.x < free_node.x + free_node.w:
                out_new.append(PackRect(free_node.x, free_node.y, used.x - free_node.x, free_node.h))
            if used.x + used.w < free_node.x + free_node.w:
                out_new.append(
                    PackRect(used.x + used.w, free_node.y, free_node.x + free_node.w - (used.x + used.w), free_node.h)
                )
        return True

    def _prune_free_list(mut self):
        var n = len(self.free_rects)
        var keep = List[Bool](length=n, fill=True)
        for i in range(n):
            if not keep[i]:
                continue
            var a = self.free_rects[i]
            for j in range(i + 1, n):
                if not keep[j]:
                    continue
                var b = self.free_rects[j]
                if (
                    a.x >= b.x
                    and a.y >= b.y
                    and a.x + a.w <= b.x + b.w
                    and a.y + a.h <= b.y + b.h
                ):
                    keep[i] = False
                    break
                if (
                    b.x >= a.x
                    and b.y >= a.y
                    and b.x + b.w <= a.x + a.w
                    and b.y + b.h <= a.y + a.h
                ):
                    keep[j] = False
        var pruned = List[PackRect](capacity=n)
        for i in range(n):
            if keep[i]:
                pruned.append(self.free_rects[i])
        self.free_rects = pruned^

    def insert(mut self, w: Float32, h: Float32, chart_id: Int, allow_rotate: Bool = True) -> Bool:
        """Best-Short-Side-Fit (BSSF) insertion into free rectangles."""
        var best_short = Float32(1.0e30)
        var best_long = Float32(1.0e30)
        var best_node = PackRect()
        var found = False

        for i in range(len(self.free_rects)):
            var fr = self.free_rects[i]
            if fr.w >= w and fr.h >= h:
                var ls = abs(fr.w - w)
                var rs = abs(fr.h - h)
                var short_s = min(ls, rs)
                var long_s = max(ls, rs)
                if short_s < best_short or (short_s == best_short and long_s < best_long):
                    best_short = short_s
                    best_long = long_s
                    best_node = PackRect(fr.x, fr.y, w, h, chart_id, False)
                    found = True
            if allow_rotate and fr.w >= h and fr.h >= w:
                var ls = abs(fr.w - h)
                var rs = abs(fr.h - w)
                var short_s = min(ls, rs)
                var long_s = max(ls, rs)
                if short_s < best_short or (short_s == best_short and long_s < best_long):
                    best_short = short_s
                    best_long = long_s
                    best_node = PackRect(fr.x, fr.y, h, w, chart_id, True)
                    found = True

        if not found:
            return False

        var next_free = List[PackRect](capacity=len(self.free_rects) * 2)
        for i in range(len(self.free_rects)):
            var fr = self.free_rects[i]
            if not self._split_free_node(fr, best_node, next_free):
                next_free.append(fr)
        self.free_rects = next_free^
        self._prune_free_list()
        self.used_rects.append(best_node)
        self.total_area += w * h
        return True

    def utilization(self) -> Float32:
        var bb = self.width * self.height
        if bb <= Float32(1.0e-7):
            return Float32(0.0)
        return self.total_area / bb


struct AutoPackResult(Copyable, Movable):
    var atlas_width: Float32
    var atlas_height: Float32
    var utilization: Float32
    var placements: List[PackRect]

    def __init__(out self):
        self.atlas_width = 1.0
        self.atlas_height = 1.0
        self.utilization = 0.0
        self.placements = List[PackRect]()

    def to_json(self) -> String:
        return (
            "{\"charts\":"
            + String(len(self.placements))
            + ",\"utilization\":"
            + String(self.utilization)
            + ",\"atlas\":["
            + String(self.atlas_width)
            + ","
            + String(self.atlas_height)
            + "]}"
        )


def pack_uv_charts(
    chart_sizes: List[Vec2], padding: Float32 = 0.01, allow_rotate: Bool = True
) -> AutoPackResult:
    """Packs variable-size UV charts via MaxRects BSSF with aspect-ratio search & binary sizing."""
    var res = AutoPackResult()
    var n = len(chart_sizes)
    if n == 0:
        return res^

    # Sort charts descending by area (deterministic insertion order)
    var order = List[Int](capacity=n)
    var areas = List[Float32](capacity=n)
    var total_area = Float32(0.0)
    var max_side = Float32(0.0)
    for i in range(n):
        order.append(i)
        var w = max(Float32(1.0e-4), chart_sizes[i].x) + padding
        var h = max(Float32(1.0e-4), chart_sizes[i].y) + padding
        var a = w * h
        areas.append(a)
        total_area += a
        max_side = max(max_side, max(w, h))

    for i in range(1, n):
        var oi = order[i]
        var ai = areas[oi]
        var j = i - 1
        while j >= 0 and areas[order[j]] < ai:
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = oi

    var side = max(max_side * Float32(1.05), sqrt(total_area) * Float32(1.12))
    var best_score = Float32(-1.0e9)
    for attempt in range(10):
        var bin = MaxRectsBin(side, side)
        var ok = True
        for k in range(n):
            var cid = order[k]
            var cw = max(Float32(1.0e-4), chart_sizes[cid].x) + padding
            var ch = max(Float32(1.0e-4), chart_sizes[cid].y) + padding
            if not bin.insert(cw, ch, cid, allow_rotate):
                ok = False
                break
        if ok:
            var max_x = Float32(0.0)
            var max_y = Float32(0.0)
            for i in range(len(bin.used_rects)):
                var r = bin.used_rects[i]
                max_x = max(max_x, r.x + r.w)
                max_y = max(max_y, r.y + r.h)
            var bw = max(Float32(1.0e-4), max_x)
            var bh = max(Float32(1.0e-4), max_y)
            var util = bin.total_area / (bw * bh)
            var sc = packing_rank_score(util, bw, bh)
            if sc > best_score:
                best_score = sc
                res.atlas_width = bw
                res.atlas_height = bh
                res.utilization = util
                res.placements = bin.used_rects.copy()
            side *= Float32(0.92)
        else:
            side *= Float32(1.18)
        _ = attempt
    return res^


def _pos_v(m: NativeMesh, vi: Int) -> Vec3:
    var b = vi * 3
    return Vec3(m.positions[b], m.positions[b + 1], m.positions[b + 2])


def autopack_mesh_uvs(mut mesh: NativeMesh, padding: Float32 = 0.015) -> AutoPackResult:
    """Assigns 6-axis planar UV charts grouped by dominant face normal and packs them cleanly
    into non-overlapping `[0..1]^2` UV space with `MaxRectsBin`!"""
    var fc = len(mesh.indices) // 3
    var vc = len(mesh.positions) // 3
    if fc == 0 or vc == 0:
        return AutoPackResult()

    # Unweld per-face corners cleanly so UV charts never bleed across sharp normal seams
    var new_pos = List[Float32](capacity=fc * 9)
    var new_nrm = List[Float32](capacity=fc * 9)
    var new_uv = List[Float32](capacity=fc * 6)
    var new_idx = List[Int](capacity=fc * 3)
    var chart_of_face = List[Int](capacity=fc)
    var raw_uv = List[Vec2](capacity=fc * 3)

    var cmin = List[Vec2](length=6, fill=Vec2(Float32(1.0e9), Float32(1.0e9)))
    var cmax = List[Vec2](length=6, fill=Vec2(Float32(-1.0e9), Float32(-1.0e9)))
    var chart_used = List[Bool](length=6, fill=False)
    var has_n = len(mesh.normals) >= vc * 3

    for f in range(fc):
        var i0 = mesh.indices[f * 3]
        var i1 = mesh.indices[f * 3 + 1]
        var i2 = mesh.indices[f * 3 + 2]
        var p0 = _pos_v(mesh, i0)
        var p1 = _pos_v(mesh, i1)
        var p2 = _pos_v(mesh, i2)
        var fn_vec = (p1 - p0).cross(p2 - p0).normalized()
        var ax = abs(fn_vec.x)
        var ay = abs(fn_vec.y)
        var az = abs(fn_vec.z)
        var cid: Int
        if ax >= ay and ax >= az:
            cid = 0 if fn_vec.x >= Float32(0.0) else 1
        elif ay >= ax and ay >= az:
            cid = 2 if fn_vec.y >= Float32(0.0) else 3
        else:
            cid = 4 if fn_vec.z >= Float32(0.0) else 5
        chart_of_face.append(cid)
        chart_used[cid] = True

        for k in range(3):
            var vi = i0 if k == 0 else (i1 if k == 1 else i2)
            var p = p0 if k == 0 else (p1 if k == 1 else p2)
            var uv: Vec2
            if cid < 2:
                uv = Vec2(p.z, p.y)
            elif cid < 4:
                uv = Vec2(p.x, p.z)
            else:
                uv = Vec2(p.x, p.y)
            raw_uv.append(uv)
            cmin[cid] = Vec2(min(cmin[cid].x, uv.x), min(cmin[cid].y, uv.y))
            cmax[cid] = Vec2(max(cmax[cid].x, uv.x), max(cmax[cid].y, uv.y))
            new_pos.append(p.x); new_pos.append(p.y); new_pos.append(p.z)
            if has_n:
                new_nrm.append(mesh.normals[vi * 3])
                new_nrm.append(mesh.normals[vi * 3 + 1])
                new_nrm.append(mesh.normals[vi * 3 + 2])
            else:
                new_nrm.append(fn_vec.x); new_nrm.append(fn_vec.y); new_nrm.append(fn_vec.z)
            new_idx.append(f * 3 + k)

    # Pack active charts with MaxRects
    var active_ids = List[Int]()
    var sizes = List[Vec2]()
    for cid in range(6):
        if chart_used[cid]:
            active_ids.append(cid)
            sizes.append(Vec2(max(Float32(0.05), cmax[cid].x - cmin[cid].x), max(Float32(0.05), cmax[cid].y - cmin[cid].y)))

    var packed = pack_uv_charts(sizes, padding=padding, allow_rotate=True)
    var slot_for_cid = List[PackRect](length=6, fill=PackRect())
    for i in range(len(packed.placements)):
        var pr = packed.placements[i]
        slot_for_cid[active_ids[pr.chart_id]] = pr

    var inv_w = Float32(1.0) / max(Float32(1.0e-5), packed.atlas_width)
    var inv_h = Float32(1.0) / max(Float32(1.0e-5), packed.atlas_height)
    var half_pad = padding * Float32(0.5)

    for f in range(fc):
        var cid = chart_of_face[f]
        var pr = slot_for_cid[cid]
        for k in range(3):
            var ruv = raw_uv[f * 3 + k]
            var lx = ruv.x - cmin[cid].x
            var ly = ruv.y - cmin[cid].y
            var u_out: Float32
            var v_out: Float32
            if pr.rotated:
                u_out = (pr.x + half_pad + ly) * inv_w
                v_out = (pr.y + half_pad + lx) * inv_h
            else:
                u_out = (pr.x + half_pad + lx) * inv_w
                v_out = (pr.y + half_pad + ly) * inv_h
            new_uv.append(max(Float32(0.001), min(Float32(0.999), u_out)))
            new_uv.append(max(Float32(0.001), min(Float32(0.999), v_out)))

    mesh.positions = new_pos^
    mesh.normals = new_nrm^
    mesh.texcoords = new_uv^
    mesh.indices = new_idx^
    return packed^


# ---------------------------------------------------------------------------
# 2. Reusable Multi-View SamplingPlan & PBR Compositing (MIKU `surface/baking.py`)
# ---------------------------------------------------------------------------


struct ViewCamera(Copyable, ImplicitlyCopyable, Movable):
    var azimuth_deg: Float32
    var elevation_deg: Float32
    var scale: Float32
    var width: Int
    var height: Int

    def __init__(
        out self,
        azimuth_deg: Float32 = 0.0,
        elevation_deg: Float32 = 0.0,
        scale: Float32 = 0.9,
        width: Int = 64,
        height: Int = 64,
    ):
        self.azimuth_deg = azimuth_deg
        self.elevation_deg = elevation_deg
        self.scale = scale
        self.width = width
        self.height = height

    def view_dir(self) -> Vec3:
        comptime DEG = Float32(0.0174532925)
        var az = self.azimuth_deg * DEG
        var el = self.elevation_deg * DEG
        return Vec3(cos(el) * sin(az), sin(el), cos(el) * cos(az)).normalized()

    def project(self, p: Vec3) -> Vec3:
        """Returns `(px, py, depth)` in orthographic view space (`depth` larger = closer to cam)."""
        var fwd = self.view_dir()
        var world_up = Vec3(0.0, 1.0, 0.0) if abs(fwd.y) < Float32(0.95) else Vec3(0.0, 0.0, 1.0)
        var right = world_up.cross(fwd).normalized()
        var up = fwd.cross(right).normalized()
        var x = p.dot(right) * self.scale
        var y = p.dot(up) * self.scale
        var z = p.dot(fwd)
        return Vec3(
            (x * Float32(0.5) + Float32(0.5)) * Float32(self.width - 1),
            (Float32(0.5) - y * Float32(0.5)) * Float32(self.height - 1),
            z,
        )


struct ViewSamplingPlan(Copyable, Movable):
    """Reusable per-view UV-to-image sampling coordinates & grazing-angle confidence weights."""

    var atlas_size: Int
    var texel_indices: List[Int]
    var view_u: List[Float32]
    var view_v: List[Float32]
    var confidence: List[Float32]
    var surface_mask: List[UInt8]
    var camera_depth: List[Float32]

    def __init__(out self, atlas_size: Int = 64):
        self.atlas_size = atlas_size
        self.texel_indices = List[Int]()
        self.view_u = List[Float32]()
        self.view_v = List[Float32]()
        self.confidence = List[Float32]()
        self.surface_mask = List[UInt8]()
        self.camera_depth = List[Float32]()


def build_view_sampling_plan(
    mesh: NativeMesh, cam: ViewCamera, atlas_size: Int = 64, cos_power: Float32 = 2.0,
    capture_masks: Bool = False, depth_tolerance: Float32 = 0.06,
) -> ViewSamplingPlan:
    """Computes depth-tested visibility & view-angle confidence ONCE so Albedo & ORM maps
    share identical geometric sampling (MIKU `projection_plan`)."""
    var plan = ViewSamplingPlan(atlas_size)
    var fc = len(mesh.indices) // 3
    var vc = len(mesh.positions) // 3
    if fc == 0 or vc == 0 or len(mesh.texcoords) < vc * 2:
        return plan^

    # 1. Rasterize depth buffer in camera space for exact self-occlusion testing
    var vw = cam.width
    var vh = cam.height
    var zbuf = List[Float32](length=vw * vh, fill=Float32(-1.0e9))
    var proj_pts = List[Vec3](capacity=vc)
    for v in range(vc):
        proj_pts.append(cam.project(_pos_v(mesh, v)))

    for f in range(fc):
        var a = proj_pts[mesh.indices[f * 3]]
        var b = proj_pts[mesh.indices[f * 3 + 1]]
        var c = proj_pts[mesh.indices[f * 3 + 2]]
        var den = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y)
        if abs(den) < Float32(1.0e-5):
            continue
        var inv_d = Float32(1.0) / den
        var x0 = max(0, Int(floor(min(a.x, min(b.x, c.x)))))
        var x1 = min(vw - 1, Int(ceil(max(a.x, max(b.x, c.x)))))
        var y0 = max(0, Int(floor(min(a.y, min(b.y, c.y)))))
        var y1 = min(vh - 1, Int(ceil(max(a.y, max(b.y, c.y)))))
        for py in range(y0, y1 + 1):
            for px in range(x0, x1 + 1):
                var w0 = ((b.y - c.y) * (Float32(px) - c.x) + (c.x - b.x) * (Float32(py) - c.y)) * inv_d
                var w1 = ((c.y - a.y) * (Float32(px) - c.x) + (a.x - c.x) * (Float32(py) - c.y)) * inv_d
                var w2 = Float32(1.0) - w0 - w1
                if w0 >= Float32(-0.002) and w1 >= Float32(-0.002) and w2 >= Float32(-0.002):
                    var z = a.z * w0 + b.z * w1 + c.z * w2
                    var zi = py * vw + px
                    if z > zbuf[zi]:
                        zbuf[zi] = z

    # 2. Rasterize UV triangles, check visibility against zbuf, record sampling plan
    if capture_masks:
        plan.surface_mask = List[UInt8](length=atlas_size * atlas_size, fill=0)
    var vdir = cam.view_dir()
    var has_n = len(mesh.normals) >= vc * 3
    var seen = List[Bool](length=atlas_size * atlas_size, fill=False)

    for f in range(fc):
        var i0 = mesh.indices[f * 3]
        var i1 = mesh.indices[f * 3 + 1]
        var i2 = mesh.indices[f * 3 + 2]
        var p0 = _pos_v(mesh, i0); var p1 = _pos_v(mesh, i1); var p2 = _pos_v(mesh, i2)
        var fn_vec = (p1 - p0).cross(p2 - p0).normalized()
        var n0 = Vec3(mesh.normals[i0 * 3], mesh.normals[i0 * 3 + 1], mesh.normals[i0 * 3 + 2]).normalized() if has_n else fn_vec
        var n1 = Vec3(mesh.normals[i1 * 3], mesh.normals[i1 * 3 + 1], mesh.normals[i1 * 3 + 2]).normalized() if has_n else fn_vec
        var n2 = Vec3(mesh.normals[i2 * 3], mesh.normals[i2 * 3 + 1], mesh.normals[i2 * 3 + 2]).normalized() if has_n else fn_vec

        var ux0 = mesh.texcoords[i0 * 2] * Float32(atlas_size - 1)
        var uy0 = (Float32(1.0) - mesh.texcoords[i0 * 2 + 1]) * Float32(atlas_size - 1)
        var ux1 = mesh.texcoords[i1 * 2] * Float32(atlas_size - 1)
        var uy1 = (Float32(1.0) - mesh.texcoords[i1 * 2 + 1]) * Float32(atlas_size - 1)
        var ux2 = mesh.texcoords[i2 * 2] * Float32(atlas_size - 1)
        var uy2 = (Float32(1.0) - mesh.texcoords[i2 * 2 + 1]) * Float32(atlas_size - 1)

        var den = (uy1 - uy2) * (ux0 - ux2) + (ux2 - ux1) * (uy0 - uy2)
        if abs(den) < Float32(1.0e-5):
            continue
        var inv_d = Float32(1.0) / den
        var tx0 = max(0, Int(floor(min(ux0, min(ux1, ux2)))))
        var tx1 = min(atlas_size - 1, Int(ceil(max(ux0, max(ux1, ux2)))))
        var ty0 = max(0, Int(floor(min(uy0, min(uy1, uy2)))))
        var ty1 = min(atlas_size - 1, Int(ceil(max(uy0, max(uy1, uy2)))))

        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                var tidx = ty * atlas_size + tx
                if seen[tidx]:
                    continue
                var w0 = ((uy1 - uy2) * (Float32(tx) - ux2) + (ux2 - ux1) * (Float32(ty) - uy2)) * inv_d
                var w1 = ((uy2 - uy0) * (Float32(tx) - ux2) + (ux0 - ux2) * (Float32(ty) - uy2)) * inv_d
                var w2 = Float32(1.0) - w0 - w1
                if w0 < Float32(-0.002) or w1 < Float32(-0.002) or w2 < Float32(-0.002):
                    continue
                if capture_masks:
                    plan.surface_mask[tidx] = 255
                var wp = p0 * w0 + p1 * w1 + p2 * w2
                var wn = (n0 * w0 + n1 * w1 + n2 * w2).normalized()
                var ndv = wn.dot(vdir)
                if ndv <= Float32(0.08):
                    continue
                var pr = cam.project(wp)
                var ipx = Int(floor(pr.x + Float32(0.5)))
                var ipy = Int(floor(pr.y + Float32(0.5)))
                if ipx < 0 or ipy < 0 or ipx >= vw or ipy >= vh:
                    continue
                # Compare depths in mesh-local units.
                if pr.z + depth_tolerance < zbuf[ipy * vw + ipx]:
                    continue
                var conf = ndv * ndv if cos_power >= Float32(1.5) else ndv
                seen[tidx] = True
                plan.texel_indices.append(tidx)
                plan.view_u.append(pr.x)
                plan.view_v.append(pr.y)
                plan.confidence.append(conf)
    if capture_masks:
        plan.camera_depth = zbuf^
    return plan^


def _sample_bilinear_rgba(img: List[UInt8], w: Int, h: Int, fx: Float32, fy: Float32) -> Vec3:
    var x0 = max(0, min(w - 1, Int(floor(fx))))
    var y0 = max(0, min(h - 1, Int(floor(fy))))
    var x1 = min(w - 1, x0 + 1)
    var y1 = min(h - 1, y0 + 1)
    var tx = max(Float32(0.0), min(Float32(1.0), fx - Float32(x0)))
    var ty = max(Float32(0.0), min(Float32(1.0), fy - Float32(y0)))

    var i00 = (y0 * w + x0) * 4
    var i10 = (y0 * w + x1) * 4
    var i01 = (y1 * w + x0) * 4
    var i11 = (y1 * w + x1) * 4

    var r = (Float32(img[i00]) * (1.0 - tx) + Float32(img[i10]) * tx) * (1.0 - ty) + (Float32(img[i01]) * (1.0 - tx) + Float32(img[i11]) * tx) * ty
    var g = (Float32(img[i00 + 1]) * (1.0 - tx) + Float32(img[i10 + 1]) * tx) * (1.0 - ty) + (Float32(img[i01 + 1]) * (1.0 - tx) + Float32(img[i11 + 1]) * tx) * ty
    var b = (Float32(img[i00 + 2]) * (1.0 - tx) + Float32(img[i10 + 2]) * tx) * (1.0 - ty) + (Float32(img[i01 + 2]) * (1.0 - tx) + Float32(img[i11 + 2]) * tx) * ty
    return Vec3(r, g, b)


struct MikuPbrAtlas(Copyable, Movable):
    var size: Int
    var albedo_rgba: List[UInt8]
    var orm_rgba: List[UInt8]
    var mask: List[UInt8]
    var covered_texels: Int
    var inpainted_texels: Int

    def __init__(out self, size: Int = 64):
        self.size = size
        self.albedo_rgba = List[UInt8](length=size * size * 4, fill=UInt8(0))
        self.orm_rgba = List[UInt8](length=size * size * 4, fill=UInt8(0))
        self.mask = List[UInt8](length=size * size, fill=UInt8(0))
        self.covered_texels = 0
        self.inpainted_texels = 0


def composite_pbr_views(
    plans: List[ViewSamplingPlan],
    albedo_views: List[List[UInt8]],
    orm_views: List[List[UInt8]],
    view_w: Int,
    view_h: Int,
    atlas_size: Int,
) -> MikuPbrAtlas:
    """Confidence-weighted compositing of multi-view Albedo & ORM (R=AO, G=Roughness, B=Metal)
    through shared `ViewSamplingPlan`s."""
    var out = MikuPbrAtlas(atlas_size)
    var n_pix = atlas_size * atlas_size
    var w_sum = List[Float32](length=n_pix, fill=Float32(0.0))
    var a_acc = List[Float32](length=n_pix * 3, fill=Float32(0.0))
    var o_acc = List[Float32](length=n_pix * 3, fill=Float32(0.0))

    var nv = min(len(plans), min(len(albedo_views), len(orm_views)))
    for vi in range(nv):
        ref pl = plans[vi]
        for i in range(len(pl.texel_indices)):
            var ti = pl.texel_indices[i]
            var c = pl.confidence[i]
            var ac = _sample_bilinear_rgba(albedo_views[vi], view_w, view_h, pl.view_u[i], pl.view_v[i])
            var oc = _sample_bilinear_rgba(orm_views[vi], view_w, view_h, pl.view_u[i], pl.view_v[i])
            w_sum[ti] += c
            a_acc[ti * 3] += ac.x * c; a_acc[ti * 3 + 1] += ac.y * c; a_acc[ti * 3 + 2] += ac.z * c
            o_acc[ti * 3] += oc.x * c; o_acc[ti * 3 + 1] += oc.y * c; o_acc[ti * 3 + 2] += oc.z * c

    for i in range(n_pix):
        if w_sum[i] > Float32(1.0e-5):
            var inv = Float32(1.0) / w_sum[i]
            out.mask[i] = UInt8(255)
            out.covered_texels += 1
            out.albedo_rgba[i * 4] = UInt8(max(0, min(255, Int(a_acc[i * 3] * inv + Float32(0.5)))))
            out.albedo_rgba[i * 4 + 1] = UInt8(max(0, min(255, Int(a_acc[i * 3 + 1] * inv + Float32(0.5)))))
            out.albedo_rgba[i * 4 + 2] = UInt8(max(0, min(255, Int(a_acc[i * 3 + 2] * inv + Float32(0.5)))))
            out.albedo_rgba[i * 4 + 3] = UInt8(255)

            out.orm_rgba[i * 4] = UInt8(max(0, min(255, Int(o_acc[i * 3] * inv + Float32(0.5)))))
            out.orm_rgba[i * 4 + 1] = UInt8(max(0, min(255, Int(o_acc[i * 3 + 1] * inv + Float32(0.5)))))
            out.orm_rgba[i * 4 + 2] = UInt8(max(0, min(255, Int(o_acc[i * 3 + 2] * inv + Float32(0.5)))))
            out.orm_rgba[i * 4 + 3] = UInt8(255)
    return out^


# ---------------------------------------------------------------------------
# 3. 3D Vertex-Graph Diffusion UV Inpainting (Port of MIKU `surface/inpaint.py`)
# ---------------------------------------------------------------------------


def inpaint_uv_atlas_3d(
    mesh: NativeMesh, mut rgba: List[UInt8], mut mask: List[UInt8], size: Int, pad_passes: Int = 8
) -> Int:
    """Propagates visible texel colors across occluded 3D mesh vertices via inverse-squared
    3D edge-length diffusion (`w = 1 / max(d, 1e-4)^2`), writes filled colors into unseen UV
    texels, and closes remaining UV-space holes with multi-pass dilation."""
    var vc = len(mesh.positions) // 3
    var fc = len(mesh.indices) // 3
    if vc == 0 or fc == 0 or len(mesh.texcoords) < vc * 2:
        return 0

    # Build 3D edge adjacency with inverse-squared distance weights (exact MIKU `_vertex_fill`!)
    var adj_v = List[List[Int]](capacity=vc)
    var adj_w = List[List[Float32]](capacity=vc)
    for _ in range(vc):
        adj_v.append(List[Int]())
        adj_w.append(List[Float32]())

    for f in range(fc):
        for k in range(3):
            var a = mesh.indices[f * 3 + k]
            var b = mesh.indices[f * 3 + ((k + 1) % 3)]
            var d = max(Float32(1.0e-4), (_pos_v(mesh, a) - _pos_v(mesh, b)).length())
            var inv = Float32(1.0) / d
            var w = inv * inv
            adj_v[a].append(b); adj_w[a].append(w)
            adj_v[b].append(a); adj_w[b].append(w)

    var v_col = List[Vec3](length=vc, fill=Vec3(0.0, 0.0, 0.0))
    var known = List[Bool](length=vc, fill=False)
    var pending = List[Int]()

    for v in range(vc):
        var tx = max(0, min(size - 1, Int(floor(mesh.texcoords[v * 2] * Float32(size - 1) + Float32(0.5)))))
        var ty = max(0, min(size - 1, Int(floor((Float32(1.0) - mesh.texcoords[v * 2 + 1]) * Float32(size - 1) + Float32(0.5)))))
        var idx = ty * size + tx
        if mask[idx] != UInt8(0):
            known[v] = True
            v_col[v] = Vec3(Float32(rgba[idx * 4]), Float32(rgba[idx * 4 + 1]), Float32(rgba[idx * 4 + 2]))
        else:
            pending.append(v)

    # Iterative in-place inverse-distance diffusion across occluded 3D vertices
    var rem_passes = 2
    var prev_missing = -1
    var iteration_guard = 0
    while rem_passes > 0 and iteration_guard < 64:
        iteration_guard += 1
        var missing = 0
        for pi in range(len(pending)):
            var v = pending[pi]
            var wsum = Float32(0.0)
            var csum = Vec3(0.0, 0.0, 0.0)
            for ei in range(len(adj_v[v])):
                var nb = adj_v[v][ei]
                if known[nb]:
                    var ew = adj_w[v][ei]
                    csum = csum + v_col[nb] * ew
                    wsum += ew
            if wsum > Float32(0.0):
                v_col[v] = csum * (Float32(1.0) / wsum)
                known[v] = True
            else:
                missing += 1
        if missing == 0:
            break
        rem_passes += -1 if missing == prev_missing else 1
        prev_missing = missing

    # Write diffused 3D vertex colors into unseen UV texels
    var filled = 0
    for v in range(vc):
        if not known[v]:
            continue
        var tx = max(0, min(size - 1, Int(floor(mesh.texcoords[v * 2] * Float32(size - 1) + Float32(0.5)))))
        var ty = max(0, min(size - 1, Int(floor((Float32(1.0) - mesh.texcoords[v * 2 + 1]) * Float32(size - 1) + Float32(0.5)))))
        var idx = ty * size + tx
        if mask[idx] == UInt8(0):
            rgba[idx * 4] = UInt8(max(0, min(255, Int(v_col[v].x + Float32(0.5)))))
            rgba[idx * 4 + 1] = UInt8(max(0, min(255, Int(v_col[v].y + Float32(0.5)))))
            rgba[idx * 4 + 2] = UInt8(max(0, min(255, Int(v_col[v].z + Float32(0.5)))))
            rgba[idx * 4 + 3] = UInt8(255)
            mask[idx] = UInt8(255)
            filled += 1

    # Multi-pass 2D UV hole fill (replaces OpenCV `cv2.inpaint`)
    for _ in range(max(1, pad_passes)):
        var next_rgba = rgba.copy()
        var next_mask = mask.copy()
        var step_filled = 0
        for y in range(size):
            for x in range(size):
                var idx = y * size + x
                if mask[idx] != UInt8(0):
                    continue
                var sr = 0; var sg = 0; var sb = 0; var cnt = 0
                for dy in range(-1, 2):
                    var ny = y + dy
                    if ny < 0 or ny >= size:
                        continue
                    for dx in range(-1, 2):
                        var nx = x + dx
                        if nx < 0 or nx >= size:
                            continue
                        var ni = ny * size + nx
                        if mask[ni] != UInt8(0):
                            sr += Int(rgba[ni * 4]); sg += Int(rgba[ni * 4 + 1]); sb += Int(rgba[ni * 4 + 2])
                            cnt += 1
                if cnt > 0:
                    next_rgba[idx * 4] = UInt8(sr // cnt)
                    next_rgba[idx * 4 + 1] = UInt8(sg // cnt)
                    next_rgba[idx * 4 + 2] = UInt8(sb // cnt)
                    next_rgba[idx * 4 + 3] = UInt8(255)
                    next_mask[idx] = UInt8(255)
                    step_filled += 1
        rgba = next_rgba^
        mask = next_mask^
        filled += step_filled
        if step_filled == 0:
            break
    return filled


# ---------------------------------------------------------------------------
# 4. SUPRA-Tex-Style Reference-View Surface-Aligned Pixel Locking
# ---------------------------------------------------------------------------


def lock_reference_view_pixels(
    mesh: NativeMesh,
    ref_cam: ViewCamera,
    ref_albedo: List[UInt8],
    ref_orm: List[UInt8],
    view_w: Int,
    view_h: Int,
    mut atlas: MikuPbrAtlas,
    min_cos_angle: Float32 = 0.45,
) -> Int:
    """Locks exact front-facing reference-view Albedo & ORM pixels directly into `atlas`
    before multi-view blending / 3D inpainting so sharp lettering, decals & material boundaries
    from the user's input image are preserved without multi-view blur."""
    var plan = build_view_sampling_plan(mesh, ref_cam, atlas_size=atlas.size, cos_power=1.0)
    var locked = 0
    for i in range(len(plan.texel_indices)):
        if plan.confidence[i] < min_cos_angle:
            continue
        var ti = plan.texel_indices[i]
        var ac = _sample_bilinear_rgba(ref_albedo, view_w, view_h, plan.view_u[i], plan.view_v[i])
        var oc = _sample_bilinear_rgba(ref_orm, view_w, view_h, plan.view_u[i], plan.view_v[i])
        atlas.albedo_rgba[ti * 4] = UInt8(max(0, min(255, Int(ac.x + Float32(0.5)))))
        atlas.albedo_rgba[ti * 4 + 1] = UInt8(max(0, min(255, Int(ac.y + Float32(0.5)))))
        atlas.albedo_rgba[ti * 4 + 2] = UInt8(max(0, min(255, Int(ac.z + Float32(0.5)))))
        atlas.albedo_rgba[ti * 4 + 3] = UInt8(255)
        atlas.orm_rgba[ti * 4] = UInt8(max(0, min(255, Int(oc.x + Float32(0.5)))))
        atlas.orm_rgba[ti * 4 + 1] = UInt8(max(0, min(255, Int(oc.y + Float32(0.5)))))
        atlas.orm_rgba[ti * 4 + 2] = UInt8(max(0, min(255, Int(oc.z + Float32(0.5)))))
        atlas.orm_rgba[ti * 4 + 3] = UInt8(255)
        if atlas.mask[ti] == UInt8(0):
            atlas.mask[ti] = UInt8(255)
            atlas.covered_texels += 1
        locked += 1
    return locked
