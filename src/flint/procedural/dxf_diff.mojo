"""CAD Drawing Revision Diff & Scalloped Revision Cloud Generator (`flint.procedural.dxf_diff`).

Compares two `DxfDocument` revisions geometrically (invariant to entity order
and line reversal), classifies entities as unchanged/deleted/added/modified,
and generates padded scalloped arc-chain revision clouds around change clusters.
"""
from std.collections import List
from std.math import abs, max, min, sin, sqrt
from flint.core.math import Vec2
from flint.procedural.dxf import (
    DXF_ARC,
    DXF_CIRCLE,
    DXF_DIMENSION,
    DXF_ELLIPSE,
    DXF_INSERT,
    DXF_LINE,
    DXF_LWPOLYLINE,
    DXF_SPLINE,
    DXF_TEXT,
    DxfDocument,
    DxfEntity,
    entity_bounds,
    expand_dxf_inserts,
)


comptime _PI: Float32 = 3.14159265

comptime DIFF_UNCHANGED: Int = 0
comptime DIFF_DELETED: Int = 1
comptime DIFF_ADDED: Int = 2
comptime DIFF_MODIFIED: Int = 3


def diff_status_name(status: Int) -> String:
    if status == DIFF_DELETED:
        return "deleted"
    if status == DIFF_ADDED:
        return "added"
    if status == DIFF_MODIFIED:
        return "modified"
    return "unchanged"


struct DxfDiffItem(Copyable, Movable):
    var status: Int
    var entity: DxfEntity
    var old_index: Int
    var new_index: Int

    def __init__(out self, status: Int, entity: DxfEntity, old_index: Int, new_index: Int):
        self.status = status
        self.entity = entity.copy()
        self.old_index = old_index
        self.new_index = new_index


struct RevisionCloud(Copyable, Movable):
    var min_pt: Vec2
    var max_pt: Vec2
    var changed_count: Int
    var scallop_points: List[Vec2]

    def __init__(out self, min_pt: Vec2, max_pt: Vec2, changed_count: Int, var scallop_points: List[Vec2]):
        self.min_pt = min_pt
        self.max_pt = max_pt
        self.changed_count = changed_count
        self.scallop_points = scallop_points^


struct DxfDiffReport(Copyable, Movable):
    var old_name: String
    var new_name: String
    var units: String
    var unchanged_count: Int
    var deleted_count: Int
    var added_count: Int
    var modified_count: Int
    var items: List[DxfDiffItem]
    var clouds: List[RevisionCloud]

    def __init__(out self, old_name: String, new_name: String, units: String):
        self.old_name = old_name
        self.new_name = new_name
        self.units = units
        self.unchanged_count = 0
        self.deleted_count = 0
        self.added_count = 0
        self.modified_count = 0
        self.items = List[DxfDiffItem]()
        self.clouds = List[RevisionCloud]()


@always_inline
def _pt_near(ax: Float32, ay: Float32, bx: Float32, by: Float32, tol: Float32) -> Bool:
    return abs(ax - bx) <= tol and abs(ay - by) <= tol


@always_inline
def _angle_near_deg(a: Float32, b: Float32, tol_deg: Float32 = Float32(0.25)) -> Bool:
    var d = abs(a - b)
    while d >= Float32(360.0):
        d -= Float32(360.0)
    if d > Float32(180.0):
        d = Float32(360.0) - d
    return d <= tol_deg


def _entities_geom_equal(a: DxfEntity, b: DxfEntity, tol: Float32) -> Bool:
    if a.kind != b.kind or a.layer != b.layer:
        return False
    if a.kind == DXF_LINE:
        var fwd = _pt_near(a.x0, a.y0, b.x0, b.y0, tol) and _pt_near(a.x1, a.y1, b.x1, b.y1, tol)
        var rev = _pt_near(a.x0, a.y0, b.x1, b.y1, tol) and _pt_near(a.x1, a.y1, b.x0, b.y0, tol)
        return fwd or rev
    if a.kind == DXF_CIRCLE:
        return _pt_near(a.x0, a.y0, b.x0, b.y0, tol) and abs(a.radius - b.radius) <= tol
    if a.kind == DXF_ARC:
        return (
            _pt_near(a.x0, a.y0, b.x0, b.y0, tol)
            and abs(a.radius - b.radius) <= tol
            and abs(a.start_deg - b.start_deg) <= Float32(0.25)
            and abs(a.end_deg - b.end_deg) <= Float32(0.25)
        )
    if a.kind == DXF_TEXT:
        return (
            _pt_near(a.x0, a.y0, b.x0, b.y0, tol)
            and abs(a.text_height - b.text_height) <= tol
            and _angle_near_deg(a.rotation_deg, b.rotation_deg, Float32(0.25))
            and a.text == b.text
        )
    if a.kind == DXF_LWPOLYLINE:
        if a.closed != b.closed or len(a.points) != len(b.points):
            return False
        var n = len(a.points)
        if n == 0:
            return True
        var bulge_tol = max(Float32(1e-3), tol)
        var seg_count = n if a.closed else max(0, n - 1)
        var fwd = True
        for i in range(n):
            if not _pt_near(a.points[i].x, a.points[i].y, b.points[i].x, b.points[i].y, tol):
                fwd = False
                break
            if i < seg_count:
                var ba = a.bulges[i] if i < len(a.bulges) else Float32(0.0)
                var bb = b.bulges[i] if i < len(b.bulges) else Float32(0.0)
                if abs(ba - bb) > bulge_tol:
                    fwd = False
                    break
        if fwd:
            return True
        var rev = True
        for i in range(n):
            var bi = n - 1 - i
            if not _pt_near(a.points[i].x, a.points[i].y, b.points[bi].x, b.points[bi].y, tol):
                rev = False
                break
            if i < seg_count:
                var ba = a.bulges[i] if i < len(a.bulges) else Float32(0.0)
                # Reversed edge a[i]->a[i+1] matches b[bi-1]->b[bi] with negated bulge
                var b_seg = (bi - 1 + n) % n
                var bb = b.bulges[b_seg] if b_seg < len(b.bulges) else Float32(0.0)
                if abs(ba + bb) > bulge_tol:
                    rev = False
                    break
        return rev
    if a.kind == DXF_ELLIPSE:
        var same_center = _pt_near(a.x0, a.y0, b.x0, b.y0, tol)
        var same_maj = _pt_near(a.x1, a.y1, b.x1, b.y1, tol) or _pt_near(a.x1, a.y1, -b.x1, -b.y1, tol)
        return (
            same_center
            and same_maj
            and abs(a.ratio - b.ratio) <= max(Float32(1e-3), tol)
            and abs(a.start_deg - b.start_deg) <= Float32(0.25)
            and abs(a.end_deg - b.end_deg) <= Float32(0.25)
        )
    if a.kind == DXF_SPLINE:
        if a.closed != b.closed or len(a.points) != len(b.points):
            return False
        var n = len(a.points)
        if n == 0:
            return True
        var fwd = True
        for i in range(n):
            if not _pt_near(a.points[i].x, a.points[i].y, b.points[i].x, b.points[i].y, tol):
                fwd = False
                break
        if fwd:
            return True
        for i in range(n):
            var bi = n - 1 - i
            if not _pt_near(a.points[i].x, a.points[i].y, b.points[bi].x, b.points[bi].y, tol):
                return False
        return True
    if a.kind == DXF_DIMENSION:
        var fwd = _pt_near(a.x0, a.y0, b.x0, b.y0, tol) and _pt_near(a.x1, a.y1, b.x1, b.y1, tol)
        var rev = _pt_near(a.x0, a.y0, b.x1, b.y1, tol) and _pt_near(a.x1, a.y1, b.x0, b.y0, tol)
        return (
            (fwd or rev)
            and a.text == b.text
            and abs(a.text_height - b.text_height) <= tol
        )
    if a.kind == DXF_INSERT:
        return (
            a.block_name == b.block_name
            and _pt_near(a.x0, a.y0, b.x0, b.y0, tol)
            and abs(a.scale_x - b.scale_x) <= max(Float32(1e-3), tol)
            and abs(a.scale_y - b.scale_y) <= max(Float32(1e-3), tol)
            and abs(a.rotation_deg - b.rotation_deg) <= Float32(0.25)
        )
    return False


def _entity_center(e: DxfEntity) -> Vec2:
    var b = entity_bounds(e)
    return Vec2((b[0].x + b[1].x) * Float32(0.5), (b[0].y + b[1].y) * Float32(0.5))


def _build_scalloped_cloud(mn: Vec2, mx: Vec2, pad: Float32) -> List[Vec2]:
    """Builds a closed scalloped engineering revision-cloud polyline around `(mn, mx)`."""
    var x0 = mn.x - pad
    var y0 = mn.y - pad
    var x1 = mx.x + pad
    var y1 = mx.y + pad
    var w = max(Float32(1e-3), x1 - x0)
    var h = max(Float32(1e-3), y1 - y0)

    var corners: Array[Vec2, 4] = [
        Vec2(x0, y0),
        Vec2(x1, y0),
        Vec2(x1, y1),
        Vec2(x0, y1),
    ]
    var target_arc = max(Float32(1e-3), min(w, h) * Float32(0.35))
    var pts = List[Vec2]()

    for ei in range(4):
        var a = corners[ei]
        var b = corners[(ei + 1) % 4]
        var dx = b.x - a.x
        var dy = b.y - a.y
        var elen = sqrt(dx * dx + dy * dy)
        var n_arcs = max(2, min(14, Int(elen / target_arc + Float32(0.5))))
        # Outward normal for CCW rectangle (x0,y0)->(x1,y0)->(x1,y1)->(x0,y1) is (dy, -dx) / len
        var nx = dy / max(Float32(1e-6), elen)
        var ny = -dx / max(Float32(1e-6), elen)
        var bump = (elen / Float32(n_arcs)) * Float32(0.32)
        for ai in range(n_arcs):
            var t0 = Float32(ai) / Float32(n_arcs)
            var t1 = Float32(ai + 1) / Float32(n_arcs)
            for s in range(4):
                var frac = Float32(s) / Float32(4.0)
                var t = t0 + (t1 - t0) * frac
                var bulge = sin(frac * _PI) * bump
                pts.append(Vec2(a.x + dx * t + nx * bulge, a.y + dy * t + ny * bulge))
    return pts^


def generate_revision_clouds(items: List[DxfDiffItem], cluster_gap: Float32, pad: Float32) -> List[RevisionCloud]:
    """Clusters bounding boxes of non-unchanged entities into scalloped engineering revision clouds."""
    var boxes_mn = List[Vec2]()
    var boxes_mx = List[Vec2]()
    var counts = List[Int]()

    for i in range(len(items)):
        if items[i].status == DIFF_UNCHANGED:
            continue
        var b = entity_bounds(items[i].entity)
        boxes_mn.append(b[0])
        boxes_mx.append(b[1])
        counts.append(1)

    # Iteratively merge overlapping/nearby change boxes within `cluster_gap`
    var active = List[Bool](length=len(boxes_mn), fill=True)
    var merged = True
    while merged:
        merged = False
        for i in range(len(boxes_mn)):
            if not active[i]:
                continue
            for j in range(i + 1, len(boxes_mn)):
                if not active[j]:
                    continue
                var overlap_x = boxes_mn[i].x - cluster_gap <= boxes_mx[j].x and boxes_mx[i].x + cluster_gap >= boxes_mn[j].x
                var overlap_y = boxes_mn[i].y - cluster_gap <= boxes_mx[j].y and boxes_mx[i].y + cluster_gap >= boxes_mn[j].y
                if overlap_x and overlap_y:
                    boxes_mn[i] = Vec2(min(boxes_mn[i].x, boxes_mn[j].x), min(boxes_mn[i].y, boxes_mn[j].y))
                    boxes_mx[i] = Vec2(max(boxes_mx[i].x, boxes_mx[j].x), max(boxes_mx[i].y, boxes_mx[j].y))
                    counts[i] += counts[j]
                    active[j] = False
                    merged = True

    var clouds = List[RevisionCloud]()
    for i in range(len(boxes_mn)):
        if not active[i]:
            continue
        var sc = _build_scalloped_cloud(boxes_mn[i], boxes_mx[i], pad)
        clouds.append(RevisionCloud(boxes_mn[i], boxes_mx[i], counts[i], sc^))
    return clouds^


def diff_dxf_documents(
    old_doc: DxfDocument,
    new_doc: DxfDocument,
    tol: Float32 = Float32(1e-3),
) -> DxfDiffReport:
    """Computes geometric drawing revision diff (expanding `BLOCK`/`INSERT` references when defined,
    and comparing `LINE`/`CIRCLE`/`ARC`/`LWPOLYLINE`/`TEXT`/`ELLIPSE`/`SPLINE`/`DIMENSION`/`INSERT`)
    and generates scalloped revision clouds."""
    var old_eff = old_doc.copy()
    if len(old_eff.blocks) > 0:
        old_eff.entities = expand_dxf_inserts(old_doc)
    var new_eff = new_doc.copy()
    if len(new_eff.blocks) > 0:
        new_eff.entities = expand_dxf_inserts(new_doc)
    var rep = DxfDiffReport(old_eff.name, new_eff.name, new_eff.units)
    var n_old = len(old_eff.entities)
    var n_new = len(new_eff.entities)
    var old_matched = List[Bool](length=n_old, fill=False)
    var new_matched = List[Bool](length=n_new, fill=False)

    # Pass 1: Exact geometric matches -> UNCHANGED
    for oi in range(n_old):
        for ni in range(n_new):
            if new_matched[ni]:
                continue
            if _entities_geom_equal(old_eff.entities[oi], new_eff.entities[ni], tol):
                old_matched[oi] = True
                new_matched[ni] = True
                rep.unchanged_count += 1
                rep.items.append(DxfDiffItem(DIFF_UNCHANGED, new_eff.entities[ni], oi, ni))
                break

    # Compute drawing extent for modified-entity proximity radius
    var b_new = new_eff.compute_bounds()
    var extent = max(Float32(1.0), max(b_new[1].x - b_new[0].x, b_new[1].y - b_new[0].y))
    var mod_radius = extent * Float32(0.08)

    # Pass 2: Same kind + same layer + co-located center -> MODIFIED (e.g., resized bore or edited note)
    for oi in range(n_old):
        if old_matched[oi]:
            continue
        var ca = _entity_center(old_eff.entities[oi])
        var best_ni = -1
        var best_d = mod_radius
        for ni in range(n_new):
            if new_matched[ni]:
                continue
            if old_eff.entities[oi].kind != new_eff.entities[ni].kind:
                continue
            if old_eff.entities[oi].layer != new_eff.entities[ni].layer:
                continue
            var cb = _entity_center(new_eff.entities[ni])
            var d = sqrt((ca.x - cb.x) * (ca.x - cb.x) + (ca.y - cb.y) * (ca.y - cb.y))
            if d <= best_d:
                best_d = d
                best_ni = ni
        if best_ni >= 0:
            old_matched[oi] = True
            new_matched[best_ni] = True
            rep.modified_count += 1
            rep.items.append(DxfDiffItem(DIFF_MODIFIED, new_eff.entities[best_ni], oi, best_ni))

    # Pass 3: Remaining unmatched old -> DELETED, remaining unmatched new -> ADDED
    for oi in range(n_old):
        if not old_matched[oi]:
            rep.deleted_count += 1
            rep.items.append(DxfDiffItem(DIFF_DELETED, old_eff.entities[oi], oi, -1))
    for ni in range(n_new):
        if not new_matched[ni]:
            rep.added_count += 1
            rep.items.append(DxfDiffItem(DIFF_ADDED, new_eff.entities[ni], -1, ni))

    var pad = extent * Float32(0.03)
    var gap = extent * Float32(0.06)
    rep.clouds = generate_revision_clouds(rep.items, gap, pad)
    return rep^
