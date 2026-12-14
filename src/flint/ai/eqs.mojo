"""Environment Queries (EQS-style point queries) & NavMesh Cover Points (`flint.ai.eqs`, v5).

`EnvQuery` generates candidate points (grid, rings, or navmesh-sampled), optionally projects them
onto the navmesh, then runs weighted tests:
- `EQS_TEST_DISTANCE`: distance to a reference point (prefer near or far),
- `EQS_TEST_LOS`: physics line of sight from a reference eye (filter or score visible / hidden),
- `EQS_TEST_PATH_LENGTH`: navmesh path length from a reference point (unreachable points dropped),
- `EQS_TEST_DOT`: alignment of (point - ref) with a direction,
- `EQS_TEST_CUSTOM`: per-point scores supplied by the game (`set_custom_scores`).
Each scoring test min-max normalises its raw values over surviving items; the item score is the
weighted sum. `generate_cover_points` samples navmesh boundary edges backed by physics walls.
"""
from std.collections import Dict, List
from std.math import floor, sqrt, min, max, isfinite
from flint.core.math import Vec3
from flint.core.detmath import det_sin, det_cos, PI
from flint.ecs.world import Entity, World
from flint.physics.filter import CollisionFilter, CAT_ALL
from flint.physics.world import PhysicsWorld
from flint.nav.navmesh import NavMesh

comptime EQS_GEN_GRID: Int = 0
comptime EQS_GEN_RING: Int = 1
comptime EQS_GEN_NAVMESH: Int = 2

comptime EQS_TEST_DISTANCE: Int = 0
comptime EQS_TEST_LOS: Int = 1
comptime EQS_TEST_PATH_LENGTH: Int = 2
comptime EQS_TEST_DOT: Int = 3
comptime EQS_TEST_CUSTOM: Int = 4


struct EqsTest(Copyable, ImplicitlyCopyable, Movable):
    var kind: Int
    var ref_point: Vec3
    var direction: Vec3
    var weight: Float32
    var prefer_high: Bool  # score high raw values (far / long / visible / aligned)
    var filter_only: Bool  # discard failing items instead of scoring (LOS)
    var want_visible: Bool
    var eye_height: Float32
    var custom_slot: Int
    var use_threat_ref: Bool

    def __init__(out self, kind: Int, ref_point: Vec3 = Vec3(), weight: Float32 = 1.0, prefer_high: Bool = False):
        self.kind = kind
        self.ref_point = ref_point
        self.direction = Vec3(0.0, 0.0, 1.0)
        self.weight = weight
        self.prefer_high = prefer_high
        self.filter_only = False
        self.want_visible = True
        self.eye_height = 1.6
        self.custom_slot = -1
        self.use_threat_ref = False


@fieldwise_init
struct EqsItem(Copyable, ImplicitlyCopyable, Movable):
    var pos: Vec3
    var score: Float32
    var valid: Bool
    var poly: Int


struct EqsResult(Copyable, Movable):
    var items: List[EqsItem]
    var best_index: Int

    def __init__(out self):
        self.items = List[EqsItem]()
        self.best_index = -1

    def found(self) -> Bool:
        return self.best_index >= 0

    def best(self) -> Vec3:
        if self.best_index < 0:
            return Vec3()
        return self.items[self.best_index].pos

    def valid_count(self) -> Int:
        var n = 0
        for i in range(len(self.items)):
            if self.items[i].valid:
                n += 1
        return n


struct EnvQuery(Copyable, Movable):
    var gen_kind: Int
    var center: Vec3
    var radius: Float32  # grid half-extent / outer ring radius / navmesh sample radius
    var inner_radius: Float32
    var spacing: Float32
    var rings: Int
    var points_per_ring: Int
    var project_to_navmesh: Bool
    var tests: List[EqsTest]
    var custom_scores: List[List[Float32]]
    var los_filter: CollisionFilter
    var target_height: Float32

    def __init__(out self, gen_kind: Int = EQS_GEN_GRID, center: Vec3 = Vec3(), radius: Float32 = 5.0, spacing: Float32 = 1.0):
        self.gen_kind = gen_kind
        self.center = center
        self.radius = radius
        self.inner_radius = 0.0
        self.spacing = max(Float32(0.05), spacing)
        self.rings = 2
        self.points_per_ring = 12
        self.project_to_navmesh = True
        self.tests = List[EqsTest]()
        self.custom_scores = List[List[Float32]]()
        self.los_filter = CollisionFilter(CAT_ALL, CAT_ALL, 0)
        self.target_height = 1.0

    @staticmethod
    def grid(center: Vec3, half_extent: Float32, spacing: Float32) -> EnvQuery:
        return EnvQuery(EQS_GEN_GRID, center, half_extent, spacing)

    @staticmethod
    def ring(center: Vec3, inner_radius: Float32, outer_radius: Float32, rings: Int = 2, points_per_ring: Int = 12) -> EnvQuery:
        var q = EnvQuery(EQS_GEN_RING, center, outer_radius, 1.0)
        q.inner_radius = inner_radius
        q.rings = max(1, rings)
        q.points_per_ring = max(3, points_per_ring)
        return q^

    @staticmethod
    def navmesh_points(center: Vec3, radius: Float32, spacing: Float32) -> EnvQuery:
        return EnvQuery(EQS_GEN_NAVMESH, center, radius, spacing)

    def add_distance_test(mut self, point: Vec3, weight: Float32 = 1.0, prefer_far: Bool = False) -> Int:
        self.tests.append(EqsTest(EQS_TEST_DISTANCE, point, weight, prefer_far))
        return len(self.tests) - 1

    def add_los_test(mut self, eye: Vec3, want_visible: Bool = True, filter_only: Bool = True, weight: Float32 = 1.0) -> Int:
        var t = EqsTest(EQS_TEST_LOS, eye, weight, True)
        t.want_visible = want_visible
        t.filter_only = filter_only
        self.tests.append(t)
        return len(self.tests) - 1

    def bind_threat(mut self, threat_pos: Vec3):
        """Updates threat-referenced EQS tests (`ref_point`) to the live `threat_pos`.
        If any test has `use_threat_ref == True`, updates only those tests; otherwise updates
        LOS, Distance, and Dot tests so queries bound via `threat_key` track moving threats live."""
        var any_explicit = False
        for i in range(len(self.tests)):
            if self.tests[i].use_threat_ref:
                any_explicit = True
                break
        for i in range(len(self.tests)):
            if any_explicit:
                if self.tests[i].use_threat_ref:
                    self.tests[i].ref_point = threat_pos
            else:
                var k = self.tests[i].kind
                if k == EQS_TEST_LOS or k == EQS_TEST_DISTANCE or k == EQS_TEST_DOT:
                    self.tests[i].ref_point = threat_pos

    def add_path_length_test(mut self, from_point: Vec3, weight: Float32 = 1.0, prefer_short: Bool = True) -> Int:
        self.tests.append(EqsTest(EQS_TEST_PATH_LENGTH, from_point, weight, not prefer_short))
        return len(self.tests) - 1

    def add_dot_test(mut self, origin: Vec3, direction: Vec3, weight: Float32 = 1.0, prefer_aligned: Bool = True) -> Int:
        var t = EqsTest(EQS_TEST_DOT, origin, weight, prefer_aligned)
        t.direction = direction.normalized()
        self.tests.append(t)
        return len(self.tests) - 1

    def add_custom_test(mut self, weight: Float32 = 1.0, prefer_high: Bool = True) -> Int:
        var t = EqsTest(EQS_TEST_CUSTOM, Vec3(), weight, prefer_high)
        t.custom_slot = len(self.custom_scores)
        self.custom_scores.append(List[Float32]())
        self.tests.append(t)
        return t.custom_slot

    def set_custom_scores(mut self, slot: Int, scores: List[Float32]):
        """Raw per-item values for a custom test, aligned with `generate(nav)` output order."""
        if slot >= 0 and slot < len(self.custom_scores):
            self.custom_scores[slot] = scores.copy()

    def generate(self, nav: NavMesh) -> List[EqsItem]:
        var raw = List[Vec3]()
        if self.gen_kind == EQS_GEN_RING:
            for r in range(self.rings):
                var rad = self.radius if self.rings == 1 else self.inner_radius + (self.radius - self.inner_radius) * Float32(r) / Float32(self.rings - 1)
                for k in range(self.points_per_ring):
                    var a = Float32(2.0) * PI * Float32(k) / Float32(self.points_per_ring)
                    raw.append(self.center + Vec3(det_sin(a) * rad, 0.0, det_cos(a) * rad))
        else:
            var n = Int(self.radius / self.spacing)
            for iz in range(-n, n + 1):
                for ix in range(-n, n + 1):
                    var off = Vec3(Float32(ix) * self.spacing, 0.0, Float32(iz) * self.spacing)
                    if self.gen_kind == EQS_GEN_NAVMESH and off.length_squared() > self.radius * self.radius:
                        continue
                    raw.append(self.center + off)
        var items = List[EqsItem](capacity=len(raw))
        var project = self.project_to_navmesh or self.gen_kind == EQS_GEN_NAVMESH
        for i in range(len(raw)):
            if project and nav.poly_count() > 0:
                var near = nav.find_nearest_poly(raw[i], self.spacing * Float32(0.5) + Float32(0.05))
                if near[0] < 0:
                    continue
                items.append(EqsItem(near[1], 0.0, True, near[0]))
            else:
                items.append(EqsItem(raw[i], 0.0, True, -1))
        return items^

    def score(self, mut items: List[EqsItem], nav: NavMesh, world: PhysicsWorld) -> Int:
        """Runs all tests over `items`; returns the best valid index (first wins ties) or -1."""
        var n = len(items)
        var raw = List[Float32](length=n, fill=Float32(0.0))
        for ti in range(len(self.tests)):
            var t = self.tests[ti]
            for i in range(n):
                if not items[i].valid:
                    continue
                var p = items[i].pos
                if t.kind == EQS_TEST_DISTANCE:
                    raw[i] = (p - t.ref_point).length()
                elif t.kind == EQS_TEST_DOT:
                    var d = p - t.ref_point
                    d.y = 0.0
                    var l = d.length()
                    raw[i] = d.dot(t.direction) / l if l > Float32(1.0e-5) else Float32(0.0)
                elif t.kind == EQS_TEST_PATH_LENGTH:
                    var path = nav.find_path(t.ref_point, p)
                    if not path.found:
                        items[i].valid = False
                        continue
                    raw[i] = path.total_length
                elif t.kind == EQS_TEST_LOS:
                    var tgt = p + Vec3(0.0, self.target_height, 0.0)
                    var dvec = tgt - t.ref_point
                    var dist = dvec.length()
                    var visible = True
                    if dist > Float32(1.0e-4):
                        var hit = world.raycast(t.ref_point, dvec * (Float32(1.0) / dist), dist, self.los_filter)
                        visible = (not hit.hit) or hit.distance >= dist - Float32(0.05)
                    var good = visible == t.want_visible
                    if t.filter_only:
                        if not good:
                            items[i].valid = False
                        continue
                    raw[i] = Float32(1.0) if good else Float32(0.0)
                else:
                    var slot = t.custom_slot
                    if slot >= 0 and slot < len(self.custom_scores) and i < len(self.custom_scores[slot]):
                        raw[i] = self.custom_scores[slot][i]
                    else:
                        raw[i] = 0.0
            if t.kind == EQS_TEST_LOS and t.filter_only:
                continue
            # Min-max normalise over valid items and accumulate weighted score
            var lo = Float32(1.0e30)
            var hi = Float32(-1.0e30)
            for i in range(n):
                if items[i].valid:
                    lo = min(lo, raw[i])
                    hi = max(hi, raw[i])
            var span = hi - lo
            for i in range(n):
                if not items[i].valid:
                    continue
                var norm = (raw[i] - lo) / span if span > Float32(1.0e-6) else Float32(1.0)
                if not t.prefer_high:
                    norm = Float32(1.0) - norm if span > Float32(1.0e-6) else Float32(1.0)
                items[i].score += t.weight * norm
        var best = -1
        var best_s = Float32(-1.0e30)
        for i in range(n):
            if items[i].valid and items[i].score > best_s:
                best_s = items[i].score
                best = i
        return best

    def run(self, nav: NavMesh, world: PhysicsWorld) -> EqsResult:
        var res = EqsResult()
        res.items = self.generate(nav)
        res.best_index = self.score(res.items, nav, world)
        return res^


# =========================================================================
# Cover points from navmesh boundary edges
# =========================================================================

@fieldwise_init
struct CoverPoint(Copyable, ImplicitlyCopyable, Movable):
    var pos: Vec3  # standing position (pulled `agent_radius` inside the walkable edge)
    var wall_normal: Vec3  # unit XZ direction from the point toward the protecting wall
    var poly: Int
    var full_height: Bool  # wall still blocks at standing eye height (vs. low/crouch cover)


def generate_cover_points(
    nav: NavMesh,
    world: PhysicsWorld,
    spacing: Float32 = 1.0,
    agent_radius: Float32 = 0.4,
    crouch_height: Float32 = 0.8,
    stand_height: Float32 = 1.6,
    probe_dist: Float32 = 1.0,
) -> List[CoverPoint]:
    """Samples navmesh boundary edges (edges with no walkable polygon just outside) every `spacing`
    metres and keeps samples whose outward ray at `crouch_height` hits physics geometry."""
    var out = List[CoverPoint]()
    var filt = CollisionFilter(CAT_ALL, CAT_ALL, 0)
    var step = max(Float32(0.1), spacing)
    for pi in range(nav.poly_count()):
        var nv = len(nav.polys[pi].verts)
        for e in range(nv):
            var a = nav.polys[pi].verts[e]
            var b = nav.polys[pi].verts[(e + 1) % nv]
            var ex = b.x - a.x
            var ez = b.z - a.z
            var el = sqrt(ex * ex + ez * ez)
            if el < Float32(1.0e-3):
                continue
            # Outward normal for the CCW (+shoelace) polygon winding used by `NavMesh`
            var n_out = Vec3(ez / el, 0.0, -ex / el)
            var mid = (a + b) * Float32(0.5)
            var probe = mid + n_out * Float32(0.08)
            var outside = nav.find_nearest_poly(probe, Float32(0.03))
            if outside[0] >= 0:
                continue  # portal / interior edge
            var cnt = max(1, Int(el / step))
            for k in range(cnt):
                var t = (Float32(k) + Float32(0.5)) / Float32(cnt)
                var ep = a + (b - a) * t
                var stand = ep - n_out * agent_radius
                var origin_c = Vec3(stand.x, stand.y + crouch_height, stand.z)
                var hit = world.raycast(origin_c, n_out, agent_radius + probe_dist, filt)
                if not hit.hit:
                    continue
                var origin_s = Vec3(stand.x, stand.y + stand_height, stand.z)
                var hit_s = world.raycast(origin_s, n_out, agent_radius + probe_dist, filt)
                out.append(CoverPoint(stand, n_out, pi, hit_s.hit))
    return out^


def cover_protects(cp: CoverPoint, threat_pos: Vec3, min_dot: Float32 = 0.3) -> Bool:
    var d = threat_pos - cp.pos
    d.y = 0.0
    var l = d.length()
    if l < Float32(1.0e-4):
        return False
    return d.dot(cp.wall_normal) / l >= min_dot


def find_best_cover(
    points: List[CoverPoint],
    agent_pos: Vec3,
    threat_pos: Vec3,
    world: PhysicsWorld,
    crouch_height: Float32 = 0.8,
    max_dist: Float32 = -1.0,
) -> Int:
    """Nearest cover point (to `agent_pos`) whose wall faces the threat and blocks its line of sight.
    Distance-prunes and evaluates candidates in ascending squared-distance order via a min-heap so the
    first LOS-occluded point wins with minimal physics raycasts."""
    var n = len(points)
    if n == 0:
        return -1
    var has_max = isfinite(max_dist) and max_dist > Float32(0.0)
    var max_d2 = max_dist * max_dist if has_max else Float32(1.0e30)
    var heap_idx = List[Int](capacity=n)
    var heap_d2 = List[Float32](capacity=n)
    for i in range(n):
        var d2 = (points[i].pos - agent_pos).length_squared()
        if has_max and d2 > max_d2:
            continue
        if not cover_protects(points[i], threat_pos):
            continue
        heap_idx.append(i)
        heap_d2.append(d2)
    var m = len(heap_idx)
    if m == 0:
        return -1

    # Floyd bottom-up O(M) min-heap build on (d2, idx)
    var start = (m // 2) - 1
    while start >= 0:
        var cur = start
        while True:
            var l = cur * 2 + 1
            if l >= m:
                break
            var r = l + 1
            var sm = l
            if r < m and (
                heap_d2[r] < heap_d2[l]
                or (heap_d2[r] == heap_d2[l] and heap_idx[r] < heap_idx[l])
            ):
                sm = r
            if heap_d2[sm] < heap_d2[cur] or (
                heap_d2[sm] == heap_d2[cur] and heap_idx[sm] < heap_idx[cur]
            ):
                var td = heap_d2[cur]; heap_d2[cur] = heap_d2[sm]; heap_d2[sm] = td
                var ti = heap_idx[cur]; heap_idx[cur] = heap_idx[sm]; heap_idx[sm] = ti
                cur = sm
            else:
                break
        start -= 1

    var filt = CollisionFilter(CAT_ALL, CAT_ALL, 0)
    var hlen = m
    while hlen > 0:
        var idx = heap_idx[0]
        hlen -= 1
        if hlen > 0:
            heap_idx[0] = heap_idx[hlen]
            heap_d2[0] = heap_d2[hlen]
            var cur = 0
            while True:
                var l = cur * 2 + 1
                if l >= hlen:
                    break
                var r = l + 1
                var sm = l
                if r < hlen and (
                    heap_d2[r] < heap_d2[l]
                    or (heap_d2[r] == heap_d2[l] and heap_idx[r] < heap_idx[l])
                ):
                    sm = r
                if heap_d2[sm] < heap_d2[cur] or (
                    heap_d2[sm] == heap_d2[cur] and heap_idx[sm] < heap_idx[cur]
                ):
                    var td = heap_d2[cur]; heap_d2[cur] = heap_d2[sm]; heap_d2[sm] = td
                    var ti = heap_idx[cur]; heap_idx[cur] = heap_idx[sm]; heap_idx[sm] = ti
                    cur = sm
                else:
                    break

        var c = points[idx].pos + Vec3(0.0, crouch_height, 0.0)
        var dv = c - threat_pos
        var dist = dv.length()
        if dist < Float32(1.0e-3):
            continue
        var hit = world.raycast(threat_pos, dv * (Float32(1.0) / dist), dist, filt)
        if hit.hit and hit.distance < dist - Float32(0.05):
            return idx
    return -1


# =========================================================================
# Flint v6: Spatial-Hashed CoverMap & Time-Sliced Budgeted EnvQueryManager
# =========================================================================

comptime EQS_STATUS_IDLE: Int = 0
comptime EQS_STATUS_RUNNING: Int = 1
comptime EQS_STATUS_DONE: Int = 2


@always_inline
def _cover_cell_key(cx: Int, cz: Int) -> Int64:
    return (Int64(cx) << Int64(32)) ^ (Int64(cz) & Int64(0xFFFFFFFF))


struct CoverMap(Copyable, Movable):
    """Pre-baked spatial-hashed cache of `CoverPoint`s enabling O(cells + hits) cover queries
    via `Dict[Int64, List[Int]]` cell buckets instead of flat O(N) scans."""
    var points: List[CoverPoint]
    var cell_size: Float32
    var buckets: Dict[Int64, List[Int]]
    var baked_epoch: Int

    def __init__(out self, cell_size: Float32 = 4.0):
        self.points = List[CoverPoint]()
        self.cell_size = max(Float32(0.5), cell_size)
        self.buckets = Dict[Int64, List[Int]]()
        self.baked_epoch = -1

    def bake(
        mut self,
        nav: NavMesh,
        world: PhysicsWorld,
        spacing: Float32 = 1.0,
        crouch_height: Float32 = 0.8,
    ) -> Int:
        self.points = generate_cover_points(nav, world, spacing=spacing, crouch_height=crouch_height)
        self.buckets.clear()
        var inv_cs = Float32(1.0) / self.cell_size
        for i in range(len(self.points)):
            var cx = Int(floor(self.points[i].pos.x * inv_cs))
            var cz = Int(floor(self.points[i].pos.z * inv_cs))
            var key = _cover_cell_key(cx, cz)
            if key in self.buckets:
                try:
                    self.buckets[key].append(i)
                except:
                    pass
            else:
                var cell = List[Int]()
                cell.append(i)
                self.buckets[key] = cell^
        self.baked_epoch = nav.epoch
        return len(self.points)

    def query_radius(self, pos: Vec3, radius: Float32) -> List[CoverPoint]:
        var out = List[CoverPoint]()
        var r = max(Float32(0.1), radius)
        var r2 = r * r
        var inv_cs = Float32(1.0) / self.cell_size
        var c_rad = Int(r * inv_cs) + 1
        var cx0 = Int(floor(pos.x * inv_cs)) - c_rad
        var cx1 = Int(floor(pos.x * inv_cs)) + c_rad
        var cz0 = Int(floor(pos.z * inv_cs)) - c_rad
        var cz1 = Int(floor(pos.z * inv_cs)) + c_rad
        for cz in range(cz0, cz1 + 1):
            for cx in range(cx0, cx1 + 1):
                var key = _cover_cell_key(cx, cz)
                if key not in self.buckets:
                    continue
                try:
                    ref cell = self.buckets[key]
                    for bi in range(len(cell)):
                        var idx = cell[bi]
                        if (self.points[idx].pos - pos).length_squared() <= r2:
                            out.append(self.points[idx])
                except:
                    pass
        return out^

    def find_best_cover(
        self,
        agent_pos: Vec3,
        threat_pos: Vec3,
        world: PhysicsWorld,
        search_radius: Float32 = 12.0,
        crouch_height: Float32 = 0.8,
    ) -> Tuple[Bool, CoverPoint]:
        var cands = self.query_radius(agent_pos, search_radius)
        var idx = find_best_cover(cands, agent_pos, threat_pos, world, crouch_height)
        if idx >= 0 and idx < len(cands):
            return (True, cands[idx])
        return (False, CoverPoint(Vec3(), Vec3(), -1, False))


struct _PendingEqsJob(Copyable, Movable):
    var handle: Int
    var requester_entity_bits: UInt64  # 0 = unbound/system query; nonzero = auto-reaped on entity despawn
    var query: EnvQuery
    var items: List[EqsItem]
    var test_order: List[Int]   # cost-ordered: cheap geometric tests first, LOS/Path last
    var cur_test: Int
    var cur_item: Int
    var raw_vals: List[Float32]
    var status: Int
    var best_index: Int

    def __init__(out self, handle: Int, var query: EnvQuery, var items: List[EqsItem], requester_entity_bits: UInt64 = 0):
        self.handle = handle
        self.requester_entity_bits = requester_entity_bits
        self.query = query^
        self.items = items^
        self.test_order = List[Int]()
        # Cheap tests (DISTANCE, DOT, CUSTOM) first to filter early before LOS / PATH_LENGTH
        for ti in range(len(self.query.tests)):
            var k = self.query.tests[ti].kind
            if k == EQS_TEST_DISTANCE or k == EQS_TEST_DOT or k == EQS_TEST_CUSTOM:
                self.test_order.append(ti)
        for ti in range(len(self.query.tests)):
            var k = self.query.tests[ti].kind
            if k == EQS_TEST_LOS:
                self.test_order.append(ti)
        for ti in range(len(self.query.tests)):
            var k = self.query.tests[ti].kind
            if k == EQS_TEST_PATH_LENGTH:
                self.test_order.append(ti)
        self.cur_test = 0
        self.cur_item = 0
        self.raw_vals = List[Float32](length=len(self.items), fill=Float32(0.0))
        self.status = EQS_STATUS_RUNNING if len(self.test_order) > 0 and len(self.items) > 0 else EQS_STATUS_DONE
        self.best_index = 0 if len(self.items) > 0 else -1


struct EnvQueryManager(Copyable, Movable):
    """Time-sliced, globally frame-budgeted EQS job executor enforcing `max_ops_per_frame`
    across all active queries with round-robin fairness, cost-ordered early filtering, and
    automatic reaping of queries whose requester entity was despawned."""
    var jobs: List[_PendingEqsJob]
    var next_handle: Int
    var max_ops_per_frame: Int
    var ops_this_frame: Int
    var completed_queries: Int
    var reaped_queries: Int
    var round_robin_cursor: Int

    def __init__(out self, max_ops_per_frame: Int = 24):
        self.jobs = List[_PendingEqsJob]()
        self.next_handle = 1
        self.max_ops_per_frame = max(1, max_ops_per_frame)
        self.ops_this_frame = 0
        self.completed_queries = 0
        self.reaped_queries = 0
        self.round_robin_cursor = 0

    def active_count(self) -> Int:
        var n = 0
        for i in range(len(self.jobs)):
            if self.jobs[i].status == EQS_STATUS_RUNNING:
                n += 1
        return n

    def pending_count(self) -> Int:
        return len(self.jobs)

    def begin_frame(mut self):
        """Resets the global per-frame op counter so multiple calls share `max_ops_per_frame`."""
        self.ops_this_frame = 0

    def submit(mut self, query: EnvQuery, nav: NavMesh, requester_entity_bits: UInt64 = 0) -> Int:
        var items = query.generate(nav)
        var handle = self.next_handle
        self.next_handle += 1
        var job = _PendingEqsJob(handle, query.copy(), items^, requester_entity_bits)
        if job.status == EQS_STATUS_DONE:
            self.completed_queries += 1
        self.jobs.append(job^)
        return handle

    def submit_for_entity(mut self, entity: Entity, query: EnvQuery, nav: NavMesh) -> Int:
        """Submits an EQS query bound to `entity`; automatically reaped if `entity` despawns."""
        return self.submit(query, nav, entity.to_bits())

    def reap_despawned(mut self, ecs_world: World) -> Int:
        """Reaps any active or completed queries whose bound requester entity was despawned."""
        var reaped = 0
        var i = len(self.jobs) - 1
        while i >= 0:
            var bits = self.jobs[i].requester_entity_bits
            if bits != 0:
                if not ecs_world.is_alive(Entity.from_bits(bits)):
                    _ = self.jobs.pop(i)
                    reaped += 1
                    self.reaped_queries += 1
            i -= 1
        if len(self.jobs) > 0:
            self.round_robin_cursor = self.round_robin_cursor % len(self.jobs)
        else:
            self.round_robin_cursor = 0
        return reaped

    def status(self, handle: Int) -> Int:
        for i in range(len(self.jobs)):
            if self.jobs[i].handle == handle:
                return self.jobs[i].status
        return EQS_STATUS_IDLE

    def step_budgeted_ecs(
        mut self, ecs_world: World, nav: NavMesh, world: PhysicsWorld, reset_budget: Bool = True
    ) -> Int:
        """Reaps despawned-entity queries first, then steps active queries under `max_ops_per_frame`."""
        _ = self.reap_despawned(ecs_world)
        return self.step_budgeted(nav, world, reset_budget)

    @staticmethod
    def _finalize_test_for_job(mut job: _PendingEqsJob, ti: Int):
        ref t = job.query.tests[ti]
        var n_items = len(job.items)
        if not t.filter_only:
            var lo = Float32(1.0e30)
            var hi = Float32(-1.0e30)
            for k in range(n_items):
                if job.items[k].valid:
                    if job.raw_vals[k] < lo: lo = job.raw_vals[k]
                    if job.raw_vals[k] > hi: hi = job.raw_vals[k]
            var span = hi - lo
            for k in range(n_items):
                if not job.items[k].valid:
                    continue
                var norm = (job.raw_vals[k] - lo) / span if span > Float32(1.0e-6) else Float32(0.5)
                if not t.prefer_high:
                    norm = Float32(1.0) - norm
                job.items[k].score += norm * t.weight
        job.cur_test += 1
        job.cur_item = 0

    def step_budgeted(mut self, nav: NavMesh, world: PhysicsWorld, reset_budget: Bool = True) -> Int:
        """Advances pending EQS queries up to the global `self.max_ops_per_frame` budget across all
        active queries using round-robin fair slicing so no single query starves peers.
        Returns number of queries completed this frame."""
        if reset_budget:
            self.ops_this_frame = 0
        if self.ops_this_frame >= self.max_ops_per_frame or len(self.jobs) == 0:
            return 0
        var newly_done = 0
        var filt = CollisionFilter(CAT_ALL, CAT_ALL, 0)
        var n_jobs = len(self.jobs)
        var running_cnt = self.active_count()
        if running_cnt == 0:
            return 0
        var remaining = self.max_ops_per_frame - self.ops_this_frame
        var slice_per_job = max(1, remaining // running_cnt)
        var start_idx = self.round_robin_cursor % n_jobs

        # Pass 1: fair round-robin slice per running job; Pass 2: use any leftover frame budget
        for pass_i in range(2):
            if self.ops_this_frame >= self.max_ops_per_frame:
                break
            for off in range(n_jobs):
                if self.ops_this_frame >= self.max_ops_per_frame:
                    break
                var ji = (start_idx + off) % n_jobs
                ref job = self.jobs[ji]
                if job.status != EQS_STATUS_RUNNING:
                    continue
                var n_items = len(job.items)
                var job_cap = (
                    min(self.max_ops_per_frame, self.ops_this_frame + slice_per_job)
                    if pass_i == 0
                    else self.max_ops_per_frame
                )
                while job.cur_test < len(job.test_order) and self.ops_this_frame < job_cap:
                    var ti = job.test_order[job.cur_test]
                    ref t = job.query.tests[ti]
                    while job.cur_item < n_items and self.ops_this_frame < job_cap:
                        var ii = job.cur_item
                        job.cur_item += 1
                        if not job.items[ii].valid:
                            continue
                        self.ops_this_frame += 1
                        var val = Float32(0.0)
                        var pass_filter = True
                        if t.kind == EQS_TEST_DISTANCE:
                            val = (job.items[ii].pos - t.ref_point).length()
                        elif t.kind == EQS_TEST_DOT:
                            var dv = job.items[ii].pos - t.ref_point
                            var l = dv.length()
                            val = (dv * (Float32(1.0) / l)).dot(t.direction) if l > Float32(1.0e-5) else Float32(0.0)
                        elif t.kind == EQS_TEST_LOS:
                            var eye = t.ref_point + Vec3(0.0, t.eye_height, 0.0)
                            var target = job.items[ii].pos + Vec3(0.0, t.eye_height, 0.0)
                            var dv = target - eye
                            var dist = dv.length()
                            var visible = True
                            if dist > Float32(1.0e-3):
                                var hit = world.raycast(eye, dv * (Float32(1.0) / dist), dist, filt)
                                visible = not hit.hit or hit.distance >= dist - Float32(0.05)
                            val = Float32(1.0) if visible else Float32(0.0)
                            pass_filter = (visible == t.want_visible)
                        elif t.kind == EQS_TEST_PATH_LENGTH:
                            var path = nav.find_path(t.ref_point, job.items[ii].pos)
                            if not path.found:
                                pass_filter = False
                                val = Float32(1.0e6)
                            else:
                                val = path.total_length
                        elif t.kind == EQS_TEST_CUSTOM:
                            if t.custom_slot >= 0 and t.custom_slot < len(job.query.custom_scores):
                                ref cs = job.query.custom_scores[t.custom_slot]
                                val = cs[ii] if ii < len(cs) else Float32(0.0)

                        if t.filter_only and not pass_filter:
                            job.items[ii].valid = False
                        job.raw_vals[ii] = val

                    if job.cur_item >= n_items:
                        Self._finalize_test_for_job(job, ti)

                if job.cur_test >= len(job.test_order):
                    var best_i = -1
                    var best_s = Float32(-1.0e30)
                    for k in range(n_items):
                        if job.items[k].valid and job.items[k].score > best_s:
                            best_s = job.items[k].score
                            best_i = k
                    job.best_index = best_i
                    job.status = EQS_STATUS_DONE
                    self.completed_queries += 1
                    newly_done += 1
        self.round_robin_cursor = (start_idx + 1) % n_jobs
        return newly_done

    def cancel(mut self, handle: Int) -> Bool:
        """Cancels and removes an active or completed EQS job by handle."""
        if handle < 0:
            return False
        for i in range(len(self.jobs)):
            if self.jobs[i].handle == handle:
                _ = self.jobs.pop(i)
                return True
        return False

    def take_result(mut self, handle: Int) -> EqsResult:
        var res = EqsResult()
        for i in range(len(self.jobs)):
            if self.jobs[i].handle == handle:
                res.items = self.jobs[i].items.copy()
                res.best_index = self.jobs[i].best_index
                _ = self.jobs.pop(i)
                return res^
        return res^

    def evaluate_now(mut self, query: EnvQuery, nav: NavMesh, world: PhysicsWorld) -> EqsResult:
        """Evaluates `query` to completion through this `EnvQueryManager` (unified scoring/stats)."""
        var hid = self.submit(query, nav)
        if hid < 0:
            return EqsResult()
        var guard = 0
        while self.status(hid) == EQS_STATUS_RUNNING and guard < 4096:
            _ = self.step_budgeted(nav, world, True)
            guard += 1
        return self.take_result(hid)
