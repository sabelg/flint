"""Index-Addressed Radial-Edge B-Rep Topology, Atomic Euler Operators & PaveFiller (`flint.procedural.brep_topo`).

100% Pure Mojo 1.3 clean-room CAD topology engine:
  - Index-addressed Radial-Edge / Half-Edge arena (`TopoBRep`, `TopoVertex`, `TopoEdge`,
    `TopoHalfEdge`, `TopoLoop`, `TopoFace`, `TopoShell`) with Float64 `Vec3d` vertices and
    immutable `UInt64` `global_id` / `origin_id` provenance tracking.
  - Atomic Euler-Poincaré Operators preserving `V - E + F - R == 2 * (S - G)`:
      - `mvfs`  (Make Vertex, Face, Shell)
      - `mev` / `mev_at_he` (Make Edge, Vertex)
      - `mef` / `mef_he`    (Make Edge, Face)
      - `kemr`  (Kill Edge, Make Ring — inner hole loop)
      - `kfmrh` (Kill Face, Make Ring & Hole — through-hole genus + 1)
      - `esplit` (Split Edge + all radial half-edges)
      - `kef`   (Kill Edge, Face — dissolve smooth interior edge)
      - `kev`   (Kill Edge, Vertex — collapse spur or degree-2 collinear edge)
  - Exact topological verification `verify_euler_poincare() -> Tuple[Bool, Int, Int, Int, Int, Int, Int]`.
  - OCCT `BOPAlgo_PaveFiller`-style `Pave`, `PaveBlock`, `CommonBlock`, `split_edge_with_paves`,
    and `unify_common_blocks` preventing T-junctions by construction.
  - OCCT `ShapeUpgrade_UnifySameDomain`-style `unify_same_domain_faces` and `BRepHistory`
    (`modified`, `generated`, `deleted`).
"""
from std.collections import List
from std.math import abs, sqrt

from flint.procedural.brep import Vec3d

comptime TOPO_KIND_VERTEX: Int = 0
comptime TOPO_KIND_EDGE: Int = 1
comptime TOPO_KIND_FACE: Int = 2
comptime TOPO_KIND_SHELL: Int = 3


# ---------------------------------------------------------------------------
# Provenance History (OCCT BRepTools_History style)
# ---------------------------------------------------------------------------

@fieldwise_init
struct HistoryEntry(Copyable, ImplicitlyCopyable, Movable):
    """Single provenance edge mapping `from_id -> to_id`."""
    var from_id: UInt64
    var to_id: UInt64
    var kind: Int


struct BRepHistory(Copyable, Movable):
    """Tracks `modified`, `generated`, and `deleted` entity IDs across B-Rep operations."""
    var modified: List[HistoryEntry]
    var generated: List[HistoryEntry]
    var deleted: List[UInt64]

    def __init__(out self):
        self.modified = List[HistoryEntry]()
        self.generated = List[HistoryEntry]()
        self.deleted = List[UInt64]()

    def __init__(out self, *, copy: Self):
        self.modified = copy.modified.copy()
        self.generated = copy.generated.copy()
        self.deleted = copy.deleted.copy()

    def record_modified(mut self, from_id: UInt64, to_id: UInt64, kind: Int):
        self.modified.append(HistoryEntry(from_id, to_id, kind))

    def record_generated(mut self, from_id: UInt64, to_id: UInt64, kind: Int):
        self.generated.append(HistoryEntry(from_id, to_id, kind))

    def record_deleted(mut self, entity_id: UInt64):
        for i in range(len(self.deleted)):
            if self.deleted[i] == entity_id:
                return
        self.deleted.append(entity_id)

    def get_modified(self, from_id: UInt64) -> List[UInt64]:
        var res = List[UInt64]()
        for i in range(len(self.modified)):
            if self.modified[i].from_id == from_id:
                res.append(self.modified[i].to_id)
        return res^

    def get_generated(self, from_id: UInt64) -> List[UInt64]:
        var res = List[UInt64]()
        for i in range(len(self.generated)):
            if self.generated[i].from_id == from_id:
                res.append(self.generated[i].to_id)
        return res^

    def is_deleted(self, entity_id: UInt64) -> Bool:
        for i in range(len(self.deleted)):
            if self.deleted[i] == entity_id:
                return True
        return False


# ---------------------------------------------------------------------------
# PaveFiller Structures (Pave, PaveBlock, CommonBlock)
# ---------------------------------------------------------------------------

@fieldwise_init
struct Pave(Copyable, ImplicitlyCopyable, Movable):
    """Parameter-vertex split point on an edge (`0.0 < param < 1.0`)."""
    var param: Float64
    var vertex_id: Int
    var pos: Vec3d


@fieldwise_init
struct PaveBlock(Copyable, ImplicitlyCopyable, Movable):
    """Sub-interval `[t_start, t_end]` of an original edge after pave splitting."""
    var orig_edge: Int
    var split_edge: Int
    var v_start: Int
    var v_end: Int
    var t_start: Float64
    var t_end: Float64


struct CommonBlock(Copyable, Movable):
    """Unified group of coincident `PaveBlock`s sharing a single canonical `TopoEdge`."""
    var canon_edge: Int
    var v0: Int
    var v1: Int
    var pave_block_indices: List[Int]

    def __init__(out self, canon_edge: Int, v0: Int, v1: Int):
        self.canon_edge = canon_edge
        self.v0 = v0
        self.v1 = v1
        self.pave_block_indices = List[Int]()

    def __init__(out self, *, copy: Self):
        self.canon_edge = copy.canon_edge
        self.v0 = copy.v0
        self.v1 = copy.v1
        self.pave_block_indices = copy.pave_block_indices.copy()


# ---------------------------------------------------------------------------
# Radial-Edge / Half-Edge Arena Entities
# ---------------------------------------------------------------------------

@fieldwise_init
struct TopoVertex(Copyable, ImplicitlyCopyable, Movable):
    var pos: Vec3d
    var half_edge: Int
    var global_id: UInt64
    var origin_id: UInt64
    var alive: Bool


@fieldwise_init
struct TopoEdge(Copyable, ImplicitlyCopyable, Movable):
    var half_edge: Int
    var v0: Int
    var v1: Int
    var global_id: UInt64
    var origin_id: UInt64
    var alive: Bool


@fieldwise_init
struct TopoHalfEdge(Copyable, ImplicitlyCopyable, Movable):
    var vertex: Int
    var edge: Int
    var loop_id: Int
    var next: Int
    var prev: Int
    var radial_next: Int
    var radial_prev: Int
    var alive: Bool


@fieldwise_init
struct TopoLoop(Copyable, ImplicitlyCopyable, Movable):
    var half_edge: Int
    var face: Int
    var is_outer: Bool
    var next_loop: Int
    var alive: Bool


@fieldwise_init
struct TopoFace(Copyable, ImplicitlyCopyable, Movable):
    var outer_loop: Int
    var first_inner_loop: Int
    var shell: Int
    var normal: Vec3d
    var surface_id: Int
    var global_id: UInt64
    var origin_id: UInt64
    var alive: Bool


@fieldwise_init
struct TopoShell(Copyable, ImplicitlyCopyable, Movable):
    var first_face: Int
    var genus: Int
    var global_id: UInt64
    var origin_id: UInt64
    var alive: Bool


# ---------------------------------------------------------------------------
# TopoBRep Arena & Euler Operators
# ---------------------------------------------------------------------------

struct TopoBRep(Copyable, Movable):
    """Index-addressed Radial-Edge / Half-Edge B-Rep solid topology arena."""
    var vertices: List[TopoVertex]
    var edges: List[TopoEdge]
    var half_edges: List[TopoHalfEdge]
    var loops: List[TopoLoop]
    var faces: List[TopoFace]
    var shells: List[TopoShell]
    var next_global_id: UInt64
    var history: BRepHistory

    def __init__(out self):
        self.vertices = List[TopoVertex]()
        self.edges = List[TopoEdge]()
        self.half_edges = List[TopoHalfEdge]()
        self.loops = List[TopoLoop]()
        self.faces = List[TopoFace]()
        self.shells = List[TopoShell]()
        self.next_global_id = UInt64(1)
        self.history = BRepHistory()

    def __init__(out self, *, copy: Self):
        self.vertices = copy.vertices.copy()
        self.edges = copy.edges.copy()
        self.half_edges = copy.half_edges.copy()
        self.loops = copy.loops.copy()
        self.faces = copy.faces.copy()
        self.shells = copy.shells.copy()
        self.next_global_id = copy.next_global_id
        self.history = copy.history.copy()

    def _alloc_id(mut self) -> UInt64:
        var gid = self.next_global_id
        self.next_global_id += UInt64(1)
        return gid

    def _alloc_vertex(mut self, pos: Vec3d, origin_id: UInt64 = 0) -> Int:
        var gid = self._alloc_id()
        var oid = origin_id if origin_id != UInt64(0) else gid
        var idx = len(self.vertices)
        self.vertices.append(TopoVertex(pos, -1, gid, oid, True))
        return idx

    def _alloc_edge(
        mut self, v0: Int, v1: Int, origin_id: UInt64 = 0
    ) -> Int:
        var gid = self._alloc_id()
        var oid = origin_id if origin_id != UInt64(0) else gid
        var idx = len(self.edges)
        self.edges.append(TopoEdge(-1, v0, v1, gid, oid, True))
        return idx

    def _alloc_half_edge(
        mut self, vertex: Int, edge: Int, loop_id: Int
    ) -> Int:
        var idx = len(self.half_edges)
        self.half_edges.append(
            TopoHalfEdge(vertex, edge, loop_id, idx, idx, idx, idx, True)
        )
        return idx

    def _alloc_loop(mut self, face: Int, is_outer: Bool) -> Int:
        var idx = len(self.loops)
        self.loops.append(TopoLoop(-1, face, is_outer, -1, True))
        return idx

    def _alloc_face(
        mut self, shell: Int, surface_id: Int = -1, origin_id: UInt64 = 0
    ) -> Int:
        var gid = self._alloc_id()
        var oid = origin_id if origin_id != UInt64(0) else gid
        var idx = len(self.faces)
        self.faces.append(
            TopoFace(
                -1,
                -1,
                shell,
                Vec3d(0.0, 0.0, 0.0),
                surface_id,
                gid,
                oid,
                True,
            )
        )
        return idx

    def _alloc_shell(mut self, origin_id: UInt64 = 0) -> Int:
        var gid = self._alloc_id()
        var oid = origin_id if origin_id != UInt64(0) else gid
        var idx = len(self.shells)
        self.shells.append(TopoShell(-1, 0, gid, oid, True))
        return idx

    # -----------------------------------------------------------------------
    # Query & Maintenance Helpers
    # -----------------------------------------------------------------------

    def loop_half_edges(self, loop_id: Int) -> List[Int]:
        """Returns all half-edges around `loop_id` in traversal order."""
        var res = List[Int]()
        if loop_id < 0 or loop_id >= len(self.loops) or not self.loops[loop_id].alive:
            return res^
        var start = self.loops[loop_id].half_edge
        if start < 0:
            return res^
        var cur = start
        var limit = len(self.half_edges) + 1
        var steps = 0
        while steps < limit:
            res.append(cur)
            cur = self.half_edges[cur].next
            steps += 1
            if cur == start or cur < 0:
                break
        return res^

    def loop_vertices(self, loop_id: Int) -> List[Int]:
        """Returns ordered vertex indices around `loop_id`."""
        var hes = self.loop_half_edges(loop_id)
        var res = List[Int]()
        for i in range(len(hes)):
            res.append(self.half_edges[hes[i]].vertex)
        return res^

    def edge_radial_half_edges(self, edge_id: Int) -> List[Int]:
        """Returns all radial half-edges incident to `edge_id`."""
        var res = List[Int]()
        if edge_id < 0 or edge_id >= len(self.edges) or not self.edges[edge_id].alive:
            return res^
        var start = self.edges[edge_id].half_edge
        if start < 0:
            return res^
        var cur = start
        var limit = len(self.half_edges) + 1
        var steps = 0
        while steps < limit:
            res.append(cur)
            cur = self.half_edges[cur].radial_next
            steps += 1
            if cur == start or cur < 0:
                break
        return res^

    def find_he_in_loop(self, loop_id: Int, vertex_id: Int) -> Int:
        """Finds the first half-edge in `loop_id` originating at `vertex_id`."""
        var hes = self.loop_half_edges(loop_id)
        for i in range(len(hes)):
            if self.half_edges[hes[i]].vertex == vertex_id:
                return hes[i]
        return -1

    def find_edge_between(self, v0: Int, v1: Int) -> Int:
        """Finds an alive edge connecting `v0` and `v1` in either order, or `-1`."""
        for ei in range(len(self.edges)):
            if not self.edges[ei].alive:
                continue
            var e = self.edges[ei]
            if (e.v0 == v0 and e.v1 == v1) or (e.v0 == v1 and e.v1 == v0):
                return ei
        return -1

    def _repair_vertex_he(mut self, v_id: Int):
        if v_id < 0 or v_id >= len(self.vertices) or not self.vertices[v_id].alive:
            return
        var cur = self.vertices[v_id].half_edge
        if (
            cur >= 0
            and cur < len(self.half_edges)
            and self.half_edges[cur].alive
            and self.half_edges[cur].vertex == v_id
        ):
            return
        self.vertices[v_id].half_edge = -1
        for hi in range(len(self.half_edges)):
            if self.half_edges[hi].alive and self.half_edges[hi].vertex == v_id:
                self.vertices[v_id].half_edge = hi
                return

    def recompute_face_normal(mut self, face_id: Int):
        """Recomputes `face.normal` using Float64 Newell's method on its outer loop."""
        if face_id < 0 or face_id >= len(self.faces) or not self.faces[face_id].alive:
            return
        var lid = self.faces[face_id].outer_loop
        if lid < 0 or not self.loops[lid].alive:
            return
        var hes = self.loop_half_edges(lid)
        var n = len(hes)
        if n < 3 or self.half_edges[hes[0]].edge == -1:
            self.faces[face_id].normal = Vec3d(0.0, 0.0, 0.0)
            return
        var nx: Float64 = 0.0
        var ny: Float64 = 0.0
        var nz: Float64 = 0.0
        for i in range(n):
            var p0 = self.vertices[self.half_edges[hes[i]].vertex].pos
            var p1 = self.vertices[self.half_edges[hes[(i + 1) % n]].vertex].pos
            nx += (p0.y - p1.y) * (p0.z + p1.z)
            ny += (p0.z - p1.z) * (p0.x + p1.x)
            nz += (p0.x - p1.x) * (p0.y + p1.y)
        var l = sqrt(nx * nx + ny * ny + nz * nz)
        if l > 1e-15:
            self.faces[face_id].normal = Vec3d(nx / l, ny / l, nz / l)
        else:
            self.faces[face_id].normal = Vec3d(0.0, 0.0, 0.0)

    def _vertex_incident_edges(self, v_id: Int) -> List[Int]:
        var res = List[Int]()
        for ei in range(len(self.edges)):
            if not self.edges[ei].alive:
                continue
            if self.edges[ei].v0 == v_id or self.edges[ei].v1 == v_id:
                res.append(ei)
        return res^

    # -----------------------------------------------------------------------
    # Atomic Euler Operators
    # -----------------------------------------------------------------------

    def mvfs(
        mut self, pos: Vec3d, origin_id: UInt64 = 0
    ) -> Tuple[Int, Int, Int, Int]:
        """Make Vertex, Face, Shell (`ΔV=+1, ΔF=+1, ΔS=+1`).

        Returns `(shell_id, face_id, loop_id, vertex_id)`.
        """
        var s = self._alloc_shell(origin_id)
        var f = self._alloc_face(s, -1, origin_id)
        var l = self._alloc_loop(f, True)
        var v = self._alloc_vertex(pos, origin_id)
        var he = self._alloc_half_edge(v, -1, l)

        self.shells[s].first_face = f
        self.faces[f].outer_loop = l
        self.loops[l].half_edge = he
        self.vertices[v].half_edge = he
        return (s, f, l, v)

    def mev_at_he(
        mut self, he_out: Int, pos: Vec3d, origin_id: UInt64 = 0
    ) -> Tuple[Int, Int]:
        """Make Edge, Vertex (`ΔV=+1, ΔE=+1`) inserting a new edge from `he_out.vertex`.

        Returns `(edge_id, new_vertex_id)`.
        """
        var loop_id = self.half_edges[he_out].loop_id
        var v_from = self.half_edges[he_out].vertex
        var v_new = self._alloc_vertex(pos, origin_id)
        var e = self._alloc_edge(v_from, v_new, origin_id)

        if self.half_edges[he_out].edge == -1:
            # Promote degenerate single-vertex loop [v_from] to 2-half-edge strut loop.
            var he1 = he_out
            var he2 = self._alloc_half_edge(v_new, e, loop_id)
            self.half_edges[he1].edge = e
            self.half_edges[he1].next = he2
            self.half_edges[he1].prev = he2
            self.half_edges[he1].radial_next = he2
            self.half_edges[he1].radial_prev = he2

            self.half_edges[he2].next = he1
            self.half_edges[he2].prev = he1
            self.half_edges[he2].radial_next = he1
            self.half_edges[he2].radial_prev = he1

            self.edges[e].half_edge = he1
            self.vertices[v_from].half_edge = he1
            self.vertices[v_new].half_edge = he2
            self.loops[loop_id].half_edge = he1
            return (e, v_new)

        var he_in = self.half_edges[he_out].prev
        var he1 = self._alloc_half_edge(v_from, e, loop_id)
        var he2 = self._alloc_half_edge(v_new, e, loop_id)

        self.half_edges[he_in].next = he1
        self.half_edges[he1].prev = he_in
        self.half_edges[he1].next = he2
        self.half_edges[he2].prev = he1
        self.half_edges[he2].next = he_out
        self.half_edges[he_out].prev = he2

        self.half_edges[he1].radial_next = he2
        self.half_edges[he1].radial_prev = he2
        self.half_edges[he2].radial_next = he1
        self.half_edges[he2].radial_prev = he1

        self.edges[e].half_edge = he1
        self.vertices[v_new].half_edge = he2
        return (e, v_new)

    def mev(
        mut self,
        loop_id: Int,
        v_from: Int,
        pos: Vec3d,
        origin_id: UInt64 = 0,
    ) -> Tuple[Int, Int]:
        """Make Edge, Vertex (`ΔV=+1, ΔE=+1`) from `v_from` in `loop_id` to `pos`.

        Returns `(edge_id, new_vertex_id)`.
        """
        var he_out = self.find_he_in_loop(loop_id, v_from)
        if he_out < 0:
            return (-1, -1)
        return self.mev_at_he(he_out, pos, origin_id)

    def mef_he(
        mut self,
        loop_id: Int,
        he1: Int,
        he2: Int,
        origin_id: UInt64 = 0,
    ) -> Tuple[Int, Int, Int]:
        """Make Edge, Face (`ΔE=+1, ΔF=+1`) splitting `loop_id` between `he1.vertex` and `he2.vertex`.

        Returns `(edge_id, new_face_id, new_loop_id)`.
        """
        var v1 = self.half_edges[he1].vertex
        var v2 = self.half_edges[he2].vertex
        var old_face = self.loops[loop_id].face
        var shell_id = self.faces[old_face].shell

        var e = self._alloc_edge(v1, v2, origin_id)
        var new_face = self._alloc_face(shell_id, -1, origin_id)
        var new_loop = self._alloc_loop(new_face, True)
        self.faces[new_face].outer_loop = new_loop

        var he_new1 = self._alloc_half_edge(v1, e, new_loop)
        var he_new2 = self._alloc_half_edge(v2, e, loop_id)

        var he1_prev = self.half_edges[he1].prev
        var he2_prev = self.half_edges[he2].prev

        # Existing loop: he_new2 (v2->v1) -> he1 -> ... -> he2_prev -> he_new2
        self.half_edges[he_new2].next = he1
        self.half_edges[he1].prev = he_new2
        self.half_edges[he2_prev].next = he_new2
        self.half_edges[he_new2].prev = he2_prev

        # New loop: he_new1 (v1->v2) -> he2 -> ... -> he1_prev -> he_new1
        self.half_edges[he_new1].next = he2
        self.half_edges[he2].prev = he_new1
        self.half_edges[he1_prev].next = he_new1
        self.half_edges[he_new1].prev = he1_prev

        # Radial pairing
        self.half_edges[he_new1].radial_next = he_new2
        self.half_edges[he_new1].radial_prev = he_new2
        self.half_edges[he_new2].radial_next = he_new1
        self.half_edges[he_new2].radial_prev = he_new1

        self.edges[e].half_edge = he_new1
        self.loops[loop_id].half_edge = he_new2
        self.loops[new_loop].half_edge = he_new1

        # Reassign loop_id on all half-edges of new_loop
        var cur = he_new1
        var limit = len(self.half_edges) + 1
        var steps = 0
        while steps < limit:
            self.half_edges[cur].loop_id = new_loop
            cur = self.half_edges[cur].next
            steps += 1
            if cur == he_new1:
                break

        self.recompute_face_normal(old_face)
        self.recompute_face_normal(new_face)
        return (e, new_face, new_loop)

    def mef(
        mut self,
        loop_id: Int,
        v1: Int,
        v2: Int,
        origin_id: UInt64 = 0,
    ) -> Tuple[Int, Int, Int]:
        """Make Edge, Face (`ΔE=+1, ΔF=+1`) connecting `v1` and `v2` in `loop_id`.

        Returns `(edge_id, new_face_id, new_loop_id)`.
        """
        var he1 = self.find_he_in_loop(loop_id, v1)
        var he2 = self.find_he_in_loop(loop_id, v2)
        if he1 < 0 or he2 < 0 or he1 == he2:
            return (-1, -1, -1)
        return self.mef_he(loop_id, he1, he2, origin_id)

    def kemr(mut self, edge_id: Int, outer_vertex: Int = -1) -> Int:
        """Kill Edge, Make Ring (`ΔE=-1, ΔR=+1`): converts a bridge edge into an inner hole ring.

        Precondition: both radial half-edges of `edge_id` belong to the same loop.
        Returns the new inner ring `TopoLoop` ID (or `-1` if invalid).
        """
        var rad = self.edge_radial_half_edges(edge_id)
        if len(rad) != 2:
            return -1
        var he1 = rad[0]
        var he2 = rad[1]
        var lid = self.half_edges[he1].loop_id
        if lid != self.half_edges[he2].loop_id:
            return -1

        var face_id = self.loops[lid].face
        var u = self.half_edges[he1].vertex
        var v = self.half_edges[he2].vertex
        var edge_gid = self.edges[edge_id].global_id

        var ring_id = self._alloc_loop(face_id, False)
        self.loops[ring_id].next_loop = self.faces[face_id].first_inner_loop
        self.faces[face_id].first_inner_loop = ring_id

        if self.half_edges[he1].next == he2:
            # Spur ending at `v`: detach `v` as a single-vertex degenerate inner ring.
            var prev1 = self.half_edges[he1].prev
            var next2 = self.half_edges[he2].next
            if prev1 == he2:
                # Edge was the only edge in loop `lid`: both `u` and `v` become single-vertex loops.
                self.half_edges[he1].edge = -1
                self.half_edges[he1].next = he1
                self.half_edges[he1].prev = he1
                self.half_edges[he1].radial_next = he1
                self.half_edges[he1].radial_prev = he1
                self.loops[lid].half_edge = he1

                self.half_edges[he2].edge = -1
                self.half_edges[he2].loop_id = ring_id
                self.half_edges[he2].next = he2
                self.half_edges[he2].prev = he2
                self.half_edges[he2].radial_next = he2
                self.half_edges[he2].radial_prev = he2
                self.loops[ring_id].half_edge = he2
            else:
                self.half_edges[prev1].next = next2
                self.half_edges[next2].prev = prev1
                self.loops[lid].half_edge = next2

                self.half_edges[he1].alive = False
                self.half_edges[he2].edge = -1
                self.half_edges[he2].loop_id = ring_id
                self.half_edges[he2].next = he2
                self.half_edges[he2].prev = he2
                self.half_edges[he2].radial_next = he2
                self.half_edges[he2].radial_prev = he2
                self.loops[ring_id].half_edge = he2
                self.vertices[v].half_edge = he2
        elif self.half_edges[he2].next == he1:
            # Spur ending at `u`: detach `u` as a single-vertex degenerate inner ring.
            var prev2 = self.half_edges[he2].prev
            var next1 = self.half_edges[he1].next
            self.half_edges[prev2].next = next1
            self.half_edges[next1].prev = prev2
            self.loops[lid].half_edge = next1

            self.half_edges[he2].alive = False
            self.half_edges[he1].edge = -1
            self.half_edges[he1].loop_id = ring_id
            self.half_edges[he1].next = he1
            self.half_edges[he1].prev = he1
            self.half_edges[he1].radial_next = he1
            self.half_edges[he1].radial_prev = he1
            self.loops[ring_id].half_edge = he1
            self.vertices[u].half_edge = he1
        else:
            # General bridge edge splitting `lid` into two closed cycles:
            # Cycle A: he2.next -> ... -> he1.prev
            # Cycle B: he1.next -> ... -> he2.prev
            var prev1 = self.half_edges[he1].prev
            var next1 = self.half_edges[he1].next
            var prev2 = self.half_edges[he2].prev
            var next2 = self.half_edges[he2].next

            self.half_edges[prev1].next = next2
            self.half_edges[next2].prev = prev1

            self.half_edges[prev2].next = next1
            self.half_edges[next1].prev = prev2

            self.half_edges[he1].alive = False
            self.half_edges[he2].alive = False

            var outer_start = next2
            var inner_start = next1

            if outer_vertex >= 0:
                var found_in_a = False
                var cur_a = outer_start
                var limit = len(self.half_edges) + 1
                var steps = 0
                while steps < limit:
                    if self.half_edges[cur_a].vertex == outer_vertex:
                        found_in_a = True
                        break
                    cur_a = self.half_edges[cur_a].next
                    steps += 1
                    if cur_a == outer_start:
                        break
                if not found_in_a:
                    outer_start = next1
                    inner_start = next2

            self.loops[lid].half_edge = outer_start
            self.loops[ring_id].half_edge = inner_start

            var cur = inner_start
            var limit = len(self.half_edges) + 1
            var steps = 0
            while steps < limit:
                self.half_edges[cur].loop_id = ring_id
                cur = self.half_edges[cur].next
                steps += 1
                if cur == inner_start:
                    break

        self.edges[edge_id].alive = False
        self._repair_vertex_he(u)
        self._repair_vertex_he(v)
        self.history.record_deleted(edge_gid)
        self.recompute_face_normal(face_id)
        return ring_id

    def kfmrh(mut self, face_to_kill: Int, target_face: Int) -> Int:
        """Kill Face, Make Ring & Hole (`ΔF=-1, ΔR=+1`, same-shell `ΔG=+1` or cross-shell `ΔS=-1`).

        Moves `face_to_kill`'s outer loop into `target_face` as an inner hole ring,
        increasing the shell's genus by `+1` for same-shell through-holes.
        Returns the moved inner ring `TopoLoop` ID (or `-1` if invalid).
        """
        if (
            face_to_kill < 0
            or target_face < 0
            or face_to_kill == target_face
            or not self.faces[face_to_kill].alive
            or not self.faces[target_face].alive
        ):
            return -1

        var s_kill = self.faces[face_to_kill].shell
        var s_target = self.faces[target_face].shell
        var ring_id = self.faces[face_to_kill].outer_loop
        var face_gid = self.faces[face_to_kill].global_id

        # Convert face_to_kill's outer loop into an inner ring of target_face.
        self.loops[ring_id].is_outer = False
        self.loops[ring_id].face = target_face
        self.loops[ring_id].next_loop = self.faces[target_face].first_inner_loop
        self.faces[target_face].first_inner_loop = ring_id

        # Transfer any inner rings of face_to_kill onto target_face.
        var cur_inner = self.faces[face_to_kill].first_inner_loop
        while cur_inner != -1:
            var nxt = self.loops[cur_inner].next_loop
            self.loops[cur_inner].face = target_face
            self.loops[cur_inner].next_loop = self.faces[target_face].first_inner_loop
            self.faces[target_face].first_inner_loop = cur_inner
            cur_inner = nxt

        self.faces[face_to_kill].alive = False
        self.faces[face_to_kill].outer_loop = -1
        self.faces[face_to_kill].first_inner_loop = -1

        if s_kill == s_target:
            self.shells[s_target].genus += 1
        else:
            # Merge shell s_kill into s_target (`ΔS = -1`).
            self.shells[s_target].genus += self.shells[s_kill].genus
            for fi in range(len(self.faces)):
                if self.faces[fi].alive and self.faces[fi].shell == s_kill:
                    self.faces[fi].shell = s_target
            self.shells[s_kill].alive = False

        if self.shells[s_target].first_face == face_to_kill:
            self.shells[s_target].first_face = target_face

        self.history.record_deleted(face_gid)
        self.history.record_modified(
            self.faces[target_face].global_id,
            self.faces[target_face].global_id,
            TOPO_KIND_FACE,
        )
        return ring_id

    def esplit(mut self, edge_id: Int, pos: Vec3d) -> Tuple[Int, Int]:
        """Splits `edge_id` and ALL radial half-edges around it at `pos` (`ΔV=+1, ΔE=+1`).

        Returns `(new_vertex_id, new_edge_id)`.
        """
        if edge_id < 0 or edge_id >= len(self.edges) or not self.edges[edge_id].alive:
            return (-1, -1)

        var rad = self.edge_radial_half_edges(edge_id)
        if len(rad) == 0:
            return (-1, -1)

        var v0 = self.edges[edge_id].v0
        var v1 = self.edges[edge_id].v1
        var orig_edge_gid = self.edges[edge_id].global_id
        var orig_edge_oid = self.edges[edge_id].origin_id

        var v_mid = self._alloc_vertex(pos, orig_edge_oid)
        var e_new = self._alloc_edge(v_mid, v1, orig_edge_oid)
        self.edges[edge_id].v1 = v_mid

        var new_rad = List[Int]()
        for i in range(len(rad)):
            var he = rad[i]
            var lid = self.half_edges[he].loop_id
            if self.half_edges[he].vertex == v0:
                # Forward half-edge (v0 -> v1) becomes (v0 -> v_mid) followed by he_new (v_mid -> v1).
                var he_new = self._alloc_half_edge(v_mid, e_new, lid)
                var nxt = self.half_edges[he].next
                self.half_edges[he].next = he_new
                self.half_edges[he_new].prev = he
                self.half_edges[he_new].next = nxt
                self.half_edges[nxt].prev = he_new
                new_rad.append(he_new)
            else:
                # Backward half-edge (v1 -> v0) becomes he_new (v1 -> v_mid) followed by he (v_mid -> v0).
                var he_new = self._alloc_half_edge(v1, e_new, lid)
                var prv = self.half_edges[he].prev
                self.half_edges[prv].next = he_new
                self.half_edges[he_new].prev = prv
                self.half_edges[he_new].next = he
                self.half_edges[he].prev = he_new
                self.half_edges[he].vertex = v_mid
                if self.vertices[v1].half_edge == he:
                    self.vertices[v1].half_edge = he_new
                new_rad.append(he_new)

        # Link all new radial half-edges into a circular ring on e_new.
        var nr = len(new_rad)
        for i in range(nr):
            var cur = new_rad[i]
            var nxt = new_rad[(i + 1) % nr]
            var prv = new_rad[(i + nr - 1) % nr]
            self.half_edges[cur].radial_next = nxt
            self.half_edges[cur].radial_prev = prv
        self.edges[e_new].half_edge = new_rad[0]

        self._repair_vertex_he(v_mid)
        self._repair_vertex_he(v1)

        self.history.record_modified(
            orig_edge_gid, self.edges[edge_id].global_id, TOPO_KIND_EDGE
        )
        self.history.record_modified(
            orig_edge_gid, self.edges[e_new].global_id, TOPO_KIND_EDGE
        )
        self.history.record_generated(
            orig_edge_gid, self.vertices[v_mid].global_id, TOPO_KIND_VERTEX
        )
        return (v_mid, e_new)

    def kef(mut self, edge_id: Int) -> Int:
        """Kill Edge, Face (`ΔE=-1, ΔF=-1`): dissolves a 2-manifold edge to merge two faces.

        Returns the surviving face ID (or `-1` if `edge_id` does not separate two distinct faces).
        """
        var rad = self.edge_radial_half_edges(edge_id)
        if len(rad) != 2:
            return -1
        var he1 = rad[0]
        var he2 = rad[1]
        var l1 = self.half_edges[he1].loop_id
        var l2 = self.half_edges[he2].loop_id
        var f1 = self.loops[l1].face
        var f2 = self.loops[l2].face
        if f1 == f2 or l1 == l2:
            return -1
        # Deterministically keep the older (lower-index) face as the surviving face.
        if f1 > f2:
            var th = he1
            he1 = he2
            he2 = th
            var tl = l1
            l1 = l2
            l2 = tl
            var tf = f1
            f1 = f2
            f2 = tf

        var u = self.half_edges[he1].vertex
        var v = self.half_edges[he2].vertex
        var e_gid = self.edges[edge_id].global_id
        var f1_gid = self.faces[f1].global_id
        var f2_gid = self.faces[f2].global_id

        var prev1 = self.half_edges[he1].prev
        var next1 = self.half_edges[he1].next
        var prev2 = self.half_edges[he2].prev
        var next2 = self.half_edges[he2].next

        # Splice l1 and l2 together around he1 (u->v) and he2 (v->u).
        self.half_edges[prev1].next = next2
        self.half_edges[next2].prev = prev1
        self.half_edges[prev2].next = next1
        self.half_edges[next1].prev = prev2

        self.half_edges[he1].alive = False
        self.half_edges[he2].alive = False
        self.edges[edge_id].alive = False

        var start_he = next1 if next1 != he1 else next2
        self.loops[l1].half_edge = start_he
        var cur = start_he
        var limit = len(self.half_edges) + 1
        var steps = 0
        while steps < limit:
            self.half_edges[cur].loop_id = l1
            cur = self.half_edges[cur].next
            steps += 1
            if cur == start_he:
                break

        # Transfer all inner loops from f2 to f1 (and if l2 was an inner loop, keep f2's outer loop too?
        # Standard manifold face merge dissolves an edge between two outer loops).
        var cur_in = self.faces[f2].first_inner_loop
        while cur_in != -1:
            var nxt_in = self.loops[cur_in].next_loop
            if cur_in != l2:
                self.loops[cur_in].face = f1
                self.loops[cur_in].next_loop = self.faces[f1].first_inner_loop
                self.faces[f1].first_inner_loop = cur_in
            cur_in = nxt_in

        self.loops[l2].alive = False
        self.faces[f2].alive = False
        var sh = self.faces[f1].shell
        if self.shells[sh].first_face == f2:
            self.shells[sh].first_face = f1

        self._repair_vertex_he(u)
        self._repair_vertex_he(v)
        self.recompute_face_normal(f1)

        self.history.record_deleted(e_gid)
        self.history.record_deleted(f2_gid)
        self.history.record_modified(f2_gid, f1_gid, TOPO_KIND_FACE)
        return f1

    def kev(mut self, edge_id: Int, vertex_to_kill: Int) -> Int:
        """Kill Edge, Vertex (`ΔV=-1, ΔE=-1`): collapses a spur edge or contracts a degree-2 edge.

        Returns the surviving vertex ID (or `-1` if invalid).
        """
        if edge_id < 0 or edge_id >= len(self.edges) or not self.edges[edge_id].alive:
            return -1
        var v0 = self.edges[edge_id].v0
        var v1 = self.edges[edge_id].v1
        if vertex_to_kill != v0 and vertex_to_kill != v1:
            return -1
        var v_keep = v1 if vertex_to_kill == v0 else v0

        var rad = self.edge_radial_half_edges(edge_id)
        if len(rad) == 0:
            return -1

        var e_gid = self.edges[edge_id].global_id
        var vk_gid = self.vertices[vertex_to_kill].global_id
        var vkeep_gid = self.vertices[v_keep].global_id

        # Case 1: 2-half-edge spur / strut edge inside a single loop.
        if len(rad) == 2 and self.half_edges[rad[0]].loop_id == self.half_edges[rad[1]].loop_id:
            var he_a = rad[0]
            var he_b = rad[1]
            # Orient so he_a is (v_keep -> vertex_to_kill) and he_b is (vertex_to_kill -> v_keep).
            if self.half_edges[he_a].vertex == vertex_to_kill:
                var tmp = he_a
                he_a = he_b
                he_b = tmp
            if self.half_edges[he_a].next == he_b:
                var lid = self.half_edges[he_a].loop_id
                if self.half_edges[he_b].next == he_a:
                    # Only edge in loop: collapse back to degenerate single-vertex loop [v_keep].
                    self.half_edges[he_a].edge = -1
                    self.half_edges[he_a].next = he_a
                    self.half_edges[he_a].prev = he_a
                    self.half_edges[he_a].radial_next = he_a
                    self.half_edges[he_a].radial_prev = he_a
                    self.half_edges[he_b].alive = False
                    self.loops[lid].half_edge = he_a
                    self.vertices[v_keep].half_edge = he_a
                else:
                    var prv = self.half_edges[he_a].prev
                    var nxt = self.half_edges[he_b].next
                    self.half_edges[prv].next = nxt
                    self.half_edges[nxt].prev = prv
                    self.half_edges[he_a].alive = False
                    self.half_edges[he_b].alive = False
                    if self.loops[lid].half_edge == he_a or self.loops[lid].half_edge == he_b:
                        self.loops[lid].half_edge = nxt
                self.edges[edge_id].alive = False
                self.vertices[vertex_to_kill].alive = False
                self._repair_vertex_he(v_keep)
                self.history.record_deleted(e_gid)
                self.history.record_deleted(vk_gid)
                self.history.record_modified(vk_gid, vkeep_gid, TOPO_KIND_VERTEX)
                return v_keep

        # Case 2: General edge contraction (e.g. inverse of `esplit`).
        for i in range(len(rad)):
            var he = rad[i]
            var lid = self.half_edges[he].loop_id
            var prv = self.half_edges[he].prev
            var nxt = self.half_edges[he].next
            self.half_edges[prv].next = nxt
            self.half_edges[nxt].prev = prv
            if self.loops[lid].half_edge == he:
                self.loops[lid].half_edge = nxt
            self.half_edges[he].alive = False

        # Redirect all remaining alive half-edges & edges referencing vertex_to_kill -> v_keep.
        for hi in range(len(self.half_edges)):
            if self.half_edges[hi].alive and self.half_edges[hi].vertex == vertex_to_kill:
                self.half_edges[hi].vertex = v_keep
        for ei in range(len(self.edges)):
            if not self.edges[ei].alive or ei == edge_id:
                continue
            if self.edges[ei].v0 == vertex_to_kill:
                self.edges[ei].v0 = v_keep
            if self.edges[ei].v1 == vertex_to_kill:
                self.edges[ei].v1 = v_keep

        self.edges[edge_id].alive = False
        self.vertices[vertex_to_kill].alive = False
        self._repair_vertex_he(v_keep)

        self.history.record_deleted(e_gid)
        self.history.record_deleted(vk_gid)
        self.history.record_modified(vk_gid, vkeep_gid, TOPO_KIND_VERTEX)
        return v_keep

    # -----------------------------------------------------------------------
    # Euler-Poincaré Verification
    # -----------------------------------------------------------------------

    def verify_euler_poincare(
        self,
    ) -> Tuple[Bool, Int, Int, Int, Int, Int, Int]:
        """Verifies exact Euler-Poincaré `V - E + F - R == 2 * (S - G)` and link integrity.

        Returns `(ok, V, E, F, R, S, G)`.
        """
        var v_cnt = 0
        for i in range(len(self.vertices)):
            if self.vertices[i].alive:
                v_cnt += 1

        var e_cnt = 0
        for i in range(len(self.edges)):
            if self.edges[i].alive:
                e_cnt += 1

        var f_cnt = 0
        for i in range(len(self.faces)):
            if self.faces[i].alive:
                f_cnt += 1

        var r_cnt = 0
        for i in range(len(self.loops)):
            if self.loops[i].alive and not self.loops[i].is_outer:
                r_cnt += 1

        var s_cnt = 0
        var g_cnt = 0
        for i in range(len(self.shells)):
            if self.shells[i].alive:
                s_cnt += 1
                g_cnt += self.shells[i].genus

        var ok = (v_cnt - e_cnt + f_cnt - r_cnt) == 2 * (s_cnt - g_cnt)

        # Verify every alive loop is a closed double-linked cycle of alive half-edges.
        if ok:
            var max_he = len(self.half_edges) + 1
            for li in range(len(self.loops)):
                if not self.loops[li].alive:
                    continue
                var fid = self.loops[li].face
                if fid < 0 or fid >= len(self.faces) or not self.faces[fid].alive:
                    ok = False
                    break
                var start = self.loops[li].half_edge
                if start < 0 or start >= len(self.half_edges) or not self.half_edges[start].alive:
                    ok = False
                    break
                var cur = start
                var steps = 0
                var closed = False
                while steps < max_he:
                    var he = self.half_edges[cur]
                    if not he.alive or he.loop_id != li:
                        ok = False
                        break
                    if he.vertex < 0 or not self.vertices[he.vertex].alive:
                        ok = False
                        break
                    var nxt = he.next
                    if nxt < 0 or not self.half_edges[nxt].alive or self.half_edges[nxt].prev != cur:
                        ok = False
                        break
                    cur = nxt
                    steps += 1
                    if cur == start:
                        closed = True
                        break
                if not closed or not ok:
                    ok = False
                    break

        # Verify every alive edge has a valid closed radial cycle of alive half-edges.
        if ok:
            var max_he = len(self.half_edges) + 1
            for ei in range(len(self.edges)):
                if not self.edges[ei].alive:
                    continue
                var start = self.edges[ei].half_edge
                if start < 0 or start >= len(self.half_edges) or not self.half_edges[start].alive:
                    ok = False
                    break
                var cur = start
                var steps = 0
                var closed = False
                while steps < max_he:
                    var he = self.half_edges[cur]
                    if not he.alive or he.edge != ei:
                        ok = False
                        break
                    var rn = he.radial_next
                    if rn < 0 or not self.half_edges[rn].alive or self.half_edges[rn].radial_prev != cur:
                        ok = False
                        break
                    cur = rn
                    steps += 1
                    if cur == start:
                        closed = True
                        break
                if not closed or not ok:
                    ok = False
                    break

        return (ok, v_cnt, e_cnt, f_cnt, r_cnt, s_cnt, g_cnt)

    # -----------------------------------------------------------------------
    # OCCT BOPAlgo_PaveFiller Style PaveBlock / CommonBlock Unification
    # -----------------------------------------------------------------------

    def split_edge_with_paves(
        mut self, edge_id: Int, paves: List[Pave], param_tol: Float64 = 1e-12
    ) -> List[PaveBlock]:
        """Splits `edge_id` at sorted interior `paves`, returning ordered `PaveBlock`s.

        Splits ALL radial half-edges of `edge_id` simultaneously via `esplit`, preventing
        T-junctions on adjacent faces by construction.
        """
        var blocks = List[PaveBlock]()
        if edge_id < 0 or edge_id >= len(self.edges) or not self.edges[edge_id].alive:
            return blocks^

        var v0_orig = self.edges[edge_id].v0
        var v1_orig = self.edges[edge_id].v1
        var p0 = self.vertices[v0_orig].pos
        var p1 = self.vertices[v1_orig].pos

        # Filter interior paves (0 < t < 1) and insertion-sort by param ascending.
        var sorted_paves = List[Pave]()
        for i in range(len(paves)):
            var pv = paves[i]
            if pv.param <= param_tol or pv.param >= 1.0 - param_tol:
                continue
            sorted_paves.append(pv)

        for i in range(1, len(sorted_paves)):
            var key = sorted_paves[i]
            var j = i - 1
            while j >= 0 and sorted_paves[j].param > key.param:
                sorted_paves[j + 1] = sorted_paves[j]
                j -= 1
            sorted_paves[j + 1] = key

        # Deduplicate close paves.
        var unique_paves = List[Pave]()
        for i in range(len(sorted_paves)):
            if len(unique_paves) == 0 or abs(
                sorted_paves[i].param - unique_paves[len(unique_paves) - 1].param
            ) > param_tol:
                unique_paves.append(sorted_paves[i])

        if len(unique_paves) == 0:
            blocks.append(
                PaveBlock(edge_id, edge_id, v0_orig, v1_orig, 0.0, 1.0)
            )
            return blocks^

        var cur_edge = edge_id
        var cur_v = v0_orig
        var cur_t: Float64 = 0.0

        for i in range(len(unique_paves)):
            var pv = unique_paves[i]
            var split_pos = p0 + (p1 - p0) * pv.param
            if pv.vertex_id >= 0 and pv.vertex_id < len(self.vertices) and self.vertices[pv.vertex_id].alive:
                split_pos = self.vertices[pv.vertex_id].pos
            var sp = self.esplit(cur_edge, split_pos)
            var v_mid = sp[0]
            var next_edge = sp[1]
            blocks.append(
                PaveBlock(edge_id, cur_edge, cur_v, v_mid, cur_t, pv.param)
            )
            cur_edge = next_edge
            cur_v = v_mid
            cur_t = pv.param

        blocks.append(
            PaveBlock(edge_id, cur_edge, cur_v, v1_orig, cur_t, 1.0)
        )
        return blocks^

    def _merge_vertices_canonical(mut self, v_keep: Int, v_drop: Int):
        """Welds `v_drop` into `v_keep`, redirecting all incident half-edges and edges."""
        if v_keep == v_drop or not self.vertices[v_drop].alive:
            return
        var keep_gid = self.vertices[v_keep].global_id
        var drop_gid = self.vertices[v_drop].global_id

        for hi in range(len(self.half_edges)):
            if self.half_edges[hi].alive and self.half_edges[hi].vertex == v_drop:
                self.half_edges[hi].vertex = v_keep
        for ei in range(len(self.edges)):
            if not self.edges[ei].alive:
                continue
            if self.edges[ei].v0 == v_drop:
                self.edges[ei].v0 = v_keep
            if self.edges[ei].v1 == v_drop:
                self.edges[ei].v1 = v_keep

        self.vertices[v_drop].alive = False
        self._repair_vertex_he(v_keep)
        self.history.record_deleted(drop_gid)
        self.history.record_modified(drop_gid, keep_gid, TOPO_KIND_VERTEX)

    def _merge_edges_radial(mut self, canon_edge: Int, drop_edge: Int):
        """Splices all radial half-edges of `drop_edge` into `canon_edge`'s radial ring."""
        if canon_edge == drop_edge or not self.edges[drop_edge].alive:
            return
        var rad_drop = self.edge_radial_half_edges(drop_edge)
        if len(rad_drop) == 0:
            self.edges[drop_edge].alive = False
            return

        var canon_gid = self.edges[canon_edge].global_id
        var drop_gid = self.edges[drop_edge].global_id

        # Reassign edge index on dropped radial half-edges.
        for i in range(len(rad_drop)):
            self.half_edges[rad_drop[i]].edge = canon_edge

        # Splice circular radial rings:
        # canon_a -> canon_next  and  drop_a -> drop_next
        # becomes canon_a -> drop_next -> ... -> drop_a -> canon_next -> ... -> canon_a.
        var canon_a = self.edges[canon_edge].half_edge
        var canon_next = self.half_edges[canon_a].radial_next
        var drop_a = rad_drop[0]
        var drop_next = self.half_edges[drop_a].radial_next

        self.half_edges[canon_a].radial_next = drop_next
        self.half_edges[drop_next].radial_prev = canon_a
        self.half_edges[drop_a].radial_next = canon_next
        self.half_edges[canon_next].radial_prev = drop_a

        self.edges[drop_edge].alive = False
        self.history.record_deleted(drop_gid)
        self.history.record_modified(drop_gid, canon_gid, TOPO_KIND_EDGE)

    def unify_common_blocks(
        mut self, mut pave_blocks: List[PaveBlock], tol: Float64 = 1e-9
    ) -> List[CommonBlock]:
        """Welds coincident `PaveBlock` endpoints and merges coincident edges into `CommonBlock`s.

        Every geometrically coincident edge segment across participating faces/shells shares
        a single canonical `TopoEdge` with all half-edges united in its radial ring —
        eliminating duplicate coincident edges and T-junctions by construction.
        """
        var tol2 = tol * tol
        var n = len(pave_blocks)

        # Step 1: Collect unique vertex IDs referenced by pave_blocks and weld coincident ones.
        var verts = List[Int]()
        for i in range(n):
            var vs = pave_blocks[i].v_start
            var ve = pave_blocks[i].v_end
            var has_s = False
            var has_e = False
            for j in range(len(verts)):
                if verts[j] == vs:
                    has_s = True
                if verts[j] == ve:
                    has_e = True
            if not has_s:
                verts.append(vs)
            if not has_e and ve != vs:
                verts.append(ve)

        # Pairwise spatial welding within tolerance.
        for i in range(len(verts)):
            var vi = verts[i]
            if not self.vertices[vi].alive:
                continue
            var pi = self.vertices[vi].pos
            for j in range(i + 1, len(verts)):
                var vj = verts[j]
                if not self.vertices[vj].alive:
                    continue
                var d = self.vertices[vj].pos - pi
                if d.dot(d) <= tol2:
                    self._merge_vertices_canonical(vi, vj)
                    # Rewrite pave_blocks endpoints to canonical vi.
                    for k in range(n):
                        if pave_blocks[k].v_start == vj:
                            pave_blocks[k].v_start = vi
                        if pave_blocks[k].v_end == vj:
                            pave_blocks[k].v_end = vi

        # Step 2: Group pave_blocks sharing the same unordered endpoint pair {v_start, v_end}.
        var visited = List[Bool]()
        for _ in range(n):
            visited.append(False)

        var commons = List[CommonBlock]()
        for i in range(n):
            if visited[i]:
                continue
            visited[i] = True
            var a0 = pave_blocks[i].v_start
            var a1 = pave_blocks[i].v_end
            var canon_e = pave_blocks[i].split_edge
            var cb = CommonBlock(canon_e, a0, a1)
            cb.pave_block_indices.append(i)

            for j in range(i + 1, n):
                if visited[j]:
                    continue
                var b0 = pave_blocks[j].v_start
                var b1 = pave_blocks[j].v_end
                if (a0 == b0 and a1 == b1) or (a0 == b1 and a1 == b0):
                    visited[j] = True
                    cb.pave_block_indices.append(j)
                    var drop_e = pave_blocks[j].split_edge
                    if drop_e != canon_e and self.edges[drop_e].alive:
                        self._merge_edges_radial(canon_e, drop_e)
                        pave_blocks[j].split_edge = canon_e

            commons.append(cb^)

        return commons^

    # -----------------------------------------------------------------------
    # OCCT ShapeUpgrade_UnifySameDomain Style Coplanar Face Unification
    # -----------------------------------------------------------------------

    def _faces_same_domain(
        self, f1: Int, f2: Int, normal_tol: Float64, dist_tol: Float64
    ) -> Bool:
        if f1 == f2 or not self.faces[f1].alive or not self.faces[f2].alive:
            return False
        if self.faces[f1].shell != self.faces[f2].shell:
            return False
        var s1 = self.faces[f1].surface_id
        var s2 = self.faces[f2].surface_id
        if s1 >= 0 and s2 >= 0 and s1 != s2:
            return False
        var n1 = self.faces[f1].normal
        var n2 = self.faces[f2].normal
        if n1.length() < 0.5 or n2.length() < 0.5:
            return False
        if n1.dot(n2) < 1.0 - normal_tol:
            return False
        var l1 = self.faces[f1].outer_loop
        var l2 = self.faces[f2].outer_loop
        var p1 = self.vertices[self.half_edges[self.loops[l1].half_edge].vertex].pos
        var p2 = self.vertices[self.half_edges[self.loops[l2].half_edge].vertex].pos
        return abs((p2 - p1).dot(n1)) <= dist_tol

    def _cleanup_collinear_vertices(mut self, angle_tol: Float64 = 1e-9):
        """Removes valence-1 spurs and valence-2 collinear vertices created by face merges."""
        var changed = True
        while changed:
            changed = False
            for vi in range(len(self.vertices)):
                if not self.vertices[vi].alive:
                    continue
                var inc = self._vertex_incident_edges(vi)
                if len(inc) == 1:
                    # Valence-1 spur edge inside a merged face.
                    var eid = inc[0]
                    var rad = self.edge_radial_half_edges(eid)
                    if (
                        len(rad) == 2
                        and self.half_edges[rad[0]].loop_id == self.half_edges[rad[1]].loop_id
                    ):
                        if self.kev(eid, vi) >= 0:
                            changed = True
                            break
                elif len(inc) == 2:
                    # Valence-2 vertex: collapse if the two incident edges are collinear
                    # and bound the exact same pair of loops (or faces).
                    var e0 = inc[0]
                    var e1 = inc[1]
                    var r0 = self.edge_radial_half_edges(e0)
                    var r1 = self.edge_radial_half_edges(e1)
                    if len(r0) != 2 or len(r1) != 2:
                        continue
                    var f0a = self.loops[self.half_edges[r0[0]].loop_id].face
                    var f0b = self.loops[self.half_edges[r0[1]].loop_id].face
                    var f1a = self.loops[self.half_edges[r1[0]].loop_id].face
                    var f1b = self.loops[self.half_edges[r1[1]].loop_id].face
                    var same_pair = (f0a == f1a and f0b == f1b) or (
                        f0a == f1b and f0b == f1a
                    )
                    if not same_pair:
                        continue
                    var u0 = self.edges[e0].v1 if self.edges[e0].v0 == vi else self.edges[e0].v0
                    var u1 = self.edges[e1].v1 if self.edges[e1].v0 == vi else self.edges[e1].v0
                    if u0 == u1:
                        continue
                    var p_v = self.vertices[vi].pos
                    var d0 = self.vertices[u0].pos - p_v
                    var d1 = self.vertices[u1].pos - p_v
                    var l0 = d0.length()
                    var l1 = d1.length()
                    if l0 < 1e-15 or l1 < 1e-15:
                        continue
                    # Opposite directions from vi -> collinear!
                    var cos_ang = d0.dot(d1) / (l0 * l1)
                    if cos_ang <= -1.0 + angle_tol:
                        if self.kev(e1, vi) >= 0:
                            changed = True
                            break

    def unify_same_domain_faces(
        mut self, normal_tol: Float64 = 1e-9, dist_tol: Float64 = 1e-9
    ) -> Int:
        """Merges adjacent coplanar same-domain faces via `kef` and collapses collinear edges via `kev`.

        Returns the total number of faces merged (dissolved).
        """
        for fi in range(len(self.faces)):
            if self.faces[fi].alive:
                self.recompute_face_normal(fi)

        var merged = 0
        var changed = True
        while changed:
            changed = False
            for ei in range(len(self.edges)):
                if not self.edges[ei].alive:
                    continue
                var rad = self.edge_radial_half_edges(ei)
                if len(rad) != 2:
                    continue
                var f1 = self.loops[self.half_edges[rad[0]].loop_id].face
                var f2 = self.loops[self.half_edges[rad[1]].loop_id].face
                if self._faces_same_domain(f1, f2, normal_tol, dist_tol):
                    if self.kef(ei) >= 0:
                        merged += 1
                        changed = True
                        break

        self._cleanup_collinear_vertices(normal_tol)
        return merged
