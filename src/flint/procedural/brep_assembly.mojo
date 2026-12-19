"""Parametric B-Rep Assemblies & Transactional History (`flint.procedural.brep_assembly`).

100% Pure Mojo 1.2 clean-room CAD assembly & transaction manager:
  - `BRepInstance`: placed solid instance (`solid_index`, `translation`, `rotation`, `scale`, `mirrored`).
  - `BRepAssembly`: shared solid library + hierarchical instance placements (`translate_instance`,
    `rotate_instance`, `scale_instance`, `mirror_instance`), world-space solid evaluation
    (`world_solid`), aggregate measurement (`measure_all`), and world-space ray picking
    (`pick_world_face`).
  - Transactional History: `mark() -> Int`, `rollback(mark_id) -> Bool`, `commit(mark_id) -> Bool`,
    and `dry_run_validate(candidate)` so AI agents and configurators can test edits and roll back
    cleanly on validation failure.
"""
from std.collections import List
from std.math import max, min

from flint.core.math import Quat, Vec3
from flint.procedural.brep import (
    BRepSolid,
    brep_mirrored,
    brep_transformed,
)
from flint.procedural.brep_query import (
    BRepFaceHit,
    BRepMeasureResult,
    BRepValidityReport,
    brep_measure,
    brep_pick_face,
    brep_validate,
)


struct BRepInstance(Copyable, Movable):
    var id: String
    var solid_index: Int
    var translation: Vec3
    var rotation: Quat
    var scale: Vec3
    var mirrored: Bool
    var mirror_plane_point: Vec3
    var mirror_plane_normal: Vec3
    var visible: Bool

    def __init__(
        out self,
        id: String = "inst",
        solid_index: Int = 0,
        translation: Vec3 = Vec3(),
        rotation: Quat = Quat.identity(),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
    ):
        self.id = id
        self.solid_index = solid_index
        self.translation = translation
        self.rotation = rotation
        self.scale = scale
        self.mirrored = False
        self.mirror_plane_point = Vec3()
        self.mirror_plane_normal = Vec3(1.0, 0.0, 0.0)
        self.visible = True

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.solid_index = copy.solid_index
        self.translation = copy.translation
        self.rotation = copy.rotation
        self.scale = copy.scale
        self.mirrored = copy.mirrored
        self.mirror_plane_point = copy.mirror_plane_point
        self.mirror_plane_normal = copy.mirror_plane_normal
        self.visible = copy.visible


struct _BRepSnapshot(Copyable, Movable):
    var mark_id: Int
    var solids: List[BRepSolid]
    var instances: List[BRepInstance]

    def __init__(out self, mark_id: Int, solids: List[BRepSolid], instances: List[BRepInstance]):
        self.mark_id = mark_id
        self.solids = solids.copy()
        self.instances = instances.copy()

    def __init__(out self, *, copy: Self):
        self.mark_id = copy.mark_id
        self.solids = copy.solids.copy()
        self.instances = copy.instances.copy()


struct BRepAssembly(Copyable, Movable):
    """Multi-body parametric CAD assembly with shared solid instances & transactional undo marks."""
    var name: String
    var solids: List[BRepSolid]
    var instances: List[BRepInstance]
    var _history: List[_BRepSnapshot]
    var _next_mark_id: Int

    def __init__(out self, name: String = "Assembly"):
        self.name = name
        self.solids = List[BRepSolid]()
        self.instances = List[BRepInstance]()
        self._history = List[_BRepSnapshot]()
        self._next_mark_id = 1

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.solids = copy.solids.copy()
        self.instances = copy.instances.copy()
        self._history = copy._history.copy()
        self._next_mark_id = copy._next_mark_id

    def add_solid(mut self, var solid: BRepSolid) -> Int:
        var idx = len(self.solids)
        self.solids.append(solid^)
        return idx

    def replace_solid(mut self, solid_index: Int, var solid: BRepSolid) -> Bool:
        """Parametric in-place `rebuild` of a shared solid body (all instances inherit immediately)."""
        if solid_index < 0 or solid_index >= len(self.solids):
            return False
        self.solids[solid_index] = solid^
        return True

    def place_instance(
        mut self,
        id: String,
        solid_index: Int,
        translation: Vec3 = Vec3(),
        rotation: Quat = Quat.identity(),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
    ) -> Int:
        var idx = len(self.instances)
        self.instances.append(BRepInstance(id, solid_index, translation, rotation, scale))
        return idx

    def find_instance(self, id: String) -> Int:
        for i in range(len(self.instances)):
            if self.instances[i].id == id:
                return i
        return -1

    def translate_instance(mut self, id: String, delta: Vec3) -> Bool:
        var idx = self.find_instance(id)
        if idx < 0:
            return False
        self.instances[idx].translation = self.instances[idx].translation + delta
        return True

    def rotate_instance(mut self, id: String, q: Quat) -> Bool:
        var idx = self.find_instance(id)
        if idx < 0:
            return False
        self.instances[idx].rotation = (q * self.instances[idx].rotation).normalized()
        return True

    def scale_instance(mut self, id: String, factor: Vec3) -> Bool:
        var idx = self.find_instance(id)
        if idx < 0:
            return False
        ref sc = self.instances[idx].scale
        self.instances[idx].scale = Vec3(sc.x * factor.x, sc.y * factor.y, sc.z * factor.z)
        return True

    def mirror_instance(
        mut self,
        id: String,
        plane_point: Vec3 = Vec3(),
        plane_normal: Vec3 = Vec3(1.0, 0.0, 0.0),
    ) -> Bool:
        var idx = self.find_instance(id)
        if idx < 0:
            return False
        self.instances[idx].mirrored = not self.instances[idx].mirrored
        self.instances[idx].mirror_plane_point = plane_point
        self.instances[idx].mirror_plane_normal = plane_normal
        return True

    # ---- Transactional History (Mark / Rollback / Commit / Dry-Run) ----

    def mark(mut self) -> Int:
        """Records a transactional history mark that can be rolled back or committed."""
        var mid = self._next_mark_id
        self._next_mark_id += 1
        self._history.append(_BRepSnapshot(mid, self.solids, self.instances))
        return mid

    def rollback(mut self, mark_id: Int) -> Bool:
        """Restores assembly solids & instances to the state captured at `mark_id`."""
        for i in range(len(self._history) - 1, -1, -1):
            if self._history[i].mark_id == mark_id:
                self.solids = self._history[i].solids.copy()
                self.instances = self._history[i].instances.copy()
                var kept = List[_BRepSnapshot]()
                for k in range(i):
                    kept.append(self._history[k].copy())
                self._history = kept^
                return True
        return False

    def commit(mut self, mark_id: Int) -> Bool:
        """Releases a history mark while keeping all subsequent mutations."""
        for i in range(len(self._history) - 1, -1, -1):
            if self._history[i].mark_id == mark_id:
                var kept = List[_BRepSnapshot]()
                for k in range(i):
                    kept.append(self._history[k].copy())
                self._history = kept^
                return True
        return False

    def dry_run_validate(self, candidate: BRepSolid) -> BRepValidityReport:
        """Validates a candidate solid without mutating the assembly."""
        return brep_validate(candidate)

    # ---- World-Space Evaluation, Aggregate Measure & Face Picking ----

    def world_solid(self, instance_id: String) -> BRepSolid:
        var idx = self.find_instance(instance_id)
        if idx < 0:
            return BRepSolid("")
        ref inst = self.instances[idx]
        if inst.solid_index < 0 or inst.solid_index >= len(self.solids):
            return BRepSolid("")
        var s = brep_transformed(
            self.solids[inst.solid_index], inst.translation, inst.rotation, inst.scale
        )
        if inst.mirrored:
            s = brep_mirrored(s, inst.mirror_plane_point, inst.mirror_plane_normal)
        s.name = inst.id
        return s^

    def measure_all(self) -> BRepMeasureResult:
        """Computes aggregate world-space volume, area, bounds, and counts across visible instances."""
        var total = BRepMeasureResult()
        var first = True
        var cx_w = 0.0
        var cy_w = 0.0
        var cz_w = 0.0
        for i in range(len(self.instances)):
            if not self.instances[i].visible:
                continue
            var ws = self.world_solid(self.instances[i].id)
            var m = brep_measure(ws)
            total.volume += m.volume
            total.surface_area += m.surface_area
            total.vertex_count += m.vertex_count
            total.edge_count += m.edge_count
            total.face_count += m.face_count
            cx_w += Float64(m.centroid.x) * m.volume
            cy_w += Float64(m.centroid.y) * m.volume
            cz_w += Float64(m.centroid.z) * m.volume
            if first:
                total.bounds_min = m.bounds_min
                total.bounds_max = m.bounds_max
                first = False
            else:
                total.bounds_min = Vec3(
                    min(total.bounds_min.x, m.bounds_min.x),
                    min(total.bounds_min.y, m.bounds_min.y),
                    min(total.bounds_min.z, m.bounds_min.z),
                )
                total.bounds_max = Vec3(
                    max(total.bounds_max.x, m.bounds_max.x),
                    max(total.bounds_max.y, m.bounds_max.y),
                    max(total.bounds_max.z, m.bounds_max.z),
                )
        total.euler_characteristic = total.vertex_count - total.edge_count + total.face_count
        if total.volume > 1e-12:
            total.centroid = Vec3(
                Float32(cx_w / total.volume),
                Float32(cy_w / total.volume),
                Float32(cz_w / total.volume),
            )
        return total^

    def pick_world_face(self, ray_origin: Vec3, ray_dir: Vec3) -> Tuple[String, BRepFaceHit]:
        """Picks the closest visible instance and exact B-Rep face hit in world space."""
        var best_id = String("")
        var best_hit = BRepFaceHit.miss()
        for i in range(len(self.instances)):
            if not self.instances[i].visible:
                continue
            var ws = self.world_solid(self.instances[i].id)
            var h = brep_pick_face(ws, ray_origin, ray_dir)
            if h.hit and h.t < best_hit.t:
                best_hit = h
                best_id = self.instances[i].id
        return (best_id, best_hit)
