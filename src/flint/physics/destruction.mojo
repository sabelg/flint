"""Pure-Mojo 3D Voronoi Structural Destruction & Stress-Graph Collapse (`flint.physics.destruction`).

Provides deterministic, watertight 3D Voronoi convex fracture and structural collapse:
  - Exact 3D Sutherland-Hodgman half-space clipping with CCW cap-face reconstruction,
    guaranteeing watertight convex shards and exact volume/mass conservation.
  - Shared-face structural stress graph (`FractureBond`) with ground-anchor BFS
    connectivity so severing load-bearing supports collapses unsupported upper spans.
  - Dynamic `PhysicsWorld` rigid-body shard spawning via `add_convex_hull` with
    polyhedral mass/inertia preservation and blast velocity impulses.
  - Zero-WAV modal foley shatter trigger emission directly driving `flint.audio.foley.ModalFoleyBank`.
"""
from std.collections import List
from std.math import abs, isfinite, max, min, sqrt
from flint.app.engine_app import Resource
from flint.assets.json import JsonDocument
from flint.core.math import Quat, Vec3
from flint.core.detmath import det_atan2
from flint.core.rng import DetRng
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import STORAGE_TABLE, comp_hash64
from flint.assets.model import NativeMesh
from flint.physics.narrowphase import ConvexHull
from flint.physics.world import PhysicsWorld
from flint.scene.transform_hierarchy import SerializableComponent
from flint.audio.foley import (
    FOLEY_MAT_GLASS,
    FOLEY_MAT_STEEL,
    FOLEY_MAT_STONE,
    FOLEY_MAT_WOOD,
    ModalFoleyBank,
)

comptime _CLIP_EPS: Float32 = 1.0e-5


@always_inline
def _plane_basis(n: Vec3) -> Tuple[Vec3, Vec3]:
    var helper = Vec3(0.0, 1.0, 0.0) if abs(n.y) < Float32(0.9) else Vec3(1.0, 0.0, 0.0)
    var u = helper.cross(n).normalized()
    var v = n.cross(u).normalized()
    return (u, v)


def _make_box_faces(bmin: Vec3, bmax: Vec3) -> List[List[Vec3]]:
    """Builds the 6 outward-CCW quad faces of an AABB `[bmin, bmax]`."""
    var x0 = bmin.x
    var y0 = bmin.y
    var z0 = bmin.z
    var x1 = bmax.x
    var y1 = bmax.y
    var z1 = bmax.z
    var faces = List[List[Vec3]](capacity=6)

    # +X
    var fx1 = List[Vec3]()
    fx1.append(Vec3(x1, y0, z0))
    fx1.append(Vec3(x1, y1, z0))
    fx1.append(Vec3(x1, y1, z1))
    fx1.append(Vec3(x1, y0, z1))
    faces.append(fx1^)

    # -X
    var fx0 = List[Vec3]()
    fx0.append(Vec3(x0, y0, z1))
    fx0.append(Vec3(x0, y1, z1))
    fx0.append(Vec3(x0, y1, z0))
    fx0.append(Vec3(x0, y0, z0))
    faces.append(fx0^)

    # +Y
    var fy1 = List[Vec3]()
    fy1.append(Vec3(x0, y1, z0))
    fy1.append(Vec3(x0, y1, z1))
    fy1.append(Vec3(x1, y1, z1))
    fy1.append(Vec3(x1, y1, z0))
    faces.append(fy1^)

    # -Y
    var fy0 = List[Vec3]()
    fy0.append(Vec3(x0, y0, z1))
    fy0.append(Vec3(x0, y0, z0))
    fy0.append(Vec3(x1, y0, z0))
    fy0.append(Vec3(x1, y0, z1))
    faces.append(fy0^)

    # +Z
    var fz1 = List[Vec3]()
    fz1.append(Vec3(x0, y0, z1))
    fz1.append(Vec3(x1, y0, z1))
    fz1.append(Vec3(x1, y1, z1))
    fz1.append(Vec3(x0, y1, z1))
    faces.append(fz1^)

    # -Z
    var fz0 = List[Vec3]()
    fz0.append(Vec3(x1, y0, z0))
    fz0.append(Vec3(x0, y0, z0))
    fz0.append(Vec3(x0, y1, z0))
    fz0.append(Vec3(x1, y1, z0))
    faces.append(fz0^)

    return faces^


def _clip_polygon_halfspace(
    poly: List[Vec3],
    plane_pt: Vec3,
    plane_n: Vec3,
    mut cap_pts: List[Vec3],
) -> List[Vec3]:
    """Clips one CCW polygon to `dot(p - plane_pt, plane_n) <= 0` and records boundary points."""
    var out = List[Vec3]()
    var n = len(poly)
    if n < 3:
        return out^

    for i in range(n):
        var a = poly[i]
        var b = poly[(i + 1) % n]
        var da = (a - plane_pt).dot(plane_n)
        var db = (b - plane_pt).dot(plane_n)
        var a_in = da <= _CLIP_EPS
        var b_in = db <= _CLIP_EPS

        if a_in:
            out.append(a)
            if abs(da) <= _CLIP_EPS * Float32(4.0):
                cap_pts.append(a)
        if a_in != b_in:
            var denom = da - db
            var t = max(Float32(0.0), min(Float32(1.0), da / denom)) if abs(denom) > Float32(1.0e-12) else Float32(0.5)
            var q = a + (b - a) * t
            out.append(q)
            cap_pts.append(q)

    # Deduplicate consecutive near-identical vertices
    var clean = List[Vec3]()
    for i in range(len(out)):
        var p = out[i]
        if len(clean) == 0 or (p - clean[len(clean) - 1]).length_squared() > Float32(1.0e-10):
            clean.append(p)
    if len(clean) >= 2 and (clean[0] - clean[len(clean) - 1]).length_squared() <= Float32(1.0e-10):
        _ = clean.pop()
    if len(clean) < 3:
        return List[Vec3]()
    return clean^


def _polygon_area_and_centroid(poly: List[Vec3], normal: Vec3) -> Tuple[Float32, Vec3]:
    var n = len(poly)
    if n < 3:
        return (Float32(0.0), Vec3())
    var p0 = poly[0]
    var area_acc = Float64(0.0)
    var cx = Float64(0.0)
    var cy = Float64(0.0)
    var cz = Float64(0.0)
    for i in range(1, n - 1):
        var a = poly[i] - p0
        var b = poly[i + 1] - p0
        var cr = a.cross(b)
        var tri_a = Float64(0.5) * Float64(abs(cr.dot(normal)))
        area_acc += tri_a
        var tc = (p0 + poly[i] + poly[i + 1]) * Float32(0.33333334)
        cx += Float64(tc.x) * tri_a
        cy += Float64(tc.y) * tri_a
        cz += Float64(tc.z) * tri_a
    if area_acc <= 1.0e-10:
        return (Float32(0.0), p0)
    return (Float32(area_acc), Vec3(Float32(cx / area_acc), Float32(cy / area_acc), Float32(cz / area_acc)))


def clip_polyhedron_by_halfspace(
    faces: List[List[Vec3]],
    plane_pt: Vec3,
    plane_n_in: Vec3,
) -> Tuple[List[List[Vec3]], Float32, Vec3]:
    """Clips a closed convex polyhedron to `dot(p - plane_pt, plane_n) <= 0`.
    Returns `(clipped_faces, cap_area, cap_centroid)`."""
    var out_faces = List[List[Vec3]]()
    if len(faces) == 0:
        return (out_faces^, Float32(0.0), Vec3())
    var n_len = plane_n_in.length()
    if n_len <= Float32(1.0e-8):
        return (faces.copy(), Float32(0.0), Vec3())
    var plane_n = plane_n_in * (Float32(1.0) / n_len)

    var raw_cap = List[Vec3]()
    for i in range(len(faces)):
        var clipped = _clip_polygon_halfspace(faces[i], plane_pt, plane_n, raw_cap)
        if len(clipped) >= 3:
            out_faces.append(clipped^)

    # Deduplicate cap vertices
    var unique_cap = List[Vec3]()
    for i in range(len(raw_cap)):
        var p = raw_cap[i]
        var dup = False
        for j in range(len(unique_cap)):
            if (p - unique_cap[j]).length_squared() <= Float32(1.0e-8):
                dup = True
                break
        if not dup:
            unique_cap.append(p)

    var cap_area = Float32(0.0)
    var cap_centroid = Vec3()
    if len(unique_cap) >= 3:
        var c = Vec3()
        for i in range(len(unique_cap)):
            c = c + unique_cap[i]
        c = c * (Float32(1.0) / Float32(len(unique_cap)))
        var basis = _plane_basis(plane_n)
        var u = basis[0]
        var v = basis[1]

        var angles = List[Float32](capacity=len(unique_cap))
        var order = List[Int](capacity=len(unique_cap))
        for i in range(len(unique_cap)):
            var rel = unique_cap[i] - c
            angles.append(det_atan2(rel.dot(v), rel.dot(u)))
            order.append(i)
        # Insertion sort CCW by angle around plane_n
        for i in range(1, len(order)):
            var key = order[i]
            var ka = angles[key]
            var j = i - 1
            while j >= 0 and angles[order[j]] > ka:
                order[j + 1] = order[j]
                j -= 1
            order[j + 1] = key

        var cap_face = List[Vec3](capacity=len(order))
        for i in range(len(order)):
            cap_face.append(unique_cap[order[i]])

        # Verify cap_face orientation matches outward plane_n
        var test_n = (cap_face[1] - cap_face[0]).cross(cap_face[2] - cap_face[0])
        if test_n.dot(plane_n) < Float32(0.0):
            var rev = List[Vec3](capacity=len(cap_face))
            for i in range(len(cap_face) - 1, -1, -1):
                rev.append(cap_face[i])
            cap_face = rev^

        var ac = _polygon_area_and_centroid(cap_face, plane_n)
        cap_area = ac[0]
        cap_centroid = ac[1]
        if cap_area > Float32(1.0e-7):
            out_faces.append(cap_face^)

    return (out_faces^, cap_area, cap_centroid)


def _faces_volume_and_com(faces: List[List[Vec3]]) -> Tuple[Float32, Vec3]:
    """Computes exact signed-tetrahedron volume and center of mass of a closed convex polyhedron."""
    if len(faces) < 4:
        return (Float32(0.0), Vec3())
    var p_ref = faces[0][0]
    var vol6 = Float64(0.0)
    var cx = Float64(0.0)
    var cy = Float64(0.0)
    var cz = Float64(0.0)
    for fi in range(len(faces)):
        ref f = faces[fi]
        if len(f) < 3:
            continue
        var a = f[0] - p_ref
        for k in range(1, len(f) - 1):
            var b = f[k] - p_ref
            var c = f[k + 1] - p_ref
            var v6 = Float64(a.dot(b.cross(c)))
            vol6 += v6
            cx += v6 * Float64(a.x + b.x + c.x) * 0.25
            cy += v6 * Float64(a.y + b.y + c.y) * 0.25
            cz += v6 * Float64(a.z + b.z + c.z) * 0.25
    if vol6 <= 1.0e-10:
        return (Float32(0.0), p_ref)
    var vol = Float32(vol6 / 6.0)
    var com = p_ref + Vec3(Float32(cx / vol6), Float32(cy / vol6), Float32(cz / vol6))
    return (vol, com)


def _faces_to_mesh_and_hull(faces: List[List[Vec3]], com: Vec3) -> Tuple[NativeMesh, ConvexHull]:
    """Triangulates convex faces into a local-space `NativeMesh` and matching `ConvexHull`."""
    var mesh = NativeMesh()
    var hull_verts = List[Vec3]()
    var hull_indices = List[Int32]()

    for fi in range(len(faces)):
        ref f = faces[fi]
        if len(f) < 3:
            continue
        var face_n = (f[1] - f[0]).cross(f[2] - f[0]).normalized()
        var base_v = mesh.vertex_count()
        var hull_face_ids = List[Int32](capacity=len(f))

        for k in range(len(f)):
            var lp = f[k] - com
            mesh.positions.append(lp.x)
            mesh.positions.append(lp.y)
            mesh.positions.append(lp.z)
            mesh.normals.append(face_n.x)
            mesh.normals.append(face_n.y)
            mesh.normals.append(face_n.z)
            mesh.texcoords.append(lp.x)
            mesh.texcoords.append(lp.z)
            mesh.colors.append(UInt8(190))
            mesh.colors.append(UInt8(185))
            mesh.colors.append(UInt8(175))
            mesh.colors.append(UInt8(255))
            mesh.ao.append(UInt8(235))

            # Weld unique local vertices for ConvexHull
            var found = -1
            for hv in range(len(hull_verts)):
                if (hull_verts[hv] - lp).length_squared() <= Float32(1.0e-8):
                    found = hv
                    break
            if found < 0:
                found = len(hull_verts)
                hull_verts.append(lp)
            hull_face_ids.append(Int32(found))

        for k in range(1, len(f) - 1):
            mesh.indices.append(base_v)
            mesh.indices.append(base_v + k)
            mesh.indices.append(base_v + k + 1)
            hull_indices.append(hull_face_ids[0])
            hull_indices.append(hull_face_ids[k])
            hull_indices.append(hull_face_ids[k + 1])

    mesh.ensure_bounds()
    var hull = ConvexHull(hull_verts, hull_indices)
    return (mesh^, hull^)


# ---------------------------------------------------------------------------
# Voronoi Shards, Stress Bonds, Collapse Solver & Foley Shatter Triggers
# ---------------------------------------------------------------------------


@fieldwise_init
struct ShatterFoleyTrigger(Copyable, ImplicitlyCopyable, Movable):
    """Zero-WAV modal foley shatter event emitted when bonds sever or shards detach."""
    var shard_id: Int
    var position: Vec3
    var material_id: Int
    var impulse: Float32
    var speed: Float32
    var mass_kg: Float32


@fieldwise_init
struct FractureBond(Copyable, ImplicitlyCopyable, Movable):
    """Shared-face structural link between two adjacent Voronoi shards."""
    var shard_a: Int
    var shard_b: Int
    var contact_area: Float32
    var center: Vec3
    var normal: Vec3
    var max_stress: Float32
    var accumulated_stress: Float32
    var broken: Bool


struct VoronoiShard(Copyable, Movable):
    """Watertight convex Voronoi fracture cell with mass/inertia and rigid-body handle."""
    var shard_id: Int
    var site: Vec3
    var center_of_mass: Vec3
    var min_y: Float32
    var volume: Float32
    var mass: Float32
    var local_inertia: Vec3
    var mesh: NativeMesh
    var hull: ConvexHull
    var anchored: Bool
    var detached: Bool
    var body_id: Int
    var static_body_id: Int

    def __init__(out self, shard_id: Int = 0):
        self.shard_id = shard_id
        self.site = Vec3()
        self.center_of_mass = Vec3()
        self.min_y = 0.0
        self.volume = 0.0
        self.mass = 0.0
        self.local_inertia = Vec3(0.1, 0.1, 0.1)
        self.mesh = NativeMesh()
        self.hull = ConvexHull()
        self.anchored = False
        self.detached = False
        self.body_id = -1
        self.static_body_id = -1


struct FractureCluster(Copyable, Movable):
    """Complete destructible structure holding Voronoi shards, stress bonds, and collapse state."""
    var shards: List[VoronoiShard]
    var bonds: List[FractureBond]
    var density: Float32
    var tensile_strength: Float32
    var foley_material_id: Int
    var total_volume: Float32
    var total_mass: Float32
    var parent_volume: Float32

    def __init__(
        out self,
        density: Float32 = 2400.0,
        tensile_strength: Float32 = 120.0,
        foley_material_id: Int = FOLEY_MAT_STONE,
    ):
        self.shards = List[VoronoiShard]()
        self.bonds = List[FractureBond]()
        self.density = max(Float32(1.0), density)
        self.tensile_strength = max(Float32(1.0), tensile_strength)
        self.foley_material_id = foley_material_id
        self.total_volume = 0.0
        self.total_mass = 0.0
        self.parent_volume = 0.0

    def detached_count(self) -> Int:
        var c = 0
        for i in range(len(self.shards)):
            if self.shards[i].detached:
                c += 1
        return c

    def intact_bond_count(self) -> Int:
        var c = 0
        for i in range(len(self.bonds)):
            if not self.bonds[i].broken:
                c += 1
        return c

    def _find_unsupported_shards(self) -> List[Bool]:
        """BFS from anchored intact shards; returns `supported[i]` for every shard."""
        var n = len(self.shards)
        var supported = List[Bool](length=n, fill=False)
        var q = List[Int]()
        for i in range(n):
            if self.shards[i].anchored and not self.shards[i].detached:
                supported[i] = True
                q.append(i)
        var head = 0
        while head < len(q):
            var cur = q[head]
            head += 1
            for bi in range(len(self.bonds)):
                ref b = self.bonds[bi]
                if b.broken:
                    continue
                var other = -1
                if b.shard_a == cur:
                    other = b.shard_b
                elif b.shard_b == cur:
                    other = b.shard_a
                if other >= 0 and not supported[other] and not self.shards[other].detached:
                    supported[other] = True
                    q.append(other)
        return supported^

    def apply_blast_impulse(
        mut self,
        origin: Vec3,
        radius: Float32,
        impulse: Float32,
        mut physics: PhysicsWorld,
        mut foley: ModalFoleyBank,
    ) -> List[ShatterFoleyTrigger]:
        """Propagates blast stress through the bond graph, collapses unsupported spans,
        spawns dynamic rigid-body shards in `physics`, and emits modal foley shatters."""
        var triggers = List[ShatterFoleyTrigger]()
        var safe_r = max(Float32(0.1), radius if isfinite(radius) else Float32(2.0))
        var safe_imp = max(Float32(0.0), impulse if isfinite(impulse) else Float32(0.0))
        if safe_imp <= Float32(0.0) or len(self.shards) == 0:
            return triggers^

        # 1. Accumulate blast stress on bonds within radius and break overloaded bonds
        for bi in range(len(self.bonds)):
            if self.bonds[bi].broken:
                continue
            var d = (self.bonds[bi].center - origin).length()
            if d < safe_r:
                var falloff = Float32(1.0) - d / safe_r
                var stress = safe_imp * falloff * falloff
                self.bonds[bi].accumulated_stress += stress
                if self.bonds[bi].accumulated_stress >= self.bonds[bi].max_stress:
                    self.bonds[bi].broken = True

        # 2. Direct blast detachment of any anchored shard inside inner core (<= 0.45 * radius)
        for i in range(len(self.shards)):
            if self.shards[i].detached:
                continue
            var d = (self.shards[i].center_of_mass - origin).length()
            if d < safe_r * Float32(0.45) and safe_imp > self.tensile_strength * Float32(0.75):
                self.shards[i].anchored = False
                # Sever all bonds touching this blasted shard
                for bi in range(len(self.bonds)):
                    if self.bonds[bi].shard_a == i or self.bonds[bi].shard_b == i:
                        self.bonds[bi].broken = True

        # 3. Structural connectivity BFS: every shard no longer connected to an anchor collapses!
        var supported = self._find_unsupported_shards()
        for i in range(len(self.shards)):
            if self.shards[i].detached or supported[i]:
                continue
            self.shards[i].detached = True
            # Remove any static standing-shard proxy collider before spawning its dynamic hull
            if self.shards[i].static_body_id >= 0:
                var old_slot = physics.find_slot_by_id_any(self.shards[i].static_body_id)
                if old_slot >= 0:
                    physics.remove_body(old_slot)
                self.shards[i].static_body_id = -1
            # Spawn dynamic RigidBody with exact shard ConvexHull and preserved mass/inertia
            var com = self.shards[i].center_of_mass
            var mass = max(Float32(0.05), self.shards[i].mass)
            var body_slot = physics.add_convex_hull(com, self.shards[i].hull, mass)
            if body_slot >= 0 and body_slot < len(physics.bodies):
                self.shards[i].body_id = physics.bodies[body_slot].id
            else:
                self.shards[i].body_id = -1

            var rel = com - origin
            var dist = max(Float32(0.15), rel.length())
            var dir = rel * (Float32(1.0) / dist)
            var falloff = max(Float32(0.15), Float32(1.0) - min(Float32(1.0), dist / (safe_r * Float32(1.5))))
            var launch_speed = min(Float32(25.0), (safe_imp * falloff) / max(Float32(0.5), sqrt(mass)))
            if body_slot >= 0 and body_slot < len(physics.bodies):
                physics.bodies[body_slot].linear_vel = dir * launch_speed + Vec3(0.0, launch_speed * Float32(0.2), 0.0)
                physics.bodies[body_slot].local_inertia = self.shards[i].local_inertia

            var f_imp = max(Float32(1.0), safe_imp * falloff * Float32(0.1))
            var trig = ShatterFoleyTrigger(
                shard_id=self.shards[i].shard_id,
                position=com,
                material_id=self.foley_material_id,
                impulse=f_imp,
                speed=max(Float32(1.0), launch_speed),
                mass_kg=mass,
            )
            triggers.append(trig)
            _ = foley.trigger_impact(
                self.foley_material_id,
                trig.impulse,
                trig.speed,
                trig.mass_kg,
                Float32(0.0),
                -1,
                UInt64(self.shards[i].shard_id + 1),
            )

        return triggers^


def fracture_box_voronoi(
    box_min: Vec3,
    box_max: Vec3,
    num_sites: Int = 12,
    density: Float32 = 2400.0,
    tensile_strength: Float32 = 120.0,
    seed: Int = 777,
    foley_material_id: Int = FOLEY_MAT_STONE,
    impact_point: Vec3 = Vec3(),
    impact_bias: Float32 = 0.0,
) -> FractureCluster:
    """Fractures an AABB `[box_min, box_max]` into deterministic watertight 3D Voronoi
    convex shards with exact volume/mass conservation and shared-face stress bonds."""
    var cluster = FractureCluster(density, tensile_strength, foley_material_id)
    var lo = Vec3(min(box_min.x, box_max.x), min(box_min.y, box_max.y), min(box_min.z, box_max.z))
    var hi = Vec3(max(box_min.x, box_max.x), max(box_min.y, box_max.y), max(box_min.z, box_max.z))
    var ext = hi - lo
    if ext.x <= Float32(1.0e-4) or ext.y <= Float32(1.0e-4) or ext.z <= Float32(1.0e-4):
        return cluster^
    cluster.parent_volume = ext.x * ext.y * ext.z

    var n_sites = max(2, min(64, num_sites))
    var rng = DetRng(UInt64(seed if seed != 0 else 1))
    var bias = max(Float32(0.0), min(Float32(0.85), impact_bias))

    # Generate distinct deterministic Voronoi sites inside [lo, hi]
    var sites = List[Vec3](capacity=n_sites)
    for _ in range(n_sites):
        var p = Vec3(
            lo.x + (Float32(0.05) + rng.next_f32() * Float32(0.90)) * ext.x,
            lo.y + (Float32(0.05) + rng.next_f32() * Float32(0.90)) * ext.y,
            lo.z + (Float32(0.05) + rng.next_f32() * Float32(0.90)) * ext.z,
        )
        if bias > Float32(0.0) and rng.next_f32() < bias:
            p = p + (impact_point - p) * (Float32(0.35) + rng.next_f32() * Float32(0.45))
            p = Vec3(
                max(lo.x + Float32(0.01) * ext.x, min(hi.x - Float32(0.01) * ext.x, p.x)),
                max(lo.y + Float32(0.01) * ext.y, min(hi.y - Float32(0.01) * ext.y, p.y)),
                max(lo.z + Float32(0.01) * ext.z, min(hi.z - Float32(0.01) * ext.z, p.z)),
            )
        sites.append(p)

    # Track per-pair shared cap area & center for exact bond construction
    var pair_area = List[Float32](length=n_sites * n_sites, fill=Float32(0.0))
    var pair_center = List[Vec3](length=n_sites * n_sites, fill=Vec3())
    var site_to_shard = List[Int](length=n_sites, fill=-1)
    var anchor_y_eps = lo.y + max(Float32(0.02), ext.y * Float32(0.04))

    for i in range(n_sites):
        var faces = _make_box_faces(lo, hi)
        for j in range(n_sites):
            if i == j:
                continue
            var diff = sites[j] - sites[i]
            if diff.length_squared() <= Float32(1.0e-10):
                continue
            var mid = (sites[i] + sites[j]) * Float32(0.5)
            var clipped = clip_polyhedron_by_halfspace(faces, mid, diff)
            faces = clipped[0].copy()
            if clipped[1] > Float32(1.0e-6):
                pair_area[i * n_sites + j] = clipped[1]
                pair_center[i * n_sites + j] = clipped[2]
            if len(faces) < 4:
                break

        var vc = _faces_volume_and_com(faces)
        var vol = vc[0]
        var com = vc[1]
        if vol <= Float32(1.0e-6):
            continue

        var min_y = hi.y
        for fi in range(len(faces)):
            for k in range(len(faces[fi])):
                if faces[fi][k].y < min_y:
                    min_y = faces[fi][k].y

        var mh = _faces_to_mesh_and_hull(faces, com)
        var shard_mesh = mh[0].copy()
        var shard_hull = mh[1].copy()
        var sid = len(cluster.shards)
        var shard = VoronoiShard(sid)
        shard.site = sites[i]
        shard.center_of_mass = com
        shard.min_y = min_y
        shard.volume = vol
        shard.mass = vol * cluster.density
        var mp = shard_hull.compute_polyhedral_mass_properties(cluster.density)
        if mp[0] > Float32(1.0e-6):
            var scale_m = shard.mass / mp[0]
            shard.local_inertia = Vec3(
                max(Float32(1.0e-4), mp[2].xx * scale_m),
                max(Float32(1.0e-4), mp[2].yy * scale_m),
                max(Float32(1.0e-4), mp[2].zz * scale_m),
            )
        else:
            var r_eff = max(Float32(0.05), sqrt(vol))
            var diag = max(Float32(1.0e-4), shard.mass * r_eff * r_eff * Float32(0.4))
            shard.local_inertia = Vec3(diag, diag, diag)
        shard.mesh = shard_mesh^
        shard.hull = shard_hull^
        shard.anchored = (min_y <= anchor_y_eps)
        site_to_shard[i] = sid
        cluster.total_volume += shard.volume
        cluster.total_mass += shard.mass
        cluster.shards.append(shard^)

    # Build structural bonds between pairs that share a non-zero Voronoi bisector face
    for i in range(n_sites):
        var sa = site_to_shard[i]
        if sa < 0:
            continue
        for j in range(i + 1, n_sites):
            var sb = site_to_shard[j]
            if sb < 0:
                continue
            var a_ij = pair_area[i * n_sites + j]
            var a_ji = pair_area[j * n_sites + i]
            var area = min(a_ij, a_ji) if (a_ij > Float32(0.0) and a_ji > Float32(0.0)) else max(a_ij, a_ji)
            if area > Float32(1.0e-5):
                var c = pair_center[i * n_sites + j] if a_ij >= a_ji else pair_center[j * n_sites + i]
                var n = (sites[j] - sites[i]).normalized()
                var max_s = max(Float32(1.0), cluster.tensile_strength * area)
                cluster.bonds.append(
                    FractureBond(sa, sb, area, c, n, max_s, Float32(0.0), False)
                )

    return cluster^


def fracture_mesh_voronoi(
    mesh: NativeMesh,
    num_sites: Int = 12,
    density: Float32 = 2400.0,
    tensile_strength: Float32 = 120.0,
    seed: Int = 777,
    foley_material_id: Int = FOLEY_MAT_STONE,
) -> FractureCluster:
    """Computes the convex hull of `mesh` and fractures it into watertight 3D Voronoi convex
    shards clipped against actual hull face planes (falling back cleanly to tight AABB if needed)."""
    var n_v = mesh.vertex_count()
    if n_v < 4:
        return FractureCluster(density, tensile_strength, foley_material_id)
    var pts = List[Vec3](capacity=n_v)
    var lo = Vec3(mesh.positions[0], mesh.positions[1], mesh.positions[2])
    var hi = lo
    for i in range(n_v):
        var p = Vec3(mesh.positions[i * 3 + 0], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2])
        pts.append(p)
        if p.x < lo.x: lo.x = p.x
        if p.y < lo.y: lo.y = p.y
        if p.z < lo.z: lo.z = p.z
        if p.x > hi.x: hi.x = p.x
        if p.y > hi.y: hi.y = p.y
        if p.z > hi.z: hi.z = p.z

    var hull = ConvexHull.build_quickhull(pts, max_verts=48)
    if len(hull.indices) < 12 or len(hull.vertices) < 4:
        return fracture_box_voronoi(lo, hi, num_sites, density, tensile_strength, seed, foley_material_id)

    # Extract deduplicated outward face planes from the mesh's Quickhull
    var plane_pts = List[Vec3]()
    var plane_nrms = List[Vec3]()
    var n_tris = len(hull.indices) // 3
    for ti in range(n_tris):
        var i0 = Int(hull.indices[ti * 3 + 0])
        var i1 = Int(hull.indices[ti * 3 + 1])
        var i2 = Int(hull.indices[ti * 3 + 2])
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= len(hull.vertices) or i1 >= len(hull.vertices) or i2 >= len(hull.vertices):
            continue
        var a = hull.vertices[i0]
        var b = hull.vertices[i1]
        var c = hull.vertices[i2]
        var n = (b - a).cross(c - a)
        var l2 = n.length_squared()
        if l2 <= Float32(1.0e-10):
            continue
        n = n * (Float32(1.0) / sqrt(l2))
        var dup = False
        for pi in range(len(plane_nrms)):
            if plane_nrms[pi].dot(n) > Float32(0.995) and abs((a - plane_pts[pi]).dot(n)) < Float32(1.0e-3):
                dup = True
                break
        if not dup:
            plane_pts.append(a)
            plane_nrms.append(n)

    var base_faces = _make_box_faces(lo, hi)
    for pi in range(len(plane_nrms)):
        var cl = clip_polyhedron_by_halfspace(base_faces, plane_pts[pi], plane_nrms[pi])
        base_faces = cl[0].copy()
        if len(base_faces) < 4:
            return fracture_box_voronoi(lo, hi, num_sites, density, tensile_strength, seed, foley_material_id)

    var base_vc = _faces_volume_and_com(base_faces)
    if base_vc[0] <= Float32(1.0e-5):
        return fracture_box_voronoi(lo, hi, num_sites, density, tensile_strength, seed, foley_material_id)

    var cluster = FractureCluster(density, tensile_strength, foley_material_id)
    cluster.parent_volume = base_vc[0]
    var ext = hi - lo
    var n_sites = max(2, min(64, num_sites))
    var rng = DetRng(UInt64(seed if seed != 0 else 1))
    var sites = List[Vec3](capacity=n_sites)
    for _ in range(n_sites):
        var sp = Vec3(
            lo.x + (Float32(0.08) + rng.next_f32() * Float32(0.84)) * ext.x,
            lo.y + (Float32(0.08) + rng.next_f32() * Float32(0.84)) * ext.y,
            lo.z + (Float32(0.08) + rng.next_f32() * Float32(0.84)) * ext.z,
        )
        sites.append(sp)

    var pair_area = List[Float32](length=n_sites * n_sites, fill=Float32(0.0))
    var pair_center = List[Vec3](length=n_sites * n_sites, fill=Vec3())
    var site_to_shard = List[Int](length=n_sites, fill=-1)
    var anchor_y_eps = lo.y + max(Float32(0.02), ext.y * Float32(0.04))

    for i in range(n_sites):
        var faces = base_faces.copy()
        for j in range(n_sites):
            if i == j:
                continue
            var diff = sites[j] - sites[i]
            if diff.length_squared() <= Float32(1.0e-10):
                continue
            var mid = (sites[i] + sites[j]) * Float32(0.5)
            var clipped = clip_polyhedron_by_halfspace(faces, mid, diff)
            faces = clipped[0].copy()
            if clipped[1] > Float32(1.0e-6):
                pair_area[i * n_sites + j] = clipped[1]
                pair_center[i * n_sites + j] = clipped[2]
            if len(faces) < 4:
                break

        var vc = _faces_volume_and_com(faces)
        if vc[0] <= Float32(1.0e-6):
            continue
        var min_y = hi.y
        for fi in range(len(faces)):
            for k in range(len(faces[fi])):
                if faces[fi][k].y < min_y:
                    min_y = faces[fi][k].y
        var mh = _faces_to_mesh_and_hull(faces, vc[1])
        var sid = len(cluster.shards)
        var shard = VoronoiShard(sid)
        shard.site = sites[i]
        shard.center_of_mass = vc[1]
        shard.min_y = min_y
        shard.volume = vc[0]
        shard.mass = vc[0] * cluster.density
        var mp = mh[1].compute_polyhedral_mass_properties(cluster.density)
        if mp[0] > Float32(1.0e-6):
            var scale_m = shard.mass / mp[0]
            shard.local_inertia = Vec3(
                max(Float32(1.0e-4), mp[2].xx * scale_m),
                max(Float32(1.0e-4), mp[2].yy * scale_m),
                max(Float32(1.0e-4), mp[2].zz * scale_m),
            )
        else:
            var diag = max(Float32(1.0e-4), shard.mass * Float32(0.1))
            shard.local_inertia = Vec3(diag, diag, diag)
        shard.mesh = mh[0].copy()
        shard.hull = mh[1].copy()
        shard.anchored = (min_y <= anchor_y_eps)
        site_to_shard[i] = sid
        cluster.total_volume += shard.volume
        cluster.total_mass += shard.mass
        cluster.shards.append(shard^)

    for i in range(n_sites):
        var sa = site_to_shard[i]
        if sa < 0:
            continue
        for j in range(i + 1, n_sites):
            var sb = site_to_shard[j]
            if sb < 0:
                continue
            var a_ij = pair_area[i * n_sites + j]
            var a_ji = pair_area[j * n_sites + i]
            var area = min(a_ij, a_ji) if (a_ij > Float32(0.0) and a_ji > Float32(0.0)) else max(a_ij, a_ji)
            if area > Float32(1.0e-5):
                var c = pair_center[i * n_sites + j] if a_ij >= a_ji else pair_center[j * n_sites + i]
                var n = (sites[j] - sites[i]).normalized()
                var max_s = max(Float32(1.0), cluster.tensile_strength * area)
                cluster.bonds.append(FractureBond(sa, sb, area, c, n, max_s, Float32(0.0), False))

    if len(cluster.shards) == 0:
        return fracture_box_voronoi(lo, hi, num_sites, density, tensile_strength, seed, foley_material_id)
    return cluster^


# ---------------------------------------------------------------------------
# ECS DestructibleComponent, Blast Requests & NavMesh Dirty Bounds
# ---------------------------------------------------------------------------


struct DestructibleComponent(SerializableComponent):
    """Serializable ECS Voronoi destructible structure component (`PDST`)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.physics.DestructibleComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "DestructibleComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("PDST")
    comptime SCHEMA_VERSION: Int = 2

    var half_extents: Vec3
    var num_sites: Int
    var density: Float32
    var tensile_strength: Float32
    var impact_threshold: Float32
    var seed: Int
    var foley_material_id: Int
    var shard_material_id: Int
    var intact: Bool
    var fractured: Bool
    var cluster_initialized: Bool
    var cluster_origin: Vec3
    var cluster: FractureCluster

    def __init__(
        out self,
        half_extents: Vec3 = Vec3(0.5, 1.5, 0.5),
        num_sites: Int = 10,
        density: Float32 = 2400.0,
        tensile_strength: Float32 = 120.0,
        impact_threshold: Float32 = 40.0,
        seed: Int = 777,
        foley_material_id: Int = FOLEY_MAT_STONE,
        shard_material_id: Int = 0,
    ):
        self.half_extents = Vec3(
            max(Float32(0.05), abs(half_extents.x)),
            max(Float32(0.05), abs(half_extents.y)),
            max(Float32(0.05), abs(half_extents.z)),
        )
        self.num_sites = max(2, min(256, num_sites))
        self.density = max(Float32(10.0), density)
        self.tensile_strength = max(Float32(1.0), tensile_strength)
        self.impact_threshold = max(Float32(1.0), impact_threshold)
        self.seed = seed
        self.foley_material_id = foley_material_id
        self.shard_material_id = shard_material_id
        self.intact = True
        self.fractured = False
        self.cluster_initialized = False
        self.cluster_origin = Vec3()
        self.cluster = FractureCluster(self.density, self.tensile_strength, self.foley_material_id)

    def _transform_cluster_world(mut self, world_center: Vec3, world_rot: Quat):
        """Rotates and translates a local-space `FractureCluster` into world `(world_center, world_rot)`."""
        var q = world_rot.normalized()
        var global_min_y = Float32(1.0e30)
        for si in range(len(self.cluster.shards)):
            ref sh = self.cluster.shards[si]
            sh.site = world_center + q.rotate(sh.site)
            sh.center_of_mass = world_center + q.rotate(sh.center_of_mass)
            var nv = len(sh.mesh.positions) // 3
            var sh_min_y = Float32(1.0e30)
            for vi in range(nv):
                var lp = Vec3(
                    sh.mesh.positions[vi * 3],
                    sh.mesh.positions[vi * 3 + 1],
                    sh.mesh.positions[vi * 3 + 2],
                )
                var rp = q.rotate(lp)
                sh.mesh.positions[vi * 3] = rp.x
                sh.mesh.positions[vi * 3 + 1] = rp.y
                sh.mesh.positions[vi * 3 + 2] = rp.z
                var wy = sh.center_of_mass.y + rp.y
                if wy < sh_min_y:
                    sh_min_y = wy
                if vi * 3 + 2 < len(sh.mesh.normals):
                    var ln = Vec3(
                        sh.mesh.normals[vi * 3],
                        sh.mesh.normals[vi * 3 + 1],
                        sh.mesh.normals[vi * 3 + 2],
                    )
                    var rn = q.rotate(ln)
                    sh.mesh.normals[vi * 3] = rn.x
                    sh.mesh.normals[vi * 3 + 1] = rn.y
                    sh.mesh.normals[vi * 3 + 2] = rn.z
            for hi in range(len(sh.hull.vertices)):
                sh.hull.vertices[hi] = q.rotate(sh.hull.vertices[hi])
            if sh.hull.has_topology:
                sh.hull.build_topology()
            sh.min_y = sh_min_y if nv > 0 else sh.center_of_mass.y
            if sh.min_y < global_min_y:
                global_min_y = sh.min_y
        # Recompute ground-anchor flags based on rotated world Y
        for si in range(len(self.cluster.shards)):
            self.cluster.shards[si].anchored = (
                self.cluster.shards[si].min_y <= global_min_y + Float32(0.08)
            )
        for bi in range(len(self.cluster.bonds)):
            self.cluster.bonds[bi].center = world_center + q.rotate(self.cluster.bonds[bi].center)
            self.cluster.bonds[bi].normal = q.rotate(self.cluster.bonds[bi].normal).normalized()

    def ensure_cluster(mut self, world_center: Vec3, world_rot: Quat = Quat()):
        """Lazily generates the Voronoi fracture cluster respecting entity rotation `world_rot`."""
        if self.cluster_initialized and len(self.cluster.shards) > 0:
            return
        self.cluster_origin = world_center
        self.cluster = fracture_box_voronoi(
            -self.half_extents,
            self.half_extents,
            self.num_sites,
            self.density,
            self.tensile_strength,
            self.seed,
            self.foley_material_id,
        )
        self._transform_cluster_world(world_center, world_rot)
        self.cluster_initialized = True

    def ensure_cluster_from_mesh(
        mut self,
        mesh: NativeMesh,
        world_center: Vec3,
        world_rot: Quat = Quat(),
    ):
        """Lazily generates an arbitrary-mesh Voronoi fracture cluster via `fracture_mesh_voronoi`
        respecting entity transform `(world_center, world_rot)`."""
        if self.cluster_initialized and len(self.cluster.shards) > 0:
            return
        self.cluster_origin = world_center
        self.cluster = fracture_mesh_voronoi(
            mesh,
            self.num_sites,
            self.density,
            self.tensile_strength,
            self.seed,
            self.foley_material_id,
        )
        self._transform_cluster_world(world_center, world_rot)
        self.cluster_initialized = True

    def write_bin(self, mut out: BlobWriter):
        out.vec3(self.half_extents)
        out.integer(self.num_sites)
        out.f32(self.density)
        out.f32(self.tensile_strength)
        out.f32(self.impact_threshold)
        out.integer(self.seed)
        out.integer(self.foley_material_id)
        out.integer(self.shard_material_id)
        out.boolean(self.intact)
        out.boolean(self.fractured)
        var has_state = self.cluster_initialized and len(self.cluster.shards) > 0
        out.boolean(has_state)
        if has_state:
            out.vec3(self.cluster_origin)
            out.integer(len(self.cluster.shards))
            for i in range(len(self.cluster.shards)):
                out.boolean(self.cluster.shards[i].detached)
                out.boolean(self.cluster.shards[i].anchored)
            out.integer(len(self.cluster.bonds))
            for i in range(len(self.cluster.bonds)):
                out.boolean(self.cluster.bonds[i].broken)
                out.f32(self.cluster.bonds[i].accumulated_stress)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var he = reader.vec3()
        var ns = reader.integer()
        var den = reader.f32()
        var ts = reader.f32()
        var it = reader.f32()
        var sd = reader.integer()
        var fm = reader.integer()
        var sm = reader.integer()
        var intact = reader.boolean()
        var frac = reader.boolean()
        if reader.failed:
            raise Error("DestructibleComponent: truncated blob")
        var out = Self(he, ns, den, ts, it, sd, fm, sm)
        out.intact = intact
        out.fractured = frac
        if version >= 2:
            var has_state = reader.boolean()
            if has_state:
                var origin = reader.vec3()
                var n_shards = reader.integer()
                out.ensure_cluster(origin)
                for i in range(n_shards):
                    var det = reader.boolean()
                    var anc = reader.boolean()
                    if i < len(out.cluster.shards):
                        out.cluster.shards[i].detached = det
                        out.cluster.shards[i].anchored = anc
                var n_bonds = reader.integer()
                for i in range(n_bonds):
                    var brk = reader.boolean()
                    var acc = reader.f32()
                    if i < len(out.cluster.bonds):
                        out.cluster.bonds[i].broken = brk
                        out.cluster.bonds[i].accumulated_stress = acc
            if reader.failed:
                raise Error("DestructibleComponent: truncated v2 cluster state")
        return out^

    def write_json(self) -> String:
        return (
            "{\"half_extents\":["
            + String(Float64(self.half_extents.x)) + ","
            + String(Float64(self.half_extents.y)) + ","
            + String(Float64(self.half_extents.z)) + "]"
            + ",\"num_sites\":" + String(self.num_sites)
            + ",\"density\":" + String(Float64(self.density))
            + ",\"tensile_strength\":" + String(Float64(self.tensile_strength))
            + ",\"impact_threshold\":" + String(Float64(self.impact_threshold))
            + ",\"seed\":" + String(self.seed)
            + ",\"foley_material_id\":" + String(self.foley_material_id)
            + ",\"shard_material_id\":" + String(self.shard_material_id)
            + ",\"intact\":" + ("true" if self.intact else "false")
            + ",\"fractured\":" + ("true" if self.fractured else "false")
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var he = Vec3(0.5, 1.5, 0.5)
        var hn = doc.object_get(node, "half_extents")
        if hn >= 0 and doc.array_size(hn) >= 3:
            he = Vec3(
                Float32(doc.number(doc.at(hn, 0), 0.5)),
                Float32(doc.number(doc.at(hn, 1), 1.5)),
                Float32(doc.number(doc.at(hn, 2), 0.5)),
            )
        var out = Self(
            half_extents=he,
            num_sites=doc.integer(doc.object_get(node, "num_sites"), 10),
            density=Float32(doc.number(doc.object_get(node, "density"), 2400.0)),
            tensile_strength=Float32(doc.number(doc.object_get(node, "tensile_strength"), 120.0)),
            impact_threshold=Float32(doc.number(doc.object_get(node, "impact_threshold"), 40.0)),
            seed=doc.integer(doc.object_get(node, "seed"), 777),
            foley_material_id=doc.integer(doc.object_get(node, "foley_material_id"), FOLEY_MAT_STONE),
            shard_material_id=doc.integer(doc.object_get(node, "shard_material_id"), 0),
        )
        out.intact = doc.boolean(doc.object_get(node, "intact"), True)
        out.fractured = doc.boolean(doc.object_get(node, "fractured"), False)
        return out^


@fieldwise_init
struct BlastImpulseRequest(Copyable, ImplicitlyCopyable, Movable):
    var origin: Vec3
    var radius: Float32
    var impulse: Float32


@fieldwise_init
struct NavDirtyBoundsEvent(Copyable, ImplicitlyCopyable, Movable):
    """World-space AABB emitted whenever a `DestructibleComponent` collapses so NavMesh re-carves."""
    var bounds_min: Vec3
    var bounds_max: Vec3
    var parent_entity_bits: UInt64
    var shards_detached: Int


struct SpawnedShardRenderRecord(Copyable, Movable):
    """Queued shard mesh record consumed by `GameplayPlugin`/`ScalableRenderer` to spawn visible shards."""
    var parent_entity_bits: UInt64
    var shard_entity_bits: UInt64
    var material_id: Int
    var mesh: NativeMesh

    def __init__(
        out self,
        parent_entity_bits: UInt64,
        shard_entity_bits: UInt64,
        material_id: Int,
        var mesh: NativeMesh,
    ):
        self.parent_entity_bits = parent_entity_bits
        self.shard_entity_bits = shard_entity_bits
        self.material_id = material_id
        self.mesh = mesh^


struct DestructionQueueResource(Resource, Movable):
    """Shared resource coordinating blasts, visible shard mesh registration, spatial shatter audio,
    and NavMesh dirty-bounds invalidation."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.physics.DestructionQueueResource")

    var pending_blasts: List[BlastImpulseRequest]
    var pending_render_shards: List[SpawnedShardRenderRecord]
    var pending_foley_triggers: List[ShatterFoleyTrigger]
    var nav_dirty_bounds: List[NavDirtyBoundsEvent]
    var total_shards_spawned: Int
    var total_collapses: Int
    var total_render_shards_uploaded: Int
    var total_nav_invalidations: Int

    def __init__(out self):
        self.pending_blasts = List[BlastImpulseRequest]()
        self.pending_render_shards = List[SpawnedShardRenderRecord]()
        self.pending_foley_triggers = List[ShatterFoleyTrigger]()
        self.nav_dirty_bounds = List[NavDirtyBoundsEvent]()
        self.total_shards_spawned = 0
        self.total_collapses = 0
        self.total_render_shards_uploaded = 0
        self.total_nav_invalidations = 0

    def queue_blast(mut self, origin: Vec3, radius: Float32, impulse: Float32):
        self.pending_blasts.append(BlastImpulseRequest(origin, radius, impulse))
