"""GNM heads in a Flint scene.

    var look = GnmLook()
    var head = GnmStageHead(stage, model, look, pos=Vec3(0, 1.6, 0))
    head.pose(stage, model, identity, expression, rotations)

The model's UDIM tiles decide the materials: skin, clear corneas over the inner eyes, teeth and gums, tongue. Every
later `pose` updates the same meshes. `model.init_gpu()` moves the blendshapes and skinning to MAX when a GPU exists.
"""
from std.collections import List
from flint.assets.model import NativeMesh
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.ml.gnm_math import (
    UDIM_FIRST_TILE,
    UDIM_LEFT_EYE_EXTERIOR,
    UDIM_LEFT_EYE_INTERIOR,
    UDIM_RIGHT_EYE_EXTERIOR,
    UDIM_RIGHT_EYE_INTERIOR,
    UDIM_SKIN,
    UDIM_TEETH_AND_GUMS,
    UDIM_TONGUE,
    compute_vertex_normals_cpu,
)
from flint.ml.gnm_shape import GnmHeadModel
from flint.render.stage_material import StageMaterial
from flint.sketch import Stage3D

comptime TILES: Int = 7


def _surface(color: Vec3, roughness: Float32, coat: Float32 = 0, coat_roughness: Float32 = 0.2) -> StageMaterial:
    var m = StageMaterial()
    m.asset.base_color = color
    m.asset.roughness = roughness
    m.asset.metallic = 0
    m.asset.clearcoat = coat
    m.asset.clearcoat_roughness = coat_roughness
    return m^


struct GnmLook(Copyable, Movable):
    """One material per part. Replace any of them, for example with painted skin."""

    var skin: StageMaterial
    var eye: StageMaterial
    var cornea: StageMaterial
    var teeth: StageMaterial
    var tongue: StageMaterial

    def __init__(out self, skin: Vec3 = Vec3(0.62, 0.37, 0.27)):
        self.skin = _surface(skin, 0.46, 0.18, 0.32)
        self.eye = _surface(Vec3(0.78, 0.76, 0.73), 0.35)
        self.cornea = StageMaterial.glass(tint=Vec3(1, 1, 1), roughness=0.02, ior=1.376, opacity=0, density=0)
        self.teeth = _surface(Vec3(0.79, 0.74, 0.64), 0.22, 0.4, 0.1)
        self.tongue = _surface(Vec3(0.55, 0.2, 0.18), 0.38, 0.3, 0.2)

    def material(self, tile: Int) -> StageMaterial:
        if tile == UDIM_LEFT_EYE_EXTERIOR or tile == UDIM_RIGHT_EYE_EXTERIOR:
            return self.cornea.copy()
        if tile == UDIM_LEFT_EYE_INTERIOR or tile == UDIM_RIGHT_EYE_INTERIOR:
            return self.eye.copy()
        if tile == UDIM_TEETH_AND_GUMS:
            return self.teeth.copy()
        if tile == UDIM_TONGUE:
            return self.tongue.copy()
        return self.skin.copy()


def gnm_part_meshes(model: GnmHeadModel, vertices: List[Float32]) raises -> List[NativeMesh]:
    """Seven meshes in UDIM order from posed `[V * 3]` vertices in meters. Triangles outside every region are skin.
    Corners keep the model's own UVs. A part without triangles is an empty mesh."""
    if len(vertices) != model.num_vertices * 3:
        raise Error("GNM pose has " + String(len(vertices)) + " values, expected " + String(model.num_vertices * 3))
    var normals = compute_vertex_normals_cpu(vertices, model.triangles, model.num_vertices)
    var tiles = model.assign_triangle_udim_tiles()
    var textured = len(model.triangle_uvs) == len(model.triangles) * 2
    var parts = List[NativeMesh]()
    for part in range(TILES):
        var mb = MeshBuilder(base_color=0xFFFFFFFF, roughness=1.0, metallic=1.0)
        for t in range(model.num_triangles()):
            var tile = Int(tiles[t])
            if tile < UDIM_FIRST_TILE or tile >= UDIM_FIRST_TILE + TILES:
                tile = UDIM_SKIN
            if tile != UDIM_FIRST_TILE + part:
                continue
            var ids = List[Int]()
            for j in range(3):
                var v = 3 * Int(model.triangles[3 * t + j])
                var uv = 2 * (3 * t + j)
                ids.append(
                    mb.add_vertex(
                        Vec3(vertices[v], vertices[v + 1], vertices[v + 2]),
                        Vec3(normals[v], normals[v + 1], normals[v + 2]),
                        model.triangle_uvs[uv] if textured else Float32(0),
                        model.triangle_uvs[uv + 1] if textured else Float32(0),
                    )
                )
            # Not add_tri: it drops triangles under half a square millimeter, and every pose needs the same topology.
            for i in ids:
                mb.mesh.indices.append(i)
        parts.append(mb^.finish())
    return parts^


struct GnmStageHead(Movable):
    """Handles of one head. The root group carries its position, rotation and scale."""

    var root: Int
    var parts: List[Int]

    def __init__(
        out self,
        mut stage: Stage3D,
        model: GnmHeadModel,
        look: GnmLook,
        pos: Vec3 = Vec3(0, 0, 0),
        rot_deg: Vec3 = Vec3(0, 0, 0),
        scale: Float32 = 1,
    ) raises:
        """Adds the neutral head."""
        self.root = stage.group("gnm head", pos, rot_deg, Vec3(scale, scale, scale))
        self.parts = List[Int]()
        var meshes = gnm_part_meshes(model, model.template_vertex_positions)
        for i in range(TILES):
            if len(meshes[i].indices) == 0:
                self.parts.append(-1)
                continue
            self.parts.append(
                stage.add(meshes[i], look.material(UDIM_FIRST_TILE + i), parent=self.root, name="gnm " + String(UDIM_FIRST_TILE + i))
            )

    def pose(
        self,
        mut stage: Stage3D,
        mut model: GnmHeadModel,
        identity: List[Float32],
        expression: List[Float32],
        rotations: List[Float32],
    ) raises:
        """Evaluates the model (on MAX when `init_gpu` succeeded) and updates the meshes in place."""
        var vertices = model.eval_batch_world(1, identity, expression, rotations, [Float32(0), 0, 0], use_gpu=model.has_gpu())
        var meshes = gnm_part_meshes(model, vertices)
        for i in range(TILES):
            if self.parts[i] >= 0 and not stage.update_geometry(self.parts[i], meshes[i]):
                raise Error("Cannot update GNM part " + String(UDIM_FIRST_TILE + i))
