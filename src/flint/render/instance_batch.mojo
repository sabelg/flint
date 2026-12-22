"""Shared geometry with indexed local transforms and material slots for scene extraction."""
from std.math import isfinite, min, max
from flint.core.math import Mat4, Vec3
from flint.render.aaa_renderer import AaaDrawInstance
from flint.render.render_world import RenderWorld, RenderInstancePacket, _extract_max_scale


def valid_instances(matrices: List[Mat4], materials: List[Int], material_count: Int) -> Bool:
    if len(materials) != 0 and len(materials) != len(matrices):
        return False
    for slot in materials:
        if slot < -1 or slot >= material_count:
            return False
    for m in matrices:
        for value in m.values:
            if not isfinite(value):
                return False
        if m.at(3,0) != 0 or m.at(3,1) != 0 or m.at(3,2) != 0 or m.at(3,3) != 1:
            return False
    return True


struct InstanceBatch(Copyable, Movable):
    var matrices: List[Mat4]
    var materials: List[Int]
    var previous_world: List[Mat4]
    var last_frame: UInt64

    def __init__(out self, matrices: List[Mat4], materials: List[Int]):
        self.matrices = matrices.copy()
        self.materials = materials.copy() if materials else List[Int](length=len(matrices), fill=-1)
        self.previous_world = List[Mat4](length=len(matrices), fill=Mat4())
        self.last_frame = UInt64.MAX

    def update(mut self, first: Int, matrices: List[Mat4], materials: List[Int]) -> Bool:
        if first < 0 or first > len(self.matrices) - len(matrices):
            return False
        for i in range(len(matrices)):
            self.matrices[first+i] = matrices[i].copy()
            if materials:
                self.materials[first+i] = materials[i]
        return True

    def bounds(self, lo: Vec3, hi: Vec3) -> Tuple[Vec3, Vec3]:
        var first = self.matrices[0].transform_point(lo)
        var lower = first
        var upper = first
        for matrix in self.matrices:
            for j in range(8):
                var p = matrix.transform_point(Vec3(hi.x if j & 1 else lo.x, hi.y if j & 2 else lo.y, hi.z if j & 4 else lo.z))
                lower = Vec3(min(lower.x,p.x), min(lower.y,p.y), min(lower.z,p.z))
                upper = Vec3(max(upper.x,p.x), max(upper.y,p.y), max(upper.z,p.z))
        return (lower, upper)

    def extract(mut self, mut dst: RenderWorld, root: UInt64, parent: Mat4, mesh: Int, default_material: Int, shadows: Bool):
        var has_previous = self.last_frame != UInt64.MAX and self.last_frame + 1 == dst.frame_number
        self.last_frame = dst.frame_number
        dst.instances.append(RenderInstancePacket(
            root, mesh, parent, parent, default_material, cast_shadows=shadows,
            batch_start=len(dst.batch_members), batch_count=len(self.matrices),
        ))
        for i in range(len(self.matrices)):
            var matrix = parent.multiply(self.matrices[i])
            var mat = self.materials[i] if self.materials[i] >= 0 else default_material
            dst.batch_members.append(AaaDrawInstance(
                mesh, matrix, self.previous_world[i], mat, _extract_max_scale(matrix), has_previous, batched=True,
            ))
            self.previous_world[i] = matrix^
