"""Give newly reconstructed, untextured meshes usable material coordinates."""
from std.collections import Dict
from flint.procedural.mesh_quality import compute_signed_volume
from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import write_native_glb
from flint.assets.model import NativeMesh
from flint.assets.uv_unwrap import unwrap_mesh_uvs
from flint.platform.os import rename_file


def has_uv_area(mesh: NativeMesh) -> Bool:
    if len(mesh.texcoords) != mesh.vertex_count() * 2:
        return False
    for face in range(len(mesh.indices) // 3):
        var a = mesh.indices[3 * face] * 2
        var b = mesh.indices[3 * face + 1] * 2
        var c = mesh.indices[3 * face + 2] * 2
        var ab_u = mesh.texcoords[b] - mesh.texcoords[a]
        var ab_v = mesh.texcoords[b + 1] - mesh.texcoords[a + 1]
        var ac_u = mesh.texcoords[c] - mesh.texcoords[a]
        var ac_v = mesh.texcoords[c + 1] - mesh.texcoords[a + 1]
        if abs(ab_u * ac_v - ab_v * ac_u) > 1.0e-12:
            return True
    return False


def orient_reconstruction_outward(mut mesh: NativeMesh) raises -> Bool:
    """Correct a sign-reversed TripoSG isosurface, including its interior cavity shells."""
    if compute_signed_volume(mesh) >= 0:
        return False
    # Match positions across UV seams without merging vertices or changing UVs.
    var positions = Dict[Tuple[Float32, Float32, Float32], Int]()
    var canonical = List[Int](capacity=mesh.vertex_count())
    for v in range(mesh.vertex_count()):
        var i = 3 * v
        var point = (mesh.positions[i], mesh.positions[i + 1], mesh.positions[i + 2])
        if point not in positions:
            positions[point] = len(positions)
        canonical.append(positions[point])
    # Open sheets have no intrinsic inside. Require cancellation of directed edges.
    var balance = Dict[UInt64, Int]()
    for i in range(0, len(mesh.indices), 3):
        for edge in range(3):
            var a = canonical[mesh.indices[i + edge]]
            var b = canonical[mesh.indices[i + (edge + 1) % 3]]
            if a != b:
                var key = (UInt64(min(a, b)) << 32) | UInt64(max(a, b))
                balance[key] = balance.get(key, 0) + (1 if a < b else -1)
    for key in balance:
        if balance[key] != 0:
            return False
    for i in range(0, len(mesh.indices), 3):
        var second = mesh.indices[i + 1]
        mesh.indices[i + 1] = mesh.indices[i + 2]
        mesh.indices[i + 2] = second
    for i in range(len(mesh.normals)):
        mesh.normals[i] = -mesh.normals[i]
    for i in range(3, len(mesh.tangents), 4):
        mesh.tangents[i] = -mesh.tangents[i]
    return True


def prepare_generated_mesh_uvs(path: String) raises:
    var model = load_native_glb(path)
    if not model.loaded():
        raise Error("Could not reopen reconstructed GLB")
    var changed = False
    for i in range(len(model.meshes)):
        if orient_reconstruction_outward(model.meshes[i]):
            changed = True
        if not has_uv_area(model.meshes[i]):
            var chart = unwrap_mesh_uvs(model.meshes[i])
            if not has_uv_area(chart.mesh) or len(chart.mesh.indices) != len(model.meshes[i].indices):
                raise Error("UV unwrap failed for reconstructed mesh")
            model.meshes[i] = chart.mesh.copy()
            changed = True
    if changed:
        var temp = path + ".uv.tmp"
        if not write_native_glb(temp, model) or not rename_file(temp, path):
            raise Error("Could not save reconstructed GLB with UVs")
