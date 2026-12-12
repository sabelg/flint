"""Regression for TripoSG surface orientation, UV generation and replay."""
from std.testing import assert_true, assert_equal
from std.ffi import external_call
from flint.assets.model import NativeMesh, NativeModel, NativeNode
from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import write_native_glb
from flint.core.math import Vec3
from flint.platform.os import env_value, read_bytes
from flint.procedural.mesh_quality import compute_signed_volume
from flint.studio.creative_mesh import has_uv_area, prepare_generated_mesh_uvs, orient_reconstruction_outward


def check_reconstruction_orientation() raises:
    var points: List[Vec3] = [Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1)]
    var inward: List[Int] = [0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2]
    var mesh = NativeMesh()
    # Duplicate vertices at UV seams just as the unwrapper does.
    for face in range(4):
        var a = points[inward[face * 3]]
        var ab = points[inward[face * 3 + 1]] - a
        var ac = points[inward[face * 3 + 2]] - a
        var n = ab.cross(ac).normalized()
        for c in range(3):
            var p = points[inward[face * 3 + c]]
            mesh.positions.extend([p.x, p.y, p.z])
            mesh.normals.extend([n.x, n.y, n.z])
            mesh.tangents.extend([1, 0, 0, 1])
            mesh.texcoords.append(Float32(Int(c == 1)))
            mesh.texcoords.append(Float32(Int(c == 2)))
            mesh.indices.append(face * 3 + c)
    var open_sheet = mesh.copy()
    open_sheet.indices = [9, 10, 11]
    assert_true(compute_signed_volume(open_sheet) < 0)
    assert_true(not orient_reconstruction_outward(open_sheet))
    var uvs = mesh.texcoords.copy()
    assert_true(orient_reconstruction_outward(mesh))
    assert_true(compute_signed_volume(mesh) > 0)
    assert_equal(mesh.normals[2], Float32(-1))
    assert_equal(mesh.tangents[3], Float32(-1))
    assert_true(mesh.texcoords == uvs)
    assert_true(not orient_reconstruction_outward(mesh))


def main() raises:
    check_reconstruction_orientation()
    var tmp = env_value("TMPDIR")
    var path = (tmp if tmp else "/tmp") + "/flint-creative-uv-" + String(external_call["getpid", Int32]()) + ".glb"
    var mesh = NativeMesh()
    mesh.positions = [0, 0, 0, 1, 0, 0, 0, 1, 0]
    mesh.normals = [0, 0, 1, 0, 0, 1, 0, 0, 1]
    mesh.indices = [0, 1, 2]
    mesh.texcoords = [0, 0, 0, 0, 0, 0]
    var model = NativeModel()
    model.meshes.append(mesh^)
    var node = NativeNode()
    node.mesh = 0
    node.mesh_indices.append(0)
    model.nodes.append(node^)
    model.roots.append(0)
    assert_true(write_native_glb(path, model))
    prepare_generated_mesh_uvs(path)
    var saved = load_native_glb(path)
    assert_true(saved.loaded())
    assert_true(has_uv_area(saved.meshes[0]))
    assert_equal(len(saved.meshes[0].indices), 3)
    var first = read_bytes(path)
    prepare_generated_mesh_uvs(path)
    assert_true(first == read_bytes(path))
    _ = external_call["unlink", Int32](path.as_c_string_span())
    print("Creative mesh orientation and UV regressions passed.")
