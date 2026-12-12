"""Indexed triangle meshes for an offline browser sketch.

Positions are local to the draw. An edited exported draw gets a private copy of
its geometry, even when multiple draws originally shared a mesh. Position and
triangle edits rebuild smooth normals at the end of the frame. UV and color
edits preserve the authored normals. Duplicate vertices for sharp edges or UV seams.
"""
from std.ffi import external_call


def create_mesh(vertex_count: Int, triangle_count: Int) -> Int:
    """Create a white mesh with zeroed positions and indices. Return its draw or -1."""
    return Int(external_call["flint_create_mesh", Int32](Int32(vertex_count), Int32(triangle_count)))


def remove_mesh(draw: Int) -> Bool:
    """Release a runtime-created mesh. Its handle becomes invalid permanently."""
    return external_call["flint_remove_mesh", Int32](Int32(draw)) != 0


def mesh_vertex_count(draw: Int) -> Int:
    """Read the number of vertices in a captured or runtime draw, or zero if absent."""
    return Int(external_call["flint_mesh_vertex_count", Int32](Int32(draw)))


def vertex_x(draw: Int, vertex: Int) -> Float32:
    """Read a vertex's local X coordinate. Missing vertices return zero."""
    return external_call["flint_vertex_component", Float32](Int32(draw), Int32(vertex), Int32(0))


def vertex_y(draw: Int, vertex: Int) -> Float32:
    """Read a vertex's local Y coordinate. Missing vertices return zero."""
    return external_call["flint_vertex_component", Float32](Int32(draw), Int32(vertex), Int32(1))


def vertex_z(draw: Int, vertex: Int) -> Float32:
    """Read a vertex's local Z coordinate. Missing vertices return zero."""
    return external_call["flint_vertex_component", Float32](Int32(draw), Int32(vertex), Int32(2))


def set_vertex(draw: Int, vertex: Int, x: Float32, y: Float32, z: Float32) -> Bool:
    """Set a local-space position. Return False for invalid coordinates or indices."""
    return external_call["flint_set_vertex", Int32](Int32(draw), Int32(vertex), x, y, z) != 0


def set_uv(draw: Int, vertex: Int, u: Float32, v: Float32) -> Bool:
    """Set a vertex's texture coordinates. Finite values outside [0, 1] allow tiling."""
    return external_call["flint_set_uv", Int32](Int32(draw), Int32(vertex), u, v) != 0


def set_vertex_color(
    draw: Int, vertex: Int, r: Float32, g: Float32, b: Float32, a: Float32 = 1
) -> Bool:
    """Set normalized sRGB and linear alpha. Values clamp to [0, 1] and round to RGBA8."""
    return external_call["flint_set_vertex_color", Int32](Int32(draw), Int32(vertex), r, g, b, a) != 0


def set_triangle(draw: Int, triangle: Int, a: Int, b: Int, c: Int) -> Bool:
    """Set the three vertex indices of an existing triangle. Return True on success."""
    return external_call["flint_set_triangle", Int32](
        Int32(draw), Int32(triangle), Int32(a), Int32(b), Int32(c)
    ) != 0


def set_positions(draw: Int, first_vertex: Int, xyz: Span[Float32, _]) -> Bool:
    """Copy packed local XYZ triples. An invalid range or nonfinite value rejects the whole edit."""
    return external_call["flint_set_positions", Int32](
        Int32(draw), Int32(first_vertex), xyz.unsafe_ptr(), Int32(len(xyz))
    ) != 0


def set_uvs(draw: Int, first_vertex: Int, uv: Span[Float32, _]) -> Bool:
    """Copy packed finite UV pairs starting at first_vertex."""
    return external_call["flint_set_uvs", Int32](
        Int32(draw), Int32(first_vertex), uv.unsafe_ptr(), Int32(len(uv))
    ) != 0


def set_vertex_colors(draw: Int, first_vertex: Int, rgba: Span[UInt8, _]) -> Bool:
    """Copy packed RGBA8 colors, with sRGB color channels and linear alpha."""
    return external_call["flint_set_vertex_colors", Int32](
        Int32(draw), Int32(first_vertex), rgba.unsafe_ptr(), Int32(len(rgba))
    ) != 0


def set_triangles(draw: Int, first_triangle: Int, indices: Span[UInt32, _]) -> Bool:
    """Copy index triples. Every index must refer to a vertex in this draw."""
    return external_call["flint_set_triangles", Int32](
        Int32(draw), Int32(first_triangle), indices.unsafe_ptr(), Int32(len(indices))
    ) != 0
