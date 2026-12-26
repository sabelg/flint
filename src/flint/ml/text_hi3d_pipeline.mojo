"""Text to a detailed mesh: TRELLIS Text XL for the shape, Hi3D 512 for the detail.

    prompt -> TRELLIS Text XL (GPU): coarse, vertex-coloured mesh
           -> front render of that mesh as the RGBA reference image
           -> Hi3D 512 refinement (CPU) conditioned on the render, on the mesh's voxels
           -> colour from the TRELLIS Gaussian decoder on the refined surface
              (or, from a coarse GLB, the nearest coarse vertex facing the same way)

No text-to-image model is involved, so the reference only shows what TRELLIS made:
Hi3D sharpens and cleans that geometry rather than inventing new parts. Hi3D returns a
unit-radius, centred mesh; the result is mapped back into the TRELLIS frame.
"""
from std.math import sqrt
from flint.assets.model import NativeMesh, NativeModel
from flint.core.math import Vec3
from flint.ml.hi3d import refine_hi3d
from flint.ml.mesh_render import render_model_rgba
from flint.ml.trellis_mesh import trellis_mesh, trellis_model
from flint.ml.trellis_gaussians import GaussianColorField, gaussian_vertex_colors
from flint.ml.trellis_text_pipeline import trellis_latent_gaussians, trellis_latent_surface, trellis_text_latent
from flint.assets.image import NativeImage


def _bounds(p: List[Float32]) -> Tuple[Vec3, Vec3]:
    var lo = Vec3(Float32.MAX, Float32.MAX, Float32.MAX)
    var hi = Vec3(-Float32.MAX, -Float32.MAX, -Float32.MAX)
    for i in range(0, len(p), 3):
        lo = Vec3(min(lo.x, p[i]), min(lo.y, p[i + 1]), min(lo.z, p[i + 2]))
        hi = Vec3(max(hi.x, p[i]), max(hi.y, p[i + 1]), max(hi.z, p[i + 2]))
    return (lo, hi)


def match_frame(mut target: NativeMesh, source: NativeMesh):
    """Move and uniformly scale `target` so its bounding box centre and largest extent match
    `source`'s (Hi3D normalizes its output; this puts it back where the coarse mesh was)."""
    var t = _bounds(target.positions)
    var s = _bounds(source.positions)
    var te = t[1] - t[0]
    var se = s[1] - s[0]
    var k = max(se.x, max(se.y, se.z)) / max(Float32(1e-12), max(te.x, max(te.y, te.z)))
    var tc = (t[0] + t[1]) * 0.5
    var sc = (s[0] + s[1]) * 0.5
    for i in range(0, len(target.positions), 3):
        var v = (Vec3(target.positions[i], target.positions[i + 1], target.positions[i + 2]) - tc) * k + sc
        target.positions[i] = v.x
        target.positions[i + 1] = v.y
        target.positions[i + 2] = v.z


def _find(mut parent: List[Int], v: Int) -> Int:
    var r = v
    while parent[r] != r:
        r = parent[r]
    var x = v
    while parent[x] != r:
        var next = parent[x]
        parent[x] = r
        x = next
    return r


def remove_small_components(mut mesh: NativeMesh, min_fraction: Float32 = 0.002) -> Int:
    """Drop connected pieces with fewer than `min_fraction` of all triangles (floaters that
    Hi3D would otherwise refine into spikes). Returns the number of triangles removed."""
    var n = len(mesh.positions) // 3
    var faces = len(mesh.indices) // 3
    if faces == 0:
        return 0
    var parent = List[Int](capacity=n)
    for v in range(n):
        parent.append(v)
    for f in range(faces):
        var a = _find(parent, mesh.indices[3 * f])
        for k in range(1, 3):
            var b = _find(parent, mesh.indices[3 * f + k])
            if a != b:
                parent[b] = a
    var size = List[Int](length=n, fill=0)
    for f in range(faces):
        size[_find(parent, mesh.indices[3 * f])] += 1
    var keep_at = max(1, Int(min_fraction * Float32(faces)))
    var remap = List[Int](length=n, fill=-1)
    var positions = List[Float32]()
    var normals = List[Float32]()
    var colors = List[UInt8]()
    var indices = List[Int]()
    var has_normals = len(mesh.normals) == 3 * n
    var has_colors = len(mesh.colors) >= 4 * n
    for f in range(faces):
        if size[_find(parent, mesh.indices[3 * f])] < keep_at:
            continue
        for k in range(3):
            var v = mesh.indices[3 * f + k]
            if remap[v] < 0:
                remap[v] = len(positions) // 3
                for a in range(3):
                    positions.append(mesh.positions[3 * v + a])
                    if has_normals:
                        normals.append(mesh.normals[3 * v + a])
                if has_colors:
                    for a in range(4):
                        colors.append(mesh.colors[4 * v + a])
            indices.append(remap[v])
    var removed = faces - len(indices) // 3
    mesh.positions = positions^
    mesh.normals = normals^
    mesh.colors = colors^
    mesh.indices = indices^
    mesh.texcoords = List[Float32]()
    return removed


def vertex_normals(mesh: NativeMesh) -> List[Vec3]:
    """Area-weighted vertex normals."""
    var normals = List[Vec3](length=len(mesh.positions) // 3, fill=Vec3())
    for f in range(0, len(mesh.indices), 3):
        var a = mesh.indices[f]
        var b = mesh.indices[f + 1]
        var c = mesh.indices[f + 2]
        var p = Vec3(mesh.positions[3 * a], mesh.positions[3 * a + 1], mesh.positions[3 * a + 2])
        var q = Vec3(mesh.positions[3 * b], mesh.positions[3 * b + 1], mesh.positions[3 * b + 2])
        var r = Vec3(mesh.positions[3 * c], mesh.positions[3 * c + 1], mesh.positions[3 * c + 2])
        var nrm = (q - p).cross(r - p)
        normals[a] = normals[a] + nrm
        normals[b] = normals[b] + nrm
        normals[c] = normals[c] + nrm
    for i in range(len(normals)):
        normals[i] = normals[i] * (1 / max(Float32(1e-30), normals[i].length()))
    return normals^


comptime _GRID: Int = 128


@always_inline
def _key(x: Int, y: Int, z: Int) -> Int:
    return (x * (_GRID + 1) + y) * (_GRID + 1) + z


def transfer_colors(mut target: NativeMesh, source: NativeMesh) raises:
    """Give each `target` vertex the colour of the nearest `source` vertex whose normal faces
    the same way (uniform-grid search), so the inner side of thin parts never bleeds through.
    Falls back to the plain nearest vertex where no such vertex is found."""
    var source_n = vertex_normals(source)
    var target_n = vertex_normals(target)
    var n = len(source.positions) // 3
    if len(source.colors) < 4 * n or n == 0:
        raise Error("The colour source mesh has no vertex colours")
    var b = _bounds(source.positions)
    var e = b[1] - b[0]
    comptime G = _GRID
    var cell = max(e.x, max(e.y, e.z)) / Float32(G) + Float32(1e-9)

    var first = List[Int](length=(G + 1) * (G + 1) * (G + 1) + 1, fill=0)
    var cells = List[Int](capacity=n)
    for v in range(n):
        var x = min(G, max(0, Int((source.positions[3 * v] - b[0].x) / cell)))
        var y = min(G, max(0, Int((source.positions[3 * v + 1] - b[0].y) / cell)))
        var z = min(G, max(0, Int((source.positions[3 * v + 2] - b[0].z) / cell)))
        var k = _key(x, y, z)
        cells.append(k)
        first[k + 1] += 1
    for i in range(len(first) - 1):
        first[i + 1] += first[i]
    var fill = first.copy()
    var order = List[Int](length=n, fill=0)
    for v in range(n):
        order[fill[cells[v]]] = v
        fill[cells[v]] += 1
    var m = len(target.positions) // 3
    target.colors = List[UInt8](capacity=4 * m)
    for v in range(m):
        var p = Vec3(target.positions[3 * v], target.positions[3 * v + 1], target.positions[3 * v + 2])
        var cx = Int((p.x - b[0].x) / cell)
        var cy = Int((p.y - b[0].y) / cell)
        var cz = Int((p.z - b[0].z) / cell)
        var best = -1
        var best_d = Float32.MAX
        var any_best = -1
        var any_d = Float32.MAX
        var tn = target_n[v]
        var ring = 0
        # Widen the search until a hit, then one more ring so the nearest is certain.
        var stop = 1 << 30
        while ring <= G and ring <= stop:
            for x in range(cx - ring, cx + ring + 1):
                for y in range(cy - ring, cy + ring + 1):
                    for z in range(cz - ring, cz + ring + 1):
                        if max(abs(x - cx), max(abs(y - cy), abs(z - cz))) != ring:
                            continue
                        if min(x, min(y, z)) < 0 or max(x, max(y, z)) > G:
                            continue
                        var k = _key(x, y, z)
                        for j in range(first[k], first[k + 1]):
                            var s = order[j]
                            var d = (Vec3(source.positions[3 * s], source.positions[3 * s + 1], source.positions[3 * s + 2]) - p)
                            var dd = d.dot(d)
                            if dd < any_d:
                                any_d = dd
                                any_best = s
                            if dd < best_d and source_n[s].dot(tn) > 0.2:
                                best_d = dd
                                best = s
            if best >= 0 and stop == 1 << 30:
                stop = ring + 1
            # Give up on a facing match a few cells past the nearest vertex of any facing.
            if best < 0 and any_best >= 0 and stop == 1 << 30 and Float32(ring) * cell > 4 * sqrt(any_d) + 4 * cell:
                break
            ring += 1
        if best < 0:
            best = any_best
        for c in range(4):
            target.colors.append(source.colors[4 * best + c])


struct TextHi3DResult(Movable):
    var coarse: NativeModel
    var reference: NativeImage
    var refined: NativeModel

    def __init__(out self, var coarse: NativeModel, var reference: NativeImage, var refined: NativeModel):
        self.coarse = coarse^
        self.reference = reference^
        self.refined = refined^


def generate_text_hi3d(
    prompt: String,
    trellis_dir: String,
    hi3d_dir: String,
    seed: UInt32 = 42,
    steps: Int = 25,
    hi3d_steps: Int = 25,
    verbose: Bool = False,
) raises -> TextHi3DResult:
    """TRELLIS coarse mesh, its reference render and the Hi3D-refined mesh, both coloured
    from the TRELLIS Gaussian decoder. `hi3d_dir` holds `model/` (transformer_512, vae),
    `dino/` and `clip/` model.safetensors."""
    var latent = trellis_text_latent(prompt, trellis_dir, seed, steps, verbose)
    var mesh = trellis_mesh(trellis_latent_surface(latent, trellis_dir, verbose), 0)
    var dropped = remove_small_components(mesh)
    var field = GaussianColorField(trellis_latent_gaussians(latent, trellis_dir, verbose))
    gaussian_vertex_colors(mesh, field)
    if verbose:
        print("[hi3d] dropped", dropped, "floating triangles from the coarse mesh")
    var coarse = trellis_model(mesh^)
    var image = render_model_rgba(coarse, 768)
    var refined = _refine(coarse, image, hi3d_dir, seed, hi3d_steps, verbose)
    gaussian_vertex_colors(refined.meshes[0], field)
    return TextHi3DResult(coarse^, image^, refined^)


def _refine(
    coarse: NativeModel, image: NativeImage, hi3d_dir: String, seed: UInt32, hi3d_steps: Int, verbose: Bool
) raises -> NativeModel:
    """Hi3D 512 on the coarse voxels, mapped back into the coarse frame, floaters removed."""
    if verbose:
        print("[hi3d] refining", len(coarse.meshes[0].indices) // 3, "coarse triangles")
    var root = hi3d_dir
    if not root.endswith("/"):
        root += "/"
    var work = coarse.copy()
    var refined = refine_hi3d(
        root + "model", root + "dino/model.safetensors", root + "clip/model.safetensors", image, work, seed, hi3d_steps
    )
    match_frame(refined.meshes[0], coarse.meshes[0])
    var dropped = remove_small_components(refined.meshes[0])
    refined.meshes[0].roughness = 0.8
    refined.meshes[0].metallic = 0
    if verbose:
        print("[hi3d] refined:", len(refined.meshes[0].indices) // 3, "triangles,", dropped, "floating removed")
    return refined^


def refine_coarse_hi3d(
    var coarse: NativeModel, hi3d_dir: String, seed: UInt32 = 42, hi3d_steps: Int = 25, verbose: Bool = False
) raises -> TextHi3DResult:
    """Render a vertex-coloured coarse model, refine it with Hi3D 512 and recolour the result
    from the coarse surface (facing-matched nearest vertex)."""
    var dropped = remove_small_components(coarse.meshes[0])
    if verbose:
        print("[hi3d] dropped", dropped, "floating triangles from the coarse mesh")
    var image = render_model_rgba(coarse, 768)
    var refined = _refine(coarse, image, hi3d_dir, seed, hi3d_steps, verbose)
    transfer_colors(refined.meshes[0], coarse.meshes[0])
    return TextHi3DResult(coarse^, image^, refined^)
