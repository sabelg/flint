"""Pixel-centre triangle rasterization for offline UV evaluation and provider exchange."""

import numpy as np


def raster(screen, faces, size, reciprocal_depth=None):
    """Return first-hit triangle IDs and object-space barycentric weights at pixel centres."""
    triangles = screen[faces]
    lower = np.maximum(0, np.ceil(triangles.min(axis=1)).astype(int))
    upper = np.minimum(size - 1, np.floor(triangles.max(axis=1)).astype(int))
    spans = np.maximum(0, upper - lower + 1)
    areas = spans.prod(axis=1)
    ends = np.cumsum(areas)
    selected = np.full(size * size, len(faces), dtype=np.int32)
    depth = np.zeros(size * size)
    weights = np.zeros((size * size, 3), dtype=np.float32)
    for start in range(0, int(ends[-1]), 250000):
        ids = np.arange(start, min(start + 250000, ends[-1]))
        f = np.searchsorted(ends, ids, side="right")
        offset = ids - (ends[f] - areas[f])
        x = lower[f, 0] + offset % spans[f, 0]
        y = lower[f, 1] + offset // spans[f, 0]
        a, b, c = triangles[f].transpose(1, 0, 2)
        ab, ac = b - a, c - a
        den = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        dx, dy = x - a[:, 0], y - a[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (dx * ac[:, 1] - dy * ac[:, 0]) / den
            v = (ab[:, 0] * dy - ab[:, 1] * dx) / den
            inside = (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1.0000001)
        f, u, v = f[inside], u[inside], v[inside]
        pixels = y[inside] * size + x[inside]
        w = np.column_stack((1 - u - v, u, v))
        z = np.ones(len(f))
        if reciprocal_depth is not None:
            w *= reciprocal_depth[faces[f]]
            z = w.sum(axis=1)
            w /= z[:, None]
        # Closest triangle wins. For coincident surfaces prefer the first face.
        keep = np.lexsort((f, -z, pixels))
        keep = keep[np.r_[True, np.diff(pixels[keep]) != 0]] if len(keep) else keep
        p, face, d = pixels[keep], f[keep], z[keep]
        replace = (d > depth[p]) | ((d == depth[p]) & (face < selected[p]))
        p, keep = p[replace], keep[replace]
        depth[p], selected[p], weights[p] = z[keep], f[keep], w[keep]
    selected[selected == len(faces)] = -1
    return selected, weights


def vertex_normals(vertices, faces):
    """Average face directions at welded positions so UV seams share normals."""
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    points, inverse = np.unique(vertices, axis=0, return_inverse=True)
    sums = np.zeros_like(points, dtype=float)
    for corners in faces.T:
        np.add.at(sums, inverse[corners], normals)
    sums /= np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12)
    return sums[inverse]


class Atlas:
    def __init__(self, scene, size):
        prim = scene.select(None, 0)
        if len(scene.doc["meshes"][0]["primitives"]) != 1 or scene.doc.get("skins"):
            raise ValueError("expected one static UV-mapped triangle primitive")
        points, indices = scene.triangles(prim)
        self.points = np.asarray(points)
        self.faces = np.asarray(indices).reshape(-1, 3)
        if (
            not len(self.faces)
            or self.faces.min() < 0
            or self.faces.max() >= len(self.points)
            or not np.isfinite(self.points).all()
        ):
            raise ValueError("invalid indexed triangle geometry")
        bindings = [n for n in scene.doc["nodes"] if "mesh" in n]
        if (
            len(bindings) != 1
            or prim.get("targets")
            or any(
                "skin" in n
                or n.get("translation", [0] * 3) != [0] * 3
                or n.get("scale", [1] * 3) != [1] * 3
                or n.get("rotation", [0, 0, 0, 1]) != [0, 0, 0, 1]
                or (
                    "matrix" in n
                    and not np.allclose(np.reshape(n["matrix"], (4, 4)), np.eye(4))
                )
                for n in scene.doc["nodes"]
            )
        ):
            raise ValueError("bake transforms into a single static mesh first")
        channel = prim["attributes"].get("TEXCOORD_0")
        if (
            channel is None
            or scene.entry("accessors", channel)["componentType"] != 5126
        ):
            raise ValueError("expected float32 TEXCOORD_0")
        self.uv = np.array(scene.rows(channel))
        if self.uv.shape != (len(self.points), 2):
            raise ValueError("UVs must correspond to the mesh vertices")
        if (
            not np.isfinite(self.uv).all()
            or self.uv.min() < -1e-6
            or self.uv.max() > 1.000001
        ):
            raise ValueError("expected a finite, non-tiling UV atlas")
        self.center = (self.points.max(axis=0) + self.points.min(axis=0)) / 2
        self.extent = float(np.ptp(self.points, axis=0).max())
        if not self.extent > 0:
            raise ValueError("empty mesh extent")
        self.vertices = (self.points - self.center) * (0.96 / self.extent)
        self.size = size
        self._view_masks = {}
        owner, weights = raster(self.uv * size - 0.5, self.faces, size)
        self.face_owner = owner
        self.surface = owner >= 0
        self.xyz = np.zeros((len(owner), 3))
        self.xyz[self.surface] = self.interpolate(self.vertices, owner, weights)

    def component_faces(self, compact=True):
        """Number complete welded components by their first covered atlas ID."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        vertices, inverse = np.unique(
            np.round(self.vertices, 5), axis=0, return_inverse=True
        )
        faces = inverse.reshape(-1)[self.faces]
        edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        graph = coo_matrix(
            (np.ones(len(edges), dtype=bool), edges.T), shape=(len(vertices), len(vertices))
        )
        _, components = connected_components(graph, directed=False)
        if not compact:
            return components[faces[:, 0]]
        owners = self.face_owner[self.surface]
        ids = np.unique(components[faces[owners, 0]])
        if len(ids) > 255:
            raise ValueError("more than 255 covered components; supply grouped material labels with --regions")
        numbers = np.zeros(len(vertices), dtype="uint8")
        numbers[ids] = np.arange(1,len(ids)+1)
        return numbers[components[faces[:,0]]]

    def component_regions(self):
        faces = self.component_faces()
        labels = np.zeros(len(self.surface), dtype="uint8")
        labels[self.surface] = faces[self.face_owner[self.surface]]
        return labels

    def interpolate(self, attribute, owner, weights):
        hit = owner >= 0
        return np.einsum("ni,nij->nj", weights[hit], attribute[self.faces[owner[hit]]])

    def surface_normals(self):
        owner, weights = raster(self.uv * self.size - 0.5, self.faces, self.size)
        normals = self.interpolate(vertex_normals(self.vertices, self.faces), owner, weights)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        packed = np.zeros((len(owner), 3), dtype="uint8")
        packed[self.surface] = np.clip(np.rint((normals + 1) * 127.5), 0, 255)
        return packed

    def pixels(self, uv):
        xy = np.clip((uv * self.size).astype(int), 0, self.size - 1)
        return xy[:, 1] * self.size + xy[:, 0]

    def camera(self, angle, size=1024):
        """SUPRA canonical +Z camera, matched to its pixel-centre DDA rays."""
        theta = np.deg2rad(angle)
        x, y, z = self.vertices.T
        depth = 2 - (z * np.cos(theta) + x * np.sin(theta))
        horizontal = x * np.cos(theta) - z * np.sin(theta)
        fov = np.deg2rad(38)
        focal = size / (2 * np.tan(fov / 2))
        screen = (
            np.column_stack((horizontal, -y)) * (focal / depth[:, None])
            + (size - 1) / 2
        )
        owner, weights = raster(screen, self.faces, size, 1 / depth)
        uv = self.interpolate(self.uv, owner, weights)
        lookup = np.full(len(owner), -1)
        lookup[owner >= 0] = self.pixels(uv)
        lookup[(lookup >= 0) & ~self.surface[np.maximum(lookup, 0)]] = -1
        return lookup, {"camera_angle_x": float(fov), "distance": 2, "mesh_scale": 1}

    def camera_mask(self, angle, size=1024):
        key = (angle % 360, size)
        if key not in self._view_masks:
            rays, _ = self.camera(key[0], size)
            mask = np.zeros_like(self.surface)
            mask[rays[rays >= 0]] = True
            self._view_masks[key] = mask
        return self._view_masks[key]

    def seam_pairs(self):
        # Match UV-split edges by exact geometry endpoints. Sample just inside each face.
        edges = {}
        pairs = []
        for tri in self.faces:
            coords = [tuple(p) for p in self.points[tri]]
            uv = self.uv[tri]
            for j in range(3):
                k = (j + 1) % 3
                key = tuple(sorted((coords[j], coords[k])))
                ends = tuple(
                    map(tuple, uv[[j, k]] if coords[j] <= coords[k] else uv[[k, j]])
                )
                midpoint = (uv[j] + uv[k]) / 2
                inward = uv[(j + 2) % 3] - midpoint
                step = min(0.25, 0.8 / max(1e-9, self.size * np.linalg.norm(inward)))
                pixel = self.pixels((midpoint + inward * step)[None])[0]
                if key in edges:
                    old_ends, old_pixel = edges[key]
                    if ends != old_ends and pixel != old_pixel:
                        pairs.append((old_pixel, pixel))
                else:
                    edges[key] = ends, pixel
        out = np.array(pairs, dtype=int).reshape(-1, 2)
        return out[self.surface[out].all(axis=1)]
