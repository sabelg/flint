"""Measure the shot's front gable visibility against the edited rock's triangles."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np


def geometry(file):
    glb = file.read_bytes()
    count = struct.unpack_from("<I", glb, 12)[0]
    doc = json.loads(glb[20:20+count])
    start = 28+count

    def array(index):
        attr = doc["accessors"][index]
        view = doc["bufferViews"][attr["bufferView"]]
        dtype = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[attr["componentType"]]
        columns = {"VEC3": 3, "SCALAR": 1}[attr["type"]]
        offset = start + view.get("byteOffset", 0) + attr.get("byteOffset", 0)
        n = np.dtype(dtype).itemsize
        return np.ndarray((attr["count"], columns), dtype, glb, offset,
                          strides=(view.get("byteStride", columns*n), n))

    def node_mesh(name):
        node, = [node for node in doc["nodes"] if node["name"] == name]
        prim, = doc["meshes"][node["mesh"]]["primitives"]
        local = array(prim["attributes"]["POSITION"])
        return node, local*node["scale"]+node["translation"], array(prim["indices"]).ravel()

    _, chalet, _ = node_mesh("Chalet 1")
    front = chalet[np.isclose(chalet[:, 2], chalet[:, 2].max())]
    landmark = front[front[:, 1].argmax()]
    node, rock, idx = node_mesh("Gate boulder")
    return np.array(node["translation"]), rock[idx.reshape(-1, 3)], landmark


class Silhouette:
    def __init__(self, triangles, landmark):
        self.origin = landmark-triangles[:, 0]
        self.edge = triangles[:, 1]-triangles[:, 0]
        self.edge2 = triangles[:, 2]-triangles[:, 0]

    def clear(self, direction, offset):
        # Segment/triangle intersection in the shared scene coordinate system.
        h = np.cross(direction, self.edge2)
        denom = np.einsum("ij,ij->i", self.edge, h)
        with np.errstate(divide="ignore", invalid="ignore"):
            v0 = self.origin-offset
            u = np.einsum("ij,ij->i", v0, h)/denom
            q = np.cross(v0, self.edge)
            v = (q @ direction)/denom
            t = np.einsum("ij,ij->i", self.edge2, q)/denom
        return not np.any((abs(denom)>1e-8)&(u>=0)&(v>=0)&(u+v<=1)&(t>0)&(t<1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true", help="write the one-second revision")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    before = json.loads((root/"before.json").read_text())
    seq = json.loads((root/before["sequence"]).read_text())
    k0, k1 = seq["tracks"][0]["keyframes"]
    assert k0["interp"] == 1 and k0["t"] == 0 and k1["t"] == seq["duration_sec"]
    fps = seq["fps"]
    base, triangles, landmark = geometry(root/before["scene"])
    shape = Silhouette(triangles, landmark)
    start, end = np.array(k0["v"][:3]), np.array(k1["v"][:3])
    count = round(k1["t"]*fps)

    def clear(i, dx):
        eye = start + (end-start)*i/count
        return shape.clear(eye-landmark, np.array([dx, 0., 0.]))

    def reveal(dx):
        flags = [clear(i, dx) for i in range(count)]
        if flags[0] or not flags[-1]:
            raise ValueError("landmark must begin hidden and finish exposed")
        first = flags.index(True)
        if not all(flags[first:]):
            raise ValueError("landmark disappears again")
        return first

    old = reveal(0)
    if args.fit:
        # Place the edge halfway between the target frame and its predecessor.
        sample = old-fps-.5
        low, high = 0., 2.
        if clear(sample, low) or not clear(sample, high):
            raise ValueError("target silhouette is outside the fitting bracket")
        for _ in range(24):
            middle = (low+high)/2
            if clear(sample, middle):
                high = middle
            else:
                low = middle
        revised = dict(before, placements=[{"node": "Gate boulder", "translation":
                                            (base+[high,0,0]).tolist()}])
        (root/"after.json").write_text(json.dumps(revised, indent=2)+"\n")
    revised = json.loads((root/"after.json").read_text())
    edits = revised.pop("placements")
    assert revised == before and len(edits) == 1 and edits[0]["node"] == "Gate boulder"
    delta = edits[0]["translation"]-base
    assert delta[1] == delta[2] == 0
    new = reveal(delta[0])
    print(json.dumps(dict(landmark="front roof ridge of Chalet 1", point=landmark.tolist(),
                          moved_x_m=float(delta[0]), fps=fps, before_frame=old,
                          after_frame=new, earlier_seconds=(old-new)/fps), indent=2))
    if old-new != fps:
        raise SystemExit("revision missed the one-second target")


if __name__ == "__main__":
    main()
