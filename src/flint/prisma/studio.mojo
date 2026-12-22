"""Prisma Studio transactions, source edits and structural comparison."""
from flint.core.json import JsonDocument
from flint.core.json_write import json_quote
from flint.prisma.geometry import require
from flint.prisma.scene import Scene, document, fields, num
from flint.prisma.exchange import compact, inspect_scene
from flint.prisma.accel import Tree


def parse(text: String) raises -> JsonDocument:
    return document(List[UInt8](text.as_bytes()))


def replace_value(d: JsonDocument, path: String, value: String) raises -> JsonDocument:
    var target = d.root
    for part in path.split("."):
        ref n = d.nodes[target]
        if n.kind == 4:
            var i = 0
            require(part.byte_length() > 0, "Expected array index")
            for c in part.as_bytes():
                require(c >= 48 and c <= 57 and i < 1048576, "Expected array index")
                i = i * 10 + Int(c) - 48
            target = d.at(target, i)
        else:
            target = d.object_get(target, String(part))
        require(target >= 0, "Unknown path " + path)
    # Graft onto a private copy. Reparse to enforce the document depth and size
    # limits and discard nodes no longer reachable after the replacement.
    var patch = parse(value)
    var next = d.copy()
    var offset = len(next.nodes)
    for node in patch.nodes:
        var x = node.copy()
        for i in range(len(x.children)):
            x.children[i] += offset
        next.nodes.append(x^)
    next.nodes[target] = next.nodes[offset + patch.root].copy()
    return parse(compact(next, next.root))


def diff(a: JsonDocument, i: Int, b: JsonDocument, j: Int, path: String, mut changed: List[String]):
    if i >= 0 and j >= 0 and a.nodes[i].kind == 5 and b.nodes[j].kind == 5:
        var keys = a.nodes[i].keys.copy()
        for key in b.nodes[j].keys:
            if a.object_get(i, key) < 0:
                keys.append(key)
        for k in range(1, len(keys)):
            var value = keys[k]
            var index = k
            while index > 0 and value < keys[index - 1]:
                keys[index] = keys[index - 1]
                index -= 1
            keys[index] = value
        for key in keys:
            var field = path + "." + key if path != "" else key
            diff(a, a.object_get(i, key), b, b.object_get(j, key), field, changed)
    elif i < 0 or j < 0 or compact(a, i) != compact(b, j):
        changed.append(json_quote(path))


struct Studio(Movable):
    var source: JsonDocument
    var scene: Scene
    var tree: Tree
    var mode: String

    def __init__(out self, var source: JsonDocument, time: Float32 = 0) raises:
        self.scene = Scene(source, time)
        self.tree = Tree()
        self.mode = self.tree.build(self.scene)
        self.source = source^

    def status(self) -> String:
        return (
            '{"ok":true,"parts":'
            + String(self.scene.solids)
            + ',"materials":'
            + String(len(self.scene.names))
            + ',"triangles":'
            + String(self.scene.triangles)
            + ',"plate_bores":'
            + String(self.scene.holes)
            + ',"shapes":'
            + String(len(self.scene.meshes))
            + ',"time":'
            + String(self.scene.time)
            + ',"bvh":'
            + json_quote(self.mode)
            + "}"
        )

    def update(mut self, cmd: JsonDocument) raises:
        fields(cmd, cmd.root, "time set")
        var at = cmd.object_get(cmd.root, "time")
        var changes = cmd.object_get(cmd.root, "set")
        var t = num(cmd, at, 0, 3600) if at >= 0 else self.scene.time
        if changes < 0:
            require(at >= 0, "Empty action")
            self.scene.pose(t)
            self.mode = self.tree.build(self.scene)
            return
        require(
            cmd.nodes[changes].kind == 5 and len(cmd.nodes[changes].keys) > 0, "Expected nonempty edit map"
        )
        var next = self.source.copy()
        var shading_only = at < 0
        for key in cmd.nodes[changes].keys:
            next = replace_value(next, key, compact(cmd, cmd.object_get(changes, key)))
            shading_only = shading_only and (
                key.startswith("materials.")
                or key.startswith("camera.")
                or key == "light"
                or key == "background"
                or (key.startswith("parts.") and key.endswith(".material"))
            )
        var scene = Scene(next, t)
        # Validate the entire transaction before publishing any of the edits.
        if shading_only:
            for i in range(len(self.tree.tris)):
                ref tri = self.tree.tris[i]
                tri.slot = scene.parts[tri.part].material
            self.mode = "reuse"
        else:
            self.mode = self.tree.build(scene)
        self.source = next^
        self.scene = scene^
