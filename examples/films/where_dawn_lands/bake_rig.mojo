from std.sys import argv
from correspondence import adjust_shape, calibration
from std.math import abs, isfinite, max, min
from tailor import core, finish, costume, cloak, portrait
from skeleton import skeleton, animate, BONES, FRAMES
from flint.assets.model import NativeModel
from flint.assets.glb_writer import write_native_glb
from flint.assets.glb_native import load_native_glb
from flint.assets.image import decode_png
from flint.platform.os import read_bytes
from flint.core.math import Vec3


def verify(mut model: NativeModel) raises:
    if (
        len(model.skins) != 1
        or len(model.skins[0].joints) != BONES
        or len(model.animations) != 1
        or len(model.animations[0].channels) != BONES
    ):
        raise Error("Missing skin or animation tracks")
    var used = List[Bool](length=BONES, fill=False)
    var bottom = Float32(10)
    var top = Float32(-1)
    for mesh in model.meshes:
        for v in range(mesh.vertex_count()):
            var y = mesh.positions[v * 3 + 1]
            bottom = min(bottom, y)
            top = max(top, y)
            var total = Float32(0)
            for j in range(4):
                var k = v * 4 + j
                var joint = Int(mesh.joints[k])
                if mesh.weights[k] == 0 and joint != 0:
                    raise Error("Nonzero joint in an unused influence slot")
                if joint >= BONES or not isfinite(mesh.weights[k]) or mesh.weights[k] < 0:
                    raise Error("Invalid influence")
                if mesh.weights[k] > 0:
                    used[joint] = True
                total += mesh.weights[k]
            if abs(total - 1) > 0.0001:
                raise Error("Weight sum")
    for j in range(BONES):
        if not used[j]:
            raise Error("Unused joint " + model.nodes[j].name)
    if abs(bottom) > 0.006 or top > 2.1 or top < 1.7:
        raise Error("Bad envelope")
    for channel in model.animations[0].channels:
        if (
            len(channel.times) != FRAMES + 1
            or abs(channel.times[FRAMES] - Float32(FRAMES) / 24) > 0.0001
        ):
            raise Error("Incomplete animation timeline")
    for frame in range(FRAMES):
        model.sample_clip(0, Float32(frame) / 24)
        var world = model.global_transforms()
        for i in range(BONES):
            var p = world[i].transform_point(Vec3())
            if not isfinite(p.length()) or p.length() > 4:
                raise Error("Broken pose")
    print("Verified", BONES, "weighted joints and", FRAMES, "poses. Bind envelope", bottom, top)


def main() raises:
    var a = argv()
    if len(a) != 2 and len(a) != 3:
        raise Error("Usage: bake_rig OUTPUT.glb [--unfitted|FIT.txt]")
    var tex = decode_png(read_bytes("examples/films/where_dawn_lands/traveler.png"), 4096)
    if tex.width != 2560 or tex.height != 1080:
        raise Error("Missing traveler atlas")
    var model = NativeModel()
    var rest = skeleton(model)
    core(model, rest)
    costume(model, rest)
    cloak(model)
    portrait(model, tex)
    if len(a) == 2:
        adjust_shape(model, calibration())
    elif String(a[2]) != "--unfitted":
        adjust_shape(model, calibration(String(a[2])))
    finish(model)
    animate(model)
    if not write_native_glb(String(a[1]), model):
        raise Error("Cannot write rig")
    var decoded = load_native_glb(String(a[1]))
    verify(decoded)
