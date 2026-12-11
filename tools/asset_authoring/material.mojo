"""Transfer calibrated foreground material observations onto an existing GLB atlas."""
from std.math import floor
from std.sys import argv
from flint.assets.glb_native import load_native_glb
from flint.core.math import Vec3
from flint.ml.miku import ViewCamera, build_view_sampling_plan
from flint.platform.os import read_bytes, write_bytes


def main() raises:
    var a = argv()
    var model = load_native_glb(String(a[1]))
    if len(model.meshes) != 1:
        raise Error("Material projection requires one static prop primitive")
    ref mesh = model.meshes[0]
    var dir = String(a[2]) + "/"
    var side = Int(String(a[3]))
    var atlas = Int(String(a[4]))
    var width = Float32(Float64(String(a[5])))
    var cam = ViewCamera(
        Float32(Float64(String(a[6]))),
        Float32(Float64(String(a[7]))),
        2 / width,
        side,
        side,
    )
    var center = Vec3(
        Float32(Float64(String(a[8]))),
        Float32(Float64(String(a[9]))),
        Float32(Float64(String(a[10]))),
    )
    var distance = Float32(Float64(String(a[11])))
    var tolerance = Float32(Float64(String(a[12])))
    var detail_only = String(a[13]) == "detail"
    for i in range(mesh.vertex_count()):
        mesh.positions[i * 3] -= center.x
        mesh.positions[i * 3 + 1] -= center.y
        mesh.positions[i * 3 + 2] -= center.z
        # Convert glTF top-origin texel centres to the sampling plan's UV convention.
        for axis in range(2):
            var uv = (
                mesh.texcoords[i * 2 + axis] * Float32(atlas) - 0.5
            ) / Float32(atlas - 1)
            mesh.texcoords[i * 2 + axis] = uv if axis == 0 else 1 - uv
    var plan = build_view_sampling_plan(
        mesh,
        cam,
        atlas,
        cos_power=1,
        capture_masks=True,
        depth_tolerance=2 * width / Float32(side),
    )
    var observation = read_bytes(dir + "reference.rgba")
    var depth = read_bytes(dir + "depth.u16")
    var reference_orm = read_bytes(dir + "reference-orm.rgba")
    var color = read_bytes(dir + "base.rgba")
    var orm = read_bytes(dir + "orm.rgba")
    if (
        len(observation) != side * side * 4
        or len(color) != atlas * atlas * 4
        or len(orm) != len(color)
    ):
        raise Error("Invalid material image dimensions")
    if (len(depth) and len(depth) != side * side * 2) or (
        len(reference_orm) and len(reference_orm) != len(observation)
    ):
        raise Error("Invalid depth or material observation dimensions")
    var silhouette = List[UInt8](length=side * side, fill=0)
    for i in range(len(silhouette)):
        if plan.camera_depth[i] > -1.0e8:
            silhouette[i] = 255
    var locked = List[UInt8](length=atlas * atlas, fill=0)
    var rejected = 0
    var kept = 0
    for i in range(len(plan.texel_indices)):
        if plan.confidence[i] < 0.45:
            continue
        var x = Int(floor(plan.view_u[i] + 0.5))
        var y = Int(floor(plan.view_v[i] + 0.5))
        var pixel = y * side + x
        if observation[pixel * 4 + 3] < 192:
            continue
        if len(depth):
            var mm = Int(depth[pixel * 2]) + Int(depth[pixel * 2 + 1]) * 256
            if (
                mm == 0
                or abs(
                    distance - Float32(mm) * 0.001 - plan.camera_depth[pixel]
                )
                > tolerance
            ):
                rejected += 1
                continue
        var texel = plan.texel_indices[i]
        locked[texel] = 255
        kept += 1
        for c in range(3):
            if detail_only:
                var delta = Int(observation[pixel * 4]) - 128
                color[texel * 4 + c] = UInt8(
                    min(255, max(0, Int(color[texel * 4 + c]) + delta))
                )
            else:
                color[texel * 4 + c] = observation[pixel * 4 + c]
            if len(reference_orm):
                orm[texel * 4 + c] = reference_orm[pixel * 4 + c]
    # Pad only empty UV space adjacent to a restored texel. Never spread onto unseen geometry.
    var padded = 0
    for y in range(atlas):
        for x in range(atlas):
            var pixel = y * atlas + x
            if plan.surface_mask[pixel]:
                continue
            for ny in range(max(0, y - 1), min(atlas, y + 2)):
                var found = False
                for nx in range(max(0, x - 1), min(atlas, x + 2)):
                    var src = ny * atlas + nx
                    if locked[src]:
                        for c in range(3):
                            color[pixel * 4 + c] = color[src * 4 + c]
                            if len(reference_orm):
                                orm[pixel * 4 + c] = orm[src * 4 + c]
                        padded += 1
                        found = True
                        break
                if found:
                    break
    if not write_bytes(dir + "silhouette.u8", silhouette) or not write_bytes(
        dir + "locked.u8", locked
    ):
        raise Error("Could not write material review masks")
    if not write_bytes(dir + "base.rgba", color) or not write_bytes(
        dir + "orm.rgba", orm
    ):
        raise Error("Could not write material atlases")
    print(kept, rejected, padded)
