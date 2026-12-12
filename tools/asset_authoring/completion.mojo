"""Offline native completion kernels for already registered UV observations."""
from std.sys import argv
from flint.assets.glb_native import load_native_glb
from flint.ml.miku import inpaint_uv_atlas_3d
from flint.ml.adaptive_fill import complete_adaptive_color
from flint.ml.selective_fill import complete_selective
from flint.ml.surface_fill import complete_surface_color
from flint.ml.region_fill import complete_region_atlas
from flint.platform.os import read_bytes, write_bytes


def correct_color(folder: String, count: Int) raises:
    var base = read_bytes(folder + "provider.rgba")
    var native = read_bytes(folder + "native.rgba")
    var weights = read_bytes(folder + "weights.u8")
    if (
        len(base) != 4 * count
        or len(native) != len(base)
        or len(weights) != count
    ):
        raise Error("Invalid color correction atlas dimensions")
    for i in range(count):
        var weight = Int(weights[i])
        if weight:
            for c in range(3):
                var k = 4 * i + c
                base[k] = UInt8(
                    (
                        Int(base[k]) * (255 - weight)
                        + Int(native[k]) * weight
                        + 127
                    )
                    // 255
                )
    if not write_bytes(folder + "corrected.rgba", base):
        raise Error("Could not write color correction")


def main() raises:
    var a = argv()
    var folder = String(a[2]) + "/"
    var size = Int(String(a[3]))
    if String(a[1]) == "correct-color":
        correct_color(folder, size * size)
        return
    var known = read_bytes(folder + "observed.u8")
    var labels = read_bytes(folder + "regions.u8")
    var xyz = read_bytes(folder + "xyz.u8")
    var rgba = read_bytes(folder + "input.rgba")
    if (
        len(known) != size * size
        or len(rgba) != size * size * 4
        or len(labels) != len(known)
    ):
        raise Error("Invalid atlas dimensions")
    if String(a[1]) == "baseline" or String(a[1]) == "material-diffusion":
        var model = load_native_glb(String(a[4]))
        if len(model.meshes) != 1:
            raise Error("Expected one static primitive")
        ref mesh = model.meshes[0]
        for i in range(len(mesh.texcoords)):
            var value = (mesh.texcoords[i] * Float32(size) - 0.5) / Float32(
                size - 1
            )
            mesh.texcoords[i] = 1 - value if i % 2 else value
        var mask = known.copy()
        if String(a[1]) == "material-diffusion":
            # No finish can seed another. Preserve the common vertex graph and
            # UV convention of the standalone baseline.
            var present = List[Bool](length=256, fill=False)
            for i in range(len(known)):
                if known[i]:
                    present[Int(labels[i])] = True
            var original = rgba.copy()
            for label in range(1, 256):
                if not present[label]:
                    continue
                var seeds = List[UInt8](length=len(known), fill=0)
                for i in range(len(known)):
                    if Int(labels[i]) == label:
                        seeds[i] = known[i]
                var candidate = original.copy()
                _ = inpaint_uv_atlas_3d(mesh, candidate, seeds, size)
                for i in range(len(known)):
                    if Int(labels[i]) == label and seeds[i] and not known[i]:
                        mask[i] = 128
                        for c in range(3):
                            rgba[4 * i + c] = candidate[4 * i + c]
        else:
            _ = inpaint_uv_atlas_3d(mesh, rgba, mask, size)
        for i in range(len(mask)):
            mask[i] = UInt8(
                255 if known[i] else (128 if mask[i] and labels[i] else 0)
            )
        if not write_bytes(folder + "status.u8", mask):
            raise Error("Could not write baseline coverage")
    elif String(a[1]) == "selective" or String(a[1]) == "selective-mr":
        var normals = read_bytes(folder + "normals.u8")
        var choices = List[UInt8]()
        var mr = String(a[1]) == "selective-mr"
        var repeat = List[UInt8]()
        var mask = complete_selective(
            rgba, known, labels, xyz, normals, choices, mr, repeat
        )
        if not mr and not write_bytes(folder + "periods.u8", repeat):
            raise Error("Could not write material repeat measurements")
        if not write_bytes(
            folder + ("choices-mr.u8" if mr else "choices-rgb.u8"), choices
        ) or not write_bytes(folder + "status.u8", mask):
            raise Error("Could not write selective coverage")
    elif String(a[1]) == "adaptive":
        var normals = read_bytes(folder + "normals.u8")
        var choices = List[UInt8]()
        var mask = complete_adaptive_color(
            rgba, known, labels, xyz, normals, choices
        )
        if not write_bytes(folder + "choices.u8", choices) or not write_bytes(
            folder + "status.u8", mask
        ):
            raise Error("Could not write adaptive selection")
    elif String(a[1]) == "surface":
        var normals = read_bytes(folder + "normals.u8")
        var mask = complete_surface_color(rgba, known, labels, xyz, normals)
        if not write_bytes(folder + "status.u8", mask):
            raise Error("Could not write surface coverage")
    else:
        var mask = complete_region_atlas(rgba, known, labels, xyz)
        if not write_bytes(folder + "status.u8", mask):
            raise Error("Could not write region coverage")
    if not write_bytes(folder + "output.rgba", rgba):
        raise Error("Could not write completed atlas")
