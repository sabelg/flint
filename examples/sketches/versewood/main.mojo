"""Versewood. A playable field journal in a Blender-authored birch grove."""
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D, StageMaterial
from grove import fox_pivot, ground, site_x, site_z

comptime ASSETS = "examples/sketches/versewood/assets/"
comptime WOODLAND = "examples/sketches/versewood/assets/woodland/"


def pigment(light: Float32) -> StageMaterial:
    var mat = mat_pbr(Vec3(1, 1, 1), roughness=0.93)
    mat.asset.emissive = Vec3(light, light, light)
    return mat^


def place(mut stage: Stage3D, path: String, name: String, pos: Vec3, light: Float32) raises -> Int:
    var handle = stage.load_model(path + ".glb")
    if handle < 0:
        raise Error("Unable to load Versewood asset " + path)
    _ = stage.set_name(handle, name)
    if light >= 0:
        _ = stage.set_material(handle, pigment(light))
    stage.set_pos(handle, pos)
    return handle


def scenery(mut stage: Stage3D) raises:
    # The ground keeps its packed UV print. Other sheets carry their pigments
    # on the vertices and take a little bounced light under the birch canopy.
    _ = place(stage, WOODLAND + "ground", "Printed meadow", Vec3(), -1)
    _ = place(stage, WOODLAND + "horizons", "Folded hill country", Vec3(), 0.99)
    _ = place(stage, WOODLAND + "birches", "Winter-white bark", Vec3(), 0.74)
    _ = place(stage, WOODLAND + "canopy", "Birch crowns", Vec3(), 0.82)
    _ = place(stage, WOODLAND + "understory", "Fern and silver grass", Vec3(), 0.64)
    _ = place(stage, WOODLAND + "erratics", "Lichen and windfall", Vec3(), 0.70)
    _ = place(stage, WOODLAND + "pool", "Kingfisher pool", Vec3(), 0.92)
    _ = place(stage, WOODLAND + "shore", "Pool margin", Vec3(), 0.71)
    var stalks: List[Vec3] = [
        Vec3(-2.8, 0, 5.5), Vec3(-5.6, 0, 2.7), Vec3(-3.0, 0, 0.2),
        Vec3(1.0, 0, -4.2), Vec3(5.5, 0, -2.6), Vec3(8.8, 0, 3),
    ]
    for i in range(len(stalks)):
        var p = stalks[i]
        var cluster = place(stage, ASSETS + "foxgloves", "Foxglove stand", Vec3(p.x, ground(p.x, p.z) - 0.06, p.z), 0.47)
        stage.set_rot(cluster, Vec3(0, Float32(i) * 103, 0))


def grove(mut stage: Stage3D, i: Int) raises:
    var index = String(i)
    var suffix = "-" + index
    var x = site_x(i)
    var z = site_z(i)
    var p = Vec3(x, ground(x, z), z)
    _ = place(stage, WOODLAND + "cairn" + suffix, "Word cairn " + index, p, 0.69)
    _ = place(stage, WOODLAND + "seed" + suffix, "Word seed " + index, p + Vec3(0, 1.16, 0), 1.65)
    _ = place(stage, WOODLAND + "flowers" + suffix, "Wildflowers " + index, p - Vec3(0, 4, 0), 0.80)
    _ = place(stage, WOODLAND + "moths" + suffix, "Moths " + index, p - Vec3(0, 4, 0), 1.05)
    _ = place(stage, WOODLAND + "halo" + suffix, "Pollen " + index, p - Vec3(0, 4, 0), 1.45)


def main() raises:
    var stage = Stage3D("Versewood", mood="stylized_meadow")
    stage.set_exposure(1.75)
    stage.set_environment_intensity(1.5)
    scenery(stage)
    for i in range(3):
        grove(stage, i)
    var spawn = Vec3(0, ground(0, 7.2), 7.2)
    for i in range(6):
        var index = String(i)
        _ = place(stage, ASSETS + "fox-" + index, "Grove fox " + index, spawn + fox_pivot(i), 0.40)
    _ = place(stage, WOODLAND + "shadow", "Fox shadow", spawn + Vec3(0, 0.055, 0), 0.69)
    stage.sun(azimuth_deg=32, elevation_deg=48, color=Vec3(1, 0.92, 0.78), intensity=2.1)
    stage.set_camera(Vec3(0, 9, 17), Vec3(0, 0, 2), fov_deg=46)
    stage.run()
