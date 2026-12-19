"""The Last Negative, a photographic encounter in a salt-pan conservatory."""
from flint.core.math import Vec3
from flint.sketch import Stage3D

comptime ROOT = "examples/sketches/last_negative/assets/"

def model(mut stage: Stage3D, path: String, label: String, p: Vec3) raises:
    var item = stage.load_model(String(ROOT) + path + ".glb")
    if item < 0:
        raise Error("Could not load " + path)
    _ = stage.set_name(item, label)
    stage.set_pos(item, p)

def main() raises:
    var stage = Stage3D("The Last Negative", width=1152, height=720, mood="overcast_studio")
    stage.set_background(Vec3(.36,.46,.48))
    if not stage.set_environment_map(String(ROOT) + "light/skylight.hdr"):
        raise Error("Could not load conservatory lighting")
    stage.set_exposure(1.7)
    stage.set_environment_intensity(1.28)
    # The salt floor bounces soft light under the brim; the broken glazing
    # catches the coat edge from behind.
    _ = stage.spot_light(Vec3(-.45,3.05,2.6), Vec3(-2.96,1.72,1.06), Vec3(1,.94,.84), intensity=32, radius=5, inner_deg=24, outer_deg=42)
    _ = stage.spot_light(Vec3(-4.1,2.65,-.25), Vec3(-3,1.62,1), Vec3(.61,.79,1), intensity=19, radius=4, inner_deg=23, outer_deg=42)
    _ = stage.point_light(Vec3(-3,4,4.3), Vec3(1,.83,.63), intensity=22, radius=9)
    _ = stage.point_light(Vec3(3,5.5,3.6), Vec3(.69,.85,1), intensity=44, radius=10)
    stage.sun(azimuth_deg=-35, elevation_deg=31, color=Vec3(1,.83,.65), intensity=2.3)
    model(stage, "atrium/atrium", "Salt glasshouse", Vec3())
    model(stage, "cast/hero", "Ione", Vec3(-3,0,1))
    model(stage, "cast/creature", "Vellum", Vec3(2,0,-1))
    model(stage, "cast/left-wing", "Near pinion", Vec3(2.08,3.31,-.63))
    model(stage, "cast/right-wing", "Far pinion", Vec3(2.08,3.31,-1.37))
    stage.set_camera(Vec3(-1.38,1.86,2.23),Vec3(-2.63,1.61,.72),fov_deg=43)
    stage.run()
