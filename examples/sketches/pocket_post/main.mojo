from flint.core.math import Vec3
from flint.sketch import Stage3D


def place(mut stage: Stage3D, asset: String, label: String, at: Vec3 = Vec3()) raises:
    var model = stage.load_model("examples/sketches/pocket_post/assets/" + asset + ".glb")
    if model < 0:
        raise Error("Unable to load " + asset)
    _ = stage.set_name(model, label)
    stage.set_pos(model, at)


def main() raises:
    var stage=Stage3D("Pocket Post",width=1040,height=650,mood="overcast_studio")
    stage.set_background(Vec3(.56,.78,.78))
    stage.set_environment_intensity(2.65)
    stage.set_exposure(2.3)
    stage.sun(azimuth_deg=-48,elevation_deg=50,intensity=4.6)
    place(stage, "shoreline", "Harbour and fishing boats")
    place(stage, "harbour-ground", "Painted streets")
    place(stage, "cottage-shells", "Cottages and market")
    place(stage, "village-trim", "Harbour fittings")
    place(stage, "orchard", "Orchard and flowers")
    place(stage, "letter-boxes", "Cast iron letterboxes")
    place(stage, "postal-van", "Post van", Vec3(0, .07, 6.4))
    place(stage, "airmail", "Delivery envelope", Vec3(-8.98, 2.4, -1))
    for _ in range(24):
        place(stage, "tyre-print", "Tyre print", Vec3(0, -2, 0))
    stage.set_camera(Vec3(0,17,23),Vec3(0,.2,0),fov_deg=47)
    stage.run()
