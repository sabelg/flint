from flint.core.math import Vec3
from flint.sketch import Stage3D


def place(mut stage: Stage3D, asset: String, label: String, at: Vec3 = Vec3()) raises:
    var model = stage.load_model("examples/sketches/switchyard/assets/" + asset + ".glb")
    if model < 0:
        raise Error("Unable to load " + asset)
    _ = stage.set_name(model, label)
    stage.set_pos(model, at)


def main() raises:
    var stage=Stage3D("Switchyard",width=1040,height=650,mood="overcast_studio")
    stage.set_background(Vec3(.51,.64,.67))
    stage.set_environment_intensity(2.40)
    stage.set_exposure(2.2)
    stage.sun(azimuth_deg=-48,elevation_deg=40,intensity=4.4)
    place(stage, "yard-ground", "Concrete apron")
    place(stage, "terminal", "Freight terminal")
    place(stage, "crane-and-yard", "Gantry, railway and loading bays")
    place(stage, "depot-trim", "Freight house fittings")
    var lift = Vec3(-6.4, .07, 4.8)
    place(stage, "electric-forklift", "Yard forklift", lift)
    place(stage, "fork-carriage", "Fork carriage", lift)
    place(stage, "foreman", "Yard worker", Vec3(-3.6, .08, 5.8))
    place(stage, "left-sleeve", "Left sleeve", Vec3(-3.798, 1.314, 5.782))
    place(stage, "right-sleeve", "Right sleeve", Vec3(-3.402, 1.314, 5.782))
    place(stage, "left-boot", "Left boot", Vec3(-3.709, .821, 5.782))
    place(stage, "right-boot", "Right boot", Vec3(-3.491, .821, 5.782))
    place(stage, "seated-operator", "Seated operator", Vec3(0, -3, 0))
    place(stage, "ceramic-order", "Cargo", Vec3(-5.4, .09, 3.45))
    place(stage, "cable-order", "Cargo", Vec3(0, .09, 3.45))
    place(stage, "parts-order", "Cargo", Vec3(5.4, .09, 3.45))
    stage.set_camera(Vec3(0,16,21),Vec3(0,.7,0),fov_deg=48)
    stage.run()
