"""Matched Blender asset, camera and lighting input for the browser benchmark."""
from flint.core.math import Vec3
from flint.sketch import Stage3D

def main() raises:
    var scene = Stage3D("Belfry renderer comparison")
    if scene.load_model("examples/sketches/maroon_glade/crossing/belfry.glb") < 0:
        raise Error("Missing belfry model")
    scene.sun(0,45,Vec3(1,1,1),1)
    scene.set_environment_intensity(0)
    scene.set_exposure(1)
    scene.set_background(Vec3(.07,.08,.09))
    scene.set_camera(Vec3(0,2.8,6),Vec3(0,1.3,0),45)
    scene.run()
