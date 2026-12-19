"""One Blender prop, one sun and a browser inspection control."""
from flint.core.math import Vec3
from flint.sketch import Stage3D

def main() raises:
    var stage=Stage3D("Winch study")
    var prop=stage.load_model("examples/sketches/learn/first_prop/prop.glb")
    if prop<0: raise Error("Could not load prop.glb")
    _=stage.set_name(prop,"Workshop prop")
    stage.sun(azimuth_deg=35,elevation_deg=38,color=Vec3(1,.90,.73),intensity=2.8)
    stage.set_background(Vec3(.15,.21,.22))
    stage.set_camera(Vec3(2.3,1.6,-3.2),Vec3(0,.45,0),36)
    stage.run()
