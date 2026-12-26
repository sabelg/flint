"""A 65-degree V12 powertrain on its showroom stand."""
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D
from accessories import add_accessories
from bodywork import add_bodywork
from mechanism import add_mechanism
from parts import Assembly, put


def main():
    var stage = Stage3D("Flint V12", width=1280, height=800, mood="void_gallery")
    stage.set_camera(Vec3(-5.6,4.50,6.6), Vec3(0,1.65,0), fov_deg=32)
    stage.set_background(Vec3(0.016,0.017,0.020))
    stage.set_environment_intensity(0.90)
    add_mechanism(stage)
    var parts = Assembly(stage)
    add_bodywork(stage,parts)
    add_accessories(stage,parts)
    put(stage,parts,box(950,0.12,950),mat_pbr(Vec3(0.033,0.034,0.037),roughness=0.79),
        "stand",0,Vec3(0,-0.08,0))
    stage.sun(azimuth_deg=-36, elevation_deg=58, color=Vec3(1,0.92,0.85), intensity=2.0)
    _ = stage.point_light(Vec3(-3.7,5.1,3.3),Vec3(0.89,0.93,1),intensity=9,radius=11)
    _ = stage.point_light(Vec3(1.2,5.4,-3.2),Vec3(0.70,0.80,1),intensity=12,radius=10)
    stage.run()
