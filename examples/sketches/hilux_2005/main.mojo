"""A UK-launch double cab on an instrumented rolling road."""
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D
from bay_finishes import Finishes
from bay_services import add_services
from body import add_body
from chassis import add_chassis
from powerplant import add_powerplant


def main() raises:
    var stage = Stage3D("Hilux 2005", width=1280, height=800, mood="void_gallery")
    stage.set_camera(Vec3(-5.0,2.8,6.1), Vec3(0,0.86,-0.18), fov_deg=33)
    stage.set_background(Vec3(0.063,0.075,0.080))
    if not stage.set_environment_map("examples/sketches/learn/work_light/workshop.hdr"):
        raise Error("Missing HDR workshop panorama")
    stage.set_environment_intensity(1.26)
    stage.set_exposure(1.32)
    var shop = stage.group("Workshop")
    _ = stage.add(box(700,0.08,700), mat_pbr(Vec3(0.115,0.128,0.132),roughness=0.85),
                  pos=Vec3(0,-0.047,0),parent=shop,name="Floor")
    add_chassis(stage)
    var finishes = Finishes(stage)
    add_powerplant(stage,finishes)
    add_body(stage)
    add_services(stage,finishes)
    stage.sun(azimuth_deg=-42,elevation_deg=58,color=Vec3(1,0.94,0.85),intensity=2.5)
    _ = stage.point_light(Vec3(-3.8,4.4,4), Vec3(0.84,0.93,1.0),intensity=13,radius=11)
    _ = stage.point_light(Vec3(2.6,4.7,-3), Vec3(1.0,0.91,0.78),intensity=15,radius=11)
    # The engine-bay controls switch on this lamp after opening the bonnet.
    _ = stage.spot_light(Vec3(-.82, 1.98, 1.9), Vec3(0, .99, 1.46), Vec3(1, .94, .83),
                         intensity=0, radius=3, inner_deg=27, outer_deg=55)
    stage.run()
