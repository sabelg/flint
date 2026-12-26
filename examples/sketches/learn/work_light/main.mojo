"""A reference bench for reflection roughness, cloth sheen and work-light shadows."""
from flint.core.math import Vec3
from flint.procedural.shapes import box, sphere
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D


def main() raises:
    var stage = Stage3D("Material workbench", mood="overcast_studio")
    stage.set_background(Vec3(.04, .045, .055))
    stage.set_camera(Vec3(0, 2.8, 6.2), Vec3(0, .48, 0), 36)
    if not stage.set_environment_map("examples/sketches/learn/work_light/workshop.hdr"):
        raise Error("Missing HDR workshop panorama")
    stage.set_environment_intensity(.65)
    stage.sun(0, 60, Vec3(1, 1, 1), 0)
    _ = stage.spot_light(Vec3(-2.9, 3.6, 2.7), Vec3(0, .25, 0), Vec3(1, .91, .78), 70, 10, 25, 42)
    var ground = mat_pbr(Vec3(.32, .35, .39), roughness=.78)
    _ = stage.add(box(6, .2, 3.7, bevel=.05), ground, Vec3(0, -.1, 0), name="Bench")
    var polished = mat_pbr(Vec3(.82, .84, .9), roughness=.08, metallic=1)
    var brushed = mat_pbr(Vec3(.82, .84, .9), roughness=.74, metallic=1)
    var velvet = mat_pbr(Vec3(.28, .04, .024), roughness=.8)
    velvet.asset.specular_factor = .24
    velvet.asset.sheen_color = Vec3(.65, .22, .12)
    velvet.asset.sheen_roughness = .58
    _ = stage.add(sphere(.61, 48), polished, Vec3(-1.47, .61, -.12), name="Polished steel")
    _ = stage.add(sphere(.61, 48), brushed, Vec3(0, .61, -.12), name="Brushed steel")
    _ = stage.add(sphere(.61, 48), velvet, Vec3(1.47, .61, -.12), name="Velvet")
    stage.run()
