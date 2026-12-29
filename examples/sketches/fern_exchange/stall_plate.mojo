"""The Fern Exchange seed counter, with all movable merchandise removed."""
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D
from flint.platform.os import env_value
from craft import BRASS, IRON, OXIDE, block, quad, arch, rod
from exchange_hall import ART, pillar, scroll

def main() raises:
    var stage = Stage3D("Fern Exchange · Seed Counter", width=1080, height=760, mood="overcast_studio")
    stage.set_background(Vec3(.17,.21,.19))
    stage.sun(azimuth_deg=24, elevation_deg=49, color=Vec3(1,.88,.68), intensity=2)
    _ = stage.set_environment_map(ART+"glasshouse.hdr")
    stage.set_environment_intensity(.66)
    var floor = MeshBuilder(double_sided=True)
    quad(floor,Vec3(-6,0,5),Vec3(6,0,5),Vec3(6,0,-5),Vec3(-6,0,-5),0xffffffff)
    _ = stage.add(floor^.finish(),mat_pbr(Vec3(.7,.73,.69),roughness=.46,albedo_tex=stage.load_texture(ART+"slate.jpg")),name="Flagstones")
    var shelves = MeshBuilder(double_sided=True)
    quad(shelves,Vec3(-3.5,0,-1.65),Vec3(3.5,0,-1.65),Vec3(3.5,3.95,-1.65),Vec3(-3.5,3.95,-1.65),0xffffffff)
    _ = stage.add(shelves^.finish(),mat_pbr(Vec3(1,1,1),roughness=.86,albedo_tex=stage.load_texture(ART+"seed-merchant.jpg")),name="Merchant shelves")
    var wood = MeshBuilder()
    block(wood,0,.97,0,3.8,.12,1.35,0xffba9e7f)
    for side in [-1,1]:
        block(wood,Float32(side)*1.185,.48,0,1.21,.88,1.17,0xff876a59)
    for side in [-1,1]:
        block(wood,Float32(side)*1.185,.48,.60,.98,.61,.06,0xffa38767)
    _ = stage.add(wood^.finish(),mat_pbr(Vec3(.97,.94,.86),roughness=.55,albedo_tex=stage.load_texture(ART+"joinery-grain.jpg")),name="Walnut counter")
    var shelf = MeshBuilder()
    block(shelf,0,1.935,-1.16,3.64,.13,.82,0xffad8c6a)
    _ = stage.add(shelf^.finish(),mat_pbr(Vec3(.96,.91,.84),roughness=.52,albedo_tex=stage.load_texture(ART+"joinery-grain.jpg")),name="Upper shelf")
    var iron = MeshBuilder()
    for side in range(2):
        var sx=Float32(2*side-1)*1.48
        rod(iron,Vec3(sx,1.54,-1.58),Vec3(sx,1.87,-.83),.031,BRASS)
        rod(iron,Vec3(sx,1.53,-1.58),Vec3(sx,1.87,-1.58),.035,IRON)
    for side in range(2):
        var s=Float32(2*side-1)
        pillar(iron,s*2.08,-.61,2.9)
        scroll(iron,s*2.06,2.78,-.61,.38,-s)
    arch(iron,0,2.88,-.61,2.08,.83,.072,IRON)
    arch(iron,0,2.88,-.61,2.00,.74,.027,BRASS)
    for side in [-1,1]:
        var x=Float32(side)*.88
        block(iron,x,.49,.65,.025,.76,.018,OXIDE)
    rod(iron,Vec3(-1.87,.93,.66),Vec3(1.87,.93,.66),.021,BRASS)
    _ = stage.add(iron^.finish(),mat_pbr(Vec3(.91,.86,.74),metallic=.54,roughness=.42),name="Market ironwork")
    var cloud=env_value("FLINT_STALL_SPZ")
    if cloud.byte_length()==0: cloud="examples/art_gallery/fern-stall/assets/canopy.spz"
    if stage.load_splats(cloud, max_sh_degree=0, name="Conservatory canopy")<0:
        raise Error("Could not import the canopy SPZ: "+cloud)
    stage.set_camera(Vec3(.52,2.12,3.63),Vec3(0,1.28,-.17),fov_deg=44)
    stage.run()
