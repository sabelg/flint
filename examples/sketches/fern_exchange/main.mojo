"""The Fern Exchange, a playable conservatory in Flint."""
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_emissive, mat_glass, mat_pbr
from flint.sketch import Stage3D
from flint.platform.os import env_value
from city_route import ROOM_COUNT, room_center
from passages import finish_district, outer_foundries, platform_end, street_frontage, threshold
from bazaar_arcade import copper_bazaar, lantern_arcade
from hydraulics import condensate_works, spillway
from wheel_junction import wheel_garden, violet_junction
from craft import arcade, planter, quad
from district import envelope
from exchange_hall import ART, market, promenade
from botany import garden
from line_inspector import inspection_trolley
from machines import keeper, keeper_hardware, keeper_labels, surveyor_limbs, visitor

def main() raises:
    var stage=Stage3D("The Fern Exchange",width=1280,height=800,mood="overcast_studio")
    stage.set_background(Vec3(.19,.22,.21))
    stage.sun(azimuth_deg=157,elevation_deg=36,color=Vec3(1,.90,.72),intensity=2.72)
    if not stage.set_environment_map(ART+"glasshouse.hdr"):
        raise Error("Could not load glasshouse skylight")
    stage.set_environment_intensity(.60)
    stage.set_exposure(1.37)
    _=stage.tweak_number("lighting.exposure",1,.4,2,.01)
    _=stage.tweak_number("lighting.sun_strength",1,.08,1.6,.01)
    var floor=MeshBuilder()
    quad(floor,Vec3(-9,0,8),Vec3(9,0,8),Vec3(9,0,-9),Vec3(-9,0,-9),0xffffffff)
    var stone=mat_pbr(Vec3(1,1,1),roughness=.92,albedo_tex=stage.load_texture(ART+"slate.jpg"),
        normal_tex=stage.load_texture(ART+"slate-normal.jpg","normal"),orm_tex=stage.load_texture(ART+"slate-orm.jpg","orm"))
    var fern_first=stage.add(floor^.finish(),stone,name="Slate walk")
    var iron=MeshBuilder()
    var timber=MeshBuilder()
    var lamps=MeshBuilder()
    var glass=MeshBuilder(double_sided=True)
    var windows=MeshBuilder(double_sided=True)
    envelope(iron,windows,glass)
    market(stage,iron,timber,lamps)
    promenade(stage,iron,timber,lamps)
    _=stage.spot_light(Vec3(3.3,7.9,-7.6),Vec3(.1,.22,-1.24),Vec3(1,.89,.73),148,20,16,36)
    _=stage.point_light(Vec3(-6.95,1.52,-1.15),Vec3(.47,.82,1),9,3.6)
    _=stage.point_light(Vec3(2.4,3.51,-.95),Vec3(.75,.85,1),8,7)
    _=stage.point_light(Vec3(0,3.6,-10.25),Vec3(1,.89,.68),36,8)
    for side in range(2):
        _=stage.point_light(Vec3(Float32(2*side-1)*6.35,2.64,-4.39),Vec3(1,.72,.42),24,5.8)
    for side in range(2):
        var s=Float32(2*side-1)
        arcade(iron,glass,s*5.20)
        planter(iron,s*5.27,-6.05)
    var wear=stage.load_texture(ART+"iron-wear.jpg")
    var tooling=stage.load_texture(ART+"iron-normal.jpg","normal")
    var patina=mat_pbr(Vec3(.83,.84,.80),roughness=.44,metallic=.49,albedo_tex=wear,normal_tex=tooling)
    var variant=env_value("FLINT_FERN_PATINA_DIR")
    if variant.byte_length():
        var albedo=stage.load_texture(variant+"/albedo.png")
        var orm=stage.load_texture(variant+"/orm.png","orm")
        if albedo<0 or orm<0: raise Error("Cannot load the Fern Exchange patina variant")
        patina=mat_pbr(Vec3(.83,.84,.80),roughness=1,metallic=1,albedo_tex=albedo,normal_tex=tooling,orm_tex=orm)
    _=stage.add(iron^.finish(),patina,name="Bronze and patinated iron")
    _=stage.add(timber^.finish(),mat_pbr(Vec3(.91,.87,.81),roughness=.62,albedo_tex=stage.load_texture(ART+"joinery-grain.jpg")),name="Oiled walnut joinery")
    _=stage.add(glass^.finish(),mat_glass(Vec3(.63,.77,.73),roughness=.14,opacity=.08),cast_shadows=False,name="Cylinder glass")
    var glazing=mat_pbr(Vec3(.77,.81,.78),roughness=.34,albedo_tex=stage.load_texture(ART+"rolled-glass.jpg"))
    glazing.asset.emissive=Vec3(.61,.64,.61)
    _=stage.add(windows^.finish(),glazing,cast_shadows=False,name="Daylight through rolled glass")
    _=stage.add(lamps^.finish(),mat_emissive(Vec3(1,.80,.51),2.9),name="Opaline lamps")
    garden(stage)
    var body=MeshBuilder()
    var eyes=MeshBuilder()
    var sprout=MeshBuilder(double_sided=True)
    keeper(body,eyes,sprout)
    var pos=Vec3(.25,0,-1.85)
    var size=Vec3(.87,.87,.87)
    _=stage.add(body^.finish(),mat_pbr(Vec3(1,.97,.93),roughness=.44,metallic=.24,albedo_tex=wear,normal_tex=tooling),pos=pos,scale=size,name="Keeper chassis")
    _=stage.add(eyes^.finish(),mat_emissive(Vec3(.62,.91,.86),1.42),pos=pos,scale=size,name="Keeper optics")
    _=stage.add(sprout^.finish(),mat_pbr(Vec3(.86,1,.75)),pos=pos,scale=size,name="Keeper seedling")
    var fittings=MeshBuilder()
    var plates=MeshBuilder(double_sided=True)
    keeper_hardware(fittings)
    keeper_labels(plates)
    _=stage.add(fittings^.finish(),mat_pbr(Vec3(.93,.92,.89),roughness=.32,metallic=.70,albedo_tex=wear,normal_tex=tooling),pos=pos,scale=size,name="Keeper pump and driveline")
    var marks=mat_pbr(Vec3(1,1,1),roughness=.46,metallic=.17,albedo_tex=stage.load_texture(ART+"keeper-instruments.png"))
    _=stage.add(plates^.finish(),marks,pos=pos,scale=size,name="Keeper instruments")
    var first=finish_district(stage,fern_first,"Fern Exchange")
    var names: List[String]=["Fern Exchange","Copper Bazaar","Condensate Works","Spillway","Wheel Garden","Lantern Arcade","Violet Junction"]
    for room in range(1,ROOM_COUNT):
        var cz=room_center(room)
        street_frontage(stage,room,cz)
        threshold(stage,room)
        if room==1: copper_bazaar(stage,cz)
        elif room==2: condensate_works(stage,cz)
        elif room==3: spillway(stage,cz)
        elif room==4: wheel_garden(stage,cz)
        elif room==5: lantern_arcade(stage,cz)
        else:
            violet_junction(stage,cz)
            platform_end(stage)
        first=finish_district(stage,first,names[room])
    outer_foundries(stage)
    inspection_trolley(stage)
    var courier=MeshBuilder()
    visitor(courier)
    var worker=mat_pbr(Vec3(.96,.94,.90),roughness=.65,metallic=.12)
    var start=Vec3(-.80,0,2.50)
    _=stage.add(courier^.finish(),worker,pos=start,name="Surveyor")
    surveyor_limbs(stage,worker,start)
    stage.set_camera(Vec3(-6.29,8.31,10.70),Vec3(-.52,.35,-1.77),fov_deg=43)
    stage.run()
