"""Crown of Salt. A walk through a terraced port at the edge of a salt inland sea."""
from std.math import cos, max, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from occlusion import CavityBaker
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr, mat_emissive
from flint.sketch import Stage3D
from city import TAU, WHITE, DARK, WOOD, STONE, BONE, COPPER, TILE, GOLD, box, face, bridge, cloth, figure, house, lamp, market, palace, pavilion

from harbour import harbour, kilns
from basin import streets
from courtyard import plant_courts, gulls
from lagoon import lagoon, waterfront

comptime ART = "examples/sketches/saltcrown/"

def shade_pair(mut structure:NativeMesh,mut cladding:NativeMesh):
    var bake=CavityBaker()
    bake.add(structure)
    bake.add(cladding)
    bake.build()
    bake.shade(structure,2.8,.53)
    bake.shade(cladding,2.8,.50)

def basin(mut stage:Stage3D) raises:
    var sky=MeshBuilder(double_sided=True)
    for row in range(13):
        var t=Float32(row)/12
        var lat=t*1.62-.045
        for i in range(65):
            var u=Float32(i)/64
            var n=Vec3(cos(lat)*cos(TAU*u),sin(lat),cos(lat)*sin(TAU*u))
            _=sky.add_vertex(n*620,-n,u,1-t)
            var k=row*65+i
            if i and row: sky.add_quad(k-66,k-65,k,k-1)
    var sky_paint=mat_pbr(Vec3(0,0,0),roughness=1,albedo_tex=stage.load_texture(ART+"vesper.jpg"))
    sky_paint.asset.emissive=Vec3(1.6,1.67,1.76)
    _=stage.add(sky^.finish(),sky_paint,cast_shadows=False,name="Vesper sky")
    if stage.load_model(ART+"escarpment.glb")<0: raise Error("Unable to load the far ridgelines")
    lagoon(stage)

def dock(mut m:MeshBuilder,x:Float32,z:Float32,w:Float32,d:Float32):
    box(m,x,3.45,z,w,.55,d,0xff987e69)
    var bays=Int(d/6)
    for i in range(bays):
        var zz=z-d*.5+(Float32(i)+.5)*d/Float32(bays)
        box(m,x,2.98,zz,w+.35,.48,.45,DARK)
        for j in range(2):
            box(m,x+Float32(2*j-1)*(w*.5-.40),-.31,zz,.56,3.7,.56,WOOD)

def flats(mut m:MeshBuilder):
    # Wind pumps, salt stacks and evaporation pans lead the eye into the basin.
    for i in range(44):
        var x=Float32(2*(i%2)-1)*Float32(51+(i*17)%113)
        var z=Float32(-84+(i*47)%245)
        if x > -85 and x < 85 and z < 62 and z > -68: continue
        var w=Float32(3+i%6)
        for j in range(4):
            box(m,x,Float32(j)*.50-.31,z,w-Float32(j)*.70,.50,w-Float32(j)*.70,UInt32(0xffd5c3af)+UInt32(i%4)*0x00020202)
        if i%5==0:
            box(m,x+5,-.31,z,.72,7,.72,WOOD)
            for j in range(4):
                var a=Float32(j)*TAU/4+.61
                var axis=Vec3(cos(a),sin(a),0)
                var perp=Vec3(-sin(a),cos(a),0)
                var p=Vec3(x+5,5.75,z+.48)
                face(m,p,p+axis*3,p+axis*3+perp*.8,p+perp*.15,BONE)
def ward(mut stage:Stage3D,side:Int,atlas:Int,relief:Int,detail:Int,grain:Int) raises:
    var beams=MeshBuilder()
    var homes=MeshBuilder()
    var lights=MeshBuilder()
    var s=Float32(2*side-1)
    for lane in range(4):
        var x=s*Float32(16+lane*18)
        dock(beams,x,0,14,121-Float32(lane%2)*10)
        for row in range(8):
            if lane==0 and row<3: continue
            if (lane+row*3+side)%13==0: continue
            var k=row*13+lane*7+side*17
            var z=Float32(-52+row*15)+Float32(k%5-2)
            house(beams,homes,lights,x+Float32(k%5-2),z,k)
            if row%4==0:
                lamp(beams,lights,x-s*6.4,4,z+3)
    for row in range(4):
        var z=Float32(-57+row*34)
        box(beams,s*45,3.51,z,83,.47,3,WOOD)
    for i in range(5):
        var x=s*Float32(23+i*12)
        box(beams,x,3.45,57,9,.55,7,WOOD)
        for j in range(4):
            var px=x+Float32(j%2)*1.6
            var pz=56+Float32(j//2)*1.7
            box(beams,px,4,pz,1.45,1.25,1.45,WOOD)
            box(beams,px,4.82,pz,1.49,.14,1.49,DARK)
    var name="Eastern wharves" if side else "Western wharves"
    var structure=beams^.finish()
    var cladding=homes^.finish()
    shade_pair(structure,cladding)
    waterfront(stage,structure,mat_pbr(Vec3(.96,.98,1),roughness=.83,albedo_tex=detail,normal_tex=grain),name=name)
    waterfront(stage,cladding,mat_pbr(Vec3(1,.99,.98),roughness=.80,albedo_tex=atlas,normal_tex=relief),name="Tiled courtyard houses")
    waterfront(stage,lights^.finish(),mat_emissive(Vec3(1,.77,.46),intensity=1.65),cast_shadows=False,name="Window lights")

def main() raises:
    var stage=Stage3D("Crown of Salt",width=1280,height=800,mood="overcast_studio")
    stage.set_background(Vec3(.59,.46,.49))
    stage.sun(azimuth_deg=102,elevation_deg=15,color=Vec3(1,.86,.69),intensity=3.6)
    if not stage.set_environment_map(ART+"evening.hdr"): raise Error("Could not load salt basin lighting")
    stage.set_environment_intensity(1.04)
    stage.set_exposure(1.12)
    for i in range(4):
        _=stage.point_light(Vec3(Float32(2*(i%2)-1)*5,7,48-Float32(i)*13),Vec3(1,.62,.29),45,10)
    basin(stage)
    var atlas=stage.load_texture(ART+"craft.jpg")
    var relief=stage.load_texture(ART+"craft-normal.jpg","normal")
    var detail=stage.load_texture(ART+"detail.jpg")
    var grain=stage.load_texture(ART+"detail-normal.jpg","normal")
    ward(stage,0,atlas,relief,detail,grain)
    ward(stage,1,atlas,relief,detail,grain)
    streets(stage)
    plant_courts(stage)
    gulls(stage)
    var crowd=stage.load_model(ART+"people/quay-residents.glb")
    if crowd<0: raise Error("Unable to load the quay residents")
    var frame=MeshBuilder(double_sided=True)
    var decoration=MeshBuilder()
    var light=MeshBuilder()
    flats(frame)
    harbour(stage,frame)
    kilns(frame,decoration)
    dock(frame,0,0,19,128)
    dock(frame,0,-40,40,34)
    palace(frame,decoration,light)
    bridge(frame,light)
    market(frame,light)
    for side in range(2):
        var s=Float32(2*side-1)
        var x=s*39
        var z=Float32(-7+side*34)
        # Tall watchtowers punctuate the sea of roofs.
        box(decoration,x,8,z,6,14.5,6,WHITE,side)
        box(frame,x,21.7,z,7.4,1,7.4,BONE)
        pavilion(frame,decoration,light,x,z,6.9,22.7,3.5)
    var structure=frame^.finish()
    var cladding=decoration^.finish()
    shade_pair(structure,cladding)
    waterfront(stage,structure,mat_pbr(Vec3(1,.99,.97),roughness=.82,albedo_tex=detail,normal_tex=grain),name="Causeway, stalls and porticos")
    waterfront(stage,cladding,mat_pbr(Vec3(1,1,1),roughness=.76,albedo_tex=atlas,normal_tex=relief),name="Palace tilework")
    waterfront(stage,light^.finish(),mat_emissive(Vec3(1,.80,.54),intensity=2.4),cast_shadows=False,name="Salt road lanterns")
    stage.set_camera(Vec3(83.65,33,118.66),Vec3(6.05,10.7,-8.2),fov_deg=47)
    stage.run()
