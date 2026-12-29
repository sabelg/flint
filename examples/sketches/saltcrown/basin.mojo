"""Paved streets and deck surfaces at real-world texture scale."""
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D

comptime MAPS="examples/sketches/saltcrown/"

def surface(mut m:MeshBuilder,x:Float32,y:Float32,z:Float32,w:Float32,d:Float32,meters:Float32,col:UInt32,along:Bool=False):
    var start=0
    for i in range(4):
        var px=x+w*(Float32(Int(i==1 or i==2))-.5)
        var pz=z+d*(Float32(Int(i<2))-.5)
        var u=(pz if along else px)/meters
        var v=(px if along else pz)/meters
        var k=m.add_vertex(Vec3(px,y,pz),Vec3(0,1,0),u,v,col)
        if i==0: start=k
    m.add_quad(start,start+1,start+2,start+3)

def streets(mut stage:Stage3D) raises:
    var pavers=MeshBuilder()
    surface(pavers,0,4.022,174,6.39,220,3.5,0xffffeee0)
    surface(pavers,0,4.025,0,18.98,128,3.3,0xfff7e7d7)
    surface(pavers,0,4.033,-40,39.96,33.9,3.3,0xffe6ddcf)
    var paving=mat_pbr(Vec3(.99,.96,.93),roughness=.64,albedo_tex=stage.load_texture(MAPS+"pavers.jpg"),normal_tex=stage.load_texture(MAPS+"pavers-normal.jpg","normal"))
    _=stage.add(pavers^.finish(),paving,cast_shadows=False,name="Salt-worn paving")
    var decks=MeshBuilder()
    for side in range(2):
        var s=Float32(2*side-1)
        for i in range(4):
            surface(decks,s*Float32(16+i*18),4.016,0,13.95,121-Float32(i%2)*10,4.6,0xffe5d4bd,True)
            surface(decks,s*45,3.995,Float32(-57+i*34),83,2.98,4.6,0xffd9cdbd)
        for i in range(5):
            surface(decks,s*Float32(23+i*12),4.022,57,8.97,6.98,3.85,0xffd1c6b2,True)
    var planks=mat_pbr(Vec3(1,.98,.94),roughness=.78,albedo_tex=stage.load_texture(MAPS+"deck.jpg"),normal_tex=stage.load_texture(MAPS+"deck-normal.jpg","normal"))
    _=stage.add(decks^.finish(),planks,cast_shadows=False,name="Wharf planking")
