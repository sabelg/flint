"""Sky and surface coordinates for the river valleys."""
from std.math import cos, min, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D

comptime MATERIALS = "examples/sketches/three_rivers/materials/"
comptime TAU = Float32(6.2831853)

def evening_sky(mut stage: Stage3D) raises:
    var dome=MeshBuilder(double_sided=True)
    for j in range(13):
        var v=Float32(j)/12
        var lat=(.5-v)*TAU*.5
        for i in range(65):
            var u=Float32(i)/64
            var n=Vec3(cos(lat)*cos(u*TAU),sin(lat),cos(lat)*sin(u*TAU))
            _=dome.add_vertex(n*95,-n,u+.18,min(Float32(.474),v))
    for j in range(12):
        for i in range(64):
            var k=j*65+i
            dome.add_quad(k,k+65,k+66,k+1)
    var sky=mat_pbr(Vec3(.80,.82,.85),roughness=1,albedo_tex=stage.load_texture(MATERIALS+"meadow-sky.jpg"))
    sky.asset.emissive=Vec3(.76,.78,.83)
    _=stage.add(dome^.finish(),sky,cast_shadows=False,name="Meadow sky")

def highlands(mut stage: Stage3D) raises:
    # Four distant watersheds share one silhouette at the base of the panorama.
    var hills=MeshBuilder(double_sided=True)
    for band in range(4):
        var b=Float32(band)
        for row in range(5):
            var t=Float32(row)*.25
            for i in range(145):
                var a=Float32(i)*TAU/144
                var r=20+b*12+t*10+1.6*sin(a*5+b)
                var shape=.48+.24*sin(a*3.0+b*1.7)+.14*cos(a*8.0+b)+.08*sin(a*17+2*b)+.045*cos(a*27+b)
                var y=-2.4+(5.4+b*3.5)*shape*sin(t*3.14159)+t
                var n=Vec3(-cos(a)*.5,.8,-sin(a)*.5).normalized()
                var c=UInt32(0xff535d4c)+UInt32(band)*0x00131518
                var k=hills.add_vertex(Vec3(r*cos(a),y,r*sin(a)),n,a*6,t*2,c)
                if row>0 and i>0: hills.add_quad(k-146,k-145,k,k-1)
    _=stage.add(hills^.finish(),mat_pbr(Vec3(.95,.96,1),roughness=1),cast_shadows=False,name="Distant ridgelines")
