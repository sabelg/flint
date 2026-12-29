"""Planted courts, herb pots and a small flock crossing the harbor mouth."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.render.material_graph import MAT_FLAG_ALPHA_MASKED, MAT_FLAG_DOUBLE_SIDED
from flint.sketch import Stage3D
from city import TAU, face
from basin import MAPS

def planted(mut crowns:MeshBuilder,mut ceramic:MeshBuilder,x:Float32,y:Float32,z:Float32,size:Float32,i:Int):
    var base=Vec3(x,y,z)
    var r=size*.116
    var h=size*.22
    var col=UInt32(0xffae775e) if i%3 else UInt32(0xff78918c)
    ceramic.add_cylinder(base,base+Vec3(0,h*.79,0),r*.62,r,segments=14,color=col)
    ceramic.add_cylinder(base+Vec3(0,h*.79,0),base+Vec3(0,h,0),r*1.10,r*1.10,segments=14,color=col)
    ceramic.add_cylinder(base+Vec3(0,h+.003,0),base+Vec3(0,h+.015,0),r*.94,r*.94,segments=14,color=0xff534d3e)
    var p=base+Vec3(0,h*.85,0)
    for j in range(2):
        var a=Float32(i)*1.871+Float32(j)*TAU*.25
        var side=Vec3(cos(a),0,sin(a))*size*.44
        var up=Vec3(0,size,0)
        var n=Vec3(cos(a)*.23,.95,sin(a)*.23)
        var u=Float32(j)*.5
        var k=crowns.add_vertex(p-side,n,u+.003,.997)
        _=crowns.add_vertex(p+side,n,u+.497,.997)
        _=crowns.add_vertex(p+side+up,n,u+.497,.002)
        _=crowns.add_vertex(p-side+up,n,u+.003,.002)
        crowns.add_quad(k,k+1,k+2,k+3)

def plant_courts(mut stage:Stage3D) raises:
    var leaves=MeshBuilder(double_sided=True)
    var pots=MeshBuilder()
    for flank in range(2):
        var s=Float32(2*flank-1)
        planted(leaves,pots,s*8.15,4.03,-15.80,3.24,flank+3)
        planted(leaves,pots,s*14.4,6.02,-27.9,4.35,flank+7)
        for i in range(4):
            var z=Float32(i*14)+3.6
            planted(leaves,pots,s*7.7,4.03,z,1.8+Float32((i+flank)%3)*.43,i+flank)
        for i in range(3):
            planted(leaves,pots,s*Float32(13+i*19),4.025,44+Float32(i)*.63,2.8+Float32(i)*.35,i+12*flank)
    var foliage=mat_pbr(Vec3(.87,.91,.71),roughness=.89,albedo_tex=stage.load_texture(MAPS+"court-leaves.png"))
    foliage.asset.alpha_cutoff=.4
    foliage.asset.flags |= MAT_FLAG_ALPHA_MASKED | MAT_FLAG_DOUBLE_SIDED
    _=stage.add(leaves^.finish(),foliage,cast_shadows=False,name="Court trees")
    _=stage.add(pots^.finish(),mat_pbr(Vec3(1,.97,.89),roughness=.64),name="Terracotta planters")

def gulls(mut stage:Stage3D):
    var birds=MeshBuilder(double_sided=True)
    for i in range(7):
        var p=Vec3(Float32(i)*1.6,.54*sin(Float32(i)*1.28),Float32((i*5)%11)*.95)
        var cream=UInt32(0xffd3cdbe)
        birds.add_ellipsoid(p,Vec3(.10,.11,.31),rings=4,segments=7,color=cream)
        for j in range(2):
            var s=Float32(2*j-1)
            var root=p+Vec3(.05*s,0,.04)
            var joint=p+Vec3(.48*s,.19,.015)
            var tip=p+Vec3(.95*s,.02,-.17)
            face(birds,root,joint,joint+Vec3(0,-.015,-.18),root+Vec3(0,0,-.19),cream)
            face(birds,joint,tip,tip,joint+Vec3(0,-.015,-.18),0xff605c5b)
    _=stage.add(birds^.finish(),mat_pbr(Vec3(.85,.88,.88),roughness=1),pos=Vec3(27,19,51),cast_shadows=False,name="Harbor gulls")
