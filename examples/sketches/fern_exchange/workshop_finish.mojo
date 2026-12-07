"""Painted service metal. Exposed chips catch a tighter reflection than the enamel."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.sketch.stage import StageMaterial
from flint.sketch import Stage3D

def service_enamel(mut stage: Stage3D,tint: Vec3) raises -> StageMaterial:
    var path=String("examples/sketches/fern_exchange/")
    return mat_pbr(tint,roughness=.82,metallic=.83,clearcoat=.12,
        albedo_tex=stage.load_texture(path+"worker-enamel.jpg"),
        normal_tex=stage.load_texture(path+"worker-enamel-normal.jpg","normal"),
        orm_tex=stage.load_texture(path+"worker-enamel-orm.png","orm"))

def contact_patch(mut mesh: MeshBuilder,x:Float32,z:Float32,rx:Float32,rz:Float32):
    var n=Vec3(0,1,0)
    var center=mesh.add_vertex(Vec3(x,0,z),n,.5,.5,0xdd101310)
    for ring in range(3):
        var radius:Float32=1
        var color:UInt32=0x00101310
        if ring==0:
            radius=.42
            color=0xb0101310
        elif ring==1:
            radius=.73
            color=0x48101310
        for i in range(16):
            var a=Float32(i)*.39269908
            _=mesh.add_vertex(Vec3(x+rx*radius*cos(a),0,z+rz*radius*sin(a)),n,0,0,color)
    for i in range(16):
        var a=center+1+i
        var b=center+1+(i+1)%16
        mesh.add_tri(center,b,a)
        mesh.add_quad(a,b,b+16,a+16)
        mesh.add_quad(a+16,b+16,b+32,a+32)

def chassis_contact(mut stage:Stage3D,base:Vec3,axle_x:Float32,axle_z:Float32):
    # Local occlusion remains at each tyre's contact patch under diffuse district lighting.
    var mesh=MeshBuilder()
    contact_patch(mesh,.045,-.056,axle_x+.47,axle_z+.46)
    for i in range(4):
        contact_patch(mesh,axle_x*Float32(2*(i%2)-1),axle_z*Float32(2*(i//2)-1),.235,.20)
    var shade=mat_pbr(Vec3(.035,.039,.034),roughness=1,opacity=.72)
    _=stage.add(mesh^.finish(),shade,pos=base+Vec3(0,.007,0),cast_shadows=False,name="Wheel contact shade")
