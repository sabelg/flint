"""Author one independently rebuildable asset in the seed merchant's inventory."""
from std.math import cos, sin
from std.sys import argv
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.glb_writer import encode_native_glb
from flint.assets.model import NativeModel
from flint.core.math import Vec3
from flint.platform.os import write_file_durable
from craft import BRASS, IRON, OXIDE, block, fern, rod

def vessel(mut mesh: MeshBuilder, bottom: Float32, top: Float32, y: Float32, h: Float32, color: UInt32):
    mesh.add_cylinder(Vec3(0,y,0),Vec3(0,y+h,0),bottom,top,segments=32,color=color)

def main() raises:
    var args = argv()
    if len(args) != 3: raise Error("Expected asset ID and output GLB")
    var key=String(args[1])
    var m=MeshBuilder(double_sided=True)
    var model=NativeModel()
    var lantern=key=="lantern" or key=="inspection-fine" or key=="inspection-lean"
    if key=="fern":
        vessel(m,.135,.20,0,.29,0xffab6946)
        vessel(m,.208,.209,.265,.046,0xffc48c65)
        vessel(m,.19,.186,.305,.006,0xff503d29)
        fern(m,0,.31,0,.39,7)
    elif key=="canister":
        vessel(m,.16,.19,0,.05,BRASS)
        vessel(m,.18,.18,.05,.33,OXIDE)
        vessel(m,.18,.195,.37,.034,BRASS)
        vessel(m,.19,.073,.405,.045,0xffab8868)
        vessel(m,.041,.033,.45,.045,BRASS)
        block(m,0,.22,.174,.17,.113,.015,0xffe1cb9d)
        for i in range(3):
            block(m,0,.20+.022*Float32(i),.185,.095-.015*Float32(i),.007,.005,IRON)
    elif lantern:
        var lean=key=="inspection-lean"
        vessel(m,.15,.17,0,.055,IRON)
        var brass=MeshBuilder(double_sided=True)
        var glass=MeshBuilder(double_sided=True)
        vessel(brass,.148,.128,.055,.035,BRASS)
        glass.add_ellipsoid(Vec3(0,.245,0),Vec3(.117,.166,.117),rings=6 if lean else 12,segments=12 if lean else 24,color=0xffffcf7f)
        for i in range(6):
            var a=Float32(i)*1.047198
            var v=Vec3(cos(a)*.132,0,sin(a)*.132)
            rod(brass,v+Vec3(0,.076,0),v+Vec3(0,.41,0),.011,BRASS)
        vessel(m,.157,.087,.406,.075,IRON)
        var prev=Vec3(.095,.474,0)
        var spans=8 if lean else 16
        for i in range(1,spans+1):
            var a=Float32(i)*Float32(3.14159265)/Float32(spans)
            var p=Vec3(.095*cos(a),.474+.12*sin(a),0)
            rod(brass,prev,p,.009,BRASS)
            prev=p
        var cage=brass^.finish()
        cage.material_name="brass"
        cage.metallic=.72
        cage.roughness=.45
        model.meshes.append(cage^)
        var globe=glass^.finish()
        globe.material_name="glass"
        globe.roughness=.22
        model.meshes.append(globe^)
    elif key=="crate":
        block(m,0,.023,0,.49,.046,.39,0xff87603e)
        for row in range(3):
            var y=.087+.092*Float32(row)
            for side in [-1,1]:
                var sign=Float32(side)
                block(m,0,y,sign*.186,.49,.074,.026,0xffac8254)
                block(m,sign*.232,y,0,.026,.074,.35,0xff9a734b)
        for sx in [-1,1]:
            for sz in [-1,1]:
                block(m,Float32(sx)*.204,.167,Float32(sz)*.158,.041,.296,.041,0xff765237)
    elif key=="counter-collider":
        m.add_beveled_box(Vec3(0,.97,0),Vec3(1.90,.06,.675),bevel=0)
        for side in [-1,1]:
            m.add_beveled_box(Vec3(Float32(side)*1.185,.48,0),Vec3(.605,.44,.585),bevel=0)
    else:
        raise Error("Unknown asset ID: "+key)
    var base=m^.finish()
    if lantern: base.material_name="iron"
    model.meshes.append(base^)
    var data=encode_native_glb(model)
    if not write_file_durable(String(args[2]),data): raise Error("Could not write GLB")
