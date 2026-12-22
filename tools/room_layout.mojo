"""Emit named editable mesh proxies for one or more rooms from DetailIndex.describe records."""
from std.sys import argv
from std.math import max, isfinite
from flint.assets.model import NativeModel, NativeMesh
from flint.assets.mesh_builder import append_node_meshes
from flint.assets.glb_writer import write_native_glb
from flint.procedural.shapes import box
from flint.core.serial import BlobReader
from flint.platform.os import read_bytes


def main() raises:
    var args=argv()
    if len(args)!=3 and len(args)!=4:
        raise Error("usage: room_layout volume-index output.glb [room-id]")
    var filter=Int(String(args[3])) if len(args)==4 else -1
    var f=BlobReader(read_bytes(String(args[1])))
    _=f.enter(0x4D4F4F52,1)
    var kinds: List[String]=["footprint","partition","built_in","bed_or_seating","furniture"]
    var paints: List[UInt32]=[0xFFA0A9AC,0xFFF0E7DB,0xFF957355,0xFF688C91,0xFFB39076]
    var model=NativeModel()
    var index=0
    while f.remaining()>=32:
        var room=Int(f.u32())
        var kind=Int(f.u32())
        var center=f.vec3()
        var size=f.vec3()
        index+=1
        if filter>=0 and filter!=room:
            continue
        if kind>=len(kinds) or not isfinite(center.length_squared()+size.length_squared()) or size.x<=0 or size.z<=0:
            raise Error("invalid volume record")
        var shape=box(size.x,max(Float32(0.04),size.y),size.z)
        var label="room_"+String(room)+"_"+kinds[kind]+"_"+String(index-1)
        shape.name=label
        shape.base_color=paints[kind]
        var parts=List[NativeMesh]()
        parts.append(shape^)
        _=append_node_meshes(model,label,parts,center)
    if f.remaining()!=0 or len(model.meshes)==0:
        raise Error("no records or incomplete volume index")
    f.leave()
    if not write_native_glb(String(args[2]),model):
        raise Error("cannot export editable room proxies")
    print("Editable layout elements",len(model.meshes))
