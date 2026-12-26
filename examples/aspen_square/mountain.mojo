"""3DEP elevation samples in a local metre frame, with a denser foreground."""
from std.math import cos, sin
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.core.serial import BlobWriter
from flint.platform.os import read_bytes

comptime SECTORS=1024
comptime BANDS=192


def _radius(j:Int)->Float32:
    var t=Float32(j)/Float32(BANDS)
    return 76+1650*t+12774*t*t*t


def _point(m:NativeMesh,k:Int)->Vec3:
    return Vec3(m.positions[k*3],m.positions[k*3+1],m.positions[k*3+2])


def high_country() raises -> NativeMesh:
    var h=read_bytes("examples/aspen_square/elevations.dem")
    if len(h)!=2*SECTORS*(BANDS+1):
        raise Error("Missing or incomplete Aspen elevation grid")
    var m=NativeMesh()
    for j in range(BANDS+1):
        var r=_radius(j)
        for i in range(SECTORS):
            var a=Float32(i)*Float32(6.283185307179586)/Float32(SECTORS)
            var k=j*SECTORS+i
            var y=Float32(Int(h[2*k])+256*Int(h[2*k+1]))/16-512
            m.positions.append(r*sin(a))
            m.positions.append(y)
            m.positions.append(-r*cos(a))
            if j>0:
                var nxt=j*SECTORS+(i+1)%SECTORS
                for idx in [k-SECTORS,nxt-SECTORS,nxt,k-SECTORS,nxt,k]:
                    m.indices.append(idx)
    # Smooth normals use the true radial and lateral spans, including across north.
    for j in range(BANDS+1):
        for i in range(SECTORS):
            var t=_point(m,j*SECTORS+(i+1)%SECTORS)-_point(m,j*SECTORS+(i+SECTORS-1)%SECTORS)
            var d=_point(m,min(BANDS,j+1)*SECTORS+i)-_point(m,max(0,j-1)*SECTORS+i)
            var n=t.cross(d).normalized()
            m.normals.append(n.x)
            m.normals.append(n.y)
            m.normals.append(n.z)
    return m^


def pack_terrain(mut b:BlobWriter,m:NativeMesh) raises:
    # The topology is regular. Transmit each direction and each radius once,
    # with a 16-bit elevation and two 8-bit normal components per vertex.
    if m.vertex_count()!=SECTORS*(BANDS+1) or len(m.indices)!=6*SECTORS*BANDS:
        raise Error("Invalid terrain topology")
    b.u32(SECTORS)
    for i in range(SECTORS):
        b.f32(m.positions[i*3]/_radius(0))
        b.f32(m.positions[i*3+2]/_radius(0))
    for j in range(BANDS+1):
        b.f32(_radius(j))
    for k in range(m.vertex_count()):
        if m.normals[3*k+1]<=0:
            raise Error("Inverted terrain face")
        var y=UInt32((m.positions[3*k+1]+512)*16)
        var nx=UInt32(127.5+127*m.normals[k*3])
        var nz=UInt32(127.5+127*m.normals[k*3+2])
        b.u32(y | (nx<<16) | (nz<<24))
    # Keep only indices for stands of conifers. A stand grows directly from
    # an elevation vertex, including at the silhouette of the ridgeline.
    var stands=List[UInt32]()
    for k in range(m.vertex_count()):
        var p=_point(m,k)
        var r=_radius(k//SECTORS)
        if r<286 or r>3820 or p.y<38 or p.y>1071 or m.normals[k*3+1]<0.837:
            continue
        var stand=sin(p.x*0.018+p.z*0.007)+0.84*cos(p.z*0.033+p.x*0.004)+0.437*sin(p.x*0.082+p.z*0.079)
        var seed=UInt32(k+5153)*0x45d9f3b
        seed=(seed^(seed>>16))*0x45d9f3b
        var chance=Float32((seed^(seed>>16)) & 65535)/65535
        if stand>0.173 and chance<(0.43+0.17*stand):
            stands.append(UInt32(k))
    b.u32(UInt32(len(stands)))
    for vertex in stands:
        b.u32(vertex)
    print("Mountain conifers",len(stands))
