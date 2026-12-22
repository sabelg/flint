"""Static density field for ambient cone sampling. Each run is count minus one, density."""
from std.math import abs, cos, sin, ceil, floor
from flint.core.math import Vec3
from flint.core.serial import BlobWriter


def oriented(p: Vec3, a: Vec3) -> Vec3:
    var cy=cos(a.x); var sy=sin(a.x)
    var cx=cos(a.y); var sx=sin(a.y)
    var cz=cos(a.z); var sz=sin(a.z)
    var x=p.x*cz-p.y*sz; var y=p.y*cz+p.x*sz
    var z=y*sx+p.z*cx
    return Vec3(x*cy+z*sy,y*cx-p.z*sx,z*cy-x*sy)


struct Density(Movable):
    var field: List[UInt8]

    def __init__(out self):
        self.field=List[UInt8](length=288*112*240, fill=0)

    def add(mut self,p: Vec3,dim: Vec3,angle: Vec3,kind: Int):
        var ox=oriented(Vec3(1,0,0),angle)
        var oy=oriented(Vec3(0,1,0),angle)
        var oz=oriented(Vec3(0,0,1),angle)
        var center=(p+Vec3(4.5,0.125,3.75))*32
        var h=dim*16
        var a=ox*h.x; var b=oy*h.y; var c=oz*h.z
        var r=Vec3(abs(a.x)+abs(b.x)+abs(c.x),abs(a.y)+abs(b.y)+abs(c.y),abs(a.z)+abs(b.z)+abs(c.z))
        for iz in range(max(0,Int(floor(center.z-r.z))), min(240,Int(ceil(center.z+r.z)))):
            for iy in range(max(0,Int(floor(center.y-r.y))), min(112,Int(ceil(center.y+r.y)))):
                for ix in range(max(0,Int(floor(center.x-r.x))),min(288,Int(ceil(center.x+r.x)))):
                    var t=Vec3(Float32(ix)+0.5,Float32(iy)+0.5,Float32(iz)+0.5)-center
                    var x=t.dot(ox)/h.x;var y=t.dot(oy)/h.y;var z=t.dot(oz)/h.z
                    if max(abs(x),max(abs(y),abs(z)))>1:
                        continue
                    if (kind==3 or kind==11) and x*x+y*y+z*z>1:
                        continue
                    if (kind==2 or kind==4 or kind==5 or kind==10) and x*x+z*z>1:
                        continue
                    self.field[(iz*112+iy)*288+ix]=255

    def encode(self,mut b: BlobWriter):
        var i=0
        while i < len(self.field):
            var end=i+1
            while end<len(self.field) and end-i<65536 and self.field[end]==self.field[i]:
                end+=1
            b.u8(UInt8((end-i-1)&255))
            b.u8(UInt8((end-i-1)>>8))
            b.u8(self.field[i])
            i=end
