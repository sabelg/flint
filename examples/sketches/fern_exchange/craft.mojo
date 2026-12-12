"""Architectural fittings and split-leaf ferns for the glasshouse."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3

comptime PI = Float32(3.14159265)
comptime IRON = UInt32(0xff344743)
comptime BRASS = UInt32(0xffaa8656)
comptime OXIDE = UInt32(0xff557b71)
comptime PLUM = UInt32(0xff684652)
comptime SHADE = UInt32(0xff302f34)

def block(mut m: MeshBuilder, x: Float32,y: Float32,z: Float32,w: Float32,h: Float32,d: Float32,c: UInt32):
    m.add_beveled_box(Vec3(x,y,z),Vec3(w*.5,h*.5,d*.5),bevel=.035,color=c)

def rod(mut m: MeshBuilder,a: Vec3,b: Vec3,r: Float32,c: UInt32):
    m.add_cylinder(a,b,r,r,segments=8,color=c)

def quad(mut m: MeshBuilder,a: Vec3,b: Vec3,c: Vec3,d: Vec3,color: UInt32):
    var n=(b-a).cross(d-a).normalized()
    var k=m.add_vertex(a,n,0,1,color)
    _=m.add_vertex(b,n,1,1,color)
    _=m.add_vertex(c,n,1,0,color)
    _=m.add_vertex(d,n,0,0,color)
    m.add_quad(k,k+1,k+2,k+3)

def arch(mut m: MeshBuilder,x: Float32,y: Float32,z: Float32,w: Float32,h: Float32,r: Float32,color: UInt32):
    var prev=Vec3(x+w,y,z)
    for i in range(1,25):
        var t=PI*Float32(i)/24
        var p=Vec3(x+w*cos(t),y+h*sin(t),z)
        rod(m,prev,p,r,color)
        prev=p

def arcade(mut m: MeshBuilder,mut panes: MeshBuilder,x: Float32):
    for bay in range(4):
        var z=-8.5+Float32(bay)*2.16
        for s in range(2):
            var cx=x+Float32(2*s-1)*1.52
            block(m,cx,1.35,z,.13,2.7,.16,IRON)
            block(m,cx,.30,z,.29,.60,.33,OXIDE)
            block(m,cx,2.68,z,.31,.17,.34,BRASS)
        arch(m,x,2.72,z,1.52,1.42,.085,IRON)
        arch(m,x,2.72,z,1.42,1.29,.028,BRASS)
        if bay==3: continue
        for j in range(12):
            var a=Float32(j)*PI/12
            var b=Float32(j+1)*PI/12
            var p=Vec3(x+1.52*cos(a),2.72+1.42*sin(a),z)
            var q=Vec3(x+1.52*cos(b),2.72+1.42*sin(b),z)
            var span=Vec3(0,0,2.16)
            if j%2==0: rod(m,p,p+span,.035,OXIDE)
            quad(panes,p,p+span,q+span,q,0xffffffff)
    for side in range(2):
        var xx=x+Float32(2*side-1)*1.52
        for j in range(2):
            rod(m,Vec3(xx,.65+2*Float32(j),-8.5),Vec3(xx,.65+2*Float32(j),-2.02),.042,BRASS)

def fern(mut m: MeshBuilder,x: Float32,y: Float32,z: Float32,size: Float32,seed: Int):
    for j in range(9):
        var a=2.4*Float32(j)+.79*Float32(seed)
        var radius=size*(.62+.09*Float32((j+seed)%5))
        var direction=Vec3(cos(a),0,sin(a))
        var cross=Vec3(-sin(a),0,cos(a))
        var root=Vec3(x,y,z)
        var prev=root
        for k in range(1,9):
            var t=Float32(k)/8
            var p=root+direction*(radius*t)+Vec3(0,size*(1.44*t-.96*t*t),0)
            var width=size*(.025+.16*sin(t*PI))
            for s in range(2):
                var side=Float32(2*s-1)
                var heel=prev+cross*(side*.009)
                var tip=p+cross*(width*side)+direction*(size*.06)+Vec3(0,.035*size,0)
                var color=UInt32(0xff477044)+UInt32((j+seed+k)%5)*0x00090903
                quad(m,heel,heel+direction*(.064*size)+Vec3(0,.032*size,0),tip,p,color)
            prev=p

def planter(mut m: MeshBuilder,x: Float32,z: Float32):
    block(m,x,.27,z,1.68,.50,2.70,OXIDE)
    block(m,x,.54,z,1.78,.12,2.80,BRASS)
    block(m,x,.61,z,1.58,.055,2.60,0xff422f26)
