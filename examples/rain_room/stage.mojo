"""Small instanced Flint NativeMesh stream. Geometry, materials, lamps and cameras are authored here in metres."""
from std.math import abs, cos, sin, pow, sqrt, atan2
from flint.assets.model import NativeMesh
from flint.procedural.shapes import box, cylinder, sphere, torus
from flint.platform.os import write_file_durable
from flint.core.math import Vec3
from flint.core.serial import BlobWriter
from flint.render.unrender_fit import fit_light_basis_nnls, fit_aerial_extinction
from rain_layout import Layout
from occlusion import Density

comptime PI = Float32(3.14159265)
comptime OAK = 0x94603D
comptime EBONY = 0x30241E
comptime BRONZE = 0xBD8745
comptime INK = 0x17191A
comptime BONE = 0xDFD1AF
comptime RUST = 0xA34022
comptime PAPER = 0xFFD598
comptime JADE = 0x285952


def rnd(i: Int) -> Float32:
    var n = UInt32(i + 130051) * 0x45d9f3b
    n = (n ^ (n >> 16)) * 0x45d9f3b
    return Float32((n ^ (n >> 16)) & 65535) / 65535


def swatch(i: Int) -> Int:
    var cols: List[Int] = [0xAB5232,0xD5B78E,0x487878,0xBD823B,0x293239,0xE0D0AA,0x853B2E,0x575842,
        0x654535,0x1C3434,0xCBC0AA,0x4A5965,0x9D7141,0x30211D,0xBB9A68,0x502827]
    return cols[Int(rnd(i)*15.999)]


def _puff(x: Float32, ex: Float32) -> Float32:
    var q = pow(abs(x),ex)
    return -q if x < 0 else q


def cushion(ex: Float32) -> NativeMesh:
    var m = sphere(0.5,40)
    for i in range(m.vertex_count()):
        var j = i*3
        var x = m.positions[j]*2
        var y = m.positions[j+1]*2
        var z = m.positions[j+2]*2
        var p = Vec3(_puff(x,ex),_puff(y,ex),_puff(z,ex))
        var n = Vec3(_puff(x,2-ex),_puff(y,2-ex),_puff(z,2-ex)).normalized()
        var crease = sin(25*p.x+4*p.y)*sin(p.z*16+3*p.x)*0.014
        p = p*0.5+n*crease
        m.positions[j]=p.x; m.positions[j+1]=p.y; m.positions[j+2]=p.z
        m.normals[j]=n.x; m.normals[j+1]=n.y; m.normals[j+2]=n.z
    return m^


def drape(rows: Int = 8) -> NativeMesh:
    var m = NativeMesh()
    for i in range(97):
        var t=Float32(i)/96
        for j in range(rows+1):
            var y=Float32(j)/Float32(rows)
            var a = t*38 + y*sin(7*t) + sin(18*t)
            var dz = 0.33*cos(a)+0.06*cos(2*a)
            var n=Vec3(1.7*sin(a)+0.6*sin(2*a),0,1).normalized()
            m.positions.append((t-0.5)*(1.18-0.18*y)); m.positions.append(y-0.5+(1-y)*0.006*cos(a))
            m.positions.append(dz)
            m.normals.append(n.x); m.normals.append(n.y); m.normals.append(n.z)
            if i*j>0:
                var k = (rows+1)*i+j
                m.indices.append(k-rows-2);m.indices.append(k-1);m.indices.append(k)
                m.indices.append(k-rows-2);m.indices.append(k);m.indices.append(k-rows-1)
    return m^


@fieldwise_init
struct Item(Copyable, ImplicitlyCopyable, Movable):
    var kind: Int
    var p: Vec3
    var size: Vec3
    var angle: Vec3
    var rgb: Int
    var mat: Int
    var arg: Float32


struct Set(Movable):
    var items: List[Item]
    var lights: List[Vec3]
    var views: List[Vec3]

    def __init__(out self):
        self.items=List[Item]()
        self.lights=List[Vec3]()
        self.views=List[Vec3]()

    def put(mut self,x: Float32,y: Float32,z: Float32,w: Float32,h: Float32,d: Float32,
            col: Int,mat: Int=0,kind: Int=0, yaw: Float32=0,pitch: Float32=0,roll: Float32=0,arg: Float32=0):
        self.items.append(Item(kind,Vec3(x,y,z),Vec3(w,h,d),Vec3(yaw,pitch,roll),col,mat,arg))

    def rod(mut self,a: Vec3,b: Vec3,r: Float32,col: Int,mat: Int=2,arg: Float32=0):
        var d=b-a
        var o=(a+b)*0.5
        self.put(o.x,o.y,o.z,r,d.length(),r,col,mat,10,atan2(d.x,d.z),atan2(sqrt(d.x*d.x+d.z*d.z),d.y),0,arg)

    def light(mut self,x: Float32,y: Float32,z: Float32,r: Float32,g: Float32,b: Float32):
        self.lights.append(Vec3(x,y,z))
        self.lights.append(Vec3(r,g,b))

    def view(mut self,x: Float32,y: Float32,z: Float32,u: Float32,v: Float32,w: Float32):
        self.views.append(Vec3(x,y,z))
        self.views.append(Vec3(u,v,w))

    def write(self,l: Layout, path: String) raises:
        var basis: List[List[Float32]] = [[1,0.43,0.15],[0.12,0.58,0.8]]
        var target: List[Float32] = [1.09,0.865,0.75]
        var mood=fit_light_basis_nnls(basis,target)
        var air=fit_aerial_extinction(1,0.98,10,0.77)
        print("Grade: tungsten, sky, haze",mood.weights[0],mood.weights[1],air.extinction_beta)
        var meshes = catalog()
        var b = BlobWriter()
        b.begin(0x4E494152,1)
        b.vec3(Vec3(l.left,l.back,l.top))
        b.vec3(Vec3(l.right,l.front,air.extinction_beta))
        b.f32(mood.weights[0]);b.f32(mood.weights[1])
        for rows in [l.bounds.copy(),self.lights.copy(),self.views.copy()]:
            b.u32(UInt32(len(rows)//2))
            for j in range(len(rows)):
                b.vec3(rows[j])
        b.u32(UInt32(len(meshes)))
        var tris=0
        for k in range(len(meshes)):
            ref m=meshes[k]
            b.u32(UInt32(m.vertex_count()))
            b.u32(UInt32(len(m.indices)))
            for i in range(len(m.positions)):
                b.f32(m.positions[i])
            for i in range(len(m.normals)):
                b.f32(m.normals[i])
            for i in range(len(m.indices)):
                b.u32(UInt32(m.indices[i]))
            var count=0
            for i in range(len(self.items)):
                if self.items[i].kind==k:
                    count+=1
            b.u32(UInt32(count))
            tris+=count*len(m.indices)//3
            for i in range(len(self.items)):
                var t=self.items[i]
                if t.kind!=k:
                    continue
                if min(t.size.x,min(t.size.y,t.size.z))<=0:
                    raise Error("nonpositive dimension")
                b.vec3(t.p);b.vec3(t.size);b.vec3(t.angle)
                b.vec3(Vec3(Float32((t.rgb>>16)&255),Float32((t.rgb>>8)&255),Float32(t.rgb&255))*Float32(1.0/255))
                b.f32(Float32(t.mat));b.f32(t.arg);b.f32(rnd(i))
        var field=Density()
        for t in self.items:
            if t.mat!=4 and t.mat!=5 and t.mat!=9 and t.mat<35 and (t.mat<22 or t.mat>24) and t.kind!=6 and t.kind!=12:
                field.add(t.p,t.size,t.angle,t.kind)
        field.encode(b)
        b.end()
        if not write_file_durable(path,b.data):
            raise Error("failed to write instanced scene")
        print("NativeMesh instances",len(self.items),"triangles",tris,"bytes",len(b.data))


def catalog() -> List[NativeMesh]:
    var meshes: List[NativeMesh] = [box(),box(1,1,1,0.038),cylinder(0.5,0.5,1,32),sphere(0.5,24),
        cylinder(0.35,0.5,1,36),cylinder(0.5,0.34,1,32),torus(0.468,0.032,40,8),cushion(0.31),
        cushion(0.53),drape(),cylinder(0.5,0.5,1,8),sphere(0.5,10),torus(0.425,0.075,24,8),drape(32)]
    return meshes^
