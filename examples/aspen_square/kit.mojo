"""Small instanced Flint NativeMesh stream. Geometry, materials, lamps and cameras are authored here in metres."""
from field import Density
from hillside import foothill, timberline_fir, gable
from mountain import high_country, pack_terrain
from bedrooms import bedroom_views
from textile import arm_throw, bolster, seat_pad, seat_piping, hand_towel, latte_cup, linen_fold
from collection import Finish, palette
from std.math import abs, cos, sin, pow, sqrt, atan2, exp
from flint.assets.model import NativeMesh
from flint.procedural.shapes import box, cylinder, sphere, torus
from flint.platform.os import write_file_durable
from flint.core.math import Vec3
from flint.core.serial import BlobWriter
from flint.render.room_pages import RoomCell, DetailIndex
from flint.render.unrender_fit import fit_light_basis_nnls, fit_aerial_extinction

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
    var m = sphere(0.5,22)
    for i in range(m.vertex_count()):
        var j = i*3
        var x = m.positions[j]*2
        var y = m.positions[j+1]*2
        var z = m.positions[j+2]*2
        var p = Vec3(_puff(x,ex),_puff(y,ex),_puff(z,ex))
        var n = Vec3(_puff(x,2-ex),_puff(y,2-ex),_puff(z,2-ex)).normalized()
        var fold=sin(21*p.x+6*p.y)*sin(p.z*17+3*p.x)
        var corner=abs(p.x*p.z*p.y)
        var crease=fold*(0.004+0.021*corner)+sin(13*p.y+p.x*3)*0.005
        if ex>0.44:
            crease-=0.066*(1-p.x*p.x)*(1-p.y*p.y)*p.z*p.z
        p=p*0.5+n*crease
        n=(n+Vec3(0.076*corner*cos(21*p.x),0.038*fold,0.036*corner*sin(17*p.z))).normalized()
        m.positions[j]=p.x; m.positions[j+1]=p.y; m.positions[j+2]=p.z
        m.normals[j]=n.x; m.normals[j+1]=n.y; m.normals[j+2]=n.z
    return m^


def cloth_point(x:Float32,z:Float32) -> Vec3:
    # Cloth follows the top, bends over a rolled edge and hangs against the mattress.
    var end=max(Float32(0),(x-0.695)/0.305)
    var side=max(Float32(0),(abs(z)-0.729)/0.271)
    var sx=min(end,Float32(0.45))*3.49
    var sz=min(side,Float32(0.45))*3.49
    var u=min(x,Float32(0.695))*0.611+sin(sx)*0.069
    var v=min(abs(z),Float32(0.729))*0.59+sin(sz)*0.064
    var e=(1-cos(sx))*0.286+max(Float32(0),end-0.45)*1.21
    var a=(1-cos(sz))*0.286+max(Float32(0),side-0.45)*1.21
    var fall=e+a-e*a
    var y=0.426-fall*0.966
    var diagonal=sin(4.77*x+2.821*z)
    var pinch=sin(17.4*z+2*diagonal)*sin(12.31*x+2.87*z)
    var fine=sin(31.81*x+7.37*z+2*diagonal)*cos(26.11*z+6*x)
    # Baffled down, with soft compression valleys at the box stitching.
    var ux=sin(10.1*x+0.38*diagonal+0.135*pinch)
    var vz=cos(11.71*z+0.25*diagonal)
    var panel=exp(-13*ux*ux)+exp(-13*vz*vz)
    y+=(0.027*pinch+0.011*fine+0.024*diagonal-0.021*panel)*(1-0.761*fall)
    y+=0.013*sin(47*z+3*pinch)*fall
    y+=fall*(0.032*diagonal+0.026*pinch)
    u+=e*(0.009*pinch+0.005*diagonal+0.005*fine)
    v+=a*(0.019*pinch+0.009*diagonal+0.006*fine)
    u+=e*(0.012*sin(19.63*z+3*side+diagonal)+0.009*fine)
    return Vec3(u,y,v if z>0 else -v)


def coverlet() -> NativeMesh:
    var m=NativeMesh()
    for i in range(81):
        var x=Float32(i)/40-1
        for j in range(93):
            var z=Float32(j)/46-1
            var a=cloth_point(x+0.002,z)-cloth_point(x-0.002,z)
            var b=cloth_point(x,z+0.002)-cloth_point(x,z-0.002)
            var n=(b*500).cross(a*500).normalized()
            patch(m,cloth_point(x,z),n,i,j,93)
    return m^


def drape(rows: Int = 18) -> NativeMesh:
    var m = NativeMesh()
    for i in range(73):
        var t=Float32(i)/72
        for j in range(rows+1):
            var y=Float32(j)/Float32(rows)
            var a=t*44.831+y*sin(7*t)+sin(18*t)+0.596*y*sin(t*22)+0.234*sin(y*6.72+t*13)
            var dz=0.321*cos(a)+0.071*cos(2*a)+0.064*cos(14*t+5*y)+0.038*sin(11*y+5*t)
            dz+=0.069*(1-y)*cos(9.36*t+2*y)
            var n=Vec3(4.6*sin(a)+1.44*sin(2*a),0.093*cos(8*t+y*5)+0.109*sin(a+3*y),1).normalized()
            m.positions.append((t-0.5)*(1.21-0.218*y+0.029*sin(8*y))); m.positions.append(y-0.5+(1-y)*0.006*cos(a))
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
    var walls: List[Vec3]
    var rooms: List[Vec3]
    var offset: Vec3
    var side: Float32
    var finish: Finish
    var theme: Int
    var edition: Int
    var identities: List[Int]
    var visits: List[Vec3]
    var beds: List[Vec3]

    def __init__(out self):
        self.items=List[Item]()
        self.lights=List[Vec3]()
        self.views=List[Vec3]()
        self.walls=List[Vec3]()
        self.rooms=List[Vec3]()
        self.offset=Vec3()
        self.side=1
        self.theme=-1
        self.edition=-1
        self.finish=palette(0)
        self.identities=List[Int]()
        self.visits=List[Vec3]()
        self.beds=List[Vec3]()

    def at(mut self,x: Float32=0,y: Float32=0,z: Float32=0,side: Float32=1):
        self.offset=Vec3(x,y,z)
        self.side=side

    def pt(self,x: Float32,y: Float32,z: Float32) -> Vec3:
        return self.offset+Vec3(x,y,z*self.side)

    def block(mut self,x: Float32,z: Float32,w: Float32,d: Float32,height: Float32=0):
        self.walls.append(self.pt(x,0,z))
        self.walls.append(Vec3(w,height,d))

    def solid(mut self,x: Float32,y: Float32,z: Float32,w: Float32,h: Float32,d: Float32,
              col: Int,mat: Int=0,kind: Int=0):
        self.put(x,y,z,w,h,d,col,mat,kind)
        self.block(x,z,w,d,h)

    def sign(mut self,x: Float32,y: Float32,z: Float32,w: Float32,h: Float32,n: Int,yaw: Float32=0):
        self.put(x,y,z,w,h,0.016,0xFFFFFF,14,0,yaw,0,0,Float32(n))

    def put(mut self,x: Float32,y: Float32,z: Float32,w: Float32,h: Float32,d: Float32,
            col: Int,mat: Int=0,kind: Int=0, yaw: Float32=0,pitch: Float32=0,roll: Float32=0,arg: Float32=0):
        var parameter=arg
        if mat==15 or mat==25:
            # The leaf, panel, strike and both levers share one pocket pivot.
            # Two 12-bit coordinates fit exactly in one binary32 attribute.
            parameter=Float32(Int(self.offset.x*40+2048.5)*4096+Int(self.offset.z*40+2048.5))
        self.items.append(Item(kind,self.pt(x,y,z),Vec3(w,h,d),Vec3(yaw*self.side,pitch*self.side,roll),col,mat,parameter))

    def rod(mut self,a: Vec3,b: Vec3,r: Float32,col: Int,mat: Int=2,arg: Float32=0):
        var d=b-a
        var o=(a+b)*0.5
        self.put(o.x,o.y,o.z,r,d.length(),r,col,mat,10,atan2(d.x,d.z),atan2(sqrt(d.x*d.x+d.z*d.z),d.y),0,arg)

    def light(mut self,x: Float32,y: Float32,z: Float32,r: Float32,g: Float32,b: Float32):
        self.lights.append(self.pt(x,y,z))
        self.lights.append(Vec3(r,g,b))

    def view(mut self,x: Float32,y: Float32,z: Float32,u: Float32,v: Float32,w: Float32):
        self.views.append(Vec3(x,y,z))
        self.views.append(Vec3(u,v,w))

    def write(self,path: String) raises:
        var pages=DetailIndex()
        for j in range(0,len(self.rooms),2):
            var loc=self.rooms[j]
            var meta=self.rooms[j+1]
            pages.add_cell(RoomCell(Int(meta.x),loc+Vec3(0,1.50,meta.y/2),Vec3(meta.z,3.0,abs(meta.y))),1 if meta.y>0 else -1)
        var furniture=BlobWriter()
        furniture.begin(0x4D4F4F52,1)
        for j in range(0,len(self.walls),2):
            pages.describe(self.walls[j],self.walls[j+1],3.0,furniture)
        furniture.end()
        if not write_file_durable(path+".rooms",furniture.data):
            raise Error("cannot write editable layout")
        var meshes=catalog()
        var b=BlobWriter()
        b.begin(0x4153504E,6)
        if len(self.identities)!=100 or len(self.visits)!=200 or len(self.rooms)!=200:
            raise Error("incomplete suite register")
        var seen=List[Int](length=100,fill=0)
        for key in self.identities:
            if key<0 or key>=100 or seen[key]!=0:
                raise Error("unassigned or duplicate suite")
            seen[key]=1
        var basis: List[List[Float32]] = [[1,0.56,0.26],[0.32,0.55,1]]
        var target: List[Float32] = [1.115,0.79,0.68]
        var mix=fit_light_basis_nnls(basis,target)
        var fog=fit_aerial_extinction(1,0.98,105,0.66)
        b.vec3(Vec3(mix.weights[0],mix.weights[1],fog.extinction_beta))
        for rows in [self.walls.copy(),self.rooms.copy(),self.lights.copy(),self.views.copy(),self.visits.copy()]:
            b.u32(UInt32(len(rows)//2))
            for j in range(len(rows)):
                b.vec3(rows[j])
        for key in self.identities:
            b.u32(UInt32(key))
        bedroom_views(b,self.beds,self.walls)
        b.u32(UInt32(len(meshes)))
        for k in range(len(meshes)):
            ref m=meshes[k]
            b.u32(UInt32(m.vertex_count()))
            b.u32(UInt32(len(m.indices)))
            if k==38:
                pack_terrain(b,m)
            else:
                for j in range(len(m.positions)):
                    b.f32(m.positions[j])
                for j in range(len(m.normals)):
                    b.f32(m.normals[j])
                for j in range(len(m.indices)):
                    b.u32(UInt32(m.indices[j]))
            var count=0
            for t in self.items:
                if t.kind==k:
                    count+=1
            b.u32(UInt32(count))
            for t in self.items:
                if t.kind!=k:
                    continue
                if min(t.size.x,min(t.size.y,t.size.z))<=0:
                    raise Error("nonpositive extent")
                # Never evict lights, mirrors, glass or moving door assemblies.
                if t.mat!=4 and t.mat!=7 and t.mat!=15 and t.mat!=21 and t.mat!=25 and t.mat!=27 and t.mat!=13 and t.mat!=30 and t.mat!=24 and t.mat!=11:
                    pages.record_shielded(t.p,t.size,k,len(b.data),0.48,self.walls)
                b.vec3(t.p);b.vec3(t.size);b.vec3(t.angle)
                b.vec3(Vec3(Float32((t.rgb>>16)&255),Float32((t.rgb>>8)&255),Float32(t.rgb&255))*Float32(1.0/255))
                b.f32(Float32(t.mat));b.f32(t.arg);b.f32(rnd(Int(t.p.x*67+t.p.z*91+t.p.y*163)))
        pages.pages.end()
        if not write_file_durable(path+".pages",pages.pages.data):
            raise Error("cannot write room index")
        var field=Density()
        for t in self.items:
            if (t.mat<30 or t.mat==35 or t.mat==38) and t.mat!=11 and t.mat!=27 and t.mat!=4 and t.mat!=24 and t.mat!=15 and t.mat!=25 and t.kind!=14 and t.size.x*t.size.y*t.size.z>0.014:
                field.add(t.p,t.size,t.angle,t.kind,t.rgb)
        field.encode(b)
        field.indirect(self.lights,self.rooms,b)
        b.end()
        if not write_file_durable(path,b.data):
            raise Error("scene output failed")
        print("Aspen Square | suites",len(self.rooms)//2,"views",len(self.views)//2,"lights",len(self.lights)//2,"parts",len(self.items),"colliders",len(self.walls)//2)


def catalog() raises -> List[NativeMesh]:
    return [box(),box(1,1,1,0.052),cylinder(0.5,0.5,1,20),sphere(0.5,16),
        cylinder(0.35,0.5,1,24),cylinder(0.5,0.34,1,24),torus(0.468,0.032,32,8),cushion(0.31),
        cushion(0.53),drape(),cylinder(0.5,0.5,1,8),sphere(0.5,8),torus(0.425,0.075,18,6),
        cylinder(0.01,0.5,1,12),conifer(),coverlet(),leaf_spray(),barrel_back(),round_pad(),cylinder(0.5,0.5,1,64),wheel_vase(),sham(),wrap_throw(),ceramic_bowl(),hood(),bent_spout(),botanical(),rosette(),arm_throw(),bolster(),foothill(),timberline_fir(),gable(),seat_pad(),seat_piping(),hand_towel(),latte_cup(),linen_fold(),high_country()]


comptime STEP=Float32(3.2)
comptime H=Float32(3.0)
comptime PLASTER=0xE4D8C6
comptime WALNUT=0x79503A
comptime CHAR=0x2E3238
comptime LINEN=0xEEE6D7
comptime BRICK=0x974E40
comptime TRIM=0x46464A
comptime SNOW=0xF3F6FF

def patch(mut m:NativeMesh,p:Vec3,n:Vec3,i:Int,j:Int,row:Int):
    m.positions.append(p.x);m.positions.append(p.y);m.positions.append(p.z)
    m.normals.append(n.x);m.normals.append(n.y);m.normals.append(n.z)
    if i>0 and j>0:
        var k=i*row+j
        for idx in [k-row-1,k-1,k,k-row-1,k,k-row]:
            m.indices.append(idx)


def wheel_vase() -> NativeMesh:
    # Revolve the ceramic shoulder, a curled lip and the dark recess behind it.
    var radius:List[Float32]=[0.001,0.208,0.275,0.37,0.459,0.494,0.499,0.481,0.428,0.344,0.219,0.151,0.144,0.162,0.164,0.128,0.112,0.127,0.003]
    var level:List[Float32]=[-0.5,-0.5,-0.476,-0.414,-0.304,-0.211,-0.139,-0.035,0.052,0.156,0.233,0.316,0.409,0.471,0.494,0.496,0.464,0.277,0.246]
    var m=NativeMesh()
    for i in range(33):
        var a=Float32(i)*PI/16
        for j in range(19):
            var u=min(18,j+1)
            var v=max(0,j-1)
            var dy=level[u]-level[v]
            var dr=radius[u]-radius[v]
            var n=Vec3(dy*sin(a),-dr,dy*cos(a)).normalized()
            patch(m,Vec3(sin(a)*radius[j],level[j],cos(a)*radius[j]),n,i,j,19)
    return m^


def barrel_back() -> NativeMesh:
    # Sweep a plump continuous section around the seat, rounding the two arm returns.
    var m=NativeMesh()
    for i in range(73):
        var t=Float32(i-36)/30
        var a=max(Float32(-1),min(Float32(1),t))*1.789
        var tip=(t-max(Float32(-1),min(Float32(1),t)))*PI*2.49
        var radial=Vec3(-cos(a),0,sin(a))
        var tangent=Vec3(sin(a),0,cos(a))
        var high=0.479-0.218*pow(abs(a)/1.79,Float32(2.31))
        for j in range(33):
            var phi=Float32(j)*PI/16
            var h=_puff(sin(phi),0.273)
            var r=_puff(cos(phi),0.273)
            var y=(h+1)*(high+0.47)*0.5-0.47
            var w=0.083*(1+0.064*cos(4*h)+0.014*sin(29*a))
            var p=radial*(0.415+0.017*y+r*w*cos(tip))+tangent*(w*sin(tip))+Vec3(0,y,0)
            var n=(radial*(_puff(cos(phi),1.727)*cos(tip))+tangent*(sin(tip)*abs(cos(phi)))+Vec3(0,_puff(sin(phi),1.727),0)).normalized()
            patch(m,p,n,i,j,33)
    return m^


def round_pad() -> NativeMesh:
    var m=NativeMesh()
    for i in range(57):
        var a=Float32(i)*PI/28
        var u=Vec3(cos(a),0,sin(a))
        for j in range(25):
            var t=Float32(j)*PI/24-PI/2
            var r=0.499*_puff(max(Float32(0),cos(t)),0.436)
            var y=0.499*_puff(sin(t),0.436)
            var dent=0.007*cos(a*19)*r
            var n=(u*_puff(cos(t),1.564)+Vec3(0,_puff(sin(t),1.564),0)).normalized()
            patch(m,u*(r+dent)+Vec3(0,y,0),n,i,j,25)
    return m^


def leaf_spray() -> NativeMesh:
    # Bow the terminal shoots in two directions. Local XY also supplies their leaf UVs.
    var m=NativeMesh()
    for i in range(4):
        var u=Float32(i)/3-0.5
        for j in range(4):
            var v=Float32(j)/3-0.5
            var z=0.047-0.391*u*u-0.27*v*v+0.183*u*v
            var normal=Vec3(0.782*u-0.183*v,0.54*v-0.183*u,1).normalized()
            m.positions.append(u);m.positions.append(v);m.positions.append(z)
            m.normals.append(normal.x);m.normals.append(normal.y);m.normals.append(normal.z)
            if i*j>0:
                var k=i*4+j
                for idx in [k-5,k-1,k,k-5,k,k-4]:
                    m.indices.append(idx)
    return m^


def conifer() -> NativeMesh:
    # Irregular, forked whorls with individual snow shelves and drooping tips.
    var m=NativeMesh()
    for i in range(316):
        var t=Float32(i)/316
        var a=Float32(i)*2.39996+0.249*rnd(i+441)
        var u=Vec3(sin(a),0,cos(a))
        var v=Vec3(cos(a),0,-sin(a))
        var r=(0.466-0.448*t)*(0.59+rnd(i)*0.41)
        var o=Vec3(0,t*0.85-0.355,0)
        for j in range(3):
            var sign=Float32(j-1)
            var end=o+(u+v*sign*0.19)*r*(1-abs(sign)*0.17)+Vec3(0,-0.179*r+rnd(i*42+j)*0.064,0)
            var mid=(o+end)*0.5+Vec3(0,0.039*(1-t)+0.006,0)
            var right=v*r*Float32(0.168 if j==1 else 0.121)
            # Offset tapering side sprays along the spine, lowering tips under the snow.
            for b in range(4):
                var hand=Float32(1 if b%2==0 else -1)
                var along=0.32+Float32(b)*0.137+0.08*rnd(13*i+b)
                var base=o+(end-o)*along+Vec3(0,r*0.068,0)
                var tip=base+u*r*(0.13+0.11*rnd(38*i+j+b))+v*hand*r*(0.17+0.123*rnd(62*i+b))+Vec3(0,r*(-0.21+0.161*rnd(76*i+b)),0)
                var basis=(u*0.52+v*hand*0.47+Vec3(0,0.84,0)).normalized()
                var idx=m.vertex_count()
                for p in [base,base+right*hand*1.103,tip]:
                    m.positions.append(p.x);m.positions.append(p.y);m.positions.append(p.z)
                    m.normals.append(basis.x);m.normals.append(basis.y);m.normals.append(basis.z)
                for l in [0,1,2]:
                    m.indices.append(idx+l)
            var k=m.vertex_count()
            for p in [o,mid+right,mid+Vec3(0,r*0.076,0),mid-right,end]:
                m.positions.append(p.x);m.positions.append(p.y);m.positions.append(p.z)
                var n=(u*0.34+Vec3(0,0.58+rnd(i+j)*0.4,0)+(p-mid)*3).normalized()
                m.normals.append(n.x);m.normals.append(n.y);m.normals.append(n.z)
            for l in [0,1,2,0,2,3,1,4,2,2,4,3]:
                m.indices.append(k+l)
    return m^


def sham_point(u:Float32,v:Float32,face:Float32) -> Vec3:
    # A sewn perimeter with pulled corners and gathers that decay toward the fill.
    var fu=1-u*u
    var fv=1-v*v
    var ex=1-abs(u)
    var ey=1-abs(v)
    var corner=u*v
    var fold=sin(31*v+5*u+3*sin(12*v)+6*ex)*exp(-6*ex)*fv
    var side=sin(45*u+5*v+3*sin(8*u)-9*ey)*exp(-7*ey)*fu
    var edge=min(ex,ey)
    var hem=exp(-2000*(edge-0.063)*(edge-0.063))
    var t=pow(max(Float32(0),fu*fv),Float32(0.391))
    var loft=t*(0.502+0.041*sin(u*5+v*4)-0.098*hem+0.018*sin(16*u+3*v))
    var x=0.497*u*(1-0.042*fv)+0.007*fold
    var y=0.497*v*(1-0.091*fu)+0.013*side+0.011*fold+0.015*corner
    var z=0.063*sin(5*u-3*v)*corner+0.028*sin(7*u+2*v)+0.053*fold+0.056*side
    return Vec3(x,y,z+face*loft)

def sham() -> NativeMesh:
    # Front and reverse share a single indexed, closed rim.
    var m=NativeMesh()
    comptime COLS=45
    comptime ROWS=33
    for sheet in range(2):
        var sign=Float32(1 if sheet==0 else -1)
        var ids=List[Int]()
        for i in range(COLS):
            var u=sin(Float32(i-22)*PI/44)
            for j in range(ROWS):
                var v=sin(Float32(j-16)*PI/32)
                var idx=i*ROWS+j
                if sheet==1 and (i==0 or i==COLS-1 or j==0 or j==ROWS-1):
                    ids.append(idx)
                else:
                    var p=sham_point(u,v,sign)
                    var dx=(sham_point(u+0.001,v,sign)-sham_point(u-0.001,v,sign))*500
                    var dy=(sham_point(u,v+0.001,sign)-sham_point(u,v-0.001,sign))*500
                    var n=dx.cross(dy).normalized()*sign
                    if i==0 or i==COLS-1 or j==0 or j==ROWS-1:
                        n=Vec3(u*u*u*u*u,v*v*v*v*v,0).normalized()
                    ids.append(m.vertex_count())
                    m.positions.append(p.x);m.positions.append(p.y);m.positions.append(p.z)
                    m.normals.append(n.x);m.normals.append(n.y);m.normals.append(n.z)
                if i*j>0:
                    var a=ids[idx-ROWS-1];var b=ids[idx-1];var c=ids[idx];var d=ids[idx-ROWS]
                    if sheet==0:
                        for k in [a,b,c,a,c,d]:
                            m.indices.append(k)
                    else:
                        for k in [a,d,b,b,d,c]:
                            m.indices.append(k)
    return m^

def wrap_point(t:Float32,v:Float32) -> Vec3:
    # Follow the same cloth as the duvet through both rolled sides. Local x
    # spans the width of the folded runner. Local yz use the duvet's scale.
    var shift=0.026*sin(3.4*v)+0.017*sin(10*v+3*t)+0.012*cos(8.1*t-2*v)
    var u=(0.432+0.277*t+shift)/1.987/0.611
    var p=cloth_point(u,v)
    var slope=min(Float32(1),max(Float32(0),(abs(v)-0.715)/0.14))
    var roll=0.052+0.016*cos(8.31*t+2.1*v)+0.011*sin(14.3*v+2*t)+0.006*cos(27*t-v*6)
    roll+=0.037*exp(-39*(t+0.819)*(t+0.819))
    return Vec3((0.277*t+shift)/0.62,p.y+roll*(1-slope)+0.051*slope,p.z+(0.008+roll*0.141)*slope*Float32(1 if v>0 else -1))

def wrap_throw() -> NativeMesh:
    var m=NativeMesh()
    for i in range(35):
        var u=Float32(i)/17-1
        for j in range(77):
            var v=Float32(j)/38-1
            var dx=(wrap_point(u+0.001,v)-wrap_point(u-0.001,v))*500
            var dz=(wrap_point(u,v+0.001)-wrap_point(u,v-0.001))*500
            patch(m,wrap_point(u,v),dz.cross(dx).normalized(),i,j,77)
    return m^


def ceramic_bowl() -> NativeMesh:
    # Double wall with a rolled rim, interior glaze and a flat foot.
    var r:List[Float32]=[0,0.22,0.279,0.351,0.425,0.484,0.50,0.497,0.479,0.457,0.389,0.298,0.154,0]
    var h:List[Float32]=[-0.49,-0.49,-0.42,-0.31,-0.107,0.26,0.435,0.49,0.489,0.293,-0.039,-0.235,-0.303,-0.309]
    var m=NativeMesh()
    for i in range(41):
        var a=Float32(i)*PI/20
        for j in range(len(r)):
            var lo=max(0,j-1);var hi=min(len(r)-1,j+1)
            var dr=r[hi]-r[lo];var dy=h[hi]-h[lo]
            patch(m,Vec3(sin(a)*r[j],h[j],cos(a)*r[j]),Vec3(dy*sin(a),-dr,dy*cos(a)).normalized(),i,j,len(r))
    return m^


def hood() -> NativeMesh:
    # Rectangular tapered extractor canopy, with a separate normal on each face.
    var m=NativeMesh()
    for i in range(4):
        var a=PI*(0.25+Float32(i)*0.5)
        var b=a+PI/2
        var p=Vec3(cos(a)*0.7071,-0.5,sin(a)*0.7071)
        var q=Vec3(cos(b)*0.7071,-0.5,sin(b)*0.7071)
        var r=Vec3(q.x*0.41,0.5,q.z*0.41)
        var n=(r-p).cross(q-p).normalized()
        for pt in [p,q,r,Vec3(p.x*0.41,0.5,p.z*0.41)]:
            m.positions.append(pt.x);m.positions.append(pt.y);m.positions.append(pt.z)
            m.normals.append(n.x);m.normals.append(n.y);m.normals.append(n.z)
        for idx in [0,2,1,0,3,2]:
            m.indices.append(i*4+idx)
    return m^


def bent_spout() -> NativeMesh:
    var m=NativeMesh()
    for i in range(29):
        var a=PI*Float32(i)/28
        for j in range(13):
            var b=PI*Float32(j)/6
            var n=Vec3(-cos(a)*cos(b),sin(a)*cos(b),sin(b))
            var p=Vec3(-0.447*cos(a),0.887*sin(a)-0.45,0)+Vec3(n.x*0.053,n.y*0.106,n.z*0.5)
            patch(m,p,Vec3(n.x*0.053,n.y*0.106,n.z*0.5).normalized(),i,j,13)
    return m^


def botanical() -> NativeMesh:
    var m=NativeMesh()
    for i in range(17):
        var t=Float32(i)/16
        var w=pow(max(Float32(0),sin(PI*t)),Float32(0.701))*(0.92+0.169*cos(7*t))
        for j in range(9):
            var u=Float32(j-4)/4
            var z=0.218*abs(u)*w+0.279*sin(t*PI)-0.17*t*t+0.031*abs(u)*cos(31*t)
            var n=Vec3(-0.385*u,0.302*t-0.63*cos(PI*t),1).normalized()
            patch(m,Vec3(u*w*0.5+0.086*sin(t*3.14),t-0.5,z),n,i,j,9)
    return m^


def rosette() -> NativeMesh:
    # Fibonacci phyllotaxis with overlapping, cupped petals.
    var m=NativeMesh()
    for k in range(18):
        var a=Float32(k)*2.39996
        var t=Float32(k)/17
        var u=Vec3(cos(a),0,sin(a))
        var v=Vec3(-sin(a),0,cos(a))
        var first=m.vertex_count()
        for i in range(5):
            var r=Float32(i)/4
            for j in range(5):
                var b=Float32(j-2)/2
                var w=0.032+(0.065+0.147*t)*sin(r*2.32)
                var radius=0.037*t+(0.103+0.429*t)*r*r
                var y=-0.371+(0.798-0.237*t)*r-0.131*r*r*t-0.126*r*b*b
                var p=u*(radius-0.105*b*b*r)+v*(w*b)+Vec3(0,y,0)
                var n=(u*(-1+0.942*r*t)+Vec3(0,0.074+r*(0.127+t),0)+v*(b*0.461)).normalized()
                m.positions.append(p.x);m.positions.append(p.y);m.positions.append(p.z)
                m.normals.append(n.x);m.normals.append(n.y);m.normals.append(n.z)
                if i*j>0:
                    var l=first+5*i+j
                    for index in [l-6,l-1,l,l-6,l,l-5]:
                        m.indices.append(index)
    return m^
