"""Metric scene compiler for the Flint v37 Aspen WebGPU walkthrough."""
from std.math import sin, cos, sqrt, atan2, abs, floor
from flint.core.math import Vec3, Vec2
from flint.core.serial import BlobReader, BlobWriter
from flint.platform.os import read_bytes, write_file_durable
from flint.assets.model import NativeMesh
from flint.assets.meshlet import weld_positions
from flint.procedural.shapes import box, sphere, cylinder, torus
from flint.assets.retopo_bake import inspect_mesh_topology
from flint.procedural.part_mating import check_assembly_mating, MatingContract, translate_mesh
from flint.render.unrender_fit import solve_camera_from_vanishing_points, project_world_to_pixel, fit_light_basis_nnls, fit_aerial_extinction, audit_walk_clearance

comptime PI=Float32(3.14159265)
comptime A=Float32(0.57595865)
comptime N=869
comptime OAK=0x935632
comptime CEDAR=0x77412B
comptime INK=0x292C2B
comptime IVORY=0xE4DAC3
comptime BRASS=0xC59B56
comptime FIR=0x22483B

def rnd(i:Int)->Float32:
    var v=UInt32(i+20000001)*0x45d9f3b
    v=(v^(v>>16))*0x45d9f3b
    return Float32((v^(v>>16))&65535)/65535

def turn(x:Float32,z:Float32,a:Float32)->Vec3:
    return Vec3(x*cos(a)-z*sin(a),0,x*sin(a)+z*cos(a))

def polo_mesh() -> NativeMesh:
    # Two draped panels share a collar, sloping shoulders and a tapered hem.
    # Width stations explicitly include both sides of the sleeve undercut.
    var mesh=NativeMesh()
    var stations:List[Float32]=[-0.5,-0.438,-0.365,-0.328,-0.315,-0.237,-0.156,-0.079,0,0.079,0.156,0.237,0.315,0.328,0.365,0.438,0.5]
    for face in range(2):
        var side=Float32(1 if face==0 else -1)
        for i in range(len(stations)):
            var x=stations[i]
            var u=abs(x)
            var upper=0.492-0.31*u-max(Float32(0),u-0.327)*1.085
            var lower=Float32(-0.5 if u<0.328 else 0.055+0.44*(u-0.328))
            for j in range(7):
                var f=Float32(j)/6
                var y=lower+(upper-lower)*f
                var fold=sin(37*x+f*1.31)
                var front=0.293+0.146*fold+0.041*sin(87*x-f*0.82)
                mesh.positions.append(x*(1-0.057*sin(f*PI)))
                mesh.positions.append(y)
                mesh.positions.append(side*front)
                mesh.normals.append(-0.28*cos(37*x+f*1.31))
                mesh.normals.append(f*f*0.21)
                mesh.normals.append(side)
                var k=(face*17+i)*7+j
                if i>0 and j>0:
                    for id in [k-8,k-1,k,k-8,k,k-7]:mesh.indices.append(id)
    for a in range(119):
        for step in [1,7]:
            if step==1 and (a%7==6 or (a//7!=0 and a//7!=16)):continue
            if step==7 and (a//7==16 or (a%7!=0 and a%7!=6)):continue
            var b=a+step
            for id in [a,b,b+119,b+119,a+119,a]:mesh.indices.append(id)
    return mesh^

def tube_slide() -> NativeMesh:
    # A swept tube opens into a low half-pipe. The close-spaced rings form
    # coupling flanges, with rolled lips at each end of the chute.
    var mesh=NativeMesh()
    for j in range(65):
        var u=Float32(j)/64
        var t=min(Float32(1),u*1.24)
        var h=2.206-1.526*t*t*(3-2*t)
        var slope= -1.526*6*t*(1-t)*1.24/3.68
        var ny=1/sqrt(1+slope*slope)
        var open_factor=min(Float32(1),max(Float32(0),(u-0.664)*5.65))
        var span=PI*(1-0.49*open_factor)
        for i in range(33):
            var a=Float32(i-16)*span/16
            var r=Float32(0.451 if (j%12==0 and j<46) or j==64 else 0.414)
            if i==0 or i==32:r+=0.016*open_factor
            var x=sin(a)
            var y= -cos(a)*ny
            var z= -slope*y
            mesh.positions.append(r*x)
            mesh.positions.append(h+r*y)
            mesh.positions.append(0.736+3.68*u+r*z)
            mesh.normals.append(x)
            mesh.normals.append(y)
            mesh.normals.append(z)
            if i>0 and j>0:
                var k=j*33+i
                for ix in [k-34,k-33,k,k-34,k,k-1]:mesh.indices.append(ix)
    return mesh^

def audit() raises:
    # Metric doorway, 1.28 m opening, 2.37 m lintel clearance.
    var left=box(1.8,2.37,0.16)
    var right=box(1.8,2.37,0.16)
    var cap=box(4.88,0.45,0.16)
    translate_mesh(left,Vec3(-1.54,1.185,0))
    translate_mesh(right,Vec3(1.54,1.185,0))
    translate_mesh(cap,Vec3(0,2.595,0))
    var parts:List[NativeMesh]=[left^,right^,cap^]
    for i in range(len(parts)):
        ref mesh=parts[i]
        var weld=weld_positions(mesh)
        for j in range(len(mesh.indices)):mesh.indices[j]=weld[0][mesh.indices[j]]
    var names:List[String]=["left","right","header"]
    var joints:List[MatingContract]=[MatingContract.flush("left","header"),MatingContract.flush("right","header")]
    var fit=check_assembly_mating(parts,names,joints)
    var path:List[Vec3]=[Vec3(0,0,1.6),Vec3(0,0,-2.3)]
    var walk=audit_walk_clearance(path,parts,names)
    if not fit.passed or not walk.passed or not inspect_mesh_topology(parts[0]).watertight:
        raise Error("door assembly failed fit, topology or clearance")
    var aim=solve_camera_from_vanishing_points(Vec2(-340,360),Vec2(1490,360),1280,720)
    if not aim[0] or not project_world_to_pixel(aim[1],Vec3(0,1,-12))[0]:
        raise Error("invalid camera")
    print("Assembly, clearance, projection",walk.samples_checked,aim[1].fov_y_deg)

@fieldwise_init
struct Instance(Copyable,ImplicitlyCopyable,Movable):
    var p: Vec3
    var size: Vec3
    var angle: Vec3
    var rgb:Int
    var mat:Int
    var kind:Int
    var arg:Float32

struct Site(Movable):
    var ground:List[Float32]
    var items:List[Instance]
    var coll:List[Float32]
    var views:List[Float32]
    var water:List[Float32]
    var origin:Vec3
    var rot:Float32
    var homes:Int

    def __init__(out self,mut r:BlobReader):
        self.ground=List[Float32](capacity=N*N)
        for _ in range(N*N):
            var lo=Int(r.u8())
            self.ground.append(Float32(lo+Int(r.u8())*256)/24-450)
        self.items=List[Instance]()
        self.coll=List[Float32]()
        self.views=List[Float32]()
        self.water=List[Float32]()
        self.rot=0
        self.origin=Vec3()
        self.homes=0

    def height(self,x:Float32,z:Float32)->Float32:
        var u=max(Float32(100),min(Float32(767.99),250+x*0.5))
        var v=max(Float32(100),min(Float32(767.99),378+z*0.5))
        var k=Int(u)+N*Int(v)
        u-=floor(u);v-=floor(v)
        var y=self.ground[k]
        if u+v<=1:
            return y+(self.ground[k+1]-y)*u+(self.ground[k+N]-y)*v
        y=self.ground[k+N+1]
        return y+(self.ground[k+N]-y)*(1-u)+(self.ground[k+1]-y)*(1-v)

    def lot(mut self,x:Float32,z:Float32,w:Float32,d:Float32,a:Float32,level:Float32=-999):
        self.rot=a
        var y=self.height(x,z) if level < -900 else level
        self.origin=Vec3(x,y+0.14,z)
        var radius=Int((w+d)*0.25)+4
        for j in range(Int(z*0.5)+378-radius,Int(z*0.5)+379+radius):
            for i in range(Int(x*0.5)+250-radius,Int(x*0.5)+251+radius):
                var p=turn(Float32(i-250)*2-x,Float32(j-378)*2-z,-a)
                var f=min(Float32(1),max(Float32(0),max(abs(p.x)-w/2,abs(p.z)-d/2)*0.33))
                self.ground[j*N+i]=self.ground[j*N+i]*f+y*(1-f)

    def pos(self,x:Float32,y:Float32,z:Float32)->Vec3:
        return self.origin+turn(x,z,self.rot)+Vec3(0,y,0)

    def volume(mut self,x:Float32,y:Float32,z:Float32,w:Float32,h:Float32,d:Float32,t:Int=0,a:Float32=0):
        var p=self.pos(x,y,z)
        for q in [p.x,p.y,p.z,w,h,d,self.rot+a,Float32(t)]:self.coll.append(q)

    def put(mut self,x:Float32,y:Float32,z:Float32,w:Float32,h:Float32,d:Float32,c:Int,m:Int=0,k:Int=0,a:Float32=0,b:Float32=0,r:Float32=0,arg:Float32=0):
        var parameter=self.origin.y+3.78 if m==27 else arg
        self.items.append(Instance(self.pos(x,y,z),Vec3(w,h,d),Vec3(self.rot+a,b,r),c,m,k,parameter))

    def solid(mut self,x:Float32,y:Float32,z:Float32,w:Float32,h:Float32,d:Float32,c:Int,m:Int=0,k:Int=0,a:Float32=0):
        self.put(x,y,z,w,h,d,c,m,k,a)
        self.volume(x,y,z,w,h,d,0,a)

    def floor_at(mut self,x:Float32,y:Float32,z:Float32,w:Float32,d:Float32,c:Int,m:Int=1):
        self.put(x,y-0.105,z,w,0.21,d,c,22 if m==1 else m)
        self.volume(x,y,z,w,0,d,1)

    def beam(mut self,x:Float32,y:Float32,z:Float32,u:Float32,v:Float32,t:Float32,w:Float32,c:Int,m:Int=1,k:Int=0):
        var diff=Vec3(u-x,v-y,t-z)
        self.put((x+u)/2,(y+v)/2,(z+t)/2,w,diff.length(),w,c,m,k,atan2(-diff.x,diff.z),atan2(sqrt(diff.x*diff.x+diff.z*diff.z),diff.y))

    def view(mut self,group:Int,num:Int,x:Float32,y:Float32,z:Float32,a:Float32,pitch:Float32=0,info:Float32=0):
        var p=self.pos(x,y,z)
        for q in [Float32(group),Float32(num),p.x,p.y,p.z,self.rot+a,pitch,info]:
            self.views.append(q)

    def grade_landings(mut self):
        # Carve a continuous, drainable strip in front of ground galleries.
        # Some mapped slopes rise by nearly 3 m between a pair of wings.
        # Extend the lower apron so high ground cannot swallow a landing.
        for k in range(0,len(self.coll),8):
            if self.coll[k+7]!=1 or self.coll[k+1]>3 or self.coll[k+5]<1.8 or self.coll[k+5]>1.84:continue
            var x=self.coll[k]
            var z=self.coll[k+2]
            var y=self.coll[k+1]
            var half=self.coll[k+3]*0.5
            var radius=Int(half*0.5+12)
            for j in range(Int(z/2)+378-radius,Int(z/2)+379+radius):
                for i in range(Int(x/2)+250-radius,Int(x/2)+251+radius):
                    var q=turn(Float32(i-250)*2-x,Float32(j-378)*2-z,-self.coll[k+6])
                    if q.z< -1.8 or q.z>21:continue
                    var along=max(Float32(0),abs(q.x)-half-0.25)
                    var across=max(Float32(0),q.z-4.55)
                    var cap=y-0.111+0.284*along+0.213*across
                    if along<12:self.ground[j*N+i]=min(self.ground[j*N+i],cap)
        # Seats the last tread even where an adjacent footprint was graded later.
        for k in range(0,len(self.coll),8):
            if self.coll[k+7]!=2:continue
            var x=self.coll[k]
            var z=self.coll[k+2]
            var y=self.coll[k+1]
            for j in range(Int(z/2)+373,Int(z/2)+384):
                for i in range(Int(x/2)+245,Int(x/2)+256):
                    var p=turn(Float32(i-250)*2-x,Float32(j-378)*2-z,-self.coll[k+6])
                    if abs(p.z)<2.88 and abs(p.x)<5.9:
                        self.ground[j*N+i]=min(self.ground[j*N+i],y-0.123)

    def canopy(self,mut b:BlobWriter):
        # Static sky occlusion from tree crowns and planting beds. Integrate
        # overlapping kernels once per export, independently of sun direction.
        comptime side=1536
        comptime density=Float32(side)/1336
        var field=List[UInt8](length=side*side,fill=0)
        for t in self.items:
            if t.mat!=10:continue
            var x=(t.p.x+300)*density-0.5
            var z=(t.p.z+556)*density-0.5
            var r=max(Float32(1.49),t.size.x*density*0.592)
            var weight=Float32(0.38 if t.arg<3 else 0.119)
            var rad=Int(r)+2
            for v in range(max(0,Int(z)-rad),min(side,Int(z)+rad)):
                var dz=Float32(v)-z
                for u in range(max(0,Int(x)-rad),min(side,Int(x)+rad)):
                    var dx=Float32(u)-x
                    var f=1-(dx*dx+dz*dz)/(r*r)
                    if f<=0:continue
                    var k=v*side+u
                    var value=Float32(field[k])
                    field[k]=UInt8(value+(255-value)*f*f*weight+0.5)
        b.u32(UInt32(side))
        for q in field:b.u8(q)

    def save(self,path:String) raises:
        if self.homes!=196:raise Error("incorrect home count")
        var b=BlobWriter()
        b.begin(0x37464741,3)
        var basis:List[List[Float32]]=[[1,0.78,0.53],[0.4,0.61,1]]
        var target:List[Float32]=[1.08,0.97,0.85]
        var light=fit_light_basis_nnls(basis,target)
        b.vec3(Vec3(light.weights[0],light.weights[1],fit_aerial_extinction(1,0.936,1500,0.62).extinction_beta))
        for t in self.ground:
            var val=Int((t+450)*24+0.5)
            b.u8(UInt8(val&255));b.u8(UInt8(val>>8))
        b.u32(UInt32(len(self.coll)))
        for t in self.coll:b.f32(t)
        b.u32(UInt32(len(self.views)))
        for t in self.views:b.f32(t)
        b.u32(UInt32(len(self.water)))
        for t in self.water:b.f32(t)
        var meshes:List[NativeMesh]=[box(),cylinder(0.5,0.5,1,12),sphere(0.5,8),box(1,1,1,0.11),cylinder(0.03,0.5,1,12),torus(0.445,0.055,24,6)]
        var plane=box()
        plane.positions=[-0.5,-0.5,0,0.5,-0.5,0,0.5,0.5,0,-0.5,0.5,0]
        plane.normals=[0,0,1,0,0,1,0,0,1,0,0,1]
        plane.indices=[0,1,2,0,2,3]
        meshes.append(plane^)
        meshes.append(tube_slide())
        var polo=polo_mesh()
        if not inspect_mesh_topology(polo).watertight:raise Error("unsealed sleeve or collar")
        meshes.append(polo^)
        meshes.append(cylinder(0.7071,0.035,1,4,False))
        meshes.append(cylinder(0.033,0.5,1,8,False))
        b.u32(UInt32(len(meshes)))
        for k in range(len(meshes)):
            ref mesh=meshes[k]
            b.u32(UInt32(mesh.vertex_count()));b.u32(UInt32(len(mesh.indices)))
            for i in range(mesh.vertex_count()):
                for j in range(3):b.f32(mesh.positions[i*3+j])
                for j in range(3):b.f32(mesh.normals[i*3+j])
            for idx in mesh.indices:b.u32(UInt32(idx))
            var count=0
            for t in self.items:
                if t.kind==k:count+=1
            b.u32(UInt32(count))
            for t in self.items:
                if t.kind!=k:continue
                if min(t.size.x,min(t.size.y,t.size.z))<=0:
                    print("bad shape",t.size.x,t.size.y,t.size.z)
                    raise Error("invalid dimension")
                b.vec3(t.p);b.f32(Float32(t.mat));b.vec3(t.size);b.f32(Float32(t.rgb));b.vec3(t.angle);b.f32(t.arg)
        self.canopy(b)
        b.end()
        print("Flint v37",len(self.items),"instances",len(self.views)//8,"places",len(self.coll)//8,"collision primitives")
        if not write_file_durable(path,b.data):raise Error("write failed")
