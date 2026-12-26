"""Static density field for ambient cone sampling. Each run is count minus one, density."""
from std.math import abs, cos, sin, ceil, floor, sqrt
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
    var pigment: List[UInt32]

    def __init__(out self):
        self.pigment=List[UInt32](length=504*108*408, fill=0)
        self.field=List[UInt8](length=504*108*408, fill=0)

    def add(mut self,p: Vec3,dim: Vec3,angle: Vec3,kind: Int,rgb:Int):
        var ox=oriented(Vec3(1,0,0),angle)
        var oy=oriented(Vec3(0,1,0),angle)
        var oz=oriented(Vec3(0,0,1),angle)
        var center=(p+Vec3(42,4,34))*6
        var h=dim*3
        h=Vec3(max(h.x,Float32(0.49)), max(h.y,Float32(0.49)), max(h.z,Float32(0.49)))
        var a=ox*h.x; var b=oy*h.y; var c=oz*h.z
        var r=Vec3(abs(a.x)+abs(b.x)+abs(c.x),abs(a.y)+abs(b.y)+abs(c.y),abs(a.z)+abs(b.z)+abs(c.z))
        for iz in range(max(0,Int(floor(center.z-r.z))), min(408,Int(ceil(center.z+r.z)))):
            for iy in range(max(0,Int(floor(center.y-r.y))), min(108,Int(ceil(center.y+r.y)))):
                for ix in range(max(0,Int(floor(center.x-r.x))),min(504,Int(ceil(center.x+r.x)))):
                    var t=Vec3(Float32(ix)+0.5,Float32(iy)+0.5,Float32(iz)+0.5)-center
                    var x=t.dot(ox)/h.x;var y=t.dot(oy)/h.y;var z=t.dot(oz)/h.z
                    if max(abs(x),max(abs(y),abs(z)))>1:
                        continue
                    if (kind==3 or kind==11) and x*x+y*y+z*z>1:
                        continue
                    if (kind==2 or kind==4 or kind==5 or kind==10) and x*x+z*z>1:
                        continue
                    var index=(iz*108+iy)*504+ix
                    self.field[index]=255
                    self.pigment[index]=UInt32(rgb)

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

    def trace(self,origin:Vec3,step:Vec3,n:Int) -> Int:
        # Fixed-length steps shorter than a voxel. -1 escapes the volume, -2 reaches the cap.
        var p=origin
        for _ in range(n):
            p=p+step
            if p.x<0 or p.x>=504 or p.y<0 or p.y>=108 or p.z<0 or p.z>=408:
                return -1
            var k=(Int(p.z)*108+Int(p.y))*504+Int(p.x)
            if self.field[k]!=0:
                return k
        return -2

    @staticmethod
    def cell(i:Int) -> Int:
        return (i//(504*108*2)*54+(i//504)%108//2)*252+(i%504)//2

    @staticmethod
    def ray(i:Int,count:Int) -> Vec3:
        var a=Float32(i)*2.39996323
        var y=(Float32(i)+0.5)*2/Float32(count)-1
        var r=sqrt(max(Float32(0),1-y*y))
        return Vec3(r*sin(a),y,r*cos(a))*0.871

    @staticmethod
    def quantize(t:Float32) -> UInt8:
        return UInt8(min(Float32(255),sqrt(max(Float32(0),t))*217+0.5))

    @staticmethod
    def tint(rgb: UInt32, power:Vec3) -> Vec3:
        var r=Float32((rgb>>16)&255)/255
        var g=Float32((rgb>>8)&255)/255
        var b=Float32(rgb&255)/255
        return Vec3(r*r*power.x,g*g*power.y,b*b*power.z)

    def bounce(self, mut power:List[Vec3]):
        # Scatter once more from lit surfaces, with a fresh buffer so the
        # order of traversal cannot feed the same transport step back on itself.
        var returned=List[Vec3](length=len(power),fill=Vec3())
        var dirs=List[Vec3]()
        for s in range(22):
            dirs.append(Self.ray(s,22))
        for i in range(len(power)):
            var flux=power[i]
            if flux.x+flux.y+flux.z<0.043:
                continue
            var origin=Vec3(Float32(i%252*2+1),Float32((i//252)%54*2+1),Float32(i//(252*54)*2+1))
            for d in dirs:
                var src=origin+d*1.83
                var j=self.trace(src,d,36)
                if j<0 or Self.cell(j)==i:
                    continue
                var delta=Vec3(Float32(j%504)+0.5,Float32((j//504)%108)+0.5,Float32(j//(504*108))+0.5)-origin
                # Skip other voxels on the same sheet, and paths that
                # immediately terminate inside an adjacent solid.
                if delta.dot(delta)<11.3:
                    continue
                var f=Self.cell(j)
                returned[f]=returned[f]+Self.tint(self.pigment[j],flux)*0.057
        for i in range(len(power)):
            power[i]=power[i]+returned[i]

    def daylight(self, rooms:List[Vec3], mut sky:List[Vec3]):
        # A collimated beam per top voxel in the renderer's sun direction.
        var sun=Vec3(-0.56,-1,-0.44).normalized()*0.87
        for z in range(408):
            for x in range(504):
                var j=self.trace(Vec3(Float32(x)+0.5,107.99,Float32(z)+0.5),sun,158)
                if j>=0:
                    var f=Self.cell(j)
                    sky[f]=sky[f]+Self.tint(self.pigment[j],Vec3(0.255,0.182,0.118))
        # Integrate the diffuse sky over each glass opening. A reverse ray
        # tests shading from balconies, side walls and the opposite building.
        comptime N=4096
        var samples=List[Vec3]()
        for i in range(N):
            var ray=Self.ray(i,N)
            samples.append(Vec3(ray.x,ray.y,abs(ray.z)))
        for k in range(len(rooms)//2):
            var base=rooms[2*k]
            var dim=rooms[2*k+1]
            var side=Float32(1 if dim.y>0 else -1)
            var panes=2 if dim.z>9 else 1
            var w=dim.z/Float32(panes)
            for pane in range(panes):
                var mid=base.x-dim.z*0.5+(Float32(pane)+0.5)*w
                for i in range(N):
                    var d=samples[i]
                    if d.z<0.08:
                        continue
                    var u=(Float32((i*1597)%N)+0.5)/N
                    var v=(Float32((i*947)%N)+0.5)/N
                    var source=Vec3(mid+(u-0.5)*w*0.655,base.y+0.147+2.209*v,base.z+dim.y)
                    var p=(source+Vec3(42,4,34))*6
                    var inward=Vec3(d.x,d.y,-d.z*side)
                    var j=self.trace(p,inward,74)
                    if j<0:
                        continue
                    var weight=Float32(0.54) if d.y>0 else Float32(1)
                    if self.trace(p,inward*(-1),64)>=0:
                        weight*=0.34
                    var illumination=Vec3(1,0.986,0.959)*(weight*d.z*w*Float32(43.0/N))
                    var f=Self.cell(j)
                    sky[f]=sky[f]+Self.tint(self.pigment[j],illumination)

    def indirect(self,lights:List[Vec3],rooms:List[Vec3],mut b:BlobWriter):
        # Scatter lamp power onto the first diffuse surface in each direction.
        # A second ray set gathers that surface radiance into half-metre probes.
        var energy=List[Vec3](length=252*54*204,fill=Vec3())
        var rays=List[Vec3]()
        comptime SAMPLES=3072
        for i in range(SAMPLES):
            rays.append(Self.ray(i,SAMPLES))
        var offset=Vec3(42,4,34)
        for k in range(len(lights)//2):
            var src=(lights[k*2]+offset)*6
            var flux=lights[k*2+1]*(Float32(113.09734)/Float32(SAMPLES))
            for d in rays:
                var j=self.trace(src,d,53)
                if j>=0:
                    var rgb=self.pigment[j]
                    var r=Float32((rgb>>16)&255)/255
                    var g=Float32((rgb>>8)&255)/255
                    var bl=Float32(rgb&255)/255
                    var tint=Vec3(r*r*flux.x,g*g*flux.y,bl*bl*flux.z)
                    energy[Self.cell(j)]=energy[Self.cell(j)]+tint
        self.bounce(energy)
        var daylight=List[Vec3](length=len(energy),fill=Vec3())
        self.daylight(rooms,daylight)
        self.bounce(daylight)
        comptime GATHER=64
        var dirs=List[Vec3]()
        for i in range(GATHER):
            dirs.append(Self.ray(i,GATHER))
        for z in range(136):
            var strip=List[Vec3]()
            for y in range(36):
                for x in range(168):
                    var p=Vec3(Float32(x*3)+1.5,Float32(y*3)+1.5,Float32(z*3)+1.5)
                    var col=Vec3()
                    var sun=Vec3()
                    var sky=Float32(0)
                    for d in dirs:
                        var j=self.trace(p,d,56)
                        if j>=0:
                            var hit=Self.cell(j)
                            var e=energy[hit]
                            var solar=daylight[hit]
                            sun=sun+solar*(1/(1+solar.x*0.229))
                            col=col+e*(1/(1+e.x*0.229))
                        elif d.y>0:
                            sky+=d.y
                    col=col*(1/Float32(GATHER))
                    strip.append(sun*(1/Float32(GATHER)))
                    b.u8(Self.quantize(col.x))
                    b.u8(Self.quantize(col.y))
                    b.u8(Self.quantize(col.z))
                    b.u8(UInt8(min(Float32(255),sky*Float32(4.6*255/GATHER))))
            # Two equal Y slabs per Z slice fit on WebGL 2 implementations
            # with only 256 texels per 3D axis and avoid a 17th sampler.
            for l in strip:
                b.u8(Self.quantize(l.x))
                b.u8(Self.quantize(l.y))
                b.u8(Self.quantize(l.z))
                b.u8(0)
        print("Sun and lamp transport, two diffuse bounces, gather rays",GATHER)
        print("Indirect light probes",168*36*136,"lamp rays",len(lights)//2*SAMPLES)
