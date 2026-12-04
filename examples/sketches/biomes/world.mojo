"""The local region uses the Biomes terrain registry, one byte per cell."""
from std.math import floor, sin, cos
from flint.core.math import Vec3
from terrain.data import WIDTH, HEIGHT, DEPTH, original
from art.atlas import tile
from farming import WHEAT_BUSH
from terrain.shapes import geometry, occupied, facets, facet

comptime EDGE = 8
comptime COLS = (WIDTH + EDGE - 1) // EDGE
comptime ROWS = (DEPTH + EDGE - 1) // EDGE
comptime CELLS = WIDTH * DEPTH * HEIGHT
comptime WATER = 192
comptime GLASS = 191

def inside(x: Int, y: Int, z: Int) -> Bool:
    return 0 <= x < WIDTH and 0 <= y < HEIGHT and 0 <= z < DEPTH

def index(x: Int, y: Int, z: Int) -> Int:
    return (y * DEPTH + z) * WIDTH + x

def block(cells: Span[UInt8, _], x: Int, y: Int, z: Int) -> Int:
    if inside(x,y,z): return Int(cells[index(x,y,z)])
    return 0

def load_region[o: MutOrigin](cells: Span[UInt8, o]):
    for z in range(DEPTH):
        for x in range(WIDTH):
            for y in range(HEIGHT):
                cells[index(x,y,z)] = UInt8(original(x,y,z))

def shape(cells:Span[UInt8,_], x:Int,y:Int,z:Int) -> Int:
    if not inside(x,y,z) or cells[CELLS+index(x,y,z)]!=0: return 0
    return geometry(x,y,z)

def put[o:MutOrigin](cells:Span[UInt8,o], cell:Int, b:Int):
    cells[cell]=UInt8(b)
    cells[CELLS+cell]=1

def leaf(b: Int) -> Bool:
    return 129 <= b <= 131 or b == 155

def plant(b: Int) -> Bool:
    return (129 <= b < GLASS and not leaf(b)) or 203<=b<=207

def solid(b: Int) -> Bool:
    return b > 0 and b != WATER and not plant(b)

def offset(face: Int) -> SIMD[DType.int32, 4]:
    if face==0: return [1,0,0,0]
    if face==1: return [-1,0,0,0]
    if face==2: return [0,1,0,0]
    if face==3: return [0,-1,0,0]
    if face==4: return [0,0,1,0]
    return [0,0,-1,0]

def corner(face: Int, k: Int) -> Vec3:
    var u = Float32(Int(k == 1 or k == 2))
    var v = Float32(Int(k >= 2))
    if face==0: return Vec3(1,v,1-u)
    if face==1: return Vec3(0,v,u)
    if face==2: return Vec3(u,1,1-v)
    if face==3: return Vec3(u,0,v)
    if face==4: return Vec3(u,v,1)
    return Vec3(1-u,v,0)

def point(x:Int,y:Int,z:Int,b:Int,face:Int,k:Int) -> Vec3:
    var side=face%8
    var p = corner(side,k)
    if face>=8:
        var rect=facet(geometry(x,y,z),face//8-1)
        p=Vec3((Float32(rect[1])+p.x*Float32(rect[4]-rect[1]))/8,
               (Float32(rect[2])+p.y*Float32(rect[5]-rect[2]))/8,
               (Float32(rect[3])+p.z*Float32(rect[6]-rect[3]))/8)
    if plant(b):
        # Two crossed, double-sided cards for flowers and ground cover.
        var u = p.x if face==4 or face==5 else p.z
        p.x = .1+.8*u
        p.z = .1+.8*(u if face>=4 else 1-u)
        p.y *= .86
        if 203<=b<=207: p.y *= (.25+.25*Float32(min(3,b-203))) if b<207 else Float32(.25)
    elif b==WATER and p.y>0:
        p.y=.87
    return Vec3(Float32(x),Float32(y),Float32(z))+p

def uv(x:Int,y:Int,z:Int,b:Int,face:Int,k:Int) -> SIMD[DType.float32,2]:
    var material=193 if b==1 and (x+y+z)%2 else b
    if 203<=b<=207: material=128+(WHEAT_BUSH & 255)
    var t=tile(material,face%8)
    var u = Float32(Int(k==1 or k==2))
    var v = Float32(Int(k>=2))
    if b==WATER:
        u=(Float32(x%4)+u)/4
        v=(Float32(z%4)+1-v)/4
    return [(Float32(t%16*32)+4.5+23*u)/512, (Float32(t//16*32)+4.5+23*v)/1024]

trait FaceWriter:
    def face(mut self,x:Int,y:Int,z:Int,b:Int,side:Int,shade:UInt32): ...

def shading(cells:Span[UInt8,_],x:Int,y:Int,z:Int,side:Int) -> UInt32:
    # Sample the two tangent neighbors and their diagonal outside each corner.
    var n=offset(side)
    var packed=UInt32(0)
    for k in range(4):
        var p=corner(side,k)
        var sx=Int(2*p.x-1)
        var sy=Int(2*p.y-1)
        var sz=Int(2*p.z-1)
        var dx=x+Int(n[0])
        var dy=y+Int(n[1])
        var dz=z+Int(n[2])
        var a:Int
        var b:Int
        var c:Int
        if side<2:
            a=block(cells,dx,dy+sy,dz)
            b=block(cells,dx,dy,dz+sz)
            c=block(cells,dx,dy+sy,dz+sz)
        elif side<4:
            a=block(cells,dx+sx,dy,dz)
            b=block(cells,dx,dy,dz+sz)
            c=block(cells,dx+sx,dy,dz+sz)
        else:
            a=block(cells,dx+sx,dy,dz)
            b=block(cells,dx,dy+sy,dz)
            c=block(cells,dx+sx,dy+sy,dz)
        var shade=3 if solid(a) and solid(b) else Int(solid(a))+Int(solid(b))+Int(solid(c))
        packed|=UInt32(255-shade*19) << UInt32(k*8)
    return packed

def faces[W: FaceWriter](cells: Span[UInt8,_], cx:Int, cz:Int, mut out_mesh:W):
    for z in range(cz*EDGE,min(DEPTH,(cz+1)*EDGE)):
        for x in range(cx*EDGE,min(WIDTH,(cx+1)*EDGE)):
            for y in range(HEIGHT):
                var b=block(cells,x,y,z)
                if b==0 or 200<=b<=202: continue
                var iso=shape(cells,x,y,z)
                if iso>0:
                    for i in range(facets(iso)):
                        out_mesh.face(x,y,z,b,Int(facet(iso,i)[0])+8*(i+1),0xffffffff)
                    continue
                for side in range(6):
                    if plant(b):
                        if side!=2 and side!=3: out_mesh.face(x,y,z,b,side,0xffffffff)
                        continue
                    var delta=offset(side)
                    var nx=x+Int(delta[0])
                    var ny=y+Int(delta[1])
                    var nz=z+Int(delta[2])
                    if not inside(nx,ny,nz) and side!=2: continue
                    var neighbor=block(cells,nx,ny,nz)
                    if neighbor==0 or plant(neighbor) or neighbor>=200 or shape(cells,nx,ny,nz)>0 or ((neighbor==WATER or neighbor==GLASS) and b!=neighbor):
                        out_mesh.face(x,y,z,b,side,shading(cells,x,y,z,side))

def collides(cells: Span[UInt8,_], p:Vec3) -> Bool:
    if p.x<.26 or p.z<.26 or p.x>Float32(WIDTH)-.26 or p.z>Float32(DEPTH)-.26 or p.y<0: return True
    for z in range(Int(floor(p.z-.25)),Int(floor(p.z+.25))+1):
        for x in range(Int(floor(p.x-.25)),Int(floor(p.x+.25))+1):
            for y in range(Int(floor(p.y+.004)),Int(floor(p.y+1.70))+1):
                if not solid(block(cells,x,y,z)): continue
                var iso=shape(cells,x,y,z)
                if iso==0: return True
                for zz in range(max(0,Int(floor((p.z-.25-Float32(z))*8))),min(8,Int(floor((p.z+.25-Float32(z))*8))+1)):
                    for xx in range(max(0,Int(floor((p.x-.25-Float32(x))*8))),min(8,Int(floor((p.x+.25-Float32(x))*8))+1)):
                        for yy in range(max(0,Int(floor((p.y+.004-Float32(y))*8))),min(8,Int(floor((p.y+1.70-Float32(y))*8))+1)):
                            if occupied(iso,xx,yy,zz): return True
    return False

def forward(yaw:Float32,pitch:Float32) -> Vec3:
    return Vec3(sin(yaw)*cos(pitch),sin(pitch),cos(yaw)*cos(pitch))

def target_cell(cells:Span[UInt8,_], eye:Vec3, direction:Vec3) -> SIMD[DType.int32,2]:
    # Traverse voxel boundaries exactly; return the hit cell and the entry-side cell.
    var x=Int(floor(eye.x))
    var y=Int(floor(eye.y))
    var z=Int(floor(eye.z))
    var previous = -1
    var travel = Float32(0)
    var step=Array[Int,3](fill=1)
    var time=Array[Float32,3](fill=1e8)
    var stride=Array[Float32,3](fill=1e8)
    var origin:Array[Float32,3]=[eye.x,eye.y,eye.z]
    var ray:Array[Float32,3]=[direction.x,direction.y,direction.z]
    for a in range(3):
        if abs(ray[a])<.00001: continue
        step[a]=1 if ray[a]>0 else -1
        stride[a]=1/abs(ray[a])
        var edge=floor(origin[a])+Float32(Int(step[a]>0))
        time[a]=(edge-origin[a])/ray[a]
    while travel<=6:
        var b=block(cells,x,y,z)
        if b!=0 and b!=WATER:
            var iso=shape(cells,x,y,z)
            if iso==0: return [Int32(index(x,y,z)),Int32(previous)]
            # Traverse the same eighth-cell shape mask used by collision and geometry.
            var t=travel+.00004
            var far=min(Float32(6),min(time[0],min(time[1],time[2])))
            while t<far:
                var spot=eye+direction*t
                var local: Array[Float32,3]=[(spot.x-Float32(x))*8,(spot.y-Float32(y))*8,(spot.z-Float32(z))*8]
                if occupied(iso,Int(floor(local[0])),Int(floor(local[1])),Int(floor(local[2]))):
                    return [Int32(index(x,y,z)),Int32(previous)]
                var next=far
                for axis in range(3):
                    if abs(ray[axis])<.00001: continue
                    var edge=floor(local[axis])+Float32(Int(step[axis]>0))
                    next=min(next,t+(edge-local[axis])/(8*ray[axis]))
                t=max(t,next)+.00004
        previous=index(x,y,z) if inside(x,y,z) else -1
        var a=0
        if time[1]<time[a]: a=1
        if time[2]<time[a]: a=2
        travel=time[a]
        time[a]+=stride[a]
        if a==0: x+=step[a]
        elif a==1: y+=step[a]
        else: z+=step[a]
    return [-1,-1]
