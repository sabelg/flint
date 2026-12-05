from std.math import sqrt, floor
from flint.core.math import Vec3
from world import WIDTH, DEPTH, HEIGHT, WATER, CELLS, block, collides, solid, forward, target_cell, index, put
from terrain.data import SPAWN_X, SPAWN_Y, SPAWN_Z

struct Walker(Copyable, Movable):
    var feet: Vec3
    var yaw: Float32
    var pitch: Float32
    var velocity: Float32

    def __init__(out self):
        self.feet=Vec3(Float32(SPAWN_X)+.5,Float32(SPAWN_Y)+.01,Float32(SPAWN_Z)+.5)
        self.yaw=1.82
        self.pitch= -.08
        self.velocity=0

    def eye(self) -> Vec3:
        return self.feet + Vec3(0,1.52,0)

    def aim(self, cells:Span[UInt8,_]) -> SIMD[DType.int32,2]:
        return target_cell(cells,self.eye(),forward(self.yaw,self.pitch))

    def move(mut self,cells:Span[UInt8,_],dt:Float32,right:Float32,ahead:Float32,jump:Bool):
        var elapsed=min(Float32(.1),max(Float32(0),dt))
        var facing=forward(self.yaw,0)
        var across=Vec3(facing.z,0,-facing.x)
        var desired=(facing*ahead+across*right)*(4.5/max(Float32(1),sqrt(right*right+ahead*ahead)))
        var wet=block(cells,Int(self.feet.x),Int(self.feet.y+.2),Int(self.feet.z))==WATER
        if wet: desired=desired*.7
        if jump and (wet or collides(cells,self.feet-Vec3(0,.06,0))):
            self.velocity=4.4 if wet else 7.4
        # Small swept steps keep collision stable across different frame rates.
        while elapsed>.00001:
            var h=min(Float32(1.0/90.0),elapsed)
            elapsed-=h
            self.velocity=max(Float32(-18),self.velocity-Float32(5 if wet else 20)*h)
            for axis in range(2):
                var delta=Vec3(desired.x*h,0,0) if axis==0 else Vec3(0,0,desired.z*h)
                if not collides(cells,self.feet+delta): self.feet=self.feet+delta
            var dy=self.velocity*h
            if collides(cells,self.feet+Vec3(0,dy,0)):
                # Snap to the exact face after contact, including the floor of the crop.
                var lo=Float32(0)
                var hi=Float32(1)
                for _ in range(8):
                    var mid=(lo+hi)*.5
                    if collides(cells,self.feet+Vec3(0,dy*mid,0)): hi=mid
                    else: lo=mid
                self.feet.y+=dy*lo
                self.velocity=0
            else: self.feet.y+=dy

def can_place(cells:Span[UInt8,_], cell:Int, p:Walker) -> Bool:
    if cell<0 or cell>=CELLS or (cells[cell]!=0 and cells[cell]!=WATER): return False
    var x=Float32(cell%WIDTH)
    var y=Float32(cell//(WIDTH*DEPTH))
    var z=Float32(cell//WIDTH%DEPTH)
    return not (p.feet.x+.25>x and p.feet.x-.25<x+1 and p.feet.y+1.70>y and p.feet.y+.004<y+1 and p.feet.z+.25>z and p.feet.z-.25<z+1)

def mine[o:MutOrigin,i:MutOrigin](cells:Span[UInt8,o],bag:Span[Int32,i], cell:Int) -> Int:
    if cell<0 or cell>=CELLS: return -1
    var b=Int(cells[cell])
    if b==0 or b==6 or b==WATER or b>=200: return -1
    bag[b]+=1
    put(cells,cell,0)
    return cell

def place[o:MutOrigin,i:MutOrigin](cells:Span[UInt8,o],bag:Span[Int32,i], cell:Int,b:Int,p:Walker) -> Int:
    if b<=0 or b>=len(bag) or bag[b]<=0 or not can_place(cells,cell,p): return -1
    bag[b]-=1
    put(cells,cell,b)
    return cell

def touches(cx:Int,cz:Int,cell:Int) -> Bool:
    var x=cell%WIDTH
    var z=cell//WIDTH%DEPTH
    from world import EDGE
    return (cx==x//EDGE and cz*EDGE-1<=z<=(cz+1)*EDGE) or (cz==z//EDGE and cx*EDGE-1<=x<=(cx+1)*EDGE)

# The three reserved terrain bytes form the occupied footprint of a finished station.
comptime BENCH=200

def bench_start(cells:Span[UInt8,_], cell:Int) -> Int:
    if cell<0 or cell>=CELLS: return -1
    var part=Int(cells[cell])-BENCH
    if part<0 or part>=3: return -1
    var first=cell-part*WIDTH
    if first<0 or first+2*WIDTH>=CELLS: return -1
    for j in range(3):
        if Int(cells[first+j*WIDTH])!=BENCH+j: return -1
    return first

def assemble[o:MutOrigin,i:MutOrigin](cells:Span[UInt8,o],bag:Span[Int32,i],start:Int,p:Walker) -> Bool:
    from blueprints import workbench_block, WORKBENCH_LENGTH
    if start<0 or start>=CELLS or start//WIDTH%DEPTH+WORKBENCH_LENGTH>DEPTH: return False
    var material=workbench_block(0,0,0)
    if bag[material]<WORKBENCH_LENGTH: return False
    for j in range(WORKBENCH_LENGTH):
        var cell=start+j*WIDTH
        if cell<WIDTH*DEPTH or not can_place(cells,cell,p) or not solid(Int(cells[cell-WIDTH*DEPTH])): return False
    for j in range(WORKBENCH_LENGTH):
        put(cells,start+j*WIDTH,BENCH+j)
    bag[material]-=WORKBENCH_LENGTH
    return True
