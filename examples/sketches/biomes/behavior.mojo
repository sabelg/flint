"""Flint WASM game simulation and editable terrain mesh uploads."""
from flint.core.math import Vec3
from flint.sketch.browser import state_get, state_set, state_get_int, state_set_int, key_down, find_draw, set_position, set_rotation, copy_material
from flint.sketch.browser_geometry import create_mesh, remove_mesh, set_positions, set_uvs, set_triangle, set_vertex_colors
from flint.sketch.browser_textures import clone_albedo_texture, set_albedo_texture
from water import ripple
from flint.sketch.browser_storage import persistent_bytes, CAPACITY
from world import WIDTH, HEIGHT, DEPTH, CELLS, COLS, ROWS, FaceWriter, faces, load_region, point, uv, put, collides
from player import Walker, mine, place, assemble, bench_start, touches
from blueprints import lumber_for_log, LUMBER_YIELD


def bag() -> Span[Int32, MutAnyOrigin]:
    return Span(unsafe_ptr=persistent_bytes().unsafe_ptr().unsafe_offset(CELLS*2).unsafe_bitcast[Int32](),length=256)

@fieldwise_init
struct Count(FaceWriter):
    var total:Int
    def face(mut self,x:Int,y:Int,z:Int,b:Int,side:Int,shade:UInt32):
        self.total+=1

@fieldwise_init
struct Upload(FaceWriter):
    var draw:Int
    var count:Int
    def face(mut self,x:Int,y:Int,z:Int,b:Int,side:Int,shade:UInt32):
        var xyz=Array[Float32,12](fill=0)
        var uvs=Array[Float32,8](fill=0)
        var tint=Array[UInt8,16](fill=255)
        for k in range(4):
            for c in range(3): tint[4*k+c]=UInt8((shade >> UInt32(k*8)) & 255)
            var p=point(x,y,z,b,side,k)
            xyz[3*k]=p.x
            xyz[3*k+1]=p.y
            xyz[3*k+2]=p.z
            var tex=uv(x,y,z,b,side,k)
            uvs[2*k]=tex[0]
            uvs[2*k+1]=tex[1]
        var first=self.count*4
        _=set_positions(self.draw,first,Span(xyz))
        _=set_uvs(self.draw,first,Span(uvs))
        _=set_vertex_colors(self.draw,first,Span(tint))
        _=set_triangle(self.draw,2*self.count,first,first+1,first+2)
        _=set_triangle(self.draw,2*self.count+1,first,first+2,first+3)
        self.count+=1

def redraw(i:Int):
    var cells=persistent_bytes()
    var cx=i%COLS
    var cz=i//COLS
    var previous=state_get_int(128+i)
    var old=state_get_int(64+i)
    var count=Count(0)
    faces(cells,cx,cz,count)
    var draw = -1
    if count.total>0:
        draw=create_mesh(4*count.total,2*count.total)
        if draw<0: return
        _=copy_material(draw,old)
        var upload=Upload(draw,0)
        faces(cells,cx,cz,upload)
    set_position(old,0,-300,0)
    if previous>=0: _=remove_mesh(previous)
    state_set_int(128+i,draw)
    cells[CELLS*2+1024+i]=0

def dirty(cell:Int):
    var cells=persistent_bytes()
    for i in range(COLS*ROWS):
        if touches(i%COLS,i//COLS,cell): cells[CELLS*2+1024+i]=1

def walker() -> Walker:
    var p=Walker()
    p.feet=Vec3(state_get(0),state_get(1),state_get(2))
    p.yaw=state_get(3)
    p.pitch=state_get(4)
    p.velocity=state_get(5)
    return p^

def pose(p:Walker):
    state_set(0,p.feet.x)
    state_set(1,p.feet.y)
    state_set(2,p.feet.z)
    state_set(3,p.yaw)
    state_set(4,p.pitch)
    state_set(5,p.velocity)

def bench_model(cell:Int):
    state_set(19,Float32(cell))
    var draw=find_draw("Workbench")
    if cell<0: set_position(draw,0,-100,0)
    else:
        # GLB mesh node origin relative to the bottom-center of the placed model.
        set_position(draw,Float32(cell%WIDTH)+1.0625,Float32(cell//(WIDTH*DEPTH)),Float32(cell//WIDTH%DEPTH)-.0625)

def init():
    comptime assert CELLS*2+1024+COLS*ROWS<=CAPACITY
    comptime assert COLS*ROWS<=64
    if state_get(6)>0: return
    load_region(persistent_bytes())
    for i in range(COLS*ROWS):
        state_set_int(64+i,find_draw("Terrain patch",i))
        state_set_int(128+i,-1)
    var atlas=clone_albedo_texture(state_get_int(64))
    state_set_int(25,atlas)
    if atlas>0:
        for i in range(1,COLS*ROWS): _=set_albedo_texture(state_get_int(64+i),atlas)
    pose(Walker())
    state_set(6,1)
    state_set(7,3)
    state_set(8,-1)
    state_set(9,-1)
    state_set(19,-1)

def act(action:Int):
    var cells=persistent_bytes()
    var items=bag()
    var p=walker()
    var hit=p.aim(cells)
    var selected=Int(state_get(7))
    var change = -1
    var count=1
    var result=0
    if action==1 and hit[0]>=0:
        var b=Int(cells[Int(hit[0])])
        var station=bench_start(cells,Int(hit[0]))
        if station>=0:
            for j in range(3): put(cells,station+j*WIDTH,0)
            bench_model(-1)
            items[3]+=3
            state_set(7,3)
            change=station
            count=3
        else:
            change=mine(cells,items,Int(hit[0]))
            if change>=0: state_set(7,Float32(b))
    elif action==2:
        change=place(cells,items,Int(hit[1]),selected,p)
    elif action==3:
        if state_get(19)>=0: result=5
        elif items[3]<3: result=2
        elif assemble(cells,items,Int(hit[1]),p):
            change=Int(hit[1])
            count=3
            bench_model(change)
        else: result=3
    elif action==4:
        var lumber=lumber_for_log(selected)
        if bench_start(cells,Int(hit[0]))<0: result=4
        elif lumber==0 or items[selected]<1: result=6
        else:
            items[selected]-=1
            items[lumber]+=LUMBER_YIELD
            state_set(7,Float32(lumber))
            result=1
    if change>=0:
        result=1
        for j in range(count): dirty(change+j*WIDTH)
    state_set(11,Float32(change))
    state_set(12,Float32(count if change>=0 else 0))
    state_set(15,Float32(result))
    state_set(10,state_get(10)+1)

@export("flint_control")
def control(key:Int32,value:Float32) abi("C"):
    init()
    var k=Int(key)
    if 300<=k<316:
        state_set(192+k-300,value)
    elif 50<=k<54:
        var slot=k-50
        var visitor=find_draw("Fellow explorer",slot)
        if value<0: set_position(visitor,0,-110,0)
        else:
            var base=192+slot*4
            set_position(visitor,state_get(base),state_get(base+1),state_get(base+2))
            set_rotation(visitor,0,state_get(base+3)*57.29578,0)
    elif k==0 or k==1: state_set(16+k,max(Float32(-1),min(Float32(1),value)))
    elif k==2: state_set(18,1)
    elif k==3: state_set(3,value)
    elif k==4: state_set(4,max(Float32(-1.45),min(Float32(1.45),value)))
    elif k==5 and value>=1 and value<=4: act(Int(value))
    elif k==6 and value>0 and value<200: state_set(7,value)
    elif 1000<=k<1256: bag()[k-1000]=Int32(min(Float32(1000000),max(Float32(0),value)))
    elif 10000<=k<10000+CELLS and value>=0 and value<=511:
        var cell=k-10000
        var b=Int(value)%256
        var cells=persistent_bytes()
        cells[cell]=UInt8(b)
        cells[CELLS+cell]=UInt8(Int(value)//256)
        dirty(cell)
        if b==200: bench_model(cell)
        elif cell==Int(state_get(19)): bench_model(-1)
    elif 30<=k<=32: state_set(k-30,value)
    elif k==33 and collides(persistent_bytes(),walker().feet): pose(Walker())

@export("flint_read")
def read(key:Int32) abi("C") -> Float32:
    var k=Int(key)
    if 1000<=k<1256: return Float32(bag()[k-1000])
    if 10000<=k<10000+CELLS:
        var cell=k-10000
        var cells=persistent_bytes()
        return Float32(Int(cells[cell])+256*Int(cells[CELLS+cell]))
    if k==20: return Float32(CELLS)
    if k==21: return Float32(WIDTH)
    if k==22: return Float32(HEIGHT)
    if k==23: return Float32(DEPTH)
    return state_get(k)

@export("flint_frame")
def frame(dt:Float32,time:Float32) abi("C"):
    init()
    var p=walker()
    var tick=Int(time*8)
    if state_get_int(26)!=tick:
        ripple(state_get_int(25),time)
        state_set_int(26,tick)
    var h=min(Float32(.1),dt)
    p.yaw+=h*1.9*Float32(Int(key_down(262))-Int(key_down(263)))
    p.pitch=max(Float32(-1.45),min(Float32(1.45),p.pitch+h*1.4*Float32(Int(key_down(265))-Int(key_down(264)))))
    var jump=key_down(32)
    p.move(persistent_bytes(),h,state_get(16)+Float32(Int(key_down(68))-Int(key_down(65))),state_get(17)+Float32(Int(key_down(87))-Int(key_down(83))),state_get(18)>0 or (jump and state_get(24)==0))
    state_set(18,0)
    state_set(24,Float32(Int(jump)))
    pose(p)
    var aim=p.aim(persistent_bytes())
    state_set(8,Float32(aim[0]))
    state_set(9,Float32(aim[1]))
    for i in range(COLS*ROWS):
        if persistent_bytes()[2*CELLS+1024+i]:
            redraw(i)
            break
