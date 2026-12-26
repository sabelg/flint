"""Explore and build in a section of the original Biomes world using Flint."""
from flint.app import Resource
from flint.ecs import comp_hash64
from flint.core.math import Vec3
from flint.render.stage_material import StageMaterial
from flint.sketch import Stage3D
from world import put, WIDTH, DEPTH, CELLS, COLS, ROWS, load_region, forward
from player import Walker, mine, place, touches, assemble, bench_start
from blueprints import lumber_for_log, LUMBER_YIELD

from scene import patch, material, setup

struct Region(Resource,Movable):
    comptime RESOURCE_ID=comp_hash64("example.biomes.Region")
    var cells:List[UInt8]
    var bag:List[Int32]
    var chunks:List[Int]
    var mat:StageMaterial
    var walker:Walker
    var station:Int
    var model:Int
    var selected:Int

    def __init__(out self,var mat:StageMaterial):
        self.cells=List[UInt8](length=2*CELLS,fill=0)
        var bytes=Span(self.cells)
        load_region(bytes)
        self.bag=List[Int32](length=256,fill=0)
        self.chunks=List[Int](length=COLS*ROWS,fill=-1)
        self.mat=mat^
        self.walker=Walker()
        self.model= -1
        self.station= -1
        self.selected=3

def rebuild(mut stage:Stage3D,mut region:Region,cx:Int,cz:Int):
    var id=cz*COLS+cx
    if region.chunks[id]>=0: _=stage.remove(region.chunks[id])
    region.chunks[id]=patch(stage,Span(region.cells),region.mat,cx,cz)

def tick(mut stage:Stage3D,dt:Float32):
    ref r=stage.app.resources.get_ptr_mut[Region]().value()[]
    r.walker.yaw+=dt*1.8*Float32(Int(stage.key_down(262))-Int(stage.key_down(263)))
    r.walker.pitch=max(Float32(-1.4),min(Float32(1.4),r.walker.pitch+dt*1.4*Float32(Int(stage.key_down(265))-Int(stage.key_down(264)))))
    r.walker.move(Span(r.cells),dt,Float32(Int(stage.key_down(68))-Int(stage.key_down(65))),Float32(Int(stage.key_down(87))-Int(stage.key_down(83))),stage.key_pressed(32))
    var aim=r.walker.aim(Span(r.cells))
    var changed = -1
    var bytes=Span(r.cells)
    var bag=Span(r.bag)
    for slot in range(4):
        if stage.key_pressed(49+slot):
            var ids:Array[Int,4]=[3,4,1,31]
            r.selected=ids[slot]
    if stage.key_pressed(69) and aim[0]>=0:
        var b=Int(bytes[Int(aim[0])])
        if bench_start(bytes,Int(aim[0]))>=0:
            changed=r.station
            r.station= -1
            for j in range(3): put(bytes,changed+j*WIDTH,0)
            stage.set_pos(r.model,Vec3(0,-100,0))
            bag[3]+=3
            b=3
        else: changed=mine(bytes,bag,Int(aim[0]))
        if changed>=0: r.selected=b
    elif stage.key_pressed(70): changed=place(bytes,bag,Int(aim[1]),r.selected,r.walker)
    elif stage.key_pressed(66) and r.station<0 and assemble(bytes,bag,Int(aim[1]),r.walker):
        changed=Int(aim[1])
        r.station=changed
        stage.set_pos(r.model,Vec3(Float32(changed%WIDTH)+.5,Float32(changed//(WIDTH*DEPTH)),Float32(changed//WIDTH%DEPTH)+1.5))
    elif stage.key_pressed(67) and bench_start(bytes,Int(aim[0]))>=0:
        var lumber=lumber_for_log(r.selected)
        if lumber>0 and bag[r.selected]>0:
            bag[r.selected]-=1
            bag[lumber]+=LUMBER_YIELD
            r.selected=lumber
    if changed>=0:
        for cz in range(ROWS):
            for cx in range(COLS):
                if touches(cx,cz,changed) or (bytes[changed]==200 and (touches(cx,cz,changed+WIDTH) or touches(cx,cz,changed+2*WIDTH))):
                    rebuild(stage,r,cx,cz)
    stage.set_camera(r.walker.eye(),r.walker.eye()+forward(r.walker.yaw,r.walker.pitch),75)

def main():
    var stage=Stage3D("Biomes in Flint")
    var r=Region(material(stage))
    for cz in range(ROWS):
        for cx in range(COLS): rebuild(stage,r,cx,cz)
    r.model=stage.load_model("examples/sketches/biomes/art/workbench.glb")
    stage.set_pos(r.model,Vec3(0,-100,0))
    setup(stage,r.walker)
    stage.app.insert_resource(r^)
    stage.on_frame(tick)
    stage.run()
