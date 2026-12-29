"""Walk through four independently replaceable SAM 3D reconstructions in Flint."""
from std.math import cos, sin, sqrt, atan2
from std.sys import argv
from flint.app import Resource
from flint.ecs import comp_hash64
from flint.assets.image import write_png
from flint.assets.json import JsonDocument, parse_json
from flint.core.math import Vec3
from flint.platform.os import read_bytes
from flint.sketch import Stage3D

comptime BODY_RADIUS = Float32(.105)
comptime EYE_HEIGHT = Float32(.85)

@fieldwise_init
struct Prop(Copyable, Movable):
    var near: Int
    var far: Int
    var center: Vec3
    var half_size: Vec3
    var lod_distance: Float32
    var high: Bool

struct Room(Resource, Movable):
    comptime RESOURCE_ID = comp_hash64("example.sam3d_kidsroom.Room")
    var props: List[Prop]
    var eye: Vec3
    var yaw: Float32
    var pitch: Float32

    def __init__(out self):
        self.props = List[Prop]()
        self.eye = Vec3()
        self.yaw = 0
        self.pitch = 0
        self.view(1)

    def view(mut self, preset: Int):
        var target = Vec3(-.26, .68, .0)
        self.eye = Vec3(-.26, EYE_HEIGHT, 2.55)
        if preset == 2:
            self.eye = Vec3(-.50, EYE_HEIGHT, 1.07)
            target = Vec3(-.80, .53, .11)
        elif preset == 3:
            self.eye = Vec3(.48, EYE_HEIGHT, .97)
            target = Vec3(.07, .50, -.045)
        var aim = target - self.eye
        self.yaw = atan2(aim.x, -aim.z)
        self.pitch = atan2(aim.y, sqrt(aim.x*aim.x+aim.z*aim.z))

    def blocked(self, x: Float32, z: Float32) -> Bool:
        if abs(x) > 1.76-BODY_RADIUS or z < -.54+BODY_RADIUS or z > 4.30-BODY_RADIUS:
            return True
        for p in self.props:
            if p.center.y-p.half_size.y >= EYE_HEIGHT+.10 or p.center.y+p.half_size.y <= .005:
                continue
            var dx = max(Float32(0), abs(x-p.center.x)-p.half_size.x)
            var dz = max(Float32(0), abs(z-p.center.z)-p.half_size.z)
            if dx*dx+dz*dz < BODY_RADIUS*BODY_RADIUS:
                return True
        return False

    def move(mut self, forward: Float32, right: Float32, dt: Float32):
        var step = min(Float32(.05), max(Float32(0), dt))*.94/max(Float32(1), sqrt(forward*forward+right*right))
        var x = self.eye.x + step*(sin(self.yaw)*forward-cos(self.yaw)*right)
        var z = self.eye.z + step*(-cos(self.yaw)*forward-sin(self.yaw)*right)
        if not self.blocked(x, self.eye.z):
            self.eye.x=x
        if not self.blocked(self.eye.x, z):
            self.eye.z=z

    def apply(mut self, mut stage: Stage3D):
        var c = cos(self.pitch)
        var aim = Vec3(sin(self.yaw)*c, sin(self.pitch), -cos(self.yaw)*c)
        stage.set_camera(self.eye, self.eye+aim, 46)
        for i in range(len(self.props)):
            ref p=self.props[i]
            var distance=(p.center-self.eye).length()
            var high=distance < p.lod_distance + (Float32(.12) if p.high else Float32(-.12))
            if high != p.high:
                _=stage.set_visible(p.near, high)
                _=stage.set_visible(p.far, not high)
                p.high=high

def frame(mut stage: Stage3D, dt: Float32):
    ref room=stage.app.resources.get_ptr_mut[Room]().value()[]
    for n in range(1,4):
        if stage.key_pressed(48+n):
            room.view(n)
    room.yaw-=min(dt,Float32(.05))*1.7*Float32(Int(stage.key_down(262))-Int(stage.key_down(263)))
    room.pitch=max(Float32(-1.25),min(Float32(1.25),room.pitch+min(dt,Float32(.05))*1.3*Float32(Int(stage.key_down(265))-Int(stage.key_down(264)))))
    room.move(Float32(Int(stage.key_down(87))-Int(stage.key_down(83))),Float32(Int(stage.key_down(68))-Int(stage.key_down(65))),dt)
    room.apply(stage)

def vector(doc: JsonDocument, obj: Int, name: String) raises -> Vec3:
    var n=doc.object_get(obj,name)
    if doc.array_size(n)!=3: raise Error("Expected a 3-vector: "+name)
    return Vec3(Float32(doc.number(doc.at(n,0))),Float32(doc.number(doc.at(n,1))),Float32(doc.number(doc.at(n,2))))

def capture(mut stage: Stage3D, path: String) raises:
    var result=stage.capture_pixels()
    if not result[0]: raise Error("Capture failed")
    var pixels=result[1].copy()
    if not write_png(path,pixels,result[2],result[3],stamped=False): raise Error("Could not save "+path)

def verify(mut room: Room, mut stage: Stage3D, output: String) raises:
    for p in room.props:
        if not room.blocked(p.center.x,p.center.z): raise Error("Missing prop collision")
    for i in range(len(room.props)):
        var center=room.props[i].center
        room.eye=Vec3(center.x,EYE_HEIGHT,center.z+.7)
        room.apply(stage)
        if not room.props[i].high: raise Error("Near LOD was not activated")
        room.eye=Vec3(0,EYE_HEIGHT,4.0)
        room.apply(stage)
        if room.props[i].high: raise Error("Far LOD was not activated")
    room.view(1)
    var start=room.eye
    for _ in range(20): room.move(0,-1,.016)
    if (room.eye-start).length()<.2: raise Error("Walker did not move")
    room.eye=Vec3(room.props[0].center.x,EYE_HEIGHT,1.6)
    room.yaw=0
    for _ in range(180): room.move(1,0,.016)
    if room.eye.z <= room.props[0].center.z or room.blocked(room.eye.x,room.eye.z):
        raise Error("Walker penetrated the chair")
    room.eye=Vec3(-1.60,EYE_HEIGHT,1.4)
    for _ in range(90): room.move(0,1,.016)
    if room.eye.x < -1.76+BODY_RADIUS: raise Error("Walker penetrated the wall")
    for preset in range(1,4):
        room.view(preset)
        if room.blocked(room.eye.x,room.eye.z): raise Error("Camera starts inside collision proxy")
        room.apply(stage)
        var name = "room" if preset==1 else ("chair" if preset==2 else "table")
        capture(stage,output+"/"+name+".png")
    print("PASS: movement, four prop collisions, wall collision, near/far LODs, three cameras")

def main() raises:
    var args=argv()
    var verify_mode=len(args)==4 and args[2]=="--verify"
    var smoke_mode=len(args)==3 and args[2]=="--window-smoke"
    if len(args)!=2 and not (verify_mode or smoke_mode): raise Error("Usage: kidsroom ASSET_DIRECTORY [--verify OUTPUT_DIRECTORY | --window-smoke]")
    var dir=String(args[1])+"/"
    var doc=parse_json(read_bytes(dir+"scene.json"))
    if not doc.valid: raise Error("Invalid room manifest")
    var stage=Stage3D("Kidsroom | WASD walk | arrows look | 1 room  2 chair  3 table",width=1100,height=740,mood="overcast_studio",headless=verify_mode)
    stage.set_camera_controls(False)
    stage.set_background(Vec3(.50,.49,.44))
    stage.sun(22,40,Vec3(1,.97,.92),2.8)
    stage.set_environment_intensity(1.42)
    stage.set_exposure(1.76)
    _=stage.point_light(Vec3(1.4,1.65,1.6),Vec3(1,.94,.86),2.2,5)
    _=stage.point_light(Vec3(-1.1,1.0,1.4),Vec3(.94,.97,1),1.1,4)
    if stage.load_model(dir+"room.glb")<0: raise Error("Could not load room geometry")
    var room=Room()
    var list=doc.object_get(doc.root,"props")
    if doc.array_size(list)!=4: raise Error("Expected four reconstructed props")
    for i in range(doc.array_size(list)):
        var obj=doc.at(list,i)
        var hi=stage.load_model(dir+doc.text(doc.object_get(obj,"near")))
        var lo=stage.load_model(dir+doc.text(doc.object_get(obj,"far")))
        if hi<0 or lo<0: raise Error("Could not load a prop LOD")
        var pos=vector(doc,obj,"position_m")
        stage.set_pos(hi,pos)
        stage.set_pos(lo,pos)
        _=stage.set_visible(lo,False)
        var size=vector(doc,obj,"size_m")
        room.props.append(Prop(hi,lo,pos+Vec3(0,size.y*.5,0),size*.5,Float32(doc.number(doc.object_get(obj,"lod_distance_m"))),True))
    room.apply(stage)
    if verify_mode:
        verify(room,stage,String(args[3]))
        return
    stage.app.insert_resource(room^)
    stage.on_frame(frame)
    stage.run(max_frames=5 if smoke_mode else 0)
