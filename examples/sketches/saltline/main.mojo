"""Saltline. An elevated tidal test circuit, cut from rose-colored quarry terraces."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.procedural.shapes import cylinder, sphere, torus
from flint.procedural.textures import mat_emissive, mat_pbr
from flint.sketch import Stage3D
from course import TAU, WIDTH, pad_lane, track
from quarry import ASSETS, beam, bridges, brine_works, skyline, surface


def quad(mut mesh: MeshBuilder, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: UInt32):
    surface(mesh,a,b,c,d,0,0,1,1,color)


def strip(mut m: MeshBuilder, a: Float32, b: Float32, left: Float32, right: Float32,
          h0: Float32, h1: Float32, color: UInt32):
    quad(m,track(a,left,h0),track(b,left,h0),track(b,right,h1),track(a,right,h1),color)


def circuit(mut stage: Stage3D) raises:
    var road = MeshBuilder()
    var paint = MeshBuilder()
    var asphalt = MeshBuilder()
    var reflectors = MeshBuilder()
    for i in range(320):
        var a = TAU*Float32(i)/320
        var b = TAU*Float32(i+1)/320
        surface(asphalt,track(a,WIDTH),track(a,-WIDTH),track(b,-WIDTH),track(b,WIDTH),
                0,Float32(i)*.25,2,Float32(i+1)*.25)
        if i%8==0:
            strip(paint,a,a+.0007,-WIDTH,WIDTH,.018,.018,0xFF2B3844)
        for side in range(2):
            var sign = Float32(1-2*side)
            if i%4==0:
                strip(reflectors,a,b,sign*(WIDTH+.54),sign*(WIDTH+.79),1.07,1.07,0xFFD7F4C2)
                strip(paint,a,b,sign*7.27,sign*7.52,.04,.04,0xFF283943)
            strip(road,a,b,sign*WIDTH,sign*(WIDTH+.55),.05,1.05,0xFFCAD1C8)
            strip(road,a,b,sign*(WIDTH+.55),sign*(WIDTH+.91),1.05,1.05,0xFF354954)
            strip(road,a,b,sign*(WIDTH+.91),sign*(WIDTH+.91),1.05,-2.5,0xFF334558)
            strip(paint,a,b,sign*7.8,sign*8.13,.035,.035,UInt32(0xFFFC8258 if i%12<6 else 0xFFF3DEAD))
        if i%6 == 0:
            strip(paint,a,b,-.075,.075,.035,.035,0xFFA5C0C3)
    for gate in range(4):
        var a = (Float32(gate)+.40)*TAU/4
        var lane = pad_lane(gate)
        strip(asphalt,a,a+.049,lane-2.05,lane+2.05,.032,.032,0xFF257E78)
        for side in range(2):
            var edge=lane+Float32(1-2*side)*2
            strip(reflectors,a,a+.049,edge-.045,edge+.045,.047,.047,0xFF6EFFE4)
        for k in range(3):
            var t = a+Float32(k)*.016
            var tip = t+.012
            for side in range(2):
                var edge = lane+Float32(1-2*side)*1.85
                quad(paint,track(t,edge,.055),track(t+.006,edge,.055),track(tip+.006,lane,.055),track(tip,lane,.055),0xFF52FFE5)
    for i in range(16):
        var lane = -8+Float32(i)
        for j in range(2):
            strip(paint,Float32(j)*.008,Float32(j+1)*.008,lane,lane+1,.06,.06,
                  UInt32(0xFFFFF6D5 if (i+j)%2 else 0xFF172830))
    var grain=stage.load_texture(ASSETS+"deck-grain.jpg")
    _=stage.add(asphalt^.finish(),mat_pbr(Vec3(.41,.48,.54),roughness=.87,albedo_tex=grain),name="Track surface")
    _=stage.add(reflectors^.finish(),mat_pbr(Vec3(.91,1,.93),roughness=.28),name="Rail reflectors")
    _ = stage.add(road^.finish(),mat_pbr(Vec3(.88,.88,.88),roughness=.69),name="Raceway")
    var ink = mat_pbr(Vec3(1,1,1),roughness=.5)
    _ = stage.add(paint^.finish(),ink,name="Lane markings")


def triangle(mut m: MeshBuilder, a: Vec3, b: Vec3, c: Vec3, color: UInt32):
    var n=(b-a).cross(c-a).normalized()
    if n.y<0: n=n*Float32(-1)
    var i=m.add_vertex(a,n,0,0,color)
    _=m.add_vertex(b,n,1,0,color)
    _=m.add_vertex(c,n,.5,1,color)
    m.add_tri(i,i+1,i+2)


def hover_shadow() -> NativeMesh:
    var m=MeshBuilder()
    var up=Vec3(0,1,0)
    _=m.add_vertex(Vec3(),up,.5,.5,0xFF000000)
    for i in range(24):
        var t=TAU*Float32(i)/24
        _=m.add_vertex(Vec3(1.65*cos(t),0,2.9*sin(t)),up,0,0,0x00000000)
    for i in range(24):
        m.add_tri(0,1+i,1+(i+1)%24)
    return m^.finish()


def jets() -> NativeMesh:
    var m=MeshBuilder()
    for side in range(2):
        var x=Float32(1-2*side)*1.16
        var center=Vec3(x,-.065,0)
        var tip=center+Vec3(0,0,-1.08)
        for face in range(12):
            var a=Float32(face)*TAU/12
            var b=Float32(face+1)*TAU/12
            triangle(m,center+Vec3(.093*cos(a),.093*sin(a),0),
                     center+Vec3(.093*cos(b),.093*sin(b),0),tip,0xFFFFFFFF)
    return m^.finish()


def turbines(mut stage: Stage3D):
    var white=mat_pbr(Vec3(.94,.89,.72),roughness=.58)
    for i in range(8):
        var a=Float32(i)*TAU/8+.43
        var h=34+Float32((i*7)%4)*5
        var p=Vec3(164*cos(a),h,167*sin(a))
        _=stage.add(cylinder(.7,2.05,h+3,segs=12),white,pos=Vec3(p.x,(h-3)*.5,p.z))
        _=stage.add(sphere(1.85,segs=12),white,pos=p)
        var blades=MeshBuilder()
        var u=Vec3(1,0,0)
        var v=Vec3(0,1,0)
        for k in range(3):
            var t=Float32(k)*TAU/3+Float32(i)*.78
            var r=u*cos(t)+v*sin(t)
            var n=u*(-sin(t))+v*cos(t)
            var base=r*1.0
            var mid=r*6.5+n*1.15
            var tip=r*19+n*1.9
            quad(blades,base-n*.52,mid-n*1.12,mid+n*1.12,base+n*.52,0xFFF4E8D5)
            quad(blades,mid-n*1.12,tip-n*.23,tip+n*.23,mid+n*1.12,0xFFFFF0D7)
            quad(blades,tip-n*.23,tip+r*2,tip+r*2+n*.15,tip+n*.23,0xFFF48658)
        _=stage.add(blades^.finish(),white,pos=p,rot_deg=Vec3(0,-48,0),name="Turbine rotor")


def landscape(mut stage: Stage3D) raises:
    var rock = MeshBuilder()
    skyline(stage)
    brine_works(stage)
    bridges(stage)
    for ring in range(2):
        for i in range(180):
            var a = TAU*Float32(i)/180
            var b = TAU*Float32(i+1)/180
            for layer in range(4):
                var corners = List[Vec3]()
                for k in range(4):
                    var t = b if k==1 or k==2 else a
                    var level = Float32(layer+Int(k>=2))
                    var radius = 288+Float32(ring)*190+28*sin(7*t)+19*cos(13*t)+level*4
                    var top = 18+8*sin(7*t)+7*cos(11*t)+4*sin(21*t)+Float32(ring)*10
                    corners.append(Vec3(radius*cos(t),-6+level*.25*top,radius*sin(t)))
                var col = UInt32(0xFFC58576)
                if layer==1: col=0xFFE2A686
                if layer==2: col=0xFFBF8172
                if layer==3: col=0xFFF3C5A4
                if ring: col=0xFFE8C0AD
                surface(rock,corners[0],corners[1],corners[2],corners[3],
                        Float32(i)*.25,Float32(layer)*.5,Float32(i+1)*.25,Float32(layer+1)*.5,col)
    _ = stage.add(rock^.finish(),mat_pbr(Vec3(1,.97,.94),roughness=1,albedo_tex=stage.load_texture(ASSETS+"quarry-strata.jpg")),name="Quarry terraces")
    var concrete = mat_pbr(Vec3(.53,.57,.56),roughness=.84)
    var enamel = mat_pbr(Vec3(.9,.21,.08),roughness=.4)
    var underframe=MeshBuilder()
    for i in range(28):
        var p = track(TAU*Float32(i)/28,0)
        _ = stage.add(cylinder(1.6,2.9,p.y+4,segs=8),concrete,pos=Vec3(p.x,(p.y-6)*.5,p.z))
        var angle=TAU*Float32(i)/28
        beam(underframe,track(angle,-8.6,-2),track(angle,8.6,-2),1.1,0xFF52676D)
        for side in range(2):
            var x=Float32(1-2*side)
            beam(underframe,p+Vec3(0,-7,0),track(angle,x*6.9,-1.9),.84,0xFFAB9B83)
    _=stage.add(underframe^.finish(),concrete,name="Deck crossheads")
    # Survey beacons and their white instrument housings mark the infield.
    for i in range(7):
        var a = TAU*Float32(i)/7+.31
        var p = Vec3(64*cos(a),0,51*sin(a))
        var h = 22+Float32(i%3)*6
        _ = stage.add(cylinder(1.25,2.25,h,segs=8),concrete,pos=p+Vec3(0,h*.5-3,0))
        _ = stage.add(torus(4,.42),enamel,pos=p+Vec3(0,h-2,0),rot_deg=Vec3(66,Float32(i)*31,0))


def main() raises:
    var stage=Stage3D("Saltline",width=1100,height=680,mood="overcast_studio")
    stage.set_background(Vec3(.66,.76,.76))
    stage.set_exposure(1.45)
    stage.set_environment_intensity(1.65)
    stage.sun(azimuth_deg=-39,elevation_deg=38,intensity=2.6)
    circuit(stage)
    landscape(stage)
    turbines(stage)
    var names: List[String]=["Player","Kite","Beacon","Violet"]
    var models: List[String]=["tern-r07","kite","beacon","violet"]
    for i in range(4):
        var handle=stage.load_model(ASSETS+models[i]+".glb")
        if handle<0: raise Error("Unable to load Saltline craft: "+models[i])
        _=stage.set_name(handle,names[i])
        stage.set_pos(handle,track(.052*Float32(i),0,.86))
    var exhaust=jets()
    var shadow=hover_shadow()
    var colors: List[Vec3]=[Vec3(.12,.98,.75),Vec3(.12,.78,1),Vec3(1,.56,.12),Vec3(.77,.45,1)]
    for i in range(4):
        var p=track(.052*Float32(i),0,.86)
        var glow=mat_emissive(colors[i],intensity=2.5)
        _=stage.add(exhaust,glow,pos=p-Vec3(0,0,2.32),name="Ion wake")
        _=stage.add(shadow,mat_pbr(Vec3(.01,.01,.01),opacity=.62),pos=p-Vec3(0,.75,0),name="Hover shadow")
    stage.set_camera(track(-.07,0,4.8),track(.035,0,1),fov_deg=68)
    stage.run()
