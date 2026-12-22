"""Alder Pass, metres, Y up. Build from the Flint checkout root."""
from std.math import cos, exp, max, min, sin, sqrt
from std.sys import argv
from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import write_native_glb
from flint.assets.jpeg import decode_image_auto
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh, NativeModel, NativeNode, NativeTexture
from flint.core.math import Vec3
from flint.platform.os import read_bytes
from flint.procedural import fbm, ridged

comptime TAU = Float32(6.2831853)
comptime MAPS = "examples/sketches/three_rivers/materials/"

def rnd(i: Int, seed: Int) -> Float32:
    var a = UInt32(i+7)*2246822519 + UInt32(seed+131)*3266489917
    a = (a^(a>>16))*2246822519
    return Float32(a&65535)/65535

def rgb(r: Float32, g: Float32, b: Float32) -> UInt32:
    return 0xff000000 | (UInt32(max(Float32(0),min(Float32(255),r)))<<16) | (UInt32(max(Float32(0),min(Float32(255),g)))<<8) | UInt32(max(Float32(0),min(Float32(255),b)))

def trail(z: Float32) -> Float32:
    return 1.1+2.0*sin(z*.105)+.9*sin(z*.24)

def ground(x: Float32,z: Float32) -> Float32:
    var shoulder = max(Float32(0),abs(x)-9)*.13
    return max(Float32(0),z+34)*.085+shoulder+.25*sin(z*.28+x*.19)+.22*fbm(x*.23,z*.23,octaves=3)

def tex(mut world: NativeModel,path: String) raises -> Int:
    var im=decode_image_auto(read_bytes(path))
    if im.width==0: raise Error("Could not open "+path)
    var t=NativeTexture()
    t.width=im.width
    t.height=im.height
    t.pixels=im.pixels.copy()
    world.textures.append(t^)
    return len(world.textures)-1

def add(mut world: NativeModel,var m: NativeMesh,name: String, pos: Vec3=Vec3(), scale: Vec3=Vec3(1,1,1)):
    m.name=name.copy()
    var n=NativeNode()
    n.name=name.copy()
    n.mesh=len(world.meshes)
    n.mesh_indices.append(n.mesh)
    n.translation=pos
    n.scale=scale
    world.roots.append(len(world.nodes))
    world.nodes.append(n^)
    world.meshes.append(m^)

def terrain(mut world: NativeModel, texture: Int):
    var mesh=MeshBuilder(texture=texture,roughness=.94,metallic=0)
    for iz in range(177):
        var z=Float32(iz)*.6-83
        for ix in range(215):
            var x=Float32(ix)*.6-64.2
            var y=ground(x,z)
            var normal=Vec3(ground(x-.2,z)-ground(x+.2,z),.4,ground(x,z-.2)-ground(x,z+.2))
            var noise=fbm(x*.48,z*.48,octaves=4)
            var path=max(Float32(0),min(Float32(1),2.5-abs(x-trail(z))+.5*noise))
            var tint=15*noise+6*sin(x*.38+z*.65)
            var k=mesh.add_vertex(Vec3(x,y,z),normal,x*.12,z*.12,rgb(160+tint+65*path,174+tint+35*path,113+tint+69*path))
            if ix and iz: mesh.add_quad(k-216,k-1,k,k-215)
    add(world,mesh^.finish(),"Meadow and switchback")

def ridge_height(x: Float32,z: Float32,b: Float32) -> Float32:
    var crest=-69-b*40+7*sin(x*.073+b)
    var depth=abs(z-crest)
    var amplitude=14+7*b+10*sin(x*.062+b*1.5)+8*cos(x*.113-b)
    var relief=3.1*fbm(x*.052+b,z*.05,octaves=4)+1.5*ridged(x*.12,z*.11,octaves=3)
    return max(Float32(-5),amplitude-10*exp(-x*x/290)-depth*.73+relief+1.3*sin(x*.53+z*.47)*sin(x*.28-z*.18))

def ranges(mut world: NativeModel, texture: Int):
    for band in range(3):
        var m=MeshBuilder(roughness=.97,metallic=0,texture=texture)
        var b=Float32(band)
        for iz in range(57):
            var z=Float32(iz)*1.5-98-b*40
            for ix in range(213):
                var x=Float32(ix)*1.15-122
                var n=fbm(x*.07+b,z*.08,octaves=4)
                var y=ridge_height(x,z,b)
                var normal=Vec3(ridge_height(x-.5,z,b)-ridge_height(x+.5,z,b),1,
                                ridge_height(x,z-.5,b)-ridge_height(x,z+.5,b))
                var rock=18*n+9*sin(x*.39+y*.62)
                var snow=max(Float32(0),min(Float32(1),(y-26-b*2.3+n*3)*.21))
                var c=rgb(145+14*b+rock+35*snow,154+15*b+rock+35*snow,149+19*b+rock+42*snow)
                var k=m.add_vertex(Vec3(x,y,z),normal,(x+y*.4)*.09,(z+y*.3)*.12,c)
                if ix and iz: m.add_quad(k-214,k-1,k,k-213)
        add(world,m^.finish(),"Ridge "+String(band+1))

def sky(mut world: NativeModel, texture: Int):
    var m=MeshBuilder(double_sided=True)
    for j in range(19):
        var v=Float32(j)/18
        var lat=(.5-v)*TAU*.5
        for i in range(65):
            var u=Float32(i)/64
            var n=Vec3(cos(lat)*cos(TAU*u),sin(lat),cos(lat)*sin(TAU*u))
            var k=m.add_vertex(n*226,-n,u,min(Float32(.472),v))
            if i and j: m.add_quad(k-66,k-1,k,k-65)
    var mesh=m^.finish()
    mesh.texture=texture
    mesh.emissive_color=Vec3(.85,.91,1)
    mesh.emissive_texture=texture
    mesh.emissive_strength=.85
    add(world,mesh^,"Morning sky")

def forest(mut world: NativeModel,texture: Int):
    var m=MeshBuilder(double_sided=True)
    for i in range(3500):
        var x=rnd(i,18)*123-61
        var z=rnd(i,23)*78-76
        if abs(x)<12 and z > -48: continue
        if abs(x)<18 and z > -25: continue
        var size=4.0+6*rnd(i,36)
        var p=Vec3(x,ground(x,z)-.15,z)
        var light=135+93*rnd(i,29)
        for j in range(2):
            var a=TAU*rnd(i,19)+Float32(j)*TAU*.25
            var u=Float32(j)*.5
            var delta=Vec3(cos(a),0,sin(a))*size*.42
            var top=Vec3(0,size,0)
            var normal=Vec3(.1,1,.25)
            var c=rgb(light*.87,light*.93,light*.86)
            var k=m.add_vertex(p-delta,normal,u+.001,.999,c)
            _=m.add_vertex(p+delta,normal,u+.499,.999,c)
            _=m.add_vertex(p+top+delta,normal,u+.499,.501,c)
            _=m.add_vertex(p+top-delta,normal,u+.001,.501,c)
            m.add_quad(k,k+1,k+2,k+3)
    var mesh=m^.finish()
    mesh.texture=texture
    mesh.alpha_mode=1
    mesh.alpha_cutoff=.46
    add(world,mesh^,"Pine stands")

def details(mut world: NativeModel):
    var grass=MeshBuilder(double_sided=True)
    var gravel=MeshBuilder()
    for i in range(11500):
        var x=rnd(i,11)*41-20
        var z=rnd(i,53)*47-29
        var path_dist=abs(x-trail(z))
        var p=Vec3(x,ground(x,z),z)
        if path_dist<1.52:
            if i%5==0:
                var r=.022+.067*rnd(i,31)
                gravel.add_ellipsoid(p,Vec3(r*1.4,r*.52,r),rings=2,segments=5,color=rgb(108,101,85))
            continue
        var s=.16+.36*rnd(i,32)
        for j in range(5):
            var a=TAU*rnd(i,j)
            var d=Vec3(cos(a),0,sin(a))
            var foot=p+d*(.16*rnd(i,j+1))
            var width=Vec3(-d.z,0,d.x)*(.013+s*.038)
            var n=Vec3(-d.x,.85,-d.z)
            var k=grass.add_vertex(foot-width,n,0,0,0xff544e30)
            _=grass.add_vertex(foot+width,n,1,0,0xff6c6541)
            _=grass.add_vertex(foot+d*s*.30+Vec3(0,s,0),n,.5,1,rgb(145+25*rnd(i,j),144,88))
            grass.add_tri(k,k+1,k+2)
    add(world,grass^.finish(),"Bent meadow grasses")
    add(world,gravel^.finish(),"Track gravel")

def panel(mut m: MeshBuilder,a: Vec3,b: Vec3,c: Vec3,d: Vec3,col: UInt32):
    var n=(b-a).cross(c-a).normalized()
    var k=m.add_vertex(a,n,0,0,col)
    _=m.add_vertex(b,n,1,0,col)
    _=m.add_vertex(c,n,1,1,col)
    _=m.add_vertex(d,n,0,1,col)
    m.add_quad(k,k+1,k+2,k+3)

def house(mut world: NativeModel,x: Float32,z: Float32,i: Int):
    var m=MeshBuilder(double_sided=True)
    var w=1.45+.4*rnd(i,8)
    var h=1.75+.45*rnd(i,7)
    var d=1.7+.6*rnd(i,9)
    var peak=h+1.3
    m.add_beveled_box(Vec3(0,h*.48,0),Vec3(w,h*.52,d),bevel=.035,color=0xffc4b391)
    var timber=UInt32(0xff5f4736)
    for s in range(2):
        var sign=Float32(s*2-1)
        var e=w*sign
        var roof=rgb(118+18*rnd(i,21),67+21*rnd(i,1),45+18*rnd(i,3))
        panel(m,Vec3(0,peak,d+.25),Vec3(0,peak,-d-.25),Vec3(e*1.16,h-.10,-d-.25),Vec3(e*1.16,h-.10,d+.25),roof)
        var face_z=d*sign
        panel(m,Vec3(-w,h,face_z),Vec3(w,h,face_z),Vec3(0,peak,face_z),Vec3(0,peak,face_z),0xffa08d70)
        for j in range(3):
            var xx=w*Float32(j-1)*.88
            m.add_beveled_box(Vec3(xx,h*.5,face_z),Vec3(.045,h*.5,.045),bevel=.01,color=timber)
        for j in range(2):
            var xx=Float32(j*2-1)*w*.51
            m.add_beveled_box(Vec3(xx,h*.62,face_z),Vec3(.23,.29,.045),bevel=.01,color=0xff463d32)
        m.add_beveled_box(Vec3(0,h*.48,face_z),Vec3(w,.045,.045),bevel=.008,color=timber)
    m.add_beveled_box(Vec3(0,.55,d+.035),Vec3(.23,.55,.048),bevel=.009,color=0xff534738)
    for shutter in range(2):
        var side=Float32(shutter*2-1)
        for window in range(2):
            var wx=Float32(window*2-1)*w*.51+side*.306
            m.add_beveled_box(Vec3(wx,h*.62,d+.055),Vec3(.067,.30,.024),bevel=.005,color=0xff805540)
    m.add_beveled_box(Vec3(-.59,peak-.17,-.51),Vec3(.18,.65,.22),bevel=.02,color=0xff827264)
    add(world,m^.finish(),"Chalet "+String(i+1),Vec3(x,ground(x,z),z))

def chalet_finish(mut world: NativeModel, atlas: Int, x: Float32, z: Float32, i: Int):
    var shell = MeshBuilder(texture=atlas, roughness=.91, metallic=0, double_sided=True)
    var trim = MeshBuilder(roughness=.88, metallic=0)
    var w = 1.45+.4*rnd(i,8)
    var h = 1.75+.45*rnd(i,7)
    var d = 1.7+.6*rnd(i,9)
    var peak = h+1.3
    for face in range(2):
        var side = Float32(face*2-1)
        var eave = w*1.16*side
        var front = d+.25
        var ridge = Vec3(0,peak+.015,front)
        var slope = Vec3(eave,h-.085,front)
        var normal = Vec3(side*(peak-h+.10)/abs(eave),1,0).normalized()
        var tile = Float32(3 if i%4 else 0)*.25
        var row = Float32(0 if i%4 else 1)*.5
        var c = rgb(215+24*rnd(i,17),212+24*rnd(i,17),212+24*rnd(i,17))
        var k = shell.add_vertex(ridge,normal,tile+.003,row+.005,c)
        _ = shell.add_vertex(ridge-Vec3(0,0,front*2),normal,tile+.247,row+.005,c)
        _ = shell.add_vertex(slope-Vec3(0,0,front*2),normal,tile+.247,row+.494,c)
        _ = shell.add_vertex(slope,normal,tile+.003,row+.494,c)
        shell.add_quad(k,k+1,k+2,k+3)
        trim.add_cylinder(ridge,slope,.071,.05,segments=6,color=0xff63523c)
    # Project a balcony from the front wall, with timber joists seated underneath.
    var deck_z = d+.30
    trim.add_beveled_box(Vec3(0,h*.49,deck_z),Vec3(w*.87,.065,.33),.016,color=0xff75583e)
    trim.add_beveled_box(Vec3(0,h*.79,deck_z+.29),Vec3(w*.89,.032,.032),.008,color=0xff6c503b)
    for j in range(10):
        var bx = w*.83*(2*Float32(j)/9-1)
        trim.add_beveled_box(Vec3(bx,h*.64,deck_z+.29),Vec3(.025,h*.15,.025),.006,color=0xff78573e)
        if j%3==0:
            trim.add_cylinder(Vec3(bx,h*.23,d+.02),Vec3(bx,h*.47,deck_z+.24),.048,.048,segments=5,color=0xff564533)
    var origin = Vec3(x,ground(x,z),z)
    add(world,shell^.finish(),"Chalet roof finish "+String(i+1),origin)
    add(world,trim^.finish(),"Chalet balcony and verge "+String(i+1),origin)


def trail_fence(mut world: NativeModel):
    var fence = MeshBuilder(roughness=.96,metallic=0)
    var last = Vec3()
    for i in range(24):
        var z = 5-Float32(i)*1.67
        var x = -5.45+.78*sin(z*.13)-.025*z
        var foot = Vec3(x,ground(x,z)-.16,z)
        var rise = 1.17+.14*rnd(i,4)
        var lean = Vec3(.13*(rnd(i,19)-.5),0,.10*(rnd(i,53)-.5))
        fence.add_cylinder(foot,foot+Vec3(0,rise,0)+lean,.070,.050,segments=6,color=0xff736450)
        if i and i!=13 and i!=14:
            for rail in range(2):
                var y = .49+Float32(rail)*.40
                var a = last+Vec3(.062,y+.04,0)
                var b = foot+Vec3(.062,y,0)
                fence.add_cylinder(a,b,.046,.037,segments=6,color=rgb(115+11*rnd(i,rail),96,74))
        last = foot
    add(world,fence^.finish(),"Weathered pasture fence")


def raven(mut world: NativeModel):
    var bird = MeshBuilder(double_sided=True,roughness=.83,metallic=0)
    bird.add_ellipsoid(Vec3(),Vec3(.093,.078,.245),rings=7,segments=11,color=0xff373737)
    bird.add_ellipsoid(Vec3(0,.05,-.19),Vec3(.065,.064,.072),rings=5,segments=8,color=0xff303137)
    bird.add_cylinder(Vec3(0,.05,-.21),Vec3(0,.042,-.33),.043,.007,segments=6,color=0xff292827)
    panel(bird,Vec3(-.05,0,.16),Vec3(.05,0,.16),Vec3(.13,-.015,.32),Vec3(-.09,-.025,.37),0xff343337)
    for j in range(2):
        var sign = Float32(j*2-1)
        panel(bird,Vec3(.05*sign,.022,-.13),Vec3(.35*sign,.11,-.14),Vec3(.45*sign,.07,.11),Vec3(.055*sign,.023,.16),0xff3e3c3d)
        for finger in range(6):
            var u = Float32(finger)/5
            var wrist = Vec3((.32+.05*u)*sign,.10,-.13+.22*u)
            var tip = Vec3((.67-.13*u)*sign,.105-.05*u,-.11+.32*u)
            panel(bird,wrist,wrist+Vec3(0,0,.052),tip+Vec3(0,0,.021),tip,0xff333338)
    add(world,bird^.finish(),"Raven",Vec3(-7,10,-15))


def main() raises:
    var args=argv()
    if len(args) < 2 or len(args) > 3: raise Error("Supply the destination GLB and optional --detailed")
    var detailed = len(args) == 3
    if detailed and args[2] != "--detailed": raise Error("Unknown authoring option")
    var world=NativeModel()
    var clouds=tex(world,MAPS+"meadow-sky.jpg")
    var spruce=tex(world,MAPS+"woods-0.png")
    var soil=tex(world,"examples/sketches/alder_pass/materials/alpine-ground.jpg")
    terrain(world,soil)
    var shale=world.textures[soil].copy()
    for i in range(len(shale.pixels)):
        var p=shale.pixels[i]
        var l=.25*Float32((p>>16)&255)+.55*Float32((p>>8)&255)+.20*Float32(p&255)
        shale.pixels[i]=rgb(52+l*.91,60+l*.94,67+l*.96)
    var stone_map=len(world.textures)
    world.textures.append(shale^)
    ranges(world,stone_map)
    sky(world,clouds)
    forest(world,spruce)
    details(world)
    house(world,1,-33,0)
    for i in range(1,23):
        var x=Float32(i%5-2)*5.4+2.9*rnd(i,22)
        var z= -Float32(i//5)*5.5-40+2.4*rnd(i,3)
        house(world,x,z,i)
    var rock=load_native_glb("examples/sketches/alder_pass/materials/boulder.glb")
    if len(rock.meshes)!=1 or len(rock.textures)==0: raise Error("Expected a textured granite mesh")
    var offset=len(world.textures)
    for t in rock.textures: world.textures.append(t.copy())
    var granite=rock.meshes[0].copy()
    granite.texture+=offset
    if granite.normal_orm_texture >= 0: granite.normal_orm_texture += offset
    if granite.orm_texture >= 0: granite.orm_texture += offset
    if granite.occlusion_texture >= 0: granite.occlusion_texture += offset
    var index=len(world.meshes)
    add(world,granite^,"Gate boulder",Vec3(2.85,ground(2.85,2)-.1,2),Vec3(5.5,6.4,3.1))
    for i in range(15):
        var x=Float32(2*(i%2)-1)*(8+19*rnd(i,8))
        var z=rnd(i,6)*63-48
        var n=NativeNode()
        n.name="Talus "+String(i+1)
        n.mesh=index
        n.mesh_indices.append(index)
        n.translation=Vec3(x,ground(x,z)-.33,z)
        var r=.4+1.8*rnd(i,33)
        n.scale=Vec3(r*2.1,r*1.7,r*1.4)
        world.roots.append(len(world.nodes))
        world.nodes.append(n^)
    var twigs=MeshBuilder(roughness=.94,metallic=0,alpha_mode=1,double_sided=True,
                          texture=tex(world,"examples/sketches/alder_pass/materials/fir-twigs.png"))
    twigs.mesh.alpha_cutoff=.32
    var trunks=MeshBuilder(roughness=.93,metallic=0)
    for i in range(135):
        var x=Float32(2*(i%2)-1)*(13+rnd(i,27)*33)
        var z= -6-62*rnd(i,28)
        if detailed and i < 14:
            x = Float32(2*(i%2)-1)*(7.4+6.7*rnd(i,67))
            z = 3-28*rnd(i,57)
        var base=Vec3(x,ground(x,z)-.08,z)
        var h=3.9+7.4*rnd(i,5)
        trunks.add_cylinder(base,base+Vec3(.07,h,0),h*.019,h*.002,segments=7,color=0xff726653)
        for tier in range(13):
            var t=.12+Float32(tier)*.066
            var radius=h*(1-t)*.228
            if detailed: radius *= .72+.55*rnd(i+tier,26)
            for j in range(8):
                var a=Float32(j)*TAU/8+Float32(tier)*1.58+rnd(i,j+tier)*.5
                var radial=Vec3(cos(a),0,sin(a))
                var side=Vec3(-radial.z,0,radial.x)
                var root=base+Vec3(.07*t,h*t,0)
                var length=radius*(.82+.27*rnd(i+tier,j))
                for k in range(4):
                    var u=Float32(k)*.19
                    var foot=root+radial*(length*u)-Vec3(0,.12*length*u,0)
                    var tip=foot+radial*(length*(1-u))+side*length*.3*sin(Float32(k)*2.1+a) + Vec3(0,length*(-.52+.35*u)+.032*h,0)
                    var wing=side*length*(.35-u*.16)
                    var normal=Vec3(radial.x*.4,.83,radial.z*.4)
                    var shade=170+65*t+18*rnd(i,j+k)
                    var c=rgb(shade*.80,shade*.91,shade*.78)
                    var m=twigs.add_vertex(foot-wing,normal,.30,.784,c)
                    _=twigs.add_vertex(foot+wing,normal,.662,.784,c)
                    _=twigs.add_vertex(tip+wing,normal,.662,.396,c)
                    _=twigs.add_vertex(tip-wing,normal,.30,.396,c)
                    twigs.add_quad(m,m+1,m+2,m+3)
                    # Secondary upright shoots break the silhouette between branch whorls.
                    var end=tip+Vec3(0,length*.57+.015*h,0)+side*length*.23
                    var bud=foot+radial*length*.18
                    var arm=side*length*.23
                    var sprig=twigs.add_vertex(bud-arm,normal,.64,.84,c)
                    _=twigs.add_vertex(bud+arm,normal,.965,.84,c)
                    _=twigs.add_vertex(end+arm,normal,.965,.408,c)
                    _=twigs.add_vertex(end-arm,normal,.64,.408,c)
                    twigs.add_quad(sprig,sprig+1,sprig+2,sprig+3)
    add(world,trunks^.finish(),"Fir bark and leaders")
    add(world,twigs^.finish(),"Fir needle sprays")
    # Give the plume its own porous silhouette. A flat transparent polygon can
    # turn opaque along this render path, making a rectangle behind the roofs.
    var smoke=MeshBuilder(roughness=1,metallic=0,double_sided=True)
    for i in range(0,12,3):
        ref hi=world.nodes[8+i]
        var chimney=hi.translation+Vec3(-.59,3.45,-.51)
        for j in range(490):
            var t=rnd(j,i+11)
            var width=.07+.67*t
            var a=rnd(j,i+92)*TAU
            var r=width*sqrt(rnd(j,i+72))
            var x=.86*t*t+cos(a)*r
            var y=4.2*t+.14*sin(a+t*7)
            var p=chimney+Vec3(x,y,sin(a)*r)
            var size=(.016+.032*(1-t))*(.5+rnd(j,i+33))
            var col=rgb(165+25*t,168+23*t,159+24*t)
            var n=Vec3(0,.44,1)
            var k=smoke.add_vertex(p+Vec3(-size,0,0),n,0,0,col)
            _=smoke.add_vertex(p+Vec3(size,0,0),n,1,0,col)
            _=smoke.add_vertex(p+Vec3(0,size*1.6,0),n,.5,1,col)
            smoke.add_tri(k,k+1,k+2)
    add(world,smoke^.finish(),"Chimney plumes")
    if detailed:
        var atlas = tex(world,MAPS+"joinery.jpg")
        for i in range(23):
            var x = Float32(i%5-2)*5.4+2.9*rnd(i,22) if i else Float32(1)
            var z = -Float32(i//5)*5.5-40+2.4*rnd(i,3) if i else Float32(-33)
            chalet_finish(world,atlas,x,z,i)
        trail_fence(world)
        raven(world)
    if not write_native_glb(args[1],world): raise Error("Could not write valley scene")
