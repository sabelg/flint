"""The cast-iron market portal, recessed seed stalls and the public conservatory beyond."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.sketch import Stage3D
from flint.procedural.textures import mat_pbr
from craft import PI, IRON, BRASS, OXIDE, PLUM, SHADE, arch, block, quad, rod

comptime WALNUT=UInt32(0xff695042)
comptime STAVE=UInt32(0xff99765b)
comptime STONE=UInt32(0xffb1a593)
comptime HEMATITE=UInt32(0xff423f40)
comptime ART="examples/sketches/fern_exchange/"

def pillar(mut m: MeshBuilder,x: Float32,z: Float32,height: Float32):
    block(m,x,.11,z,.59,.22,.56,HEMATITE)
    block(m,x,.42,z,.43,.49,.40,IRON)
    m.add_cylinder(Vec3(x,.67,z),Vec3(x,height-.22,z),.172,.126,segments=16,color=IRON)
    for j in range(8):
        var a=Float32(j)*PI/4
        rod(m,Vec3(x+.167*cos(a),.78,z+.167*sin(a)),Vec3(x+.127*cos(a),height-.35,z+.127*sin(a)),.018,OXIDE)
    for j in range(3):
        var y=height-.28+.083*Float32(j)
        m.add_cylinder(Vec3(x,y,z),Vec3(x,y+.066,z),.16+.024*Float32(j),.18+.022*Float32(j),segments=16,color=BRASS)
    block(m,x,height,z,.46,.13,.43,OXIDE)

def scroll(mut metal: MeshBuilder,x: Float32,y: Float32,z: Float32,sz: Float32,side: Float32):
    var prev=Vec3(x,y,z)
    for i in range(1,22):
        var t=Float32(i)/21
        var a=t*PI*2.55
        var r=(1-.83*t)*sz
        var pt=Vec3(x+side*(sz-r*cos(a)),y+r*sin(a),z)
        rod(metal,prev,pt,.031,BRASS)
        prev=pt

def clock_gate(mut metal: MeshBuilder,mut stone: MeshBuilder,mut face: MeshBuilder):
    # Two open leaves frame stone stairs and the bright rear court.
    for side in range(2):
        var s=Float32(2*side-1)
        for j in range(3):
            pillar(metal,s*2.13,Float32(-8-j),4.02)
        for j in range(5):
            var z=-8.13-Float32(j)*.20
            rod(metal,Vec3(s*1.97,.19,z),Vec3(s*1.97,3.34,z),.043,IRON)
        for j in range(3):
            rod(metal,Vec3(s*1.97,.31+Float32(j)*1.45,-9.02),Vec3(s*1.97,.31+Float32(j)*1.45,-8.10),.052,BRASS)
        for j in range(2):
            scroll(metal,s*2.10,3.92+.21*Float32(j),-8.0,.48-.08*Float32(j),-s)
    for j in range(3):
        arch(metal,0,3.85,-8-.17*Float32(j),2.16,1.08+.14*Float32(j),Float32(.090 if j==0 else .055),BRASS if j==1 else IRON)
    for j in range(15):
        var a=PI*(Float32(j)+.5)/15
        var p=Vec3(2.16*cos(a),3.86+1.06*sin(a),-8.12)
        var q=p+Vec3(0,.26,-.08)
        rod(metal,p,q,.032,BRASS)
    # A separate clock drum rises over the open fanlight.
    var c=Vec3(1.18,5.83,-8.30)
    rod(metal,c-Vec3(0,0,.26),c,.88,IRON)
    rod(metal,c,c+Vec3(0,0,.07),.80,BRASS)
    quad(face,c+Vec3(-.70,-.70,.081),c+Vec3(.70,-.70,.081),c+Vec3(.70,.70,.081),c+Vec3(-.70,.70,.081),0xffffffff)
    rod(metal,c+Vec3(0,0,.10),c+Vec3(-.31,.17,.10),.033,IRON)
    rod(metal,c+Vec3(0,0,.12),c+Vec3(.11,.48,.12),.023,IRON)
    rod(metal,c+Vec3(0,0,.13),c+Vec3(0,0,.18),.052,BRASS)
    for i in range(4):
        var z= -9.25-Float32(i)*.62
        block(stone,0,.05+Float32(i)*.05,z,4.25,.10+Float32(i)*.10,.64,STONE)
    block(stone,0,.20,-14.485,9,.40,6.13,STONE)

def shop(mut cast: MeshBuilder,mut timber: MeshBuilder,mut plates: MeshBuilder,side: Int):
    var s=Float32(2*side-1)
    var x=s*8.05
    # Merchant bays in the side walls have a real projecting counter and cornice.
    for bay in range(2):
        var z=Float32(-5+bay*6)
        var p=Vec3(x,.50,z-2.98)
        var q=Vec3(x,.50,z+2.98)
        quad(plates,p,q,q+Vec3(0,3.90,0),p+Vec3(0,3.90,0),0xffffffff)
        block(timber,x+s*.13,2.54,z,.21,4.65,5.99,PLUM)
        block(timber,x-s*.25,1.19,z,.48,.13,5.98,WALNUT)
        block(timber,x-s*.18,4.44,z,.50,.21,6.01,PLUM)
        block(cast,x-s*.43,4.40,z,.035,.047,5.97,BRASS)
        for j in range(3):
            var zz=z-2.97+Float32(j)*1.98
            block(timber,x-s*.07,1.95,zz,.21,3.80,.13,WALNUT)
            block(cast,x-s*.16,.70,zz,.11,.62,.21,IRON)
    # Another recessed shopfront behind each glass stall leaves the central doorway open.
    var xmin: Float32=2.39 if side==1 else -8.13
    var a=Vec3(xmin,.16,-8.64)
    var b=a+Vec3(5.74,0,0)
    quad(plates,a,b,b+Vec3(0,4.21,0),a+Vec3(0,4.21,0),0xffffffff)
    block(timber,xmin+2.87,1.12,-8.35,5.75,.13,.52,WALNUT)
    block(timber,xmin+2.87,4.40,-8.63,5.8,.22,.55,PLUM)

def bench(mut metal: MeshBuilder,mut timber: MeshBuilder,x: Float32,z: Float32):
    for j in range(4):
        var px=x+Float32(2*(j%2)-1)*1.17
        var pz=z+Float32(2*(j//2)-1)*.35
        block(metal,px,.54,pz,.070,1.04,.080,IRON)
    block(timber,x,1.05,z,2.61,.12,.91,STAVE)
    block(timber,x,.35,z,2.41,.10,.77,WALNUT)
    for i in range(7):
        var px=x+Float32(i%5)*.43-.86
        var pz=z+Float32(i//5)*.28-.13
        if i%3==0:
            for k in range(3):
                var y=1.11+Float32(k)*.079
                metal.add_cylinder(Vec3(px,y,pz),Vec3(px,y+.19,pz),.108,.149,segments=14,color=0xff92684e)
        elif i%3==1:
            var a=Vec3(px,1.12,pz)
            metal.add_cylinder(a,a+Vec3(0,.19,0),.104,.111,segments=12,color=0xff576457)
            metal.add_cylinder(a+Vec3(0,.19,0),a+Vec3(0,.25,0),.10,.045,segments=12,color=OXIDE)
            rod(metal,a+Vec3(0,.25,0),a+Vec3(0,.30,0),.041,BRASS)
        else: block(timber,px,1.14,pz,.29,.06,.31,0xffbdad8a)
    var a=Vec3(x-.43,.43,z+.07)
    for j in range(4): block(timber,a.x+.032*Float32(j),a.y+.065*Float32(j),a.z,.46,.056,.34,UInt32(0xff785449)+UInt32(j)*0x00090a0a)

def trough(mut m: MeshBuilder,x: Float32,z: Float32):
    block(m,x,.12,z,1.32,.24,2.55,HEMATITE)
    block(m,x,.255,z,1.40,.072,2.62,BRASS)
    block(m,x,.302,z,1.20,.036,2.41,0xff514635)
    for i in range(4):
        var px=x+Float32(2*(i%2)-1)*.655
        var pz=z+Float32(2*(i//2)-1)*1.25
        block(m,px,.22,pz,.10,.29,.10,OXIDE)

def market(mut stage: Stage3D,mut cast: MeshBuilder,mut wood: MeshBuilder,mut lamps: MeshBuilder):
    var plates=MeshBuilder(double_sided=True)
    var dial=MeshBuilder()
    var stone=MeshBuilder()
    clock_gate(cast,stone,dial)
    for side in range(2):
        var s=Float32(2*side-1)
        shop(cast,wood,plates,side)
        bench(cast,wood,s*5.2,-3.10)
        trough(cast,s*4.60,3.0)
        for j in range(3):
            var z=Float32(-7+3*j)
            var a=Vec3(s*7.56,3.84,z)
            rod(cast,a,a+Vec3(-s*.46,0,0),.042,BRASS)
            rod(cast,a+Vec3(-s*.46,0,0),a+Vec3(-s*.46,-.34,0),.026,IRON)
            var b=a+Vec3(-s*.46,-.41,0)
            cast.add_cylinder(b,b+Vec3(0,.08,0),.14,.058,segments=12,color=BRASS)
            lamps.add_ellipsoid(b-Vec3(0,.14,0),Vec3(.108,.19,.108),rings=9,segments=14)
            rod(cast,b-Vec3(0,.32,0),b-Vec3(0,.28,0),.071,BRASS)
    var shop_tex=stage.load_texture(ART+"seed-merchant.jpg")
    var shelves=mat_pbr(Vec3(.96,.95,.91),roughness=.79,albedo_tex=shop_tex)
    shelves.asset.emissive=Vec3(.15,.14,.13)
    _=stage.add(plates^.finish(),shelves,cast_shadows=False,name="Seed merchants")
    var clock_tex=stage.load_texture(ART+"dial.png")
    var enamel=mat_pbr(Vec3(.96,.98,.93),roughness=.36,albedo_tex=clock_tex)
    _=stage.add(dial^.finish(),enamel,cast_shadows=False,name="Porcelain clock face")
    _=stage.add(stone^.finish(),mat_pbr(Vec3(.77,.77,.73),roughness=.82),name="Court steps")

def promenade(mut stage: Stage3D,mut cast: MeshBuilder,mut timber: MeshBuilder,mut lamps: MeshBuilder):
    var paving=MeshBuilder()
    var streets=MeshBuilder(double_sided=True)
    var enamel=MeshBuilder(double_sided=True)
    # Light stone on the gate treads, landing and paved courtyards outside the stalls.
    for i in range(4):
        var z= -9.25-Float32(i)*.62
        var p=Vec3(-2.125,.103+Float32(i)*.10,z+.31)
        quad(paving,p,p+Vec3(4.25,0,0),p+Vec3(4.25,0,-.62),p+Vec3(0,0,-.62),0xffcabca4)
    for i in range(3):
        for j in range(3):
            var p=Vec3(Float32(i-1)*3-1.5,.406,-11.42-Float32(j)*2.045)
            quad(paving,p,p+Vec3(3,0,0),p+Vec3(3,0,-2.045),p+Vec3(0,0,-2.045),0xffd5c9b4)
    for x in range(-5,6):
        for z in range(-4,6):
            var p=Vec3(Float32(x)*4.1,-.209,Float32(z)*4.1)
            quad(paving,p,p+Vec3(4.1,0,0),p+Vec3(4.1,0,-4.1),p+Vec3(0,0,-4.1),0xff9c9d93)
    # The stair landing opens onto an inlaid walk between two stone urns.
    for row in range(7):
        var z=-10.68-Float32(row)*.91
        block(cast,0,.422,z,8.89,.023,.021,0xff736953)
        for j in range(6):
            var x=-4.1+Float32(j)*1.62+Float32(row%2)*.53
            block(cast,x,.422,z-.44,.025,.023,.89,0xff756f61)
    for side in range(2):
        var s=Float32(2*side-1)
        pillar(cast,s*2.43,-14.10,3.64)
        var p=Vec3(s*1.62,.43,-12.54)
        cast.add_cylinder(p,p+Vec3(0,.16,0),.34,.32,segments=18,color=STONE)
        cast.add_cylinder(p+Vec3(0,.16,0),p+Vec3(0,.48,0),.18,.35,segments=18,color=STONE)
        cast.add_cylinder(p+Vec3(0,.48,0),p+Vec3(0,.73,0),.35,.41,segments=18,color=BRASS)
        for j in range(17):
            var a=Float32(j)*2.39996
            var v=Vec3(cos(a),0,sin(a))
            var c=p+Vec3(0,.70,0)
            var edge=c+v*(.42+.11*Float32(j%3))+Vec3(0,.23+.13*Float32(j%5),0)
            var spine=(c+edge)*.5+Vec3(0,.15,0)
            var wing=Vec3(-v.z,0,v.x)*.095
            quad(enamel,c,spine+wing,edge,spine-wing,UInt32(0xff617146)+UInt32(j%4)*0x00070702)
    arch(cast,0,3.64,-14.10,2.43,.93,.07,OXIDE)
    # Side wings keep the skyline inhabited at either end of the walk.
    for side in range(2):
        var s=Float32(2*side-1)
        var a=Vec3(s*16.5,-.22,-21)
        var end=a+Vec3(0,0,33)
        quad(streets,a,end,end+Vec3(0,12,0),a+Vec3(0,12,0),0xffffffff)
        for j in range(8):
            var z=Float32(j)*3.62-14
            pillar(cast,s*11.75,z,4.76)
            block(timber,s*13.1,4.79,z,2.87,.14,3.65,PLUM)
            block(cast,s*11.70,4.74,z,.12,.18,3.66,BRASS)
        # Plum silk banners hanging on the side fascia with scalloped brass trim.
        for j in range(3):
            var z=Float32(j)*4.23-6.78
            var xx=s*7.66
            rod(cast,Vec3(xx,4.11,z-.43),Vec3(xx,4.11,z+.43),.033,BRASS)
            for k in range(8):
                var u=Float32(k)/8
                var v=Float32(k+1)/8
                var p=Vec3(xx-s*.057*cos(u*PI*2),4.07,z+(u-.5)*.71)
                var q=Vec3(xx-s*.057*cos(v*PI*2),4.07,z+(v-.5)*.71)
                var lo=p+Vec3(-s*.063,-1.02-.36*sin(PI*u),0)
                var hi=q+Vec3(-s*.063,-1.02-.36*sin(PI*v),0)
                quad(enamel,lo,hi,q,p,0xff8f5e66)
                rod(cast,lo,hi,.014,BRASS)
        # Forecourt balustrade, with separate turned posts and open iron diamonds.
        for j in range(8):
            var x=s*(.9+Float32(j)*1.04)
            var z=Float32(7.78)
            var p=Vec3(x,0,z)
            rod(cast,p,p+Vec3(0,.74,0),.046,IRON)
            for k in range(2):
                var dx=s*Float32(2*k-1)*.232
                rod(cast,p+Vec3(0,.11,0),p+Vec3(dx,.40,0),.021,OXIDE)
                rod(cast,p+Vec3(dx,.40,0),p+Vec3(0,.69,0),.021,OXIDE)
        rod(cast,Vec3(s*.79,.78,7.78),Vec3(s*8.30,.78,7.78),.070,BRASS)
    # A period annunciator and brass coolant header flank the eastern stall.
    var x=Float32(-7.08)
    var z=Float32(-1.71)
    block(cast,x,.085,z,.91,.17,.81,IRON)
    block(cast,x,.92,z,.70,1.58,.55,OXIDE)
    block(cast,x,1.61,z,.77,.22,.63,BRASS)
    for j in range(5): block(cast,x,.50+.128*Float32(j),z+.286,.45,.042,.055,IRON)
    block(lamps,x,1.36,z+.288,.48,.24,.030,0xff95e7e2)
    for j in range(2):
        var x0=Float32(-8.74)+Float32(j)*.19
        rod(cast,Vec3(x0,.30,-7.0),Vec3(x0,.30,7.78),.077,BRASS)
        for i in range(6):
            var zz=Float32(i)*2.7-6.4
            rod(cast,Vec3(x0,.30,zz),Vec3(x0,.30,zz+.075),.093,OXIDE)
    var stone=mat_pbr(Vec3(.97,.96,.91),roughness=.80,albedo_tex=stage.load_texture(ART+"court-cobbles.jpg"))
    _=stage.add(paving^.finish(),stone,name="Cobbled streets and worn gate treads")
    var court=mat_pbr(Vec3(.25,.26,.25),roughness=1,albedo_tex=stage.load_texture(ART+"winter-garden.jpg"))
    court.asset.emissive=Vec3(1.08,1.07,1.03)
    _=stage.add(streets^.finish(),court,cast_shadows=False,name="West and east ranges of the palm house")
    _=stage.add(enamel^.finish(),mat_pbr(Vec3(.79,.76,.76),roughness=.90),name="Merchant pennants")
    # Dust catches two separated shafts beneath the high panes. Tapering their
    # opacity in both axes lets the timber and railings occlude the light.
    var air=MeshBuilder(double_sided=True)
    for j in range(2):
        var x=Float32(j)*2.14-.68
        var z=-7.74-Float32(j)*2.77
        var top=Vec3(x,6.18,z)
        var foot=top+Vec3(-2.38,-5.75,3.44)
        quad(air,foot-Vec3(1.05,0,0),foot+Vec3(1.05,0,0),top+Vec3(.50,0,0),top-Vec3(.50,0,0),0xffffffff)
    var shaft=mat_pbr(Vec3(.60,.53,.39),roughness=1,opacity=.25,albedo_tex=stage.load_texture(ART+"sun-through-glass.png"))
    shaft.asset.emissive=Vec3(1.05,.95,.75)
    _=stage.add(air^.finish(),shaft,cast_shadows=False,name="Sunlight in the gate passage")
