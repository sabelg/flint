"""River valleys, seasonal plantings, workstations and villagers."""
from std.math import abs, cos, max, min, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from craft import CREAM, GOLD, RED, STONE, TIMBER, beam, block, face, pebble

def noise(i: Int,seed: Int) -> Float32:
    var n=UInt32(i+301)*2246822519+UInt32(seed+95)*3266489917
    n=(n^(n>>16))*2246822519
    return Float32(n&65535)/65535

def river(x: Float32,kind: Int) -> Float32:
    var t=x+3
    if kind==0: return 6.5+1.35*sin(t*.23)
    if kind==1: return 6.5+1.9*sin(t*.35)
    return 6.5+.11*t-1.4*sin(t*.24)

def hill(x: Float32,z: Float32,kind: Int) -> Float32:
    var beyond=max(Float32(0),max(abs(x)-11,-z-10))
    var relief=beyond*(.31+.17*sin(x*.44+Float32(kind))+.12*cos(z*.73))
    var distance=abs(z-river(x,kind))
    if distance<2.08: return -.72+.66*min(Float32(1),distance/2.08)
    return relief

def tree(mut m: MeshBuilder,p: Vec3,s: Float32,i: Int,kind: Int):
    # Both photographed crowns meet at the trunk. Keep each projection intact.
    var pine=i%5==0 or (kind==2 and i%4!=0)
    var size=s*Float32(4.95 if pine else 4.35)
    var angle=noise(i,45)*6.28
    var row=Float32(Int(pine))
    for view in range(2):
        var a=angle+Float32(view)*1.5707963
        var side=Vec3(cos(a),0,sin(a))*(size*.5)
        var top=Vec3(0,size,0)
        var normal=Vec3(.08,.95,.18).normalized()
        var u=Float32(view)
        var tint=UInt32(0xffe9eae3)+UInt32(noise(i,28)*12)*0x00010101
        var k=m.add_vertex(p-side,normal,(u+.002)*.5,(row+.998)*.5,tint)
        _=m.add_vertex(p+side,normal,(u+.998)*.5,(row+.998)*.5,tint)
        _=m.add_vertex(p+side+top,normal,(u+.998)*.5,(row+.002)*.5,tint)
        _=m.add_vertex(p-side+top,normal,(u+.002)*.5,(row+.002)*.5,tint)
        m.add_quad(k,k+1,k+2,k+3)

def woodland(mut m: MeshBuilder,kind: Int):
    for i in range(275):
        var x=noise(i,18+kind)*50-25
        var z=noise(i,2+kind)*38-20
        if abs(z-river(x,kind))<2.6 or (abs(x)<10 and z> -11 and z<10): continue
        if z>4 and x> -6 and x<10: continue
        tree(m,Vec3(x,hill(x,z,kind)-.04,z),.65+noise(i,21)*.68,i,kind)
    # Leave sightlines from the river, the hunting clearing and the orchard lot open.
    for i in range(3):
        var z=Float32(i)*3.3-8.7
        var x=10.65+noise(i,11)*.9
        tree(m,Vec3(x,hill(x,z,kind),z),.65+noise(i,21)*.22,i+4,kind)

def riverstone(mut m: MeshBuilder,center: Vec3,size: Float32,seed: Int):
    # Uneven rings form a flatter wet face at the ordinary water line.
    var turn=noise(seed,41)*6.28
    for band in range(5):
        var e=(Float32(band)*.25-.5)*3.14159
        for j in range(10):
            var k=j%9
            var a=Float32(k)*.698132+turn
            var r=(.86+noise(seed*9+k,band)*.24)*cos(e)
            var n=Vec3(cos(a)*cos(e),sin(e)*1.55,sin(a)*cos(e)).normalized()
            var v=center+Vec3(cos(a)*r,sin(e)*(.45+noise(seed,22)*.24),sin(a)*r*.79)*size
            var index=m.add_vertex(v,n,Float32(j)/9,Float32(band)/4,0xff8e958d)
            if j>0 and band>0: m.add_quad(index-11,index-10,index,index-1)

def landscape(mut m: MeshBuilder,kind: Int):
    var grass=UInt32(0xff94ac68) if kind==0 else (UInt32(0xffc9a96d) if kind==1 else UInt32(0xffd3ddcd))
    # Shallow gravel shelves give the flowing surface variation in depth and color.
    for i in range(315):
        var x=noise(i,23)*48-24
        var side=Float32(2*(i%2)-1)
        var z=river(x,kind)+side*(.75+noise(i,48)*1.27)
        var ground=hill(x,z,kind)
        var size=.045+noise(i,31)*.12
        pebble(m,Vec3(x,ground+.034,z),Vec3(size,size*.49,size*.7),UInt32(0xff829084 if i%3==0 else 0xffa8a38e))
    for i in range(140):
        var x=noise(i,97)*42-21
        var bank=Float32(2*(i%2)-1)
        var z=river(x,kind)+bank*(1.68+.47*noise(i,34))
        if (abs(x+3)<1 or abs(x-4.9)<.95): continue
        var base=Vec3(x,hill(x,z,kind),z)
        for j in range(4):
            var foot=base+Vec3(noise(i,j)*.17,0,noise(j,i)*.14)
            var h=.36+noise(i,67+j)*.56
            var tip=foot+Vec3((noise(i,j+5)-.4)*.21,h,.06)
            beam(m,foot,tip,.012,0xff8a894b)
            if j%2==0: beam(m,tip-Vec3(.018,.12,.01),tip+Vec3(.006,.015,.01),.023,0xff70553a)
    for i in range(95):
        var x=noise(i,9)*48-24
        var z=river(x,kind)+Float32(1 if i%2==0 else -1)*(1.7+noise(i,14)*.61)
        var s=.16+noise(i,22)*.43
        riverstone(m,Vec3(x,hill(x,z,kind),z),s,i)
    for i in range(900):
        var x=noise(i,71)*38-19
        var z=noise(i,73)*26-13
        if abs(z-river(x,kind))<2.2 or (abs(x)<8.9 and z> -6.7 and z<3.9): continue
        var p=Vec3(x,hill(x,z,kind)+.012,z)
        var s=.1+noise(i,44)*.23
        var col=grass-0x00171812
        face(m,p,p+Vec3(.10,s,.02),p+Vec3(.07,.02,.01),p+Vec3(.04,0,.01),col)
        if i%8==0: pebble(m,p+Vec3(.10,s,.02),Vec3(.073,.053,.06),0xffffdf88)
    # Meadow islands, rushes, and sprays of flowers bring detail into the central clearing.
    for i in range(680):
        var x=noise(i,90)*22-11
        var z=noise(i,92)*12-7
        if abs(z+1.05)<.74 or abs(x+3)<.72 or abs(x-4.85)<.53: continue
        if (x> -1.54 and x<2.83 and z>.23 and z<3) or (x> -6.8 and x< -4.5 and z>.65 and z<2.8): continue
        if z< -2.1 and abs(x)<7.3: continue
        if abs(z-river(x,kind))<2.12: continue
        var p=Vec3(x,hill(x,z,kind)+.025,z)
        for j in range(3):
            var q=p+Vec3(Float32(j)*.068,0,.035*Float32(j%2))
            var top=q+Vec3(.085,.11+noise(i,j)*.21,.05)
            face(m,q,top,top+Vec3(.036,-.075,.015),q+Vec3(.036,0,0),grass-0x0016100d)
        if i%7==0 and kind!=2:
            pebble(m,p+Vec3(.10,.19,.045),Vec3(.072,.048,.064),GOLD)

def commons(mut m: MeshBuilder):
    # Small loose stones sit on top of the photographed path surface.
    for i in range(65):
        var x=noise(i,81)*14-7
        var z=noise(i,82)-1.55
        pebble(m,Vec3(x,.032,z),Vec3(.10,.02,.07),0xffbda482)
    # Arched plank bridge over the river, with a pair of continuous rails.
    for i in range(22):
        var z=3.35+Float32(i)*.30
        var y=.10+.51*sin(Float32(i)/21*3.14159)
        block(m,-3,y,z,1.62,.13,.284,UInt32(0xffac7950 if i%3==0 else 0xffb98b60))
        for j in range(2):
            var x=Float32(2*j-1)*.77-3
            if i%3==0: beam(m,Vec3(x,y,z),Vec3(x,y+.74,z),.068,TIMBER)
            if i<21:
                var endy=.10+.51*sin(Float32(i+1)/21*3.14159)
                beam(m,Vec3(x,y+.69,z),Vec3(x,endy+.69,z+.30),.046,TIMBER)
    # Stone well, pulley beam, bucket and small stacks of split firewood.
    for k in range(10):
        var a=Float32(k)*.6283
        pebble(m,Vec3(-4.03+.44*cos(a),.22,-.17+.44*sin(a)),Vec3(.21,.22,.18),STONE)
    for k in range(2):
        var x=-4.03+Float32(2*k-1)*.44
        beam(m,Vec3(x,.15,-.17),Vec3(x,1.48,-.17),.07,TIMBER)
    beam(m,Vec3(-4.57,1.4,-.17),Vec3(-3.47,1.4,-.17),.08,TIMBER)
    beam(m,Vec3(-4.03,1.39,-.17),Vec3(-4.03,.65,-.17),.022,CREAM)
    m.add_cylinder(Vec3(-4.03,.52,-.17),Vec3(-4.03,.74,-.17),.135,.16,segments=8,color=0xffa57e56)
    for k in range(6):
        var z=2.48+Float32(k%3)*.15
        var y=.12+Float32(k//3)*.16
        beam(m,Vec3(-6.63,y,z),Vec3(-5.99,y+.02,z),.099,TIMBER)
    # The stonecutter works the exposed boulder beside the bridge approach.
    riverstone(m,Vec3(-1.90,.16,3.83),.48,63)
    # Fishing stage.
    for i in range(10):
        block(m,4.9,.19,3.68+Float32(i)*.25,1.67,.13,.237,0xffb38b63)
    for j in range(4):
        var x=4.9+(Float32(j%2)-.5)*1.36
        var z=3.83+Float32(j//2)*1.88
        beam(m,Vec3(x,-.65,z),Vec3(x,.5,z),.095,TIMBER)
    for i in range(3):
        var x=Float32(i)*1.4-.75
        block(m,x,.10,1.65,1.16,.19,2.35,0xff78543a)
        for j in range(4):
            block(m,x-.43+Float32(j)*.28,.207,1.65,.105,.065,2.16,0xff946b46)
    for i in range(11):
        var a=Float32(i)*.5712
        pebble(m,Vec3(-5.7+.57*cos(a),.18,1.71+.57*sin(a)),Vec3(.19,.18,.15),STONE)
    for i in range(3):
        var x=Float32(i)*.19-5.92
        beam(m,Vec3(x,.24,1.32),Vec3(x+.10,.26,2.07),.095,TIMBER)
    # Open iron pot, a visible broth surface and a trivet over the fire.
    var center=Vec3(-5.7,0,1.71)
    for i in range(3):
        var a=Float32(i)*2.0944
        beam(m,center+Vec3(.30*cos(a),.16,.30*sin(a)),center+Vec3(.23*cos(a),.49,.23*sin(a)),.039,TIMBER)
    m.add_cylinder(center+Vec3(0,.40,0),center+Vec3(0,.68,0),.21,.36,segments=24,color=0xff454d4e)
    m.add_cylinder(center+Vec3(0,.681,0),center+Vec3(0,.69,0),.316,.316,segments=24,color=0xffb88849)
    for i in range(24):
        var a=Float32(i)*.261799
        var b=a+.261799
        beam(m,center+Vec3(.35*cos(a),.70,.35*sin(a)),center+Vec3(.35*cos(b),.70,.35*sin(b)),.025,0xff535952)
    for i in range(6):
        var a=Float32(i)*2.4
        pebble(m,center+Vec3(.19*cos(a),.69,.19*sin(a)),Vec3(.044,.016,.027),UInt32(0xff809558 if i%2==0 else 0xffbd7149))

def planting(mut m: MeshBuilder,kind: Int):
    for row in range(3):
        for j in range(6):
            var x=(Float32(row)-1)*.34
            var z=(Float32(j)-2.5)*.33
            if kind==0:
                for k in range(3):
                    var p=Vec3(x+.055*Float32(k),0,z)
                    var q=p+Vec3(.08,.57+noise(j,k)*.19,.05)
                    beam(m,p,q,.019,0xffa6893e)
                    pebble(m,q,Vec3(.061,.152,.063),0xffedc468)
            else:
                for k in range(4):
                    var a=Float32(k)*1.57
                    pebble(m,Vec3(x+.094*cos(a),.12,z+.094*sin(a)),Vec3(.129,.15,.105),UInt32(0xff71944c if kind==1 else 0xff74985d))
                pebble(m,Vec3(x,.16,z),Vec3(.112,.123,.113),UInt32(0xffa8c778 if kind==1 else 0xffbb7556))

def boar(mut m: MeshBuilder):
    var hide=UInt32(0xff735747)
    m.add_ellipsoid(Vec3(-.04,.43,0),Vec3(.53,.29,.25),rings=6,segments=13,color=hide)
    m.add_ellipsoid(Vec3(.19,.55,0),Vec3(.28,.275,.235),rings=5,segments=10,color=0xff654d40)
    m.add_cylinder(Vec3(.24,.52,0),Vec3(.68,.305,0),.229,.105,segments=10,color=hide)
    pebble(m,Vec3(.688,.303,0),Vec3(.088,.080,.126),0xff927869)
    for side in range(2):
        var z=Float32(2*side-1)*.155
        m.add_cylinder(Vec3(.38,.59,z*.77),Vec3(.32,.79,z*1.28),.093,.01,segments=5,color=TIMBER)
        pebble(m,Vec3(.48,.49,z),Vec3(.032,.025,.018),0xff282721)
        beam(m,Vec3(.61,.26,z*.67),Vec3(.655,.315,z*.90),.021,CREAM)
        for k in range(2):
            var x=Float32(k)*.56-.31
            var knee=Vec3(x+.05,.20,z)
            beam(m,Vec3(x,.39,z),knee,.072,hide)
            beam(m,knee,Vec3(x+.025,.052,z),.042,TIMBER)
            pebble(m,Vec3(x+.05,.042,z),Vec3(.069,.037,.055),0xff39342e)
    for i in range(24):
        var x=noise(i,57)*.62-.37
        var h=.72+.08*cos(x*4)
        beam(m,Vec3(x,h-.08,0),Vec3(x-.045,h+.032,0),.015,0xff59473c)

def valley_floor(mut m: MeshBuilder,kind: Int):
    for ix in range(81):
        var x=Float32(ix-40)*.65
        for iz in range(73):
            var z=Float32(iz-45)*.65+river(x,kind)
            var y=hill(x,z,kind)
            var dx=hill(x+.1,z,kind)-hill(x-.1,z,kind)
            var dz=hill(x,z+.1,kind)-hill(x,z-.1,kind)
            var k=m.add_vertex(Vec3(x,y,z),Vec3(-dx,.20,-dz),(x+26)/52,(z+24)/48)
            if ix>0 and iz>0: m.add_quad(k-74,k-73,k,k-1)
