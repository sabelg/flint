"""The raised streets, inhabited houses and ceremonial buildings of the salt port."""
from std.math import cos, min, sin
from flint.core.math import Vec3
from flint.assets.mesh_builder import MeshBuilder

comptime TAU = Float32(6.283185307)
comptime STONE = UInt32(0xffc7a485)
comptime BONE = UInt32(0xffedd4a3)
comptime DARK = UInt32(0xff58464b)
comptime WOOD = UInt32(0xff86614d)
comptime TILE = UInt32(0xffbf674f)
comptime COPPER = UInt32(0xff73908c)
comptime GOLD = UInt32(0xffe4a75f)
comptime WHITE = UInt32(0xffffffff)

def face(mut m:MeshBuilder, a:Vec3,b:Vec3,c:Vec3,d:Vec3,col:UInt32,tile:Int=0):
    var n=(b-a).cross(c-a).normalized()
    var u=Float32(tile%2)*.5
    var v=Float32(tile//2)*.5
    var i=m.add_vertex(a,n,u+.002,v+.498,col)
    _=m.add_vertex(b,n,u+.498,v+.498,col)
    _=m.add_vertex(c,n,u+.498,v+.002,col)
    _=m.add_vertex(d,n,u+.002,v+.002,col)
    m.add_quad(i,i+1,i+2,i+3)

def box(mut m:MeshBuilder,x:Float32,y:Float32,z:Float32,w:Float32,h:Float32,d:Float32,col:UInt32,tile:Int=3):
    # y is the base. The underside is visible between the piles above the salt.
    var a=Vec3(x-w*.5,y,z+d*.5)
    var b=a+Vec3(w,0,0)
    var c=b-Vec3(0,0,d)
    var e=c-Vec3(w,0,0)
    var up=Vec3(0,h,0)
    face(m,a,b,b+up,a+up,col,tile)
    face(m,b,c,c+up,b+up,col,tile)
    face(m,c,e,e+up,c+up,col,tile)
    face(m,e,a,a+up,e+up,col,tile)
    face(m,a+up,b+up,c+up,e+up,col,tile)
    face(m,e,c,b,a,col,tile)

def cloth(i:Int)->UInt32:
    if i%5==0: return 0xffb95a52
    if i%5==1: return 0xff5b8594
    if i%5==2: return 0xffd5a052
    if i%5==3: return 0xffe5c99a
    return 0xff648d7e

def roundwork(mut m:MeshBuilder,x:Float32,y:Float32,z:Float32,h:Float32,r0:Float32,r1:Float32,col:UInt32,sides:Int=16):
    m.add_cylinder(Vec3(x,y,z),Vec3(x,y+h,z),r0,r1,segments=sides,color=col)

def hip(mut m:MeshBuilder,x:Float32,y:Float32,z:Float32,w:Float32,d:Float32,rise:Float32,col:UInt32):
    var a=Vec3(x-w*.5,y,z+d*.5)
    var b=a+Vec3(w,0,0)
    var c=b-Vec3(0,0,d)
    var e=c-Vec3(w,0,0)
    var inset=min(w*.39,d*.47)
    var l=Vec3(x-w*.5+inset,y+rise,z)
    var r=Vec3(x+w*.5-inset,y+rise,z)
    face(m,a,b,r,l,col,2)
    face(m,b,c,r,r,col,2)
    face(m,c,e,l,r,col,2)
    face(m,e,a,l,l,col,2)
    # Ridge and four diagonal hip caps stand proud of the pitched tile planes.
    m.add_cylinder(l,r,.145,.145,segments=8,u0=.01,v0=.51,u1=.49,v1=.99,color=0xffbd8368)
    for j in range(4):
        var heel=a if j==0 else (b if j==1 else (c if j==2 else e))
        var crown=l if j==0 or j==3 else r
        m.add_cylinder(heel,crown,.095,.115,segments=7,u0=.01,v0=.51,u1=.49,v1=.99,color=0xffd29c7c)

def lamp(mut m:MeshBuilder,mut glow:MeshBuilder,x:Float32,y:Float32,z:Float32):
    roundwork(m,x,y,z,.18,.26,.24,DARK,8)
    roundwork(m,x,y+.18,z,.36,.21,.12,0xff796451,8)
    roundwork(m,x,y+.54,z,1.94,.105,.071,DARK,8)
    roundwork(m,x,y+2.48,z,.21,.12,.29,0xff6e5d50,6)
    roundwork(glow,x,y+2.69,z,.48,.19,.275,0xfffee3ac,6)
    for j in range(6):
        var a=TAU*Float32(j)/6
        var dx=sin(a)
        var dz=cos(a)
        m.add_cylinder(Vec3(x+.20*dx,y+2.68,z+.20*dz),Vec3(x+.285*dx,y+3.18,z+.285*dz),
                       .024,.027,segments=5,color=DARK)
    roundwork(m,x,y+3.17,z,.09,.32,.33,0xff564f45,6)
    roundwork(m,x,y+3.26,z,.23,.35,.09,0xff61716b,6)
    roundwork(m,x,y+3.49,z,.16,.075,.023,GOLD,6)

def figure(mut m:MeshBuilder,x:Float32,y:Float32,z:Float32,k:Int):
    var coat=cloth(k)
    var skin=UInt32(0xffcf986f) if k%3 else UInt32(0xff996947)
    for side in range(2):
        var s=Float32(2*side-1)
        box(m,x+s*.14,y,z+s*.08,.20,.63,.24,DARK)
        box(m,x+s*.33,y+.70+Float32(side)*.10,z+.03,.16,.50,.19,coat)
    box(m,x,y+.51,z,.52,.72,.33,coat)
    box(m,x,y+.74,z,.53,.11,.34,WOOD)
    box(m,x,y+1.28,z,.32,.39,.32,skin)
    box(m,x,y+1.59,z-.025,.34,.13,.34,DARK)
    box(m,x,y+1.41,z+.167,.13,.08,.08,skin)
    box(m,x-.09,y+1.50,z+.164,.045,.035,.025,DARK)
    box(m,x+.09,y+1.50,z+.164,.045,.035,.025,DARK)
    box(m,x-.08,y+.93,z+.17,.14,.35,.06,BONE)
    if k%3==0: box(m,x,y+1.65,z,.49,.13,.46,cloth(k+2))

def balcony(mut m:MeshBuilder,x:Float32,y:Float32,z:Float32,w:Float32):
    for side in range(2):
        var xx=x+Float32(2*side-1)*w*.36
        m.add_cylinder(Vec3(xx,y-.66,z-.48),Vec3(xx,y-.12,z+.30),.12,.17,segments=5,color=STONE)
    box(m,x,y-.09,z,w+.18,.15,1.21,STONE)
    box(m,x,y+.06,z,w,.14,1.12,BONE)
    box(m,x,y+1.04,z+.44,w,.10,.105,0xff576360)
    box(m,x,y+.47,z+.44,w,.055,.075,0xff5c6661)
    for i in range(11):
        box(m,x+w*(Float32(i)/10-.5),y+.19,z+.44,.055,.87,.055,0xff59645e)

def entry(mut m:MeshBuilder,x:Float32,base:Float32,z:Float32,kind:Int):
    var width=Float32(1.28)+Float32(kind%3)*.13
    var wood=UInt32(0xff664f41) if kind%3 else UInt32(0xff4d6965)
    box(m,x,base,z+.035,width+.18,2.16,.13,DARK)
    box(m,x,base+.04,z+.11,width,2.04,.07,wood)
    for i in range(2):
        var sign=Float32(2*i-1)
        box(m,x+sign*(width*.5+.17),base,z+.14,.21,2.28,.25,BONE)
        box(m,x+sign*width*.25,base+.42,z+.16,width*.39,.60,.08,wood+0x00080605)
        box(m,x+sign*width*.25,base+1.2,z+.16,width*.39,.62,.08,wood+0x00080605)
    box(m,x,base+2.18,z+.15,width+.73,.22,.4,STONE)
    box(m,x,base+2.40,z+.16,width+.91,.12,.48,BONE)
    box(m,x+width*.08,base+1.02,z+.21,.06,.13,.1,GOLD)
    # Four limestone steps descend to the deck surface at elevation four.
    for step in range(4):
        var h=Float32(4-step)*.25
        box(m,x,base-1,z+.2+Float32(step)*.3,width+.59,h,.34,STONE)

def house(mut m:MeshBuilder,mut decorated:MeshBuilder,mut glow:MeshBuilder,x:Float32,z:Float32,k:Int):
    var w=Float32(8+k%4)
    var d=Float32(7+(k*3)%4)
    var base=Float32(5)
    var h=Float32(4+(k*7)%5)+Float32(k%3)*1.35
    var tone=UInt32(0xfffff0d2) if k%3 else UInt32(0xffd4e2db)
    var zf=z+d*.5
    for sx in range(2):
        for sz in range(2):
            box(m,x+Float32(2*sx-1)*(w*.5-.5),-.2,z+Float32(2*sz-1)*(d*.5-.5),.65,base+.2,.65,WOOD)
    box(m,x,base-.7,z,w+1,.7,d+1,DARK)
    box(decorated,x,base,z,w,h,d,tone,k%2)
    box(m,x,base+.15,z,w+.25,.3,d+.25,STONE)
    for sx in range(2):
        for sz in range(2):
            box(m,x+Float32(2*sx-1)*(w*.5-.13),base,z+Float32(2*sz-1)*(d*.5-.13),.39,h,.39,STONE)
    box(m,x,base+h-.12,z,w+.7,.42,d+.7,BONE)
    var roofcol=UInt32(0xffcc9180) if k%4 else UInt32(0xff798d94)
    if k%5==0:
        box(m,x,base+h+.29,z,w+.55,.45,d+.55,BONE)
        box(decorated,x-.45,base+h+.74,z-.3,w*.77,3.55,d*.74,tone,1)
        box(m,x-.45,base+h+4.29,z-.3,w*.84,.33,d*.81,BONE)
        hip(decorated,x-.45,base+h+4.62,z-.3,w*.92,d*.91,1.8,roofcol)
    elif k%6==2:
        box(m,x,base+h+.29,z,w+.55,.45,d+.55,BONE)
        for side in range(2):
            box(m,x,base+h+.74,z+Float32(2*side-1)*d*.49,w+.55,.66,.32,STONE)
            box(m,x+Float32(2*side-1)*w*.49,base+h+.74,z,.32,.66,d+.55,STONE)
        box(decorated,x-w*.19,base+h+.74,z-d*.15,3.2,2.3,2.9,tone,0)
        hip(decorated,x-w*.19,base+h+3.04,z-d*.15,3.8,3.5,1.4,roofcol)
    else:
        hip(decorated,x,base+h+.29,z,w+1.25,d+1.25,2.1+Float32(k%3)*.55,roofcol)
    entry(m,x,base,zf,k)
    if k%3!=0: balcony(m,x,base+2.56,zf+.51,w*.65)
    if k%6==2:
        # Salt-dried timber pergola over the occupied roof terrace.
        for i in range(4):
            var xx=x+w*(.22+Float32(2*(i%2)-1)*.16)
            var zz=z+d*Float32(2*(i//2)-1)*.29
            box(m,xx,base+h+.74,zz,.13,2.05,.13,WOOD)
        for j in range(6):
            box(m,x+w*.22,base+h+2.78,z+d*(Float32(j)*.12-.30),w*.37,.13,.15,WOOD)
    box(m,x+w*.26,base+h+1.7,z-d*.19,.72,1.9,.75,STONE)
    box(m,x+w*.26,base+h+3.5,z-d*.19,.95,.28,.98,BONE)
    # Open hurricane shutters and three separated transom lights sit in front of the sash.
    for i in range(3):
        var xx=x+(Float32(i)-1)*w*.31
        var sill=base+h*.38
        if i!=1:
            var shutter=UInt32(0xff637c74) if (i+k)%3 else UInt32(0xff855c47)
            var sw=w*.049
            for j in range(2):
                var sign=Float32(2*j-1)
                box(m,xx+sign*w*.094,sill,zf+.10,sw,.24*h,.16,shutter)
                for strap in range(2):
                    box(m,xx+sign*w*.094,sill+h*(.048+.14*Float32(strap)),zf+.19,sw,.06,.035,DARK)
            box(m,xx,sill-.11,zf+.11,w*.21,.13,.33,BONE)
            if (k+i)%3:
                for pane in range(3):
                    box(glow,xx+(Float32(pane)-1)*w*.030,sill+.14,zf+.031,w*.022,h*.132,.045,0xffe6ae70)
    if k%4==1:
        box(m,x+w*.38,base+h+2.2,z, .12,3.7,.12,DARK)
        box(m,x+w*.38+.68,base+h+5.05,z,1.35,.66,.08,cloth(k))

def pier(mut m:MeshBuilder,x:Float32,y:Float32,z:Float32,h:Float32,r:Float32):
    # Plinth, base mouldings, tapered shaft and flared echinus.
    box(m,x,y,z,r*3,.23,r*3,STONE)
    roundwork(m,x,y+.23,z,.17,r*1.40,r*1.48,BONE)
    roundwork(m,x,y+.40,z,.18,r*1.43,r*1.08,STONE)
    roundwork(m,x,y+.58,z,h-.99,r,r*.81,0xffe4cfac)
    roundwork(m,x,y+h-.41,z,.13,r*.9,r*.94,STONE)
    roundwork(m,x,y+h-.28,z,.26,r*.94,r*1.48,BONE)
    box(m,x,y+h-.02,z,r*3.05,.18,r*3.05,STONE)

def arcade(mut m:MeshBuilder,center:Vec3,along:Vec3,r:Float32,rise:Float32,thick:Float32,depth:Float32):
    # True opening, recessed intrados, spandrels and individual voussoirs.
    var up=Vec3(0,1,0)
    var front=Vec3(-along.z,0,along.x)*(depth*.5)
    var top=center+up*(rise+thick+.22)
    for i in range(13):
        var a=Float32(i)*TAU/26
        var b=Float32(i+1)*TAU/26
        var key=Float32(.13) if i==6 else Float32(0)
        var pa=center+along*(r*cos(a))+up*(rise*sin(a))
        var pb=center+along*(r*cos(b))+up*(rise*sin(b))
        var qa=center+along*((r+thick)*cos(a))+up*((rise+thick+key)*sin(a))
        var qb=center+along*((r+thick)*cos(b))+up*((rise+thick+key)*sin(b))
        var ta=top+along*((r+thick)*cos(a))
        var tb=top+along*((r+thick)*cos(b))
        var col=UInt32(0xffead8b7) if i%3 else UInt32(0xffd3bd9f)
        face(m,pb+front,pa+front,qa+front,qb+front,col)
        face(m,pa-front,pb-front,qb-front,qa-front,col)
        face(m,pa+front,pb+front,pb-front,pa-front,0xffb59e85)
        face(m,qb+front,qa+front,ta+front,tb+front,STONE)
        face(m,qa-front,qb-front,tb-front,ta-front,STONE)

def dome(mut m:MeshBuilder,x:Float32,y:Float32,z:Float32,r:Float32,h:Float32):
    # Eight broad beaten-copper bays with standing seams; the rounded shell narrows into a lantern.
    var panels=32
    var rings=12
    for ring in range(rings+1):
        var v=Float32(ring)/Float32(rings)
        var p=v*1.47
        for j in range(panels+1):
            var a=TAU*Float32(j)/Float32(panels)
            var c=cos(a)
            var s=sin(a)
            var n=Vec3(c*cos(p)/r,sin(p)/h,s*cos(p)/r).normalized()
            var rr=r*cos(p)
            var col=UInt32(0xff647d76)
            if j%8<4: col=0xff82958a
            if ring<2: col=0xff526e69
            var k=m.add_vertex(Vec3(x+rr*c,y+h*sin(p),z+rr*s),n,Float32(j)/8,v,col)
            if ring>0 and j>0: m.add_quad(k-panels-2,k-panels-1,k,k-1)
    for rib in range(12):
        var a=TAU*Float32(rib)/12
        for ring in range(8):
            var p=Float32(ring)*1.47/8
            var q=Float32(ring+1)*1.47/8
            var radial=Vec3(cos(a)*r,0,sin(a)*r)
            var start=Vec3(x,y+h*sin(p),z)+radial*cos(p)
            var end=Vec3(x,y+h*sin(q),z)+radial*cos(q)
            m.add_cylinder(start,end,r*.014,r*.014,segments=5,color=0xffad9d78,caps=False)

def pavilion(mut m:MeshBuilder,mut deco:MeshBuilder,mut glow:MeshBuilder,x:Float32,z:Float32,w:Float32,y:Float32,h:Float32):
    box(m,x,y,z,w,.52,w,BONE)
    for i in range(4):
        var sx=Float32(2*(i%2)-1)
        var sz=Float32(2*(i//2)-1)
        pier(m,x+sx*w*.37,y+.52,z+sz*w*.37,h*.75,w*.06)
    for i in range(4):
        var a=TAU*Float32(i)/4
        var along=Vec3(cos(a),0,sin(a))
        var outwards=Vec3(-along.z,0,along.x)
        arcade(m,Vec3(x,y+.52+h*.75,z)+outwards*w*.37,along,w*.30,h*.29,w*.062,w*.14)
    var drum=y+.85+h*1.04+w*.062
    roundwork(m,x,drum-.02,z,.22,w*.54,w*.56,BONE,32)
    roundwork(m,x,drum+.2,z,w*.12,w*.51,w*.51,0xffb49e87,32)
    roundwork(m,x,drum+.20+w*.12,z,.2,w*.55,w*.54,BONE,32)
    var eave=drum+.4+w*.12
    dome(m,x,eave,z,w*.54,w*.49)
    var crest=eave+w*.49
    roundwork(m,x,crest-.04,z,.17,w*.095,w*.105,0xff96805e,12)
    roundwork(glow,x,crest+.13,z,w*.116,w*.061,w*.061,0xffffd69c,8)
    for j in range(4):
        var a=TAU*Float32(j)/4
        roundwork(m,x+w*.066*cos(a),crest+.13,z+w*.066*sin(a),w*.116,w*.011,w*.009,DARK,6)
    roundwork(m,x,crest+.13+w*.116,z,w*.10,w*.104,w*.020,COPPER,12)
    roundwork(m,x,crest+.13+w*.216,z,w*.115,w*.023,.017,GOLD,8)

def palace(mut m:MeshBuilder,mut deco:MeshBuilder,mut glow:MeshBuilder):
    var z=Float32(-40)
    for j in range(4):
        box(m,0,4+Float32(j)*.5,z,40-Float32(j)*1.4,.5,31-Float32(j)*1.4,STONE)
    box(deco,0,6,z,30,8,21,0xffffefd6,1)
    for side in range(2):
        var zz=z+Float32(2*side-1)*13
        for i in range(11):
            var x=Float32(i-5)*3.45
            pier(m,x,6,zz,5.45,.43)
            if i<10: arcade(m,Vec3(x+1.725,11.60,zz),Vec3(1,0,0),1.34,1.53,.34,.98)
    for side in range(2):
        var xx=Float32(2*side-1)*17.25
        for i in range(8):
            var zz=z-13+Float32(i)*3.25
            if i>0: pier(m,xx,6,zz,5.45,.43)
            arcade(m,Vec3(xx,11.60,zz+1.625),Vec3(0,0,1),1.27,1.53,.33,.98)
    box(m,0,13.66,z,38.15,.24,28.5,0xffa78a71)
    box(m,0,13.90,z,38.6,.35,28.9,BONE)
    box(m,0,14.25,z,38.9,.18,29.1,STONE)
    hip(deco,0,14.43,z,39.4,29.6,3.65,0xffc98d73)
    pavilion(m,deco,glow,0,z,13,16.6,4.1)
    for side in range(2):
        var x=Float32(2*side-1)*17.25
        for end in range(2):
            pavilion(m,deco,glow,x,z+Float32(2*end-1)*12.5,5.3,14.30,3.9)
    for i in range(8):
        box(m,0,4+Float32(i)*.25,-17-Float32(i)*.85,13,.25,1,STONE)

def bridge(mut m:MeshBuilder,mut glow:MeshBuilder):
    box(m,0,3.6,174,6.4,.4,220,STONE)
    for i in range(56):
        var z=64+Float32(i)*4
        for j in range(2):
            var x=Float32(2*j-1)*3.6
            box(m,x,-.48,z,.82,4.83,.85,STONE)
            box(m,x,4.35,z,1.04,.32,1.06,BONE)
            if i%4==0: lamp(m,glow,x,4.67,z)
        box(m,0,3.10,z,8,.50,1.03,WOOD)
        if i<55:
            for j in range(2):
                box(m,Float32(2*j-1)*3.6,4.65,z+2,.15,.14,4,DARK)
    for flank in range(2):
        var x=Float32(2*flank-1)*6.4
        box(m,x,-.48,62,3.8,12.38,4,STONE)
        box(m,x,3.95,62,4.19,.5,4.36,BONE)
        for j in range(2):
            var xx=x+Float32(2*j-1)*1.37
            box(m,xx,4.45,64.03,.37,6.81,.34,BONE)
        box(m,x,11.9,62,4.5,.8,4.7,BONE)
        roundwork(m,x,12.7,62,.32,1.83,1.53,STONE,12)
        roundwork(m,x,13.02,62,.64,1.26,.83,COPPER,12)
        roundwork(m,x,13.66,62,.85,.67,.37,0xff9c9673,12)
        roundwork(m,x,14.51,62,1.75,.22,.036,GOLD,8)
    arcade(m,Vec3(0,7.4,62),Vec3(1,0,0),4.64,3.9,.57,3.9)
    box(m,0,12.05,62,13.6,.32,4.13,BONE)
    box(m,0,12.37,62,13.84,.14,4.41,STONE)

def wares(mut m:MeshBuilder,x:Float32,z:Float32,kind:Int):
    if kind%3==0:
        # Folded linen and rolled bolts. The reed core shows at the ends.
        box(m,x,5.2,z,.97,.17,.46,cloth(kind))
        m.add_cylinder(Vec3(x-.51,5.53,z),Vec3(x+.51,5.53,z),.17,.17,segments=9,color=cloth(kind+2))
        m.add_cylinder(Vec3(x-.54,5.53,z),Vec3(x+.54,5.53,z),.06,.06,segments=7,color=WOOD)
    elif kind%3==1:
        var glaze=UInt32(0xff9e6750) if kind%2 else UInt32(0xff5c8082)
        for j in range(2):
            var xx=x+Float32(2*j-1)*.24
            roundwork(m,xx,5.2,z,.18,.14,.22,glaze,10)
            roundwork(m,xx,5.38,z,.22,.22,.11,glaze,10)
            roundwork(m,xx,5.60,z,.06,.11,.12,BONE,10)
    else:
        box(m,x,5.20,z,1.03,.11,.46,WOOD)
        var fruit=UInt32(0xffcd9150) if kind%2 else UInt32(0xff96a06d)
        for j in range(6):
            var xx=x+Float32(j%3-1)*.28
            var zz=z+Float32(2*(j//3)-1)*.103
            m.add_ellipsoid(Vec3(xx,5.40,zz),Vec3(.155,.114,.119),rings=3,segments=6,color=fruit)

def market(mut m:MeshBuilder,mut glow:MeshBuilder):
    for row in range(2):
        var side=Float32(2*row-1)
        for i in range(8):
            var x=side*6.2
            var z=Float32(49-i*7)
            for end in range(2):
                box(m,x-side*1.65,4,z+Float32(2*end-1)*2.45,.19,3.3,.19,DARK)
            for band in range(7):
                var col=cloth(i+row) if band%2==0 else BONE
                var za=z-2.8+Float32(band)*.8
                # Stitched canvas drops between the tie points and curves up to the wall.
                for half in range(2):
                    var v=Float32(half)*.5
                    var sag0=.22*sin((Float32(band)+v)*TAU/14)
                    var sag1=.22*sin((Float32(band)+v+.5)*TAU/14)
                    for span in range(4):
                        var t=Float32(span)*.25
                        var u=t+.25
                        var pa=Vec3(x+side*(-1.8+4.3*t),7.16+1.24*t-.43*sin(t*TAU*.5),za+v*.8)
                        var pb=Vec3(x+side*(-1.8+4.3*u),7.16+1.24*u-.43*sin(u*TAU*.5),za+v*.8)
                        var s0=Vec3(0,-sag0,0)
                        var s1=Vec3(0,-sag1,.4)
                        face(m,pa+s0,pb+s0,pb+s1,pa+s1,col)
                    var edge=Vec3(x-side*1.8,7.16,za+v*.8)
                    var left=edge-Vec3(0,sag0,0)
                    var right=edge+Vec3(0,-sag1,.4)
                    var drop0=.25+.13*sin(v*TAU*.5)
                    var drop1=.25+.13*sin((v+.5)*TAU*.5)
                    face(m,left,right,right-Vec3(0,drop1,0),left-Vec3(0,drop0,0),col)
            box(m,x,4.94,z,1.65,.26,4.5,WOOD)
            for leg in range(4):
                box(m,x+Float32(2*(leg%2)-1)*.67,4,z+Float32(2*(leg//2)-1)*1.82,.16,1,.16,WOOD)
            box(m,x,4.43,z,.19,.19,3.78,DARK)
            for n in range(6):
                var zz=z+Float32(n-3)*.58
                wares(m,x,zz,i+n+row)
            if i%2==0: lamp(m,glow,x-side*1.85,4,z+2.45)
    for i in range(5):
        var z=Float32(47-i*11)
        for j in range(12):
            var t=Float32(j)/12
            var u=Float32(j+1)/12
            var a=Vec3(t*19-9.5,11.1-9.6*t*(1-t),z)
            var b=Vec3(u*19-9.5,11.1-9.6*u*(1-u),z)
            m.add_cylinder(a,b,.032,.032,segments=4,color=DARK,caps=False)
            if j%2:
                var p=a+(b-a)*.18
                var q=a+(b-a)*.72
                var hem=Vec3(.20,-.83,.18+Float32((i+j)%4)*.10)
                var middle=(p+q)*.5+hem
                face(m,p,q,middle,middle,cloth(i+j))
