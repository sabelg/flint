"""Inset open hearths and wall-mounted fireboxes with separately built mantels."""
from kit import Set, PI, CHAR, LINEN, EBONY, INK, rnd
from flint.core.math import Vec3
from std.math import sin, cos
from cabinetry import selection
from atelier import votive


def _grate(mut s:Set,x:Float32,z:Float32,a:Float32,w:Float32,y:Float32,gas:Bool):
    var bed=x+a*0.156
    if gas:
        # Flush gas ribbon and a bed of dark glass pebbles.
        s.put(bed,y+0.024,z,0.224,0.049,w,CHAR,41,1)
        for j in range(9):
            var d=(Float32(j)-4)/9
            s.put(bed+a*0.028,y+0.064,z+w*d,0.072,0.054,0.107,0x685D58 if j%3 else 0x322E28,28,11,0.47*Float32(j))
        return
    s.put(bed,y+0.035,z,0.239,0.061,w*0.93,INK,2,1)
    for k in range(4):
        var t=Float32(k)
        var v=z+(t-1.5)*w*0.178
        s.put(bed,y+0.128+0.041*Float32(k%2),v,0.107,0.397,0.116,0x382820,1,10,0.117,PI/2+0.257*sin(t*2.41))
    for j in range(6):
        var u=z+Float32(j*2-5)*w*0.079
        s.put(bed+a*0.096,y+0.101,u,0.022,0.157,0.024,CHAR,2,10,0,0,-a*0.231)
        s.put(bed+a*0.068,y+0.115+rnd(j)*0.029,u,0.035,0.026,0.084,0xFF6623,4,11,0,Float32(j)*0.185)


def firebox(mut s:Set,x:Float32,z:Float32,a:Float32,wide:Float32)->Float32:
    var code=selection(s,53,42)
    var form=code%10
    var face=s.finish.hearth
    var wood=s.finish.wood
    var metal=s.finish.metal
    var gas=form==2 or form==5 or form==8
    var arched=form==3 or form==7
    var jamb=form==0 or form==4 or form==6
    var tile=28 if form==0 or form==5 else 12 if form==1 or form==8 else 10 if form==3 or form==6 else 3
    var span=wide*Float32(0.839 if gas else 0.617 if arched else 0.676 if jamb else 0.767)
    var base=Float32(0.424 if gas else 0.254)
    var high=Float32(0.886 if gas else 1.04 if form==7 or form==6 else 0.973)
    var mantle=Float32(1.059 if gas else 1.246 if arched else 1.182)
    # Four masonry volumes and a refractory lining leave a true 190 mm
    # reveal. Keep the navigation hull continuous across the hot opening.
    s.block(x,z,0.42,wide,3)
    s.put(x-a*0.101,1.5,z,0.218,3,wide,face,tile)
    s.put(x+a*0.109,base/2,z,0.202,base,wide,face,tile)
    s.put(x+a*0.109,(3+high)/2,z,0.202,3-high,wide,face,tile)
    s.put(x+a*0.024,(base+high)/2,z,0.034,high-base,span,INK,7)
    for k in [-1,1]:
        var t=Float32(k)
        s.put(x+a*0.109,(base+high)/2,z+t*(span+wide)/4,0.202,high-base,(wide-span)/2,face,tile)
        s.put(x+a*0.132,(base+high)/2,z+t*span/2,0.244,high-base,0.025,CHAR,2)
        s.put(x+a*0.219,(base+high)/2,z+t*(span/2+0.015),0.055,high-base+0.076,0.043,metal if form%2 else CHAR,41,1)
    s.put(x+a*0.133,high-0.003,z,0.234,0.045,span+0.076,CHAR,41,1)
    _grate(s,x,z,a,span,base,gas)
    if gas:
        s.put(x+a*0.226,base-0.015,z,0.131,0.067,span+0.091,CHAR,41,1)
        if form==5:
            s.put(x+a*0.226,0.199,z,0.071,0.341,wide*0.953,wood,19,1)
        if form==8:
            for j in range(3):
                s.put(x+a*0.218,0.245-0.056*Float32(j),z,0.042,0.028,span*0.77,CHAR,2,1)
    else:
        s.put(x+a*0.177,base-0.071,z,0.646,0.142,wide+0.084,s.finish.top if jamb else 0x63584B,28,1)
        s.put(x+a*0.139,0.062,z,0.549,0.124,wide-0.032,face,tile,1)
        if arched:
            # A semicircular fan of radial stone voussoirs above a stove opening.
            for i in range(13):
                var t=Float32(i)*PI/12
                var u=z+cos(t)*span*0.532
                var v=high-0.106+sin(t)*0.271
                s.put(x+a*0.24,v,u,0.116,0.119 if i!=6 else Float32(0.168),span*0.158,0xBCA68B if i!=6 else 0xDECEB9,28,1,0,t-PI/2)
        elif jamb:
            for k in [-1,1]:
                var v=z+Float32(k)*(span+wide)/4
                var depth=(wide-span)*0.397
                s.put(x+a*0.237,0.665,v,0.104,0.846,depth,s.finish.top if form!=4 else wood,19 if form==4 else 28,1)
                for y in [0.314,1.074]:
                    s.put(x+a*0.249,Float32(y),v,0.154,0.117,depth+0.049,s.finish.top if form!=4 else wood,28 if form!=4 else 1,1)
            if form==6:
                s.put(x+a*0.252,1.117,z,0.133,0.119,span+0.258,wood,1,1)
        elif form==9:
            for k in [-1,1]:
                s.put(x+a*0.223,0.73,z+Float32(k)*wide*0.46,0.081,0.881,0.08,metal,41,1)
    var slab=Float32(0.082 if gas else 0.116)
    var marble=form==0 or form==2 or form==6 or form==7
    s.put(x+a*0.246,mantle-slab/2,z,0.356,slab,wide+0.057,s.finish.top if marble else wood,28 if marble else 1,1)
    if form==1 or form==4 or form==9:
        s.put(x+a*0.221,mantle-0.129,z,0.303,0.044,wide-0.047,metal,41,1)
    return mantle


def chimney(mut s:Set,x:Float32,z:Float32,a:Float32,w:Float32,h:Float32,style:Int):
    var tint=s.finish.paint
    var wood=s.finish.wood
    var metal=s.finish.metal
    var u=x+a*0.229
    if style==2 or style==4 or style==7 or style==8:
        s.put(u,(h+3)/2,z,0.039,3-h,w-0.024,tint if style!=7 else wood,19 if style==2 or style==7 else 20)
    if style==0 or style==2 or style==5 or style==7:
        for j in [-1,1]:
            var v=z+Float32(j)*(w/2-0.045)
            s.put(x+a*0.241,(h+2.944)/2,v,0.107,2.944-h,0.087,wood,1,1)
        s.put(x+a*0.239,2.887,z,0.146,0.123,w,wood,1,1)
    if style==1 or style==5 or style==8:
        # An adjustable picture light with wall plate and opal diffuser.
        s.put(x+a*0.294,2.632,z,0.175,0.041,0.045,metal,41,1)
        s.put(x+a*0.391,2.633,z,0.052,0.579,0.052,metal,41,2,0,PI/2)
        s.put(x+a*0.391,2.611,z,0.033,0.548,0.033,0xFFDEAA,4,2,0,PI/2)
    if style==3 or style==7:
        # A bronze clock on a cut stone dial, with individual hour positions.
        var y=Float32(2.026)
        s.put(x+a*0.264,y,z,0.812,0.077,0.812,wood,1,19,0,0,PI/2)
        s.put(x+a*0.307,y,z,0.744,0.017,0.744,LINEN,28,19,0,0,PI/2)
        for j in range(12):
            var theta=Float32(j)*PI/6
            s.put(x+a*0.321,y+0.309*cos(theta),z+0.309*sin(theta),0.014,0.051,0.014,EBONY,2,1,0,theta)
        var pivot=Vec3(x+a*0.334,y,z)
        s.rod(pivot,Vec3(pivot.x,y+0.129,z+0.201*a),0.02,CHAR)
        s.rod(pivot,Vec3(pivot.x,y+0.151,z-0.117*a),0.031,CHAR)
        s.put(pivot.x,y,z,0.044,0.049,0.049,metal,41,3)
    if style==0 or style==6 or style==9:
        for j in [-1,1]:
            var v=z+w*0.346*Float32(j)
            s.put(x+a*0.322,h+0.127,v,0.087,0.253,0.087,metal,2,20)
            s.put(x+a*0.322,h+0.284,v,0.049,0.064,0.049,LINEN,40,2)
    elif style==1 or style==4 or style==8:
        votive(s,x+a*0.327,h,z-w*0.282,0.124,LINEN)
        votive(s,x+a*0.341,h,z-w*0.182,0.081,metal)
    else:
        s.put(x+a*0.326,h+0.105,z+w*0.317,0.121,0.211,0.121,0x45635F,40,20)
        s.put(x+a*0.332,h+0.047,z+w*0.201,0.13,0.095,0.13,LINEN,40,23)
