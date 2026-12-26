"""Rain-facing steel bay, board-formed concrete, broad oak, recessed joinery."""
from stage import Set, PI, OAK, EBONY, INK, BRONZE, BONE, PAPER, JADE, RUST, rnd, swatch
from rain_layout import Layout
from flint.core.math import Vec3
from std.math import sin, cos

def shell(mut s: Set, l: Layout):
    var w=l.right-l.left
    var d=l.front-l.back
    var z=l.back
    var h=l.top
    var bay=l.hi-l.lo
    var mid=(l.lo+l.hi)*0.5
    s.put(0,-0.075,0,w,0.15,d,0x997358,7)
    s.put(0,h+0.07,0,w,0.14,d,0x635850)
    s.put(l.left-0.1,h/2,0,0.2,h,d,0x827766)
    s.put(l.right+0.1,h/2,0,0.2,h,d,0x74604F)
    s.put(0,h/2,l.front+0.1,w, h,0.2,0x675D52)
    s.put(l.divider,h/2,-1.87,0.16,h,3.56,0x554536,1)
    s.put((l.lo+l.left)*0.5,h/2,z-0.1,l.lo-l.left,h,0.2,0x61574B)
    s.put(mid,l.sill/2,z-0.1,bay,l.sill,0.2,0x584C3F)
    s.put(mid,(l.lintel+h)*0.5,z-0.1,bay,h-l.lintel,0.2,0x61574B)
    s.put((l.hi+l.right)*0.5,h/2,z-0.1,l.right-l.hi,h,0.2,0x5B594F)
    s.put(mid,(l.lintel+l.sill)/2,z-0.1,bay,l.lintel-l.sill,0.018,0x769BAD,9)
    s.put(mid,l.sill-0.016,z+0.10,bay+0.16,0.067,0.42,OAK,1,1)
    for i in range(7):
        var x=l.lo+Float32(i)*bay/6
        if i==3:
            # A fixed transom and lower guard flank the opening. The meeting
            # rails in between are part of the two sliding sashes below.
            for j in range(2):
                var y=Float32(0.75 if j==0 else 2.651)
                var height=Float32(0.486 if j==0 else 0.388)
                s.put(x,y,z,0.046,height,0.155,0x241E1A,2)
                s.put(x,y,z+0.09,0.018,height,0.032,0x735639,2)
            continue
        s.put(x,1.68,z,0.046,2.35,0.155,0x241E1A,2)
        s.put(x,1.68,z+0.09,0.018,2.35,0.032,0x735639,2)
        for sign in [-1,1]:
            s.put(x+Float32(sign)*0.028,1.68,z-0.025,0.018,2.35,0.055,INK,2)
    for y in [0.55,0.99,2.458,2.795]:
        s.put(mid,Float32(y),z,bay,0.042,0.12,EBONY,2)
    # Two glazed panels run on the inner track. The material argument
    # carries the slide direction for the glass, steel stiles and brass pulls.
    var panel=bay/6
    var centre=Float32(1.724)
    for i in range(2):
        var side=Float32(i*2-1)
        var x=mid+side*panel/2
        s.put(x,centre,z+0.091,panel,1.424,0.012,0x769BAD,35,0,0,0,0,side)
        for j in range(2):
            var edge=Float32(j*2-1)
            s.put(x+edge*(panel/2-0.015),centre,z+0.115,0.03,1.424,0.044,0x25272A,36,0,0,0,0,side)
            s.put(x,centre+edge*0.697,z+0.115,panel,0.03,0.044,0x39362D,36,0,0,0,0,side)
            s.put(mid+side*0.023,1.518+edge*0.092,z+0.154,0.032,0.033,0.058,0x9D7443,37,1,0,0,0,side)
        s.put(mid+side*0.023,1.518,z+0.184,0.022,0.212,0.022,0xD9A564,37,2,0,0,0,side)
    for y in [Float32(1.003),Float32(2.445)]:
        s.put(mid,y,z+0.101,panel*4,0.022,0.084,0x685946,2)
    # A bank of upper tilted louvres casts a horizontal rhythm over the glazing.
    for i in range(12):
        var y=2.75-Float32(i)*0.041
        s.put(mid,y,z+0.16,bay,0.007,0.069,0x5B4132,1,0,0,0.43)
    for i in range(4):
        s.put(-3.22+Float32(i)*1.22,2.54,z+0.17,0.01,0.53,0.018,BONE,3)
    # A denser drop lets the two free edges bow between the rings and hem.
    # The signed edge faces the opening. Other draped fabrics stay at rest.
    for i in range(2):
        var inside=Float32(1-2*i)
        var x=mid-inside*2.482
        s.put(x,1.60,z+0.29,0.56,2.81,0.34,0x93836E,16,13,0,0,0,inside)
    s.put(-1.35,3.012,z+0.28,6.0,0.19,0.26,EBONY,1)
    for k in range(6):
        var x=-4.31+Float32(k)*1.51
        s.put(x,3.08,0,0.158,0.21,d,0x563C29,1,1)
        s.put(x,2.951,0,0.194,0.05,d,0x312720,1,1)
        s.put(x+0.10,3.011,0,0.03,0.032,d,0x957349,2)
    for i in range(46):
        s.put(-4.34+Float32(i)*0.193,3.149,0,0.187,0.058,d,0x725038,1)
    for k in [-1,1]:
        s.put(Float32(k)*4.414,0.086,0,0.072,0.172,d,EBONY,1)
        s.put(Float32(k)*4.40,0.186,0,0.07,0.021,d,BRONZE,2)
        s.put(0,0.085,Float32(k)*3.62,w,0.17,0.066,EBONY,1)
    # Slatted headboard and acoustic screen wrapped around the end of the partition.
    for k in range(28):
        var x=1.934+Float32(k)*0.091
        s.put(x,1.56,-3.594,0.071,3.12,0.09,0x895538,1)
    for k in range(33):
        s.put(1.914,1.52,-3.53+Float32(k)*0.104,0.07,3.04,0.042,OAK,1)
    s.put(1.32,1.57,-0.108,1.13,3.14,0.12,0x433226,1)
    for k in range(12):
        s.put(0.82+Float32(k)*0.091,1.57,-0.032,0.048,3.14,0.055,OAK,1)
    # Service door and veneered inset panels.
    s.put(-3.67,1.17,3.59,1.16,2.34,0.105,EBONY,1)
    for j in range(5):
        s.put(-3.67,0.25+Float32(j)*0.45,3.518,1.04,0.429,0.066,0x684733,1,1)
    s.put(-3.247,1.08,3.445,0.055,0.36,0.075,BRONZE,2,2)
    # A staggered wall of open LP and book cubbies.
    for k in range(6):
        s.put(-2.94+Float32(k)*0.576,1.35,3.429,0.042,2.70,0.434,EBONY,1)
    for k in range(7):
        var y=0.095+Float32(k)*0.425
        s.put(-1.5,y,3.42,2.97,0.046,0.452,OAK,1,1)
        if k==6:
            continue
        for j in range(5):
            var a=-2.90+Float32(j)*0.576
            if (j+k*2)%5==0:
                s.put(a+0.218,y+0.205,3.29,0.35,0.36,0.055,swatch(j+k),11,0,0,0.16,0,Float32(k))
            else:
                for n in range(12):
                    var i=n+17*j+101*k
                    var t=0.241+0.14*rnd(i)
                    s.put(a+Float32(n)*0.042,y+0.022+t/2,3.427+rnd(i+7)*0.045,0.039,t,0.322,swatch(i+519),19)
    s.put(-1.51,2.86,3.28,3.04,0.085,0.49,OAK,1,1)
    s.put(-1.51,2.812,3.13,2.89,0.02,0.035,PAPER,4,0,0,0,0,2)
    # Flush gallery frame and linen mat on the west wall.
    for j in range(2):
        var p=-1.54+1.41*Float32(j)
        s.put(-4.394,1.724,p,0.104,1.399,1.09,INK,1,1)
        s.put(-4.336,1.724,p,0.022,1.319,1.01,BONE,0)
        s.put(-4.321,1.724,p,0.012,1.131,0.835,0xC3AE80,10,0,0,0,0,Float32(j))
    s.put(-4.13,0.462,2.289,0.60,0.856,1.66,0x78432C,1,1)
    for j in range(10):
        s.put(-3.814,0.489,1.555+Float32(j)*0.163,0.06,0.741,0.147,OAK,1,1)
    s.put(-4.12,0.905,2.289,0.632,0.05,1.69,0x463E34,15,1)
    s.put(-4.383,1.881,2.289,1.3,0.11,1.3,BRONZE,2,2,0,0,PI/2)
    s.put(-4.317,1.881,2.289,1.227,0.03,1.227,0x41585A,34,2,0,0,PI/2)


def shots(mut s: Set):
    s.view(-0.32,1.46,2.87,-1.81,1.25,-1.45)
    s.view(-2.71,1.79,1.12,1.20,1.27,-1.70)
    s.view(-1.57,1.46,-2.87,-3.59,1.0,0.01)
    s.view(-0.17,1.54,0.51,2.38,1.26,2.71)
    s.view(2.09,1.53,0.32,3.46,1.06,-2.50)
    s.view(-0.51,1.47,-1.06,-2.81,1.47,3.02)
    s.view(-2.31,1.44,-2.59,-1.18,1.57,-3.85)
    s.view(0.025,1.65,-1.648,1.35,1.108,-1.658)
    s.view(-2.54,1.725,2.33,-4.292,1.822,2.289)
